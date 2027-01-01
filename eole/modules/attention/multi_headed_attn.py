"""Multi-Head Attention module"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple
from torch.utils.checkpoint import checkpoint
from torch.nn.utils import skip_init
from torch.distributed import all_reduce
from eole.constants import PositionEncodingType
from .relative_position_bias import relative_matmul, gen_relative_positions, compute_bias
from .alibi_position_bias import AlibiPositionalBias
from .rope import apply_rotary_emb, apply_rotary_emb_multidim, apply_rotary_pos_emb_xdrope
from eole.constants import LayerNorm
from eole.ops import _sdpa


# Help functions to split model dim per head
def bld_to_blhd(x: Tensor, dim_per_head: int) -> Tensor:
    """[batchsize x length x modeldim]
    -> [batchsize x length x heads x dimperhead]
    """
    x_0, x_1, _ = x.size()
    return x.view(x_0, x_1, -1, dim_per_head)


def blhd_to_bld(x: Tensor) -> Tensor:
    """[batchsize x length x heads x dimperhead]
    -> [batchsize x length x modeldim]
    """
    x_0, x_1, x_2, x_3 = x.size()
    return x.reshape(x_0, x_1, x_2 * x_3)


class MultiHeadedAttention(torch.nn.Module):
    """Multi-Head Attention module from "Attention is All You Need"
    :cite:`DBLP:journals/corr/VaswaniSPUJGKP17`.

    Similar to standard `dot` attention but uses
    multiple attention distributions simulataneously
    to select relevant items.

    .. mermaid::

       graph BT
          A[key]
          B[value]
          C[query]
          O[output]
          subgraph Attn
            D[Attn 1]
            E[Attn 2]
            F[Attn N]
          end
          A --> D
          C --> D
          A --> E
          C --> E
          A --> F
          C --> F
          D --> O
          E --> O
          F --> O
          B --> O

    Also includes several additional tricks.

    Args:
        model_config: model_config: eole.config.models.ModelConfig object
        running_config: TrainingConfig or InferenceConfig derived from RunningConfig
        is_decoder: bool, true if called by the Decoder layers
    """

    def __init__(self, model_config, running_config=None, is_decoder: bool = True, kv_size=None) -> None:
        super(MultiHeadedAttention, self).__init__()
        self.model_config = model_config
        self.fused_kvq = False
        self.dim_per_head = model_config.dim_per_head
        self.heads = model_config.heads
        self.heads_kv = model_config.heads_kv if model_config.heads_kv is not None else model_config.heads
        self.softcap = getattr(model_config, "attention_softcap", None)
        self.attn_scaling = model_config.attn_scaling
        self.parallel_gpu = getattr(running_config, "parallel_gpu", 1)
        # Gated query attention (Qwen3.5): linear_query has 2× output size;
        # the second half is used as a sigmoid gate applied to the attention output.
        self.q_gating = getattr(model_config, "q_gating", False)

        assert (
            self.dim_per_head * self.heads_kv
        ) % self.parallel_gpu == 0, "Model dimension must be divisible by the number of partitions"
        self.linear_keys = skip_init(
            nn.Linear,
            in_features=kv_size or model_config.hidden_size,
            out_features=self.dim_per_head * self.heads_kv // self.parallel_gpu,
            bias=model_config.add_key_bias if model_config.add_key_bias is not None else model_config.add_qkvbias,
        )
        self.linear_values = skip_init(
            nn.Linear,
            in_features=kv_size or model_config.hidden_size,
            out_features=self.dim_per_head * self.heads_kv // self.parallel_gpu,
            bias=model_config.add_qkvbias,
        )
        # When q_gating is enabled the projection is doubled: first half is the
        # actual query, second half is the gate.
        q_out_features = self.dim_per_head * self.heads // self.parallel_gpu
        if self.q_gating:
            q_out_features *= 2
        self.linear_query = skip_init(
            nn.Linear,
            in_features=model_config.hidden_size,
            out_features=q_out_features,
            bias=model_config.add_qkvbias,
        )
        self.dropout_p = getattr(running_config, "attention_dropout", [0.0])[0]
        self.dropout = nn.Dropout(self.dropout_p)

        # introduced for gemma3 / Hunyuan-MT
        if model_config.query_norm:
            self.q_norm = LayerNorm[model_config.layer_norm](model_config.head_dim, eps=model_config.norm_eps)
        if model_config.key_norm:
            self.k_norm = LayerNorm[model_config.layer_norm](model_config.head_dim, eps=model_config.norm_eps)
        if model_config.value_norm:
            from eole.modules.attention.rmsnorm import RMSNormNoScale

            self.v_norm = RMSNormNoScale(model_config.head_dim, eps=model_config.norm_eps)
        self.qk_norm_post_rope = model_config.qk_norm_post_rope

        self.final_linear = skip_init(
            nn.Linear,
            in_features=self.dim_per_head * self.heads // self.parallel_gpu,
            out_features=model_config.hidden_size,
            bias=model_config.add_final_linear_bias,
        )
        self.is_decoder = is_decoder
        self.scale = self.attn_scaling**-0.5 if self.attn_scaling is not None else None
        self.relative_positions_buckets = model_config.relative_positions_buckets
        self.kcache, self.vcache, self.cache_leftpad = None, None, None
        self.sliding_window = model_config.sliding_window
        self.window_size = (self.sliding_window, 0) if self.sliding_window > 0 else (-1, -1)
        # TODO find a cleaner way to initialize?
        self.relative_positions_embeddings = None
        self.relative_attention_bias = None
        self.rotary_interleave = None  # for flash_kvcache without rotary
        self.xdrope_section = None
        if self.relative_positions_buckets > 0:
            self.relative_attention_bias = nn.Embedding(self.relative_positions_buckets, self.heads)
        elif self.position_encoding_type == PositionEncodingType.Relative:
            # https://arxiv.org/pdf/1803.02155.pdf
            # in the paper they suggest either two embeds
            # relative_key / relative_value or only
            # relative_key. We implemented the same embed
            # for both.
            vocab_size = self.n_positions * 2 + 1
            self.relative_positions_embeddings = nn.Embedding(vocab_size, self.dim_per_head)
        elif self.position_encoding_type == PositionEncodingType.Rotary:
            if model_config.rope_config.rotary_dim == 0:
                self.rotary_dim = self.dim_per_head
            else:
                self.rotary_dim = model_config.rope_config.rotary_dim
            self.rotary_interleave = model_config.rope_config.rotary_interleave
            self.rotary_fp32 = getattr(model_config, "axial_class_token", False)
            self.xdrope_section = model_config.rope_config.xdrope_section
            self.multidimensional_rope = model_config.rope_config.multidimensional_rope
        elif self.position_encoding_type == PositionEncodingType.Alibi:
            self.alibi = AlibiPositionalBias(self.heads)

        self.maybe_ckpt = checkpoint if "mha" in getattr(running_config, "use_ckpting", []) else lambda f, x: f(x)
        if getattr(running_config, "self_attn_backend", "") == "flash" and not getattr(
            model_config, "merged_attention", False
        ):
            from eole.ops import _FLASH_ATTN_AVAILABLE, flash_attn_kvcache

            if _FLASH_ATTN_AVAILABLE:
                self.flash_attn_with_kvcache = flash_attn_kvcache

    def update_dropout(self, dropout: float) -> None:
        self.dropout.p = dropout
        self.dropout_p = dropout

    def _fuse_KVQ(self) -> None:
        if self.fused_kvq or getattr(self, "_marlin_fusion_skipped", False):
            return
        from eole.modules.quant.autoround_linear import fuse_autoround_projections

        projections = [self.linear_keys, self.linear_values, self.linear_query]
        handled, fused = fuse_autoround_projections(projections)
        if handled:
            if fused is None:
                self._marlin_fusion_skipped = True
                return
            self.linear_kvq = fused
        elif hasattr(self.linear_keys, "weight"):
            indexer = getattr(self, "indexer", None)
            indexer_weight = None
            if indexer is not None and type(indexer.query_key) is nn.Linear:
                indexer_weight = indexer.query_key.weight
            out_features = sum(projection.weight.shape[0] for projection in projections) + (
                indexer_weight.shape[0] if indexer_weight is not None else 0
            )
            self.linear_kvq = skip_init(
                nn.Linear,
                in_features=self.model_config.hidden_size,
                out_features=out_features,
                bias=self.model_config.add_qkvbias,
            )
            weights = [self.linear_keys.weight, self.linear_values.weight, self.linear_query.weight]
            if indexer_weight is not None:
                weights.append(indexer_weight)
                self._qk_offset = sum(p.weight.shape[0] for p in projections)
            self.linear_kvq.weight = nn.Parameter(torch.cat(weights, 0))
            if self.model_config.add_qkvbias:
                biases = [projection.bias for projection in projections]
                if indexer_weight is not None:
                    indexer_bias = getattr(self.indexer.query_key, "bias", None)
                    if indexer_bias is None:
                        indexer_bias = biases[0].new_zeros(indexer_weight.size(0))
                    biases.append(indexer_bias)
                self.linear_kvq.bias = nn.Parameter(torch.cat(biases))

        elif (
            hasattr(self.linear_keys, "qweight")
            and hasattr(self.linear_values, "qweight")
            and hasattr(self.linear_query, "qweight")
        ):
            w_bit = self.linear_keys.w_bit
            group_size = self.linear_keys.group_size

            awq_cls = self.linear_keys.__class__
            dim = 1 if awq_cls.__name__ == "WQLinear_GEMM" else 0

            self.linear_kvq = awq_cls(
                w_bit=w_bit,
                group_size=group_size,
                in_features=self.model_config.hidden_size,
                out_features=self.dim_per_head * (self.heads_kv * 2 + self.heads) // self.parallel_gpu,
                bias=self.model_config.add_qkvbias,
                dev=self.linear_keys.qweight.device,
            )
            self.linear_kvq.qweight = torch.cat(
                [self.linear_keys.qweight, self.linear_values.qweight, self.linear_query.qweight], dim
            )
            self.linear_kvq.qzeros = torch.cat(
                [self.linear_keys.qzeros, self.linear_values.qzeros, self.linear_query.qzeros], dim
            )
            self.linear_kvq.scales = torch.cat(
                [self.linear_keys.scales, self.linear_values.scales, self.linear_query.scales], dim
            )

        del self.linear_keys
        del self.linear_values
        del self.linear_query
        self.fused_kvq = True

    def _prepare_source_kv(self, key, value):
        """Source states receive no RoPE, so only pre-RoPE key normalization applies."""
        key = bld_to_blhd(key, self.dim_per_head)
        value = bld_to_blhd(value, self.dim_per_head)
        if hasattr(self, "k_norm") and not self.qk_norm_post_rope:
            key = self.k_norm(key)
        if hasattr(self, "v_norm"):
            value = self.v_norm(value)
        return key, value

    def _prepare_inputs(
        self,
        key: Tensor,
        value: Tensor,
        query: Tensor,
        position_embeddings=None,
        pos_ids_2d=None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Prepare inputs for attention computation.
        This method performs the following:
        1. Applies linear transformations to key, value, and query inputs.
        2. Reshapes the tensors to the multi-head attention format.
        3. Applies rotary position encoding if configured.

        Args:
            key (Tensor): The key tensor of shape [batch_size, seq_len, hidden_size].
            value (Tensor): The value tensor of shape [batch_size, seq_len, hidden_size].
            query (Tensor): The query tensor of shape [batch_size, seq_len, hidden_size].

        Returns:
            Tuple[Tensor, Tensor, Tensor]: Processed key, value, and query tensors, each of shape
            [batch_size, seq_len, num_heads, dim_per_head].
        """
        if self.fused_kvq:  # only applicable for self_MHA and inference
            kvq = self.maybe_ckpt(self.linear_kvq, query)
            kvdim = self.dim_per_head * self.heads_kv // self.parallel_gpu
            key = kvq[:, :, :kvdim]
            value = kvq[:, :, kvdim : 2 * kvdim]
            qk_offset = getattr(self, "_qk_offset", None)
            query = kvq[:, :, 2 * kvdim :] if qk_offset is None else kvq[:, :, 2 * kvdim : qk_offset]
            if getattr(self, "indexer", None) is not None and qk_offset is not None:
                # The indexer's query/key projection rides along in the fused
                # GEMM; expose the tail slice so the indexer skips its own GEMV.
                self._kvq_indexer = kvq[:, :, qk_offset:]
        else:
            key = self.maybe_ckpt(self.linear_keys, key)
            value = self.maybe_ckpt(self.linear_values, value)
            query = self.maybe_ckpt(self.linear_query, query)

        # Gated-query attention (Qwen3.5): split query and gate from doubled projection.
        # HF q_proj stores query and gate interleaved per head:
        #   flat layout: [h0_q(head_dim), h0_g(head_dim), h1_q(head_dim), h1_g(head_dim), ...]
        # View as (B, S, num_heads, 2, head_dim) then split at dim=-2 to match HF chunk logic.
        if self.q_gating:
            num_heads_local = self.heads // self.parallel_gpu
            q_g = query.view(query.shape[0], query.shape[1], num_heads_local, 2, self.dim_per_head)
            query = q_g[:, :, :, 0, :].reshape(query.shape[0], query.shape[1], -1)
            self._attn_gate = torch.sigmoid(q_g[:, :, :, 1, :].reshape(query.shape[0], query.shape[1], -1))

        key = bld_to_blhd(key, self.dim_per_head)
        value = bld_to_blhd(value, self.dim_per_head)
        query = bld_to_blhd(query, self.dim_per_head)

        if hasattr(self, "v_norm"):
            value = self.v_norm(value)

        if not self.qk_norm_post_rope:
            if hasattr(self, "q_norm"):
                query = self.q_norm(query)
            if hasattr(self, "k_norm"):
                key = self.k_norm(key)

        if self.position_encoding_type == PositionEncodingType.Rotary:
            # XDRoPE is only applied at prefill because it is designed for full-sequence encoding.
            # For subsequent forwards (e.g., during autoregressive decoding), standard RoPE is used.
            if self.xdrope_section is not None and pos_ids_2d is not None:
                query, key = apply_rotary_pos_emb_xdrope(
                    query,
                    key,
                    position_embeddings,
                    pos_ids_2d,
                    self.xdrope_section,
                    interleave=self.rotary_interleave,
                )
            elif getattr(self, "multidimensional_rope", False):
                query, key = apply_rotary_emb_multidim(query, key, position_embeddings)
            else:
                query, key = apply_rotary_emb(
                    query, key, position_embeddings, interleave=self.rotary_interleave, fp32=self.rotary_fp32
                )
            if self.qk_norm_post_rope:
                if hasattr(self, "q_norm"):
                    query = self.q_norm(query)
                if hasattr(self, "k_norm"):
                    key = self.k_norm(key)

        return key, value, query

    def _compute_attention(
        self,
        key: Tensor,
        value: Tensor,
        query: Tensor,
        attn_mask: Optional[Tensor] = None,
        return_attn: Optional[bool] = False,
        cache_seqlens: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Compute the context vector and the attention vectors.

        Args:
           key (Tensor): set of `key_len`
               key vectors ``(batch, key_len, head, dim)``
           value (Tensor): set of `key_len`
               value vectors ``(batch, key_len, head, dim)``
           query (Tensor): set of `query_len`
               query vectors  ``(batch, query_len, head, dim)``
           attn_mask (bool Tensor): True = position needs attention
                   ``(batch, 1, query_len, key_len)``
           cache_seqlens: Absolute position of the first query when a KV
               cache is active. ``(batch,)``, uniform across the batch.
               Kept as a tensor so compiled and CUDA-graph decode can read it.
        Returns:
           (Tensor, Tensor):

           * output context vectors ``(batch, query_len, dim)``
           * Attention vector in heads ``(batch, head, query_len, key_len)``.
        """

        b, l, h, d = key.size()
        # GQA via SDPA's native enable_gqa avoids materializing the 8x head
        # expansion of K/V (the indexed-attention compact path relies on this).
        use_sdpa = (
            self.softcap is None
            and query.device.type != "cpu"
            and not return_attn
            and self.position_encoding_type not in [PositionEncodingType.Relative, PositionEncodingType.Alibi]
        )
        use_gqa = use_sdpa and self.heads_kv < self.heads
        if self.heads_kv < self.heads and not use_gqa:
            qh = query.size(2)
            # expand key on heads dimension when it's less than query heads (multi-query variant)
            key = key.view(b, l, -1, 1, d).repeat(1, 1, 1, qh // h, 1).view(b, l, qh, d)

            # expand value on heads dimension when it's less than query heads (multi-query variant)
            value = value.view(b, l, -1, 1, d).repeat(1, 1, 1, qh // h, 1).view(b, l, qh, d)

        # 2) When standard pos. enc. or rotary, use flash attention or SDPA
        if use_sdpa:

            # Apply pytorch scaled_dot_product_attention (expects b, h, l, d)
            attn_output = _sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                scale=self.scale,
                enable_gqa=use_gqa,
            )
            attn = None
        else:
            # Manual attention computation
            scale = self.dim_per_head**-0.5 if self.scale is None else self.scale

            # Scale Q before Q·Kᵀ (to prevent fp16 overflow)
            scores = torch.matmul(
                query.transpose(1, 2) * scale,
                key.transpose(1, 2).transpose(2, 3),
            )

            # Apply the cap before masking so blocked positions stay blocked.
            if self.softcap is not None:
                scores = self.softcap * torch.tanh(scores / self.softcap)

            # key.size(1) is the whole cache buffer once a cache exists, so query
            # positions come from cache_seqlens rather than from that length.
            query_offset = None if cache_seqlens is None else cache_seqlens[0]
            if self.relative_attention_bias is not None:
                relative_position_bucket = compute_bias(
                    query.size(1),
                    key.size(1),
                    self.is_decoder,
                    self.n_positions,
                    self.relative_positions_buckets,
                    device=key.device,
                    query_offset=query_offset,
                )
                values = self.relative_attention_bias(
                    relative_position_bucket
                )  # shape (query_length, key_length, num_heads)
                position_bias = values.permute([2, 0, 1]).unsqueeze(0)  # shape (1, num_heads, query_length, key_length)
                scores.add_(position_bias)

            elif self.relative_positions_embeddings is not None:
                key_len = key.size(1)
                # 1 or key_len x key_len, or (query_len, key_len) when offset is set
                if query_offset is None:
                    relative_positions_matrix = gen_relative_positions(
                        key_len,
                        self.n_positions,
                        device=key.device,
                    )
                else:
                    relative_positions_matrix = gen_relative_positions(
                        key_len,
                        self.n_positions,
                        device=key.device,
                        query_len=query.size(1),
                        query_offset=query_offset,
                    )
                #  1 or key_len x key_len x dim_per_head
                relations_keys = self.relative_positions_embeddings(relative_positions_matrix)
                scores.add_(relative_matmul(query.transpose(1, 2), relations_keys, True))
            elif self.position_encoding_type == PositionEncodingType.Alibi:
                scores = self.alibi(scores)

            scores = scores.float()

            if attn_mask is not None:
                if len(attn_mask.size()) == 2:
                    attn_mask = attn_mask[None, None, :, :]
                # not 100% necessary but expand to nb of heads
                # since now last dim of mask if max_length we need to slice
                attn_mask = attn_mask[..., : scores.size(3)].expand(-1, self.heads // self.parallel_gpu, -1, -1)

                # now mask and scores have the same shape
                scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)

            # 3) Apply attention dropout and compute context vectors.
            attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
            drop_attn = self.dropout(attn) if self.dropout_p > 0 else attn

            attn_output = torch.matmul(drop_attn, value.transpose(1, 2)).transpose(1, 2)

            if self.relative_positions_embeddings is not None:
                # We use the same embeddings for key and value
                relations_values = relations_keys
                attn_output.add_(relative_matmul(drop_attn, relations_values, False).transpose(1, 2))

        context = blhd_to_bld(attn_output)

        # Apply sigmoid gate if gated-query attention is enabled (Qwen3.5).
        # Gate is in heads*head_dim space (before output projection), matching HF implementation.
        if self.q_gating and hasattr(self, "_attn_gate"):
            context = context * self._attn_gate

        if self.kcache is not None:
            attn_output = self.final_linear(context)
        else:
            attn_output = self.maybe_ckpt(self.final_linear, context)

        if self.parallel_gpu > 1:
            # all_reduce is an inplace op - not easily backprop
            attn_output1 = attn_output.detach().clone()
            all_reduce(attn_output1)
            attn_output.copy_(attn_output1 + (attn_output - attn_output.detach()))

        return attn_output, attn


class SelfMHA(MultiHeadedAttention):
    def __init__(self, model_config, running_config=None, is_decoder: bool = True) -> None:
        self.position_encoding_type = model_config.position_encoding_type
        self.n_positions = model_config.n_positions
        super(SelfMHA, self).__init__(model_config, running_config, is_decoder)
        self.source_kv = None
        self.indexer = None
        if getattr(model_config, "indexed_attention", None) is not None:
            from .indexed_attention import GroupedKeyIndexer

            self.indexer = GroupedKeyIndexer(
                model_config.indexed_attention,
                model_config.hidden_size,
                model_config.layer_norm,
                model_config.norm_eps,
                self.rotary_interleave,
            )

    def project_source(self, source):
        """Merged attention shares K/V projections, but only target keys receive RoPE."""
        if self.fused_kvq:
            width = self.dim_per_head * self.heads_kv // self.parallel_gpu
            key, value = self.linear_kvq(source)[..., : 2 * width].chunk(2, dim=-1)
        else:
            key, value = self.linear_keys(source), self.linear_values(source)
        return self._prepare_source_kv(key, value)

    def _update_cache_w_inputs(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        cache_seqlens: Tensor,
        cache_slice: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compile-friendly cache update without graph breaks.

        key/value:
          prefill: (B, S, H, D)
          decode:  (B, 1, H, D)
        cache_seqlens: (B,) - current position for each sequence (assumed uniform)
        cache_slice: tensor of position indices to update
        """
        self.kcache[:, cache_slice, :, :] = key
        self.vcache[:, cache_slice, :, :] = value

        return (self.kcache, self.vcache, query)

    def forward(
        self,
        query: Tensor,
        attn_mask: Optional[Tensor] = None,
        return_attn: Optional[bool] = False,
        position_embeddings=None,
        cache_seqlens=None,
        cache_slice=None,
        pos_ids_2d=None,
        fixed_index_cache=False,
        source=None,
        source_mask=None,
    ) -> Tuple[Tensor, Tensor]:

        hidden = query
        key, value, query = super()._prepare_inputs(
            query,
            query,
            query,
            position_embeddings=position_embeddings,
            pos_ids_2d=pos_ids_2d,
        )
        if self.indexer is not None:
            from .indexed_attention import forward_indexed_attention

            return forward_indexed_attention(
                self,
                hidden,
                query,
                key,
                value,
                attn_mask=attn_mask,
                return_attn=return_attn,
                position_embeddings=position_embeddings,
                cache_seqlens=cache_seqlens,
                cache_slice=cache_slice,
                pos_ids_2d=pos_ids_2d,
                fixed_index_cache=fixed_index_cache,
            )

        if self.kcache is not None:
            # AMP can promote Q/K to FP32 in normalization or RoPE. Only cached decoding needs a cast.
            if query.dtype != value.dtype or key.dtype != value.dtype:
                query, key = query.to(value.dtype), key.to(value.dtype)

            if cache_slice is not None:
                # sdpa or manual attn
                key, value, query = self._update_cache_w_inputs(
                    query,
                    key,
                    value,
                    cache_seqlens=cache_seqlens,
                    cache_slice=cache_slice,
                )
            else:
                # Fast path with flash_attn_with_kvcache
                fp8_scales = getattr(self, "_fp8_kv_scales", None)
                if fp8_scales is not None:
                    from eole.modules.attention.fp8_kv import fp8_kv_attention, prefill

                    attention = fp8_kv_attention if query.size(1) <= 16 else prefill
                    context = attention(
                        query,
                        self.kcache,
                        self.vcache,
                        key,
                        value,
                        cache_seqlens,
                        self.dim_per_head**-0.5 if self.scale is None else self.scale,
                        *fp8_scales
                    )
                else:
                    context = self.flash_attn_with_kvcache(
                        query,
                        self.kcache[:, :, :, :],
                        self.vcache[:, :, :, :],
                        key,
                        value,
                        rotary_cos=None,
                        rotary_sin=None,
                        cache_seqlens=cache_seqlens,
                        cache_leftpad=self.cache_leftpad,
                        softmax_scale=self.scale,
                        softcap=self.softcap or 0.0,
                        causal=query.size(1) > 1,
                        rotary_interleaved=self.rotary_interleave,
                        window_size=self.window_size,
                    )
                context = blhd_to_bld(context)
                if self.q_gating and hasattr(self, "_attn_gate"):
                    context = context * self._attn_gate
                attn_output = self.final_linear(context)
                if self.parallel_gpu > 1:
                    # all_reduce is an inplace op - not easily backprop
                    attn_output1 = attn_output.detach().clone()
                    all_reduce(attn_output1)
                    attn_output.copy_(attn_output1 + (attn_output - attn_output.detach()))
                return attn_output, None

        elif attn_mask is not None:
            attn_mask = attn_mask[..., : key.size(1)]

        source_length = 0
        if source is not None or self.source_kv is not None:
            source_key, source_value = self.source_kv if self.source_kv is not None else self.project_source(source)
            key = torch.cat((key, source_key), dim=1)
            value = torch.cat((value, source_value), dim=1)
            source_length = source_key.size(1)
            shape = (query.size(0), 1, query.size(1), source_length)
            visible = attn_mask.new_ones(shape) if source_mask is None else ~source_mask.expand(shape)
            attn_mask = torch.cat((attn_mask.expand(*shape[:3], -1), visible), dim=-1)

        output, weights = super()._compute_attention(
            key,
            value,
            query,
            attn_mask=attn_mask,
            return_attn=return_attn,
            cache_seqlens=cache_seqlens,
        )
        if weights is not None and source_length:
            weights = weights[..., -source_length:]
        return output, weights


class ContextMHA(MultiHeadedAttention):
    def __init__(
        self,
        model_config,
        running_config=None,
    ) -> None:
        self.position_encoding_type = None
        self.n_positions = 0
        super().__init__(model_config, running_config, True, getattr(model_config, "cross_attention_hidden_size", None))

    def _prefill_cache(self, enc_out: Tensor):
        # this is called once in Transformer Decoder _init_cache
        key = self.linear_keys(enc_out)
        value = self.linear_values(enc_out)
        self.kcache, self.vcache = self._prepare_source_kv(key, value)

    def _prepare_inputs_w_cache(self, query: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        query = bld_to_blhd(self.linear_query(query), self.dim_per_head)
        if hasattr(self, "q_norm") and not self.qk_norm_post_rope:
            query = self.q_norm(query)
        return self.kcache, self.vcache, query

    def forward(
        self,
        key: Tensor,
        value: Tensor,
        query: Tensor,
        attn_mask: Optional[Tensor] = None,
        return_attn: Optional[bool] = False,
        cache_seqlens: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if self.kcache is not None:
            key, value, query = self._prepare_inputs_w_cache(query)
        else:
            key, value, query = super()._prepare_inputs(key, value, query)

        return super()._compute_attention(
            key,
            value,
            query,
            attn_mask=attn_mask,
            return_attn=return_attn,
            cache_seqlens=cache_seqlens,
        )
