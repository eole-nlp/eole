"""One transformer decoder layer.

This is the block the decoder stacks ``layers`` times, plus the MTP head reuses
through :class:`eole.modules.speculation.mtp.MTPHead`.
"""

import torch
import torch.nn as nn
from eole.modules.attention.multi_headed_attn import SelfMHA, ContextMHA
from eole.modules.mlp.transformer_mlp import MLP
from eole.modules.moe.moe import MoE
from eole.modules.gdn.layer import GatedDeltaNet
from eole.constants import LayerNorm
from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
from eole.decoders.decoder_graph import decoder_compile_guards


class TransformerDecoderLayer(nn.Module):
    """Single layer of a transformer decoder

    Args:
        decoder_config (eole.config.TransformerDecoderConfig): full decoder config
        running_config (TrainingConfig / InferenceConfig)
    """

    def __init__(self, decoder_config, idx: int, running_config=None):
        super(TransformerDecoderLayer, self).__init__()
        self.parallel_residual = decoder_config.parallel_residual
        self.shared_layer_norm = decoder_config.shared_layer_norm
        self.dropout_p = getattr(running_config, "dropout", [0.0])[0]
        self.full_context_alignment = decoder_config.full_context_alignment
        self.alignment_heads = decoder_config.alignment_heads
        self.ffn_layernorm = decoder_config.ffn_layernorm

        # Determine the layer type for hybrid architectures (e.g. Qwen3.5, Gemma4).
        layer_types = getattr(decoder_config, "layer_types", None)
        if layer_types is not None and idx < len(layer_types):
            self.layer_type = layer_types[idx]
        else:
            self.layer_type = "full_attention"

        self.attention_residual = self.ffn_residual = self.ngram_embedding = None
        residual_config = getattr(decoder_config, "gated_residual", None)
        if residual_config is not None:
            from eole.modules.gated_residual import GatedResidual

            self.attention_residual = GatedResidual(
                decoder_config.hidden_size, residual_config, decoder_config.norm_eps
            )
            self.ffn_residual = GatedResidual(decoder_config.hidden_size, residual_config, decoder_config.norm_eps)
        ngram_config = getattr(decoder_config, "ngram_embedding", None)
        if ngram_config is not None and idx in ngram_config.layers:
            from eole.modules.ngram_embedding import NgramEmbedding

            self.ngram_embedding = NgramEmbedding(
                ngram_config,
                decoder_config.hidden_size,
                residual_config.streams if residual_config is not None else 1,
                decoder_config.norm_eps,
            )
        self.block_residual = None
        if getattr(decoder_config, "layer_loop", None) is not None:
            from eole.modules.looped.looped_transformer import BlockResidualLayer

            self.block_residual = BlockResidualLayer(decoder_config, idx, running_config)
            self.self_attn = self.context_attn = None
            return

        # order of layers corresponds to forward flow of tensors
        self.input_layernorm = (
            nn.Identity()
            if self.attention_residual is not None
            else LayerNorm[decoder_config.layer_norm](decoder_config.hidden_size, eps=decoder_config.norm_eps)
        )

        if self.layer_type == "linear_attention":
            # Replace the standard self-attention with a GatedDeltaNet layer.
            self.linear_attn = GatedDeltaNet(decoder_config, layer_idx=idx)
            self.self_attn = None
            self.context_attn = None
        else:
            # For full_attention layers in Gemma4-style hybrid models, use a
            # modified config with global_head_dim / global_heads_kv / no sliding window.
            if self.layer_type == "full_attention" and getattr(decoder_config, "global_head_dim", None) is not None:
                update = {
                    "head_dim": getattr(decoder_config, "global_head_dim", None),
                    "heads_kv": getattr(decoder_config, "global_heads_kv", None),
                    "sliding_window": 0,
                }
                rope_config = getattr(decoder_config, "rope_config", None)
                if rope_config is not None:
                    rotary_dim_global = getattr(rope_config, "rotary_dim_global", 0)
                    if rotary_dim_global > 0:
                        new_rope_config = rope_config.model_copy(update={"rotary_dim": rotary_dim_global})
                        update["rope_config"] = new_rope_config
                attn_config = decoder_config.model_copy(update=update)
            else:
                attn_config = decoder_config
            self.self_attn = SelfMHA(
                attn_config,
                running_config=running_config,
            )
        self.merged_attention = getattr(decoder_config, "merged_attention", False)
        if decoder_config.with_cross_attn and not self.merged_attention:
            self.precontext_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )
            if self.ffn_layernorm:
                self.postcontext_layernorm = LayerNorm[decoder_config.layer_norm](
                    decoder_config.hidden_size, eps=decoder_config.norm_eps
                )
            context_config = decoder_config
            if decoder_config.cross_attn_heads_kv is not None:
                context_config = decoder_config.model_copy(update={"heads_kv": decoder_config.cross_attn_heads_kv})
            if self.ffn_layernorm and layer_types and self.layer_type == "full_attention":
                self.self_attn.window_size = (-1, -1)
            elif self.ffn_layernorm and decoder_config.sliding_window:
                self.self_attn.window_size = (decoder_config.sliding_window - 1, 0)
            self.context_attn = ContextMHA(context_config, running_config=running_config)
        else:
            self.context_attn = None

        self.dropout = nn.Dropout(self.dropout_p)

        if self.ffn_layernorm:
            self.pre_feedforward_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )
            self.post_feedforward_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )

        if decoder_config.parallel_residual and not decoder_config.shared_layer_norm:
            self.residual_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )
        if self.ffn_residual is None and (self.ffn_layernorm or not self.parallel_residual):
            self.post_attention_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )
        if decoder_config.num_experts > 0:
            if idx >= decoder_config.first_k_dense_replace:
                self.mlp = MoE(decoder_config, running_config)
            else:
                self.mlp = MLP(
                    decoder_config,
                    running_config=running_config,
                )
        else:
            self.mlp = MLP(
                decoder_config,
                running_config=running_config,
            )

        if self.layer_type == "linear_attention":
            self._forward = self._forward_residual
        elif self.ffn_layernorm:
            self._forward = self._forward_ffn_layernorm
        elif self.parallel_residual:
            self._forward = self._forward_parallel_residual
        elif self.context_attn:
            self._forward = self._forward_cross_attn
        else:
            self._forward = self._forward_residual

        # Positive opt-in for the two tested split-forward contracts. A new
        # decoder/attention implementation must explicitly support this API.
        self.supports_hybrid_graph = (
            type(self) is TransformerDecoderLayer
            and self.attention_residual is None
            and self.ngram_embedding is None
            and getattr(self.self_attn, "indexer", None) is None
            and self._forward.__func__ is TransformerDecoderLayer._forward_residual
            and type(self.mlp) is MoE
            and self.context_attn is None
            and self.dropout_p == 0
            and (
                (self.layer_type == "linear_attention" and type(self.linear_attn) is GatedDeltaNet)
                or (self.layer_type == "full_attention" and type(self.self_attn) is SelfMHA)
            )
        )

        self.compiled_shapes = set()
        self.hidden_size = decoder_config.hidden_size

        # Gemma4 per-layer scalar (initialized to 1 so it is a no-op for all other models).
        # In HF it is a registered buffer applied as `hidden_states *= self.layer_scalar`
        # at the very end of every decoder layer's forward pass.
        self.register_buffer("layer_scalar", torch.ones(1), persistent=True)

        if (
            EOLE_TORCH_COMPILE
            and EOLE_COMPILE_MODE in ["2", "3"]
            and self.attention_residual is None
            and self.ngram_embedding is None
            and getattr(self.self_attn, "indexer", None) is None
        ):
            self._forward_compile = torch.compile(
                self._forward_eager,
                fullgraph=True,
                dynamic=False,
                options={
                    "guard_filter_fn": decoder_compile_guards,
                    "triton.cudagraphs": EOLE_COMPILE_MODE == "2",
                },
            )

    def _compile_decoder(
        self,
        layer_in=None,
        enc_out=None,
        src_pad_mask=None,
        position_embeddings=None,
        cache_seqlens=None,
    ):
        if layer_in is not None:
            # assumes that _init_cache was before warmup and tiling along beam_size
            B = cache_seqlens.size(0)
            S = enc_out.size(1) if enc_out is not None else 0
            if (B, S) not in self.compiled_shapes:
                dummy_layer_in = torch.randn(B, 1, self.hidden_size, device=layer_in.device, dtype=layer_in.dtype)
                self._forward_compile(
                    dummy_layer_in,
                    enc_out=enc_out,
                    src_pad_mask=src_pad_mask,
                    position_embeddings=position_embeddings,
                    cache_seqlens=cache_seqlens,
                )
            self.compiled_shapes.add((B, S))

    def _forward_ffn_layernorm(self, layer_in, norm_layer_in, self_attn, attns, **kwargs):
        """Gemma style"""
        ff_in = layer_in + self.post_attention_layernorm(self_attn)
        if self.context_attn is not None:
            source = kwargs["enc_out"]
            mask = kwargs.get("src_pad_mask")
            context, attns = self.context_attn(
                source,
                source,
                self.precontext_layernorm(ff_in),
                attn_mask=None if mask is None else ~mask,
                return_attn=kwargs.get("return_attn", False),
                cache_seqlens=kwargs.get("cache_seqlens"),
            )
            ff_in = ff_in + self.dropout(self.postcontext_layernorm(context))
        ff_in2 = self.pre_feedforward_layernorm(ff_in)
        ff_in2 = self.mlp(ff_in2)
        layer_out = ff_in + self.post_feedforward_layernorm(ff_in2)
        layer_out = layer_out * self.layer_scalar
        return layer_out, attns

    def _forward_parallel_residual(self, layer_in, norm_layer_in, self_attn, attns, **kwargs):
        """Phi style"""
        enc_out = kwargs.pop("enc_out", None)
        src_pad_mask = kwargs.pop("src_pad_mask", None)
        return_attn = kwargs.pop("return_attn", False)
        self_attn.add_(layer_in)

        cache_seqlens = kwargs.pop("cache_seqlens", None)
        if self.context_attn:
            ctx_attn, attns = self.context_attn(
                enc_out,
                enc_out,
                norm_layer_in,
                # An all-valid source reaches us as None; without an explicit
                # mask SDPA can pick the Flash kernel for every decode step.
                attn_mask=None if src_pad_mask is None else ~src_pad_mask,
                return_attn=return_attn,
                cache_seqlens=cache_seqlens,
            )
            self_attn = self_attn + ctx_attn
        if not self.shared_layer_norm:
            ff_in = self.residual_layernorm(layer_in)
        else:
            ff_in = norm_layer_in

        return self_attn + self.mlp(ff_in), attns

    def _forward_cross_attn(self, layer_in, norm_layer_in, self_attn, attns, **kwargs):
        """EncoderDecoder style"""
        enc_out = kwargs.pop("enc_out", None)
        src_pad_mask = kwargs.pop("src_pad_mask", None)
        return_attn = kwargs.pop("return_attn", False)
        cache_seqlens = kwargs.pop("cache_seqlens", None)
        self_attn.add_(layer_in)
        norm_query = self.precontext_layernorm(self_attn)
        ctx_attn, attns = self.context_attn(
            enc_out,
            enc_out,
            norm_query,
            # An all-valid source reaches us as None; without an explicit
            # mask SDPA can pick the Flash kernel for every decode step.
            attn_mask=None if src_pad_mask is None else ~src_pad_mask,
            return_attn=return_attn,
            cache_seqlens=cache_seqlens,
        )
        if self.dropout_p > 0:
            ctx_attn = self.dropout(ctx_attn)
        self_attn = self_attn + ctx_attn

        ff_in = self.post_attention_layernorm(self_attn)
        # we apply residual with un-normed
        return self_attn + self.mlp(ff_in), attns

    def _prepare_feed_forward(self, layer_in, attention):
        """Residual/norm math shared by ordinary and split execution."""
        attention.add_(layer_in)
        return attention, self.post_attention_layernorm(attention)

    def _finish_feed_forward(self, residual, update):
        return residual + update

    def _forward_residual(self, layer_in, norm_layer_in, self_attn, attns, **kwargs):
        """Sequential residual layout, for regular attention and GatedDeltaNet."""
        residual, ff = self._prepare_feed_forward(layer_in, self_attn)
        return self._finish_feed_forward(residual, self.mlp(ff)), attns

    def _hybrid_states(self):
        """Mutable state captured by the explicitly supported attention layout."""
        if self.layer_type == "linear_attention":
            return self.linear_attn.conv_state, self.linear_attn.recurrent_state
        attention = self.self_attn
        return attention.kcache, attention.vcache, attention.cache_leftpad

    def _hybrid_prefix(self, layer_in, **kwargs):
        _, attention, _ = self._self_attention(layer_in, **kwargs)
        residual, ff = self._prepare_feed_forward(layer_in, attention)
        weights, ids = self.mlp.route(ff.view(-1, ff.shape[-1]))
        return residual, ff, weights, ids

    def _hybrid_suffix(self, residual, ff, routed):
        update = self.mlp.combine(ff, routed.view_as(ff))
        return self._finish_feed_forward(residual, update)

    def forward(self, layer_in, **kwargs):
        if (
            self.block_residual is not None
            or self.attention_residual is not None
            or self.ngram_embedding is not None
            or getattr(self.self_attn, "indexer", None) is not None
        ):
            return self._forward_eager(layer_in, **kwargs)
        hybrid_graph = getattr(self, "_hybrid_graph", None)
        if hybrid_graph is not None and hybrid_graph.allowed(layer_in, kwargs):
            return hybrid_graph(layer_in, **kwargs)
        if layer_in.size(1) > 1:
            # prefill or training no compile
            return self._forward_eager(layer_in, **kwargs)
        if EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE in ["2", "3"]:
            if getattr(self, "_use_bound_graph", False):
                if not hasattr(self, "_forward_bound_compile"):
                    self._forward_bound_compile = torch.compile(
                        self._forward_bound_eager,
                        fullgraph=True,
                        dynamic=False,
                        options={
                            "guard_filter_fn": decoder_compile_guards,
                            "triton.cudagraphs": False,
                        },
                    )
                return self._forward_bound_compile(layer_in, **kwargs)
            return self._forward_compile(layer_in, **kwargs)

        return self._forward_eager(layer_in, **kwargs)

    def _forward_bound_eager(self, layer_in, **kwargs):
        return self._forward_eager(layer_in, **kwargs)

    def _forward_eager(self, layer_in, **kwargs):
        """
        Args:
            layer_in (Tensor):
                Input hidden states of shape
                ``(batch_size, tgt_len, hidden_size)``.

            **kwargs:
                enc_out (Tensor, optional):
                    Encoder outputs.
                src_pad_mask (Tensor, optional):
                    Source padding mask.
                attn_mask (Tensor, optional):
                    Attention mask.
                return_attn (bool):
                    Whether to return attention weights.

        Returns:
            (Tensor, Tensor):

            * layer_out:
                Output hidden states of shape
                ``(batch_size, tgt_len, hidden_size)``.

            * attns:
                Attention weights of shape
                ``(batch_size, num_heads, tgt_len, src_len)``,
                or ``None``.
        """

        if self.block_residual is not None:
            state, positions, cache, messages, fast = kwargs["visit_state"]
            return self.block_residual(layer_in, state.blocks, positions, cache, messages, fast_decode=fast), None
        if self.ngram_embedding is not None:
            layer_in = layer_in + self.ngram_embedding(
                layer_in,
                kwargs["token_ids"],
                kwargs.get("cache_seqlens") is not None,
                staged_features=kwargs.get("ngram_features"),
            )
        if self.attention_residual is not None:
            mixed, weights = self.attention_residual(layer_in)
            _, attention, attns = self._self_attention(mixed, **kwargs)
            if self.attention_residual._can_fuse(layer_in):
                # Fuse the attention residual add with the FFN residual's grouped
                # norm; keep the raw add for the layer's final residual.
                residual, normed = self.attention_residual.norm_add(
                    layer_in, attention, weights, self.ffn_residual.norm
                )
                mixed, weights = self.ffn_residual._forward_normed(normed)
            else:
                residual = self.attention_residual.add(layer_in, attention, weights)
                mixed, weights = self.ffn_residual(residual)
            return self.ffn_residual.add(residual, self.mlp(mixed), weights), attns
        norm_layer_in, self_attn, attns = self._self_attention(layer_in, **kwargs)
        return self._forward(layer_in, norm_layer_in, self_attn, attns, **kwargs)

    def _self_attention(self, layer_in, **kwargs):
        """Attention phase, shared with the hybrid decoder's GPU graph."""
        attn_mask = kwargs.get("attn_mask", None)
        return_attn = kwargs.get("return_attn", False)
        position_embeddings = kwargs.get("position_embeddings", None)
        cache_seqlens = kwargs.get("cache_seqlens", None)
        cache_slice = kwargs.get("cache_slice", None)
        pos_ids_2d = kwargs.get("pos_ids_2d", None)
        norm_layer_in = self.input_layernorm(layer_in)

        if self.layer_type == "linear_attention":
            self_attn = self.linear_attn(norm_layer_in, attn_mask=attn_mask)
            attns = None
        else:
            self_attn, attns = self.self_attn(
                norm_layer_in,
                attn_mask=attn_mask,
                return_attn=return_attn,
                position_embeddings=position_embeddings,
                cache_seqlens=cache_seqlens,
                cache_slice=cache_slice,
                pos_ids_2d=pos_ids_2d,
                **(
                    {"source": kwargs.get("enc_out"), "source_mask": kwargs.get("src_pad_mask")}
                    if self.merged_attention
                    else {}
                ),
                **({"fixed_index_cache": True} if kwargs.get("fixed_index_cache") else {}),
            )

        if self.dropout_p > 0:
            self_attn = self.dropout(self_attn)

        return norm_layer_in, self_attn, attns

    def get_attn_align(self, layer_in, **kwargs):
        """:cite:`garg2019jointly`."""
        if self.layer_type == "linear_attention":
            return None
        attns = kwargs.pop("attns", None)
        if self.full_context_alignment:
            # return _, (B, Q_len, K_len)
            _, attns = self.forward(layer_in, **kwargs)
        if attns is None:
            return None
        if self.alignment_heads > 0:
            attns = attns[:, : self.alignment_heads, :, :].contiguous()
        # layer average attention across heads, get ``(B, Q, K)``
        # Case 1: no full_context, no align heads -> layer avg baseline
        # Case 2: no full_context, 1 align heads -> guided align
        # Case 3: full_context, 1 align heads -> full cte guided align
        attn_align = attns.mean(dim=1)

        return attn_align

    def update_dropout(self, dropout, attention_dropout):
        if self.self_attn is not None:
            self.self_attn.update_dropout(attention_dropout)
        if self.context_attn:
            self.context_attn.update_dropout(attention_dropout)
        self.mlp.update_dropout(dropout)
        self.dropout.p = dropout
