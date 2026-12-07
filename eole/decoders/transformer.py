"""
Implementation of "Attention is All You Need" Transformer Decoder
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
from eole.decoders.decoder import DecoderBase
from eole.modules.attention.multi_headed_attn import SelfMHA, ContextMHA
from eole.modules.mlp.transformer_mlp import MLP
from eole.modules.moe.moe import MoE
from eole.modules.ngram_embedding import NgramStager
from eole.modules.gdn.gated_delta_net import GatedDeltaNet
from eole.modules.attention.rope import build_rope
from eole.modules.attention.prefill_cache import PrefillCache
from eole.constants import LayerNorm, PositionEncodingType
from eole import EOLE_TORCH_COMPILE, EOLE_COMPILE_MODE
from eole.ops import _FLASH_ATTN_AVAILABLE
from eole.utils.decoder_graph import decoder_compile_guards


def _prefill_chunk_length(decoder):
    if getattr(decoder, "layer_schedule", None) is not None:
        return min(decoder.sliding_window, decoder.prefill_chunk_size or 128)
    return decoder.sliding_window if decoder.sliding_window > 0 else decoder.prefill_chunk_size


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
        if decoder_config.with_cross_attn:
            self.precontext_layernorm = LayerNorm[decoder_config.layer_norm](
                decoder_config.hidden_size, eps=decoder_config.norm_eps
            )
            self.context_attn = ContextMHA(
                decoder_config,
                running_config=running_config,
            )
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
        kwargs.pop("return_attn", None)
        ff_in = layer_in + self.post_attention_layernorm(self_attn)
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
                attn_mask=~src_pad_mask,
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
            attn_mask=~src_pad_mask,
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


class TransformerDecoder(DecoderBase):
    """The Transformer decoder from "Attention is All You Need"
    :cite:`DBLP:journals/corr/VaswaniSPUJGKP17`

    Args:
        decoder_config (eole.config.TransformerDecoderConfig): full encoder config
        running_config (TrainingConfig / InferenceConfig)
    """

    def __init__(
        self,
        decoder_config,
        running_config=None,
    ):
        super(TransformerDecoder, self).__init__()
        self.alignment_layer = decoder_config.alignment_layer
        self.with_cross_attn = decoder_config.with_cross_attn
        self.sliding_window = decoder_config.sliding_window
        context_length = getattr(running_config, "context_length", 0) or 0
        _model_max_pos = getattr(decoder_config, "max_position_embeddings", 8192) or 8192
        if context_length > _model_max_pos:
            raise ValueError(
                f"context_length ({context_length}) exceeds the model's "
                f"max_position_embeddings ({_model_max_pos}). "
                "Reduce context_length to be within the model's capacity."
            )
        self.kvcache_maxsize = context_length if context_length > 0 else _model_max_pos
        self.rope = build_rope(decoder_config, ctx_len=self.kvcache_maxsize)
        if hasattr(decoder_config, "rope_config") and getattr(decoder_config.rope_config, "interleave_local", 0) > 0:
            self.rope_local = build_rope(decoder_config, variant="local", ctx_len=self.kvcache_maxsize)
        else:
            self.rope_local = None
        self.interleave_local = getattr(decoder_config.rope_config, "interleave_local", 0) or 1
        self.transformer_layers = nn.ModuleList(
            [
                TransformerDecoderLayer(
                    decoder_config,
                    running_config=running_config,
                    idx=i,
                )
                for i in range(decoder_config.layers)
            ]
        )
        residual_config = getattr(decoder_config, "gated_residual", None)
        self.has_indexed_attention = getattr(decoder_config, "indexed_attention", None) is not None
        self.requires_token_ids = getattr(decoder_config, "ngram_embedding", None) is not None
        self.has_extended_cache = self.has_indexed_attention or self.requires_token_ids
        graph_requested = getattr(running_config, "extended_decode_cuda_graph", False)
        if graph_requested is None:
            graph_requested = (
                self.has_indexed_attention
                and context_length > 0
                and not getattr(running_config, "dynamic_shapes", False)
                and torch.version.cuda is not None
                and bool(getattr(running_config, "gpu_ranks", ()))
                and getattr(running_config, "parallel_gpu", 1) == 1
                and not getattr(running_config, "self_speculative_decoding", False)
            )
        self.extended_decode_cuda_graph = graph_requested
        self._extended_graph = None
        self._extended_sampler = None
        self._extended_prepared = False
        self.ngram_stager = NgramStager.for_decoder(self.transformer_layers)
        if self.extended_decode_cuda_graph and (
            not self.has_indexed_attention or not context_length or getattr(running_config, "dynamic_shapes", False)
        ):
            raise ValueError("Extended decode graphs require indexed attention and an explicit fixed context length")
        self.residual_mixer = None
        if residual_config is not None:
            from eole.modules.gated_residual import GatedResidual

            self.residual_mixer = GatedResidual(
                decoder_config.hidden_size, residual_config, decoder_config.norm_eps, inject=False
            )
        self.layer_norm = (
            nn.Identity()
            if self.residual_mixer is not None
            else LayerNorm[decoder_config.layer_norm](decoder_config.hidden_size, eps=decoder_config.norm_eps)
        )
        self.LM_type = getattr(decoder_config, "LM_type", "causal")
        self.has_linear_attn = any(
            getattr(layer, "layer_type", "full_attention") == "linear_attention" for layer in self.transformer_layers
        )
        self.has_sliding_attn = any(
            getattr(layer, "layer_type", "") == "sliding_attention" for layer in self.transformer_layers
        )
        self.self_attn_backend = getattr(running_config, "self_attn_backend", "flash")
        self.position_encoding_type = decoder_config.position_encoding_type
        self.flash = False
        self.dynamic_shapes = getattr(running_config, "dynamic_shapes", None)
        if self.dynamic_shapes is None:
            self.dynamic_shapes = not self.extended_decode_cuda_graph and (
                self.has_extended_cache or not EOLE_TORCH_COMPILE
            )
        self.left_pad_attn_mask = None
        self.position_indices = None
        self.cache_seqlens = None
        self.hidden_size = decoder_config.hidden_size
        self.compiled_shapes = set()
        self._decode_graph = None
        self._verify_graph = None
        self._verify_buffer_signature = None
        self._graph_parallel_gpu = getattr(running_config, "parallel_gpu", 1)
        self._full_chunk_verifier = EOLE_COMPILE_MODE == "0" and self._graph_parallel_gpu == 1
        self._cached_verifier = None
        cache = getattr(running_config, "speculative_verifier_cache", "auto")
        if cache == "auto":
            cache = os.environ.get("EOLE_VERIFIER_CACHE_DIR") or str(
                Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "eole/verifiers"
            )
        self._verifier_cache_directory = cache
        self._verifier_cache_config = {
            "decoder": decoder_config.model_dump(),
            "context_length": self.kvcache_maxsize,
            "running": {
                key: getattr(running_config, key, None)
                for key in (
                    "fuse_kvq",
                    "fuse_gate",
                    "fp8_backend",
                    "quant_type",
                    "w_bit",
                    "group_size",
                    "autoround_sym",
                    "autoround_packing_format",
                    "quant_layers",
                    "quant_exclude_modules",
                    "self_attn_backend",
                    "prefill_chunk_size",
                )
            },
        }
        # A fused layout follows the resolved tri-state flag, so "auto" must not
        # key the same cache entry for decoders that resolve it differently.
        from eole.config.inference import resolve_auto_flag

        for key in ("fuse_kvq", "fuse_gate", "fuse_decode_gemv"):
            self._verifier_cache_config["running"][key] = resolve_auto_flag(
                getattr(running_config, key, None), auto=self.extended_decode_cuda_graph
            )
        self._graph_capture_timeout = getattr(running_config, "timeout", 60)
        self._graph_capture_coordinator = None
        self._decode_graph_enabled = (
            not self.has_extended_cache
            and self.residual_mixer is None
            and EOLE_TORCH_COMPILE
            and EOLE_COMPILE_MODE in ("0", "2")
        )
        self._speculative_forward = False
        self._saved_visits = None

        # Chunked prefill configuration.
        # When sliding_window > 0 the window size is the natural chunk boundary;
        # prefill_chunk_size provides a separate knob for non-sliding-window models.
        self.prefill_chunk_size = getattr(running_config, "prefill_chunk_size", 0)

        # Prefill KV cache: stores per-chunk KV tensors on CPU so that
        # repeated prompt prefixes can be served without recomputation.
        prefill_cache_size = getattr(running_config, "prefill_cache_size", 0)
        self._prefill_cache = (
            PrefillCache(max_entries=prefill_cache_size)
            if prefill_cache_size > 0 and not self.has_extended_cache
            else None
        )

        self.layer_schedule = None
        self.uses_layer_loop = getattr(decoder_config, "layer_loop", None) is not None
        self._visit_caches = None
        if self.uses_layer_loop:
            from eole.modules.looped.looped_transformer import LoopedLayerSchedule

            self.layer_schedule = LoopedLayerSchedule(decoder_config)
            self._prefill_cache = None
            self._loop_cache_capacity = None
            self._fixed_visits = False
            self._loop_graph_supported = False
        self._disable_cache()

        if (
            self.layer_schedule is None
            and not self.has_extended_cache
            and self.residual_mixer is None
            and EOLE_TORCH_COMPILE
            and EOLE_COMPILE_MODE in ["0", "1"]
        ):
            self._forward_compile = torch.compile(
                self._forward_eager,
                fullgraph=True,
                dynamic=False,
                options={
                    "guard_filter_fn": decoder_compile_guards,
                    "triton.cudagraphs": EOLE_COMPILE_MODE == "0",
                },
            )

    def prepare_looped_inference(self, config):
        """Prepare shared weights once, before any graph captures use their storage."""
        if (
            config.parallel_gpu != 1
            or config.batch_size != 1
            or config.beam_size != 1
            or config.prefill_cache_size != 0
            or config.kv_cache_dtype != "native"
            or config.dense_quantization != "none"
            or config.vocabulary_quantization != "none"
            or getattr(config, "dflash2_model", None) is not None
        ):
            raise ValueError(
                "Looped inference requires batch_size=1, beam_size=1, one device, native weights and KV precision, "
                "no persistent prefill cache or external drafter"
            )
        native_fp4 = config.block_float_expert_backend == "native_fp4"
        first = self.transformer_layers[0].block_residual.attention.output.weight
        if native_fp4:
            from eole.ops import _CPP_OPS_AVAILABLE

            if (
                first.device.type != "cuda"
                or first.dtype != torch.bfloat16
                or torch.version.cuda is None
                or torch.cuda.get_device_capability(first.device)[0] != 12
                or not _CPP_OPS_AVAILABLE
                or config.moe_expert_backend != "resident"
            ):
                raise ValueError(
                    "native_fp4 experts require Blackwell CUDA (SM120/121), BF16 compute, "
                    "resident experts and routing ops"
                )
        self._loop_graph_supported = (
            self._decode_graph_enabled
            and first.device.type == "cuda"
            and first.dtype == torch.bfloat16
            and torch.version.cuda is not None
            and torch.cuda.get_device_capability(first.device) >= (8, 9)
        )
        native_kernels = self._loop_graph_supported and torch.cuda.get_device_capability(first.device) >= (9, 0)
        with torch.no_grad():
            self.layer_schedule.prepare()
            self.layer_norm.float()
            fused_attention = (
                self._loop_graph_supported
                and config.relative_attention_backend == "fused"
                and torch.cuda.get_device_capability(first.device)[0] == 12
            )
            for layer in self.transformer_layers:
                layer.block_residual.prepare(self._loop_graph_supported)
                experts = layer.block_residual.moe.experts
                experts.native_fp4 = native_fp4 and experts.gate_up.nvfp4
                layer.block_residual.attention.fused_attention_decode = fused_attention
                if native_kernels:
                    from eole.modules.looped.decode_kernels import EoleDecodeKernels, RoutedEoleExperts

                    kernels = EoleDecodeKernels()
                    block = layer.block_residual
                    block.attention.kernels = kernels
                    block.moe.decode_experts = RoutedEoleExperts(block.moe)
                    if block.controllers is not None:
                        block.controllers.kernels = kernels
                        block.controllers.down = block.controllers.down.to(torch.bfloat16)
                        block.controllers.up = block.controllers.up.to(torch.bfloat16)
        if not self.prefill_chunk_size and self.grouped_expert_prefill:
            self.prefill_chunk_size = 512

    @property
    def grouped_expert_prefill(self):
        if not self.uses_layer_loop:
            return False
        layer = self.transformer_layers[0].block_residual
        return layer.attention.output.weight.dtype == torch.bfloat16 and layer.moe.experts._grouped_prefill

    @property
    def loop_verifier_graph_supported(self):
        return self.uses_layer_loop and self._loop_graph_supported and self.grouped_expert_prefill

    def _compile_decoder(
        self, emb=None, enc_out=None, src_pad_mask=None, tgt_pad_mask=None, fn_tile=None, return_attn=False
    ):
        if self.has_extended_cache or self.residual_mixer is not None:
            return
        if emb is not None and self._can_replay_decoder(
            emb,
            {
                "enc_out": enc_out,
                "src_pad_mask": src_pad_mask,
                "tgt_pad_mask": tgt_pad_mask,
                "return_attn": return_attn,
            },
            for_warmup=True,
        ):
            # Compile the bound decode program during reported warmup, without
            # capturing a graph or creating a legacy graph-tree manager. The
            # first real prefill reinitializes these temporary caches. Capture
            # still uses real tokens, so recurrent state advances only once.
            # MTP warms its verifier separately and does not need this program.
            if getattr(self, "_decode_graph_request_allowed", False):
                dummy_emb = torch.zeros(
                    self.cache_seqlens.size(0), 1, self.hidden_size, device=emb.device, dtype=emb.dtype
                )
                dummy_pad_mask = torch.zeros(dummy_emb.size(0), 1, 1, device=emb.device, dtype=torch.bool)
                self._replay_decoder(dummy_emb, {"tgt_pad_mask": dummy_pad_mask}, capture=False)
            return

        if emb is not None and tgt_pad_mask is not None:
            B = self.cache_seqlens.size(0)
            S = enc_out.size(1) if enc_out is not None else 0
            if (B, S) not in self.compiled_shapes:
                dummy_emb = torch.randn(B, 1, self.hidden_size, device=emb.device, dtype=emb.dtype)
                dummy_pad_mask = torch.zeros((B, 1), dtype=torch.bool, device=emb.device).unsqueeze(1)
                self._forward_compile(
                    dummy_emb,
                    enc_out=enc_out,
                    src_pad_mask=src_pad_mask,
                    tgt_pad_mask=dummy_pad_mask,
                )
                self.compiled_shapes.add((B, S))

    def init_state(self, **kwargs):
        """Initialize decoder state."""
        pass

    def map_state(self, fn):
        self._reset_decode_graph()
        if self.left_pad_attn_mask is not None:
            self.left_pad_attn_mask = fn(self.left_pad_attn_mask)
        if self.cache_seqlens is not None:
            self.cache_seqlens = fn(self.cache_seqlens)
        if getattr(self, "layer_schedule", None) is not None:
            if self._visit_caches is not None:
                for state in self._visit_caches:
                    if state.key is not None:
                        state.key, state.value = fn(state.key), fn(state.value)
                    state.conv = {name: fn(value) for name, value in state.conv.items()}
            return
        for layer in self.transformer_layers:
            if layer.layer_type == "linear_attention":
                if layer.linear_attn.conv_state is not None:
                    layer.linear_attn.conv_state = fn(layer.linear_attn.conv_state)
                    layer.linear_attn.recurrent_state = fn(layer.linear_attn.recurrent_state)
            else:
                if self.with_cross_attn:
                    if layer.context_attn.kcache is not None:
                        layer.context_attn.kcache = fn(layer.context_attn.kcache)
                        layer.context_attn.vcache = fn(layer.context_attn.vcache)
                if layer.self_attn.kcache is not None:
                    layer.self_attn.kcache = fn(layer.self_attn.kcache)
                    layer.self_attn.vcache = fn(layer.self_attn.vcache)
                if layer.self_attn.cache_leftpad is not None:
                    layer.self_attn.cache_leftpad = fn(layer.self_attn.cache_leftpad)

    def update_dropout(self, dropout, attention_dropout):
        for layer in self.transformer_layers:
            layer.update_dropout(dropout, attention_dropout)

    def _causal_attn_mask(self, tgt_pad_mask, prefix_len=None, use_sliding_window=True):
        B, _, seq_len = tgt_pad_mask.size()
        device = tgt_pad_mask.device
        MAX_T = seq_len if (self.training or self.dynamic_shapes) else self.kvcache_maxsize

        # Add triangular future_mask and pad_mask, result mask in (B, T, T).
        future_mask = torch.tril(
            torch.ones((MAX_T, MAX_T), device=tgt_pad_mask.device, dtype=torch.bool),
            diagonal=0,
        )
        if use_sliding_window and self.sliding_window > 0:
            # Use "- sliding_window + 1" to match the chunked-prefill path
            # (_chunk_attn_mask: k >= q - sliding_window + 1) and the single-step
            # decoding path (start = current_step - sliding_window + 1), giving a
            # window of exactly sliding_window tokens (not sliding_window + 1).
            future_mask = future_mask.triu_(-(self.sliding_window - 1))

        future_mask = future_mask.unsqueeze(0).expand(B, -1, -1)  # (B, MAX_T, MAX_T)
        future_mask = future_mask[:, :seq_len, :]  # (B, seq_len, MAX_T)

        if self.LM_type == "prefix" and prefix_len is not None:
            idx = torch.arange(MAX_T, device=device)
            block = (idx.view(1, MAX_T, 1) < prefix_len.view(B, 1, 1)) & (
                idx.view(1, 1, MAX_T) < prefix_len.view(B, 1, 1)
            )
            future_mask = torch.where(block, torch.ones_like(future_mask), future_mask)

        tgt_pad_mask_full = torch.zeros((B, MAX_T), dtype=torch.bool, device=device)
        tgt_pad_mask_full[:, :seq_len] = tgt_pad_mask[:, 0, :].bool()
        tgt_pad_mask_full = tgt_pad_mask_full[:, None, :]  # (B, 1, MAX_T)
        attn_mask = future_mask & ~tgt_pad_mask_full  # True = attend, False = pad

        return attn_mask.unsqueeze(1)  # (B, 1, seq_len, MAX_T)

    def _update_causal_mask(self, attn_mask, image_locations, k_image_locations=None):
        """Update attn_mask so that image tokens can attend to other image tokens.

        Args:
            attn_mask (Tensor): ``(B, 1, q_len, k_len)`` bool mask, True = attend.
            image_locations (Tensor): ``(B, q_len)`` bool, True = image token in
                the query sequence.
            k_image_locations (Tensor, optional): ``(B, k_loc_len)`` bool, True =
                image token in the key sequence.  ``k_loc_len`` must satisfy
                ``k_loc_len <= k_len``.  When ``None`` (the default), defaults to
                ``image_locations`` — the square-mask case used during training
                where query and key sequences are identical.

        Returns:
            Tensor: updated ``attn_mask`` with image-to-image positions forced to
                ``True``.
        """
        B, _, q_len, k_len = attn_mask.shape
        device = attn_mask.device

        if k_image_locations is None:
            k_image_locations = image_locations

        is_q_img = image_locations  # (B, q_len)
        is_k_img = k_image_locations  # (B, k_loc_len)
        k_loc_len = is_k_img.size(1)

        # (B, q_len, k_loc_len): True where both tokens are image tokens
        img_block = is_q_img.unsqueeze(2) & is_k_img.unsqueeze(1)

        # Place into a (B, 1, q_len, k_len) mask, padding the remaining key
        # positions (positions k_loc_len..k_len-1) with False.  This handles
        # the training case where k_len == MAX_T >= seq_len == k_loc_len.
        full_mask = torch.zeros((B, 1, q_len, k_len), dtype=torch.bool, device=device)
        full_mask[:, :, :, :k_loc_len] = img_block.unsqueeze(1)

        return attn_mask | full_mask

    def _chunk_attn_mask(self, chunk_size, current_step, tgt_pad_mask, prefix_len=None, use_sliding_window=True):
        """Create an absolute-position attention mask for a prefill chunk.

        Handles positional/causal masking only.  Image-token type masking is
        applied separately via ``_update_causal_mask`` in ``_forward_eager``.

        Used for all chunks during prefill when a KV cache is present (both
        ``current_step == 0`` for the first chunk and ``current_step > 0`` for
        subsequent ones).  Building the mask with explicit absolute positions
        ensures the key dimension always equals ``cache_len_tgt`` regardless of
        chunk size, and avoids device-to-host syncs that would arise from
        comparing a 0-d CUDA ``current_step`` tensor to a Python scalar.

        Args:
            chunk_size (int): number of query tokens in this chunk.
            current_step (int or Tensor): absolute position of the first query
                token.  A 0-d scalar tensor (``self.cache_seqlens[0]``) or a
                plain Python ``int`` are both accepted; all arithmetic remains
                on-device to avoid unnecessary host synchronisation.
            tgt_pad_mask (Tensor): target padding mask ``(B, 1, chunk_size)``,
                True = padding token.
            prefix_len (Tensor, optional): ``(B,)`` int tensor with per-batch
                prefix lengths.  When provided and ``self.LM_type == "prefix"``
                prefix tokens are allowed to attend bidirectionally to every
                other prefix token, mirroring the logic of
                ``_causal_attn_mask``.
            use_sliding_window (bool): Whether to apply the sliding window
                constraint.  Pass ``False`` to get a full causal mask (used
                for full_attention layers in hybrid models like Gemma4).

        Returns:
            Tensor: boolean mask ``(B, 1, chunk_size, cache_len_tgt)``,
                True = position can be attended to.
        """
        B = tgt_pad_mask.size(0)
        device = tgt_pad_mask.device
        cache_len = self.cache_len_tgt

        # Absolute positions of each query token: shape (chunk_size, 1)
        q_pos = (current_step + torch.arange(chunk_size, device=device)).view(-1, 1)
        # Absolute positions of each cached key: shape (1, cache_len)
        k_pos = torch.arange(cache_len, device=device).view(1, -1)

        # Causal constraint: key position must not exceed query position
        mask = k_pos <= q_pos  # (chunk_size, cache_len)

        if use_sliding_window and self.sliding_window > 0:
            # Sliding window: key position must be within the window.
            # Use "- sliding_window + 1" to match the single-step decoding path
            # (start = current_step - sliding_window + 1), giving a window of
            # exactly sliding_window tokens (not sliding_window + 1).
            window_start = q_pos - self.sliding_window + 1
            mask = mask & (k_pos >= window_start)

        # Apply prefix-LM mask: prefix tokens attend to each other
        # bidirectionally regardless of the causal / sliding-window constraint.
        if self.LM_type == "prefix" and prefix_len is not None:
            plen = prefix_len.view(B, 1, 1)  # (B, 1, 1)
            # q_pos: (chunk_size, 1) -> (1, chunk_size, 1) for broadcasting
            # k_pos: (1, cache_len)  -> (1, 1, cache_len) for broadcasting
            q_in_prefix = q_pos.view(1, chunk_size, 1) < plen  # (B, chunk_size, 1)
            k_in_prefix = k_pos.view(1, 1, cache_len) < plen  # (B, 1, cache_len)
            # Guard: only allow the prefix bidirectional bonus for key positions
            # that have already been written to the KV cache by this chunk.
            # Positions k >= current_step + chunk_size are uninitialized and
            # must remain blocked, even if they fall inside the prefix.
            # Shape: (1, cache_len) — broadcasts over the (B, chunk_size) dims.
            filled_k = k_pos < (current_step + chunk_size)  # (1, cache_len)
            # (chunk_size, cache_len) | (B, chunk_size, cache_len) = (B, chunk_size, cache_len)
            mask = mask.unsqueeze(0) | (q_in_prefix & k_in_prefix & filled_k)
        else:
            mask = mask.unsqueeze(0)  # (1, chunk_size, cache_len) for broadcast below

        # Apply the left-padding mask stored from _init_cache:
        # left_pad_attn_mask[b, j] is True when position j is not a pad token.
        # left_pad_attn_mask unsqueeze(1) is (B, 1, cache_len);
        # broadcasts with mask (B or 1, chunk_size, cache_len).
        mask = mask & self.left_pad_attn_mask[:, :cache_len].unsqueeze(1)
        # mask is now (B, chunk_size, cache_len)

        return mask.unsqueeze(1)  # (B, 1, chunk_size, cache_len)

    def _forward_chunked_prefill(self, emb, src_ids=None, **kwargs):
        """Process a long prefill sequence in chunks.

        When ``sliding_window > 0`` and the input sequence is longer than the
        window, processing the full sequence as a single forward pass would
        allow early tokens to attend to positions they cannot see during
        generation.  When ``prefill_chunk_size > 0`` (and no sliding window is
        active), this method is also used to split long prompts so that their
        KV computations can be cached and reused across requests.

        The sequence is split into consecutive chunks of ``chunk_size`` tokens
        (the last chunk may be shorter) and ``_forward_eager`` is run on each
        chunk so that every token attends only to the positions inside its
        causal window.

        When a :class:`~eole.modules.attention.prefill_cache.PrefillCache` is attached to
        this decoder (``self._prefill_cache is not None``), the output embeddings
        and per-layer state tensors for each chunk are cached on CPU.  On
        subsequent calls whose token prefix produces the same rolling hash, the
        cached data is restored directly into the running cache buffers so that
        the transformer forward pass is skipped entirely for those chunks.

        **What is cached per layer:**

        * Standard attention layers: position-indexed KV slices
          ``(kcache[b, start:end], vcache[b, start:end])``.
        * Linear attention (GatedDeltaNet) layers: the accumulated
          ``conv_state[b]`` and ``recurrent_state[b]`` *after* this chunk.
          These states are a deterministic function of the entire prefix, so
          two requests sharing the same prefix will have identical states at
          every chunk boundary and restoration is safe.

        **Batch size > 1:** cache keys are computed independently for every
        sequence in the batch.  If *all* B sequences produce a cache hit for
        a given chunk, ``_forward_eager`` is skipped for that chunk entirely.
        If any sequence misses, ``_forward_eager`` runs for the whole batch
        and all B results are stored (or overwritten) in the cache.

        The only case where caching is unconditionally disabled is when
        image-token sequences are present, because their attention patterns
        depend on pixel-layout information that is not captured by the
        token-ID hash.

        The KV cache is filled incrementally: after chunk *k* the cache holds
        keys/values for positions ``0 … (k+1)*chunk_size - 1``.

        Args:
            emb (Tensor): ``(B, S, hidden_size)`` prefill embeddings.
            src_ids (Tensor, optional): ``(B, S)`` integer token IDs
                corresponding to *emb*.  Required for cache key computation;
                if ``None``, caching is skipped for the entire prefill.
            **kwargs: forwarded to ``_forward_eager`` unchanged except that
                ``tgt_pad_mask`` is sliced per chunk, ``image_locations`` is
                always passed as the full ``(B, S_full)`` tensor so that
                ``_update_causal_mask`` (called inside ``_forward_eager``) can
                correctly compute cross-chunk image-to-image attention using
                absolute query positions, and ``prefix_len`` is forwarded to
                every chunk unchanged.

        Returns:
            (Tensor, dict): concatenated hidden-state output over all chunks
                and an attention dict whose tensors are concatenated across
                all chunks along the query (tgt) dimension.  Chunks served
                from cache contribute no attention tensors.
        """
        B, S, _ = emb.size()
        # Sliding window takes priority as the chunk size because it is a
        # correctness constraint; prefill_chunk_size is an optional knob.
        chunk_size = _prefill_chunk_length(self)

        tgt_pad_mask_full = kwargs.pop("tgt_pad_mask")
        # Extract image_locations and prefix_len so we can distribute them
        # correctly to each chunk (see per-chunk handling below).
        image_locations = kwargs.pop("image_locations", None)
        prefix_len = kwargs.pop("prefix_len", None)
        return_attn = kwargs.get("return_attn", False) or kwargs.get("with_align", False)

        # Caching is disabled only when image tokens are present (their
        # attention patterns depend on pixel-layout info not captured by
        # the token-ID hash) or when no token IDs were supplied for hashing.
        # Batch size > 1 and hybrid linear-attention models are both
        # supported: see docstring for the full strategy.
        use_cache = (
            self._prefill_cache is not None and src_ids is not None and image_locations is None and not return_attn
        )

        dflash2_features = []
        dflash2_window = getattr(self, "_dflash2_window", 0)
        if dflash2_window:
            # Prefix-cache entries contain final hidden states, not feature taps.
            use_cache = False
        dspark_features = []
        all_emb_chunks = []
        all_std_attns = []
        all_align_attns = []
        all_cross_attns_layers = None  # list-of-lists, one inner list per layer

        # Per-sequence rolling hash keys — one entry per batch element.
        # Starts as None for every sequence; updated after each chunk so that
        # chunk k+1's key depends on chunk k's key (rolling hash).
        prev_keys = [None] * B

        for start in range(0, S, chunk_size):
            end = min(start + chunk_size, S)
            chunk_len = end - start

            # ----------------------------------------------------------
            # Try to serve this chunk from the prefill KV cache.
            # ----------------------------------------------------------
            cache_keys = None
            if use_cache:
                src_ids_chunk_cpu = src_ids[:, start:end].cpu()
                # Compute an independent rolling-hash key for each sequence.
                cache_keys = [self._prefill_cache.compute_key(src_ids_chunk_cpu[b], prev_keys[b]) for b in range(B)]
                # A "full hit" means every sequence in the batch has a valid
                # cache entry so _forward_eager can be skipped entirely.
                cached_results = [self._prefill_cache.get(k) for k in cache_keys]
                if all(r is not None for r in cached_results):
                    device = emb.device
                    dtype = emb.dtype
                    emb_outs = []
                    for b, cached in enumerate(cached_results):
                        emb_out_cpu, kv_slices = cached
                        emb_outs.append(emb_out_cpu.to(device=device, dtype=dtype))
                        for layer_idx, layer in enumerate(self.transformer_layers):
                            layer_state = kv_slices[layer_idx]
                            if layer_state is None:
                                continue
                            if layer.layer_type == "linear_attention":
                                # Restore accumulated conv and recurrent states.
                                conv_cpu, rec_cpu = layer_state
                                layer.linear_attn.conv_state[b] = conv_cpu.to(device=device, dtype=dtype)
                                layer.linear_attn.recurrent_state[b] = rec_cpu.to(device=device, dtype=dtype)
                            else:
                                # Restore position-indexed KV slices.
                                k_cpu, v_cpu = layer_state
                                layer.self_attn.kcache[b, start:end, :, :] = k_cpu.to(device=device, dtype=dtype)
                                layer.self_attn.vcache[b, start:end, :, :] = v_cpu.to(device=device, dtype=dtype)
                    # Reassemble batch dimension: list of (chunk_len, hidden)
                    # → (B, chunk_len, hidden).
                    emb_chunk_out = torch.stack(emb_outs, dim=0)
                    all_emb_chunks.append(emb_chunk_out)
                    self.cache_seqlens.add_(chunk_len)
                    prev_keys = list(cache_keys)
                    continue  # skip _forward_eager for this chunk

            # ----------------------------------------------------------
            # Cache miss (or caching disabled): run the forward pass.
            # ----------------------------------------------------------
            emb_chunk = emb[:, start:end, :]
            pad_mask_chunk = tgt_pad_mask_full[:, :, start:end]

            chunk_kwargs = dict(kwargs)
            chunk_kwargs["tgt_pad_mask"] = pad_mask_chunk
            if self.requires_token_ids:
                chunk_kwargs["token_ids"] = src_ids[:, start:end]
            if kwargs.get("pos_ids_2d") is not None:
                # Vision positions are (B, S, axes); each chunk must receive
                # only its own positions, retaining their absolute values.
                chunk_kwargs["pos_ids_2d"] = kwargs["pos_ids_2d"][:, start:end]

            if image_locations is not None:
                # Always pass the full image_locations tensor; _forward_eager
                # will slice query positions using absolute indices when it
                # calls _update_causal_mask for cross-chunk image-to-image
                # attention.
                chunk_kwargs["image_locations"] = image_locations

            if prefix_len is not None:
                # prefix_len is passed to every chunk unchanged; _chunk_attn_mask
                # uses absolute positions so prefix tokens beyond the first chunk
                # are handled correctly in all chunks.
                chunk_kwargs["prefix_len"] = prefix_len

            emb_chunk_out, chunk_attns = self._forward_eager(emb_chunk, **chunk_kwargs)
            all_emb_chunks.append(emb_chunk_out)
            if "dspark_features" in chunk_attns:
                dspark_features.append(chunk_attns["dspark_features"])
            if dflash2_window:
                dflash2_features.append(chunk_attns["dflash2_features"])
                dflash2_features = [torch.cat(dflash2_features, dim=1)[:, -dflash2_window:].clone()]

            # ----------------------------------------------------------
            # Store each sequence's result in the prefill KV cache.
            # For partial hits (some sequences had a cache entry, some did
            # not), all B results are stored; existing entries are
            # overwritten with the same values (idempotent).
            # ----------------------------------------------------------
            if cache_keys is not None:
                for b in range(B):
                    kv_slices = []
                    for layer in self.transformer_layers:
                        if layer.layer_type == "linear_attention":
                            # Cache end-of-chunk linear-attention states.
                            # These represent the fully accumulated conv and
                            # recurrent state after processing tokens 0..end-1.
                            conv_slice = layer.linear_attn.conv_state[b].clone()
                            rec_slice = layer.linear_attn.recurrent_state[b].clone()
                            kv_slices.append((conv_slice, rec_slice))
                        else:
                            k_slice = layer.self_attn.kcache[b, start:end, :, :].clone()
                            v_slice = layer.self_attn.vcache[b, start:end, :, :].clone()
                            kv_slices.append((k_slice, v_slice))
                    self._prefill_cache.put(cache_keys[b], emb_chunk_out[b].detach(), kv_slices)

            if cache_keys is not None:
                prev_keys = list(cache_keys)

            if chunk_attns.get("std") is not None:
                all_std_attns.append(chunk_attns["std"])
            if chunk_attns.get("align") is not None:
                all_align_attns.append(chunk_attns["align"])
            if chunk_attns.get("cross_attns") is not None:
                if all_cross_attns_layers is None:
                    all_cross_attns_layers = [[] for _ in chunk_attns["cross_attns"]]
                for li, layer_attn in enumerate(chunk_attns["cross_attns"]):
                    all_cross_attns_layers[li].append(layer_attn)

        # Merge per-chunk attention tensors along the query (tgt) dimension.
        attns = {"std": torch.cat(all_std_attns, dim=1) if all_std_attns else None}
        if all_align_attns:
            attns["align"] = torch.cat(all_align_attns, dim=1)
        if all_cross_attns_layers is not None:
            attns["cross_attns"] = [torch.cat(layer_chunks, dim=2) for layer_chunks in all_cross_attns_layers]

        if dflash2_features:
            attns["dflash2_features"] = dflash2_features[0]
        if dspark_features:
            attns["dspark_features"] = torch.cat(dspark_features, dim=1)
        return torch.cat(all_emb_chunks, dim=1), attns

    def _reset_decode_graph(self):
        for name in ("_decode_graph", "_verify_graph", "_extended_graph"):
            runner = getattr(self, name, None)
            if runner is not None:
                runner.reset()
        self._verify_buffer_signature = None

    def _can_replay_decoder(self, emb, kwargs, *, for_warmup=False):
        mask = kwargs.get("tgt_pad_mask")
        return (
            getattr(self, "_decode_graph_enabled", False)
            and (
                getattr(self, "_decode_graph_request_allowed", False)
                or (for_warmup and getattr(self, "_verify_graph_request_allowed", False))
            )
            and not self.training
            and not torch.is_grad_enabled()
            and emb.device.type == "cuda"
            and emb.dtype in (torch.float16, torch.bfloat16)
            and (for_warmup or emb.size(1) == 1)
            and emb.is_contiguous()
            and self.flash
            and not self.dynamic_shapes
            and not self.with_cross_attn
            and not self._speculative_forward
            and self.cache_seqlens is not None
            and isinstance(mask, torch.Tensor)
            and mask.shape == (emb.size(0), 1, emb.size(1) if for_warmup else 1)
            and mask.device == emb.device
            and mask.dtype == torch.bool
            and mask.is_contiguous()
            and not any(
                kwargs.get(name) is not None for name in ("enc_out", "src_pad_mask", "pos_ids_2d", "image_locations")
            )
            and not any(kwargs.get(name, False) for name in ("return_attn", "with_align", "collect_cross_attns"))
        )

    def _can_replay_verifier(self, emb, kwargs, *, allow_tail=False):
        # Reuse the ordinary decoder's backend/input checks, with a distinct
        # speculative program and multi-token mask. Drafting stays outside.
        if not (
            getattr(self, "_decode_graph_enabled", False)
            and getattr(self, "_verify_graph_request_allowed", False)
            and self._speculative_forward
            and emb.size(0) == 1
            and emb.size(1) > 1
            and (allow_tail or emb.size(1) == getattr(self, "_verify_graph_sequence_length", None))
        ):
            return False
        mask = kwargs.get("tgt_pad_mask")
        if not isinstance(mask, torch.Tensor) or mask.shape != (1, 1, emb.size(1)):
            return False
        return (
            not self.training
            and not torch.is_grad_enabled()
            and emb.device.type == "cuda"
            and emb.dtype in (torch.float16, torch.bfloat16)
            and emb.is_contiguous()
            and self.flash
            and not self.dynamic_shapes
            and not self.with_cross_attn
            and self.cache_seqlens is not None
            and mask.device == emb.device
            and mask.dtype == torch.bool
            and mask.is_contiguous()
            and not any(
                kwargs.get(name) is not None for name in ("enc_out", "src_pad_mask", "pos_ids_2d", "image_locations")
            )
            and not any(kwargs.get(name, False) for name in ("return_attn", "with_align", "collect_cross_attns"))
        )

    def _forward_verify_graph(self, emb, *, tgt_pad_mask):
        return self._forward_eager(emb, tgt_pad_mask=tgt_pad_mask)

    def _make_decoder_graph(self, function, fallback):
        from eole.utils.decoder_graph import CaptureCoordinator, DecoderGraph

        if getattr(self, "_graph_parallel_gpu", 1) > 1:
            if self._graph_capture_coordinator is None:
                self._graph_capture_coordinator = CaptureCoordinator(timeout=self._graph_capture_timeout)
            return DecoderGraph(function, fallback, coordinator=self._graph_capture_coordinator)
        return DecoderGraph(function, fallback)

    def _replay_verifier(self, emb, kwargs, *, capture=True):
        if getattr(self, "uses_layer_loop", False) is True:
            if self._verify_graph is None:
                self._verify_graph = self._make_decoder_graph(self._forward_verify_graph, self._forward_verify_graph)
            return self._verify_graph(emb, tgt_pad_mask=kwargs["tgt_pad_mask"])

        # begin_speculation replaces these buffers when verification length
        # changes. A graph must never retain bindings to the old allocation.
        buffers = tuple(
            layer.linear_attn._spec_buffers
            for layer in self.transformer_layers
            if getattr(layer, "linear_attn", None) is not None
        )
        if self._verify_graph is None:
            if EOLE_COMPILE_MODE == "2":
                function = self._forward_eager
            elif self._full_chunk_verifier and self._verifier_cache_directory:
                from eole.utils.verifier_cache import CachedVerifier

                if self._cached_verifier is None:
                    self._cached_verifier = CachedVerifier(self, self._verifier_cache_directory)
                function = self._cached_verifier
            else:
                function = torch.compile(
                    self._forward_verify_graph,
                    fullgraph=True,
                    dynamic=False,
                    options={
                        "guard_filter_fn": decoder_compile_guards,
                        "triton.cudagraphs": False,
                    },
                )
            self._verify_graph = self._make_decoder_graph(function, function)
        if self._verify_buffer_signature is None or any(
            current is not previous for current, previous in zip(buffers, self._verify_buffer_signature)
        ):
            self._verify_graph.reset()
            self._verify_buffer_signature = buffers
        if not capture:
            return self._verify_graph.function(emb, tgt_pad_mask=kwargs["tgt_pad_mask"])
        return self._verify_graph(emb, tgt_pad_mask=kwargs["tgt_pad_mask"])

    def _forward_mode2_graph(self, emb, *, tgt_pad_mask):
        for layer in self.transformer_layers:
            layer._use_bound_graph = True
        try:
            return self._forward_eager(emb, tgt_pad_mask=tgt_pad_mask)
        finally:
            for layer in self.transformer_layers:
                layer._use_bound_graph = False

    def _forward_decode_graph(self, emb, *, tgt_pad_mask):
        # A distinct entry point keeps this non-graph compiled program separate
        # from the legacy graph-tree backend's Dynamo cache entries.
        return self._forward_eager(emb, tgt_pad_mask=tgt_pad_mask)

    def _fix_loop_caches(self, verify_width=0):
        from eole.modules.looped.looped_transformer import FixedVisitCache

        length = int(self.cache_seqlens[0])
        capacity = self._loop_cache_capacity
        caches = []
        for index, state in zip(self.layer_schedule.layer_ids, self._visit_caches):
            window = self.transformer_layers[index].block_residual.attention.window
            # A block writes all its keys before attention. The extra ring slots
            # protect the earliest query's live window, even after a rejection.
            size = min(window + max(0, verify_width - 1), capacity) if window else capacity
            caches.append(FixedVisitCache.from_prefill(state, size, length, verify_width))
        self._visit_caches = caches
        self._loop_history_commit = None
        if verify_width and caches[0].key.is_cuda:
            from eole.triton.looped_decoder import prepare_history_commit

            self._loop_history_commit = prepare_history_commit(caches)
        self._fixed_visits = True

    def _replay_decoder(self, emb, kwargs, *, capture=True):
        looped = getattr(self, "layer_schedule", None) is not None
        if looped and not self._fixed_visits:
            self._fix_loop_caches()
        if self._decode_graph is None:
            if looped:
                function = fallback = self._forward_decode_graph
            elif EOLE_COMPILE_MODE == "2":
                function = self._forward_mode2_graph
                # Keep capture failures independent of graph-tree TLS too.
                fallback = function
            else:
                function = torch.compile(
                    self._forward_decode_graph,
                    fullgraph=True,
                    dynamic=False,
                    options={
                        "guard_filter_fn": decoder_compile_guards,
                        "triton.cudagraphs": False,
                    },
                )
                fallback = function
            self._decode_graph = self._make_decoder_graph(function, fallback)
        if not capture:
            return self._decode_graph.function(emb, tgt_pad_mask=kwargs["tgt_pad_mask"])
        return self._decode_graph(emb, tgt_pad_mask=kwargs["tgt_pad_mask"])

    def _forward_extended_graph(self, emb, *, tgt_pad_mask):
        features = self.ngram_stager.features(emb) if self.ngram_stager is not None else {}
        hidden, attn = self._forward_eager(
            emb, tgt_pad_mask=tgt_pad_mask, fixed_index_cache=True, staged_ngram=features
        )
        if self._extended_sampler is not None:
            attn["greedy_selection"] = self._extended_sampler(hidden)
        return hidden, attn

    def _prepare_extended_state(self, emb):
        """One-time per-request setup for fixed-cache replay."""
        self._extended_prepared = True
        for layer in self.transformer_layers:
            indexer = getattr(layer.self_attn, "indexer", None)
            if indexer is not None:
                indexer.prepare_fixed_cache(self.cache_len_tgt, self.rope.cos_sin, dtype=emb.dtype)

    def _replay_extended_graph(self, emb, ids, mask, *, sampler=None):
        """Run one decode step through the fixed-cache CUDA graph."""
        if not self._extended_prepared:
            self._prepare_extended_state(emb)
        if self.ngram_stager is not None:
            self.ngram_stager.stage(emb, ids)
        if self._extended_sampler != sampler:
            if self._extended_graph is not None:
                self._extended_graph.reset()
            self._extended_sampler = sampler
        if self._extended_graph is None:
            self._extended_graph = self._make_decoder_graph(self._forward_extended_graph, self._forward_extended_graph)
        return self._extended_graph(emb, tgt_pad_mask=mask)

    def _restore_extended_cache(self):
        length = int(self.cache_seqlens[0])
        for layer in self.transformer_layers:
            indexer = getattr(layer.self_attn, "indexer", None)
            if indexer is not None:
                indexer.restore_dynamic_cache(length)
        self._extended_prepared = False
        if self.ngram_stager is not None:
            self.ngram_stager.reset()
        self._extended_graph.reset()

    def forward(self, emb, **kwargs):
        B, S, _ = emb.size()
        src_ids = kwargs.pop("src_ids", None)
        sampler = kwargs.pop("greedy_sampler", None)
        tgt_pad_any = kwargs.pop("tgt_pad_any", None)
        if self.has_extended_cache or self.residual_mixer is not None:
            if self.has_extended_cache and (B != 1 or self._speculative_forward or self._graph_parallel_gpu != 1):
                raise ValueError("This decoder cache requires single-sequence, single-device, ordinary decoding")
            if self.residual_mixer is not None and kwargs.get("with_align"):
                raise ValueError("Gated residual streams do not expose guided alignment")
            if self.requires_token_ids and (src_ids is None or src_ids.shape != emb.shape[:2]):
                raise ValueError("The decoder needs one token ID per n-gram embedding input")
            if (
                self.extended_decode_cuda_graph
                and self.cache_seqlens is not None
                and S == 1
                and kwargs.get("step") not in (0, None)
                and emb.is_cuda
                and not self.training
                and not torch.is_grad_enabled()
                and not any(kwargs.get(name) for name in ("return_attn", "collect_cross_attns"))
                and kwargs.get("pos_ids_2d") is None
            ):
                # The greedy generator supplies a known all-false mask for generated IDs.
                # Use the host-side flag to avoid a device sync per decode step.
                if (
                    sampler is None
                    and self.has_extended_cache
                    and (tgt_pad_any if tgt_pad_any is not None else bool(kwargs["tgt_pad_mask"].any()))
                ):
                    raise ValueError("This decoder cache requires unpadded input")
                return self._replay_extended_graph(emb, src_ids, kwargs["tgt_pad_mask"], sampler=sampler)
            if self.has_extended_cache and kwargs["tgt_pad_mask"].any():
                raise ValueError("This decoder cache requires unpadded input")
            if self._extended_prepared:
                self._restore_extended_cache()
            if 0 < self.prefill_chunk_size < S and self.cache_seqlens is not None:
                return self._forward_chunked_prefill(emb, src_ids=src_ids, **kwargs)
            return self._forward_eager(emb, token_ids=src_ids, **kwargs)

        if getattr(self, "layer_schedule", None) is not None:
            if self._fixed_visits and self._speculative_forward and S == self._verify_graph_sequence_length:
                return self._replay_verifier(emb, kwargs)
            if (
                self._loop_graph_supported
                and not torch.is_grad_enabled()
                and getattr(self, "_decode_graph_request_allowed", False)
                and self._loop_cache_capacity is not None
                and S == 1
                and self._visit_caches is not None
                and self._visit_caches[0].key is not None
            ):
                return self._replay_decoder(emb, kwargs)
        elif EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE == "2":
            if self._can_replay_verifier(emb, kwargs):
                return self._replay_verifier(emb, kwargs)
            if self._can_replay_decoder(emb, kwargs):
                return self._replay_decoder(emb, kwargs)
            if (
                S == 1
                and getattr(self, "_verify_graph_request_allowed", False)
                and self._can_replay_decoder(emb, kwargs, for_warmup=True)
            ):
                return self._replay_decoder(emb, kwargs, capture=False)
        elif EOLE_TORCH_COMPILE and EOLE_COMPILE_MODE in ["0", "1"] and (S == 1 or self._speculative_forward):
            if self._can_replay_verifier(emb, kwargs):
                return self._replay_verifier(emb, kwargs)
            if self._can_replay_decoder(emb, kwargs):
                return self._replay_decoder(emb, kwargs)
            if self._can_replay_verifier(emb, kwargs, allow_tail=True):
                if self._full_chunk_verifier:
                    return self._forward_eager(emb, **kwargs)
                # No graph for shortened tails. Reuse the non-graph compiled
                # verifier, including in workers without graph-tree TLS.
                return self._replay_verifier(emb, kwargs, capture=False)
            if getattr(self, "_verify_graph_request_allowed", False) and self._can_replay_decoder(
                emb, kwargs, for_warmup=True
            ):
                if self._full_chunk_verifier:
                    return self._forward_eager(emb, **kwargs)
                return self._replay_decoder(emb, kwargs, capture=False)
            self._reset_decode_graph()
            return self._forward_compile(emb, **kwargs)
        # Determine the effective chunk size for chunked prefill.
        # Sliding window takes precedence (it is a correctness requirement);
        # prefill_chunk_size is an optional performance knob for non-sliding models.
        effective_chunk = _prefill_chunk_length(self)
        if (
            effective_chunk > 0
            and S > effective_chunk
            and self.cache_seqlens is not None
            and getattr(self, "_saved_visits", None) is None
        ):
            return self._forward_chunked_prefill(emb, src_ids=src_ids, **kwargs)
        return self._forward_eager(emb, **kwargs)

    def forward_step(self, emb):
        """One ordinary decode token per independently positioned cache row.

        Serving schedulers own admission and cache bounds. This explicit path
        requires FlashAttention and never changes ordinary predictor dispatch.
        """
        if self.has_extended_cache or self.residual_mixer is not None:
            raise ValueError("The decoder requires the ordinary token-aware inference path")
        if self.training or self.cache_seqlens is None or not self.flash or emb.size(1) != 1:
            raise ValueError("Independent decode steps require initialized FlashAttention inference caches")
        if emb.size(0) != self.cache_seqlens.numel():
            raise ValueError("Independent decode batch does not match its cache rows")
        if self.with_cross_attn or getattr(self, "_speculative_forward", False):
            raise ValueError("Independent decode steps support ordinary decoder-only inference")
        return self._forward_eager(
            emb,
            tgt_pad_mask=torch.zeros(emb.size(0), 1, 1, dtype=torch.bool, device=emb.device),
            _decode_positions=self.cache_seqlens,
        )

    def _forward_eager(self, emb, **kwargs):
        """
        Decode a sequence using transformer layers.

        Args:
            emb (Tensor):
                Target embeddings of shape
                ``(batch_size, tgt_len, hidden_size)``.

            **kwargs:
                enc_out (Tensor, optional):
                    Encoder outputs.
                tgt_pad_mask (Tensor):
                    Target padding mask.
                src_pad_mask (Tensor, optional):
                    Source padding mask.
                with_align (bool, optional):
                    Whether to return alignment attention.

        Returns:
            (Tensor, Dict[str, Tensor]):

            * dec_outs:
                Decoder outputs of shape
                ``(batch_size, tgt_len, hidden_size)``.

            * attns:
                Dictionary of attention tensors.

                - ``attns["std"]``:
                  Standard attention of shape
                  ``(batch_size, tgt_len, src_len)``.
                - ``attns["align"]`` (optional):
                  Alignment attention of shape
                  ``(batch_size, tgt_len, src_len)``.
        """
        _, S, _ = emb.size()
        enc_out = kwargs.pop("enc_out", None)
        tgt_pad_mask = kwargs.pop("tgt_pad_mask", None)
        assert tgt_pad_mask is not None, "TransformerDecoder requires a tgt pad mask"
        src_pad_mask = kwargs.pop("src_pad_mask", None)
        if self.with_cross_attn:
            assert src_pad_mask is not None, "TransformerDecoder requires a src pad mask"
            src_pad_mask = src_pad_mask.unsqueeze(1)  # (batch x 1 x 1 x src_len)
            # dim 1 (heads) and 2 (tgt_len) will be broadcasted automatically in MHA

        with_align = kwargs.pop("with_align", False)
        return_attn = with_align or kwargs.pop("return_attn", False)
        collect_cross_attns = kwargs.pop("collect_cross_attns", False)
        all_cross_attns = [] if (return_attn and collect_cross_attns) else None

        if self.cache_seqlens is not None:
            # prefill & decoding
            current_step = self.cache_seqlens[0]
        else:
            # training
            current_step = 0

        decode_positions = kwargs.pop("_decode_positions", None)
        if decode_positions is not None:
            pos_ids_1d = decode_positions[:, None] + torch.arange(S, device=emb.device)
        else:
            pos_ids_1d = current_step + torch.arange(S, device=emb.device)
        position_embeddings = self.rope.cos_sin

        if self.rope_local is not None:
            position_embeddings_local = self.rope_local.cos_sin
            if self.has_sliding_attn:
                # Gemma4-style: use layer_types to select rope per layer
                # "sliding_attention" → local rope, "full_attention" → global rope
                pos_emb_list = [
                    (
                        position_embeddings_local[pos_ids_1d]
                        if layer.layer_type == "sliding_attention"
                        else position_embeddings[pos_ids_1d]
                    )
                    for layer in self.transformer_layers
                ]
            else:
                # Legacy interleave_local approach (e.g. Gemma3)
                pos_emb_list = [
                    (
                        position_embeddings_local[pos_ids_1d]
                        if (i + 1) % self.interleave_local
                        else position_embeddings[pos_ids_1d]
                    )
                    for i in range(len(self.transformer_layers))
                ]
        elif position_embeddings is not None:
            # XD RoPE indexes absolute multi-axis positions itself. Passing a
            # chunk-local table makes later chunks index beyond its bounds.
            sequential_positions = position_embeddings[pos_ids_1d]
            pos_emb_list = [
                (
                    position_embeddings
                    if kwargs.get("pos_ids_2d") is not None
                    and getattr(getattr(layer, "self_attn", None), "xdrope_section", None) is not None
                    else sequential_positions
                )
                for layer in self.transformer_layers
            ]
        else:
            pos_emb_list = [None] * len(self.transformer_layers)

        loop_state = None
        loop_dtype = emb.dtype
        if getattr(self, "layer_schedule", None) is not None:
            if self.training:
                raise ValueError("Looped layers support inference only")
            from eole.modules.looped.looped_transformer import BlockResidualState, _rms

            if return_attn:
                raise ValueError("Looped decoder does not expose attention weights")
            loop_state = BlockResidualState()
            visit_caches = self._visit_caches if self._visit_caches is not None else self.layer_schedule.new_cache()
            normalized = self.layer_schedule.normalize_embedding(emb)
            image_locations = kwargs.get("image_locations")
            if image_locations is not None:
                # Vision features enter the decoder after the text embedding norm.
                normalized = torch.where(image_locations[:, pos_ids_1d, None], emb, normalized)
            emb = normalized
            attn_mask = attn_mask_full = lin_attn_mask = cache_slice = None
        elif not self.flash:
            cache_slice = pos_ids_1d  # tensor of position indices to update
            # A single token with no cache is a teacher-forced forward, not a decode step.
            if self.cache_seqlens is None or S > 1:
                # training or prefill decoding, combine pad and causal mask
                image_locations = kwargs.pop("image_locations", None)
                prefix_len = kwargs.pop("prefix_len", None)

                if self.cache_seqlens is not None:
                    # Prefill with KV cache (including chunked prefill chunk 0):
                    # use an absolute-position mask so the key dimension always
                    # matches cache_len_tgt regardless of chunk size.  This also
                    # avoids a device-to-host sync that `current_step > 0` would
                    # trigger when current_step is a 0-d CUDA tensor.
                    # _chunk_attn_mask handles positional/causal masking only;
                    # image-type masking is applied separately below via
                    # _update_causal_mask with correct absolute query positions.
                    attn_mask = self._chunk_attn_mask(
                        S,
                        current_step,
                        tgt_pad_mask,
                        prefix_len=prefix_len,
                    )
                    # For hybrid sliding/full attention models, also compute a full
                    # (no-sliding-window) mask for full_attention layers.
                    if self.has_sliding_attn:
                        attn_mask_full = self._chunk_attn_mask(
                            S, current_step, tgt_pad_mask, prefix_len=prefix_len, use_sliding_window=False
                        )
                    if image_locations is not None:
                        # Query tokens occupy absolute positions
                        # [current_step, current_step + S); key tokens span the
                        # full [0, cache_len_tgt).  Only key positions that have
                        # already been written to the cache are eligible for the
                        # image-to-image bonus: positions >= current_step+S are
                        # in future chunks (uninitialized) and must be blocked
                        # even if they are flagged as image tokens.  Use an
                        # on-device boolean mask to avoid a host sync on the
                        # 0-d CUDA tensor current_step.
                        cache_len = self.cache_len_tgt
                        q_abs_positions = current_step + torch.arange(S, device=tgt_pad_mask.device)
                        k_positions = torch.arange(cache_len, device=tgt_pad_mask.device)
                        filled_mask = k_positions < (current_step + S)  # (cache_len,)
                        # image_locations may be shorter than cache_len (e.g., static
                        # cache where cache_len_tgt == max_length but image_locations
                        # has shape (B, seq_len)).  Pad to (B, cache_len) before
                        # AND-ing to avoid shape/broadcast errors.
                        img_loc_len = image_locations.size(1)
                        if img_loc_len < cache_len:
                            k_img_full = torch.zeros(
                                image_locations.size(0),
                                cache_len,
                                dtype=torch.bool,
                                device=image_locations.device,
                            )
                            k_img_full[:, :img_loc_len] = image_locations
                        else:
                            k_img_full = image_locations[:, :cache_len]
                        attn_mask = self._update_causal_mask(
                            attn_mask,
                            image_locations[:, q_abs_positions],
                            k_img_full & filled_mask,
                        )
                        if self.has_sliding_attn:
                            attn_mask_full = self._update_causal_mask(
                                attn_mask_full,
                                image_locations[:, q_abs_positions],
                                k_img_full & filled_mask,
                            )
                else:
                    # Training path (no KV cache): _causal_attn_mask handles
                    # the full sequence with MAX_T = seq_len (training) or
                    # self.max_length (static-shape eval without cache).
                    attn_mask = self._causal_attn_mask(tgt_pad_mask, prefix_len=prefix_len)
                    if self.has_sliding_attn:
                        attn_mask_full = self._causal_attn_mask(
                            tgt_pad_mask, prefix_len=prefix_len, use_sliding_window=False
                        )
                    if image_locations is not None:
                        attn_mask = self._update_causal_mask(attn_mask, image_locations)
                        if self.has_sliding_attn:
                            attn_mask_full = self._update_causal_mask(attn_mask_full, image_locations)
                lin_attn_mask = ~tgt_pad_mask[:, 0, :] if self.has_linear_attn else None
            else:
                # at decoding _init_cache must be called and init these
                valid = self.position_indices <= self.cache_seqlens.view(-1, 1)
                valid = valid & self.left_pad_attn_mask
                if self.sliding_window > 0:
                    start = torch.clamp(current_step - self.sliding_window + 1, min=0)
                    valid = valid & (self.position_indices >= start)
                attn_mask = valid.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, MAX_T or Dynamic Cache Len)
                if self.has_sliding_attn:
                    # full_attention layers: no sliding window restriction
                    valid_full = self.position_indices <= self.cache_seqlens.view(-1, 1)
                    valid_full = valid_full & self.left_pad_attn_mask
                    attn_mask_full = valid_full.unsqueeze(1).unsqueeze(2)
                lin_attn_mask = None
        else:
            attn_mask = None
            attn_mask_full = None
            cache_slice = None  # triggers flash decoding
            if S > 1 and self.has_linear_attn:
                lin_attn_mask = ~tgt_pad_mask[:, 0, :]
            else:
                lin_attn_mask = None

        pos_ids_2d = kwargs.pop("pos_ids_2d", None)
        if self.residual_mixer is not None:
            emb = emb.repeat(1, 1, self.residual_mixer.streams)
        token_ids = kwargs.pop("token_ids", None)
        staged_ngram = kwargs.pop("staged_ngram", {})
        fixed_index_cache = kwargs.pop("fixed_index_cache", False)
        attn_aligns = []

        dflash2_layer_ids = getattr(self, "_dflash2_layer_ids", ())
        dflash2_features = []
        dspark_visits = getattr(self, "_dspark_visits", ()) if loop_state is not None else ()
        dspark_features = []
        if loop_state is None:
            visits = enumerate(zip(range(len(self.transformer_layers)), self.transformer_layers, pos_emb_list))
        else:
            visits = enumerate(
                (index, self.transformer_layers[index], pos_emb_list[index]) for index in self.layer_schedule.layer_ids
            )
        for visit, (layer_index, layer, pos_emb) in visits:
            if lin_attn_mask is not None and layer.layer_type == "linear_attention":
                layer_attn_mask = lin_attn_mask
            elif self.has_sliding_attn and layer.layer_type == "full_attention":
                layer_attn_mask = attn_mask_full
            else:
                layer_attn_mask = attn_mask

            if loop_state is None:
                visit_kwargs = {}
            else:
                emb, messages = self.layer_schedule.before_visit(
                    visit, layer_index, emb, loop_state, self._fixed_visits
                )
                if visit in dspark_visits:
                    dspark_features.append(emb)
                visit_kwargs = {
                    "visit_state": (loop_state, pos_ids_1d, visit_caches[visit], messages, self._fixed_visits)
                }
            emb, attn = layer(
                emb.clone() if (loop_state is None and EOLE_COMPILE_MODE == "2" and EOLE_TORCH_COMPILE) else emb,
                enc_out=enc_out,
                src_pad_mask=src_pad_mask,
                attn_mask=layer_attn_mask,
                return_attn=return_attn,
                position_embeddings=pos_emb,
                cache_seqlens=self.cache_seqlens,
                cache_slice=cache_slice,
                pos_ids_2d=pos_ids_2d,
                token_ids=token_ids,
                ngram_features=staged_ngram.get(layer_index),
                fixed_index_cache=fixed_index_cache,
                **visit_kwargs,
            )
            if layer_index in dflash2_layer_ids:
                window = getattr(self, "_dflash2_window", S)
                dflash2_features.append(emb[:, -window:])
            if all_cross_attns is not None and attn is not None:
                all_cross_attns.append(attn)
            if with_align:
                attn_align = layer.get_attn_align(
                    emb.clone() if (EOLE_COMPILE_MODE == "2" and EOLE_TORCH_COMPILE) else emb,
                    enc_out=enc_out,
                    src_pad_mask=src_pad_mask,
                    attn_mask=layer_attn_mask,
                    return_attn=return_attn,
                    position_embeddings=pos_emb,
                    cache_seqlens=self.cache_seqlens,
                    cache_slice=cache_slice,
                    pos_ids_2d=pos_ids_2d,
                    attns=attn,
                )
                if attn_align is not None:
                    attn_aligns.append(attn_align)

        if loop_state is None:
            emb = self.layer_norm(emb) if self.residual_mixer is None else self.residual_mixer(emb)
        else:
            emb = self.layer_schedule.finish(emb, loop_state, self._fixed_visits)
            emb = _rms(emb, self.layer_schedule.eps, self.layer_norm.weight.float()).to(loop_dtype)
        if self.cache_seqlens is not None:
            self.cache_seqlens.add_(S)

        # we take the first head
        top_attn = None if attn is None else attn[:, 0, :, :].contiguous()
        attns = {"std": top_attn}
        if dflash2_layer_ids:
            attns["dflash2_features"] = torch.cat(dflash2_features, dim=-1)
        if dspark_features:
            attns["dspark_features"] = torch.cat((*dspark_features, emb), dim=-1)
        if with_align and self.alignment_layer < len(attn_aligns):
            attns["align"] = attn_aligns[self.alignment_layer]  # `(B, Q, K)`
        if all_cross_attns is not None:
            attns["cross_attns"] = all_cross_attns

        return emb, attns

    def _can_use_flash_cache(self, dtype, device):
        return (
            _FLASH_ATTN_AVAILABLE
            and self.self_attn_backend == "flash"
            and self.position_encoding_type not in [PositionEncodingType.Relative, PositionEncodingType.Alibi]
            and dtype in [torch.float16, torch.bfloat16]
            and device != torch.device("cpu")
        )

    def _init_cache(self, emb, pad_mask, enc_out=None):
        self._reset_decode_graph()
        self._extended_prepared = False
        if self.ngram_stager is not None:
            self.ngram_stager.reset()
        b, l, d = emb.size()
        if self.has_extended_cache and (b != 1 or self._graph_parallel_gpu != 1):
            raise ValueError("This decoder cache requires single-sequence, single-device inference")
        device = emb.device
        dtype = emb.dtype
        if torch.is_autocast_enabled(device.type):
            dtype = torch.get_autocast_dtype(device.type)

        if getattr(self, "layer_schedule", None) is not None:
            self._visit_caches = self.layer_schedule.new_cache()
            self._fixed_visits = False
            self.cache_seqlens = torch.zeros((b,), device=device, dtype=torch.int64)
            return
        self.flash = self._can_use_flash_cache(dtype, device)
        self.flash = not self.has_indexed_attention and self._can_use_flash_cache(dtype, device)

        if self.dynamic_shapes:
            self.cache_len_tgt = l  # kv cache starts at target length and grows
        else:
            self.cache_len_tgt = self.kvcache_maxsize  # kv cache is set to max and remains static

        hybrid_storage = getattr(self, "_hybrid_cache_storage", None)
        if hybrid_storage is not None:
            hybrid_storage.begin((b, self.cache_len_tgt, dtype, device))

        # We find the index of the first non-pad token (the first '0' or 'False')
        # If the first token is NOT a pad, this returns 0.
        mask_int = pad_mask.squeeze(1).to(torch.int8)
        left_pad_counts = mask_int.argmin(dim=-1).to(torch.int32)
        # Check if the VERY FIRST token is actually a pad.
        # This boolean tensor tells us if left-padding actually exists.
        is_left_padded = pad_mask[:, 0, 0]
        cache_leftpad = torch.where(is_left_padded, left_pad_counts, 0)
        if hybrid_storage is not None:
            owned_leftpad = hybrid_storage.zeros("leftpad", (b,), dtype=torch.int32, device=device)
            owned_leftpad.copy_(cache_leftpad)
            cache_leftpad = owned_leftpad
        self.position_indices = torch.arange(self.cache_len_tgt, device=device).unsqueeze(0)
        # If cache_leftpad is 0, this mask will effectively do nothing
        self.left_pad_attn_mask = self.position_indices >= cache_leftpad.view(-1, 1)
        self.cache_seqlens = torch.zeros((b,), device=device, dtype=torch.int32)

        for index, layer in enumerate(self.transformer_layers):
            ngram = getattr(layer, "ngram_embedding", None)
            if ngram is not None:
                ngram.reset_cache()
            if getattr(layer.self_attn, "indexer", None) is not None:
                layer.self_attn.indexer.reset_cache()
            if layer.layer_type == "linear_attention":
                attention = layer.linear_attn
                shapes = {
                    "conv_state": (b, attention.conv_dim, attention.conv_kernel_size),
                    "recurrent_state": (b, attention.num_v_heads, attention.head_k_dim, attention.head_v_dim),
                }
            else:
                attention = layer.self_attn
                heads_kv = attention.heads_kv // attention.parallel_gpu
                shape = (b, self.cache_len_tgt, heads_kv, attention.dim_per_head)
                shapes = {"kcache": shape, "vcache": shape}
            cache_dtype = torch.float8_e4m3fn if getattr(attention, "_fp8_kv_scales", None) else dtype
            for name, shape in shapes.items():
                state_dtype = (attention.recurrent_dtype or cache_dtype) if name == "recurrent_state" else cache_dtype
                if hybrid_storage is not None:
                    cache = hybrid_storage.zeros((index, name), shape, dtype=state_dtype, device=device)
                    setattr(attention, name, cache)
                else:
                    cache = getattr(attention, name, None)
                    if (
                        layer.layer_type != "linear_attention"
                        and isinstance(cache, torch.Tensor)
                        and cache.shape == shape
                        and cache.dtype == cache_dtype
                        and cache.device == device
                    ):
                        cache.zero_()
                    else:
                        setattr(attention, name, torch.zeros(shape, dtype=state_dtype, device=device))
            if layer.layer_type != "linear_attention":
                attention.cache_leftpad = cache_leftpad
                if layer.context_attn:
                    layer.context_attn._prefill_cache(enc_out)

    def begin_loop_verification(self):
        from eole.modules.looped.looped_transformer import LayerVisitCache

        if not self._fixed_visits and (
            self.loop_verifier_graph_supported and getattr(self, "_verify_graph_request_allowed", False)
        ):
            self._fix_loop_caches(self._verify_graph_sequence_length)
        self._saved_visits = self._visit_caches, self.cache_seqlens.clone()
        if self._fixed_visits:
            for state in self._visit_caches:
                state.verifying = True
            return

        self._visit_caches = [
            LayerVisitCache(state.key, state.value, state.conv.copy(), verifying=True) for state in self._visit_caches
        ]

    def finish_loop_verification(self, committed):
        saved_visits, position = self._saved_visits
        if self._fixed_visits:
            # Speculative writes cannot overwrite the live prefix. Rewinding
            # the cursor hides rejected K/V and only convolution state needs copying.
            descriptor = getattr(self, "_loop_history_commit", None)
            if descriptor is not None:
                from eole.triton.looped_decoder import commit_histories

                commit_histories(descriptor, committed)
                for state in self._visit_caches:
                    state.verifying = False
            else:
                for state in self._visit_caches:
                    state.commit_convolutions(committed)
        elif not committed:
            self._visit_caches = saved_visits
        else:
            for visit, state in enumerate(self._visit_caches):
                layer = self.transformer_layers[self.layer_schedule.layer_ids[visit]].block_residual
                limit = layer.attention.window
                for name in ("key", "value"):
                    tensor = getattr(state, name)
                    previous = getattr(saved_visits[visit], name)
                    stop = previous.size(2) + committed
                    start = 0 if limit is None else max(0, stop - limit + 1)
                    setattr(state, name, tensor[:, :, start:stop].contiguous())
                state.conv = {
                    name: history[..., committed - 1 : committed - 1 + layer.attn_conv.width - 1].clone()
                    for name, history in state.conv.items()
                }
                state.verifying = False
        self.cache_seqlens.copy_(position + committed)
        self._saved_visits = None

    def _extend_cache(self, threshold=1, addzeros=32):
        if getattr(self, "layer_schedule", None) is not None:
            return  # The visit state owns its cache geometry.
        if self.dynamic_shapes and (self.cache_len_tgt - self.cache_seqlens[0].item()) < threshold:
            for layer in self.transformer_layers:
                if layer.layer_type == "linear_attention":
                    continue
                b, l, h, d = layer.self_attn.kcache.shape
                extend = torch.zeros(
                    b, addzeros, h, d, device=layer.self_attn.kcache.device, dtype=layer.self_attn.kcache.dtype
                )
                layer.self_attn.kcache = torch.cat([layer.self_attn.kcache, extend], dim=1)
                layer.self_attn.vcache = torch.cat([layer.self_attn.vcache, extend], dim=1)
            self.cache_len_tgt += addzeros
            self.position_indices = torch.arange(self.cache_len_tgt, device=layer.self_attn.kcache.device).unsqueeze(0)
            b, _ = self.left_pad_attn_mask.shape
            extend = torch.ones(b, addzeros, device=self.left_pad_attn_mask.device, dtype=torch.bool)
            self.left_pad_attn_mask = torch.cat([self.left_pad_attn_mask, extend], dim=1)

    def _disable_cache(self):
        self._reset_decode_graph()
        self._extended_sampler = None
        self._extended_prepared = False
        if self.ngram_stager is not None:
            self.ngram_stager.reset()
        self.left_pad_attn_mask = None
        self.cache_seqlens = None
        self.flash = False
        if getattr(self, "layer_schedule", None) is not None:
            self._visit_caches = None
            self._saved_visits = None
            self._fixed_visits = False
            return
        for layer in self.transformer_layers:
            ngram = getattr(layer, "ngram_embedding", None)
            if ngram is not None:
                ngram.reset_cache()
            if getattr(layer.self_attn, "indexer", None) is not None:
                layer.self_attn.indexer.reset_cache()
            if layer.layer_type == "linear_attention":
                layer.linear_attn.conv_state = None
                layer.linear_attn.recurrent_state = None
            else:
                layer.self_attn.kcache, layer.self_attn.vcache = None, None
                layer.self_attn.cache_leftpad = None
                if layer.context_attn:
                    layer.context_attn.kcache, layer.context_attn.vcache = None, None
