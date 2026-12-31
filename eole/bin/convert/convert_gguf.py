#!/usr/bin/env python
"""Convert a GGUF model file to EOLE format.

GGUF (llama.cpp) models often store weights in quantized formats (Q4_K, Q5_K,
Q8_0, …).  This converter follows the same philosophy as the AutoRound/GPTQ
backend: quantized weights are kept in their compact binary representation and
stored as ``uint8`` tensors in the output safetensors shard.  At inference time
:class:`~eole.modules.quant.gguf_linear.GGUFLinear` dequantizes them on-the-fly,
achieving the same on-disk storage savings without requiring a separate
dequantization step during conversion.

Float-typed tensors (F16, BF16, F32) are stored as-is, cast to the target dtype
requested via ``--dtype``.

Requires:
  pip install gguf safetensors pyonmttok

Usage example::

    eole convert GGUF \\
        --gguf_path  /path/to/model-Q4_K_M.gguf \\
        --output     /path/to/output_dir \\
        --dtype      fp16
"""

# Standard Library Imports
import json
import os
import re
from dataclasses import dataclass, field as dataclass_field
from typing import Optional

# Third-Party Library Imports
import torch

# Eole Imports
from eole.bin import BaseBin
from eole.config import recursive_model_fields_set
from eole.config.run import TrainConfig
from eole.config.training import TrainingConfig
from eole.constants import DefaultTokens, TORCH_DTYPES, PositionEncodingType
from eole.data.vocab_io import vocabs_to_dict

try:
    import pyonmttok
except ImportError:
    pyonmttok = None

try:
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:
    safetensors_save_file = None


# ---------------------------------------------------------------------------
# Float types – linear layers with these types stay as nn.Linear (no GGUFLinear)
# ---------------------------------------------------------------------------

_FLOAT_TYPE_NAMES = frozenset({"F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64"})


def _is_float_type(tensor_type_name: str) -> bool:
    return tensor_type_name in _FLOAT_TYPE_NAMES


# ---------------------------------------------------------------------------
# GGUF tensor-name → EOLE tensor-name mapping
# ---------------------------------------------------------------------------

# Global tensors (not inside a transformer block)
_GLOBAL_MAP: dict[str, Optional[str]] = {
    "token_embd.weight": "tgt_emb.embeddings.weight",
    "output_norm.weight": "decoder.layer_norm.weight",
    "output_norm.bias": "decoder.layer_norm.bias",
    "output.weight": "generator.weight",
    "output.bias": "generator.bias",
    # RoPE frequency cache – EOLE recomputes this at runtime
    "rope_freqs.weight": None,
    "rope_factors_long.weight": None,
    "rope_factors_short.weight": None,
}

# EOLE weight names that must always be dequantized to float, even when the
# rest of the model stays in quantized (uint8) form.
#
# These correspond to modules that are NOT replaced by GGUFLinear at load time:
#  • nn.Embedding layers (tgt_emb / src_emb) – cannot hold uint8 at all.
#  • The output projection / generator – when a vision encoder is present,
#    replace_gguf_linear targets only self.decoder, not self.generator, so the
#    generator remains a plain nn.Linear and cannot load uint8 weights.
#
# For plain text models (no vision encoder) the generator IS reachable by
# replace_gguf_linear (quant_target = self), so generator.weight can stay
# quantized.  build_safetensors accepts a has_vision_encoder flag and adds
# "generator.weight" to the active must-dequantize set only when needed.
_MUST_DEQUANTIZE_NAMES_BASE: frozenset[str] = frozenset(
    {
        "tgt_emb.embeddings.weight",
        "src_emb.embeddings.weight",
    }
)
# Used for models where the generator cannot be GGUFLinear (VLM / any model
# where replace_gguf_linear does not reach self.generator).
_MUST_DEQUANTIZE_NAMES_WITH_GENERATOR: frozenset[str] = frozenset(
    {
        "tgt_emb.embeddings.weight",
        "src_emb.embeddings.weight",
        "generator.weight",
    }
)

# Per-block suffix → EOLE decoder-layer suffix.
# A value of None means "known tensor but not yet modelled in EOLE – skip silently".
_BLOCK_MAP: dict[str, Optional[str]] = {
    # Norms
    "attn_norm.weight": "input_layernorm.weight",
    "attn_norm.bias": "input_layernorm.bias",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.bias": "post_attention_layernorm.bias",
    # Per-layer norms for Gemma2/3
    "pre_feedforward_layernorm.weight": "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight": "post_feedforward_layernorm.weight",
    # Q-norm / K-norm (Qwen3/Qwen3.5 etc.)
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    # Attention projections (separate Q/K/V)
    "attn_q.weight": "self_attn.linear_query.weight",
    "attn_q.bias": "self_attn.linear_query.bias",
    "attn_k.weight": "self_attn.linear_keys.weight",
    "attn_k.bias": "self_attn.linear_keys.bias",
    "attn_v.weight": "self_attn.linear_values.weight",
    "attn_v.bias": "self_attn.linear_values.bias",
    "attn_output.weight": "self_attn.final_linear.weight",
    "attn_output.bias": "self_attn.final_linear.bias",
    # Combined QKV projection (Phi-2, Phi-3 style)
    "attn_qkv.weight": "self_attn.qkv_proj.weight",
    "attn_qkv.bias": "self_attn.qkv_proj.bias",
    # Feed-forward (SwiGLU: gate + up + down)
    "ffn_gate.weight": "mlp.gate_up_proj.weight",
    "ffn_gate.bias": "mlp.gate_up_proj.bias",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_up.bias": "mlp.up_proj.bias",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_down.bias": "mlp.down_proj.bias",
    # Gate + Up fused (Phi-3 style)
    "ffn_gate_up.weight": "mlp.gate_up_proj.weight",
    "ffn_gate_up.bias": "mlp.gate_up_proj.bias",
    # MoE router gate
    "ffn_gate_inp.weight": "mlp.gate.weight",
    # MoE per-expert weights (stacked tensors)
    "ffn_gate_exps.weight": "mlp.experts_gate_up.weight",
    "ffn_up_exps.weight": "mlp.experts_up.weight",
    "ffn_down_exps.weight": "mlp.experts_down.weight",
    # Post-attention output norm – present in full-attention and linear-attention
    # blocks (Qwen3.5 and similar hybrid models).
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "post_attention_norm.bias": "post_attention_layernorm.bias",
    # Gate / z projection for GatedDeltaNet linear-attention blocks (in_proj_z)
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "attn_gate.bias": "linear_attn.in_proj_z.bias",
    # GatedDeltaNet SSM weights (linear-attention / hybrid models, e.g. Qwen3.5)
    # NOTE: llama.cpp's Qwen3NextModel.modify_tensors converts A_log → -exp(A_log)
    # before writing ssm_a to GGUF.  build_safetensors inverts this with log(-t).
    "ssm_a": "linear_attn.A_log",  # log-scale A decay factor (needs inversion)
    "ssm_a.weight": "linear_attn.A_log",  # alternative naming in some GGUF files
    # ssm_alpha.weight / ssm_beta.weight are the in_proj_a / in_proj_b linear
    # projections.  gguf-python reverses GGUF ne when creating tensor.data, so
    # the numpy array has shape (out_features, in_features) matching the
    # standard PyTorch/HF convention.  However, llama.cpp _LinearAttentionVReorderBase
    # reorders V heads to tiled order when num_k_heads != num_v_heads; we undo
    # that in build_safetensors via _inverse_v_head_reorder_rows.
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_conv1d.bias": "linear_attn.conv1d.bias",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
}

# ---------------------------------------------------------------------------
# V-head reordering helpers
# ---------------------------------------------------------------------------
#
# llama.cpp's _LinearAttentionVReorderBase (used for Qwen3.5 / Qwen3.5-MoE)
# reorders V heads from **grouped-by-K-head** order (HF convention) to
# **tiled** order when writing GGUF:
#
#   HF   grouped: [K0v0, K0v1, …, K0v{r-1},  K1v0, K1v1, …]
#   GGUF   tiled: [K0v0, K1v0, …, Kn v0,    K0v1, K1v1, …]
#   (r = num_v_per_k = num_v_heads // num_k_heads)
#
# This only applies when num_k_heads != num_v_heads.  Our reverse converter
# must undo this reordering (tiled → grouped) so the weights match the format
# that eole's GatedDeltaNet module expects (identical to HF convention).
#
# References:
#   https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py
#   class _LinearAttentionVReorderBase


def _inverse_v_head_reorder_1d(t: "torch.Tensor", num_k_heads: int, num_v_per_k: int) -> "torch.Tensor":
    """Inverse V-head reordering for 1D tensors (A_log, dt_bias).

    Converts tiled order ``[K0v0, K1v0, …, K0v1, K1v1, …]`` back to grouped
    order ``[K0v0, K0v1, …, K1v0, K1v1, …]``.
    """
    if num_v_per_k <= 1:
        return t
    num_v_heads = num_k_heads * num_v_per_k
    return t.view(num_v_per_k, num_k_heads).permute(1, 0).contiguous().view(num_v_heads)


def _inverse_v_head_reorder_rows(
    t: "torch.Tensor", num_k_heads: int, num_v_per_k: int, head_dim: int
) -> "torch.Tensor":
    """Inverse V-head row reordering for 2D tensors.

    Works on both float tensors ``(total_rows, n_cols)`` and uint8 quantized
    tensors ``(total_rows, bytes_per_row)`` where ``total_rows = num_v_heads *
    head_dim``.

    ``head_dim`` is:
    * 1 for ``in_proj_a`` / ``in_proj_b`` (one scalar output per V head)
    * ``head_v_dim`` for ``in_proj_z`` and the V-part of ``in_proj_qkv``
    """
    if num_v_per_k <= 1:
        return t
    total_rows, cols = t.shape
    # num_v_heads = num_k_heads * num_v_per_k
    # Tiled layout stored in GGUF:  (num_v_per_k, num_k_heads, head_dim, cols)
    # Target grouped layout (HF):   (num_k_heads, num_v_per_k, head_dim, cols)
    t = t.view(num_v_per_k, num_k_heads, head_dim, cols)
    t = t.permute(1, 0, 2, 3).contiguous()
    t = t.view(total_rows, cols)
    return t


def _inverse_v_head_reorder_cols(t: "torch.Tensor", num_k_heads: int, num_v_per_k: int) -> "torch.Tensor":
    """Inverse V-head column reordering for 2D tensors (out_proj.weight).

    Works on both float tensors ``(n_rows, total_cols)`` and uint8 tensors when
    ``total_cols`` is divisible by ``num_v_heads`` (i.e. each V head's columns
    are block-aligned, which holds when ``head_v_dim % 32 == 0``).
    """
    if num_v_per_k <= 1:
        return t
    num_v_heads = num_k_heads * num_v_per_k
    n_rows, total_cols = t.shape
    if total_cols % num_v_heads != 0:
        raise ValueError(
            f"Column count {total_cols} not divisible by num_v_heads={num_v_heads}; "
            "cannot apply V-head column reordering"
        )
    cols_per_v_head = total_cols // num_v_heads
    # Tiled: (n_rows, num_v_per_k, num_k_heads, cols_per_v_head)
    # Grouped: (n_rows, num_k_heads, num_v_per_k, cols_per_v_head)
    t = t.view(n_rows, num_v_per_k, num_k_heads, cols_per_v_head)
    t = t.permute(0, 2, 1, 3).contiguous()
    t = t.view(n_rows, total_cols)
    return t


def _gguf_to_eole_name(gguf_name: str, linear_blocks: frozenset = frozenset(), decoder_layers=None) -> Optional[str]:
    """Map a GGUF tensor name to the EOLE tensor name.

    Args:
        gguf_name: The name of the tensor in the GGUF file.
        linear_blocks: Set of block indices that are linear-attention (SSM/GatedDeltaNet)
            blocks, as detected by :func:`_detect_linear_attention_blocks`.  Only
            used to disambiguate ``attn_qkv.*`` which maps to ``linear_attn.in_proj_qkv``
            in linear-attention blocks and ``self_attn.qkv_proj`` otherwise.
        decoder_layers: Decoder depth excluding trailing MTP blocks.

    Returns:
        ``None`` for tensors that should be skipped (e.g., RoPE cache).
        The empty string ``""`` for unrecognised names (caller should warn).
        Otherwise the EOLE tensor name string.
    """
    if gguf_name in _GLOBAL_MAP:
        return _GLOBAL_MAP[gguf_name]

    m = re.fullmatch(r"blk\.(\d+)\.(.*)", gguf_name)
    if m:
        block_idx = int(m.group(1))
        suffix = m.group(2)
        if decoder_layers is not None and block_idx >= decoder_layers:
            head = block_idx - decoder_layers
            special = {
                "nextn.eh_proj.weight": "proj.weight",
                "nextn.enorm.weight": "emb_norm.weight",
                "nextn.hnorm.weight": "enorm.weight",
                "nextn.shared_head_norm.weight": "norm.weight",
            }
            if suffix in special:
                return f"mtp_heads.{head}.{special[suffix]}"
            mapped = _BLOCK_MAP.get(suffix)
            return f"mtp_heads.{head}.layer.{mapped}" if mapped else ""

        # attn_qkv.* maps differently depending on block type: in linear-attention
        # blocks the merged QKV projection feeds GatedDeltaNet (in_proj_qkv), while
        # in full-attention blocks it feeds self_attn (qkv_proj).
        if block_idx in linear_blocks and suffix in ("attn_qkv.weight", "attn_qkv.bias"):
            param = suffix.split(".", 1)[1]  # "weight" or "bias"
            return f"decoder.transformer_layers.{block_idx}.linear_attn.in_proj_qkv.{param}"

        if suffix not in _BLOCK_MAP:
            return ""  # unrecognised
        eole_suffix = _BLOCK_MAP[suffix]
        if eole_suffix is None:
            return None  # known but not yet supported in EOLE, skip silently
        return f"decoder.transformer_layers.{block_idx}.{eole_suffix}"

    return ""  # unrecognised


# ---------------------------------------------------------------------------
# Hybrid-model helpers
# ---------------------------------------------------------------------------


def _detect_linear_attention_blocks(tensors) -> frozenset:
    """Return the set of block indices that contain SSM / linear-attention weights.

    Linear-attention blocks in hybrid models (Qwen3.5, …) always have a ``ssm_a``
    tensor (the GatedDeltaNet log-scale A decay factor).  We use this as a reliable
    sentinel to distinguish them from standard full-attention blocks.
    """
    linear_blocks: set[int] = set()
    for tensor in tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ssm_.*", tensor.name)
        if m:
            linear_blocks.add(int(m.group(1)))
    return frozenset(linear_blocks)


def _linear_attn_config_from_metadata(meta, arch: str) -> dict:
    """Read the GatedDeltaNet hyper-parameters llama.cpp writes in the GGUF metadata."""
    # llama.cpp's Qwen3NextModel.set_gguf_parameters writes these keys.
    state_size = meta._scalar(f"{arch}.ssm.state_size")  # = linear_key_head_dim
    group_count = meta._scalar(f"{arch}.ssm.group_count")  # = linear_num_key_heads
    time_step = meta._scalar(f"{arch}.ssm.time_step_rank")  # = linear_num_value_heads
    inner_size = meta._scalar(f"{arch}.ssm.inner_size")  # = value_dim
    conv_kernel = meta._scalar(f"{arch}.ssm.conv_kernel")  # = conv kernel size

    cfg: dict = {}
    if state_size is not None:
        cfg["linear_key_head_dim"] = int(state_size)
    if group_count is not None:
        cfg["linear_num_key_heads"] = int(group_count)
    if time_step is not None:
        cfg["linear_num_value_heads"] = int(time_step)
    if inner_size is not None and time_step is not None and int(time_step) > 0:
        cfg["linear_value_head_dim"] = int(inner_size) // int(time_step)
    if conv_kernel is not None:
        cfg["linear_conv_kernel_dim"] = int(conv_kernel)
    return cfg


def _v_head_count_from_shapes(shapes: dict, block_idx: int):
    """Return num_v_heads from the ssm_a / ssm_dt.bias shape, when the block has one.

    GGUFReader tensor.shape is the GGUF ne array (reversed from numpy).  For a
    1-D tensor, ne = [num_v_heads], so shape[0] = num_v_heads.
    """
    ssm_a_shape = shapes.get(f"blk.{block_idx}.ssm_a") or shapes.get(f"blk.{block_idx}.ssm_dt.bias")
    return int(ssm_a_shape[0]) if ssm_a_shape else None


def _v_head_dim_from_shapes(shapes: dict, block_idx: int):
    """Return head_v_dim from the ssm_norm.weight shape, when the block has one."""
    ssm_norm_shape = shapes.get(f"blk.{block_idx}.ssm_norm.weight")
    return int(ssm_norm_shape[0]) if ssm_norm_shape else None


def _conv_shape_from_shapes(shapes: dict, block_idx: int):
    """Return ``(kernel_size, conv_dim)`` from the ssm_conv1d.weight shape, when present."""
    ssm_conv1d_shape = shapes.get(f"blk.{block_idx}.ssm_conv1d.weight")
    if not ssm_conv1d_shape or len(ssm_conv1d_shape) < 2:
        return None
    # GGUFReader reverses GGUF ne, so shape = [kernel_size, conv_dim].
    # (Verified: shape[0]=kernel_size, shape[1]=conv_dim for Qwen3.5 GGUF files.)
    return int(ssm_conv1d_shape[0]), int(ssm_conv1d_shape[1])


def _fill_linear_attn_config_from_shapes(cfg: dict, shapes: dict, block_idx: int) -> None:
    """Fill the GatedDeltaNet fields the metadata did not carry, from tensor shapes."""
    if "linear_num_value_heads" not in cfg:
        num_v_heads = _v_head_count_from_shapes(shapes, block_idx)
        if num_v_heads is not None:
            cfg["linear_num_value_heads"] = num_v_heads

    if "linear_value_head_dim" not in cfg:
        head_v_dim = _v_head_dim_from_shapes(shapes, block_idx)
        if head_v_dim is not None:
            cfg["linear_value_head_dim"] = head_v_dim

    if "linear_conv_kernel_dim" in cfg and "linear_key_head_dim" in cfg:
        return
    conv_shape = _conv_shape_from_shapes(shapes, block_idx)
    if conv_shape is None:
        return
    kernel_size, conv_dim = conv_shape
    cfg.setdefault("linear_conv_kernel_dim", kernel_size)
    if "linear_num_key_heads" in cfg and "linear_key_head_dim" in cfg:
        return
    # conv_dim = key_dim * 2 + value_dim
    num_v_heads = cfg.get("linear_num_value_heads", 32)
    head_v_dim = cfg.get("linear_value_head_dim", 128)
    key_dim = (conv_dim - num_v_heads * head_v_dim) // 2
    # Assume key_head_dim == value_head_dim (standard in Qwen3.5).
    head_k_dim = head_v_dim
    cfg.setdefault("linear_key_head_dim", head_k_dim)
    if "linear_num_key_heads" not in cfg and head_k_dim > 0:
        cfg["linear_num_key_heads"] = key_dim // head_k_dim


def _infer_linear_attn_config(meta, linear_blocks: frozenset) -> dict:
    """Infer :class:`~eole.modules.gdn.layer.GatedDeltaNet` hyper-parameters.

    Parameters are read from GGUF metadata when available (preferred), and
    fall back to inference from tensor shapes.  The returned dict contains
    the keys expected by ``TransformerDecoderConfig`` (``layer_types``,
    ``linear_num_value_heads``, ``linear_value_head_dim``,
    ``linear_num_key_heads``, ``linear_key_head_dim``,
    ``linear_conv_kernel_dim``).

    GGUF metadata mapping (written by llama.cpp's Qwen3NextModel):
      ``{arch}.ssm.state_size``     → ``linear_key_head_dim``
      ``{arch}.ssm.group_count``    → ``linear_num_key_heads``
      ``{arch}.ssm.time_step_rank`` → ``linear_num_value_heads``
      ``{arch}.ssm.inner_size``     → ``linear_value_head_dim * linear_num_value_heads``
      ``{arch}.ssm.conv_kernel``    → ``linear_conv_kernel_dim``
    """
    if not linear_blocks:
        return {}

    cfg = _linear_attn_config_from_metadata(meta, meta.arch)  # e.g. "qwen35", "qwen3next"
    shapes: dict[str, list] = {t.name: list(t.shape) for t in meta.tensors}
    _fill_linear_attn_config_from_shapes(cfg, shapes, min(linear_blocks))

    n_layers = meta.decoder_block_count
    cfg["layer_types"] = ["linear_attention" if i in linear_blocks else "full_attention" for i in range(n_layers)]
    return cfg


# ---------------------------------------------------------------------------
# GGUF metadata reader
# ---------------------------------------------------------------------------


class GGUFMetadata:
    """Thin wrapper around :class:`gguf.GGUFReader` exposing typed metadata."""

    def __init__(self, path: str):
        try:
            from gguf import GGUFReader
        except ImportError:
            raise ImportError("Install 'gguf': pip install gguf")
        self._reader = GGUFReader(path)
        self._fields = {f.name: f for f in self._reader.fields.values()}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_field(self, key: str):
        return self._fields.get(key)

    def _scalar(self, key: str, default=None):
        """Return the Python scalar value of a GGUF metadata field."""
        field = self._get_field(key)
        if field is None or not field.data:
            return default
        # field.data is a list of part indices; the last one holds the value
        raw = field.parts[field.data[-1]]
        val = raw.tolist()
        if isinstance(val, list):
            return val[0] if len(val) == 1 else val
        return val

    def _str(self, key: str, default: str = "") -> str:
        """Return a string metadata field decoded from UTF-8 bytes."""
        field = self._get_field(key)
        if field is None or not field.data:
            return default
        raw = field.parts[field.data[-1]]
        return bytes(raw).decode("utf-8", errors="replace")

    def _str_list(self, key: str) -> list[str]:
        """Return a list-of-strings metadata field."""
        field = self._get_field(key)
        if field is None:
            return []
        return [bytes(field.parts[idx]).decode("utf-8", errors="replace") for idx in field.data]

    def _a(self, template: str) -> str:
        """Substitute ``{arch}`` in a metadata key template."""
        return template.format(arch=self.arch)

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------

    @property
    def arch(self) -> str:
        return self._str("general.architecture", "llama")

    @property
    def model_name(self) -> str:
        return self._str("general.name", "")

    # ------------------------------------------------------------------
    # Model hyperparameters
    # ------------------------------------------------------------------

    @property
    def block_count(self) -> int:
        return int(self._scalar(self._a("{arch}.block_count"), 0))

    @property
    def nextn_predict_layers(self) -> int:
        count = int(self._scalar(self._a("{arch}.nextn_predict_layers"), 0))
        if count < 0 or (count != 0 and count >= self.block_count):
            raise ValueError("Invalid GGUF nextn_predict_layers count")
        if count and self.arch not in ("qwen35", "qwen35moe"):
            raise ValueError("GGUF MTP conversion currently supports Qwen3.5-family layouts only")
        return count

    @property
    def decoder_block_count(self) -> int:
        return self.block_count - self.nextn_predict_layers

    @property
    def context_length(self) -> int:
        return int(self._scalar(self._a("{arch}.context_length"), 2048))

    @property
    def embedding_length(self) -> int:
        return int(self._scalar(self._a("{arch}.embedding_length"), 512))

    @property
    def feed_forward_length(self) -> int:
        return int(self._scalar(self._a("{arch}.feed_forward_length"), 0))

    @property
    def expert_feed_forward_length(self) -> int:
        return int(self._scalar(self._a("{arch}.expert_feed_forward_length"), 0))

    @property
    def head_count(self) -> int:
        return int(self._scalar(self._a("{arch}.attention.head_count"), 8))

    @property
    def head_count_kv(self) -> Optional[int]:
        v = self._scalar(self._a("{arch}.attention.head_count_kv"), None)
        return int(v) if v is not None else None

    @property
    def head_dim(self) -> Optional[int]:
        v = self._scalar(self._a("{arch}.attention.key_length"), None)
        return int(v) if v is not None else None

    @property
    def norm_rms_eps(self) -> float:
        return float(self._scalar(self._a("{arch}.attention.layer_norm_rms_epsilon"), 1e-5))

    @property
    def norm_eps(self) -> float:
        return float(self._scalar(self._a("{arch}.attention.layer_norm_epsilon"), 1e-5))

    @property
    def vocab_size(self) -> int:
        v = self._scalar(self._a("{arch}.vocab_size"), None)
        if v is not None:
            return int(v)
        return max(len(self.tokens), 32000)

    @property
    def rope_freq_base(self) -> float:
        return float(self._scalar(self._a("{arch}.rope.freq_base"), 10000.0))

    @property
    def rope_dim_count(self) -> Optional[int]:
        v = self._scalar(self._a("{arch}.rope.dimension_count"), None)
        return int(v) if v is not None else None

    @property
    def rope_dim_sections(self) -> Optional[list]:
        """MRoPE section sizes (`{arch}.rope.dimension_sections`).

        Present in Qwen3.5-VL and similar multi-modal models that apply
        different RoPE frequencies to each section of the head dimension.
        Maps to ``xdrope_section`` in the EOLE ``rope_config``.

        GGUF arrays are sometimes padded with trailing zeros (e.g. the
        Qwen3.5-9B GGUF stores ``[11, 11, 10, 0]`` instead of
        ``[11, 11, 10]``).  Trailing zeros are stripped so that
        ``xdrope_section`` matches the three-element T/H/W layout expected
        by :func:`~eole.modules.attention.rope.apply_rotary_pos_emb_xdrope`.

        **Implementation note**: for GGUF ARRAY fields, gguf-python stores one
        index per element in ``field.data``, each pointing to a separate 1-element
        numpy array in ``field.parts``.  Reading only ``field.parts[field.data[-1]]``
        would give just the *last* element (the trailing zero), so we must iterate
        over *all* indices in ``field.data``.
        """
        field = self._get_field(self._a("{arch}.rope.dimension_sections"))
        if field is None:
            return None
        try:
            # Collect all element values: each field.data[i] is an index into
            # field.parts pointing to a 1-element numpy array for that element.
            sections = [pv for idx in field.data for pv in field.parts[idx].tolist()]
            # Strip trailing zeros (GGUF null-padding artefact).
            while sections and sections[-1] == 0:
                sections.pop()
            return sections if sections else None
        except Exception:
            return None

    @property
    def rope_scaling_type(self) -> Optional[str]:
        return self._str(self._a("{arch}.rope.scaling.type"), "") or None

    @property
    def rope_scaling_factor(self) -> Optional[float]:
        v = self._scalar(self._a("{arch}.rope.scaling.factor"), None)
        return float(v) if v is not None else None

    @property
    def rope_scaling_original_ctx_len(self) -> Optional[int]:
        v = self._scalar(self._a("{arch}.rope.scaling.original_context_length"), None)
        return int(v) if v is not None else None

    @property
    def expert_count(self) -> int:
        return int(self._scalar(self._a("{arch}.expert_count"), 0))

    @property
    def expert_used_count(self) -> int:
        return int(self._scalar(self._a("{arch}.expert_used_count"), 0))

    @property
    def use_parallel_residual(self) -> bool:
        v = self._scalar(self._a("{arch}.use_parallel_residual"), None)
        return bool(v) if v is not None else False

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------

    @property
    def tokenizer_model(self) -> str:
        return self._str("tokenizer.ggml.model", "llama")

    @property
    def tokens(self) -> list[str]:
        return self._str_list("tokenizer.ggml.tokens")

    @property
    def token_types(self) -> list:
        field = self._get_field("tokenizer.ggml.token_type")
        if field is None:
            return []
        return [value for index in field.data for value in field.parts[index].tolist()]

    @property
    def merges(self) -> list[str]:
        return self._str_list("tokenizer.ggml.merges")

    @property
    def bos_token_id(self) -> Optional[int]:
        v = self._scalar("tokenizer.ggml.bos_token_id", None)
        return int(v) if v is not None else None

    @property
    def eos_token_id(self) -> Optional[int]:
        v = self._scalar("tokenizer.ggml.eos_token_id", None)
        return int(v) if v is not None else None

    @property
    def unk_token_id(self) -> Optional[int]:
        v = self._scalar("tokenizer.ggml.unknown_token_id", None)
        return int(v) if v is not None else None

    @property
    def pad_token_id(self) -> Optional[int]:
        v = self._scalar("tokenizer.ggml.padding_token_id", None)
        return int(v) if v is not None else None

    @property
    def add_bos_token(self) -> bool:
        v = self._scalar("tokenizer.ggml.add_bos_token", None)
        return bool(v) if v is not None else True

    @property
    def chat_template(self) -> Optional[str]:
        raw = self._str("tokenizer.chat_template", "")
        return raw if raw else None

    @property
    def hf_tokenizer_json(self) -> Optional[str]:
        """Embedded HuggingFace tokenizer.json (if present in the GGUF)."""
        raw = self._str("tokenizer.huggingface.json", "")
        return raw if raw else None

    # ------------------------------------------------------------------
    # Tensors
    # ------------------------------------------------------------------

    @property
    def tensors(self):
        return self._reader.tensors


# ---------------------------------------------------------------------------
# Config building
# ---------------------------------------------------------------------------

_RMS_NORM_ARCHS = frozenset(
    "llama mistral mixtral qwen2 qwen2moe qwen3 qwen3moe qwen35 phi3 deepseek2 "
    "falcon gemma gemma2 gemma3 llama4 deci grok starcoder2".split()
)
_SWIGLU_ARCHS = frozenset(
    "llama mistral mixtral qwen2 qwen2moe qwen3 qwen3moe qwen35 phi3 deepseek2 "
    "gemma gemma2 gemma3 llama4 deci grok starcoder2".split()
)
# Architectures that apply per-head RMS normalisations to Q and K before
# (or after) RoPE.  These require query_norm=True / key_norm=True in the
# decoder config so that MultiHeadedAttention creates the norm modules and
# the stored q_norm / k_norm weights can be loaded.
_QK_NORM_ARCHS = frozenset("qwen3 qwen3moe qwen35 gemma3 deepseek2".split())
# Architectures whose attention uses gated queries (Qwen3.5 style).
# The linear_query projection has doubled output size: first half is the
# actual query, second half is the sigmoid gate.  Without q_gating=True the
# GGUFLinear forward pass crashes because it tries to reshape (out=4096)
# a dequantized buffer that has 8192*in_features elements.
_Q_GATING_ARCHS = frozenset("qwen35".split())
# Architectures that use Gemma-style RMS norm (scaled by 1 + weight, not just
# weight).  Must match eole.models.hf_mappings.LN_TABLE.
_GEMMA_RMS_ARCHS = frozenset("gemma2 gemma3 qwen35 qwen35moe".split())

# Qwen3.5 MRoPE frequency sections do not change split-half coordinate pairing.
# Retain the existing handling for other GGUF architectures.
_MROPE_INTERLEAVE_ARCHS = frozenset("qwen2vl qwen3vl qwen3vlmoe".split())


def _packed_module_paths(written):
    """Select packed decoder and MTP modules without replacing float neighbors."""
    return sorted(name.removesuffix(".gguf_qtype") for name in written if name.endswith(".gguf_qtype"))


def build_model_config(meta: GGUFMetadata, linear_blocks: frozenset = frozenset()) -> dict:
    """Build an EOLE ``model_config`` dict from GGUF metadata.

    Args:
        meta: Parsed GGUF metadata.
        linear_blocks: Set of block indices detected as linear-attention (SSM/GatedDeltaNet)
            blocks.  When non-empty, ``layer_types`` and GatedDeltaNet hyper-parameters
            are added to the returned config.
    """
    arch = meta.arch.lower()
    model_config = _base_model_config(meta, arch)
    _apply_rope_metadata(model_config, meta, arch)
    _apply_expert_metadata(model_config, meta)
    _apply_architecture_overrides(model_config, meta, arch)
    _apply_decoder_overrides(model_config, meta, arch, linear_blocks)
    return model_config


def _base_model_config(meta: GGUFMetadata, arch: str) -> dict:
    """Build the config skeleton shared by every GGUF architecture."""
    hidden_size = meta.embedding_length
    use_rms = arch in _RMS_NORM_ARCHS
    # Gemma2/3 and Qwen3.5 use a scaled variant (weight + 1) of RMS norm.
    if arch in _GEMMA_RMS_ARCHS:
        layer_norm = "gemma-rms"
    elif use_rms:
        layer_norm = "rms"
    else:
        layer_norm = "standard"
    return {
        "layers": meta.decoder_block_count,
        "hidden_size": hidden_size,
        "heads": meta.head_count,
        "transformer_ff": meta.feed_forward_length,
        "mlp_activation_fn": "gated-silu" if arch in _SWIGLU_ARCHS else "gelu",
        "layer_norm": layer_norm,
        "norm_eps": meta.norm_rms_eps if use_rms else meta.norm_eps,
        "add_qkvbias": False,
        "add_final_linear_bias": False,
        "add_ffnbias": False,
        "shared_layer_norm": False,
        "generator_bias": False,
        "rope_config": {
            "rotary_interleave": False,
            "rotary_theta": meta.rope_freq_base,
        },
        "max_position_embeddings": meta.context_length,
        "embeddings": {
            "position_encoding_type": PositionEncodingType.Rotary,
            "n_positions": 0,
            # Embedding vectors must match the model's hidden dimension.
            # EmbeddingsConfig.tgt_word_vec_size defaults to 512, so we must
            # set it explicitly here or the decoder will process 512-dim
            # tensors regardless of the actual hidden_size.
            "src_word_vec_size": hidden_size,
            "tgt_word_vec_size": hidden_size,
        },
    }


def _apply_rope_metadata(model_config: dict, meta: GGUFMetadata, arch: str) -> None:
    """Add the attention widths and the rope geometry the metadata carries."""
    rope_config = model_config["rope_config"]
    if meta.head_count_kv is not None:
        model_config["heads_kv"] = meta.head_count_kv
    if meta.head_dim is not None:
        model_config["head_dim"] = meta.head_dim
    # Rotary dimension
    effective_head_dim = meta.head_dim if meta.head_dim is not None else meta.embedding_length // meta.head_count
    rope_config["rotary_dim"] = meta.rope_dim_count if meta.rope_dim_count is not None else effective_head_dim
    # MRoPE section sizes (xdrope_section in EOLE): present in multimodal models
    # like Qwen3.5-VL that partition the head dimension into independent RoPE sections.
    if meta.rope_dim_sections is not None:
        rope_config["xdrope_section"] = meta.rope_dim_sections
    if arch in _MROPE_INTERLEAVE_ARCHS:
        rope_config["rotary_interleave"] = True
    # Rope scaling (e.g. yarn, linear) from GGUF rope.scaling.* metadata.
    if meta.rope_scaling_type is not None:
        rope_config["scaling_type"] = meta.rope_scaling_type
        if meta.rope_scaling_factor is not None:
            rope_config["scaling_factor"] = meta.rope_scaling_factor
        if meta.rope_scaling_original_ctx_len is not None:
            rope_config["original_max_position_embeddings"] = meta.rope_scaling_original_ctx_len


def _apply_expert_metadata(model_config: dict, meta: GGUFMetadata) -> None:
    """Declare the expert counts of a sparse model."""
    if meta.expert_count > 0:
        model_config["num_experts"] = meta.expert_count
        model_config["num_experts_per_tok"] = meta.expert_used_count or 2
        if meta.expert_feed_forward_length:
            model_config["moe_transformer_ff"] = meta.expert_feed_forward_length


def _apply_architecture_overrides(model_config: dict, meta: GGUFMetadata, arch: str) -> None:
    """Apply the per-architecture flags that live at the model level."""
    if arch == "phi2":
        model_config.update(
            parallel_residual=True,
            shared_layer_norm=True,
            add_qkvbias=True,
            add_final_linear_bias=True,
            add_ffnbias=True,
        )
    # Qwen2 has Q/K/V projection biases in the decoder; Qwen3 and Qwen3.5 VL
    # do not.  The vision encoder's add_qkvbias is set separately in
    # build_vision_encoder_config and is always True (the encoder has biases).
    if arch == "qwen2":
        model_config.update(add_qkvbias=True, add_final_linear_bias=False)
    if meta.use_parallel_residual:
        model_config["parallel_residual"] = True
    if arch in ("gemma2", "gemma3"):
        model_config["ffn_layernorm"] = True


def _apply_decoder_overrides(model_config: dict, meta: GGUFMetadata, arch: str, linear_blocks: frozenset) -> None:
    """Apply the flags that belong to the decoder sub-config only.

    These fields exist on both the encoder and the decoder config, so setting
    them at model level would also reach the vision encoder of a VLM.
    """
    if arch in ("gemma", "gemma2", "gemma3", "gemma4"):
        attention_cap = meta._scalar(f"{arch}.attn_logit_softcapping", 50.0 if arch == "gemma2" else None)
        final_cap = meta._scalar(f"{arch}.final_logit_softcapping", 30.0 if arch == "gemma2" else None)
        if attention_cap:
            model_config.setdefault("decoder", {})["attention_softcap"] = attention_cap
        if final_cap:
            model_config.setdefault("decoder", {})["final_logit_softcap"] = final_cap
    if arch in _QK_NORM_ARCHS:
        model_config.setdefault("decoder", {}).update(
            query_norm=True,
            key_norm=True,
        )
    if arch in _Q_GATING_ARCHS:
        model_config.setdefault("decoder", {}).update(q_gating=True)
    # Hybrid models: add layer_types and GatedDeltaNet hyper-parameters.
    if linear_blocks:
        model_config.setdefault("decoder", {}).update(_infer_linear_attn_config(meta, linear_blocks))
    if meta.nextn_predict_layers:
        model_config.setdefault("decoder", {}).update(num_mtp_heads=meta.nextn_predict_layers, mtp_emb_norm=True)


# ---------------------------------------------------------------------------
# Tensor-name → EOLE leaf module name (for quant_layers detection)
# ---------------------------------------------------------------------------

# These are the leaf module names (last path component) that correspond to
# linear layers inside a transformer block.
_QUANTIZABLE_SUFFIXES = frozenset(
    "attn_q attn_k attn_v attn_output attn_qkv "
    "ffn_gate ffn_up ffn_down ffn_gate_up "
    "ffn_gate_exps ffn_up_exps ffn_down_exps".split()
)

# Map suffix → EOLE leaf module name  (only the first component of the mapped path)
_SUFFIX_TO_EOLE_LEAF: dict[str, str] = {
    "attn_q": "linear_query",
    "attn_k": "linear_keys",
    "attn_v": "linear_values",
    "attn_output": "final_linear",
    "attn_qkv": "qkv_proj",
    "ffn_gate": "gate_up_proj",
    "ffn_up": "up_proj",
    "ffn_down": "down_proj",
    "ffn_gate_up": "gate_up_proj",
    "ffn_gate_exps": "experts_gate_up",
    "ffn_up_exps": "experts_up",
    "ffn_down_exps": "experts_down",
    "ffn_gate_inp": "gate",
}


def _detect_quant_layers(tensors) -> tuple[list[str], str]:
    """Scan tensors and return (quant_layers, dominant_qtype_name).

    ``quant_layers`` contains the EOLE leaf-module names of all layers that
    carry at least one quantised tensor.
    ``dominant_qtype_name`` is the name of the most-common quantisation type
    across those tensors (e.g. ``"Q4_K"``).
    """
    from collections import Counter

    quant_leaf_set: set[str] = set()
    qtype_counter: Counter = Counter()

    for tensor in tensors:
        m = re.fullmatch(r"blk\.\d+\.(.*?)(?:\.weight|\.bias)?$", tensor.name)
        if not m:
            continue
        raw_suffix = m.group(1)
        # Strip any ".weight" / ".bias" that might still be in raw_suffix
        base_suffix = raw_suffix.rsplit(".", 1)[0] if "." in raw_suffix else raw_suffix
        if base_suffix not in _QUANTIZABLE_SUFFIXES:
            continue
        if _is_float_type(tensor.tensor_type.name):
            continue
        leaf = _SUFFIX_TO_EOLE_LEAF.get(base_suffix)
        if leaf:
            quant_leaf_set.add(leaf)
        qtype_counter[tensor.tensor_type.name] += 1

    dominant_qtype = qtype_counter.most_common(1)[0][0] if qtype_counter else ""
    return sorted(quant_leaf_set), dominant_qtype


# ---------------------------------------------------------------------------
# Tokenizer helpers
# ---------------------------------------------------------------------------

_TOKEN_TYPE_CONTROL = 3  # ggml token type: control (BOS/EOS/…)


def _qwen_hf_tokenizer_json(meta):
    """Reconstruct Qwen's byte-level BPE with atomic added/control tokens."""
    from tokenizers import Tokenizer, AddedToken, Regex, models, pre_tokenizers, decoders

    if meta._str("tokenizer.ggml.pre", "") not in ("qwen2", "qwen35") or not meta.merges:
        raise ValueError("Unsupported Qwen GGUF tokenizer metadata; provide --hf_tokenizer tokenizer.json")
    tokens = meta.tokens
    types = meta.token_types
    if len(types) != len(tokens):
        raise ValueError("Incomplete Qwen GGUF token types; provide --hf_tokenizer tokenizer.json")
    merges = [tuple(merge.split(" ", 1)) for merge in meta.merges]
    tokenizer = Tokenizer(models.BPE(vocab={token: idx for idx, token in enumerate(tokens)}, merges=merges))
    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [AddedToken(token, normalized=False, special=True) for token, kind in zip(tokens, types) if kind in (3, 4)]
    )
    for token in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        idx = tokenizer.token_to_id(token)
        if idx is None or tokenizer.encode(token, add_special_tokens=False).ids != [idx]:
            raise ValueError("Missing Qwen chat control tokens; provide --hf_tokenizer tokenizer.json")
    return tokenizer.to_str()


def _set_qwen_tokenizer_specials(meta, vocabs):
    """Qwen chat has no prepended BOS; endoftext is padding, im_end is EOS."""
    if meta.arch not in ("qwen35", "qwen35moe"):
        return
    if "<|endoftext|>" not in meta.tokens or "<|im_end|>" not in meta.tokens:
        raise ValueError("Qwen GGUF is missing expected padding/EOS tokens")
    vocabs["specials"].pop("bos_token", None)
    vocabs["specials"].update(pad_token="<|endoftext|>", eos_token="<|im_end|>")
    vocabs["decoder_start_token"] = ""


def _vocab_specials_from_ids(meta: GGUFMetadata, tokens: list, vocabs: dict) -> None:
    """Record the bos/eos/unk/pad strings the GGUF declares token IDs for."""

    def _tok(tid):
        return tokens[tid] if tid is not None and 0 <= tid < len(tokens) else None

    for field, tid in (
        ("bos_token", meta.bos_token_id),
        ("eos_token", meta.eos_token_id),
        ("unk_token", meta.unk_token_id),
    ):
        text = _tok(tid)
        if text:
            vocabs["specials"][field] = text

    pad = _tok(meta.pad_token_id)
    if pad:
        vocabs["specials"]["pad_token"] = pad
    else:
        vocabs["specials"].setdefault("pad_token", DefaultTokens.PAD)


def _write_tokenizer_model(output_dir: str, merges) -> tuple:
    """Write the tokenizer model file the GGUF implies, and return (basename, gpt2_pretok)."""
    if merges:
        with open(os.path.join(output_dir, "bpe.model"), "w", encoding="utf-8") as f:
            f.write("v3;false;false;false;Ġ;Ġ\n")
            for merge in merges:
                f.write(merge + "\n")
        return "bpe.model", True

    sp_path = os.path.join(output_dir, "sentencepiece.model")
    if not os.path.exists(sp_path):
        open(sp_path, "wb").close()  # placeholder
    return "sentencepiece.model", False


def _padded_vocab_list(tokens, declared: int) -> list:
    """Pad the GGUF token list up to the declared vocabulary size."""
    vocab_list = list(tokens)
    while len(vocab_list) < declared:
        vocab_list.append(f"{DefaultTokens.VOCAB_PAD}{len(vocab_list)}")
    return vocab_list


def _pretok_vocab_list(vocab_list: list, vocabs: dict) -> list:
    """Map GPT-2's byte-level block 0 to the eole padding token."""
    vocab_list = [DefaultTokens.PAD if t == "Ā" else t for t in vocab_list]
    if DefaultTokens.PAD in vocab_list:
        vocabs["specials"]["pad_token"] = DefaultTokens.PAD
    return vocab_list


def _extract_vocab_from_gguf(meta: GGUFMetadata, vocabs: dict, output_dir: str) -> tuple:
    """Extract vocab from GGUF and write tokenizer artefacts.

    Returns ``(src_vocab, tokenizer_basename, gpt2_pretok)``.
    """
    if pyonmttok is None:
        raise ImportError("Install pyonmttok: pip install pyonmttok")

    tokens = meta.tokens
    if not tokens:
        raise ValueError("GGUF file contains no tokenizer.ggml.tokens")

    _vocab_specials_from_ids(meta, tokens, vocabs)
    tokenizer_basename, gpt2_pretok = _write_tokenizer_model(output_dir, meta.merges)
    vocab_list = _padded_vocab_list(tokens, meta.vocab_size)
    if gpt2_pretok:
        vocab_list = _pretok_vocab_list(vocab_list, vocabs)
    return pyonmttok.build_vocab_from_tokens(vocab_list), tokenizer_basename, gpt2_pretok


def _existing_tokenizer_json(hf_tokenizer):
    """Resolve ``--hf_tokenizer`` to a ``tokenizer.json`` file, or None."""
    if hf_tokenizer is None:
        return None
    path = hf_tokenizer
    if os.path.isdir(path):
        candidate = os.path.join(path, "tokenizer.json")
        if os.path.exists(candidate):
            path = candidate
    if not os.path.isfile(path):
        raise ValueError("--hf_tokenizer must point to an existing tokenizer.json file or directory")
    return path


def _embedded_tokenizer_json(meta: GGUFMetadata, args):
    """Return the ``tokenizer.json`` text the GGUF carries, when it carries one."""
    embedded = meta.hf_tokenizer_json
    if args.hf_tokenizer is None and embedded is None and meta.arch in ("qwen35", "qwen35moe"):
        if args.tokenizer != "hf":
            raise ValueError("Qwen GGUF chat requires --tokenizer hf to preserve control tokens")
        embedded = _qwen_hf_tokenizer_json(meta)
    return embedded


def _vocab_from_hf_tok(meta: GGUFMetadata, tok_data: dict, vocabs: dict):
    """Build the vocab from a parsed ``tokenizer.json``, filling ``specials`` from it."""
    vocabulary = tok_data.get("model", {}).get("vocab", {})
    vlist = [f"{DefaultTokens.VOCAB_PAD}{idx}" for idx in range(meta.vocab_size)]
    for token, idx in vocabulary.items():
        if idx >= len(vlist):
            raise ValueError("HF tokenizer vocabulary exceeds GGUF embedding dimensions")
        vlist[idx] = token
    declared = meta.vocab_size
    while len(vlist) < declared:
        vlist.append(f"{DefaultTokens.VOCAB_PAD}{len(vlist)}")
    for tok in tok_data.get("added_tokens", []):
        idx = tok["id"]
        if 0 <= idx < len(vlist):
            vlist[idx] = tok["content"]
    for field in ["bos_token", "eos_token", "unk_token", "pad_token"]:
        val = tok_data.get(field)
        if isinstance(val, str):
            vocabs["specials"][field] = val
        elif isinstance(val, dict):
            vocabs["specials"][field] = val.get("content", "")
    return pyonmttok.build_vocab_from_tokens(vlist) if pyonmttok else None


def _adopt_tokenizer_file(tok_path, output_dir, meta, vocabs):
    """Copy a ``tokenizer.json`` into the output directory and build its vocab."""
    import shutil

    dest_tok = os.path.join(output_dir, "tokenizer.json")
    if os.path.normpath(tok_path) != os.path.normpath(dest_tok):
        shutil.copy2(tok_path, dest_tok)
    with open(dest_tok, encoding="utf-8") as fh:
        tok_data = json.load(fh)
    return dest_tok, _vocab_from_hf_tok(meta, tok_data, vocabs)


def _write_embedded_tokenizer(embedded_json, output_dir):
    """Write the ``tokenizer.json`` embedded in the GGUF into the output directory."""
    dest_tok = os.path.join(output_dir, "tokenizer.json")
    tok_data = json.loads(embedded_json)
    with open(dest_tok, "w", encoding="utf-8") as fh:
        json.dump(tok_data, fh, indent=2, ensure_ascii=False)
    return dest_tok, tok_data


def _onmt_transforms(tokenizer_basename, gpt2_pretok):
    """Return the onmt tokenize transforms for a tokenizer rebuilt from the GGUF."""
    subword_type = "bpe" if gpt2_pretok else "sentencepiece"
    return ["onmt_tokenize", "filtertoolong"], {
        "filtertoolong": {"src_seq_length": 512, "tgt_seq_length": 512},
        "onmt_tokenize": {
            "src_subword_type": subword_type,
            "src_subword_model": os.path.join("${MODEL_PATH}", tokenizer_basename),
            "gpt2_pretok": gpt2_pretok,
        },
    }


def _resolve_tokenizer(meta: GGUFMetadata, args, vocabs: dict) -> tuple:
    """Pick the tokenizer source and return ``(src_vocab, transforms, transforms_configs)``.

    An explicit ``--hf_tokenizer`` wins, then a ``tokenizer.json`` embedded in the
    GGUF, then a tokenizer rebuilt from the raw GGUF tokens and merges.
    """
    hf_tok_path = _existing_tokenizer_json(args.hf_tokenizer)
    embedded = _embedded_tokenizer_json(meta, args)

    if hf_tok_path is not None:
        dest_tok, src_vocab = _adopt_tokenizer_file(hf_tok_path, args.output, meta, vocabs)
        return src_vocab, ["huggingface_tokenize"], {"huggingface_tokenize": {"path": dest_tok}}

    if embedded is not None:
        dest_tok, tok_data = _write_embedded_tokenizer(embedded, args.output)
        print(f"  Extracted embedded tokenizer.json → {dest_tok}")
        src_vocab = _vocab_from_hf_tok(meta, tok_data, vocabs)
        return src_vocab, ["huggingface_tokenize"], {"huggingface_tokenize": {"path": dest_tok}}

    print("  Extracting tokenizer from GGUF …")
    src_vocab, tokenizer_basename, gpt2_pretok = _extract_vocab_from_gguf(meta, vocabs, args.output)
    if args.tokenizer == "hf":
        tok_path = os.path.join(args.output, "tokenizer.json")
        if os.path.exists(tok_path):
            return src_vocab, ["huggingface_tokenize"], {"huggingface_tokenize": {"path": tok_path}}
    transforms, transforms_configs = _onmt_transforms(tokenizer_basename, gpt2_pretok)
    return src_vocab, transforms, transforms_configs


def _finalize_vocab_specials(meta: GGUFMetadata, vocabs: dict) -> list:
    """Fill the special tokens and decoder start, and return the optional EOS tokens."""
    optional_eos: list = []
    eos_id = meta.eos_token_id
    tokens = meta.tokens
    for tid, ttype in enumerate(meta.token_types):
        if ttype == _TOKEN_TYPE_CONTROL and tid != eos_id and tid < len(tokens):
            optional_eos.append(tokens[tid])

    # Fill any special tokens still missing from GGUF token-ID metadata.
    # This is needed when the tokenizer came from a HF tokenizer.json that
    # stores specials only in tokenizer_config.json (not in tokenizer.json).
    special_ids = {
        "bos_token": meta.bos_token_id,
        "eos_token": meta.eos_token_id,
        "unk_token": meta.unk_token_id,
        "pad_token": meta.pad_token_id,
    }
    for field, tok_id in special_ids.items():
        if field not in vocabs["specials"] and tok_id is not None and tok_id < len(tokens):
            vocabs["specials"][field] = tokens[tok_id]

    if meta.add_bos_token and "bos_token" in vocabs["specials"]:
        vocabs["decoder_start_token"] = vocabs["specials"]["bos_token"]
    else:
        vocabs["decoder_start_token"] = ""

    _set_qwen_tokenizer_specials(meta, vocabs)
    if meta.arch in ("qwen35", "qwen35moe"):
        optional_eos = []  # Other control tokens are not end-of-generation markers.
    return optional_eos


def _write_vocab_files(output_dir, vocabs: dict, src_vocab) -> None:
    """Write ``vocab.json`` and ``vocab.txt`` when a vocabulary was built."""
    if src_vocab is None:
        return
    vocabs["src"] = src_vocab
    vocabs["tgt"] = src_vocab
    vocab_dict = vocabs_to_dict(vocabs)
    with open(os.path.join(output_dir, "vocab.json"), "w", encoding="utf-8") as fh:
        json.dump(vocab_dict, fh, indent=2, ensure_ascii=False)
    with open(os.path.join(output_dir, "vocab.txt"), "w", encoding="utf-8") as fh:
        for tok in vocab_dict["src"]:
            fh.write(tok.replace("\n", DefaultTokens.SEP) + "\n")


# ---------------------------------------------------------------------------
# Tensor conversion
# ---------------------------------------------------------------------------


def _tensor_to_torch(tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Convert a single GGUF ReaderTensor to a torch.Tensor.

    For quantised types (Q4_K, Q8_0, …) the raw ``uint8`` block data is
    stored as-is.  The companion ``gguf_qtype`` tensor carries the
    :class:`gguf.GGMLQuantizationType` integer value so that
    :class:`~eole.modules.quant.gguf_linear.GGUFLinear` can dequantize correctly
    at inference time.

    For float types (F16, BF16, F32) the tensor is cast to *target_dtype*.

    **BF16 special case**: gguf-python returns BF16 tensors as raw ``uint8``
    bytes (block_size=1, type_size=2) rather than a native float dtype,
    because NumPy has no bfloat16 type.  The resulting tensor has shape
    ``(out_features, in_features * 2)`` with dtype ``uint8``.  We reinterpret
    every consecutive pair of bytes as a ``bfloat16`` value (identical to how
    vLLM's ``gguf_quant_weights_iterator`` handles this case) and then cast to
    *target_dtype*.  Without this fix the raw bytes would be stored as-is and
    loaded back as garbage float values.

    Returns ``(tensor, qtype_tensor_or_None)``.
    ``qtype_tensor_or_None`` is a ``torch.int32`` scalar when the tensor is
    quantised; ``None`` for float tensors.
    """
    import numpy as np

    tname = tensor.tensor_type.name
    data = tensor.data  # numpy ndarray

    if _is_float_type(tname):
        t = torch.from_numpy(data.copy())
        if not t.is_floating_point() and tname == "BF16":
            # gguf-python returns BF16 data as raw uint8 bytes.
            # Reinterpret each consecutive pair of bytes as bfloat16, then
            # cast to the requested target dtype.  Matches vLLM's handling in
            # gguf_quant_weights_iterator.
            t = t.contiguous().view(torch.bfloat16)
        if t.is_floating_point():
            t = t.to(target_dtype)
        return t, None
    else:
        # Quantized: keep raw uint8 bytes; data.shape is already
        # (out_features, bytes_per_row) for 2-D weights.
        raw = data.copy()
        if raw.dtype != np.uint8:
            raw = raw.view(np.uint8)
        t = torch.from_numpy(raw)  # dtype=torch.uint8
        qtype_t = torch.tensor([tensor.tensor_type.value], dtype=torch.int32)
        return t, qtype_t


# ---------------------------------------------------------------------------
# Shard builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _VReorderParams:
    """Geometry needed to undo llama.cpp's tiled V-head order."""

    num_k_heads: int
    num_v_heads: int
    head_v_dim: int
    head_k_dim: int
    needs_reorder: bool
    num_v_per_k: int


@dataclass
class _ConversionStats:
    """Per-tensor accounting for the conversion summary."""

    n_input: int = 0
    n_filtered: int = 0
    n_quant_weight: int = 0
    n_dequant_weight: int = 0
    n_float_tensor: int = 0
    quant_bytes: int = 0
    dequant_overhead_bytes: int = 0
    float_bytes: int = 0
    skipped: list = dataclass_field(default_factory=list)

    def report(self, meta, written, vision_entries, shard_path):
        """Print what the conversion kept, quantized, dequantized and skipped."""
        n_mapped = self.n_input - len(self.skipped)  # tensors that produced an eole key
        shard_size_mb = os.path.getsize(shard_path) / 1024 / 1024
        # Identity check: n_mapped == n_quant_weight + n_dequant_weight + n_float_tensor
        # Safetensors entries from decoder == n_mapped + n_quant_weight (the gguf_qtype scalars)
        expected_decoder_entries = n_mapped + self.n_quant_weight

        print(f"Decoder GGUF  ({len(meta.tensors)} input tensors):")
        print(f"  {self.n_filtered} filtered (rope_freqs, etc.) \u2192 not written")
        print(f"  {len(self.skipped)} unmapped (no EOLE key) \u2192 not written")
        if self.skipped:
            print(f"    {self.skipped[:5]}{'...' if len(self.skipped) > 5 else ''}")
        print(f"  {self.n_quant_weight} quantized weights \u2192 stored as uint8 ({self.quant_bytes / 1024**2:.0f} MB)")
        if self.n_dequant_weight:
            print(
                f"  {self.n_dequant_weight} quantized embeddings \u2192 dequantized to float16 "
                f"(+{self.dequant_overhead_bytes / 1024**2:.0f} MB overhead vs packed)"
            )
        float_mb = self.float_bytes / 1024**2
        print(f"  {self.n_float_tensor} native float tensors (norms, biases, \u2026) ({float_mb:.0f} MB)")
        print(
            f"  = {n_mapped} tensor EOLE keys + {self.n_quant_weight} gguf_qtype scalars "
            f"= {expected_decoder_entries} decoder safetensors entries"
        )
        if vision_entries:
            print(f"  + {vision_entries} vision encoder entries (from mmproj)")
        print(f"Shard: {shard_path}")
        print(f"  {len(written)} total entries  ({shard_size_mb:.0f} MB)")


def _v_reorder_params(meta, linear_blocks):
    """Read the head geometry llama.cpp reorders when writing a GGUF."""
    cfg = _infer_linear_attn_config(meta, linear_blocks) if linear_blocks else {}
    num_k_heads = cfg.get("linear_num_key_heads", 0)
    num_v_heads = cfg.get("linear_num_value_heads", 0)
    return _VReorderParams(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_v_dim=cfg.get("linear_value_head_dim", 0),
        head_k_dim=cfg.get("linear_key_head_dim", 0),
        needs_reorder=bool(linear_blocks and num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads),
        num_v_per_k=(num_v_heads // num_k_heads) if num_k_heads > 0 else 1,
    )


# Tensors every MTP head carries; a head missing any of them cannot be drafted with.
_MTP_HEAD_TENSORS = (
    "nextn.eh_proj.weight",
    "nextn.enorm.weight",
    "nextn.hnorm.weight",
    "nextn.shared_head_norm.weight",
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
)


def _check_mtp_head_tensors(meta):
    """Reject an MTP head that is missing part of its tensors."""
    if not meta.nextn_predict_layers:
        return
    names = {tensor.name for tensor in meta.tensors}
    for head in range(meta.nextn_predict_layers):
        prefix = f"blk.{meta.decoder_block_count + head}."
        missing = sorted(prefix + suffix for suffix in _MTP_HEAD_TENSORS if prefix + suffix not in names)
        if missing:
            raise ValueError("Incomplete GGUF MTP head: " + ", ".join(missing))


def _dequantize_to_float(tensor, target_dtype, gguf_name, eole_name):
    """Dequantize one tensor for a module that cannot hold packed uint8 data."""
    try:
        import numpy as np
        from gguf.quants import dequantize as gguf_dequantize

        dq = gguf_dequantize(tensor.data, tensor.tensor_type)
        return torch.from_numpy(np.array(dq, copy=True)).to(target_dtype)
    except Exception as exc:
        raise RuntimeError(
            f"Tensor {gguf_name!r} (\u2192 {eole_name!r}) is quantized "
            f"({tensor.tensor_type.name}) and could not be dequantized: {exc}"
        ) from exc


def _linear_block_suffix(gguf_name, linear_blocks):
    """Return the block-local tensor name when it belongs to a linear-attention block."""
    match = re.fullmatch(r"blk\.(\d+)\.(.*)", gguf_name)
    if match is None or int(match.group(1)) not in linear_blocks:
        return None
    return match.group(2)


def _reorder_rows(t, suffix, params):
    """Reorder a tensor whose rows are V-head major, or return None."""
    if suffix in ("ssm_a", "ssm_a.weight", "ssm_dt.bias"):
        # A_log and dt_bias: 1D float tensors (num_v_heads,)
        if t.dim() != 1:
            return None
        return _inverse_v_head_reorder_1d(t, params.num_k_heads, params.num_v_per_k)
    # in_proj_a / in_proj_b carry one scalar per V head, in_proj_z a full head.
    head_dims = {"ssm_alpha.weight": 1, "ssm_beta.weight": 1, "attn_gate.weight": params.head_v_dim}
    head_dim = head_dims.get(suffix)
    if head_dim is None or t.dim() != 2:
        return None
    return _inverse_v_head_reorder_rows(t, params.num_k_heads, params.num_v_per_k, head_dim)


def _reorder_split_rows(t, suffix, params, qk_rows):
    """Reorder only the V rows of a fused QKV or conv1d tensor, or return None."""
    if suffix not in ("attn_qkv.weight", "ssm_conv1d.weight"):
        return None
    # in_proj_qkv and conv1d keep their Q+K rows grouped and only tile the V part.
    if t.dim() != 2 or t.shape[0] <= qk_rows:
        return None
    reordered = _inverse_v_head_reorder_rows(
        t[qk_rows:],
        params.num_k_heads,
        params.num_v_per_k,
        params.head_v_dim,
    )
    return torch.cat([t[:qk_rows], reordered], dim=0)


def _inverse_v_head_reorder(t, qtype_t, suffix, tensor, params):
    """Undo llama.cpp's grouped-to-tiled V-head swap on one linear-attention tensor.

    Works on float tensors and on uint8 quantized ones: rows are reindexed
    directly, columns need the column count to be divisible by the V-head count.
    """
    if suffix == "ssm_out.weight":
        if qtype_t is not None and t.dim() == 2:
            return _requantize_reordered_out_proj(t, tensor, params)
        if t.dim() == 2:
            t = _inverse_v_head_reorder_cols(t, params.num_k_heads, params.num_v_per_k)
        return t, qtype_t

    qk_rows = params.num_k_heads * params.head_k_dim * 2
    reordered = _reorder_rows(t, suffix, params)
    if reordered is None:
        reordered = _reorder_split_rows(t, suffix, params, qk_rows)
    if reordered is None:
        return t, qtype_t
    return reordered, qtype_t


def _requantize_reordered_out_proj(t, tensor, params):
    """Reorder the columns of a packed out_proj, which needs dequantize/requantize."""
    import numpy as np
    from gguf import GGMLQuantizationType
    from gguf.quants import dequantize as gguf_dequantize, quantize as gguf_quantize

    # Dequantize the original blocks to float32 and undo the column reorder there.
    dq = gguf_dequantize(tensor.data, tensor.tensor_type)
    t_f32 = torch.from_numpy(np.array(dq, copy=True)).float().reshape(t.shape[0], -1)  # (out, in)
    t_f32 = _inverse_v_head_reorder_cols(t_f32, params.num_k_heads, params.num_v_per_k)
    # Re-quantize to Q8_0, which is implemented and higher quality than the source.
    requantized = gguf_quantize(t_f32.numpy(), GGMLQuantizationType.Q8_0)
    return (
        torch.from_numpy(np.array(requantized, copy=True)),
        torch.tensor([GGMLQuantizationType.Q8_0.value], dtype=torch.int32),
    )


def _apply_weight_conventions(t, qtype_t, eole_name, arch):
    """Restore the weight conventions eole expects but llama.cpp wrote away."""
    # llama.cpp converts the HF A_log (log-scale) to -exp(A_log); eole's
    # GatedDeltaNet computes A = -exp(self.A_log) itself, so restore the log.
    if eole_name.endswith(".A_log") and t.dim() == 1:
        t = torch.log(-t)
    # llama.cpp adds +1 to every norm weight of the Gemma-RMS architectures so
    # ggml's RMSNorm matches HF's layernorm1p. Eole's GemmaRMSNorm also uses
    # (1 + weight), so undo the shift. linear_attn.norm.weight is a plain
    # RMSNormGated that llama.cpp left alone.
    if (
        arch in _GEMMA_RMS_ARCHS
        and qtype_t is None  # float tensors only; norm weights are never quantized
        and eole_name.endswith("norm.weight")
        and not eole_name.endswith("linear_attn.norm.weight")
    ):
        t = t - 1.0
    # nn.Conv1d wants (out_channels, in_channels/groups, kernel_size) while the
    # reader hands back (conv_dim, kernel_size): add the groups dimension.
    if eole_name.endswith("conv1d.weight") and t.dim() == 2:
        t = t.unsqueeze(1).contiguous()
    return t


def _store_converted_tensor(bucket, eole_name, t, qtype_t, tensor, stats):
    """Store one converted tensor, plus the qtype scalar of a packed weight."""
    bucket[eole_name] = t
    if qtype_t is not None:
        # Derive the companion gguf_qtype key: replace ".weight" -> ".gguf_qtype"
        bucket[eole_name.rsplit(".weight", 1)[0] + ".gguf_qtype"] = qtype_t
        stats.quant_bytes += t.nbytes
        stats.n_quant_weight += 1
        return
    stats.float_bytes += t.nbytes
    # n_dequant_weight already counted tensors that were packed in the GGUF and
    # forced to float; only native float types count here.
    if _is_float_type(tensor.tensor_type.name):
        stats.n_float_tensor += 1


def build_safetensors(
    meta: GGUFMetadata,
    output_dir: str,
    target_dtype: torch.dtype,
    linear_blocks: frozenset = frozenset(),
    extra_tensors: Optional[dict] = None,
    has_vision_encoder: bool = False,
) -> tuple[dict, list[str]]:
    """Convert all tensors from the GGUF and write ``model.00.safetensors``.

    Args:
        meta: Parsed GGUF metadata / tensor source.
        output_dir: Directory where ``model.00.safetensors`` will be written.
        target_dtype: Target dtype for non-quantised (float) tensors.
        linear_blocks: Set of block indices that are linear-attention (SSM)
            blocks, used to route tensor names correctly.
        extra_tensors: Optional dict of additional tensors (already converted
            to torch) to merge into the safetensors shard.  Used when an
            mmproj GGUF has been separately converted.
        has_vision_encoder: When True (VLM model with a separate vision
            encoder), ``replace_gguf_linear`` at load time targets only
            ``self.decoder`` and does not reach ``self.generator``.  In that
            case ``generator.weight`` must be dequantised to float so that it
            can be loaded by the plain ``nn.Linear`` generator.
            When False (plain text model), ``replace_gguf_linear`` is applied
            to the whole model (``quant_target = self``) and *will* replace
            ``self.generator`` with a :class:`~eole.modules.quant.gguf_linear.GGUFLinear`,
            so ``generator.weight`` can safely remain as quantised ``uint8``.

    Returns ``(written_tensor_dict, quant_layers)`` where *quant_layers* is the
    list of EOLE leaf-module names (e.g. ``"linear_query"``) that carry
    quantised weights and therefore need to be replaced with
    :class:`~eole.modules.quant.gguf_linear.GGUFLinear`.
    """
    if safetensors_save_file is None:
        raise ImportError("Install safetensors: pip install safetensors")

    # Choose the correct must-dequantize set based on the model topology.
    # For VLM models, replace_gguf_linear targets self.decoder at load time
    # (not self.generator), so generator.weight must be a plain float tensor.
    # For plain text models, replace_gguf_linear targets self (the whole
    # model), which does include self.generator, so it can stay quantized.
    must_deq = _MUST_DEQUANTIZE_NAMES_WITH_GENERATOR if has_vision_encoder else _MUST_DEQUANTIZE_NAMES_BASE

    # llama.cpp's _LinearAttentionVReorderBase swaps V heads from grouped (HF)
    # order to tiled order when writing a GGUF, whenever num_k_heads !=
    # num_v_heads (e.g. Qwen3.5-14B has 32 and 64). Apply the inverse here.
    v_reorder = _v_reorder_params(meta, linear_blocks)

    written: dict[str, torch.Tensor] = {}
    stats = _ConversionStats()

    quant_layers, _dominant_qtype = _detect_quant_layers(meta.tensors)
    _check_mtp_head_tensors(meta)

    for tensor in meta.tensors:
        gguf_name = tensor.name
        eole_name = _gguf_to_eole_name(gguf_name, linear_blocks, meta.decoder_block_count)

        if eole_name is None:
            # Explicitly skipped (e.g. rope_freqs)
            stats.n_filtered += 1
            continue
        stats.n_input += 1
        if eole_name == "":
            stats.skipped.append(gguf_name)
            continue

        t, qtype_t = _tensor_to_torch(tensor, target_dtype)

        # Some EOLE modules cannot hold uint8 quantized data (nn.Embedding, and
        # the generator of a VLM where replace_gguf_linear stops at the decoder).
        if qtype_t is not None and eole_name in must_deq:
            dequantized = _dequantize_to_float(tensor, target_dtype, gguf_name, eole_name)
            stats.dequant_overhead_bytes += dequantized.nbytes - tensor.data.nbytes
            stats.n_dequant_weight += 1
            t, qtype_t = dequantized, None  # no companion gguf_qtype: it is plain float now

        if v_reorder.needs_reorder:
            suffix = _linear_block_suffix(gguf_name, linear_blocks)
            if suffix is not None:
                t, qtype_t = _inverse_v_head_reorder(t, qtype_t, suffix, tensor, v_reorder)

        t = _apply_weight_conventions(t, qtype_t, eole_name, meta.arch)
        _store_converted_tensor(written, eole_name, t, qtype_t, tensor, stats)

    # Merge in any extra tensors from the vision encoder (mmproj)
    vision_entries = len(extra_tensors) if extra_tensors else 0
    if extra_tensors:
        written.update(extra_tensors)

    shard_path = os.path.join(output_dir, "model.00.safetensors")
    safetensors_save_file(written, shard_path)
    stats.report(meta, written, vision_entries, shard_path)

    return written, quant_layers


# ---------------------------------------------------------------------------
# Vision encoder (mmproj) GGUF support
# ---------------------------------------------------------------------------


class GGUFClipMetadata(GGUFMetadata):
    """GGUFMetadata specialised for ``clip`` architecture mmproj files.

    The clip GGUF uses ``clip.vision.*`` keys rather than the standard
    ``{arch}.*`` keys that :class:`GGUFMetadata` reads.
    """

    @property
    def arch(self) -> str:
        return self._str("general.architecture", "clip")

    # Vision-encoder specific fields
    @property
    def vision_block_count(self) -> int:
        return int(self._scalar("clip.vision.block_count", 27))

    @property
    def vision_embedding_length(self) -> int:
        return int(self._scalar("clip.vision.embedding_length", 1152))

    @property
    def vision_feed_forward_length(self) -> int:
        return int(self._scalar("clip.vision.feed_forward_length", 4304))

    @property
    def vision_head_count(self) -> int:
        return int(self._scalar("clip.vision.attention.head_count", 16))

    @property
    def vision_image_size(self) -> int:
        return int(self._scalar("clip.vision.image_size", 768))

    @property
    def vision_patch_size(self) -> int:
        return int(self._scalar("clip.vision.patch_size", 16))

    @property
    def vision_spatial_merge_size(self) -> int:
        return int(self._scalar("clip.vision.spatial_merge_size", 2))

    @property
    def vision_projection_dim(self) -> int:
        return int(self._scalar("clip.vision.projection_dim", 4096))

    @property
    def vision_norm_eps(self) -> float:
        return float(self._scalar("clip.vision.attention.layer_norm_epsilon", 1e-6))

    @property
    def projector_type(self) -> str:
        return self._str("clip.projector_type", "qwen3vl_merger")


# Merger, patch and norm tensors of a clip mmproj, which live outside the blocks.
_MMPROJ_GLOBAL_TENSORS = {
    "v.patch_embd.bias": "encoder.patch_conv.bias",
    "v.position_embd.weight": "encoder.pos_embed.weight",
    "v.position_embed.weight": "encoder.pos_embed.weight",
    # v.post_ln is the norm inside the Qwen3VL merger (adapter.norm)
    "v.post_ln.weight": "adapter.norm.weight",
    "v.post_ln.bias": "adapter.norm.bias",
    # mm.0 -> linear_fc1, mm.2 -> linear_fc2
    "mm.0.weight": "adapter.linear_fc1.weight",
    "mm.0.bias": "adapter.linear_fc1.bias",
    "mm.2.weight": "adapter.linear_fc2.weight",
    "mm.2.bias": "adapter.linear_fc2.bias",
}

# Per-block tensors, as a suffix of ``v.blk.<i>.``.
# ffn_up is the only MLP projection of the vision block, so it fills gate_up_proj.
_MMPROJ_BLOCK_TENSORS = {
    "attn_out.weight": "self_attn.final_linear.weight",
    "attn_out.bias": "self_attn.final_linear.bias",
    "ffn_up.weight": "mlp.gate_up_proj.weight",
    "ffn_up.bias": "mlp.gate_up_proj.bias",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_down.bias": "mlp.down_proj.bias",
    "ln1.weight": "input_layernorm.weight",
    "ln1.bias": "input_layernorm.bias",
    "ln.weight": "input_layernorm.weight",
    "ln.bias": "input_layernorm.bias",
    "ln2.weight": "post_attention_layernorm.weight",
    "ln2.bias": "post_attention_layernorm.bias",
}

# Temporal patch convolution slices, stacked after the loop.
_MMPROJ_PATCH_SLICES = ("v.patch_embd.weight", "v.patch_embd.weight.1")


def _vision_float_tensor(tensor, t, target_dtype):
    """Make one vision tensor floating-point, since the encoder uses plain nn.Linear.

    gguf-python returns BF16 as raw uint8 bytes (block_size=1, type_size=2, no
    native numpy bfloat16), so ``is_floating_point()`` is False even though the
    type is a float one: reinterpret the storage before casting. Truly
    quantized vision tensors go through ``gguf.quants.dequantize``.
    """
    if t.is_floating_point():
        return t
    if tensor.tensor_type.name in _FLOAT_TYPE_NAMES:
        return t.contiguous().view(torch.bfloat16).to(target_dtype)
    try:
        import numpy as np
        from gguf.quants import dequantize as gguf_dequantize

        dq = gguf_dequantize(tensor.data, tensor.tensor_type)
        return torch.from_numpy(np.array(dq, copy=True)).to(target_dtype)
    except Exception as exc:
        raise RuntimeError(
            f"Vision encoder tensor {tensor.name!r} is quantized "
            f"({tensor.tensor_type.name}) and could not be dequantized: {exc}. "
            "Use a BF16/F16 mmproj GGUF file instead."
        ) from exc


def _store_vision_block_tensors(bucket, block, suffix, t):
    """Store the eole names of one vision block tensor, and tell whether it was known."""
    prefix = f"encoder.transformer_layers.{block}."
    if suffix in ("attn_qkv.weight", "attn_qkv.bias"):
        # Fused QKV: split along dim 0. The per-component size follows head_dim *
        # num_heads, which can differ from hidden_size, so derive it from the tensor.
        qkv_size = t.shape[0] // 3
        param = ".weight" if suffix.endswith(".weight") else ".bias"
        bucket[prefix + "self_attn.linear_query" + param] = t[:qkv_size].contiguous()
        bucket[prefix + "self_attn.linear_keys" + param] = t[qkv_size : 2 * qkv_size].contiguous()
        bucket[prefix + "self_attn.linear_values" + param] = t[2 * qkv_size :].contiguous()
        return True
    target = _MMPROJ_BLOCK_TENSORS.get(suffix)
    if target is None:
        return False
    bucket[prefix + target] = t
    return True


def _store_patch_conv(bucket, patch_slices):
    """Assemble the patch convolution weight from the temporal slices the file carries."""
    first = patch_slices.get("v.patch_embd.weight")
    if first is None:
        return
    second = patch_slices.get("v.patch_embd.weight.1")
    if second is None:
        # Standard Conv2d: a single (out_ch, in_ch, kH, kW) tensor.
        bucket["encoder.patch_conv.weight"] = first
        return
    # Qwen3.5 VL Conv3d: both temporal slices, each (out_ch, in_ch, kH, kW).
    bucket["encoder.patch_conv.weight"] = torch.stack([first, second], dim=2)


def _mmproj_to_eole_tensors(
    clip_meta: "GGUFClipMetadata",
    target_dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Convert all tensors from a clip mmproj GGUF to EOLE names.

    Returns ``(eole_tensor_dict, skipped_names)`` where the dict maps EOLE
    tensor names to already-converted torch tensors.

    The Qwen3.5/Qwen3VL mmproj GGUF uses the following tensor naming scheme:

    * ``v.blk.{i}.attn_qkv.weight``  – fused QKV; split into separate Q/K/V
    * ``v.blk.{i}.attn_out.weight``  – attention output projection
    * ``v.blk.{i}.ffn_up.weight``    – MLP up projection → ``mlp.gate_up_proj``
    * ``v.blk.{i}.ffn_down.weight``  – MLP down projection → ``mlp.down_proj``
    * ``v.blk.{i}.ln1.*``            – pre-attention layer norm
    * ``v.blk.{i}.ln2.*``            – post-attention layer norm
    * ``v.patch_embd.weight``        – patch convolution weights (Conv2d or
      first temporal slice of Conv3d)
    * ``v.patch_embd.weight.1``      – second temporal slice of Conv3d
      (Qwen3.5 VL); stacked with ``weight`` to form a 5-D Conv3d weight
    * ``v.position_embd.weight`` or ``v.position_embed.weight`` – absolute
      position embedding table (name varies across llama.cpp versions)
    * ``v.post_ln.weight/bias``      – post-encoder layer norm (part of merger)
    * ``mm.0.weight/bias``           – merger linear_fc1
    * ``mm.2.weight/bias``           – merger linear_fc2
    """
    written: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    patch_slices: dict[str, torch.Tensor] = {}

    for tensor in clip_meta.tensors:
        name = tensor.name
        t, _ = _tensor_to_torch(tensor, target_dtype)
        t = _vision_float_tensor(tensor, t, target_dtype)

        if name in _MMPROJ_PATCH_SLICES:
            patch_slices[name] = t
            continue

        target = _MMPROJ_GLOBAL_TENSORS.get(name)
        if target is not None:
            written[target] = t
            continue

        block = re.fullmatch(r"v\.blk\.(\d+)\.(.*)", name)
        if block is None:
            skipped.append(name)
            continue
        if not _store_vision_block_tensors(written, int(block.group(1)), block.group(2), t):
            skipped.append(name)

    _store_patch_conv(written, patch_slices)
    return written, skipped


def build_vision_encoder_config(
    clip_meta: "GGUFClipMetadata",
    meta: "GGUFMetadata | None" = None,
) -> dict:
    """Build the EOLE ``encoder`` sub-config dict from clip metadata.

    The returned dict is suitable for passing as the ``encoder`` key inside
    a :class:`~eole.config.models.VisionTransformerLMModelConfig` dict.

    Args:
        clip_meta: Parsed GGUF clip/vision encoder metadata.
        meta: Parsed main GGUF metadata (text decoder), used to look up the
            image placeholder token ID from the tokeniser vocabulary.
    """
    hidden = clip_meta.vision_embedding_length
    heads = clip_meta.vision_head_count
    ff = clip_meta.vision_feed_forward_length
    img_size = clip_meta.vision_image_size
    patch_size = clip_meta.vision_patch_size
    norm_eps = clip_meta.vision_norm_eps

    # Number of patches along each spatial dimension (used for position table).
    # The position embedding table has one entry per patch: spatial_size^2.
    # (Note: this is NOT 2×spatial^2 – the tensor shape in GGUF is
    # [hidden_size, spatial^2] with ne-reversal giving (spatial^2, hidden_size).)
    spatial_size = img_size // patch_size
    num_pos = spatial_size * spatial_size

    # Image placeholder token ID.
    # For Qwen3.5 VL the placeholder is <|image_pad|> (token 151655 in the
    # standard Qwen3.5 vocabulary).  Search the GGUF token list first so the
    # correct ID is used if the vocabulary differs; fall back to the known
    # Qwen3.5 default if meta is unavailable or the token is not found.
    _QWEN35VL_IMAGE_TOKEN_ID = 151655
    image_token_id = _QWEN35VL_IMAGE_TOKEN_ID
    if meta is not None:
        _IMAGE_PAD_TOKENS = {"<|image_pad|>", "<image_pad>"}
        for tok_id, tok_str in enumerate(meta.tokens):
            if tok_str in _IMAGE_PAD_TOKENS:
                image_token_id = tok_id
                break

    return {
        "layers": clip_meta.vision_block_count,
        "hidden_size": hidden,
        "heads": heads,
        "heads_kv": heads,
        # Explicitly set so the encoder never inherits the text decoder's head_dim
        # (e.g. Qwen3.5 VL text decoder uses head_dim=256 while the vision encoder
        # uses head_dim = hidden_size // heads = 1152 // 16 = 72).
        "head_dim": hidden // heads,
        "transformer_ff": ff,
        "add_qkvbias": True,
        "add_ffnbias": True,
        "add_final_linear_bias": True,
        "layer_norm": "standard",
        "norm_eps": norm_eps,
        "mlp_activation_fn": "gelu-tanh",
        "image_size": img_size,
        "patch_size": patch_size,
        "layernorm_pre": False,
        "layernorm_post": False,
        "temporal_patch_size": 2,  # Qwen3.5 VL uses Conv3d with kernel (2,patch,patch)
        "patch_conv_bias": True,
        "num_position_embeddings": num_pos,
        # Vision encoder uses standard 2D RoPE (pixtral-style), NOT the decoder's
        # multi-dimensional MRoPE.  rotary_interleave must be False and theta=10000
        # (matches convert_HF.py for Qwen3_5ForConditionalGeneration).
        "position_encoding_type": PositionEncodingType.Rotary,
        "rope_config": {
            "rotary_interleave": False,
            "rotary_theta": 10000,
        },
        # Image placeholder token ID: embed_vision_language_features uses this
        # to separate image tokens from text tokens in the combined sequence.
        "image_token_id": image_token_id,
    }


# ---------------------------------------------------------------------------
# EOLE config builder
# ---------------------------------------------------------------------------


def build_eole_config(
    meta: GGUFMetadata,
    vocabs: dict,
    src_vocab,
    model_config_dict: dict,
    training_config_dict: dict,
    transforms: list,
    transforms_configs: dict,
    optional_eos: list,
) -> dict:
    """Assemble and return the EOLE ``config.json`` dictionary.

    When *model_config_dict* contains an ``"encoder"`` key the function uses
    :class:`~eole.config.models.VisionTransformerLMModelConfig` (multimodal
    model) instead of :class:`~eole.config.models.TransformerLMModelConfig`.
    """
    if "encoder" in model_config_dict:
        from eole.config.models import VisionTransformerLMModelConfig

        model_cls = VisionTransformerLMModelConfig
    else:
        from eole.config.models import TransformerLMModelConfig

        model_cls = TransformerLMModelConfig

    config = TrainConfig(
        data=None,
        skip_empty_level="silent",
        save_data=None,
        n_sample=0,
        src_vocab=None,
        tgt_vocab=None,
        share_vocab=True,
        src_vocab_size=meta.vocab_size,
        tgt_vocab_size=meta.vocab_size,
        vocab_size_multiple=8,
        decoder_start_token=vocabs.get("decoder_start_token", ""),
        **{k: v for k, v in vocabs.get("specials", {}).items()},
        transforms=transforms,
        transforms_configs=transforms_configs,
        model=model_cls(**model_config_dict),
        training=TrainingConfig(**{k: v for k, v in training_config_dict.items() if k not in ("compute_dtype",)}),
    )

    config_dict = recursive_model_fields_set(config)
    config_dict["inference"] = {"optional_eos": optional_eos}
    if meta.chat_template:
        config_dict["inference"]["chat_template"] = meta.chat_template
    return config_dict


def _model_config_dict(meta: GGUFMetadata, linear_blocks, clip_meta, share_decoder_embeddings: bool) -> dict:
    """Build the model sub-config, with the encoder parts when a vision file was given."""
    model_config_dict = build_model_config(meta, linear_blocks)
    model_config_dict["share_decoder_embeddings"] = share_decoder_embeddings

    if clip_meta is not None:
        model_config_dict["encoder"] = build_vision_encoder_config(clip_meta, meta)
        model_config_dict["adapter"] = "qwen3_5vl"
        # spatial_merge_size controls how many vision patches are grouped before
        # projection.  Qwen3.5 VL uses spatial_merge_size=2, giving merged_size =
        # hidden_size * 4.  ModelConfig defaults to 1, which would build linear_fc1
        # as (hidden_size, hidden_size) instead of the correct 4x shape and fail
        # to load the adapter weights.
        model_config_dict["spatial_merge_size"] = clip_meta.vision_spatial_merge_size
    return model_config_dict


def _training_config_dict(written: dict, dtype_name: str) -> dict:
    """Describe the quantized layers the written shard carries."""
    quant_layers = sorted(name.removesuffix(".gguf_qtype") for name in written if name.endswith(".gguf_qtype"))
    return {
        "quant_type": "gguf" if quant_layers else "",
        "quant_layers": quant_layers,
        "w_bit": 0,
        "group_size": 0,
        "compute_dtype": dtype_name,
    }


def _write_config(
    output_dir: str,
    meta: GGUFMetadata,
    vocabs: dict,
    src_vocab,
    model_config_dict: dict,
    training_config_dict: dict,
    transforms: list,
    transforms_configs: dict,
    optional_eos: list,
) -> None:
    """Assemble the eole config and write it as ``config.json``."""
    print("Building config.json …")
    config_dict = build_eole_config(
        meta=meta,
        vocabs=vocabs,
        src_vocab=src_vocab,
        model_config_dict=model_config_dict,
        training_config_dict=training_config_dict,
        transforms=transforms,
        transforms_configs=transforms_configs,
        optional_eos=optional_eos,
    )
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(config_dict, fh, indent=2, ensure_ascii=False)


def _report_conversion(output_dir: str, written: dict, quant_layers: list, mmproj_tensors: dict, src_vocab) -> None:
    """Summarise what the conversion wrote into the output directory."""
    # Safetensors entry breakdown: weight + gguf_qtype scalars + vision
    n_qtype_scalars = sum(1 for k in written if k.endswith(".gguf_qtype"))
    n_vision_entries = len(mmproj_tensors) if mmproj_tensors else 0
    n_decoder_entries = len(written) - n_vision_entries
    print(f"\nConversion complete → {output_dir}")
    print("  config.json")
    if src_vocab is not None:
        print("  vocab.json / vocab.txt")
    print(f"  model.00.safetensors  ({len(written)} total entries):")
    print(
        f"    {n_decoder_entries} decoder entries "
        f"(includes {n_qtype_scalars} gguf_qtype scalars for quantized layers)"
    )
    if n_vision_entries:
        print(f"    {n_vision_entries} vision encoder entries")
    if quant_layers:
        print(f"  Quantized layers ({len(quant_layers)}): {', '.join(quant_layers)}")


def _require_converter_dependencies() -> None:
    """Fail before touching the disk when gguf/safetensors are missing."""
    if safetensors_save_file is None:
        raise ImportError("Install safetensors: pip install safetensors")
    try:
        import gguf  # noqa: F401
    except ImportError:
        raise ImportError("Install gguf: pip install gguf")


def _read_decoder_metadata(gguf_path: str) -> "GGUFMetadata":
    """Read the decoder GGUF and print the fields the conversion relies on."""
    print(f"Reading GGUF metadata from {gguf_path} …")
    meta = GGUFMetadata(gguf_path)
    print(f"  Architecture : {meta.arch}")
    print(f"  Decoder layers: {meta.decoder_block_count}")
    print(f"  MTP heads     : {meta.nextn_predict_layers}")
    print(f"  Hidden size  : {meta.embedding_length}")
    print(f"  Heads        : {meta.head_count}")
    if meta.head_count_kv:
        print(f"  KV heads     : {meta.head_count_kv}")
    if meta.expert_count:
        print(f"  Experts      : {meta.expert_count} (used: {meta.expert_used_count})")
    print(f"  Tensors in GGUF : {len(meta.tensors)}")
    return meta


def _read_mmproj(mmproj_path: str, target_dtype: torch.dtype) -> tuple:
    """Read the mmproj GGUF and return ``(clip_meta, eole_vision_tensors)``."""
    print(f"Reading mmproj (vision encoder) from {mmproj_path} …")
    clip_meta = GGUFClipMetadata(mmproj_path)
    print(f"  Projector    : {clip_meta.projector_type}")
    print(f"  Enc layers   : {clip_meta.vision_block_count}")
    print(f"  Enc hidden   : {clip_meta.vision_embedding_length}")
    print(f"  Image size   : {clip_meta.vision_image_size}")
    print(f"  Tensors in GGUF : {len(clip_meta.tensors)}")
    tensors, skipped = _mmproj_to_eole_tensors(clip_meta, target_dtype)
    print(f"  Converted {len(tensors)} vision tensors → EOLE keys")
    if skipped:
        print(f"  Skipped {len(skipped)}: {skipped[:5]}")
    return clip_meta, tensors


def _print_linear_blocks(linear_blocks) -> None:
    """Tell the user which blocks use the linear-attention path."""
    if not linear_blocks:
        return
    shown = sorted(linear_blocks)[:5]
    suffix = "…" if len(linear_blocks) > 5 else ""
    print(f"  Linear-attention blocks: {shown}{suffix}  ({len(linear_blocks)} total)")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


class GGUFConverter(BaseBin):
    """Convert a GGUF model file to EOLE format.

    Quantised weights are kept in their native compact binary form and stored as
    ``uint8`` tensors in the output safetensors shard – no loss of quantisation
    precision.  At inference time :class:`~eole.modules.quant.gguf_linear.GGUFLinear`
    dequantizes them on-the-fly exactly as the GPTQ/Marlin backend does for
    its packed int4 weights.
    """

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--gguf_path",
            type=str,
            required=True,
            help="Path to the input GGUF file.",
        )
        parser.add_argument(
            "--output",
            type=str,
            required=True,
            help="Path to the output directory (created if absent).",
        )
        parser.add_argument(
            "--dtype",
            type=str,
            default="fp16",
            choices=list(TORCH_DTYPES.keys()),
            help="Dtype to use for non-quantised (float) tensors (default: fp16).",
        )
        parser.add_argument(
            "--tokenizer",
            type=str,
            default="hf",
            choices=["hf", "onmt"],
            help="Tokenizer transform to embed in the EOLE config (default: hf).",
        )
        parser.add_argument(
            "--hf_tokenizer",
            type=str,
            default=None,
            help=(
                "Optional path to a HuggingFace tokenizer.json file (or directory "
                "containing one).  When provided the HF tokenizer is used directly "
                "instead of extracting it from the GGUF metadata."
            ),
        )
        parser.add_argument(
            "--mmproj",
            type=str,
            default=None,
            help=(
                "Optional path to a separate clip/mmproj GGUF file containing the "
                "vision encoder (e.g. mmproj-BF16.gguf for Qwen3.5 VL).  When "
                "provided the vision tensors are merged into the output safetensors "
                "shard and the config uses VisionTransformerLMModelConfig."
            ),
        )

    @classmethod
    def run(cls, args):
        """Convert one GGUF file, plus its optional mmproj, into an eole model directory."""
        _require_converter_dependencies()
        os.makedirs(args.output, exist_ok=True)
        target_dtype = TORCH_DTYPES.get(args.dtype, torch.float16)

        meta = _read_decoder_metadata(args.gguf_path)

        clip_meta = None
        mmproj_tensors: dict = {}
        if getattr(args, "mmproj", None):
            clip_meta, mmproj_tensors = _read_mmproj(args.mmproj, target_dtype)

        # A missing output.weight tensor means the embeddings are tied.
        share_decoder_embeddings = "output.weight" not in {t.name for t in meta.tensors}
        print(f"  Shared emb   : {share_decoder_embeddings}")

        vocabs: dict = {"specials": {}}
        src_vocab, transforms, transforms_configs = _resolve_tokenizer(meta, args, vocabs)
        optional_eos = _finalize_vocab_specials(meta, vocabs)
        _write_vocab_files(args.output, vocabs, src_vocab)

        # Hybrid models mix linear-attention (SSM) and full-attention blocks.
        linear_blocks = _detect_linear_attention_blocks(meta.tensors)
        _print_linear_blocks(linear_blocks)

        print("Converting tensors …")
        written, quant_layers = build_safetensors(
            meta,
            args.output,
            target_dtype,
            linear_blocks,
            extra_tensors=mmproj_tensors or None,
            has_vision_encoder=(clip_meta is not None),
        )

        model_config_dict = _model_config_dict(meta, linear_blocks, clip_meta, share_decoder_embeddings)
        _write_config(
            args.output,
            meta,
            vocabs,
            src_vocab,
            model_config_dict,
            _training_config_dict(written, args.dtype),
            transforms,
            transforms_configs,
            optional_eos,
        )
        _report_conversion(args.output, written, quant_layers, mmproj_tensors, src_vocab)
