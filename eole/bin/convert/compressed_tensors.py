"""Read compressed-tensors INT4 and mixed NVFP4/FP8 checkpoints.

Repacking changes only tensor layout, not quantized values or scales. No
compressed-tensors runtime dependency is needed for conversion.
"""

import torch

from eole.models.hf_config import (
    modelopt_fp8_targets,
    validate_config,
    validate_float_config,
    validate_modelopt_config,
)

__all__ = [
    "CompressedCheckpoint",
    "FloatCheckpoint",
    "ModelOptCheckpoint",
    "PackedCheckpoint",
    "modelopt_fp8_targets",
    "repack_int4",
    "validate_config",
    "validate_float_config",
    "validate_modelopt_config",
]


def repack_int4(packed, scales, shape, group_size):
    """Convert [N,K/8] packed weights to GPTQ [K/8,N], keeping offset-8 codes."""
    if shape.ndim != 1 or shape.numel() != 2 or shape.dtype not in (torch.int32, torch.int64):
        raise ValueError("weight_shape must contain two integer dimensions")
    if group_size not in (32, 64, 128):
        raise ValueError("Unsupported INT4 group size")
    n, k = shape.tolist()
    if n <= 0 or k <= 0 or k % group_size or n % 8:
        raise ValueError("INT4 dimensions must have complete groups and output channels divisible by 8")
    if packed.dtype != torch.int32 or tuple(packed.shape) != (n, k // 8):
        raise ValueError("Invalid compressed-tensors weight_packed shape or dtype")
    if not scales.is_floating_point() or tuple(scales.shape) != (n, k // group_size):
        raise ValueError("Invalid compressed-tensors weight_scale shape or dtype")
    # Source words already pack consecutive input coordinates. Only transpose
    # the word matrix; the nibble order and offset-8 representation agree.
    qweight = packed.t().contiguous()
    # GPTQ stores zero_point - 1, so symmetric INT4's offset 8 is encoded as 7.
    zeros = torch.full((k // group_size, n // 8), 0x77777777, dtype=torch.int32, device=packed.device)
    return {
        "qweight": qweight,
        "scales": scales.t().contiguous(),
        "qzeros": zeros,
        "g_idx": torch.arange(k, dtype=torch.int32, device=packed.device) // group_size,
    }


class CompressedCheckpoint(dict):
    """Lazy tensor view with raw checkpoint keys and source-key provenance."""


class PackedCheckpoint(CompressedCheckpoint):
    """Lazy checkpoint view exposing GPTQ names without loading a whole shard."""

    def __init__(self, keys, read_tensor, group_size):
        self.raw_keys = set(keys)
        self.read_tensor = read_tensor
        self.group_size = group_size
        self._prefix = None
        self._converted = None
        virtual = set()
        for key in self.raw_keys:
            if key.endswith(".weight_packed"):
                prefix = key.removesuffix("weight_packed")
                virtual.update(prefix + suffix for suffix in ("qweight", "qzeros", "scales", "g_idx"))
        super().__init__()
        for key in self.raw_keys | virtual:
            dict.__setitem__(self, key, None)

    def source_keys(self, key):
        prefix, _, suffix = key.rpartition(".")
        if suffix in ("qweight", "qzeros", "scales", "g_idx") and prefix + ".weight_packed" in self.raw_keys:
            return {prefix + "." + s for s in ("weight_packed", "weight_scale", "weight_shape")}
        return {key}

    def __getitem__(self, key):
        prefix, _, suffix = key.rpartition(".")
        if suffix in ("qweight", "qzeros", "scales", "g_idx") and prefix + ".weight_packed" in self.raw_keys:
            if self._prefix != prefix:
                if self.read_tensor(prefix + ".weight_g_idx") is not None:
                    raise ValueError("Activation-order weight_g_idx is not supported")
                tensors = [
                    self.read_tensor(prefix + "." + s) for s in ("weight_packed", "weight_scale", "weight_shape")
                ]
                if any(t is None for t in tensors):
                    raise ValueError(f"Incomplete packed weight: {prefix}")
                self._converted = repack_int4(*tensors, self.group_size)
                self._prefix = prefix
            return self._converted[suffix]
        return self.read_tensor(key)


class FloatCheckpoint(CompressedCheckpoint):
    """Alias compressed floating codes/scales without altering their bytes."""

    def __init__(self, keys, read_tensor, all_keys=None, unaliased_targets=()):
        self.raw_keys = set(keys)
        all_keys = set(all_keys) if all_keys is not None else self.raw_keys
        self.read_tensor = read_tensor
        self.aliases = {}
        hidden = set()
        prefixes = {
            key.rsplit(".", 1)[0]
            for key in all_keys
            if key.endswith((".weight_packed", ".weight_scale", ".weight_global_scale", ".input_global_scale"))
            and key.rsplit(".", 1)[0] not in unaliased_targets
        }
        for prefix in prefixes:
            packed = prefix + ".weight_packed"
            weight = prefix + ".weight"
            scale = prefix + ".weight_scale"
            global_scales = [prefix + ".weight_global_scale", prefix + ".input_global_scale"]
            if packed in all_keys or any(key in all_keys for key in global_scales):
                if weight in all_keys:
                    raise ValueError(f"Packed and unpacked weight coexist for {prefix}")
                source, companions = packed, [scale, *global_scales]
            else:
                source, companions = weight, [scale]
            missing = {source, *companions} - all_keys
            if missing:
                raise ValueError("Incomplete compressed floating-point projection: " + ", ".join(sorted(missing)))
            hidden.update([source, *companions])
            if source in self.raw_keys:
                self.aliases[prefix + ".qweight"] = source
                self.aliases[prefix + ".scales"] = scale
                self.aliases.update({name: name for name in companions[1:]})
        dict.__init__(self, {key: None for key in (self.raw_keys - hidden) | self.aliases.keys()})

    def source_keys(self, key):
        return {self.aliases.get(key, key)}

    def __getitem__(self, key):
        return self.read_tensor(self.aliases.get(key, key))


def _modelopt_sources(all_keys, fp8_targets):
    """Map each ModelOpt NVFP4 projection onto its canonical codes/scales names."""
    sources = {}
    prefixes = {
        key.rsplit(".", 1)[0]
        for key in all_keys
        if key.endswith((".weight_scale", ".weight_scale_2", ".input_scale"))
        and key.rsplit(".", 1)[0] not in fp8_targets
    }
    for prefix in prefixes:
        key = prefix + ".weight_scale"
        required = {prefix + suffix for suffix in (".weight", ".weight_scale", ".weight_scale_2", ".input_scale")}
        missing = required - all_keys
        if missing:
            raise ValueError("Incomplete ModelOpt NVFP4 projection: " + ", ".join(sorted(missing)))
        sources.update(
            {
                prefix + ".weight_packed": prefix + ".weight",
                prefix + ".weight_scale": key,
                prefix + ".weight_global_scale": prefix + ".weight_scale_2",
                prefix + ".input_global_scale": prefix + ".input_scale",
            }
        )
    return sources


def _read_modelopt_tensor(read_tensor, sources, fp8_targets, key):
    """Read one canonical tensor, checking its layout and inverting global scales."""
    value = read_tensor(sources.get(key, key))
    if key.rsplit(".", 1)[0] in fp8_targets:
        return value
    if value is not None and key.endswith(".weight") and value.dtype == torch.uint8:
        raise ValueError("Packed ModelOpt weight lacks NVFP4 scale metadata: " + key)
    if value is not None and key.endswith(".weight_packed"):
        if value.dtype != torch.uint8 or value.ndim != 2:
            raise ValueError("ModelOpt NVFP4 requires output-major packed UINT8 weights")
    if value is not None and key.endswith(".weight_scale"):
        if value.dtype != torch.float8_e4m3fn or value.ndim != 2:
            raise ValueError("ModelOpt NVFP4 requires group-16 E4M3 block scales")
    if value is not None and key.endswith((".weight_global_scale", ".input_global_scale")):
        if value.numel() != 1 or not bool(torch.isfinite(value).all() & (value > 0).all()):
            raise ValueError("ModelOpt NVFP4 global scales must be positive finite scalars")
        value = value.float().reciprocal()
    return value


class ModelOptCheckpoint(FloatCheckpoint):
    """Map ModelOpt NVFP4 to canonical codes/scales without requantizing.

    ModelOpt exports dequantization multipliers; the canonical floating view
    uses their reciprocals. Original source keys remain the provenance keys.
    """

    def __init__(self, keys, read_tensor, all_keys=None, fp8_targets=()):
        raw_keys = set(keys)
        all_keys = set(all_keys) if all_keys is not None else raw_keys
        if any(key.endswith(".pre_quant_scale") for key in all_keys):
            raise ValueError("ModelOpt pre-quantization transforms are not supported")
        sources = _modelopt_sources(all_keys, fp8_targets)
        normalized = {source: target for target, source in sources.items()}
        super().__init__(
            {normalized.get(key, key) for key in raw_keys},
            lambda key: _read_modelopt_tensor(read_tensor, sources, fp8_targets, key),
            {normalized.get(key, key) for key in all_keys},
            unaliased_targets=fp8_targets,
        )
        self.raw_keys = raw_keys
        self._modelopt_sources = sources

    def source_keys(self, key):
        normalized = self.aliases.get(key, key)
        return {self._modelopt_sources.get(normalized, normalized)}
