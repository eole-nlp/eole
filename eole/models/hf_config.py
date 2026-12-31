"""Translate Hugging Face model and quantization metadata into Eole configs."""

import re

from eole.config import recursive_update_dict
from eole.constants import PositionEncodingType
from eole.utils.logging import logger
from eole.models.hf_mappings import ACT_TABLE, KEY_MAPS, LN_TABLE, MODEL_OVERRIDES


def validate_config(config):
    groups = list(config.get("config_groups", {}).values())
    if config.get("format") != "pack-quantized" or len(groups) != 1:
        raise ValueError("compressed-tensors requires one pack-quantized configuration group")
    group = groups[0]
    weights = group.get("weights") or {}
    if (
        group.get("format", "pack-quantized") != "pack-quantized"
        or group.get("targets") != ["Linear"]
        or group.get("input_activations") is not None
        or group.get("output_activations") is not None
        or weights.get("num_bits") != 4
        or weights.get("type") != "int"
        or weights.get("symmetric") is not True
        or weights.get("strategy") != "group"
        or weights.get("group_size") not in (32, 64, 128)
        or weights.get("block_structure") is not None
        or weights.get("dynamic", False)
        or weights.get("actorder") not in (None, "static")
        or config.get("transform_config")
        or config.get("sparsity_config")
    ):
        raise ValueError("Supported compressed-tensors scheme: symmetric static grouped W4A16 Linear weights")
    cache = config.get("kv_cache_scheme")
    if cache and not (cache.get("num_bits") == 8 and cache.get("type") == "float"):
        raise ValueError("Unsupported compressed-tensors KV-cache scheme")
    return weights["group_size"]


def validate_float_config(config):
    """Validate the static NVFP4 + per-channel FP8 mixed export we execute."""
    if config.get("format") != "mixed-precision" or config.get("transform_config") or config.get("sparsity_config"):
        raise ValueError("Unsupported compressed floating-point export")
    formats = set()
    for group in config.get("config_groups", {}).values():
        w = group.get("weights") or {}
        a = group.get("input_activations") or {}
        fmt = group.get("format")
        common = w.get("type") == "float" and w.get("symmetric") and not w.get("dynamic", False)
        common = common and not w.get("block_structure") and w.get("actorder") in (None, "static")
        common = common and not a.get("block_structure")
        common = common and a.get("type") == "float" and a.get("symmetric") and not group.get("output_activations")
        if fmt == "nvfp4-pack-quantized":
            valid = (
                w.get("num_bits") == 4
                and w.get("group_size") == 16
                and w.get("strategy") == "tensor_group"
                and w.get("scale_dtype") == "torch.float8_e4m3fn"
                and a.get("num_bits") == 4
                and a.get("group_size") == 16
                and a.get("strategy") == "tensor_group"
                and a.get("dynamic") == "local"
                and a.get("scale_dtype", "torch.float8_e4m3fn") == "torch.float8_e4m3fn"
            )
        elif fmt == "float-quantized":
            valid = (
                w.get("num_bits") == 8
                and w.get("strategy") == "channel"
                and a.get("num_bits") == 8
                and a.get("strategy") == "token"
                and a.get("dynamic") is True
            )
        else:
            valid = False
        if not common or not valid:
            raise ValueError(f"Unsupported compressed floating-point group: {fmt}")
        formats.add(fmt)
    if "nvfp4-pack-quantized" not in formats:
        raise ValueError("Expected an NVFP4 configuration group")


def modelopt_fp8_targets(config):
    """Return explicit per-tensor FP8 targets in a mixed ModelOpt export."""
    return {
        target
        for group in config.get("config_groups", {}).values()
        if (group.get("weights") or {}).get("num_bits") == 8
        for target in group.get("targets", ())
    }


def _check_modelopt_header(config):
    """Reject a ModelOpt export whose top-level scheme is not group-16 NVFP4."""
    if (
        config.get("quant_method") != "modelopt"
        or config.get("quant_algo") not in ("NVFP4", "MIXED_PRECISION")
        or config.get("transform_config")
        or config.get("sparsity_config")
    ):
        raise ValueError("Unsupported ModelOpt NVFP4 quantization")


def _is_modelopt_fp8_group(config, group):
    """Tell whether one group is an explicit FP8 tensor list inside a mixed export."""
    weights = group.get("weights") or {}
    return bool(
        config["quant_algo"] == "MIXED_PRECISION"
        and weights.get("type") == "float"
        and weights.get("num_bits") == 8
        and not weights.get("dynamic")
        and not weights.get("group_size")
        and not weights.get("block_structure")
        and weights.get("strategy") in (None, "tensor")
        and all(
            config.get("quantized_layers", {}).get(target, {}).get("quant_algo") == "FP8" for target in group["targets"]
        )
    )


def _check_modelopt_groups(config, groups):
    """Return the single NVFP4 group, validating every FP8 group on the way."""
    linear_groups = []
    for group in groups:
        targets = group.get("targets") or []
        if not targets or group.get("output_activations"):
            raise ValueError("Unsupported ModelOpt targets or output quantization")
        if (group.get("weights") or {}).get("num_bits") == 4:
            linear_groups.append(group)
        elif not _is_modelopt_fp8_group(config, group):
            raise ValueError("Unsupported ModelOpt mixed-precision group")
    if len(linear_groups) != 1:
        raise ValueError("Expected one ModelOpt NVFP4 group")
    return linear_groups[0]


def _check_modelopt_nvfp4_group(config, group):
    """Require static group-16 weights and calibrated activations on the NVFP4 group."""
    if config["quant_algo"] == "NVFP4" and group["targets"] != ["Linear"]:
        raise ValueError("Unsupported ModelOpt NVFP4 targets")
    for name in ("weights", "input_activations"):
        spec = group.get(name) or {}
        if (
            spec.get("type") != "float"
            or spec.get("num_bits") != 4
            or spec.get("group_size") != 16
            or spec.get("dynamic", False)
            or spec.get("block_structure")
            or spec.get("symmetric", True) is not True
            or spec.get("strategy") not in (None, "tensor_group")
        ):
            raise ValueError("ModelOpt NVFP4 requires static group-16 weights and calibrated activations")


def validate_modelopt_config(config):
    """Accept group-16 ModelOpt NVFP4 with optional explicit FP8 tensors."""
    _check_modelopt_header(config)
    group = _check_modelopt_groups(config, list(config.get("config_groups", {}).values()))
    _check_modelopt_nvfp4_group(config, group)
    cache = config.get("kv_cache_scheme")
    if cache and not (cache.get("num_bits") == 8 and cache.get("type") == "float"):
        raise ValueError("Unsupported ModelOpt KV-cache scheme")
    return 16


# Quantized projections every eole decoder can carry, in the order the loaders
# expect. Linear-attention (GatedDeltaNet) layers add their own projections.
_ATTENTION_QUANT_LAYERS = [
    "gate_up_proj",
    "down_proj",
    "up_proj",
    "linear_values",
    "linear_query",
    "linear_keys",
    "final_linear",
]

_LINEAR_ATTENTION_QUANT_LAYERS = _ATTENTION_QUANT_LAYERS + [
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]

_LINEAR_MODULE_NAMES = frozenset(_LINEAR_ATTENTION_QUANT_LAYERS)


def _base_model_config(config, arch):
    """Read the fields every eole decoder config needs, with HF's usual aliases."""
    model_config = {
        "layers": config.get("num_hidden_layers", config.get("n_layer", config.get("n_layers"))),
        "hidden_size": config.get("hidden_size", config.get("n_embd", config.get("hidden_dim", config.get("d_model")))),
        "heads": config.get(
            "num_attention_heads",
            config.get("n_head", config.get("n_heads", config.get("decoder_attention_heads", 32))),
        ),  # default 32 patch for mistral-community/pixtral-12b
        "transformer_ff": config.get("intermediate_size", config.get("decoder_ffn_dim", None)),
        "mlp_activation_fn": ACT_TABLE[arch],
        "layer_norm": LN_TABLE[arch],
        "heads_kv": config.get("multi_query", False)
        or config.get(
            "num_key_value_heads",
            config.get(
                "num_kv_heads",
                config.get("n_head_kv", config.get("num_attention_heads", config.get("n_head"))),
            ),
        ),
        "head_dim": config.get("head_dim"),
        "attn_scaling": config.get("query_pre_attn_scalar", None),
        "parallel_residual": config.get("parallel_attn", False),
        "norm_eps": config.get(
            "rms_norm_eps",
            config.get("layer_norm_epsilon", config.get("layer_norm_eps", 1e-5)),
        ),
        "sliding_window": config.get("sliding_window") or 0,
        "max_position_embeddings": config.get("max_position_embeddings", 8192),
        "num_experts": config.get("num_local_experts", config.get("n_routed_experts", config.get("num_experts", 0))),
        "num_shared_experts": config.get("n_shared_experts", 1 if config.get("shared_expert_intermediate_size") else 0),
        "first_k_dense_replace": config.get("first_k_dense_replace", 0),
        "num_experts_per_tok": config.get("num_experts_per_tok", 0),
        "moe_transformer_ff": config.get("moe_intermediate_size", None),
        "add_qkvbias": False,
        "add_final_linear_bias": False,
        "add_ffnbias": False,
        "shared_layer_norm": False,
        "left_pad": True,
        "generator_bias": False,
        "adapter_bias": False,
        "rope_config": {
            "rotary_interleave": False,
            "rotary_theta": config.get("rope_theta", config.get("rope_parameters", {}).get("rope_theta", 10000)),
        },
        "embeddings": {
            "position_encoding_type": PositionEncodingType.Rotary,
            "n_positions": 0,
        },
    }
    if model_config["num_experts"] == 1 or model_config["num_experts"] is None:
        model_config["num_experts"] = 0
    return model_config


def _t5gemma_stack(config, arch):
    stack = _base_model_config(config, arch)
    _patch_rotary_dim(stack, config)
    if arch == "T5Gemma2ForConditionalGeneration":
        params = config["rope_parameters"]
        full = params["full_attention"]
        stack["rope_config"].update(
            rotary_theta=full["rope_theta"],
            rotary_theta_local=params["sliding_attention"]["rope_theta"],
            interleave_local=config.get("_sliding_window_pattern", 6),
            scaling_type="gemma3",
            scaling_factor=full.get("factor", 1.0),
        )
    fields = (
        "layers",
        "hidden_size",
        "heads",
        "heads_kv",
        "head_dim",
        "transformer_ff",
        "attn_scaling",
        "norm_eps",
        "sliding_window",
        "max_position_embeddings",
        "rope_config",
    )
    pattern = config.get("_sliding_window_pattern", 6 if arch == "T5Gemma2ForConditionalGeneration" else 2)
    layers = config.get("layer_types") or [
        "sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(stack["layers"])
    ]
    return {
        **{key: stack[key] for key in fields},
        "layer_types": layers,
        "attention_softcap": config.get(
            "attn_logit_softcapping", 50.0 if arch == "T5GemmaForConditionalGeneration" else None
        ),
    }


def _vision_encoder_config(vision_config):
    """Read the vision tower fields shared by every VLM."""
    return {
        "layers": vision_config.get("num_hidden_layers", 24),  # hard-coded for mistral-community/pixtral-12b
        "hidden_size": vision_config.get("hidden_size", vision_config.get("image_size", 0)),
        "transformer_ff": vision_config.get("intermediate_size", vision_config.get("image_size", 0) * 4),
        "image_size": vision_config.get("image_size", 0),
        "patch_size": vision_config.get("patch_size", 0),
        "heads": vision_config.get(
            "num_attention_heads", vision_config.get("image_size", 0) / vision_config.get("head_dim", 1)
        ),
        "heads_kv": vision_config.get(
            "num_attention_heads", vision_config.get("image_size", 0) / vision_config.get("head_dim", 1)
        ),
        "head_dim": vision_config.get(
            "head_dim", vision_config.get("hidden_size", 0) // vision_config.get("num_attention_heads", 1)
        ),
    }


def _apply_arch_overrides(model_config, arch, other_config, config, vision_config):
    """Deep-merge the per-architecture ``config_from_hf`` patch, if any.

    Each arch in ``MODEL_OVERRIDES`` may provide a ``config_from_hf(top, text, vis)``
    callable returning a partial config dict.
    """
    config_fn = MODEL_OVERRIDES.get(arch, {}).get("config_from_hf", None)
    if config_fn is None:
        return model_config
    arch_config = config_fn(other_config, config, vision_config)
    if not arch_config:
        return model_config
    merged = recursive_update_dict(model_config, arch_config, {})
    if merged.get("encoder") is None:
        # Text-only overrides of multimodal architectures disable the encoder.
        merged.pop("encoder", None)
    return merged


def _apply_whisper_generation_settings(model_config, arch, hf):
    """Drop Whisper's unused rope config and copy its audio generation settings."""
    if arch != "WhisperForConditionalGeneration":
        return
    model_config.pop("rope_config", None)
    if hf.generation_config is None:
        return
    audio_keys = ["suppress_tokens", "begin_suppress_tokens", "no_timestamps_token_id"]
    for key in audio_keys:
        if key in hf.generation_config:
            model_config[key] = hf.generation_config[key]
    # Rename to avoid collision with decoder's alignment_heads (int)
    if "alignment_heads" in hf.generation_config:
        model_config["word_timestamp_heads"] = hf.generation_config["alignment_heads"]


def _fill_derived_fields(model_config):
    """Fill the sizes HF leaves out and mirror hidden_size into the embeddings."""
    if model_config["transformer_ff"] is None:
        model_config["transformer_ff"] = model_config["hidden_size"] * 4
    if model_config["sliding_window"] is None:
        model_config["sliding_window"] = 0
    model_config["embeddings"].update(
        {
            "src_word_vec_size": model_config["hidden_size"],
            "tgt_word_vec_size": model_config["hidden_size"],
        }
    )


def _patch_rotary_dim(model_config, config):
    """Set the rotary dimension, skipping models with learned positional embeddings.

    ``partial_rotary_factor`` may live at the top level or inside
    ``rope_parameters`` (newer HF format).
    """
    if "rope_config" not in model_config:
        return
    partial_rotary = config.get("partial_rotary_factor", config.get("rope_parameters", {}).get("partial_rotary_factor"))
    if "rotary_dim" in config.keys():
        model_config["rope_config"]["rotary_dim"] = config["rotary_dim"]
    elif partial_rotary is not None:
        head_dim = model_config.get("head_dim") or (model_config["hidden_size"] // model_config["heads"])
        model_config["rope_config"]["rotary_dim"] = int(partial_rotary * head_dim)
    elif model_config.get("head_dim", None) is not None:
        model_config["rope_config"]["rotary_dim"] = model_config["head_dim"]
    else:
        model_config["rope_config"]["rotary_dim"] = model_config["hidden_size"] // model_config["heads"]


def _apply_rope_scaling(model_config, config):
    """Mirror HF's ``rope_scaling`` block into the eole rope config."""
    rope_scaling = config.get("rope_scaling", None)
    if rope_scaling is None or "rope_config" not in model_config:
        return
    model_config["rope_config"].update(
        {
            "scaling_type": rope_scaling.get("rope_type", rope_scaling.get("type", None)),
            "scaling_factor": rope_scaling.get("factor", 8.0),
            "alpha": rope_scaling.get("alpha", None),
            "xdrope_section": rope_scaling.get("xdrope_section", rope_scaling.get("mrope_section", None)),
            "low_freq_factor": rope_scaling.get("low_freq_factor", 1.0),
            "high_freq_factor": rope_scaling.get("high_freq_factor", 4.0),
            "original_max_position_embeddings": rope_scaling.get("original_max_position_embeddings", None),
        }
    )


def _apply_rope_parameters(model_config, config):
    """Handle the newer HF ``rope_parameters`` block (e.g. Qwen3.5 VL mrope).

    Only ``mrope_section`` is applied when present; this naturally skips
    Gemma4's per-layer-type format, which lacks these keys and is handled by
    ``_build_gemma4_decoder_patch`` inside ``config_from_hf``.
    """
    rope_params = config.get("rope_parameters", None)
    if rope_params is None:
        return
    mrope_section = rope_params.get("mrope_section", None)
    if mrope_section is not None:
        # HF mrope_interleaved distributes temporal/spatial frequencies; it does
        # not select adjacent-coordinate RoPE pairing. Qwen still pairs
        # coordinates across the two halves (rotary_interleave=False).
        model_config["rope_config"]["xdrope_section"] = mrope_section


def _validate_required_fields(model_config):
    """Reject a config that cannot describe a decoder."""
    required_fields = {
        "layers": "Can't find the number of layers in the config.json file",
        "hidden_size": "Can't find the model hidden size in the config.json file",
        "heads": "Can't find the number of heads in the config.json file",
    }
    for key, error_msg in required_fields.items():
        if model_config[key] is None:
            raise ValueError(error_msg)


def _hf_to_eole_module_map(arch):
    """Map HF module names to their eole name, e.g. ``shared_expert`` -> ``shared_experts``."""
    decoder_map = KEY_MAPS.get(arch, {}).get("decoder", {})
    hf_to_eole_map = {}
    for eole_key, hf_val in decoder_map.items():
        if not isinstance(eole_key, str):
            continue
        hf_suffix = hf_val[0] if isinstance(hf_val, tuple) else hf_val
        if not isinstance(hf_suffix, str):
            continue
        eole_parts = [p for p in eole_key.strip(".").split(".") if p and not p.isdigit()]
        hf_parts = [p for p in hf_suffix.strip(".").split(".") if p and not p.isdigit()]
        for hf_part, eole_part in zip(hf_parts, eole_parts):  # pairwise, not cartesian
            hf_to_eole_map[hf_part] = eole_part
    return hf_to_eole_map


def _autoround_excluded_modules(extra_config, hf_to_eole_map, target_bits):
    """Modules an AutoRound checkpoint left at high precision, in eole naming.

    We search each path for a known eole module name so that
    ``replace_autoround_linear`` can skip entire subtrees.
    """
    excluded_parent_modules = set()
    for hf_path, layer_cfg in extra_config.items():
        if ".*" in hf_path:
            continue
        bits = layer_cfg.get("bits", target_bits)
        data_type = layer_cfg.get("data_type", "")
        if bits < 16 and not data_type.lower().startswith(("float", "fp")):
            continue
        if "layers" not in hf_path:
            continue
        parts = hf_path.split(".")
        try:
            layer_idx_pos = [i for i, p in enumerate(parts) if p == "layers"][0]
            # parts after "layers" and the layer index, e.g. ['mlp', 'shared_expert_gate']
            sub_parts = [p for p in parts[layer_idx_pos + 2 :] if p and not p.isdigit()]
            # +2 skips "layers" and the numeric index. We want the submodule inside
            # the top-level block (mlp, ...), so take index 1 when available.
            hf_module_name = sub_parts[1] if len(sub_parts) >= 2 else sub_parts[0]
        except (IndexError, ValueError):
            continue
        excluded_parent_modules.add(hf_to_eole_map.get(hf_module_name, hf_module_name))
    return sorted(excluded_parent_modules)


def _gptq_excluded_modules(dynamic):
    """Modules named by the GPTQ ``dynamic`` negation patterns, in eole naming.

    Keys prefixed with ``-:`` are regex expressions over the full HF module path
    that identify layers which were NOT quantized.
    """
    candidate_eole_modules = ["self_attn", "linear_attn", "shared_experts", "experts", "mlp"]
    excluded_modules = []
    for pattern in [key[2:] for key in dynamic if key.startswith("-:")]:
        compiled = re.compile(pattern)
        for module in candidate_eole_modules:
            if compiled.search(module) and module not in excluded_modules:
                excluded_modules.append(module)
    return excluded_modules


def _awq_training_config(quant_config):
    """Read an AWQ checkpoint's quantization settings."""
    backend = quant_config.get("backend", "autoawq")
    quant_type_mapping = {
        "llm-awq": "awq_gemv",
        "autoawq": {"gemm": "awq_gemm", "gemv": "awq_gemv"},
    }
    quant_type = quant_type_mapping.get(backend, "").get(quant_config.get("version").lower(), "")
    if not quant_type:
        raise ValueError("Unknown quantization config")
    return {
        "quant_type": quant_type,
        "w_bit": quant_config.get("bits", quant_config.get("w_bit", 0)),
        "group_size": quant_config.get("group_size", quant_config.get("q_group_size", 0)),
        "quant_layers": list(_ATTENTION_QUANT_LAYERS),
    }, ["qweight", "qzeros", "scales", "weight", "bias"]


def _autoround_training_config(quant_config, arch):
    """Read an AutoRound checkpoint's quantization settings."""
    training_config = {
        "quant_type": "autoround",
        "w_bit": quant_config.get("bits", 4),
        "group_size": quant_config.get("group_size", 128),
        "autoround_packing_format": quant_config.get("packing_format", "auto_round:auto_gptq"),
        "autoround_sym": quant_config.get("sym", True),
        "quant_layers": list(_LINEAR_ATTENTION_QUANT_LAYERS),
    }
    extra_config = quant_config.get("extra_config", {})
    if extra_config:
        excluded = _autoround_excluded_modules(
            extra_config,
            _hf_to_eole_module_map(arch),
            quant_config.get("bits", 4),
        )
        if excluded:
            training_config["quant_exclude_modules"] = excluded
    return training_config, ["qweight", "qzeros", "scales", "weight", "bias"]


def _gptq_training_config(quant_config):
    """Read a GPTQ checkpoint's quantization settings.

    GPTQ uses the same tensor format as AutoRound with GPTQ packing, so it
    reuses the autoround backend.
    """
    training_config = {
        "quant_type": "autoround",
        "w_bit": quant_config.get("bits", 4),
        "group_size": quant_config.get("group_size", 128),
        "autoround_packing_format": "auto_round:auto_gptq",
        "autoround_sym": quant_config.get("sym", True),
        "quant_layers": list(_LINEAR_ATTENTION_QUANT_LAYERS),
    }
    dynamic = quant_config.get("dynamic", {})
    if dynamic:
        excluded = _gptq_excluded_modules(dynamic)
        if excluded:
            training_config["quant_exclude_modules"] = excluded
    return training_config, ["qweight", "qzeros", "scales", "weight", "bias"]


def _compressed_tensors_training_config(quant_config, hf, model_config):
    """Read a compressed-tensors or ModelOpt checkpoint's quantization plan."""
    modelopt = quant_config.get("quant_method") == "modelopt"
    floating = quant_config.get("format") == "mixed-precision" or modelopt
    if modelopt:
        group_size = validate_modelopt_config(quant_config)
    elif floating:
        validate_float_config(quant_config)
        group_size = 16
    else:
        group_size = validate_config(quant_config)
    modules = _compressed_quantized_modules(hf, model_config)
    training_config = {
        "quant_type": "nvfp4" if floating else "autoround",
        "w_bit": 4,
        "group_size": group_size,
        "autoround_packing_format": "auto_round:auto_gptq",
        "autoround_sym": True,
        "quant_layers": modules,
    }
    if quant_config.get("kv_cache_scheme"):
        logger.warning("Checkpoint KV-cache scales are not applied; Eole uses its own KV-cache settings")
    params = (
        ["qweight", "scales", "weight_global_scale", "input_global_scale", "weight", "bias"]
        if floating
        else ["qweight", "qzeros", "scales", "g_idx", "weight", "bias"]
    )
    return training_config, params


def _quantization_training(quant_config, arch, hf, model_config):
    """Return the training-config fields and tensor suffixes of a quantized checkpoint."""
    quant_method = quant_config.get("quant_method")
    if quant_method == "awq":
        return _awq_training_config(quant_config)
    if quant_method in ("intel/auto-round", "autoround", "auto-round"):
        return _autoround_training_config(quant_config, arch)
    if quant_method == "gptq":
        return _gptq_training_config(quant_config)
    if quant_method in ("compressed-tensors", "modelopt"):
        return _compressed_tensors_training_config(quant_config, hf, model_config)
    raise ValueError("Can convert only awq, autoround, gptq or supported compressed-tensors models")


def build_config_dict(hf):
    """Convert Hugging Face model configuration to eole config format.

    This function takes a HuggingfaceFiles dataclass object and extracts configuration parameters
    to create dictionaries for model architecture, training settings and various hyper-parameters.

    Args:
        hf: HuggingfaceFiles dataclass object containing config and architecture information

    Returns:
        tuple: Contains:
            - model_config (dict): Model architecture configuration
            - training_config (dict): Training and quantization settings
            - params (list): List of parameter names to extract
    """
    other_config = hf.config  # keep what is not text/vision for later use
    arch = hf.arch
    logger.info("Architecture: %s", arch)
    vision_config = other_config.get("vision_config", None)
    config = other_config.get("text_config", other_config.get("language_config", other_config))

    if arch in ("T5GemmaForConditionalGeneration", "T5Gemma2ForConditionalGeneration"):
        config = other_config["decoder"]
    model_config = _base_model_config(config, arch)
    if vision_config is not None:
        model_config["encoder"] = _vision_encoder_config(vision_config)
    model_config = _apply_arch_overrides(model_config, arch, other_config, config, vision_config)
    gemma = arch in (
        "Gemma2ForCausalLM",
        "Gemma3ForCausalLM",
        "Gemma3ForConditionalGeneration",
        "Gemma4ForCausalLM",
        "Gemma4ForConditionalGeneration",
    )
    if gemma:
        # HF can omit defaults from serialized configs. Explicit null disables a cap.
        gemma2 = arch == "Gemma2ForCausalLM"
        attention_cap = config.get("attn_logit_softcapping", 50.0 if gemma2 else None)
        final_cap = config.get("final_logit_softcapping", 30.0 if gemma2 else None)
        if attention_cap is not None:
            model_config.setdefault("decoder", {})["attention_softcap"] = attention_cap
        if final_cap is not None:
            model_config.setdefault("decoder", {})["final_logit_softcap"] = final_cap
    processor_fn = MODEL_OVERRIDES.get(arch, {}).get("processor_from_hf")
    if processor_fn is not None:
        model_config.update(processor_fn(model_config, hf.processor_config))
    _apply_whisper_generation_settings(model_config, arch, hf)
    _fill_derived_fields(model_config)
    _patch_rotary_dim(model_config, config)
    _apply_rope_scaling(model_config, config)
    _apply_rope_parameters(model_config, config)
    _validate_required_fields(model_config)

    # Gemma and Whisper checkpoints can omit the tied head and its config flag.
    tie_default = False
    if gemma:
        tie_default = other_config.get("tie_word_embeddings", model_config["share_decoder_embeddings"])
    if arch == "WhisperForConditionalGeneration":
        # proj_out is tied to the decoder embeddings in every Whisper model;
        # the config usually does not carry tie_word_embeddings.
        tie_default = True
    model_config["share_decoder_embeddings"] = config.get("tie_word_embeddings", tie_default)

    # quantization_config may be at the top level (e.g. Qwen3_5MoeForConditionalGeneration)
    # or inside text_config; check top-level first, then text_config fallback.
    quant_config = other_config.get("quantization_config", config.get("quantization_config", {}))
    if arch in ("T5GemmaForConditionalGeneration", "T5Gemma2ForConditionalGeneration"):
        merged = arch == "T5Gemma2ForConditionalGeneration"
        source = other_config["encoder"]
        encoder = _t5gemma_stack(source["text_config"] if merged else source, arch)
        model_config.update(
            encoder={"encoder_type": "transformer", "centered_window": merged, **encoder},
            decoder={
                "decoder_type": "transformer",
                **_t5gemma_stack(config, arch),
                "merged_attention": merged,
                "cross_attention_hidden_size": encoder["hidden_size"],
                "final_logit_softcap": config.get("final_logit_softcapping", None if merged else 30.0),
            },
            ffn_layernorm=True,
            left_pad=False,
            share_decoder_embeddings=other_config.get("tie_word_embeddings", True),
        )
        if merged:
            model_config.update(share_embeddings=True, query_norm=True, key_norm=True)
        model_config["embeddings"].update(normalize=True, src_word_vec_size=encoder["hidden_size"])

    if quant_config and not model_config.get("decoder", {}).get("layer_loop"):
        training_config, params = _quantization_training(quant_config, arch, hf, model_config)
    else:
        training_config = {"quant_type": "", "w_bit": 0, "group_size": 0, "quant_layers": []}
        params = ["weight", "bias"]
    return model_config, training_config, params


def _packed_linear_modules(keys, quant):
    """Modules a compressed-tensors checkpoint stores in packed form.

    Float-quantized checkpoints flag their packed projections with a
    ``weight_scale`` instead of ``weight_packed``, except for the tensors a
    ModelOpt export keeps at FP8.
    """
    packed = {key.removesuffix(".weight_packed") for key in keys if key.endswith(".weight_packed")}
    floating = quant.get("format") == "mixed-precision" or quant.get("quant_method") == "modelopt"
    if not floating:
        return packed
    fp8_targets = modelopt_fp8_targets(quant) if quant.get("quant_method") == "modelopt" else set()
    packed.update(
        module
        for key in keys
        if key.endswith(".weight_scale") and (module := key.removesuffix(".weight_scale")) not in fp8_targets
    )
    return packed


def _split_packed_module(source_module, prefix):
    """Split ``<prefix><index>.<suffix>`` into the layer index and the mapped suffix.

    A module outside ``prefix`` is not part of this section, whatever the rest
    of its name looks like.
    """
    if not source_module.startswith(prefix):
        return None
    remainder = source_module[len(prefix) :]
    index, separator, suffix = remainder.partition(".")
    if not separator or not index.isdigit():
        return None
    return int(index), "." + suffix + "."


def _map_packed_module(suffix, index, offset, mapping, target_prefix):
    """Translate one packed module suffix into its eole name, or None if it is not a linear."""
    for target, source in mapping.items():
        if (
            isinstance(source, str)
            and source == suffix
            and target.endswith(".")
            and target.rstrip(".").rsplit(".", 1)[-1] in _LINEAR_MODULE_NAMES
        ):
            return target_prefix + str(index - offset) + target[:-1]
    return None


def _mtp_layer_offset(hf, model_config, prefix):
    """Source index where the MTP heads start, which is 0 for the decoder itself."""
    if prefix != hf.decoder_layer_prefix:
        return 0
    offset = KEY_MAPS[hf.arch].get("mtp_layer_start")
    if offset is None:
        offset = max(model_config["layers"], model_config.get("encoder", {}).get("layers", 0))
    return offset


def _packed_vocabulary_head(hf, model_config, packed, floating):
    """Source prefix of a packed output projection, or None when the checkpoint has none."""
    generator = KEY_MAPS[hf.arch].get("generator.weight")
    if not (floating and isinstance(generator, str) and generator.endswith(".weight")):
        return None
    prefix = generator.removesuffix(".weight")
    if prefix not in packed:
        return None
    if model_config["share_decoder_embeddings"] or hf.config.get("tie_word_embeddings", False):
        raise ValueError("Compressed vocabulary heads cannot share decoder embeddings")
    return prefix


def _section_packed_modules(hf, model_config, packed, section, prefix, target_prefix):
    """Map the packed modules of one checkpoint section, decoder or MTP heads."""
    offset = _mtp_layer_offset(hf, model_config, prefix) if section == "mtp" else 0
    mapping = KEY_MAPS[hf.arch].get(section, {})
    modules = {}
    for source_module in packed:
        parts = _split_packed_module(source_module, prefix)
        if parts is None:
            continue
        index, suffix = parts
        if index < offset:
            continue
        if section == "decoder" and index >= model_config["layers"]:
            continue
        target = _map_packed_module(suffix, index, offset, mapping, target_prefix)
        if target is not None:
            modules[source_module] = target
    return modules


def _compressed_quantized_modules(hf, model_config):
    """Map the packed weights of a compressed-tensors checkpoint to eole module names."""
    keys = hf.source_keys()
    quant = hf.config.get("quantization_config", hf.config.get("text_config", {}).get("quantization_config", {}))
    floating = quant.get("format") == "mixed-precision" or quant.get("quant_method") == "modelopt"
    packed = _packed_linear_modules(keys, quant)
    if not packed:
        raise ValueError("compressed-tensors checkpoint contains no packed Linear weights")
    if not floating and any(module + ".weight" in keys for module in packed):
        raise ValueError("Packed and floating-point weights coexist for the same module")

    modules = {}
    for section, prefix, target_prefix in (
        ("decoder", hf.decoder_layer_prefix, "decoder.transformer_layers."),
        ("mtp", hf.mtp_layer_prefix, "mtp_heads."),
    ):
        if prefix is not None:
            modules.update(_section_packed_modules(hf, model_config, packed, section, prefix, target_prefix))

    head = _packed_vocabulary_head(hf, model_config, packed, floating)
    if head is not None:
        modules[head] = "generator"
    unmapped = packed - modules.keys()
    if unmapped:
        raise ValueError("Unsupported packed weight mappings: " + ", ".join(sorted(unmapped)))
    if any(key.endswith((".weight_g_idx", ".weight_zero_point")) for key in keys):
        raise ValueError("compressed-tensors activation-order indices and asymmetric zero points are unsupported")
    return sorted(modules.values())


def check_generation_config(hf):
    generation = hf.generation_config or {}
    keys = ["top_k", "top_p", "temperature", "max_length"]
    settings = {key: generation[key] for key in keys if key in generation}
    generation_fn = MODEL_OVERRIDES.get(hf.arch, {}).get("generation_from_hf")
    return generation_fn(settings) if generation_fn is not None else settings
