from copy import deepcopy
from collections import defaultdict

from eole.config.models import (
    TransformerEncoderModelConfig,
    TransformerModelConfig,
    TransformerLMModelConfig,
    VisionTransformerLMModelConfig,
    WhisperModelConfig,
    Wav2Vec2ModelConfig,
    CohereASRV2ModelConfig,
)
from eole.config import recursive_update_dict
from eole.constants import PositionEncodingType

# Default tensor key mappings, based on Llama
BASE_KEY_MAP = {
    "decoder_layer_prefix": "model.layers.",
    # keys outside of encoder/decoder subsections will be centralized in the first shard
    "tgt_emb.embeddings.weight": "model.embed_tokens.weight",
    "decoder.layer_norm.weight": "model.norm.weight",
    "generator.weight": "lm_head.weight",
    "decoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.o_proj.",
        ".mlp.gate_up_proj.": ".mlp.gate_proj.",
        ".mlp.down_proj.": ".mlp.down_proj.",
        ".mlp.up_proj.": ".mlp.up_proj.",
        ".input_layernorm.": ".input_layernorm.",
        ".post_attention_layernorm.": ".post_attention_layernorm.",
    },
}


# ---------------------------------------------------------------------------
# MODEL_OVERRIDES: per-arch tensor-name mappings and config-building overrides.
#
# Each entry may contain:
#   • Flat string keys: tensor-name mappings merged into BASE_KEY_MAP.
#   • Sub-dict keys ("decoder", "encoder", …): per-layer key maps.
#   • "config_from_hf": callable(top, text_cfg, vis_cfg) -> dict
#     Deep-merged into the model_config built by hf_config.build_config_dict.
#   • "processor_from_hf": callable(model_config, processor) -> dict
#     Requires processor_config.json and adds its settings to the model config.
#   • "generation_from_hf": callable(settings) -> dict of inference options.
#   • "extra_weights": callable(model_config) yielding required model-level mappings.
#
# Config callbacks are used by hf_config, not included in KEY_MAPS.
#
# For simple (single-expression) config overrides an inline lambda is used.
# For complex multi-statement overrides a named function is defined immediately
# above the MODEL_OVERRIDES entry that uses it.  Shared helpers used by several
# arches are placed just before the first arch that needs them.
# ---------------------------------------------------------------------------

MODEL_OVERRIDES: dict = {}

MODEL_OVERRIDES["LlamaForCausalLM"] = {}  # default / base
MODEL_OVERRIDES["MistralForCausalLM"] = {}


def _deepseekv3_config_from_hf(top, text, vis):
    """Config for DeepseekV3ForCausalLM and DeepseekR1ForCausalLM (reasoning variant)."""
    num_mtp_heads = text.get("num_nextn_predict_layers", top.get("num_nextn_predict_layers", 1))
    return {
        "decoder": {
            "layer_norm": "rms",
            "norm_eps": text.get("rms_norm_eps", 1e-6),
            "num_mtp_heads": num_mtp_heads,
            "mtp_lambda": 0.1,
        },
    }


# DeepSeek-V3 and DeepSeek-R1 use the same decoder layer prefix for MTP layers.
# MTP heads occupy `model.layers.{num_hidden_layers + k}` in the HF checkpoint.
# The `mtp_layer_start` entry tells the converter to subtract this offset when
# computing the EOLE MTP head index (so HF layer 61 → mtp_heads.0, etc.).
#
# Note on weight compatibility: DeepSeek-V3 uses a two-stream combination:
#   eh_proj(concat(hnorm(h), enorm(emb))) → hidden_size
# whereas EOLE MTPHead uses:
#   enorm(proj(h)) + tgt_emb  (simpler additive design)
# As a best-effort mapping:
#   - HF `hnorm` → EOLE `enorm` (normalize hidden state before combination)
#   - HF `eh_proj[:, :hidden_size]` → EOLE `proj` (hidden-state half of the projection)
# This approximation allows reuse of pre-trained DeepSeek-V3 MTP weights as
# a warm-start for fine-tuning.
_DEEPSEEKV3_MTP_KEYS = {
    ".enorm.": ".hnorm.",
    ".proj.": (".eh_proj.", "[:, :hidden_size]"),
    ".layer.self_attn.linear_query.": ".self_attn.q_proj.",
    ".layer.self_attn.linear_keys.": ".self_attn.k_proj.",
    ".layer.self_attn.linear_values.": ".self_attn.v_proj.",
    ".layer.self_attn.final_linear.": ".self_attn.o_proj.",
    ".layer.mlp.gate_up_proj.": ".mlp.gate_proj.",
    ".layer.mlp.up_proj.": ".mlp.up_proj.",
    ".layer.mlp.down_proj.": ".mlp.down_proj.",
    ".layer.input_layernorm.": ".input_layernorm.",
    ".layer.post_attention_layernorm.": ".post_attention_layernorm.",
}

MODEL_OVERRIDES["DeepseekV3ForCausalLM"] = {
    "decoder": {
        ".mlp.gate.": ".mlp.gate.",
        **{
            f".mlp.experts.{i}.{k}": f".mlp.experts.{i}.{v}"
            for i in range(256)
            for k, v in {"gate_up_proj.": "gate_proj.", "down_proj.": "down_proj.", "up_proj.": "up_proj."}.items()
        },
        **{
            f".mlp.shared_experts.{k}": f".mlp.shared_experts.{v}"
            for k, v in {"gate_up_proj.": "gate_proj.", "down_proj.": "down_proj.", "up_proj.": "up_proj."}.items()
        },
    },
    "mtp": _DEEPSEEKV3_MTP_KEYS,
    "mtp_layer_prefix": "model.layers.",
    # num_hidden_layers will be substituted at conversion time via config_from_hf
    # (DeepSeek-V3 has 61 main layers, so MTP head 0 is at model.layers.61)
    "mtp_layer_start": None,  # set dynamically below via config_from_hf
    "config_from_hf": _deepseekv3_config_from_hf,
}

# DeepSeek-R1 shares the same architecture as DeepSeek-V3
MODEL_OVERRIDES["DeepseekR1ForCausalLM"] = deepcopy(MODEL_OVERRIDES["DeepseekV3ForCausalLM"])
MODEL_OVERRIDES["DeepseekR1ForCausalLM"]["config_from_hf"] = _deepseekv3_config_from_hf

MODEL_OVERRIDES["Qwen2ForCausalLM"] = {
    "config_from_hf": lambda top, text, vis: {
        "add_qkvbias": True,
    },
}

MODEL_OVERRIDES["Qwen3ForCausalLM"] = {
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "decoder": {
            "query_norm": True,
            "key_norm": True,
        }
    },
}


def _qwen3moe_config_from_hf(top, text, vis):
    """Config for Qwen3MoeForCausalLM, including optional MTP heads."""
    num_mtp_heads = text.get("num_nextn_predict_layers", top.get("num_nextn_predict_layers", 0))
    cfg = {
        "decoder": {
            "query_norm": True,
            "key_norm": True,
        }
    }
    if num_mtp_heads:
        cfg["decoder"]["num_mtp_heads"] = num_mtp_heads
        cfg["decoder"]["mtp_lambda"] = 0.1
    return cfg


# Qwen3MoE MTP heads use the same enorm+hnorm+eh_proj fusion as DeepSeek-V3,
# but the transformer layer inside is Qwen3MoE-style (GQA + QK-norm + MoE),
# matching the main decoder layer structure.
_QWEN3MOE_MTP_KEYS = {
    ".enorm.": ".hnorm.",
    ".proj.": (".eh_proj.", "[:, :hidden_size]"),
    ".layer.self_attn.linear_query.": ".self_attn.q_proj.",
    ".layer.self_attn.linear_keys.": ".self_attn.k_proj.",
    ".layer.self_attn.linear_values.": ".self_attn.v_proj.",
    ".layer.self_attn.final_linear.": ".self_attn.o_proj.",
    ".layer.self_attn.q_norm.": ".self_attn.q_norm.",
    ".layer.self_attn.k_norm.": ".self_attn.k_norm.",
    ".layer.mlp.gate.": ".mlp.gate.",
    **{f".layer.mlp.experts.{i}.gate_up_proj.": f".mlp.experts.{i}.gate_proj." for i in range(128)},
    **{f".layer.mlp.experts.{i}.up_proj.": f".mlp.experts.{i}.up_proj." for i in range(128)},
    **{f".layer.mlp.experts.{i}.down_proj.": f".mlp.experts.{i}.down_proj." for i in range(128)},
    ".layer.input_layernorm.": ".input_layernorm.",
    ".layer.post_attention_layernorm.": ".post_attention_layernorm.",
}

MODEL_OVERRIDES["Qwen3MoeForCausalLM"] = {
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".mlp.gate.": ".mlp.gate.",
        **{f".mlp.experts.{i}.gate_up_proj.": f".mlp.experts.{i}.gate_proj." for i in range(128)},
        **{f".mlp.experts.{i}.up_proj.": f".mlp.experts.{i}.up_proj." for i in range(128)},
        **{f".mlp.experts.{i}.down_proj.": f".mlp.experts.{i}.down_proj." for i in range(128)},
    },
    "mtp": _QWEN3MOE_MTP_KEYS,
    # MTP layers live at model.layers.{num_hidden_layers + k} — same prefix as main layers.
    # mtp_layer_start=None means "use num_hidden_layers at runtime" (resolved dynamically).
    "mtp_layer_prefix": "model.layers.",
    "mtp_layer_start": None,
    "config_from_hf": _qwen3moe_config_from_hf,
}

MODEL_OVERRIDES["Gemma2ForCausalLM"] = {
    "decoder": {
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "share_decoder_embeddings": True,
        "ffn_layernorm": True,
        "embeddings": {
            "normalize": True,
        },
    },
}

MODEL_OVERRIDES["MixtralForCausalLM"] = {
    "decoder": {
        ".mlp.gate.": ".block_sparse_moe.gate.",
        **{
            f".mlp.experts.{i}.{attr}": f".block_sparse_moe.experts.{i}.w{j + 1}."
            for i in range(8)
            for j, attr in enumerate(["gate_up_proj.", "down_proj.", "up_proj."])
        },
    },
    "config_from_hf": lambda top, text, vis: {
        "decoder": {"moe_transformer_ff": 14336},
        "moe_softmax_after": True,
        "shared_layer_norm": True,
    },
}

MODEL_OVERRIDES["PhiForCausalLM"] = {
    "decoder.layer_norm.weight": "model.final_layernorm.weight",
    "decoder.layer_norm.bias": "model.final_layernorm.bias",
    "generator.bias": "lm_head.bias",
    "decoder": {
        ".self_attn.final_linear.": ".self_attn.dense.",
        ".mlp.gate_up_proj.": ".mlp.fc1.",
        ".mlp.down_proj.": ".mlp.fc2.",
        ".input_layernorm.": (".input_layernorm.", ""),
    },
    "config_from_hf": lambda top, text, vis: {
        "parallel_residual": True,
        "shared_layer_norm": True,
        "add_qkvbias": True,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
    },
}

MODEL_OVERRIDES["Phi3ForCausalLM"] = {
    "decoder": {
        ".self_attn.linear_query.": (".self_attn.qkv_proj.", "[:hidden_size, :]"),
        ".self_attn.linear_keys.": (
            ".self_attn.qkv_proj.",
            "[hidden_size:2*hidden_size, :]",
        ),
        ".self_attn.linear_values.": (".self_attn.qkv_proj.", "[-hidden_size:, :]"),
        ".mlp.gate_up_proj.": (".mlp.gate_up_proj.", "[:transformer_ff, :]"),
        ".mlp.up_proj.": (".mlp.gate_up_proj.", "[transformer_ff:, :]"),
    }
}

MODEL_OVERRIDES["PhiMoEForCausalLM"] = {
    "decoder": {
        ".mlp.gate.": ".block_sparse_moe.gate.",
        **{
            f".mlp.experts.{i}.{attr}": f".block_sparse_moe.experts.{i}.w{j + 1}."
            for i in range(16)
            for j, attr in enumerate(["gate_up_proj.", "down_proj.", "up_proj."])
        },
    },
    "config_from_hf": lambda top, text, vis: {
        "decoder": {"moe_transformer_ff": 6400},
        "add_qkvbias": True,
        "add_final_linear_bias": True,
    },
}

MODEL_OVERRIDES["HunYuanDenseV1ForCausalLM"] = {
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.query_layernorm.",
        ".self_attn.k_norm.": ".self_attn.key_layernorm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "query_norm": True,
        "key_norm": True,
        "qk_norm_post_rope": True,
    },
}

MODEL_OVERRIDES["GPT2LMHeadModel"] = {
    "decoder_layer_prefix": "h.",
    "decoder.layer_norm.weight": "ln_f.weight",
    "decoder.layer_norm.bias": "ln_f.bias",
    "tgt_emb.pe.weight": "wpe.weight",
    "tgt_emb.embeddings.weight": "wte.weight",
    "generator.weight": "wte.weight",  # shared with embeddings
    "decoder": {
        ".self_attn.linear_query.": (".attn.c_attn.", ".t()[:hidden_size, ...]"),
        ".self_attn.linear_keys.": (
            ".attn.c_attn.",
            ".t()[hidden_size:2*hidden_size, ...]",
        ),
        ".self_attn.linear_values.": (".attn.c_attn.", ".t()[-hidden_size:, ...]"),
        ".self_attn.final_linear.": (".attn.c_proj.", ".t()"),
        ".mlp.gate_up_proj.": (".mlp.c_fc.", ".t()"),
        ".mlp.down_proj.": (".mlp.c_proj.", ".t()"),
        ".input_layernorm.": ".ln_1.",
        ".post_attention_layernorm.": ".ln_2.",
    },
    "config_from_hf": lambda top, text, vis: {
        "shared_layer_norm": True,
        "add_qkvbias": True,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
        "embeddings": {
            "position_encoding_type": "Learned",
            "n_positions": 1024,
        },
        "left_pad": False,
    },
}

MODEL_OVERRIDES["XLMRobertaXLForMaskedLM"] = {
    "encoder_layer_prefix": "roberta.encoder.layer.",
    "encoder.layer_norm.weight": "roberta.encoder.LayerNorm.weight",
    "encoder.layer_norm.bias": "roberta.encoder.LayerNorm.bias",
    "src_emb.embeddings.weight": "roberta.embeddings.word_embeddings.weight",
    "src_emb.pe.weight": "roberta.embeddings.position_embeddings.weight",
    "encoder": {
        ".self_attn.linear_query.": ".attention.self.query.",
        ".self_attn.linear_keys.": ".attention.self.key.",
        ".self_attn.linear_values.": ".attention.self.value.",
        ".self_attn.final_linear.": ".attention.output.dense.",
        ".mlp.gate_up_proj.": ".intermediate.dense.",
        ".mlp.down_proj.": ".output.dense.",
        ".input_layernorm.": ".attention.self_attn_layer_norm.",
        ".post_attention_layernorm.": ".LayerNorm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "add_qkvbias": True,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
        "embeddings": {
            "position_encoding_type": "Learned",
            "n_positions": 514,
            "position_shift": 2,
        },
        "left_pad": False,
    },
}

MODEL_OVERRIDES["LlavaForConditionalGeneration"] = {
    "decoder_layer_prefix": "language_model.model.layers.",
    "tgt_emb.embeddings.weight": "language_model.model.embed_tokens.weight",
    "decoder.layer_norm.weight": "language_model.model.norm.weight",
    "generator.weight": "language_model.lm_head.weight",
    "encoder.patch_conv.weight": "vision_tower.patch_conv.weight",
    "encoder.ln_pre.weight": "vision_tower.ln_pre.weight",
    "encoder_layer_prefix": "vision_tower.transformer.layers.",
    "encoder": {
        "layers": 24,
        ".self_attn.linear_query.": ".attention.q_proj.",
        ".self_attn.linear_keys.": ".attention.k_proj.",
        ".self_attn.linear_values.": ".attention.v_proj.",
        ".self_attn.final_linear.": ".attention.o_proj.",
        ".mlp.gate_up_proj.": ".feed_forward.gate_proj.",
        ".mlp.down_proj.": ".feed_forward.down_proj.",
        ".mlp.up_proj.": ".feed_forward.up_proj.",
        ".input_layernorm.": ".attention_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
    },
    # vision_adapter
    "adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
    "adapter.w_in.bias": "multi_modal_projector.linear_1.bias",
    "adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
    "adapter.w_out.bias": "multi_modal_projector.linear_2.bias",
    "config_from_hf": lambda top, text, vis: {
        "adapter_bias": top.get("multimodal_projector_bias", False),
        "projector_activation_fn": top.get("projector_hidden_act", "gelu"),
        "spatial_merge_size": top.get("spatial_merge_size", None),
        "encoder": {
            "mlp_activation_fn": ACT_TABLE["LlavaForConditionalGeneration"],
            "layer_norm": LN_TABLE["LlavaForConditionalGeneration"],
            "norm_eps": text.get("rms_norm_eps", text.get("layer_norm_epsilon", text.get("layer_norm_eps", 1e-5))),
            "rope_config": {
                "rotary_theta": vis["rope_theta"],
                "rotary_interleave": False,
            },
            # static encoder properties
            "num_channels": 3,
            "image_token_id": 10,
            "layernorm_pre": True,
        },
    },
}

MODEL_OVERRIDES["Mistral3ForConditionalGeneration"] = {
    "decoder_layer_prefix": "language_model.model.layers.",
    "tgt_emb.embeddings.weight": "language_model.model.embed_tokens.weight",
    "decoder.layer_norm.weight": "language_model.model.norm.weight",
    "generator.weight": "language_model.lm_head.weight",
    "encoder.patch_conv.weight": "vision_tower.patch_conv.weight",
    "encoder.ln_pre.weight": "vision_tower.ln_pre.weight",
    # vision_tower
    "encoder_layer_prefix": "vision_tower.transformer.layers.",
    "encoder": {
        "layers": 24,
        ".self_attn.linear_query.": ".attention.q_proj.",
        ".self_attn.linear_keys.": ".attention.k_proj.",
        ".self_attn.linear_values.": ".attention.v_proj.",
        ".self_attn.final_linear.": ".attention.o_proj.",
        ".mlp.gate_up_proj.": ".feed_forward.gate_proj.",
        ".mlp.down_proj.": ".feed_forward.down_proj.",
        ".mlp.up_proj.": ".feed_forward.up_proj.",
        ".input_layernorm.": ".attention_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
    },
    # vision_adapter
    "adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
    "adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
    "adapter.layernorm.weight": "multi_modal_projector.norm.weight",
    "adapter.patch_merger.merging_layer.weight": "multi_modal_projector.patch_merger.merging_layer.weight",
    "config_from_hf": lambda top, text, vis: {
        "adapter_bias": top.get("multimodal_projector_bias", False),
        "projector_activation_fn": top.get("projector_hidden_act", "gelu"),
        "spatial_merge_size": top.get("spatial_merge_size", None),
        "encoder": {
            "mlp_activation_fn": ACT_TABLE["Mistral3ForConditionalGeneration"],
            "layer_norm": LN_TABLE["Mistral3ForConditionalGeneration"],
            "norm_eps": text.get("rms_norm_eps", text.get("layer_norm_epsilon", text.get("layer_norm_eps", 1e-5))),
            "rope_config": {
                "rotary_theta": vis["rope_theta"],
                "rotary_interleave": False,
            },
            # static encoder properties
            "num_channels": 3,
            "image_token_id": 10,
            "layernorm_pre": True,
        },
    },
}

MODEL_OVERRIDES["Gemma3ForCausalLM"] = {
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "share_decoder_embeddings": True,
        "ffn_layernorm": True,
        "embeddings": {
            "normalize": True,
        },
        "decoder": {
            "query_norm": True,
            "key_norm": True,
            "rope_config": {
                "rotary_theta": 1000000,
                "rotary_theta_local": 10000,
                "interleave_local": 6,
                "tmax_index": 1,
                "rotary_interleave": False,
            },
            "max_position_embeddings": 131072,
        },
    },
}


def _gemma4_layer_types(text):
    """Layer types of a Gemma4 decoder, synthesized when HF leaves them implicit."""
    layer_types = text.get("layer_types", None)
    if layer_types is not None:
        return layer_types
    n_layers = text.get("num_hidden_layers", 0)
    if not n_layers:
        return None
    sliding_window_pattern = 6
    layer_types = [
        "sliding_attention" if bool((i + 1) % sliding_window_pattern) else "full_attention" for i in range(n_layers)
    ]
    if layer_types[-1] != "full_attention":
        layer_types[-1] = "full_attention"
    return layer_types


def _gemma4_rope_config(text, layer_types, global_head_dim):
    """Build the per-layer-type rope settings of a Gemma4 decoder."""
    rope_params = text.get("rope_parameters", None)
    sliding_rope = None
    full_rope = None
    if isinstance(rope_params, dict) and "sliding_attention" in rope_params:
        sliding_rope = rope_params.get("sliding_attention", {})
        full_rope = rope_params.get("full_attention", {})

    global_theta = 1_000_000
    local_theta = 10_000
    rotary_dim_global = 0
    partial_rotary_factor = 0.0
    if full_rope:
        global_theta = int(full_rope.get("rope_theta", global_theta))
        partial_factor = full_rope.get("partial_rotary_factor", None)
        if partial_factor is not None and global_head_dim:
            partial_rotary_factor = float(partial_factor)
            rotary_dim_global = int(partial_factor * global_head_dim)
    if sliding_rope:
        local_theta = int(sliding_rope.get("rope_theta", local_theta))

    interleave_local = 6
    if layer_types:
        n_full = sum(1 for layer_type in layer_types if layer_type == "full_attention")
        if n_full > 0:
            interleave_local = len(layer_types) // n_full

    rope_config = {
        "rotary_theta": global_theta,
        "rotary_theta_local": local_theta,
        "interleave_local": interleave_local,
        "tmax_index": 0,
        "rotary_interleave": False,
    }
    if partial_rotary_factor > 0.0:
        rope_config["partial_rotary_factor"] = partial_rotary_factor
    if rotary_dim_global > 0:
        rope_config["rotary_dim_global"] = rotary_dim_global
    return rope_config


def _gemma4_per_layer_input(text):
    """Per-layer input embedding sizes, when this checkpoint uses them."""
    hidden_size_per_layer_input = text.get("hidden_size_per_layer_input", 0)
    if not hidden_size_per_layer_input:
        return {}
    return {
        "hidden_size_per_layer_input": hidden_size_per_layer_input,
        "vocab_size_per_layer_input": text.get("vocab_size_per_layer_input", 0),
    }


def _build_gemma4_decoder_patch(text):
    """Build the Gemma4-specific decoder config patch from HF text config.

    Returns a partial model_config dict to be deep-merged into the full config.
    Handles layer_types, per-layer-type rope parameters, global_head_dim,
    global_heads_kv, per-layer input embedding, value_norm, kv sharing,
    and double-wide MLP.
    """
    layer_types = _gemma4_layer_types(text)
    head_dim = text.get("head_dim", None)
    global_head_dim = text.get("global_head_dim", None)
    if global_head_dim is None:
        global_head_dim = head_dim

    heads_kv = text.get("num_key_value_heads", None)
    num_global_kv_heads = text.get("num_global_key_value_heads", None)
    if num_global_kv_heads is None:
        num_global_kv_heads = heads_kv

    patch = {"decoder": {}, "rope_config": {}}
    if layer_types is not None:
        patch["decoder"]["layer_types"] = layer_types

    rope_config = _gemma4_rope_config(text, layer_types, global_head_dim)
    patch["decoder"]["rope_config"] = rope_config
    # Also set model-level rope_config so it propagates through _override_values
    patch["rope_config"] = dict(rope_config)

    if global_head_dim and global_head_dim != head_dim:
        patch["decoder"]["global_head_dim"] = global_head_dim
    if num_global_kv_heads and num_global_kv_heads != heads_kv:
        patch["decoder"]["global_heads_kv"] = num_global_kv_heads

    patch["decoder"].update(_gemma4_per_layer_input(text))

    patch["decoder"]["value_norm"] = True

    num_kv_shared = text.get("num_kv_shared_layers", 0)
    if num_kv_shared:
        patch["decoder"]["num_kv_shared_layers"] = num_kv_shared
    if text.get("use_double_wide_mlp", False):
        patch["decoder"]["use_double_wide_mlp"] = True

    return patch


MODEL_OVERRIDES["Gemma4ForCausalLM"] = {
    "decoder.embed_tokens_per_layer.weight": "model.embed_tokens_per_layer.weight",
    "decoder.per_layer_model_projection.weight": "model.per_layer_model_projection.weight",
    "decoder.per_layer_projection_norm.weight": "model.per_layer_projection_norm.weight",
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
        ".layer_scalar": ".layer_scalar",
        ".per_layer_input_gate.": ".per_layer_input_gate.",
        ".per_layer_projection.": ".per_layer_projection.",
        ".post_per_layer_input_norm.": ".post_per_layer_input_norm.",
    },
    "config_from_hf": lambda top, text, vis: recursive_update_dict(
        {
            "share_decoder_embeddings": True,
            "ffn_layernorm": True,
            "embeddings": {"normalize": True},
            "decoder": {
                "query_norm": True,
                "key_norm": True,
                "attn_scaling": 1.0,
                "max_position_embeddings": 131072,
            },
        },
        _build_gemma4_decoder_patch(text),
        {},
    ),
}


def _gemma3_vision_keys(prefix):
    return {
        "encoder_layer_prefix": prefix + "encoder.layers.",
        "encoder.patch_conv.weight": prefix + "embeddings.patch_embedding.weight",
        "encoder.patch_conv.bias": prefix + "embeddings.patch_embedding.bias",
        "encoder.post_layernorm.weight": prefix + "post_layernorm.weight",
        "encoder.post_layernorm.bias": prefix + "post_layernorm.bias",
        "encoder.position_embeddings.weight": prefix + "embeddings.position_embedding.weight",
    }


def _resolve_gemma3_keys(mappings, keys):
    """Some Transformers exports omit the SigLIP vision_model wrapper."""
    patch = "encoder.patch_conv.weight"
    flat = _gemma3_vision_keys("vision_tower.")
    if mappings[patch] not in keys and flat[patch] in keys:
        return mappings | flat
    return mappings


MODEL_OVERRIDES["Gemma3ForConditionalGeneration"] = {
    "decoder_layer_prefix": "language_model.model.layers.",
    "tgt_emb.embeddings.weight": "language_model.model.embed_tokens.weight",
    "decoder.layer_norm.weight": "language_model.model.norm.weight",
    # decoder layer modules
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
    },
    **_gemma3_vision_keys("vision_tower.vision_model."),
    "resolve_keys": _resolve_gemma3_keys,
    # encoder layers modules
    "encoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".mlp.gate_up_proj.": ".mlp.fc1.",
        ".mlp.down_proj.": ".mlp.fc2.",
        ".input_layernorm.": ".layer_norm1.",
        ".post_attention_layernorm.": ".layer_norm2.",
    },
    "adapter.w_in.weight": ("multi_modal_projector.mm_input_projection_weight", ".t()"),
    "adapter.norm.weight": "multi_modal_projector.mm_soft_emb_norm.weight",
    "config_from_hf": lambda top, text, vis: {
        "head_dim": text.get("head_dim", 256),
        "heads_kv": text.get("num_key_value_heads", 4),
        "heads": text.get("num_attention_heads", 8),
        "share_decoder_embeddings": True,
        "embeddings": {"normalize": True},
        "adapter": "gemma3",
        "decoder": {
            "ffn_layernorm": True,
            "query_norm": True,
            "key_norm": True,
            "rope_config": {
                "rotary_theta": 1000000,
                "scaling_type": "gemma3",
                "rotary_theta_local": 10000,
                "interleave_local": 6,
                "tmax_index": 1,
                "rotary_interleave": False,
            },
            "max_position_embeddings": 131072,
        },
        "encoder": {
            "n_positions": (vis["image_size"] // vis["patch_size"]) ** 2,
            "mm_tokens_per_image": top["mm_tokens_per_image"],
            "image_token_id": top["image_token_index"],
            "ffn_layernorm": False,
            "attn_scaling": None,
            "mlp_activation_fn": "gelu-tanh",
            "position_encoding_type": PositionEncodingType.Learned,
            "layer_norm": "standard",
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "layernorm_pre": False,
            "layernorm_post": True,
            "patch_conv_bias": True,
        },
    },
}


# Gemma4 multimodal model (text + custom vision encoder + multimodal projector).
#
# Weight layout (Gemma4ForConditionalGeneration):
#   self.model = Gemma4Model(config)
#     ├── self.language_model = Gemma4TextModel  → model.language_model.*
#     ├── self.vision_tower   = Gemma4VisionModel → model.vision_tower.*
#     └── self.embed_vision   = Gemma4MultimodalEmbedder → model.embed_vision.*
#   self.lm_head  (tied to model.language_model.embed_tokens.weight)
#
# IMPORTANT: Gemma4 uses Gemma4ClippableLinear (wraps nn.Linear as self.linear)
# for ALL vision attention and MLP projections, adding ".linear." to every path.
# The text decoder uses standard nn.Linear, so BASE_KEY_MAP decoder suffixes apply.
def _gemma4_multimodal_config_from_hf(top, text, vis):
    """Config for Gemma4ForConditionalGeneration (text + vision encoder + adapter)."""
    _v_image_size = vis.get("image_size") if vis else None
    _v_patch_size = (vis.get("patch_size", 16) if vis else 16) or 16
    _v_pos_emb_size = vis.get("position_embedding_size", 0) if vis else 0
    if _v_image_size is not None and _v_patch_size > 0:
        n_positions = (_v_image_size // _v_patch_size) ** 2
    else:
        n_positions = _v_pos_emb_size
    effective_image_size = _v_image_size or (_v_patch_size * 128)

    cfg = {
        "head_dim": text.get("head_dim", 256),
        "heads_kv": text.get("num_key_value_heads", 4),
        "heads": text.get("num_attention_heads", 8),
        "share_decoder_embeddings": True,
        "embeddings": {"normalize": True},
        "adapter": "gemma4",
        "decoder": {
            "ffn_layernorm": True,
            "query_norm": True,
            "key_norm": True,
            "attn_scaling": 1.0,
            "max_position_embeddings": 131072,
        },
        "encoder": {
            "attn_scaling": 1.0,
            "mlp_activation_fn": "gated-gelu-tanh",
            "position_encoding_type": PositionEncodingType.Rotary,
            "rope_config": {
                "rotary_theta": vis.get("rope_parameters", {}).get("rope_theta", 100.0) if vis else 100.0,
                "rotary_interleave": False,
                "multidimensional_rope": True,
            },
            "layer_norm": "rms",
            "add_ffnbias": False,
            "add_final_linear_bias": False,
            "add_qkvbias": False,
            "query_norm": True,
            "key_norm": True,
            "layernorm_pre": False,
            "layernorm_post": False,
            "patch_conv_bias": False,
            "ffn_layernorm": True,
            "pooling_kernel_size": 3,
            "n_positions": n_positions,
            "image_size": effective_image_size,
            "mm_tokens_per_image": top.get("mm_tokens_per_image", 280),
            "image_token_id": top.get("image_token_id", 258880),
            "value_norm": True,
            "norm_eps": vis.get("rms_norm_eps", 1e-6) if vis else 1e-6,
            "position_embedding_size": _v_pos_emb_size or None,
            "standardize": vis.get("standardize", False) if vis else False,
        },
    }
    return recursive_update_dict(cfg, _build_gemma4_decoder_patch(text), {})


MODEL_OVERRIDES["Gemma4ForConditionalGeneration"] = {
    # --- decoder (Gemma4TextModel inside Gemma4Model.language_model) ---
    "decoder_layer_prefix": "model.language_model.layers.",
    "tgt_emb.embeddings.weight": "model.language_model.embed_tokens.weight",
    "decoder.layer_norm.weight": "model.language_model.norm.weight",
    "decoder.embed_tokens_per_layer.weight": "model.language_model.embed_tokens_per_layer.weight",
    "decoder.per_layer_model_projection.weight": "model.language_model.per_layer_model_projection.weight",
    "decoder.per_layer_projection_norm.weight": "model.language_model.per_layer_projection_norm.weight",
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
        ".layer_scalar": ".layer_scalar",
        ".per_layer_input_gate.": ".per_layer_input_gate.",
        ".per_layer_projection.": ".per_layer_projection.",
        ".post_per_layer_input_norm.": ".post_per_layer_input_norm.",
    },
    # IMPORTANT: Gemma4VisionPatchEmbedder.input_proj is nn.Linear(3*P*P, H), not Conv2d.
    # EOLE's patch_conv is Conv2d([H, 3, P, P]).  The Linear weight must be reshaped:
    #   [H, 3*P*P] → [H, 3, P, P]
    "encoder_layer_prefix": "model.vision_tower.encoder.layers.",
    "encoder.patch_conv.weight": (
        "model.vision_tower.patch_embedder.input_proj.weight",
        # HF input_proj.weight is (H, P_h*P_w*C) where the patch pixels are in
        # (P_h, P_w, C) order (channel-last per pixel).  EOLE's Conv2d kernel
        # expects (H, C, P_h, P_w) — channel-first.  We must reshape+permute, not
        # just view, to correctly re-order channels within each patch.
        ".reshape(w.shape[0], int(round((w.shape[1]/3)**0.5)), int(round((w.shape[1]/3)**0.5)), 3).permute(0, 3, 1, 2).contiguous()",  # noqaE501
    ),
    # Gemma4 vision uses a 2D learnable position embedding table [2, P, H] in
    # Gemma4VisionPatchEmbedder; mapped to encoder.position_embedding_table.
    "encoder.position_embedding_table": "model.vision_tower.patch_embedder.position_embedding_table",
    # Gemma4VisionModel optional output standardization buffers (standardize=True).
    "adapter.std_bias": "model.vision_tower.std_bias",
    "adapter.std_scale": "model.vision_tower.std_scale",
    "encoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.linear.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.linear.",
        ".self_attn.linear_values.": ".self_attn.v_proj.linear.",
        ".self_attn.final_linear.": ".self_attn.o_proj.linear.",
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".mlp.gate_up_proj.": ".mlp.gate_proj.linear.",
        ".mlp.down_proj.": ".mlp.down_proj.linear.",
        ".mlp.up_proj.": ".mlp.up_proj.linear.",
        ".input_layernorm.": ".input_layernorm.",
        ".post_attention_layernorm.": ".post_attention_layernorm.",
        ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
        ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
    },
    # --- multimodal adapter (Gemma4MultimodalEmbedder inside Gemma4Model.embed_vision) ---
    # embedding_projection is nn.Linear(multimodal_hidden, text_hidden), no transpose.
    "adapter.w_in.weight": "model.embed_vision.embedding_projection.weight",
    # adapter.norm.weight has no source: Gemma4MultimodalEmbedder uses
    # Gemma4RMSNorm(with_scale=False) for pre-projection norm — no learnable weight.
    "config_from_hf": _gemma4_multimodal_config_from_hf,
}

_T5GEMMA_LAYER = {
    **BASE_KEY_MAP["decoder"],
    ".input_layernorm.": ".pre_self_attn_layernorm.",
    ".post_attention_layernorm.": ".post_self_attn_layernorm.",
    ".pre_feedforward_layernorm.": ".pre_feedforward_layernorm.",
    ".post_feedforward_layernorm.": ".post_feedforward_layernorm.",
}

MODEL_OVERRIDES["T5GemmaForConditionalGeneration"] = {
    "encoder_layer_prefix": "model.encoder.layers.",
    "decoder_layer_prefix": "model.decoder.layers.",
    "src_emb.embeddings.weight": "model.encoder.embed_tokens.weight",
    "tgt_emb.embeddings.weight": "model.decoder.embed_tokens.weight",
    "encoder.layer_norm.weight": "model.encoder.norm.weight",
    "decoder.layer_norm.weight": "model.decoder.norm.weight",
    "generator.weight": "lm_head.out_proj.weight",
    "encoder": _T5GEMMA_LAYER,
    "decoder": {
        **_T5GEMMA_LAYER,
        ".precontext_layernorm.": ".pre_cross_attn_layernorm.",
        ".postcontext_layernorm.": ".post_cross_attn_layernorm.",
        ".context_attn.linear_query.": ".cross_attn.q_proj.",
        ".context_attn.linear_keys.": ".cross_attn.k_proj.",
        ".context_attn.linear_values.": ".cross_attn.v_proj.",
        ".context_attn.final_linear.": ".cross_attn.o_proj.",
    },
}

_T5GEMMA2_LAYER = {
    **_T5GEMMA_LAYER,
    ".self_attn.q_norm.": ".self_attn.q_norm.",
    ".self_attn.k_norm.": ".self_attn.k_norm.",
}


def _resolve_t5gemma2_keys(mappings, keys):
    # Transformers moved the text encoder under text_model after the original release.
    if "model.encoder.text_model.norm.weight" not in keys:
        return mappings
    return {
        name: value.replace("model.encoder.", "model.encoder.text_model.") if isinstance(value, str) else value
        for name, value in mappings.items()
    }


MODEL_OVERRIDES["T5Gemma2ForConditionalGeneration"] = {
    "resolve_keys": _resolve_t5gemma2_keys,
    "encoder_layer_prefix": "model.encoder.layers.",
    "decoder_layer_prefix": "model.decoder.layers.",
    "src_emb.embeddings.weight": "model.encoder.embed_tokens.weight",
    "tgt_emb.embeddings.weight": "model.encoder.embed_tokens.weight",
    "encoder.layer_norm.weight": "model.encoder.norm.weight",
    "decoder.layer_norm.weight": "model.decoder.norm.weight",
    "encoder": _T5GEMMA2_LAYER,
    "decoder": _T5GEMMA2_LAYER,
    "unsupported_weight_prefixes": {
        "model.encoder.vision_tower.": "vision tower",
        "model.encoder.multi_modal_projector.": "image projector",
        "model.encoder.embed_tokens.eoi_embedding": "image boundary embedding",
        "model.encoder.text_model.embed_tokens.eoi_embedding": "image boundary embedding",
    },
}

MODEL_OVERRIDES["M2M100ForConditionalGeneration"] = {
    "decoder_layer_prefix": "model.decoder.layers.",
    "src_emb.embeddings.weight": "model.encoder.embed_tokens.weight",
    "tgt_emb.embeddings.weight": "model.decoder.embed_tokens.weight",
    "decoder.layer_norm.weight": "model.decoder.layer_norm.weight",
    "decoder.layer_norm.bias": "model.decoder.layer_norm.bias",
    "decoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".precontext_layernorm.": ".encoder_attn_layer_norm.",
        ".context_attn.linear_query.": ".encoder_attn.q_proj.",
        ".context_attn.linear_keys.": ".encoder_attn.k_proj.",
        ".context_attn.linear_values.": ".encoder_attn.v_proj.",
        ".context_attn.final_linear.": ".encoder_attn.out_proj.",
        ".mlp.gate_up_proj.": ".fc1.",
        ".mlp.down_proj.": ".fc2.",
        ".input_layernorm.": ".self_attn_layer_norm.",
        ".post_attention_layernorm.": ".final_layer_norm.",
    },
    "encoder_layer_prefix": "model.encoder.layers.",
    "encoder.layer_norm.weight": "model.encoder.layer_norm.weight",
    "encoder.layer_norm.bias": "model.encoder.layer_norm.bias",
    "encoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".mlp.gate_up_proj.": ".fc1.",
        ".mlp.down_proj.": ".fc2.",
        ".input_layernorm.": ".self_attn_layer_norm.",
        ".post_attention_layernorm.": ".final_layer_norm.",
    },
    "config_from_hf": lambda top, text, vis: {
        "add_qkvbias": True,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
        "embeddings": {
            "position_encoding_type": "SinusoidalConcat",
            "position_shift": text.get("pad_token_id", 1) + 1,
            "n_positions": 1024,
        },
        "left_pad": False,
        "share_decoder_embeddings": True,
    },
}


def _whisper_config_from_hf(top, text, vis):
    """Config for WhisperForConditionalGeneration."""
    max_target_positions = text.get("max_target_positions", 448)
    return {
        # Core decoder fields (Whisper uses non-standard key names)
        "layers": text.get("decoder_layers", text.get("num_hidden_layers")),
        "hidden_size": text.get("d_model"),
        "heads": text.get("decoder_attention_heads"),
        "heads_kv": text.get("decoder_attention_heads"),
        "transformer_ff": text.get("decoder_ffn_dim"),
        # Embeddings
        "embeddings": {
            "position_encoding_type": "Learned",
            "n_positions": max_target_positions,
        },
        # Static properties
        "add_qkvbias": True,
        "add_key_bias": False,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
        "left_pad": False,
        "share_decoder_embeddings": True,
        "generator_bias": False,
        # Encoder config
        "encoder": {
            "layers": text.get("encoder_layers"),
            "hidden_size": text.get("d_model"),
            "heads": text.get("encoder_attention_heads"),
            "heads_kv": text.get("encoder_attention_heads"),
            "transformer_ff": text.get("encoder_ffn_dim"),
            "num_mel_bins": text.get("num_mel_bins", 80),
            "max_source_positions": text.get("max_source_positions", 1500),
            "layer_norm": "standard",
            "norm_eps": 1e-5,
            "mlp_activation_fn": "gelu",
            "add_qkvbias": True,
            "add_key_bias": False,
            "add_final_linear_bias": True,
            "add_ffnbias": True,
            "position_encoding_type": None,
        },
    }


MODEL_OVERRIDES["WhisperForConditionalGeneration"] = {
    "decoder_layer_prefix": "model.decoder.layers.",
    "encoder_layer_prefix": "model.encoder.layers.",
    "tgt_emb.embeddings.weight": "model.decoder.embed_tokens.weight",
    "tgt_emb.pe.weight": "model.decoder.embed_positions.weight",
    "decoder.layer_norm.weight": "model.decoder.layer_norm.weight",
    "decoder.layer_norm.bias": "model.decoder.layer_norm.bias",
    "encoder.layer_norm.weight": "model.encoder.layer_norm.weight",
    "encoder.layer_norm.bias": "model.encoder.layer_norm.bias",
    "encoder.conv1.weight": "model.encoder.conv1.weight",
    "encoder.conv1.bias": "model.encoder.conv1.bias",
    "encoder.conv2.weight": "model.encoder.conv2.weight",
    "encoder.conv2.bias": "model.encoder.conv2.bias",
    "encoder.embed_positions.weight": "model.encoder.embed_positions.weight",
    "generator.weight": "proj_out.weight",
    "decoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".precontext_layernorm.": ".encoder_attn_layer_norm.",
        ".context_attn.linear_query.": ".encoder_attn.q_proj.",
        ".context_attn.linear_keys.": ".encoder_attn.k_proj.",
        ".context_attn.linear_values.": ".encoder_attn.v_proj.",
        ".context_attn.final_linear.": ".encoder_attn.out_proj.",
        ".mlp.gate_up_proj.": ".fc1.",
        ".mlp.down_proj.": ".fc2.",
        ".input_layernorm.": ".self_attn_layer_norm.",
        ".post_attention_layernorm.": ".final_layer_norm.",
    },
    "encoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".mlp.gate_up_proj.": ".fc1.",
        ".mlp.down_proj.": ".fc2.",
        ".input_layernorm.": ".self_attn_layer_norm.",
        ".post_attention_layernorm.": ".final_layer_norm.",
    },
    "config_from_hf": _whisper_config_from_hf,
}


def _wav2vec2_config_from_hf(top, text, vis):
    if (
        top.get("feat_extract_norm", "group") != "group"
        or top.get("do_stable_layer_norm")
        or top.get("add_adapter")
        or top.get("conv_bias")
        or top.get("feat_extract_activation", "gelu") != "gelu"
        or top.get("hidden_act", "gelu") != "gelu"
    ):
        raise ValueError("Expected Wav2Vec2 Base with group norm, bias-free features, GELU and no adapters.")
    return {
        "ctc_vocab_size": top["vocab_size"],
        "left_pad": False,
        "add_qkvbias": True,
        "add_final_linear_bias": True,
        "add_ffnbias": True,
        "embeddings": {"position_encoding_type": None},
        "encoder": {
            "hidden_size": top["hidden_size"],
            "layers": top["num_hidden_layers"],
            "heads": top["num_attention_heads"],
            "conv_dim": top["conv_dim"],
            "conv_kernel": top["conv_kernel"],
            "conv_stride": top["conv_stride"],
            "pos_kernel": top["num_conv_pos_embeddings"],
            "pos_groups": top["num_conv_pos_embedding_groups"],
        },
    }


def _wav2vec2_processor_from_hf(model_config, processor):
    if processor.get("feature_size", 1) != 1:
        raise ValueError("Wav2Vec2 requires mono waveforms.")
    return {
        "encoder": {
            **model_config["encoder"],
            "sample_rate": processor["sampling_rate"],
            "normalize": processor.get("do_normalize", True),
        }
    }


def _wav2vec2_keys(mappings, keys):
    prefix = "wav2vec2.encoder.pos_conv_embed.conv."
    resolved = dict(mappings)
    for i, suffix in enumerate(("weight_g", "weight_v")):
        name = f"parametrizations.weight.original{i}"
        source = prefix + suffix if prefix + suffix in keys else prefix + name
        if source not in keys:
            raise ValueError(f"Missing Wav2Vec2 positional convolution tensor: {source}")
        resolved["encoder.position." + name] = source
    return resolved


def _wav2vec2_weights(model_config):
    for i in range(len(model_config["encoder"]["conv_dim"])):
        yield f"encoder.convolutions.{i}.weight", f"wav2vec2.feature_extractor.conv_layers.{i}.conv.weight"
    yield "encoder.position.bias", "wav2vec2.encoder.pos_conv_embed.conv.bias"
    for target, source in (
        ("encoder.feature_norm", "wav2vec2.feature_extractor.conv_layers.0.layer_norm"),
        ("encoder.projection_norm", "wav2vec2.feature_projection.layer_norm"),
        ("encoder.projection", "wav2vec2.feature_projection.projection"),
        ("encoder.layer_norm", "wav2vec2.encoder.layer_norm"),
        ("ctc_head", "lm_head"),
    ):
        for param in ("weight", "bias"):
            yield f"{target}.{param}", f"{source}.{param}"


MODEL_OVERRIDES["Wav2Vec2ForCTC"] = {
    "decoder_layer_prefix": None,
    "generator.weight": None,
    "encoder_layer_prefix": "wav2vec2.encoder.layers.",
    "encoder": {
        ".self_attn.linear_query.": ".attention.q_proj.",
        ".self_attn.linear_keys.": ".attention.k_proj.",
        ".self_attn.linear_values.": ".attention.v_proj.",
        ".self_attn.final_linear.": ".attention.out_proj.",
        ".attention_layer_norm.": ".layer_norm.",
        ".output_layer_norm.": ".final_layer_norm.",
        ".mlp.gate_up_proj.": ".feed_forward.intermediate_dense.",
        ".mlp.down_proj.": ".feed_forward.output_dense.",
    },
    "unsupported_weight_prefixes": {"wav2vec2.masked_spec_embed": "training-only SpecAugment mask"},
    "resolve_keys": _wav2vec2_keys,
    "config_from_hf": _wav2vec2_config_from_hf,
    "processor_from_hf": _wav2vec2_processor_from_hf,
    "extra_weights": _wav2vec2_weights,
    "generation_from_hf": lambda settings: {"beam_size": 1, "data_type": "audio"},
}


def _cohere_asr_v2_config_from_hf(top, text, vis):
    def transformer(config):
        heads = config["num_attention_heads"]
        head_dim = config.get("head_dim", config["hidden_size"] // heads)
        return {
            "layers": config["num_hidden_layers"],
            "hidden_size": config["hidden_size"],
            "heads": heads,
            "heads_kv": config.get("num_key_value_heads", heads),
            "head_dim": head_dim,
            "transformer_ff": config["intermediate_size"],
            "norm_eps": config["rms_norm_eps"],
            "query_norm": True,
            "key_norm": True,
            "add_qkvbias": config["attention_bias"],
            "add_ffnbias": config["mlp_bias"],
            "rope_config": {
                "rotary_dim": head_dim,
                "rotary_theta": config["rope_parameters"]["rope_theta"],
                "rotary_interleave": False,
            },
        }

    enc, dec = top["encoder_config"], top["decoder_config"]
    head = top.get("alignment_head_config")
    if head and head.get("hidden_act", "gelu") != "gelu":
        raise ValueError("Only GELU word boundary blocks are supported.")
    return {
        **transformer(dec),
        "alignment_head": {k: v for k, v in head.items() if k not in ("model_type", "hidden_act")} if head else None,
        "left_pad": False,
        "max_position_embeddings": dec["max_position_embeddings"],
        "decoder": {"cross_attn_heads_kv": dec["num_attention_heads"], "with_cross_attn": True},
        "encoder": {
            **transformer(enc),
            "position_encoding_type": PositionEncodingType.Rotary,
            "add_final_linear_bias": enc["attention_output_bias"],
            "subsampling_channels": enc["subsampling_conv_channels"],
            "num_mel_bins": enc["num_mel_bins"],
            "subsampling_factor": enc["subsampling_factor"],
            "conv_kernel_size": enc["conv_kernel_size"],
            "convolution_bias": enc["convolution_bias"],
            "feed_forward_residual_scale": enc["feed_forward_residual_scale"],
        },
    }


def _cohere_asr_v2_processor_from_hf(model_config, processor):
    encoder = model_config["encoder"]
    features = processor["feature_extractor"]
    if processor["subsampling_factor"] != encoder["subsampling_factor"]:
        raise ValueError("Processor and encoder subsampling factors do not match.")
    if features["feature_size"] != encoder["num_mel_bins"]:
        raise ValueError("Processor and encoder mel bin counts do not match.")

    chunking = {}
    if "overlap_chunk_second" in features:
        chunking["search_window_seconds"] = features["overlap_chunk_second"]
    if "min_energy_window_samples" in features:
        chunking["energy_window_samples"] = features["min_energy_window_samples"]
    language = processor["prompt_slots"]["language"]
    head = model_config.get("alignment_head")
    if head:
        fields = ("word_boundary_window_frames", "word_boundary_penalty", "word_boundary_min_duration_frames")
        head = {**head, **{key: processor[key] for key in fields}}
        if "word_start_token" in processor:
            head["word_start_token"] = processor["word_start_token"]
    return {
        "alignment_head": head,
        "audio_features": {
            "sample_rate": features["sampling_rate"],
            "chunk_length": features["max_audio_clip_s"],
            "chunking": chunking,
            **{key: features[key] for key in ("n_fft", "win_length", "hop_length", "preemphasis", "dither")},
        },
        "decoder_prompt": processor["prompt_template"],
        "languages": language["values"],
        "auto_language_token": language["auto"],
    }


def _cohere_asr_v2_generation_from_hf(settings):
    if "max_length" in settings:
        settings["max_length"] -= 1  # EOLE excludes the decoder start token.
    return {**settings, "beam_size": 1, "data_type": "audio"}


def _cohere_alignment_weights(model_config):
    head = model_config.get("alignment_head")
    if not head:
        return
    layer = head["word_timestamp_layer"]
    yield "alignment_head.boundary.subframe_embeddings", "aux_ctc.boundary_head.sub"
    for param in ("weight", "bias"):
        yield f"alignment_head.ctc.{param}", f"aux_ctc.heads.{layer}.net.1.{param}"
        for name in ("enc_proj", "mel_proj", "out"):
            source = f"aux_ctc.boundary_head.{name}.{param}"
            if name == "enc_proj" and param == "weight":
                source = (source, ".unsqueeze(-1)")
            yield f"alignment_head.boundary.{name}.{param}", source
        for i in range(len(head["word_boundary_dilations"])):
            for name in ("norm", "conv", "pw"):
                key = f"blocks.{i}.{name}.{param}"
                yield f"alignment_head.boundary.{key}", f"aux_ctc.boundary_head.{key}"


_COHERE_DECODER = "transf_decoder._decoder."
MODEL_OVERRIDES["CohereAsrV2ForConditionalGeneration"] = {
    "decoder_layer_prefix": _COHERE_DECODER + "layers.",
    "encoder_layer_prefix": "encoder.layers.",
    "tgt_emb.embeddings.weight": _COHERE_DECODER + "embedding.token_embedding.weight",
    "decoder.layer_norm.weight": _COHERE_DECODER + "final_norm.weight",
    "encoder_projection.weight": _COHERE_DECODER + "encoder_bridge.weight",
    "encoder.layer_norm.weight": "encoder.final_norm.weight",
    **{
        f"encoder.subsampler.layers.{i}.{param}": f"encoder.pre_encode.conv.{i}.{param}"
        for i in (0, 2, 3, 5, 6)
        for param in ("weight", "bias")
    },
    **{f"encoder.subsampler.linear.{p}": f"encoder.pre_encode.out.{p}" for p in ("weight", "bias")},
    "encoder": {
        **{f".norm_{norm}.": f".norm_{norm}." for norm in ("feed_forward1", "feed_forward2", "conv", "self_att")},
        **{
            f".feed_forward{i}.{target}.": f".feed_forward{i}.{source}."
            for i in (1, 2)
            for target, source in (("gate_up_proj", "gate_proj"), ("up_proj", "up_proj"), ("down_proj", "down_proj"))
        },
        ".self_attn.linear_query.": ".self_attn.linear_q.",
        ".self_attn.linear_keys.": ".self_attn.linear_k.",
        ".self_attn.linear_values.": ".self_attn.linear_v.",
        ".self_attn.final_linear.": ".self_attn.linear_out.",
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        **{
            f".conv.{name}.": f".conv.{name}."
            for name in ("pointwise_conv1", "depthwise_conv", "batch_norm", "pointwise_conv2")
        },
        **{
            f".conv.batch_norm.{p}": f".conv.batch_norm.{p}"
            for p in ("running_mean", "running_var", "num_batches_tracked")
        },
    },
    "decoder": {
        **{
            f".{target_attn}.{target}.": f".{source_attn}.{source}."
            for target_attn, source_attn in (("self_attn", "self_attention"), ("context_attn", "cross_attention"))
            for target, source in (
                ("linear_query", "q_proj"),
                ("linear_keys", "k_proj"),
                ("linear_values", "v_proj"),
                ("final_linear", "o_proj"),
                ("q_norm", "q_norm"),
                ("k_norm", "k_norm"),
            )
        },
        ".input_layernorm.": ".self_norm.",
        ".precontext_layernorm.": ".cross_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
        ".mlp.gate_up_proj.": ".ffn.gate_proj.",
        ".mlp.up_proj.": ".ffn.up_proj.",
        ".mlp.down_proj.": ".ffn.down_proj.",
    },
    "unsupported_weight_prefixes": {"preprocessor.featurizer.": "precomputed feature buffers"},
    "config_from_hf": _cohere_asr_v2_config_from_hf,
    "processor_from_hf": _cohere_asr_v2_processor_from_hf,
    "extra_weights": _cohere_alignment_weights,
    "generation_from_hf": _cohere_asr_v2_generation_from_hf,
}


def _deepseek_ocr_config_from_hf(top, text, vis):
    """Config for DeepseekOCRForCausalLM."""
    clip_cfg = (vis or {}).get("width", {}).get("clip-l-14-224", {})
    img_size = clip_cfg.get("image_size", 224)
    patch_size = clip_cfg.get("patch_size", 14)
    heads = clip_cfg.get("heads", None)
    n_pos = (img_size // patch_size) ** 2 + 1
    return {
        "adapter": "deepseekocr",
        "adapter_bias": True,
        "decoder": {
            "layer_norm": "rms",
            "norm_eps": 1e-6,
        },
        "encoder": {
            # The generic vision fallback derives zero from DeepSeek's nested CLIP config.
            # Derive the head width from the resolved encoder hidden size and head count.
            "head_dim": None,
            "mlp_activation_fn": "quick_gelu",
            "layer_norm": "standard",
            "norm_eps": 1e-5,
            "position_encoding_type": PositionEncodingType.Learned,
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "num_channels": 3,
            "image_token_id": 128815,
            "layernorm_pre": True,
            "encoder_sam": True,
            "use_class_embedding": True,
            "n_positions": n_pos,
            "patch_size": patch_size,
            "heads": heads,
            "heads_kv": heads,
        },
    }


MODEL_OVERRIDES["DeepseekOCRForCausalLM"] = {
    "decoder": {
        ".mlp.gate.": ".mlp.gate.",
        **{
            f".mlp.experts.{i}.{k}": f".mlp.experts.{i}.{v}"
            for i in range(64)
            for k, v in {"gate_up_proj.": "gate_proj.", "down_proj.": "down_proj.", "up_proj.": "up_proj."}.items()
        },
        **{
            f".mlp.shared_experts.{k}": f".mlp.shared_experts.{v}"
            for k, v in {"gate_up_proj.": "gate_proj.", "down_proj.": "down_proj.", "up_proj.": "up_proj."}.items()
        },
    },
    "encoder.patch_conv.weight": "model.vision_model.embeddings.patch_embedding.weight",
    "encoder.position_embeddings.weight": "model.vision_model.embeddings.position_embedding.weight",
    "encoder.class_embedding.weight": "model.vision_model.embeddings.class_embedding",
    "encoder.ln_pre.weight": "model.vision_model.pre_layrnorm.weight",
    "encoder.ln_pre.bias": "model.vision_model.pre_layrnorm.bias",
    # vision_tower
    "encoder_layer_prefix": "model.vision_model.transformer.layers.",
    "encoder": {
        "layers": 24,
        ".self_attn.linear_query.weight": (".self_attn.qkv_proj.weight", "[:hidden_size, :]"),
        ".self_attn.linear_keys.weight": (".self_attn.qkv_proj.weight", "[hidden_size:2*hidden_size, :]"),
        ".self_attn.linear_values.weight": (".self_attn.qkv_proj.weight", "[-hidden_size:, :]"),
        ".self_attn.linear_query.bias": (".self_attn.qkv_proj.bias", "[:hidden_size]"),
        ".self_attn.linear_keys.bias": (".self_attn.qkv_proj.bias", "[hidden_size:2*hidden_size]"),
        ".self_attn.linear_values.bias": (".self_attn.qkv_proj.bias", "[-hidden_size:]"),
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".mlp.gate_up_proj.": ".mlp.fc1.",
        ".mlp.down_proj.": ".mlp.fc2.",
        ".input_layernorm.": ".layer_norm1.",
        ".post_attention_layernorm.": ".layer_norm2.",
    },
    # vision_adapter
    "adapter.w_in.weight": "model.projector.layers.weight",
    "adapter.w_in.bias": "model.projector.layers.bias",
    # Misc deepseek ocr
    "image_newline": "model.image_newline",
    "view_separator": "model.view_seperator",
    # sam_model
    "encoder.sam.patch_embed.proj.weight": "model.sam_model.patch_embed.proj.weight",
    "encoder.sam.patch_embed.proj.bias": "model.sam_model.patch_embed.proj.bias",
    "encoder.sam.pos_embed": "model.sam_model.pos_embed",
    "encoder.sam.neck.0.weight": "model.sam_model.neck.0.weight",
    "encoder.sam.neck.1.weight": "model.sam_model.neck.1.weight",
    "encoder.sam.neck.1.bias": "model.sam_model.neck.1.bias",
    "encoder.sam.neck.2.weight": "model.sam_model.neck.2.weight",
    "encoder.sam.neck.3.weight": "model.sam_model.neck.3.weight",
    "encoder.sam.neck.3.bias": "model.sam_model.neck.3.bias",
    "encoder.sam.net_2.weight": "model.sam_model.net_2.weight",
    "encoder.sam.net_3.weight": "model.sam_model.net_3.weight",
    "encoder_sam_layer_prefix": "model.sam_model.blocks.",
    "encoder.sam": {
        "layers": 12,
        ".attn.proj.": ".attn.proj.",
        ".attn.qkv.": ".attn.qkv.",
        ".attn.rel_pos_h": ".attn.rel_pos_h",
        ".attn.rel_pos_w": ".attn.rel_pos_w",
        ".mlp.lin1.": ".mlp.lin1.",
        ".mlp.lin2.": ".mlp.lin2.",
        ".norm1.": ".norm1.",
        ".norm2.": ".norm2.",
    },
    "config_from_hf": _deepseek_ocr_config_from_hf,
}

MODEL_OVERRIDES["HunYuanVLForConditionalGeneration"] = {
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.query_layernorm.",
        ".self_attn.k_norm.": ".self_attn.key_layernorm.",
    },
    "encoder_layer_prefix": "vit.layers.",
    "encoder.patch_conv.weight": "vit.embeddings.patch_embedding.weight",
    "encoder.patch_conv.bias": "vit.embeddings.patch_embedding.bias",
    "encoder.position_embeddings.weight": "vit.embeddings.position_embedding.weight",
    # encoder layers modules
    "encoder": {
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.o_proj.",
        ".mlp.gate_up_proj.": ".mlp.dense_h_to_4h.",
        ".mlp.down_proj.": ".mlp.dense_4h_to_h.",
        ".input_layernorm.": ".input_layernorm.",
        ".post_attention_layernorm.": ".post_attention_layernorm.",
    },
    "adapter.proj.0.weight": "vit.perceive.proj.0.weight",
    "adapter.proj.2.weight": "vit.perceive.proj.2.weight",
    "adapter.mlp.weight": "vit.perceive.mlp.weight",
    "adapter.proj.0.bias": "vit.perceive.proj.0.bias",
    "adapter.proj.2.bias": "vit.perceive.proj.2.bias",
    "adapter.mlp.bias": "vit.perceive.mlp.bias",
    "adapter.after_rms.weight": "vit.perceive.after_rms.weight",
    "adapter.before_rms.weight": "vit.perceive.before_rms.weight",
    "adapter.image_begin": "vit.perceive.image_begin",
    "adapter.image_end": "vit.perceive.image_end",
    "adapter.image_newline": "vit.perceive.image_newline",
    "adapter.image_sep": "vit.perceive.image_sep",
    "config_from_hf": lambda top, text, vis: {
        "spatial_merge_size": (vis or {}).get("spatial_merge_size", None),
        "adapter": "hunyuanocr",
        "decoder": {
            "query_norm": True,
            "key_norm": True,
            "qk_norm_post_rope": True,
        },
        "encoder": {
            "position_encoding_type": PositionEncodingType.Learned,
            "interpolate_mode": "bilinear",
            "n_positions": 16384,
            "layer_norm": "standard",
            "layernorm_pre": False,
            "mlp_activation_fn": "gelu",
            "add_ffnbias": True,
            "add_qkvbias": True,
            "patch_conv_bias": True,
            "image_token_id": 120120,
            "image_token_id_list": [120120, 120118, 120119],
        },
    },
}


# Shared helper: vision encoder patch for the Qwen3VL / Qwen3.5VL family.
# Used by Qwen3VLForConditionalGeneration, Qwen3_5ForConditionalGeneration, and
# Qwen3_5MoeForConditionalGeneration.
def _qwen3vl_encoder_patch(top, vis):
    """Shared vision encoder patch for the Qwen3VL/Qwen3.5VL family."""
    vis = vis or {}
    num_pos_embed = vis.get("num_position_embeddings", 0)
    patch_size = vis.get("patch_size", 16)
    num_heads = vis.get("num_heads", 16)
    img_size = int(num_pos_embed**0.5) * patch_size if num_pos_embed else 0
    return {
        "spatial_merge_size": vis.get("spatial_merge_size", 2),
        "encoder": {
            "heads": num_heads,
            "heads_kv": num_heads,
            "head_dim": vis.get("hidden_size", 0) // num_heads if num_heads else 0,
            "layers": vis.get("depth", vis.get("num_hidden_layers", 27)),
            "image_size": img_size,
            "num_position_embeddings": num_pos_embed,
            "position_encoding_type": PositionEncodingType.Rotary,
            "rope_config": {
                "rotary_interleave": False,
                "rotary_theta": 10000,
            },
            "num_channels": vis.get("in_channels", 3),
            "image_token_id": top.get("image_token_id", 151655),
        },
    }


# Shared helper: hybrid decoder fields (layer_types + GatedDeltaNet hyper-params)
# for the Qwen3.5 text/VL/MoE family.
def _qwen35_decoder_fields(text):
    """Hybrid decoder fields (layer_types + GatedDeltaNet hyper-params) for Qwen3.5."""
    decoder = {}
    layer_types = text.get("layer_types")
    if layer_types is not None:
        decoder["layer_types"] = layer_types
    for key in [
        "linear_conv_kernel_dim",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
    ]:
        val = text.get(key)
        if val is not None:
            decoder[key] = val
    return decoder


def _qwen35_vl_config_from_hf(top, text, vis):
    """Config for Qwen3_5ForConditionalGeneration (Qwen3.8-27B dense hybrid VLM)."""
    num_mtp_heads = text.get(
        "mtp_num_hidden_layers",
        top.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers", top.get("num_nextn_predict_layers", 0))),
    )
    decoder = {"query_norm": True, "key_norm": True, "q_gating": True}
    decoder.update(_qwen35_decoder_fields(text))
    if num_mtp_heads:
        decoder["num_mtp_heads"] = num_mtp_heads
        decoder["mtp_lambda"] = 0.1
        decoder["mtp_emb_norm"] = True
    cfg = {
        "adapter": "qwen3_5vl",
        "decoder": decoder,
        "encoder": {
            "layer_norm": "standard",
            "mlp_activation_fn": "gelu-tanh",
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "layernorm_pre": False,
            "layernorm_post": False,
            "temporal_patch_size": 2,
            "patch_conv_bias": True,
        },
    }
    return recursive_update_dict(cfg, _qwen3vl_encoder_patch(top, vis), {})


# MTP head key map for Qwen3_5ForConditionalGeneration (Qwen3.8-27B dense hybrid).
# The MTP layer (model.language_model.layers.{N+k}) uses the same enorm+hnorm+eh_proj
# fusion as DeepSeek-V3 / Qwen3MoE, but the transformer layer inside is a dense
# Qwen3.5-style layer (GQA + QK-norm + standard gate_proj/up_proj/down_proj FFN).
_QWEN35_DENSE_MTP_KEYS = {
    ".enorm.": ".hnorm.",
    ".proj.": (".eh_proj.", "[:, :hidden_size]"),
    ".layer.self_attn.linear_query.": ".self_attn.q_proj.",
    ".layer.self_attn.linear_keys.": ".self_attn.k_proj.",
    ".layer.self_attn.linear_values.": ".self_attn.v_proj.",
    ".layer.self_attn.final_linear.": ".self_attn.o_proj.",
    ".layer.self_attn.q_norm.": ".self_attn.q_norm.",
    ".layer.self_attn.k_norm.": ".self_attn.k_norm.",
    ".layer.mlp.gate_up_proj.": ".mlp.gate_proj.",
    ".layer.mlp.up_proj.": ".mlp.up_proj.",
    ".layer.mlp.down_proj.": ".mlp.down_proj.",
    ".layer.input_layernorm.": ".input_layernorm.",
    ".layer.post_attention_layernorm.": ".post_attention_layernorm.",
}

MODEL_OVERRIDES["Qwen3_5ForConditionalGeneration"] = {
    "decoder_layer_prefix": "model.language_model.layers.",
    "tgt_emb.embeddings.weight": "model.language_model.embed_tokens.weight",
    "decoder.layer_norm.weight": "model.language_model.norm.weight",
    "generator.weight": "lm_head.weight",
    # Newer Qwen3.5 exports keep their MTP head in
    # model_extra_tensors.safetensors rather than appending it to decoder layers.
    "mtp_heads.0.proj.weight": "mtp.fc.weight",
    "mtp_heads.0.enorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "mtp_heads.0.emb_norm.weight": "mtp.pre_fc_norm_embedding.weight",
    "mtp_heads.0.norm.weight": "mtp.norm.weight",
    # Vision encoder (same structure as Qwen3VL)
    "encoder_layer_prefix": "model.visual.blocks.",
    "encoder.patch_conv.weight": "model.visual.patch_embed.proj.weight",
    "encoder.patch_conv.bias": "model.visual.patch_embed.proj.bias",
    "encoder.pos_embed.weight": "model.visual.pos_embed.weight",
    "encoder": {
        # Fused QKV → split into Q / K / V
        ".self_attn.linear_query.weight": (".attn.qkv.weight", "[:hidden_size, :]"),
        ".self_attn.linear_keys.weight": (".attn.qkv.weight", "[hidden_size:2*hidden_size, :]"),
        ".self_attn.linear_values.weight": (".attn.qkv.weight", "[-hidden_size:, :]"),
        ".self_attn.linear_query.bias": (".attn.qkv.bias", "[:hidden_size]"),
        ".self_attn.linear_keys.bias": (".attn.qkv.bias", "[hidden_size:2*hidden_size]"),
        ".self_attn.linear_values.bias": (".attn.qkv.bias", "[-hidden_size:]"),
        ".self_attn.final_linear.weight": ".attn.proj.weight",
        ".self_attn.final_linear.bias": ".attn.proj.bias",
        # Vision MLP: linear_fc1 → gate_up_proj, linear_fc2 → down_proj
        ".mlp.gate_up_proj.": ".mlp.linear_fc1.",
        ".mlp.down_proj.": ".mlp.linear_fc2.",
        # Layer norms
        ".input_layernorm.": ".norm1.",
        ".post_attention_layernorm.": ".norm2.",
    },
    # Vision merger (adapter)
    "adapter.norm.weight": "model.visual.merger.norm.weight",
    "adapter.norm.bias": "model.visual.merger.norm.bias",
    "adapter.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
    "adapter.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
    "adapter.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
    "adapter.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
    # Decoder layers (Qwen3.5 hybrid text model — same as Qwen3_5TextForCausalLM)
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".linear_attn.in_proj_qkv.": ".linear_attn.in_proj_qkv.",
        ".linear_attn.in_proj_z.": ".linear_attn.in_proj_z.",
        ".linear_attn.in_proj_b.": ".linear_attn.in_proj_b.",
        ".linear_attn.in_proj_a.": ".linear_attn.in_proj_a.",
        ".linear_attn.conv1d.": ".linear_attn.conv1d.",
        ".linear_attn.dt_bias": ".linear_attn.dt_bias",
        ".linear_attn.A_log": ".linear_attn.A_log",
        ".linear_attn.norm.": ".linear_attn.norm.",
        ".linear_attn.out_proj.": ".linear_attn.out_proj.",
    },
    "mtp": _QWEN35_DENSE_MTP_KEYS,
    # MTP layers live at model.language_model.layers.{num_hidden_layers + k}
    "mtp_layer_prefix": "model.language_model.layers.",
    "mtp_layer_start": None,
    "config_from_hf": _qwen35_vl_config_from_hf,
}


def _qwen35_moe_vl_config_from_hf(top, text, vis):
    """Config for Qwen3_5MoeForConditionalGeneration."""
    num_mtp_heads = text.get(
        "mtp_num_hidden_layers",
        top.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers", top.get("num_nextn_predict_layers", 0))),
    )
    decoder = {
        "query_norm": True,
        "key_norm": True,
        "q_gating": True,
        "shared_expert_gate": True,
        "moe_renormalize": True,
    }
    decoder.update(_qwen35_decoder_fields(text))
    if num_mtp_heads:
        decoder["num_mtp_heads"] = num_mtp_heads
        decoder["mtp_lambda"] = 0.1
    cfg = {
        "adapter": "qwen3_5vl",
        "decoder": decoder,
        "encoder": {
            "layer_norm": "standard",
            "mlp_activation_fn": "gelu-tanh",
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "layernorm_pre": False,
            "layernorm_post": False,
            "temporal_patch_size": 2,
            "patch_conv_bias": True,
        },
    }
    # Qwen3.5 MoE: use shared_expert_intermediate_size as shared expert FF size
    if text.get("shared_expert_intermediate_size"):
        moe_ff = text.get("moe_intermediate_size")
        cfg["moe_transformer_ff"] = moe_ff
        cfg["decoder"]["moe_transformer_ff"] = moe_ff
    return recursive_update_dict(cfg, _qwen3vl_encoder_patch(top, vis), {})


# Qwen3.5 MoE MTP head key map.
# The MTP layer (model.layers.{N+k}) contains the same enorm+hnorm+eh_proj fusion
# as DeepSeek-V3, then a full Qwen3.5-MoE-style decoder layer (GQA + QK-norm + MoE).
# Expert weights in Qwen3.5 MoE are stored as stacked tensors:
#   mlp.experts.gate_up_proj  shape [num_experts, 2*moe_ff, hidden]
#   mlp.experts.down_proj     shape [num_experts, hidden, moe_ff]
# Note: Qwen3.8-2.4T-A95B has 512 experts; we generate entries for up to 512.
_QWEN35MOE_MTP_KEYS = {
    ".enorm.": ".hnorm.",
    ".proj.": (".eh_proj.", "[:, :hidden_size]"),
    ".layer.self_attn.linear_query.": ".self_attn.q_proj.",
    ".layer.self_attn.linear_keys.": ".self_attn.k_proj.",
    ".layer.self_attn.linear_values.": ".self_attn.v_proj.",
    ".layer.self_attn.final_linear.": ".self_attn.o_proj.",
    ".layer.self_attn.q_norm.": ".self_attn.q_norm.",
    ".layer.self_attn.k_norm.": ".self_attn.k_norm.",
    ".layer.mlp.gate.weight": ".mlp.gate.weight",
    # Stacked expert tensors (same slicing as Qwen3_5MoeForConditionalGeneration decoder)
    **{
        f".layer.mlp.experts.{j}.gate_up_proj.weight": (
            ".mlp.experts.gate_up_proj",
            f"[{j}, :moe_transformer_ff, :]",
        )
        for j in range(512)
    },
    **{
        f".layer.mlp.experts.{j}.up_proj.weight": (
            ".mlp.experts.gate_up_proj",
            f"[{j}, moe_transformer_ff:, :]",
        )
        for j in range(512)
    },
    **{f".layer.mlp.experts.{j}.down_proj.weight": (".mlp.experts.down_proj", f"[{j}]") for j in range(512)},
    # Per-expert fallback (AutoRound / quantised checkpoints stored separately)
    **{f".layer.mlp.experts.{j}.gate_up_proj.": f".mlp.experts.{j}.gate_proj." for j in range(512)},
    **{f".layer.mlp.experts.{j}.up_proj.": f".mlp.experts.{j}.up_proj." for j in range(512)},
    **{f".layer.mlp.experts.{j}.down_proj.": f".mlp.experts.{j}.down_proj." for j in range(512)},
    ".layer.mlp.shared_experts.gate_up_proj.": ".mlp.shared_expert.gate_proj.",
    ".layer.mlp.shared_experts.up_proj.": ".mlp.shared_expert.up_proj.",
    ".layer.mlp.shared_experts.down_proj.": ".mlp.shared_expert.down_proj.",
    ".layer.mlp.shared_expert_gate.weight": ".mlp.shared_expert_gate.weight",
    ".layer.input_layernorm.": ".input_layernorm.",
    ".layer.post_attention_layernorm.": ".post_attention_layernorm.",
}


MODEL_OVERRIDES["Qwen3_5MoeForConditionalGeneration"] = {
    "decoder_layer_prefix": "model.language_model.layers.",
    "tgt_emb.embeddings.weight": "model.language_model.embed_tokens.weight",
    "decoder.layer_norm.weight": "model.language_model.norm.weight",
    "generator.weight": "lm_head.weight",
    # Vision encoder (identical to Qwen3.5 VL)
    "encoder_layer_prefix": "model.visual.blocks.",
    "encoder.patch_conv.weight": "model.visual.patch_embed.proj.weight",
    "encoder.patch_conv.bias": "model.visual.patch_embed.proj.bias",
    "encoder.pos_embed.weight": "model.visual.pos_embed.weight",
    "encoder": {
        ".self_attn.linear_query.weight": (".attn.qkv.weight", "[:hidden_size, :]"),
        ".self_attn.linear_keys.weight": (".attn.qkv.weight", "[hidden_size:2*hidden_size, :]"),
        ".self_attn.linear_values.weight": (".attn.qkv.weight", "[-hidden_size:, :]"),
        ".self_attn.linear_query.bias": (".attn.qkv.bias", "[:hidden_size]"),
        ".self_attn.linear_keys.bias": (".attn.qkv.bias", "[hidden_size:2*hidden_size]"),
        ".self_attn.linear_values.bias": (".attn.qkv.bias", "[-hidden_size:]"),
        ".self_attn.final_linear.weight": ".attn.proj.weight",
        ".self_attn.final_linear.bias": ".attn.proj.bias",
        ".mlp.gate_up_proj.": ".mlp.linear_fc1.",
        ".mlp.down_proj.": ".mlp.linear_fc2.",
        ".input_layernorm.": ".norm1.",
        ".post_attention_layernorm.": ".norm2.",
    },
    "adapter.norm.weight": "model.visual.merger.norm.weight",
    "adapter.norm.bias": "model.visual.merger.norm.bias",
    "adapter.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
    "adapter.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
    "adapter.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
    "adapter.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
    # MoE decoder layers
    "decoder": {
        ".self_attn.q_norm.": ".self_attn.q_norm.",
        ".self_attn.k_norm.": ".self_attn.k_norm.",
        ".linear_attn.in_proj_qkv.": ".linear_attn.in_proj_qkv.",
        ".linear_attn.in_proj_z.": ".linear_attn.in_proj_z.",
        ".linear_attn.in_proj_b.": ".linear_attn.in_proj_b.",
        ".linear_attn.in_proj_a.": ".linear_attn.in_proj_a.",
        ".linear_attn.conv1d.": ".linear_attn.conv1d.",
        ".linear_attn.dt_bias": ".linear_attn.dt_bias",
        ".linear_attn.A_log": ".linear_attn.A_log",
        ".linear_attn.norm.": ".linear_attn.norm.",
        ".linear_attn.out_proj.": ".linear_attn.out_proj.",
        ".mlp.gate.weight": ".mlp.gate.weight",
        **{
            f".mlp.experts.{j}.gate_up_proj.weight": (
                ".mlp.experts.gate_up_proj",
                f"[{j}, :moe_transformer_ff, :]",
            )
            for j in range(256)
        },
        **{
            f".mlp.experts.{j}.up_proj.weight": (
                ".mlp.experts.gate_up_proj",
                f"[{j}, moe_transformer_ff:, :]",
            )
            for j in range(256)
        },
        **{f".mlp.experts.{j}.down_proj.weight": (".mlp.experts.down_proj", f"[{j}]") for j in range(256)},
        # Quantized (AutoRound): per-expert storage — gate_proj/up_proj/down_proj stored separately.
        # FP16 layers listed in extra_config (e.g. shared_expert) naturally fall through to
        # param="weight" because qweight/qzeros/scales are absent for those tensors.
        **{f".mlp.experts.{j}.gate_up_proj.": f".mlp.experts.{j}.gate_proj." for j in range(256)},
        **{f".mlp.experts.{j}.up_proj.": f".mlp.experts.{j}.up_proj." for j in range(256)},
        **{f".mlp.experts.{j}.down_proj.": f".mlp.experts.{j}.down_proj." for j in range(256)},
        ".mlp.shared_experts.gate_up_proj.": ".mlp.shared_expert.gate_proj.",
        ".mlp.shared_experts.up_proj.": ".mlp.shared_expert.up_proj.",
        ".mlp.shared_experts.down_proj.": ".mlp.shared_expert.down_proj.",
        ".mlp.shared_expert_gate.weight": ".mlp.shared_expert_gate.weight",
    },
    "mtp": _QWEN35MOE_MTP_KEYS,
    # MTP layers live at model.language_model.layers.{num_hidden_layers + k}
    "mtp_layer_prefix": "model.language_model.layers.",
    "mtp_layer_start": None,
    "config_from_hf": _qwen35_moe_vl_config_from_hf,
}


# Hyper-connection tensors shared by the residual gates and the block injectors.
_GATE_MIX_WEIGHTS = {
    "norm.weight": "hc_norm.weight",
    "mix_down.weight": "input_mix_weight_down.weight",
    "mix_up.weight": "input_mix_weight_up.weight",
}


def _qwen4_moe_config_from_hf(top, text, vis):
    if text.get("indexer_kv_heads", 1) != 1:
        raise ValueError("Grouped indexed attention expects one shared index key head")
    eos = text["eos_token_id"]
    return {
        "encoder": None,
        "transformer_ff": text["shared_expert_intermediate_size"],
        "decoder": {
            **_qwen35_decoder_fields(text),
            "query_norm": True,
            "key_norm": True,
            "q_gating": True,
            "shared_expert_gate": True,
            "moe_renormalize": text.get("norm_topk_prob", True),
            "linear_output_gate": text.get("output_gate_type", "silu"),
            "linear_recurrent_dtype": text.get("mamba_ssm_dtype"),
            "gated_residual": {"streams": text["hc_count"], "rank": text["hc_lowrank"]},
            "indexed_attention": {
                "group_size": text["indexer_compress_ratio"],
                "token_budget": text["indexer_budget"],
                "heads": text["indexer_n_heads"],
                "head_dim": text["indexer_head_dim"],
            },
            "ngram_embedding": {
                "layers": [index - 1 for index in text["ple_layer_ids"]],
                "order": text["ngram_size"],
                "heads_per_order": text["heads_per_ngram"],
                "embedding_dim": text["ple_embed_dim"],
                "shards": text["split_ngram_parts"],
                "conv_kernel_size": text["ple_conv_kernel_size"],
                "eos_id": eos[0] if isinstance(eos, list) else eos,
            },
        },
    }


MODEL_OVERRIDES["Qwen4MoeForConditionalGeneration"] = {
    "decoder_layer_prefix": "model.language_model.layers.",
    "unsupported_weight_prefixes": {"mtp.": "multi-token prediction head"},
    "tgt_emb.embeddings.weight": "model.language_model.embed_tokens.weight",
    "decoder.layer_norm.weight": None,
    **{
        f"decoder.residual_mixer.{target}": f"model.language_model.hyper_connection_mixer.{source}"
        for target, source in _GATE_MIX_WEIGHTS.items()
    },
    "decoder": {
        **MODEL_OVERRIDES["Qwen3_5MoeForConditionalGeneration"]["decoder"],
        **{
            f".{target}.{name}": f".{source}.{hf_name}"
            for target, source in (
                ("attention_residual", "attn_hyper_connection"),
                ("ffn_residual", "mlp_hyper_connection"),
            )
            for name, hf_name in {**_GATE_MIX_WEIGHTS, "inject.weight": "block_inject_weight.weight"}.items()
        },
        ".self_attn.indexer.query_key.weight": ".self_attn.indexer.index_qk_proj.weight",
        ".self_attn.indexer.query_norm.weight": ".self_attn.indexer.q_layernorm.weight",
        ".self_attn.indexer.key_norm.weight": ".self_attn.indexer.k_layernorm.weight",
        ".ngram_embedding.table_scale": (".ple.ple_embedding.ngram_embedding.weight_scale", ".reshape(1)"),
        **{
            f".ngram_embedding.{name}.": f".ple.{name}."
            for name in ("conv1d", "key_proj", "value_proj", "norm_conv", "norm_key", "norm_query")
        },
        **{
            f".ngram_embedding.{name}": f".ple.ple_embedding.{name}"
            for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
        },
    },
    "decoder_preserve_dtype": [".ngram_embedding.table_scale"],
    "decoder_sharded_weights": {
        ".ngram_embedding.table.": (".ple.ple_embedding.ngram_embedding.shard_", "ngram_embedding"),
    },
    "config_from_hf": _qwen4_moe_config_from_hf,
}


# Text-only Qwen3.5 variants (hybrid transformer+linear-attention decoder)
MODEL_OVERRIDES["Qwen3_5TextForCausalLM"] = {
    "config_from_hf": lambda top, text, vis: {
        "decoder": {"query_norm": True, "key_norm": True, "q_gating": True, **_qwen35_decoder_fields(text)}
    },
}


def _qwen35moe_config_from_hf(top, text, vis):
    """Config for Qwen3_5MoeForCausalLM (text-only), including optional MTP heads.

    Qwen3.8-2.4T-A95B uses ``mtp_num_hidden_layers`` (not ``num_nextn_predict_layers``)
    to declare the number of MTP heads.  We read both keys for forward compatibility.
    """
    num_mtp_heads = text.get(
        "mtp_num_hidden_layers",
        top.get("mtp_num_hidden_layers", text.get("num_nextn_predict_layers", top.get("num_nextn_predict_layers", 0))),
    )
    cfg = {
        "decoder": {
            "query_norm": True,
            "key_norm": True,
            "q_gating": True,
            **_qwen35_decoder_fields(text),
        }
    }
    if num_mtp_heads:
        cfg["decoder"]["num_mtp_heads"] = num_mtp_heads
        cfg["decoder"]["mtp_lambda"] = 0.1
    return cfg


MODEL_OVERRIDES["Qwen3_5MoeForCausalLM"] = {
    "mtp": _QWEN35MOE_MTP_KEYS,
    # MTP layers live at model.layers.{num_hidden_layers + k}
    "mtp_layer_prefix": "model.layers.",
    "mtp_layer_start": None,
    "config_from_hf": _qwen35moe_config_from_hf,
}

# Qwen3 VL (text-only Qwen3VL variant without Mamba layers)
MODEL_OVERRIDES["Qwen3VLForConditionalGeneration"] = {
    "config_from_hf": lambda top, text, vis: _qwen3vl_encoder_patch(top, vis),
}


def _inkling_loop_config(top, text, vision):
    loop = text["loop_config"]
    if (
        loop["is_varloop"]
        or text["q_bias"]
        or text["o_bias"]
        or not text["use_value_norm_no_gamma"]
        or not text["attn_res_normalize_values"]
        or not text["use_gate_bias"]
        or text["n_shared_experts"]
        or text["swa_num_attention_heads"] != text["num_attention_heads"]
        or not isinstance(top.get("quantization_config"), dict)
        or top["quantization_config"].get("quant_algo") != "NVFP4"
        or text["num_hidden_layers"] != 24
        or not vision
        or vision.get("native_patch_size") != 20
        or vision.get("projector_bias", False)
    ):
        raise ValueError("Expected the released fixed-loop Inkling 2 Mini checkpoint")
    mtp = top.get("mtp_config")
    dspark = None
    if mtp is not None:
        if mtp.get("markov_head_type") != "rnn_hidden" or mtp["q_bias"] or mtp["o_bias"]:
            raise ValueError("Unsupported Inkling DSpark drafter configuration")
        dspark = dict(
            hidden_size=mtp["hidden_size"],
            layers=mtp["num_hidden_layers"],
            heads=mtp["num_attention_heads"],
            kv_heads=mtp["num_key_value_heads"],
            head_dim=mtp["head_dim"],
            intermediate_size=mtp["intermediate_size"],
            norm_eps=mtp["rms_norm_eps"],
            rope_theta=mtp["rope_theta"],
            local_layers=mtp["local_layer_ids"],
            sliding_window=mtp["sliding_window_size"],
            block_size=mtp["block_size"],
            markov_rank=mtp["markov_rank"],
            target_visits=mtp["target_layer_ids"],
        )
    local_layers = set(text["local_layer_ids"])
    patch = vision["native_patch_size"]
    merge = vision["adapter_merge_size"]
    return {
        "adapter": "inkling2",
        "spatial_merge_size": merge,
        "encoder": {
            "patch_size": patch,
            "image_size": patch * vision["posemb_grid_size"],
            "image_token_id": top.get("image_token_id", 200054),
            "transformer_ff": int(vision["hidden_size"] * vision["mlp_ratio"]),
            "layer_norm": "standard",
            "norm_eps": vision["layer_norm_eps"],
            "mlp_activation_fn": "gelu",
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "position_encoding_type": PositionEncodingType.Rotary,
            "rope_config": {"rotary_interleave": True, "rotary_theta": 10000},
            "use_class_embedding": True,
            "axial_class_token": True,
            "layer_scale": True,
            "num_position_embeddings": vision["posemb_grid_size"] ** 2,
            "projector_hidden_size": vision["projection_hidden_dim"],
        },
        "embeddings": {"position_encoding_type": None},
        "sliding_window": text["sliding_window_size"],
        "heads_kv": text["swa_num_key_value_heads"],
        "head_dim": text["swa_head_dim"],
        "max_position_embeddings": text["model_max_length"],
        "moe_transformer_ff": text["intermediate_size"],
        "decoder": {
            "global_heads_kv": text["num_key_value_heads"],
            "global_head_dim": text["head_dim"],
            "layer_types": [
                "sliding_attention" if i in local_layers else "full_attention" for i in range(text["num_hidden_layers"])
            ],
            "layer_loop": {
                "core_start": loop["core_start"],
                "core_end": loop["core_end"],
                "passes": loop["num_passes"],
                "gate_rank": loop["gate_rank"],
                "residual_block_size": text["n_layers_per_attn_res_block"],
                "convolution_width": text["sconv_kernel_size"],
                "relative_dim": text["d_rel"],
                "relative_extent": text["rel_extent"],
                "query_clip": text["qk_l2_clip_threshold"],
                "relative_clip": text["rel_l2_clip_threshold"],
                "log_scale_floor": text["log_scaling_n_floor"],
                "log_scale_alpha": text["log_scaling_alpha"],
                "expert_formats": ["nvfp4"] * 20 + ["mxfp8"] * 4,
                "route_scale": text["route_scale"],
                "gate_softcap": text["mlp_gate_softcap"],
                "up_softcap": text["mlp_up_softcap"],
                "logit_softcap": text["final_logit_softcapping"],
                "output_vocab_size": text["unpadded_vocab_size"],
                "dspark": dspark,
            },
        },
    }


_INKLING_LAYER_KEYS = {
    "attention.output.weight": ".attn.wo_ud.weight",
    "attention.query_scale": ".attn.q_l2_clip.scale",
    "attention.relative_scale": ".attn.rel_l2_clip.scale",
    "attention.relative_profiles": ".attn.rel_logits_proj.proj",
    "local_attention_norm.weight": ".attn_norm.weight",
    "attn_conv.taps": (".attn_sconv.weight", ".squeeze(1)"),
    "moe_conv.taps": (".mlp_sconv.weight", ".squeeze(1)"),
    "moe_norm": ".mlp_norm.weight",
    "moe.gate.weight": ".mlp.gate.weight",
    "moe.score_correction": ".mlp.gate.bias",
}
_INKLING_LAYER_KEYS.update(
    {
        f"attention.input_projections.{i}.weight": f".attn.{name}.weight"
        for i, name in enumerate(("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv"))
    }
)
for key in ("k", "v"):
    _INKLING_LAYER_KEYS.update(
        {
            f"attention.{key}_conv.taps": (f".attn.{key}_sconv.weight", ".squeeze(1)"),
            f"attention.{key}_conv.dynamic_taps": (f".attn.{key}_sconv.static_w", ".transpose(0, 1).flip(-1)"),
            f"attention.{key}_conv.project_taps.weight": f".attn.{key}_sconv.weight_proj",
        }
    )
for i, key in enumerate(("q", "k", "v")):
    _INKLING_LAYER_KEYS[f"attention_norms.{i}.weight"] = f".{key}_input_norm.weight"
for i, controller in enumerate(("attn", "k", "v", "mlp")):
    for part in ("down", "forget", "gain"):
        _INKLING_LAYER_KEYS[f"controllers.{part}_projections.{i}.weight"] = f".controllers.{controller}.{part}_weight"
for target, source in (("gate_up", "w13"), ("down", "w2")):
    for attr, suffix in (
        ("weight", ""),
        ("scales", "_scale"),
        ("amax", "_amax"),
        ("scale_denominator", "_outer_scale_denominator"),
    ):
        _INKLING_LAYER_KEYS[f"moe.experts.{target}.{attr}"] = f".mlp.experts.{source}_weight{suffix}"

MODEL_OVERRIDES["Inkling2LoopForConditionalGeneration"] = {
    "encoder_layer_prefix": "model.visual.backbone.layers.",
    "encoder.patch_conv.weight": (
        "model.visual.backbone.embeddings.patch_embedding.weight",
        ".reshape(w.size(0), 20, 20, 3).permute(0, 3, 1, 2)",
    ),
    "encoder.class_embedding.weight": "model.visual.backbone.embeddings.class_embedding",
    "encoder.class_position": "model.visual.backbone.embeddings.cls_position_embedding",
    "encoder.pos_embed.weight": "model.visual.backbone.embeddings.position_embedding",
    "encoder.ln_pre.weight": "model.visual.backbone.ln_pre.weight",
    "encoder.ln_pre.bias": "model.visual.backbone.ln_pre.bias",
    "adapter.linear_1.weight": "model.visual.proj_in.weight",
    "adapter.linear_2.weight": "model.visual.proj_out.weight",
    "encoder": {
        ".input_layernorm.": ".ln_1.",
        ".post_attention_layernorm.": ".ln_2.",
        ".attention_scale": ".ls_1.gamma",
        ".mlp_scale": ".ls_2.gamma",
        ".self_attn.linear_query.": ".self_attn.q_proj.",
        ".self_attn.linear_keys.": ".self_attn.k_proj.",
        ".self_attn.linear_values.": ".self_attn.v_proj.",
        ".self_attn.final_linear.": ".self_attn.out_proj.",
        ".mlp.gate_up_proj.": ".mlp.c_fc.",
        ".mlp.down_proj.": ".mlp.c_proj.",
    },
    "decoder_layer_prefix": "model.llm.layers.",
    "tgt_emb.embeddings.weight": "model.llm.embed.weight",
    "decoder.layer_norm.weight": "model.llm.norm.weight",
    "generator.weight": "model.llm.unembed.weight",
    "decoder.layer_schedule.embedding_norm": "model.llm.embed_norm.weight",
    "decoder.layer_schedule.output_query": "model.llm.attn_res.output_query",
    "decoder.layer_schedule.cross_pass_queries": "model.llm.middle_cycle_cross_pass_queries",
    "decoder.layer_schedule.cross_pass_kv_queries": "model.llm.middle_cycle_cross_pass_kv_queries",
    **{
        f"decoder.transformer_layers.{i}.block_residual.moe_query": f"model.llm.attn_res.mlp_queries.{i}"
        for i in range(24)
    },
    **{
        f"decoder.transformer_layers.{i}.block_residual.attention_query": f"model.llm.attn_res.attn_queries.{i - 1}"
        for i in range(1, 24)
    },
    "decoder": {f".block_residual.{target}": source for target, source in _INKLING_LAYER_KEYS.items()},
    "config_from_hf": _inkling_loop_config,
}


class _LazyKeyMaps(dict):
    def __missing__(self, arch):
        # Config callbacks are not tensor name mappings.
        overrides = {k: v for k, v in MODEL_OVERRIDES.get(arch, {}).items() if not callable(v)}
        value = recursive_update_dict(deepcopy(BASE_KEY_MAP), overrides, {}, silent=True)
        self[arch] = value
        return value

    def for_checkpoint(self, hf):
        """Apply optional layout overrides without changing the shared architecture map."""
        mappings = self[hf.arch]
        resolve = MODEL_OVERRIDES.get(hf.arch, {}).get("resolve_keys")
        return resolve(mappings, hf.source_keys()) if resolve else mappings

    def __contains__(self, arch):
        # All known arches are "in" the map, even if not yet built
        return arch in MODEL_OVERRIDES


KEY_MAPS = _LazyKeyMaps()


def global_weights(hf, model_config):
    """Share static and config-dependent tensor mappings across both HF loaders."""
    yield from hf.key_map.items()
    extra = MODEL_OVERRIDES.get(hf.arch, {}).get("extra_weights")
    if extra is not None:
        keys = hf.source_keys()
        for target, source in extra(model_config):
            key = source[0] if isinstance(source, tuple) else source
            if key not in keys:
                raise ValueError(f"Missing required checkpoint tensor: {key}")
            yield target, source


# Layer norm type
LN_TABLE = defaultdict(
    lambda: "rms",
    {
        "PhiForCausalLM": "standard",
        "GPT2LMHeadModel": "standard",
        "XLMRobertaXLForMaskedLM": "standard",
        "Gemma2ForCausalLM": "gemma-rms",
        "Gemma3ForCausalLM": "gemma-rms",
        "T5GemmaForConditionalGeneration": "gemma-rms",
        "T5Gemma2ForConditionalGeneration": "gemma-rms",
        "M2M100ForConditionalGeneration": "standard",
        "WhisperForConditionalGeneration": "standard",
        "Wav2Vec2ForCTC": "standard",
        "Gemma3ForConditionalGeneration": "gemma-rms",
        "Gemma4ForCausalLM": "rms",
        "Gemma4ForConditionalGeneration": "rms",
        "Qwen3_5ForConditionalGeneration": "gemma-rms",
        "Qwen3_5MoeForConditionalGeneration": "gemma-rms",
        "Qwen3_5TextForCausalLM": "gemma-rms",
        "Qwen3_5MoeForCausalLM": "gemma-rms",
        "Qwen4MoeForConditionalGeneration": "gemma-rms",
    },
)

# Activation type (gated-silu also enables the ffn gate)
ACT_TABLE = defaultdict(
    lambda: "gated-silu",
    {
        "PhiForCausalLM": "gelu",
        "GPT2LMHeadModel": "gelu",
        "XLMRobertaXLForMaskedLM": "gelu",
        "Gemma2ForCausalLM": "gated-gelu",
        "Gemma3ForCausalLM": "gated-gelu-tanh",
        "Gemma3ForConditionalGeneration": "gated-gelu-tanh",
        "Gemma4ForCausalLM": "gated-gelu-tanh",
        "Gemma4ForConditionalGeneration": "gated-gelu-tanh",
        "T5GemmaForConditionalGeneration": "gated-gelu-tanh",
        "T5Gemma2ForConditionalGeneration": "gated-gelu-tanh",
        "M2M100ForConditionalGeneration": "relu",
        "WhisperForConditionalGeneration": "gelu",
        "Wav2Vec2ForCTC": "gelu",
    },
)

# Eole config class
ARCH_TABLE = defaultdict(
    lambda: TransformerLMModelConfig,
    {
        "XLMRobertaXLForMaskedLM": TransformerEncoderModelConfig,
        "Inkling2LoopForConditionalGeneration": VisionTransformerLMModelConfig,
        "LlavaForConditionalGeneration": VisionTransformerLMModelConfig,
        "Mistral3ForConditionalGeneration": VisionTransformerLMModelConfig,
        "Gemma3ForConditionalGeneration": VisionTransformerLMModelConfig,
        "Gemma4ForConditionalGeneration": VisionTransformerLMModelConfig,
        "T5GemmaForConditionalGeneration": TransformerModelConfig,
        "T5Gemma2ForConditionalGeneration": TransformerModelConfig,
        "M2M100ForConditionalGeneration": TransformerModelConfig,
        "WhisperForConditionalGeneration": WhisperModelConfig,
        "Wav2Vec2ForCTC": Wav2Vec2ModelConfig,
        "CohereAsrV2ForConditionalGeneration": CohereASRV2ModelConfig,
        "DeepseekOCRForCausalLM": VisionTransformerLMModelConfig,
        "HunYuanVLForConditionalGeneration": VisionTransformerLMModelConfig,
        "Qwen3VLForConditionalGeneration": VisionTransformerLMModelConfig,
        "Qwen3_5ForConditionalGeneration": VisionTransformerLMModelConfig,
        "Qwen3_5MoeForConditionalGeneration": VisionTransformerLMModelConfig,
    },
)

# Compute dtype when neither the caller nor the checkpoint specifies one.
DTYPE_TABLE = defaultdict(lambda: "fp16", {"Wav2Vec2ForCTC": "fp32"})

# Default tokenization transform
TOK_TABLE = defaultdict(lambda: "huggingface_tokenize", {"Wav2Vec2ForCTC": "ctc"})

# These predictors use tokenizer.json directly, independently of the input transforms.
HF_TOKENIZER_REQUIRED = {"CohereAsrV2ForConditionalGeneration"}
