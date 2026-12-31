"""Pin the config side of ``eole convert HF`` for one model of each family.

``build_config_dict`` walks a long list of per-architecture patches. These
tests convert a small but realistic HF config for a dense GQA model, an MoE
model, a Gemma-style double-RoPE model, Whisper and a multimodal linear
attention model, and compare the result with the exact dicts the converter
produced before the function was restructured.
"""

import json
import tempfile
import unittest
from pathlib import Path

from eole.models.hf_mappings import KEY_MAPS
from eole.models.hf_checkpoint import HuggingfaceFiles
from eole.models.hf_config import _hf_to_eole_module_map, build_config_dict

LLAMA = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}

QWEN3_MOE = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 1,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}

GEMMA4 = {
    "architectures": ["Gemma4ForCausalLM"],
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
    "global_head_dim": 32,
    "num_global_key_value_heads": 1,
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    "rope_parameters": {
        "sliding_attention": {"rope_theta": 10000},
        "full_attention": {"rope_theta": 1000000, "partial_rotary_factor": 0.5},
    },
    "hidden_size_per_layer_input": 16,
    "vocab_size_per_layer_input": 128,
    "num_kv_shared_layers": 2,
    "use_double_wide_mlp": True,
}

# Same family without the implicit layer types and per-layer-type rope block.
GEMMA4_INFERRED = {
    "architectures": ["Gemma4ForCausalLM"],
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
}

WHISPER = {
    "architectures": ["WhisperForConditionalGeneration"],
    "model_type": "whisper",
    "d_model": 64,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 4,
    "encoder_ffn_dim": 128,
    "decoder_ffn_dim": 128,
    "num_mel_bins": 80,
    "max_source_positions": 1500,
    "max_target_positions": 448,
    "vocab_size": 128,
    "activation_function": "gelu",
    "torch_dtype": "float32",
}

QWEN3_5 = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "image_token_id": 100,
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"] * 2,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 4,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
    },
    "vision_config": {
        "model_type": "qwen3_5",
        "depth": 2,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 32,
        "in_channels": 3,
        "intermediate_size": 64,
        "num_heads": 2,
        "num_position_embeddings": 64,
        "out_hidden_size": 64,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "deepstack_visual_indexes": [],
    },
    "tie_word_embeddings": False,
}

CONFIGS = {
    "llama": LLAMA,
    "qwen3_moe": QWEN3_MOE,
    "gemma4": GEMMA4,
    "gemma4_inferred": GEMMA4_INFERRED,
    "whisper": WHISPER,
    "qwen3_5": QWEN3_5,
}

# model_config produced from CONFIGS[name] before build_config_dict was split.
EXPECTED_MODEL_CONFIG = {
    "llama": {
        "adapter_bias": False,
        "add_ffnbias": False,
        "add_final_linear_bias": False,
        "add_qkvbias": False,
        "attn_scaling": None,
        "embeddings": {
            "n_positions": 0,
            "position_encoding_type": "Rotary",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": 16,
        "heads": 4,
        "heads_kv": 2,
        "hidden_size": 64,
        "layer_norm": "rms",
        "layers": 4,
        "left_pad": True,
        "max_position_embeddings": 256,
        "mlp_activation_fn": "gated-silu",
        "moe_transformer_ff": None,
        "norm_eps": 1e-06,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "rope_config": {"rotary_dim": 16, "rotary_interleave": False, "rotary_theta": 10000.0},
        "share_decoder_embeddings": False,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "transformer_ff": 128,
    },
    "qwen3_moe": {
        "adapter_bias": False,
        "add_ffnbias": False,
        "add_final_linear_bias": False,
        "add_qkvbias": False,
        "attn_scaling": None,
        "decoder": {"key_norm": True, "query_norm": True},
        "embeddings": {
            "n_positions": 0,
            "position_encoding_type": "Rotary",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": 16,
        "heads": 4,
        "heads_kv": 2,
        "hidden_size": 64,
        "layer_norm": "rms",
        "layers": 4,
        "left_pad": True,
        "max_position_embeddings": 256,
        "mlp_activation_fn": "gated-silu",
        "moe_transformer_ff": 32,
        "norm_eps": 1e-06,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "rope_config": {"rotary_dim": 16, "rotary_interleave": False, "rotary_theta": 1000000},
        "share_decoder_embeddings": False,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "transformer_ff": 128,
    },
    "gemma4": {
        "adapter_bias": False,
        "add_ffnbias": False,
        "add_final_linear_bias": False,
        "add_qkvbias": False,
        "attn_scaling": None,
        "decoder": {
            "attn_scaling": 1.0,
            "global_head_dim": 32,
            "global_heads_kv": 1,
            "hidden_size_per_layer_input": 16,
            "key_norm": True,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "max_position_embeddings": 131072,
            "num_kv_shared_layers": 2,
            "query_norm": True,
            "rope_config": {
                "interleave_local": 4,
                "partial_rotary_factor": 0.5,
                "rotary_dim_global": 16,
                "rotary_interleave": False,
                "rotary_theta": 1000000,
                "rotary_theta_local": 10000,
                "tmax_index": 0,
            },
            "use_double_wide_mlp": True,
            "value_norm": True,
            "vocab_size_per_layer_input": 128,
        },
        "embeddings": {
            "n_positions": 0,
            "normalize": True,
            "position_encoding_type": "Rotary",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "ffn_layernorm": True,
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": 16,
        "heads": 4,
        "heads_kv": 2,
        "hidden_size": 64,
        "layer_norm": "rms",
        "layers": 4,
        "left_pad": True,
        "max_position_embeddings": 256,
        "mlp_activation_fn": "gated-gelu-tanh",
        "moe_transformer_ff": None,
        "norm_eps": 1e-06,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "rope_config": {
            "interleave_local": 4,
            "partial_rotary_factor": 0.5,
            "rotary_dim": 16,
            "rotary_dim_global": 16,
            "rotary_interleave": False,
            "rotary_theta": 1000000,
            "rotary_theta_local": 10000,
            "tmax_index": 0,
        },
        "share_decoder_embeddings": True,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "transformer_ff": 128,
    },
    "gemma4_inferred": {
        "adapter_bias": False,
        "add_ffnbias": False,
        "add_final_linear_bias": False,
        "add_qkvbias": False,
        "attn_scaling": None,
        "decoder": {
            "attn_scaling": 1.0,
            "key_norm": True,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "max_position_embeddings": 131072,
            "query_norm": True,
            "rope_config": {
                "interleave_local": 4,
                "rotary_interleave": False,
                "rotary_theta": 1000000,
                "rotary_theta_local": 10000,
                "tmax_index": 0,
            },
            "value_norm": True,
        },
        "embeddings": {
            "n_positions": 0,
            "normalize": True,
            "position_encoding_type": "Rotary",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "ffn_layernorm": True,
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": 16,
        "heads": 4,
        "heads_kv": 2,
        "hidden_size": 64,
        "layer_norm": "rms",
        "layers": 4,
        "left_pad": True,
        "max_position_embeddings": 256,
        "mlp_activation_fn": "gated-gelu-tanh",
        "moe_transformer_ff": None,
        "norm_eps": 1e-06,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "rope_config": {
            "interleave_local": 4,
            "rotary_dim": 16,
            "rotary_interleave": False,
            "rotary_theta": 1000000,
            "rotary_theta_local": 10000,
            "tmax_index": 0,
        },
        "share_decoder_embeddings": True,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "transformer_ff": 128,
    },
    "whisper": {
        "adapter_bias": False,
        "add_ffnbias": True,
        "add_final_linear_bias": True,
        "add_key_bias": False,
        "add_qkvbias": True,
        "attn_scaling": None,
        "embeddings": {
            "n_positions": 448,
            "position_encoding_type": "Learned",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "encoder": {
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_key_bias": False,
            "add_qkvbias": True,
            "heads": 4,
            "heads_kv": 4,
            "hidden_size": 64,
            "layer_norm": "standard",
            "layers": 2,
            "max_source_positions": 1500,
            "mlp_activation_fn": "gelu",
            "norm_eps": 1e-05,
            "num_mel_bins": 80,
            "position_encoding_type": None,
            "transformer_ff": 128,
        },
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": None,
        "heads": 4,
        "heads_kv": 4,
        "hidden_size": 64,
        "layer_norm": "standard",
        "layers": 2,
        "left_pad": False,
        "max_position_embeddings": 8192,
        "mlp_activation_fn": "gelu",
        "moe_transformer_ff": None,
        "norm_eps": 1e-05,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "share_decoder_embeddings": True,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "transformer_ff": 128,
    },
    "qwen3_5": {
        "adapter": "qwen3_5vl",
        "adapter_bias": False,
        "add_ffnbias": False,
        "add_final_linear_bias": False,
        "add_qkvbias": False,
        "attn_scaling": None,
        "decoder": {
            "key_norm": True,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "q_gating": True,
            "query_norm": True,
        },
        "embeddings": {
            "n_positions": 0,
            "position_encoding_type": "Rotary",
            "src_word_vec_size": 64,
            "tgt_word_vec_size": 64,
        },
        "encoder": {
            "add_ffnbias": True,
            "add_final_linear_bias": True,
            "add_qkvbias": True,
            "head_dim": 16,
            "heads": 2,
            "heads_kv": 2,
            "hidden_size": 32,
            "image_size": 128,
            "image_token_id": 100,
            "layer_norm": "standard",
            "layernorm_post": False,
            "layernorm_pre": False,
            "layers": 2,
            "mlp_activation_fn": "gelu-tanh",
            "num_channels": 3,
            "num_position_embeddings": 64,
            "patch_conv_bias": True,
            "patch_size": 16,
            "position_encoding_type": "Rotary",
            "rope_config": {"rotary_interleave": False, "rotary_theta": 10000},
            "temporal_patch_size": 2,
            "transformer_ff": 64,
        },
        "first_k_dense_replace": 0,
        "generator_bias": False,
        "head_dim": 16,
        "heads": 4,
        "heads_kv": 2,
        "hidden_size": 64,
        "layer_norm": "gemma-rms",
        "layers": 4,
        "left_pad": True,
        "max_position_embeddings": 256,
        "mlp_activation_fn": "gated-silu",
        "moe_transformer_ff": None,
        "norm_eps": 1e-06,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "num_shared_experts": 0,
        "parallel_residual": False,
        "rope_config": {
            "rotary_dim": 4,
            "rotary_interleave": False,
            "rotary_theta": 10000000,
            "xdrope_section": [3, 3, 2],
        },
        "share_decoder_embeddings": False,
        "shared_layer_norm": False,
        "sliding_window": 0,
        "spatial_merge_size": 2,
        "transformer_ff": 128,
    },
}

# What the plain (unquantized) path adds to the training config.
PLAIN_TRAINING = {"quant_type": "", "w_bit": 0, "group_size": 0, "quant_layers": []}

ATTENTION_QUANT_LAYERS = [
    "gate_up_proj",
    "down_proj",
    "up_proj",
    "linear_values",
    "linear_query",
    "linear_keys",
    "final_linear",
]

LINEAR_ATTENTION_QUANT_LAYERS = ATTENTION_QUANT_LAYERS + [
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
]

QUANT_CONFIGS = {
    "awq": dict(
        LLAMA,
        quantization_config={
            "quant_method": "awq",
            "backend": "autoawq",
            "version": "gemm",
            "bits": 4,
            "group_size": 128,
        },
    ),
    "autoround": dict(
        LLAMA,
        quantization_config={
            "quant_method": "intel/auto-round",
            "bits": 4,
            "group_size": 128,
            "extra_config": {"model.layers.1.self_attn.q_proj": {"bits": 16, "data_type": "fp16"}},
        },
    ),
    "gptq": dict(
        LLAMA,
        quantization_config={
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "dynamic": {"-:.*self_attn.*": {}},
        },
    ),
}

EXPECTED_QUANT_TRAINING = {
    "awq": {
        "quant_type": "awq_gemm",
        "w_bit": 4,
        "group_size": 128,
        "quant_layers": ATTENTION_QUANT_LAYERS,
    },
    "autoround": {
        "quant_type": "autoround",
        "w_bit": 4,
        "group_size": 128,
        "autoround_packing_format": "auto_round:auto_gptq",
        "autoround_sym": True,
        "quant_layers": LINEAR_ATTENTION_QUANT_LAYERS,
        "quant_exclude_modules": ["linear_query"],
    },
    "gptq": {
        "quant_type": "autoround",
        "w_bit": 4,
        "group_size": 128,
        "autoround_packing_format": "auto_round:auto_gptq",
        "autoround_sym": True,
        "quant_layers": LINEAR_ATTENTION_QUANT_LAYERS,
        "quant_exclude_modules": ["self_attn"],
    },
}

QUANT_PARAMS = ["qweight", "qzeros", "scales", "weight", "bias"]

PACKED_QUANT_CONFIG = dict(
    LLAMA,
    quantization_config={
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 128,
                    "actorder": "static",
                },
                "input_activations": None,
                "output_activations": None,
            }
        },
    },
)

# Packed modules of layer 0, in HF naming, as the checkpoint index lists them.
PACKED_QUANT_INDEX = {
    f"model.layers.0.{module}.{suffix}": "model-1.safetensors"
    for module in ("mlp.down_proj", "mlp.up_proj", "mlp.gate_proj", "self_attn.q_proj")
    for suffix in ("weight_packed", "weight_scale", "weight_shape")
}

EXPECTED_PACKED_TRAINING = {
    "quant_type": "autoround",
    "w_bit": 4,
    "group_size": 128,
    "autoround_packing_format": "auto_round:auto_gptq",
    "autoround_sym": True,
    "quant_layers": [
        "decoder.transformer_layers.0.mlp.down_proj",
        "decoder.transformer_layers.0.mlp.gate_up_proj",
        "decoder.transformer_layers.0.mlp.up_proj",
        "decoder.transformer_layers.0.self_attn.linear_query",
    ],
}

PACKED_QUANT_PARAMS = ["qweight", "qzeros", "scales", "g_idx", "weight", "bias"]


class ConvertHFConfigTest(unittest.TestCase):
    def convert(self, config, index=None):
        """Run build_config_dict on ``config`` in a temporary directory.

        ``index`` writes a ``model.safetensors.index.json``, which the packed
        compressed-tensors path needs to discover the quantized modules.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            wmap_path = None
            if index is not None:
                (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
                wmap_path = str(root / "model.safetensors.index.json")
            hf = HuggingfaceFiles(
                token=None,
                tokenizer_config_json=None,
                config_path=str(root / "config.json"),
                model_dir=str(root),
                wmap_path=wmap_path,
            )
            return build_config_dict(hf)

    def test_gemma_decoder_softcaps(self):
        gemma2 = dict(LLAMA, architectures=["Gemma2ForCausalLM"])
        del gemma2["tie_word_embeddings"]
        model, _, _ = self.convert(gemma2)
        self.assertTrue(model["share_decoder_embeddings"])
        self.assertEqual(model["decoder"]["attention_softcap"], 50.0)
        self.assertEqual(model["decoder"]["final_logit_softcap"], 30.0)
        for arch in ("Gemma2ForCausalLM", "Gemma3ForCausalLM", "Gemma4ForCausalLM"):
            with self.subTest(arch=arch):
                config = dict(gemma2, architectures=[arch], attn_logit_softcapping=None, final_logit_softcapping=None)
                model, _, _ = self.convert(config)
                self.assertNotIn("attention_softcap", model.get("decoder", {}))
                self.assertNotIn("final_logit_softcap", model.get("decoder", {}))

    def test_gemma_multimodal_caps_only_affect_text(self):
        for arch in ("Gemma3ForConditionalGeneration", "Gemma4ForConditionalGeneration"):
            with self.subTest(arch=arch):
                config = dict(
                    architectures=[arch],
                    mm_tokens_per_image=4,
                    image_token_index=127,
                    text_config=dict(GEMMA4_INFERRED, final_logit_softcapping=30.0),
                    vision_config=dict(LLAMA, image_size=32, patch_size=16),
                )
                model, _, _ = self.convert(config)
                self.assertEqual(model["decoder"]["final_logit_softcap"], 30.0)
                self.assertNotIn("attention_softcap", model["decoder"])
                self.assertNotIn("final_logit_softcap", model["encoder"])

    def test_expected_configs_are_pinned(self):
        self.assertEqual(sorted(EXPECTED_MODEL_CONFIG), sorted(CONFIGS))
        self.assertEqual(sorted(EXPECTED_QUANT_TRAINING), sorted(QUANT_CONFIGS))

    def test_architectures_convert_to_pinned_configs(self):
        for name in CONFIGS:
            with self.subTest(architecture=name):
                model_config, training, params = self.convert(CONFIGS[name])
                self.assertEqual(model_config, EXPECTED_MODEL_CONFIG[name])
                self.assertEqual(training, PLAIN_TRAINING)
                self.assertEqual(params, ["weight", "bias"])

    def test_whisper_decoder_capacity_on_conversion_and_reload(self):
        import torch
        from eole.config import recursive_model_fields_set
        from eole.config.inference import InferenceConfig
        from eole.config.models import WhisperModelConfig
        from eole.decoders.transformer import TransformerDecoder

        raw, _, _ = self.convert(dict(WHISPER, max_target_positions=96))
        converted = WhisperModelConfig(**raw)
        self.assertEqual(converted.decoder.max_position_embeddings, 96)
        self.assertEqual(converted.encoder.max_source_positions, 1500)

        # Older serialized checkpoints also set the generic limit explicitly.
        saved = recursive_model_fields_set(converted)
        self.assertEqual(saved["decoder"]["max_position_embeddings"], 96)
        saved["decoder"]["max_position_embeddings"] = 8192
        restored = WhisperModelConfig(**saved)
        self.assertEqual(restored.decoder.max_position_embeddings, 96)
        restored.decoder.with_cross_attn = True  # Set by the encoder-decoder model builder.
        for context, expected in [(0, 96), (64, 64)]:
            running = InferenceConfig(context_length=context, dynamic_shapes=False)
            decoder = TransformerDecoder(restored.decoder, running_config=running).eval()
            with torch.no_grad():
                decoder._init_cache(
                    torch.zeros(1, 1, 64), torch.zeros(1, 1, 1, dtype=torch.bool), enc_out=torch.zeros(1, 120, 64)
                )
            layer = decoder.transformer_layers[0]
            self.assertEqual(layer.self_attn.kcache.size(1), expected)
            self.assertEqual(layer.context_attn.kcache.size(1), 120)
        with self.assertRaisesRegex(ValueError, "context_length"):
            TransformerDecoder(restored.decoder, running_config=InferenceConfig(context_length=97))
        saved["decoder"]["max_position_embeddings"] = 80
        self.assertEqual(WhisperModelConfig(**saved).decoder.max_position_embeddings, 80)

    def test_quantized_configs_pin_their_training_config(self):
        # A real conversion has already loaded the architecture's key map.
        KEY_MAPS["LlamaForCausalLM"]
        for name in QUANT_CONFIGS:
            with self.subTest(quant_method=name):
                model_config, training, params = self.convert(QUANT_CONFIGS[name])
                self.assertEqual(model_config, EXPECTED_MODEL_CONFIG["llama"])
                self.assertEqual(training, EXPECTED_QUANT_TRAINING[name])
                self.assertEqual(params, QUANT_PARAMS)

    def test_packed_compressed_tensors_maps_modules_through_the_index(self):
        model_config, training, params = self.convert(PACKED_QUANT_CONFIG, index=PACKED_QUANT_INDEX)

        self.assertEqual(model_config, EXPECTED_MODEL_CONFIG["llama"])
        self.assertEqual(training, EXPECTED_PACKED_TRAINING)
        self.assertEqual(params, PACKED_QUANT_PARAMS)

    def test_packed_compressed_tensors_rejects_unknown_modules(self):
        with self.assertRaisesRegex(ValueError, "Unsupported packed weight mappings"):
            self.convert(
                PACKED_QUANT_CONFIG,
                index={"model.layers.0.mlp.unknown_proj.weight_packed": "model-1.safetensors"},
            )

    def test_packed_compressed_tensors_rejects_a_foreign_prefix(self):
        # Same length as the decoder prefix, so only the prefix check tells them apart.
        foreign = {"vision.tower.0.mlp.down_proj.weight_packed": "model-1.safetensors"}

        with self.assertRaisesRegex(ValueError, "Unsupported packed weight mappings: vision.tower"):
            self.convert(PACKED_QUANT_CONFIG, index={**PACKED_QUANT_INDEX, **foreign})

    def test_hf_to_eole_module_map_names_the_llama_projections(self):
        KEY_MAPS["LlamaForCausalLM"]

        module_map = _hf_to_eole_module_map("LlamaForCausalLM")

        self.assertEqual(module_map["q_proj"], "linear_query")
        self.assertEqual(module_map["k_proj"], "linear_keys")
        self.assertEqual(module_map["gate_proj"], "gate_up_proj")
        self.assertEqual(module_map["o_proj"], "final_linear")


if __name__ == "__main__":
    unittest.main()
