"""End-to-end conversion of a tiny Llama checkpoint through ``build_shards``.

The converter streams the source checkpoint, renames tensors, splits layers
across output shards and then checks its own work. These tests write a
two-layer HF checkpoint to a temporary directory, run the real conversion and
pin the output names, the values, the sharding of layers and the tied-embedding
case.
"""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import BPE

from eole.bin import get_command
from eole.bin.main import build_parser
from eole.bin.convert.convert_HF import build_shards, check_conversion_equality
from eole.models.hf_checkpoint import HuggingfaceFiles
from eole.models.hf_config import build_config_dict
from eole.config.run import PredictConfig, TrainConfig
from eole.models.hf_loader import HFLoader

HIDDEN, FFN, LAYERS, VOCAB, HEADS, KV_HEADS = 8, 16, 2, 16, 2, 1
HEAD_DIM = HIDDEN // HEADS

CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": HIDDEN,
    "intermediate_size": FFN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "head_dim": HEAD_DIM,
    "vocab_size": VOCAB,
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": False,
}

LAYER_RENAMES = {
    "self_attn.q_proj.weight": "self_attn.linear_query.weight",
    "self_attn.k_proj.weight": "self_attn.linear_keys.weight",
    "self_attn.v_proj.weight": "self_attn.linear_values.weight",
    "self_attn.o_proj.weight": "self_attn.final_linear.weight",
    "mlp.gate_proj.weight": "mlp.gate_up_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
}

MODEL_RENAMES = {
    "model.embed_tokens.weight": "tgt_emb.embeddings.weight",
    "model.norm.weight": "decoder.layer_norm.weight",
    "lm_head.weight": "generator.weight",
}


def expected_renames():
    """Map every source tensor name to the eole name the converter writes."""
    renames = dict(MODEL_RENAMES)
    for layer in range(LAYERS):
        for source, target in LAYER_RENAMES.items():
            renames[f"model.layers.{layer}.{source}"] = f"decoder.transformer_layers.{layer}.{target}"
    return renames


def source_tensors():
    """Random weights in HF layout, small enough to convert inside a test."""
    tensors = {
        "model.embed_tokens.weight": torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(HIDDEN, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16),
    }
    for layer in range(LAYERS):
        prefix = f"model.layers.{layer}."
        tensors[prefix + "self_attn.q_proj.weight"] = torch.randn(HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "self_attn.k_proj.weight"] = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "self_attn.v_proj.weight"] = torch.randn(KV_HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "self_attn.o_proj.weight"] = torch.randn(HIDDEN, HEADS * HEAD_DIM, dtype=torch.bfloat16)
        tensors[prefix + "mlp.gate_proj.weight"] = torch.randn(FFN, HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "mlp.up_proj.weight"] = torch.randn(FFN, HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "mlp.down_proj.weight"] = torch.randn(HIDDEN, FFN, dtype=torch.bfloat16)
        tensors[prefix + "input_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
        tensors[prefix + "post_attention_layernorm.weight"] = torch.ones(HIDDEN, dtype=torch.bfloat16)
    return tensors


class ConvertHFWeightsTest(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.root = root

    def write_checkpoint(self, tensors, config=None):
        """Write ``tensors`` as an HF checkpoint and return the converter view of it."""
        (self.root / "config.json").write_text(json.dumps(config or CONFIG))
        save_file(tensors, str(self.root / "model-1.safetensors"))
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {key: "model-1.safetensors" for key in tensors}})
        )
        return HuggingfaceFiles(
            token=None,
            tokenizer_config_json=None,
            config_path=str(self.root / "config.json"),
            model_dir=str(self.root),
            wmap_path=str(self.root / "model.safetensors.index.json"),
        )

    def convert(self, tensors=None, nshards=1, config=None):
        """Run the real conversion and return the source, its report and the output tensors."""
        source = source_tensors() if tensors is None else tensors
        hf = self.write_checkpoint(source, config=config)
        model_config, _, params = build_config_dict(hf)
        output = self.root / "out"
        output.mkdir()
        args = SimpleNamespace(nshards=nshards, output=str(output), dtype=None)
        all_keys, consumed, details = build_shards(model_config, hf, args, params)
        shards = [load_file(str(path)) for path in sorted(output.glob("model.*.safetensors"))]
        return source, hf, (all_keys, consumed, details), shards

    def test_conversion_consumes_and_verifies_every_tensor(self):
        source, hf, (all_keys, consumed, details), shards = self.convert()

        self.assertEqual(all_keys, consumed)
        self.assertEqual(sorted(path.name for path in (self.root / "out").iterdir()), ["model.00.safetensors"])
        self.assertEqual(len(shards), 1)
        self.assertEqual(len(shards[0]), len(expected_renames()))
        self.assertEqual(check_conversion_equality(hf, details, torch.bfloat16), [])

    def test_renames_and_values_match_the_source(self):
        source, _, _, (converted,) = self.convert()

        self.assertEqual(sorted(converted), sorted(expected_renames().values()))
        for source_key, target_key in expected_renames().items():
            with self.subTest(tensor=target_key):
                self.assertEqual(converted[target_key].shape, source[source_key].shape)
                self.assertEqual(converted[target_key].dtype, torch.bfloat16)
                torch.testing.assert_close(converted[target_key], source[source_key], rtol=0, atol=0)

    def test_hf_loader_import_does_not_load_cli_conversion_modules(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import eole.models.hf_loader; "
                "cli = [name for name in sys.modules if name.startswith('eole.bin.convert')]; "
                "assert not cli, cli",
            ],
            check=True,
        )

    def test_in_memory_loader_and_cli_conversion_agree(self):
        self.write_checkpoint(source_tensors())
        tokens = ["<unk>", "<pad>", "<s>", "</s>", "a", "b", "ab"]
        tokens += [f"token{i}" for i in range(VOCAB - len(tokens))]
        tokenizer = Tokenizer(
            BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=[("a", "b")], unk_token="<unk>")
        )
        tokenizer.save(str(self.root / "tokenizer.json"))
        (self.root / "tokenizer_config.json").write_text(
            json.dumps(dict(unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>"))
        )
        chat_template = "{{ messages[0]['content'] }}"
        (self.root / "chat_template.jinja").write_text(chat_template)

        with patch("eole.models.hf_loader._hf_cache_dir", return_value=str(self.root / "cache")):
            direct_config, direct_vocab, (store,), keys = HFLoader.load(str(self.root))

        output = self.root / "converted"
        command = get_command("convert", "HF")
        args = build_parser(command).parse_args(
            ["convert", "HF", "--model_dir", str(self.root), "--output", str(output)]
        )
        command.load().run(args)

        converted_config = TrainConfig.model_validate_json((output / "config.json").read_text())
        prediction = PredictConfig(model_path=str(output), src="in-memory")
        self.assertEqual((prediction.bos_token, prediction.eos_token), ("<s>", "</s>"))
        self.assertEqual(direct_config.model.model_dump(), converted_config.model.model_dump())
        self.assertEqual(direct_config.training.compute_dtype, converted_config.training.compute_dtype)
        self.assertEqual(direct_config.transforms, converted_config.transforms)
        self.assertEqual(direct_vocab, json.loads((output / "vocab.json").read_text()))

        direct_tokenizer = Tokenizer.from_file(direct_config.transforms_configs.huggingface_tokenize.path)
        serialized_tokenizer_path = converted_config.transforms_configs.huggingface_tokenize.path
        converted_tokenizer = Tokenizer.from_file(serialized_tokenizer_path.replace("${MODEL_PATH}", str(output)))
        self.assertEqual(direct_tokenizer.encode("ab").ids, [6])
        self.assertEqual(converted_tokenizer.encode("ab").ids, [6])
        for token_id, token in enumerate(tokens[:4]):
            self.assertEqual(direct_tokenizer.token_to_id(token), token_id)
            self.assertEqual(converted_tokenizer.token_to_id(token), token_id)
        self.assertEqual(direct_config._hf_inference_dict["chat_template"], chat_template)
        self.assertEqual(converted_config.inference.chat_template, chat_template)
        self.assertEqual((output / "chat_template.jinja").read_text(), chat_template)

        converted = load_file(str(output / "model.00.safetensors"))
        self.assertEqual(set(keys), set(converted))
        for name, tensor in converted.items():
            with self.subTest(tensor=name):
                torch.testing.assert_close(store.get_tensor(name), tensor, rtol=0, atol=0)

    def test_two_shards_split_the_layers(self):
        _, _, (all_keys, consumed, _), shards = self.convert(nshards=2)

        self.assertEqual(all_keys, consumed)
        self.assertEqual(len(shards), 2)
        layers = [sorted({key.split(".")[2] for key in shard if "transformer_layers" in key}) for shard in shards]
        self.assertEqual(layers, [["0"], ["1"]])
        for model_key in MODEL_RENAMES.values():
            self.assertIn(model_key, shards[0])
            self.assertNotIn(model_key, shards[1])
        self.assertEqual(sorted({**shards[0], **shards[1]}), sorted(expected_renames().values()))

    def test_tied_embeddings_skip_the_output_projection(self):
        source = source_tensors()
        del source["lm_head.weight"]

        _, _, (all_keys, consumed, _), (converted,) = self.convert(
            source,
            config=dict(CONFIG, tie_word_embeddings=True),
        )

        self.assertEqual(all_keys, consumed)
        self.assertNotIn("generator.weight", converted)
        self.assertEqual(len(converted), len(expected_renames()) - 1)


if __name__ == "__main__":
    unittest.main()
