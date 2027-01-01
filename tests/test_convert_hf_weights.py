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
    def test_t5gemma_asymmetric_conversion(self):
        try:
            from transformers import T5GemmaConfig, T5GemmaForConditionalGeneration
        except ImportError:
            self.skipTest("Requires transformers with T5Gemma support")

        stack = dict(
            vocab_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            intermediate_size=48,
            sliding_window=3,
            query_pre_attn_scalar=4,
            max_position_embeddings=64,
            attn_logit_softcapping=1.5,
            final_logit_softcapping=2.0,
        )
        config = T5GemmaConfig(
            encoder=dict(stack, hidden_size=24),
            decoder=dict(stack, hidden_size=16),
            vocab_size=32,
            tie_word_embeddings=False,
        )
        config.architectures = ["T5GemmaForConditionalGeneration"]
        reference = T5GemmaForConditionalGeneration(config).eval()
        self.check_t5gemma(reference, reference.state_dict())

        # Tied checkpoints omit the LM head. Exercise both public conversion paths.
        config.tie_word_embeddings = True
        config.decoder_start_token_id = 2
        weights = reference.state_dict()
        del weights["lm_head.out_proj.weight"]
        self.write_checkpoint(weights, config=config.to_dict())
        self.write_tokenizer(32)
        with patch("eole.models.hf_loader._hf_cache_dir", return_value=str(self.root / "cache")):
            direct, vocab, _, _ = HFLoader.load(str(self.root))
        output = self.root / "converted"
        command = get_command("convert", "HF")
        args = build_parser(command).parse_args(
            ["convert", "HF", "--model_dir", str(self.root), "--output", str(output)]
        )
        command.load().run(args)
        converted = TrainConfig.model_validate_json((output / "config.json").read_text())
        self.assertEqual(direct.model.model_dump(), converted.model.model_dump())
        self.assertTrue(converted.model.share_decoder_embeddings)
        self.assertEqual(vocab["decoder_start_token"], "<s>")

    def test_t5gemma2_merged_attention(self):
        try:
            from transformers import T5Gemma2Config, T5Gemma2ForConditionalGeneration
        except ImportError:
            self.skipTest("Requires transformers with T5Gemma2 support")
        stack = dict(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            intermediate_size=32,
            sliding_window=2,
            layer_types=["sliding_attention", "full_attention"],
            query_pre_attn_scalar=4,
            max_position_embeddings=64,
            rope_parameters={
                "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
            },
        )
        vision = dict(
            model_type="siglip_vision_model",
            hidden_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=32,
            image_size=32,
            patch_size=4,
        )
        config = T5Gemma2Config(
            encoder=dict(text_config=stack.copy(), vision_config=vision, mm_tokens_per_image=4),
            decoder=stack.copy(),
            architectures=["T5Gemma2ForConditionalGeneration"],
        )
        reference = T5Gemma2ForConditionalGeneration(config).eval()
        weights = {
            k: v
            for k, v in reference.state_dict().items()
            if not any(
                x in k
                for x in ("vision_tower", "multi_modal_projector", "eoi_embedding", "decoder.embed_tokens", "lm_head")
            )
        }
        self.check_t5gemma(reference, weights)

    def check_t5gemma(self, reference, weights):
        from eole.config.models import TransformerModelConfig
        from eole.models.model import EncoderDecoderModel

        _, hf, (keys, consumed, _), shards = self.convert(weights, config=reference.config.to_dict())
        self.assertEqual(keys, consumed)
        model_config = TransformerModelConfig(**build_config_dict(hf)[0])
        vocab = {str(i): i for i in range(32)}
        vocabs = dict(src=vocab, tgt=vocab, specials={"pad_token": "0"})
        model = EncoderDecoderModel.build_blocks(model_config, vocabs)
        model.build_generator(model_config, None, vocabs)
        missing, unexpected = model.load_state_dict(shards[0], strict=False)
        self.assertFalse(unexpected)
        self.assertTrue(
            all(
                name.endswith(".layer_scalar") or (name == "generator.weight" and model_config.share_decoder_embeddings)
                for name in missing
            )
        )
        model.eval()
        src = torch.tensor([[2, 4, 5, 6, 7], [2, 8, 9, 0, 0]])
        tgt = torch.tensor([[2, 5, 6, 7, 8], [2, 8, 9, 4, 7]])
        expected = reference(input_ids=src, attention_mask=src.ne(0), decoder_input_ids=tgt[:, :-1])
        hidden = model(src, tgt, src.ne(0).sum(1))[0]
        logits = model.generator(hidden)
        torch.testing.assert_close(logits, expected.logits, atol=1e-5, rtol=1e-4)
        logits.sum().backward()
        self.assertIsNotNone(model.src_emb.embeddings.weight.grad)
        with torch.no_grad():
            mask = src.eq(0).unsqueeze(1)
            encoded = model.encoder(model.src_emb(src), pad_mask=mask)[0]
            torch.testing.assert_close(
                encoded[src.ne(0)], expected.encoder_last_hidden_state[src.ne(0)], atol=1e-5, rtol=1e-4
            )
            embeddings = model.tgt_emb(tgt[:, :-1])
            padding = tgt[:, :-1].eq(0).unsqueeze(1)
            model.decoder._init_cache(embeddings, padding, encoded)
            for i in range(embeddings.size(1)):
                # Expand and reorder beams as the target crosses the local window.
                if i == 2 and model_config.decoder.merged_attention:
                    idx = torch.tensor([1, 0, 1])
                    model.decoder.map_state(lambda x: x.index_select(0, idx))
                    embeddings, padding, encoded, mask, logits = [
                        x[idx] for x in (embeddings, padding, encoded, mask, logits)
                    ]
                step = model.decoder(
                    embeddings[:, i : i + 1],
                    enc_out=encoded,
                    src_pad_mask=mask,
                    tgt_pad_mask=padding[:, :, i : i + 1],
                    step=i,
                )[0]
                torch.testing.assert_close(model.generator(step), logits[:, i : i + 1], atol=1e-5, rtol=1e-4)

        if model_config.decoder.merged_attention and torch.cuda.is_available():
            model.decoder._disable_cache()
            self.check_padded_cuda_batch(model.cuda(), src.cuda(), tgt.cuda())

    @torch.no_grad()
    def check_padded_cuda_batch(self, model, src, tgt):
        # The last padded query has no visible local keys on the SDPA path.
        def run(x, y):
            encoded = model.encoder(model.src_emb(x), pad_mask=x.eq(0).unsqueeze(1))[0]
            logits = model.generator(model(x, y, x.ne(0).sum(1))[0])
            self.assertTrue(encoded.isfinite().all() and logits.isfinite().all())
            return encoded, logits

        encoded, logits = run(src, tgt)
        for i, row in enumerate(src):
            unpadded = row[row.ne(0)].unsqueeze(0)
            single, expected = run(unpadded, tgt[i : i + 1])
            torch.testing.assert_close(encoded[i, : unpadded.size(1)], single[0], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(logits[i], expected[0], atol=1e-5, rtol=1e-4)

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

    def write_tokenizer(self, size):
        tokens = ["<unk>", "<pad>", "<s>", "</s>", "a", "b", "ab"]
        tokens += [f"token{i}" for i in range(size - len(tokens))]
        tokenizer = Tokenizer(
            BPE(vocab={token: i for i, token in enumerate(tokens)}, merges=[("a", "b")], unk_token="<unk>")
        )
        tokenizer.save(str(self.root / "tokenizer.json"))
        (self.root / "tokenizer_config.json").write_text(
            json.dumps(dict(unk_token="<unk>", pad_token="<pad>", bos_token="<s>", eos_token="</s>"))
        )
        return tokens

    def test_in_memory_loader_and_cli_conversion_agree(self):
        self.write_checkpoint(source_tensors())
        tokens = self.write_tokenizer(VOCAB)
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
