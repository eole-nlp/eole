"""GGUF conversion driver: tokenizer resolution, vision merge and config writing."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from safetensors.torch import load_file

import eole.bin.convert.convert_gguf as gguf_converter
from eole.bin.convert.convert_gguf import (
    _extract_vocab_from_gguf,
    _infer_linear_attn_config,
)
from eole.constants import DefaultTokens

try:
    import gguf  # noqa: F401

    HAS_GGUF = True
except ImportError:  # gguf is optional: only the converter needs it
    HAS_GGUF = False

try:
    import pyonmttok  # noqa: F401

    HAS_PYONMTTOK = True
except ImportError:
    HAS_PYONMTTOK = False


class FakeMetadata:
    """Stand-in for GGUFMetadata: fields come from a dict, unknown ones are None."""

    def __init__(self, values, tensors, arch):
        self._values = dict(values)
        self._arch = arch
        self.tensors = tensors

    def _scalar(self, key, default=None):
        return self._values.get(key, default)

    def _str(self, key, default=""):
        return self._values.get(key, default)

    def __getattr__(self, name):
        if name == "arch":  # not a metadata field: the architecture is a header value
            return self._arch
        return self._values.get(name)


def tensor(name, data):
    return SimpleNamespace(name=name, tensor_type=SimpleNamespace(name="F32", value=0), data=data, shape=data.shape)


def f32(shape, value=1.0):
    return np.full(shape, value, dtype=np.float32)


def decoder_values(arch, block_count=2, vocab_size=8):
    values = {
        "decoder_block_count": block_count,
        "embedding_length": 8,
        "head_count": 2,
        "head_count_kv": 1,
        "head_dim": 4,
        "feed_forward_length": 16,
        "norm_rms_eps": 1e-6,
        "norm_eps": 1e-5,
        "rope_freq_base": 10000.0,
        "rope_dim_count": 4,
        "rope_dim_sections": None,
        "rope_scaling_type": None,
        "rope_scaling_factor": None,
        "context_length": 2048,
        "expert_count": 0,
        "expert_used_count": 0,
        "nextn_predict_layers": 0,
        "vocab_size": vocab_size,
        "add_bos_token": True,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "unk_token_id": 0,
        "pad_token_id": None,
        "chat_template": None,
        "hf_tokenizer_json": None,
        "merges": [],
        "tokens": ["<unk>", "<s>", "</s>", "a", "b", "<|endoftext|>", "<|im_end|>", "e"],
        "token_types": [2, 3, 3, 1, 1, 3, 3, 1],
        f"{arch}.ssm.state_size": 4,
        f"{arch}.ssm.group_count": 2,
        f"{arch}.ssm.time_step_rank": 4,
        f"{arch}.ssm.inner_size": 32,
        f"{arch}.ssm.conv_kernel": 4,
    }
    return values


def decoder_meta(arch="qwen35", **kwargs):
    tensors = [
        tensor("token_embd.weight", f32((8, 8))),
        tensor("output_norm.weight", f32((8,))),
        tensor("output.weight", f32((8, 8))),
        tensor("blk.0.attn_norm.weight", f32((8,))),
        tensor("blk.0.attn_q.weight", f32((8, 8))),
        tensor("blk.0.ssm_a", f32((4,), value=0.5)),
        tensor("blk.0.ssm_conv1d.weight", f32((16, 4))),
        tensor("blk.1.attn_q.weight", f32((8, 8))),
    ]
    return FakeMetadata(decoder_values(arch, **kwargs), tensors, arch)


EMBEDDED_TOKENIZER = json.dumps(
    {
        "model": {"vocab": {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5, "d": 6, "e": 7}},
        "added_tokens": [{"id": 7, "content": "<|im_end|>"}],
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": {"content": "<unk>"},
    }
)


def clip_meta():
    tensors = [
        tensor("v.patch_embd.weight", f32((8, 3, 2, 2))),
        tensor("v.patch_embd.weight.1", f32((8, 3, 2, 2))),
        tensor("v.patch_embd.bias", f32((8,))),
        tensor("v.position_embd.weight", f32((4, 8))),
        tensor("mm.0.weight", f32((16, 8))),
        tensor("mm.0.bias", f32((16,))),
        tensor("mm.2.weight", f32((8, 16))),
        tensor("mm.2.bias", f32((8,))),
        tensor("v.blk.0.attn_qkv.weight", f32((24, 8))),
        tensor("v.blk.0.attn_qkv.bias", f32((24,))),
        tensor("v.blk.0.attn_out.weight", f32((8, 8))),
        tensor("v.blk.0.ffn_up.weight", f32((16, 8))),
        tensor("v.blk.0.ffn_down.weight", f32((8, 16))),
        tensor("v.blk.0.ln1.weight", f32((8,))),
        tensor("v.blk.0.ln2.weight", f32((8,))),
    ]
    values = {
        "projector_type": "qwen3vl_merger",
        "vision_block_count": 2,
        "vision_embedding_length": 8,
        "vision_feed_forward_length": 16,
        "vision_head_count": 2,
        "vision_image_size": 8,
        "vision_patch_size": 2,
        "vision_spatial_merge_size": 2,
        "vision_projection_dim": 16,
        "vision_norm_eps": 1e-6,
    }
    return FakeMetadata(values, tensors, "clip")


def run_converter(meta, **overrides):
    """Run the CLI converter on fake metadata and return (output dir, written tensors, stdout)."""
    output_dir = tempfile.mkdtemp()
    args = SimpleNamespace(
        gguf_path="/nonexistent/decoder.gguf",
        output=os.path.join(output_dir, "model"),
        dtype="fp16",
        tokenizer="hf",
        hf_tokenizer=None,
        mmproj=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    captured = StringIO()
    with patch.object(gguf_converter, "GGUFMetadata", lambda path: meta):
        with patch.object(gguf_converter, "GGUFClipMetadata", lambda path: clip_meta()):
            with redirect_stdout(captured):
                gguf_converter.GGUFConverter.run(args)
    written = load_file(os.path.join(args.output, "model.00.safetensors"))
    return args.output, written, captured.getvalue()


@unittest.skipUnless(HAS_GGUF and HAS_PYONMTTOK, "the converter needs gguf and pyonmttok")
class TestConversionDriver(unittest.TestCase):
    def test_gemma_softcaps_from_metadata(self):
        values = decoder_values("gemma2")
        defaults = gguf_converter.build_model_config(FakeMetadata(values, [], "gemma2"))
        self.assertEqual(defaults["decoder"]["attention_softcap"], 50.0)
        self.assertEqual(defaults["decoder"]["final_logit_softcap"], 30.0)
        values.update({"gemma2.attn_logit_softcapping": 12.0, "gemma2.final_logit_softcapping": 8.0})
        config = gguf_converter.build_model_config(FakeMetadata(values, [], "gemma2"))
        self.assertEqual(config["decoder"]["attention_softcap"], 12.0)
        self.assertEqual(config["decoder"]["final_logit_softcap"], 8.0)

    def read_config(self, output_dir):
        with open(os.path.join(output_dir, "config.json"), encoding="utf-8") as fh:
            return json.load(fh)

    def test_embedded_tokenizer_is_written_and_referenced(self):
        meta = decoder_meta()
        meta._values["hf_tokenizer_json"] = EMBEDDED_TOKENIZER
        output_dir, written, stdout = run_converter(meta)
        try:
            self.assertEqual(
                sorted(os.listdir(output_dir)),
                ["config.json", "model.00.safetensors", "tokenizer.json", "vocab.json", "vocab.txt"],
            )
            config = self.read_config(output_dir)
            self.assertEqual(config["transforms"], ["huggingface_tokenize"])
            self.assertEqual(
                config["transforms_configs"]["huggingface_tokenize"]["path"],
                os.path.join(output_dir, "tokenizer.json"),
            )
            with open(os.path.join(output_dir, "tokenizer.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), json.loads(EMBEDDED_TOKENIZER))
            # The added token overrides the placeholder the GGUF vocabulary implies.
            with open(os.path.join(output_dir, "vocab.json"), encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["src"][7], "<|im_end|>")
            self.assertIn("tgt_emb.embeddings.weight", written)
            self.assertIn("generator.weight", written)
            # Linear-attention blocks go through the V-head reorder and the log-scale A.
            self.assertIn("decoder.transformer_layers.0.linear_attn.A_log", written)
            self.assertEqual(config["training"]["quant_type"], "")
            self.assertIn("Conversion complete", stdout)
        finally:
            self._remove(output_dir)

    def test_extracted_tokenizer_uses_onmt_transforms(self):
        meta = decoder_meta(arch="llama")
        meta.tensors = [t for t in meta.tensors if "ssm_" not in t.name]
        meta._values["merges"] = ["h e", "l l"]
        meta._values["tokens"] = ["<unk>", "<s>", "</s>", "Ā", "h", "e"]
        meta._values["token_types"] = [2, 3, 3, 1, 1, 1]
        output_dir, _, _ = run_converter(meta)
        try:
            with open(os.path.join(output_dir, "bpe.model"), encoding="utf-8") as fh:
                self.assertEqual(fh.read().split("\n")[:3], ["v3;false;false;false;Ġ;Ġ", "h e", "l l"])
            config = self.read_config(output_dir)
            self.assertEqual(config["transforms"], ["onmt_tokenize", "filtertoolong"])
            onmt = config["transforms_configs"]["onmt_tokenize"]
            self.assertEqual(onmt["src_subword_type"], "bpe")
            self.assertTrue(onmt["gpt2_pretok"])
            self.assertEqual(config["pad_token"], DefaultTokens.PAD)
        finally:
            self._remove(output_dir)

    def test_hf_tokenizer_file_is_copied_into_the_output(self):
        source = tempfile.mkdtemp()
        try:
            with open(os.path.join(source, "tokenizer.json"), "w", encoding="utf-8") as fh:
                fh.write(EMBEDDED_TOKENIZER)
            meta = decoder_meta()
            output_dir, _, _ = run_converter(meta, hf_tokenizer=source)
            try:
                self.assertTrue(os.path.exists(os.path.join(output_dir, "tokenizer.json")))
                config = self.read_config(output_dir)
                self.assertEqual(config["transforms"], ["huggingface_tokenize"])
            finally:
                self._remove(output_dir)
        finally:
            self._remove(source)

    def test_missing_hf_tokenizer_path_is_rejected(self):
        meta = decoder_meta()
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                gguf_path="/nonexistent/decoder.gguf",
                output=os.path.join(directory, "model"),
                dtype="fp16",
                tokenizer="hf",
                hf_tokenizer=os.path.join(directory, "missing.json"),
                mmproj=None,
            )
            with patch.object(gguf_converter, "GGUFMetadata", lambda path: meta):
                with redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(ValueError, "must point to an existing tokenizer.json"):
                        gguf_converter.GGUFConverter.run(args)

    def test_vision_encoder_is_merged_and_configured(self):
        meta = decoder_meta()
        meta._values["hf_tokenizer_json"] = EMBEDDED_TOKENIZER
        output_dir, written, stdout = run_converter(meta, mmproj="/nonexistent/mmproj.gguf")
        try:
            config = self.read_config(output_dir)
            model = config["model"]
            self.assertEqual(model["adapter"], "qwen3_5vl")
            self.assertEqual(model["spatial_merge_size"], 2)
            self.assertEqual(model["encoder"]["encoder_type"], "vision")
            # The temporal patch slices are stacked into a Conv3d weight.
            self.assertEqual(tuple(written["encoder.patch_conv.weight"].shape), (8, 3, 2, 2, 2))
            self.assertIn("adapter.linear_fc1.weight", written)
            self.assertIn("encoder.transformer_layers.0.self_attn.linear_query.weight", written)
            self.assertIn("vision encoder entries", stdout)
        finally:
            self._remove(output_dir)

    @staticmethod
    def _remove(path):
        import shutil

        shutil.rmtree(path, ignore_errors=True)


class TestLinearAttnInference(unittest.TestCase):
    def test_metadata_values_win(self):
        cfg = _infer_linear_attn_config(decoder_meta(), frozenset({0}))
        self.assertEqual(cfg["linear_num_key_heads"], 2)
        self.assertEqual(cfg["linear_num_value_heads"], 4)
        self.assertEqual(cfg["linear_key_head_dim"], 4)
        self.assertEqual(cfg["linear_value_head_dim"], 8)  # inner_size / time_step_rank
        self.assertEqual(cfg["linear_conv_kernel_dim"], 4)
        self.assertEqual(cfg["layer_types"], ["linear_attention", "full_attention"])

    def test_shape_fallbacks_when_metadata_is_absent(self):
        meta = decoder_meta()
        for key in [key for key in meta._values if ".ssm." in key]:
            del meta._values[key]
        meta.tensors = [tensor("blk.0.ssm_a", f32((4,))), tensor("blk.0.ssm_conv1d.weight", f32((4, 48)))]
        cfg = _infer_linear_attn_config(meta, frozenset({0}))
        self.assertEqual(cfg["linear_num_value_heads"], 4)  # ssm_a shape[0]
        self.assertEqual(cfg["linear_conv_kernel_dim"], 4)  # conv1d shape[0]
        # conv_dim = key_dim * 2 + value_dim, with head_k_dim = head_v_dim
        self.assertEqual(cfg["linear_key_head_dim"], 128)  # head_v_dim default
        self.assertEqual(cfg["layer_types"], ["linear_attention", "full_attention"])

    def test_no_linear_block_yields_empty_config(self):
        self.assertEqual(_infer_linear_attn_config(decoder_meta(), frozenset()), {})


@unittest.skipUnless(HAS_PYONMTTOK, "pyonmttok not installed")
class TestExtractVocab(unittest.TestCase):
    def extract(self, merges, tokens, pad_id=None):
        values = decoder_values("llama")
        values.update({"merges": merges, "tokens": tokens, "pad_token_id": pad_id})
        meta = FakeMetadata(values, [], "llama")
        vocabs = {"specials": {}}
        with tempfile.TemporaryDirectory() as directory:
            src_vocab, basename, gpt2_pretok = _extract_vocab_from_gguf(meta, vocabs, directory)
            files = {}
            for name in os.listdir(directory):
                with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as fh:
                    files[name] = fh.read()
        return src_vocab, basename, gpt2_pretok, vocabs["specials"], files

    def test_merges_produce_a_gpt2_model_file(self):
        src_vocab, basename, gpt2_pretok, specials, files = self.extract(["h e", "l l"], ["<unk>", "<s>", "</s>", "Ā"])
        self.assertEqual(basename, "bpe.model")
        self.assertTrue(gpt2_pretok)
        self.assertEqual(files["bpe.model"], "v3;false;false;false;Ġ;Ġ\nh e\nl l\n")
        self.assertEqual(specials["pad_token"], DefaultTokens.PAD)  # Ā becomes the pad token
        self.assertEqual(specials["bos_token"], "<s>")

    def test_no_merges_leave_a_sentencepiece_placeholder(self):
        _, basename, gpt2_pretok, specials, files = self.extract([], ["<unk>", "<s>", "</s>", "a"], pad_id=3)
        self.assertEqual(basename, "sentencepiece.model")
        self.assertFalse(gpt2_pretok)
        self.assertEqual(files["sentencepiece.model"], "")
        self.assertEqual(specials["pad_token"], "a")

    def test_missing_tokens_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "no tokenizer.ggml.tokens"):
            self.extract([], [])


if __name__ == "__main__":
    unittest.main()
