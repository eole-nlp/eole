"""GGUF tensor mapping: mmproj vision encoder and shard-builder conventions."""

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from eole.bin.convert.convert_gguf import (
    GGUFClipMetadata,
    GGUFMetadata,
    _mmproj_to_eole_tensors,
    build_safetensors,
)

try:
    from gguf import GGMLQuantizationType as QT
    from gguf.quants import quantize

    HAS_GGUF = True
except ImportError:  # gguf is an optional dependency of the converter
    HAS_GGUF = False


def metadata(arch="llama", block_count=2, mtp=0, extra=None):
    values = {
        f"{arch}.block_count": block_count + mtp,
        f"{arch}.nextn_predict_layers": mtp,
        f"{arch}.embedding_length": 8,
        f"{arch}.attention.head_count": 2,
        f"{arch}.attention.head_count_kv": 1,
        f"{arch}.attention.key_length": 4,
        f"{arch}.feed_forward_length": 16,
        f"{arch}.rope.freq_base": 10000.0,
        f"{arch}.ssm.state_size": 4,
        f"{arch}.ssm.group_count": 1,
        f"{arch}.ssm.time_step_rank": 2,
        f"{arch}.ssm.inner_size": 8,
        f"{arch}.ssm.conv_kernel": 4,
    }
    values.update(extra or {})
    meta = GGUFMetadata.__new__(GGUFMetadata)
    meta._scalar = lambda key, default=None: values.get(key, default)
    meta._str = lambda key, default=None: arch if key == "general.architecture" else default
    meta._get_field = lambda key: None
    meta._reader = SimpleNamespace(tensors=[])
    return meta


def tensor(name, data, tensor_type=None):
    if tensor_type is None:
        tensor_type = SimpleNamespace(name="F32", value=0)
    return SimpleNamespace(name=name, tensor_type=tensor_type, data=data, shape=tuple(data.shape))


def f32(shape, value=1.0):
    return np.full(shape, value, dtype=np.float32)


def clip_metadata(tensors):
    meta = GGUFClipMetadata.__new__(GGUFClipMetadata)
    meta._reader = SimpleNamespace(tensors=tensors)
    meta._scalar = lambda key, default=None: default
    meta._str = lambda key, default=None: default
    meta._get_field = lambda key: None
    return meta


def build(meta, **options):
    options.setdefault("target_dtype", torch.float32)
    with tempfile.TemporaryDirectory() as directory:
        return build_safetensors(meta, directory, **options)


# llama.cpp writes V heads in tiled order: [K0v0, K1v0, …, K0v1, K1v1, …].
# These helpers produce that layout from the grouped (HF/eole) order so the
# converter's inverse can be checked against it.
def tiled_1d(grouped, num_k_heads, num_v_per_k):
    return torch.as_tensor(grouped).view(num_k_heads, num_v_per_k).permute(1, 0).reshape(-1)


def tiled_rows(grouped, num_k_heads, num_v_per_k, head_dim):
    rows = num_k_heads * num_v_per_k * head_dim
    return (
        torch.as_tensor(grouped).reshape(num_k_heads, num_v_per_k, head_dim, -1).permute(1, 0, 2, 3).reshape(rows, -1)
    )


def tiled_cols(grouped, num_k_heads, num_v_per_k):
    grouped = torch.as_tensor(grouped)
    n_rows, total_cols = grouped.shape
    cols_per_v_head = total_cols // (num_k_heads * num_v_per_k)
    return (
        grouped.view(n_rows, num_k_heads, num_v_per_k, cols_per_v_head).permute(0, 2, 1, 3).reshape(n_rows, total_cols)
    )


class TestMMProjMapping(unittest.TestCase):
    """``_mmproj_to_eole_tensors`` maps clip GGUF names onto encoder/adapter ones."""

    def convert(self, tensors, dtype=torch.float32):
        return _mmproj_to_eole_tensors(clip_metadata(tensors), dtype)

    def test_tensors_outside_the_blocks_keep_their_eole_names(self):
        written, skipped = self.convert(
            [
                tensor("v.patch_embd.bias", f32((8,))),
                tensor("v.position_embd.weight", f32((4, 8))),
                tensor("v.post_ln.weight", f32((8,))),
                tensor("v.post_ln.bias", f32((8,))),
                tensor("mm.0.weight", f32((16, 8))),
                tensor("mm.0.bias", f32((16,))),
                tensor("mm.2.weight", f32((8, 16))),
                tensor("mm.2.bias", f32((8,))),
            ]
        )
        self.assertEqual(skipped, [])
        self.assertEqual(
            sorted(written),
            sorted(
                [
                    "adapter.linear_fc1.bias",
                    "adapter.linear_fc1.weight",
                    "adapter.linear_fc2.bias",
                    "adapter.linear_fc2.weight",
                    "adapter.norm.bias",
                    "adapter.norm.weight",
                    "encoder.patch_conv.bias",
                    "encoder.pos_embed.weight",
                ]
            ),
        )
        self.assertEqual(tuple(written["adapter.linear_fc1.weight"].shape), (16, 8))

    def test_position_embedding_spellings_collapse_to_one_key(self):
        for spelling in ("v.position_embd.weight", "v.position_embed.weight"):
            with self.subTest(spelling=spelling):
                written, _ = self.convert([tensor(spelling, f32((4, 8)))])
                self.assertEqual(sorted(written), ["encoder.pos_embed.weight"])

    def test_block_tensors_and_fused_qkv_split(self):
        qkv = np.arange(24 * 3, dtype=np.float32).reshape(24, 3)
        written, skipped = self.convert(
            [
                tensor("v.blk.1.attn_qkv.weight", qkv),
                tensor("v.blk.1.attn_qkv.bias", np.arange(24, dtype=np.float32)),
                tensor("v.blk.1.attn_out.weight", f32((8, 8))),
                tensor("v.blk.1.ffn_up.weight", f32((16, 8))),
                tensor("v.blk.1.ffn_down.weight", f32((8, 16))),
                tensor("v.blk.1.ln1.weight", f32((8,))),
                tensor("v.blk.1.ln2.bias", f32((8,))),
            ]
        )
        prefix = "encoder.transformer_layers.1."
        self.assertEqual(skipped, [])
        # The fused QKV projection is cut into thirds along dim 0.
        self.assertTrue(torch.equal(written[prefix + "self_attn.linear_query.weight"], torch.from_numpy(qkv[:8])))
        self.assertTrue(torch.equal(written[prefix + "self_attn.linear_keys.weight"], torch.from_numpy(qkv[8:16])))
        self.assertTrue(torch.equal(written[prefix + "self_attn.linear_values.weight"], torch.from_numpy(qkv[16:])))
        self.assertEqual(tuple(written[prefix + "self_attn.linear_query.bias"].shape), (8,))
        self.assertEqual(tuple(written[prefix + "self_attn.final_linear.weight"].shape), (8, 8))
        # ffn_up is the only MLP projection, so it fills the fused gate_up_proj.
        self.assertEqual(tuple(written[prefix + "mlp.gate_up_proj.weight"].shape), (16, 8))
        self.assertEqual(tuple(written[prefix + "mlp.down_proj.weight"].shape), (8, 16))
        self.assertIn(prefix + "input_layernorm.weight", written)
        self.assertIn(prefix + "post_attention_layernorm.bias", written)

    def test_unrecognised_tensors_are_skipped_not_written(self):
        written, skipped = self.convert(
            [
                tensor("v.something_else.weight", f32((2,))),
                tensor("v.blk.0.unknown.weight", f32((2,))),
                tensor("v.blk.0.ln.weight", f32((8,))),
            ]
        )
        self.assertEqual(skipped, ["v.something_else.weight", "v.blk.0.unknown.weight"])
        self.assertEqual(sorted(written), ["encoder.transformer_layers.0.input_layernorm.weight"])

    def test_patch_conv_stacks_temporal_slices_only_when_both_exist(self):
        first = f32((8, 3, 2, 2), value=1.0)
        second = f32((8, 3, 2, 2), value=2.0)

        written, _ = self.convert([tensor("v.patch_embd.weight", first), tensor("v.patch_embd.weight.1", second)])
        stacked = written["encoder.patch_conv.weight"]
        self.assertEqual(tuple(stacked.shape), (8, 3, 2, 2, 2))  # Conv3d: (out, in, depth, kH, kW)
        self.assertTrue(torch.equal(stacked[:, :, 0], torch.from_numpy(first)))
        self.assertTrue(torch.equal(stacked[:, :, 1], torch.from_numpy(second)))

        written, _ = self.convert([tensor("v.patch_embd.weight", first)])
        self.assertEqual(tuple(written["encoder.patch_conv.weight"].shape), (8, 3, 2, 2))

        written, _ = self.convert([tensor("v.patch_embd.weight.1", second)])
        self.assertNotIn("encoder.patch_conv.weight", written)

    def test_bf16_storage_is_reinterpreted_before_casting(self):
        values = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        bf16 = (values.view(np.uint32) >> 16).astype(np.uint16)
        raw = bf16.view(np.uint8).reshape(2, 4)
        written, _ = self.convert([tensor("mm.0.weight", raw, SimpleNamespace(name="BF16", value=30))])
        self.assertTrue(torch.equal(written["adapter.linear_fc1.weight"], torch.from_numpy(values).reshape(2, 2)))

    @unittest.skipUnless(HAS_GGUF, "gguf not installed")
    def test_quantized_vision_tensor_is_dequantized_to_float(self):
        source = np.full((8, 32), 0.5, dtype=np.float32)
        written, _ = self.convert([tensor("mm.0.weight", quantize(source, QT.Q8_0), QT.Q8_0)])
        fc1 = written["adapter.linear_fc1.weight"]
        self.assertEqual(tuple(fc1.shape), (8, 32))
        self.assertTrue(fc1.is_floating_point())
        self.assertLess(float((fc1 - torch.from_numpy(source)).abs().max()), 0.01)

    @unittest.skipUnless(HAS_GGUF, "gguf not installed")
    def test_undecodable_quantized_vision_tensor_is_reported(self):
        broken = np.zeros((4, 3), dtype=np.uint8)  # not a whole number of Q4_0 blocks
        with self.assertRaisesRegex(RuntimeError, "could not be dequantized"):
            self.convert([tensor("mm.0.weight", broken, QT.Q4_0)])


class TestLinearAttentionVHeadReorder(unittest.TestCase):
    """The shard builder undoes llama.cpp's grouped -> tiled V head swap."""

    NUM_K_HEADS = 2
    NUM_V_PER_K = 2
    HEAD_K_DIM = 4
    HEAD_V_DIM = 8

    def qwen_meta(self, num_v_heads=None):
        num_v_heads = self.NUM_K_HEADS * self.NUM_V_PER_K if num_v_heads is None else num_v_heads
        return metadata(
            arch="qwen35",
            extra={
                "qwen35.ssm.state_size": self.HEAD_K_DIM,
                "qwen35.ssm.group_count": self.NUM_K_HEADS,
                "qwen35.ssm.time_step_rank": num_v_heads,
                "qwen35.ssm.inner_size": self.HEAD_V_DIM * num_v_heads,
            },
        )

    def convert(self, tensors, meta=None):
        meta = self.qwen_meta() if meta is None else meta
        meta._reader.tensors = tensors
        written, _ = build(meta, linear_blocks=frozenset({0}))
        return written

    def test_a_log_and_dt_bias_are_regrouped(self):
        grouped = torch.tensor([-1.0, -2.0, -3.0, -4.0])
        tiled = tiled_1d(grouped, self.NUM_K_HEADS, self.NUM_V_PER_K).numpy().copy()
        written = self.convert([tensor("blk.0.ssm_a", tiled), tensor("blk.0.ssm_dt.bias", tiled)])
        prefix = "decoder.transformer_layers.0.linear_attn."
        # A_log additionally recovers the log scale llama.cpp replaced with -exp(A).
        self.assertTrue(torch.allclose(written[prefix + "A_log"], torch.log(-grouped)))
        self.assertTrue(torch.allclose(written[prefix + "dt_bias"], grouped))

    def test_fused_qkv_only_regroups_the_value_rows(self):
        qk_rows = self.NUM_K_HEADS * self.HEAD_K_DIM * 2
        value_rows = self.NUM_K_HEADS * self.NUM_V_PER_K * self.HEAD_V_DIM
        hidden = 4
        grouped = torch.arange(qk_rows + value_rows, dtype=torch.float32).repeat_interleave(hidden).reshape(-1, hidden)
        stored = torch.cat(
            [
                grouped[:qk_rows],
                tiled_rows(grouped[qk_rows:], self.NUM_K_HEADS, self.NUM_V_PER_K, self.HEAD_V_DIM),
            ]
        )
        written = self.convert([tensor("blk.0.attn_qkv.weight", stored.numpy().copy())])
        self.assertTrue(torch.equal(written["decoder.transformer_layers.0.linear_attn.in_proj_qkv.weight"], grouped))

    def test_conv1d_only_regroups_the_value_channels(self):
        qk_rows = self.NUM_K_HEADS * self.HEAD_K_DIM * 2
        value_rows = self.NUM_K_HEADS * self.NUM_V_PER_K * self.HEAD_V_DIM
        kernel = 4
        grouped = torch.arange(qk_rows + value_rows, dtype=torch.float32).repeat_interleave(kernel).reshape(-1, kernel)
        stored = torch.cat(
            [
                grouped[:qk_rows],
                tiled_rows(grouped[qk_rows:], self.NUM_K_HEADS, self.NUM_V_PER_K, self.HEAD_V_DIM),
            ]
        )
        written = self.convert([tensor("blk.0.ssm_conv1d.weight", stored.numpy().copy())])
        # nn.Conv1d gains its groups dimension after the reorder.
        conv1d = written["decoder.transformer_layers.0.linear_attn.conv1d.weight"]
        self.assertEqual(tuple(conv1d.shape), (qk_rows + value_rows, 1, kernel))
        self.assertTrue(torch.equal(conv1d.squeeze(1), grouped))

    def test_out_proj_regroups_its_columns(self):
        hidden = 4
        value_dim = self.NUM_K_HEADS * self.NUM_V_PER_K * self.HEAD_V_DIM
        grouped = torch.arange(hidden * value_dim, dtype=torch.float32).reshape(hidden, value_dim)
        stored = tiled_cols(grouped, self.NUM_K_HEADS, self.NUM_V_PER_K)
        written = self.convert([tensor("blk.0.ssm_out.weight", stored.numpy().copy())])
        self.assertTrue(torch.equal(written["decoder.transformer_layers.0.linear_attn.out_proj.weight"], grouped))

    def test_equal_head_counts_leave_tensors_untouched(self):
        meta = self.qwen_meta(num_v_heads=self.NUM_K_HEADS)
        values = np.array([-1.0, -2.0], dtype=np.float32)
        written = self.convert([tensor("blk.0.ssm_a", values.copy())], meta=meta)
        self.assertTrue(
            torch.allclose(
                written["decoder.transformer_layers.0.linear_attn.A_log"], torch.log(torch.from_numpy(-values))
            )
        )


class TestShardBuilderConventions(unittest.TestCase):
    """Weight conventions llama.cpp writes away are restored before saving."""

    def test_gemma_norm_weights_drop_the_llama_cpp_plus_one(self):
        meta = metadata(arch="gemma3", extra={"gemma3.ssm.group_count": 2, "gemma3.ssm.time_step_rank": 2})
        meta._reader.tensors = [
            tensor("blk.0.attn_norm.weight", f32((8,), value=2.0)),
            tensor("blk.0.ssm_norm.weight", f32((8,), value=2.0)),
        ]
        written, _ = build(meta, linear_blocks=frozenset({0}))
        prefix = "decoder.transformer_layers.0."
        self.assertTrue(torch.equal(written[prefix + "input_layernorm.weight"], torch.full((8,), 1.0)))
        # RMSNormGated inside linear_attn was never shifted, so it keeps its values.
        self.assertTrue(torch.equal(written[prefix + "linear_attn.norm.weight"], torch.full((8,), 2.0)))

    def test_a_log_log_scale_and_conv1d_groups_are_restored(self):
        meta = metadata(arch="qwen35", extra={"qwen35.ssm.group_count": 2, "qwen35.ssm.time_step_rank": 2})
        meta._reader.tensors = [
            tensor("blk.0.ssm_a", np.array([-1.0, -3.0], dtype=np.float32)),
            tensor("blk.0.ssm_conv1d.weight", np.arange(8, dtype=np.float32).reshape(2, 4)),
        ]
        written, _ = build(meta, linear_blocks=frozenset({0}))
        prefix = "decoder.transformer_layers.0.linear_attn."
        self.assertTrue(torch.allclose(written[prefix + "A_log"], torch.log(torch.tensor([1.0, 3.0]))))
        self.assertEqual(tuple(written[prefix + "conv1d.weight"].shape), (2, 1, 4))

    def test_extra_tensors_are_merged_into_the_shard(self):
        meta = metadata()
        meta._reader.tensors = [tensor("blk.0.attn_norm.weight", f32((8,)))]
        extra = {"encoder.patch_conv.bias": torch.zeros(8, dtype=torch.float32)}
        written, _ = build(meta, extra_tensors=extra)
        self.assertIn("encoder.patch_conv.bias", written)
        self.assertIn("decoder.transformer_layers.0.input_layernorm.weight", written)

    @unittest.skipUnless(HAS_GGUF, "gguf not installed")
    def test_quantized_weight_keeps_packed_bytes_and_gains_a_qtype_scalar(self):
        source = np.full((8, 32), 0.5, dtype=np.float32)
        meta = metadata()
        meta._reader.tensors = [
            tensor("blk.0.attn_q.weight", quantize(source, QT.Q8_0), QT.Q8_0),
            tensor("token_embd.weight", quantize(source, QT.Q8_0), QT.Q8_0),
        ]
        written, _ = build(meta)
        prefix = "decoder.transformer_layers.0.self_attn.linear_query."
        self.assertEqual(written[prefix + "weight"].dtype, torch.uint8)
        self.assertEqual(int(written[prefix + "gguf_qtype"]), int(QT.Q8_0.value))
        # nn.Embedding cannot hold packed data, so it is dequantized and gets no scalar.
        self.assertTrue(written["tgt_emb.embeddings.weight"].is_floating_point())
        self.assertNotIn("tgt_emb.embeddings.gguf_qtype", written)

    @unittest.skipUnless(HAS_GGUF, "gguf not installed")
    def test_generator_stays_packed_unless_a_vision_encoder_is_written(self):
        source = np.full((8, 32), 0.5, dtype=np.float32)

        def convert(has_vision_encoder):
            meta = metadata()
            meta._reader.tensors = [tensor("output.weight", quantize(source, QT.Q8_0), QT.Q8_0)]
            written, _ = build(meta, has_vision_encoder=has_vision_encoder)
            return written

        text_only = convert(False)
        self.assertEqual(text_only["generator.weight"].dtype, torch.uint8)
        self.assertIn("generator.gguf_qtype", text_only)

        vlm = convert(True)
        self.assertTrue(vlm["generator.weight"].is_floating_point())
        self.assertNotIn("generator.gguf_qtype", vlm)


if __name__ == "__main__":
    unittest.main()
