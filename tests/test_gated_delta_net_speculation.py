import unittest
from unittest.mock import patch

import pytest
import torch

from eole.config.models import TransformerDecoderConfig
from eole.modules.gdn import kernels
from eole.modules.gdn.gated_delta_net import GatedDeltaNet


class TestGatedDeltaNetSpeculation(unittest.TestCase):
    def _new_layer(self, kernel=3):
        config = TransformerDecoderConfig(
            decoder_type="transformer",
            layers=2,
            hidden_size=16,
            heads=2,
            transformer_ff=32,
            linear_conv_kernel_dim=kernel,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
        )
        layer = GatedDeltaNet(config, layer_idx=0)
        for module in (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a, layer.out_proj):
            module.reset_parameters()
        return layer

    def _init_state(self, layer, batch=1):
        layer.conv_state = torch.randn(batch, layer.conv_dim, layer.conv_kernel_size)
        layer.recurrent_state = torch.randn(
            batch,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
        )

    def test_cached_prefill_chunks_preserve_convolution_history(self):
        torch.manual_seed(41)
        full = self._new_layer()
        chunked = self._new_layer()
        chunked.load_state_dict(full.state_dict())
        self._init_state(full)
        chunked.conv_state = full.conv_state.clone()
        chunked.recurrent_state = full.recurrent_state.clone()
        inputs = torch.randn(1, 9, full.hidden_size)
        expected = full(inputs)
        actual = torch.cat([chunked(part) for part in inputs.split(3, dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(chunked.conv_state, full.conv_state)
        torch.testing.assert_close(chunked.recurrent_state, full.recurrent_state, atol=1e-5, rtol=1e-5)

    def test_grouped_row_prefixes_match_sequential_state(self):
        torch.manual_seed(42)
        for counts in ([0, 1, 3], [1, 2, 3], [0, 0, 0], [3, 3, 3]):
            references, batched = [], []
            for _ in range(2):
                layer = self._new_layer()
                self._init_state(layer, batch=3)
                copy = self._new_layer()
                copy.load_state_dict(layer.state_dict())
                copy.conv_state = layer.conv_state.clone()
                copy.recurrent_state = layer.recurrent_state.clone()
                references.append(layer)
                batched.append(copy)
            inputs = torch.randn(3, 3, references[0].hidden_size)
            for layer in batched:
                layer.begin_speculation(3)
                layer(inputs)
                layer.end_speculation()
            GatedDeltaNet.commit_speculation_group(batched, counts)
            for reference, actual in zip(references, batched):
                for row, count in enumerate(counts):
                    original_conv, original_recurrent = reference.conv_state, reference.recurrent_state
                    reference.conv_state = original_conv[row : row + 1]
                    reference.recurrent_state = original_recurrent[row : row + 1]
                    for token in inputs[row : row + 1, :count].split(1, dim=1):
                        reference(token)
                    reference.conv_state, reference.recurrent_state = original_conv, original_recurrent
                torch.testing.assert_close(actual.conv_state, reference.conv_state, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(actual.recurrent_state, reference.recurrent_state, atol=1e-5, rtol=1e-5)

    def test_commit_full_chunk_matches_sequential_decode(self):
        torch.manual_seed(41)
        sequential = self._new_layer()
        speculative = self._new_layer()
        speculative.load_state_dict(sequential.state_dict())
        self._init_state(sequential)
        speculative.conv_state = sequential.conv_state.clone()
        speculative.recurrent_state = sequential.recurrent_state.clone()
        inputs = torch.randn(1, 3, sequential.hidden_size)

        expected = torch.cat([sequential(inputs[:, i : i + 1]) for i in range(3)], dim=1)
        speculative.begin_speculation(inputs.size(1))
        actual = speculative(inputs)
        speculative.end_speculation()
        speculative.commit_speculation(3)

        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(speculative.conv_state, sequential.conv_state, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(speculative.recurrent_state, sequential.recurrent_state, atol=1e-5, rtol=1e-5)

    def test_partial_commit_matches_sequential_prefix(self):
        torch.manual_seed(43)
        sequential = self._new_layer()
        speculative = self._new_layer()
        speculative.load_state_dict(sequential.state_dict())
        self._init_state(sequential)
        speculative.conv_state = sequential.conv_state.clone()
        speculative.recurrent_state = sequential.recurrent_state.clone()
        inputs = torch.randn(1, 3, sequential.hidden_size)

        expected = torch.cat([sequential(inputs[:, i : i + 1]) for i in range(2)], dim=1)
        speculative.begin_speculation(inputs.size(1))
        actual = speculative(inputs)
        speculative.end_speculation()
        speculative.commit_speculation(2)

        torch.testing.assert_close(actual[:, :2], expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(speculative.conv_state, sequential.conv_state, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(speculative.recurrent_state, sequential.recurrent_state, atol=1e-5, rtol=1e-5)

    def test_grouped_partial_commit_matches_independent_commits(self):
        torch.manual_seed(47)
        sequential_layers = [self._new_layer(), self._new_layer()]
        speculative_layers = [self._new_layer(), self._new_layer()]
        inputs = [torch.randn(1, 3, layer.hidden_size) for layer in sequential_layers]

        for sequential, speculative in zip(sequential_layers, speculative_layers):
            speculative.load_state_dict(sequential.state_dict())
            self._init_state(sequential)
            speculative.conv_state = sequential.conv_state.clone()
            speculative.recurrent_state = sequential.recurrent_state.clone()

        for layer, layer_inputs in zip(sequential_layers, inputs):
            for index in range(2):
                layer(layer_inputs[:, index : index + 1])

        for layer, layer_inputs in zip(speculative_layers, inputs):
            layer.begin_speculation(layer_inputs.size(1))
            layer(layer_inputs)
            layer.end_speculation()

        GatedDeltaNet.commit_speculation_group(speculative_layers, 2)

        for sequential, speculative in zip(sequential_layers, speculative_layers):
            torch.testing.assert_close(speculative.conv_state, sequential.conv_state, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(speculative.recurrent_state, sequential.recurrent_state, atol=1e-5, rtol=1e-5)

    def test_speculative_buffers_follow_state_dtype(self):
        layer = self._new_layer()
        self._init_state(layer)
        layer.begin_speculation(3)
        layer.end_speculation()
        layer.conv_state = layer.conv_state.bfloat16()
        layer.recurrent_state = layer.recurrent_state.bfloat16()
        layer.begin_speculation(3)
        self.assertEqual(layer._spec_buffers["query"].dtype, torch.bfloat16)
        self.assertEqual(layer._spec_buffers["conv_extended"].dtype, torch.bfloat16)
        self.assertEqual(layer._spec_buffers["final_recurrent_state"].dtype, torch.bfloat16)
        layer.end_speculation()

    def test_short_convolution_matches_grouped_convolution(self):
        torch.manual_seed(61)
        for dtype in (torch.float32, torch.bfloat16):
            for kernel in (2, 3, 4):
                layer = self._new_layer(kernel).to(dtype)
                channels = layer.conv_dim
                for tokens in (2, 3, 4):
                    inputs = torch.randn(2, channels, kernel + tokens, dtype=dtype)
                    for bias in (None, torch.nn.Parameter(torch.randn(channels, dtype=dtype))):
                        layer.conv1d.bias = bias
                        expected = torch.nn.functional.silu(
                            torch.nn.functional.conv1d(inputs, layer.conv1d.weight, bias, groups=channels)[:, :, 1:]
                        )
                        actual = layer._verify_conv(inputs[:, :, kernel:], inputs)
                        tolerance = 1e-6 if dtype == torch.float32 else 0.008
                        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)

    @pytest.mark.gpu
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.inference_mode()
    def test_verifier_conv_matches_decode_without_mutating_history(self):
        torch.manual_seed(181)
        layer = self._new_layer().cuda().bfloat16().eval()
        history = torch.randn(2, layer.conv_dim, layer.conv_kernel_size, device="cuda", dtype=torch.bfloat16)
        inputs = torch.randn(2, 4, layer.conv_dim, device="cuda", dtype=history.dtype).transpose(1, 2)
        extended = torch.cat((history, inputs), dim=-1)
        cache = history.clone()
        rows = [
            layer._causal_conv1d_update(
                row.contiguous(), cache, layer.conv1d.weight.squeeze(1), layer.conv1d.bias, "silu"
            )
            for row in inputs.split(1, dim=2)
        ]
        for fn in (layer._verify_conv, torch.compile(layer._verify_conv, fullgraph=True)):
            actual = fn(inputs, extended)
            torch.testing.assert_close(actual, torch.cat(rows, 2), atol=0, rtol=0)
            torch.testing.assert_close(extended, torch.cat((history, inputs), dim=-1), atol=0, rtol=0)

    @torch.inference_mode()
    def test_bfloat16_partial_commit_matches_single_token_cache(self):
        torch.manual_seed(173)
        for count in (2, 3):
            layer = self._new_layer().bfloat16().eval()
            self._init_state(layer)
            layer.conv_state = layer.conv_state.bfloat16()
            layer.recurrent_state = layer.recurrent_state.bfloat16()
            reference = self._new_layer().bfloat16().eval()
            reference.load_state_dict(layer.state_dict())
            reference.conv_state = layer.conv_state.clone()
            reference.recurrent_state = layer.recurrent_state.clone()
            inputs = torch.randn(1, 3, layer.hidden_size, dtype=torch.bfloat16)
            layer.begin_speculation(3)
            layer(inputs)
            layer.end_speculation()
            GatedDeltaNet.commit_speculation_group([layer], count)
            for row in inputs[:, :count].split(1, dim=1):
                reference(row)
            torch.testing.assert_close(layer.conv_state, reference.conv_state, atol=0, rtol=0)
            torch.testing.assert_close(layer.recurrent_state, reference.recurrent_state, atol=0, rtol=0)

    @pytest.mark.gpu
    @unittest.skipUnless(
        torch.cuda.is_available() and kernels.fused_recurrent_gated_delta_rule, "CUDA and FLA required"
    )
    @torch.inference_mode()
    def test_cuda_verifier_recurrence_matches_decode(self):
        torch.manual_seed(101)
        batch, steps, heads, dim = 2, 4, 3, 128
        shape = (batch, steps, heads)

        def rand(*dims):
            return torch.randn(*dims, dtype=torch.bfloat16, device="cuda")

        q, k, v = rand(*shape, dim), rand(*shape, dim), rand(*shape, dim)
        g, beta = -torch.rand(*shape, device="cuda"), rand(*shape).sigmoid()
        initial = rand(batch, heads, dim, dim)
        state = initial.clone()
        expected = []

        def run(q, k, v, g, beta, cache):
            return kernels._recurrent_gated_delta_rule_dispatch(
                q, k, v, g, beta, initial_state=cache, output_final_state=True, use_qk_l2norm_in_kernel=True
            )

        for i in range(steps):
            row = [x[:, i : i + 1].contiguous() for x in (q, k, v, g, beta)]
            output, state = run(*row, state)
            expected.append(output)
            state = state.to(initial.dtype)
        for fn in (run, torch.compile(run, fullgraph=True)):
            actual, final = fn(q, k, v, g, beta, initial)
            torch.testing.assert_close(actual, torch.cat(expected, 1), atol=0, rtol=0)
            torch.testing.assert_close(final, state, atol=0, rtol=0)

    def test_grouped_commit_preserves_bfloat16_states(self):
        torch.manual_seed(59)
        for count in (1, 2, 3):
            layers = [self._new_layer().bfloat16(), self._new_layer().bfloat16()]
            references = [self._new_layer().bfloat16(), self._new_layer().bfloat16()]
            for layer, reference in zip(layers, references):
                reference.load_state_dict(layer.state_dict())
                self._init_state(layer)
                layer.conv_state = layer.conv_state.bfloat16()
                layer.recurrent_state = layer.recurrent_state.bfloat16()
                reference.conv_state = layer.conv_state.clone()
                reference.recurrent_state = layer.recurrent_state.clone()
                inputs = torch.randn(1, 3, layer.hidden_size, dtype=torch.bfloat16)
                for candidate in (layer, reference):
                    candidate.begin_speculation(3)
                    candidate(inputs)
                    candidate.end_speculation()
                reference.commit_speculation(count)
            GatedDeltaNet.commit_speculation_group(layers, count)
            for layer, reference in zip(layers, references):
                torch.testing.assert_close(layer.conv_state, reference.conv_state, atol=0, rtol=0)
                torch.testing.assert_close(layer.recurrent_state, reference.recurrent_state, atol=0, rtol=0)

    def test_grouped_full_commit_does_not_pack_states(self):
        torch.manual_seed(51)
        layers = [self._new_layer(), self._new_layer()]
        expected = []
        for layer in layers:
            self._init_state(layer)
            layer.begin_speculation(3)
            layer(torch.randn(1, 3, layer.hidden_size))
            layer.end_speculation()
            expected.append(layer._spec_buffers["final_recurrent_state"].clone())
        with patch("torch.cat", side_effect=AssertionError("full commit must not pack")):
            GatedDeltaNet.commit_speculation_group(layers, 3)
        for layer, state in zip(layers, expected):
            torch.testing.assert_close(layer.recurrent_state, state, atol=0, rtol=0)

    def test_replay_buffers_are_reused_for_different_prefix_lengths(self):
        torch.manual_seed(53)
        layers = [self._new_layer(), self._new_layer()]
        references = [self._new_layer(), self._new_layer()]
        for layer, reference in zip(layers, references):
            reference.load_state_dict(layer.state_dict())
            self._init_state(layer)
            reference.conv_state = layer.conv_state.clone()
            reference.recurrent_state = layer.recurrent_state.clone()
        pointers = None
        for count in (1, 2, 1):
            for layer, reference in zip(layers, references):
                inputs = torch.randn(1, 3, layer.hidden_size)
                for index in range(count):
                    reference(inputs[:, index : index + 1])
                layer.begin_speculation(3)
                layer(inputs)
                layer.end_speculation()
            GatedDeltaNet.commit_speculation_group(layers, count)
            current = {name: buffer.data_ptr() for name, buffer in layers[0]._spec_replay_buffers.items()}
            if pointers is not None:
                self.assertEqual(current, pointers)
            pointers = current
            for layer, reference in zip(layers, references):
                torch.testing.assert_close(layer.conv_state, reference.conv_state)
                torch.testing.assert_close(layer.recurrent_state, reference.recurrent_state, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
