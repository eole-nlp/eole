"""Native FP4 products are checked against independently dequantized W4A4 math."""

import unittest

import pytest
import torch
import torch.nn.functional as F

from eole.modules.moe.block_float_experts import BlockFloatExpertWeight


def reference_quantize(x):
    """Fouroversix-MAE quantization using ordinary Torch and an E2M1 lookup."""
    x = x.float()
    amax = x.abs().amax(-1, keepdim=True)
    encoder = (1536 / amax).clamp(max=torch.finfo(torch.float32).max)
    decoder = 1 / encoder
    outer = amax / 1536
    blocks = x.unflatten(-1, (-1, 16))
    maximum = blocks.abs().amax(-1)
    levels = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    index = torch.arange(8, device=x.device)
    priority = index + (index % 2) * 8  # Nearest-even E2M1 ties.
    candidates = []
    for divisor in (6, 4):
        scales = (maximum * (encoder / divisor)).clamp(max=448).to(torch.float8_e4m3fn).float()
        inverse = (1 / (scales * decoder)).clamp(max=torch.finfo(torch.float32).max)
        scaled = blocks * inverse[..., None]
        distances = (scaled.abs()[..., None] - levels).abs()
        tied = distances == distances.amin(-1, keepdim=True)
        code = torch.where(tied, priority, 100).argmin(-1)
        code = code + torch.signbit(scaled).long() * 8
        values = levels[code & 7] * torch.where(code < 8, 1, -1)
        decoded = values * scales[..., None] * outer[..., None]
        # Match the reference pairwise reconstruction-error reduction.
        error = (decoded - blocks).abs()
        for _ in range(4):
            error = error.unflatten(-1, (-1, 2)).sum(-1)
        candidates.append((code, scales, decoded, error.squeeze(-1)))
    choose4 = candidates[1][3] < candidates[0][3]
    codes = torch.where(choose4[..., None], candidates[1][0], candidates[0][0]).flatten(-2)
    scales = torch.where(choose4, candidates[1][1], candidates[0][1]).to(torch.float8_e4m3fn)
    decoded = torch.where(choose4[..., None], candidates[1][2], candidates[0][2]).flatten(-2)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, scales, outer.squeeze(-1), decoded


class TestNativeFP4Config(unittest.TestCase):
    def test_native_backend_rejects_cpu_instead_of_silently_falling_back(self):
        from tests.test_inkling2 import _tiny_decoder

        with self.assertRaisesRegex(ValueError, "Blackwell CUDA"):
            _tiny_decoder(expert_backend="native_fp4")


@pytest.mark.gpu
@pytest.mark.gpu_optional
@unittest.skipUnless(
    torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12,
    "requires Blackwell CUDA native FP4 instructions",
)
class TestNativeFP4MoE(unittest.TestCase):
    @torch.inference_mode()
    def test_quantization_matches_reference_with_zero_and_non_power_of_two_rows(self):
        from eole.triton.nvfp4_moe import quantize_rows

        rng = torch.Generator(device="cuda").manual_seed(41)
        for width in (96, 2304):
            with self.subTest(width=width):
                x = torch.randn((8, width), device="cuda", dtype=torch.bfloat16, generator=rng)
                x[0].zero_()
                x[1].mul_(1e-5)
                x[2].mul_(1e5)
                actual = quantize_rows(x)
                expected = reference_quantize(x)
                actual_codes = torch.stack((actual[0] & 15, actual[0] >> 4), -1).flatten(-2)
                expected_codes = torch.stack((expected[0] & 15, expected[0] >> 4), -1).flatten(-2)
                differences = actual_codes != expected_codes
                if differences.any():
                    # Torch reciprocal/division and div.rn can land on opposite
                    # sides of an E2M1 midpoint by one FP32 ULP. Permit only
                    # adjacent codes at an independently checked exact midpoint.
                    scale = actual[1].double().repeat_interleave(16, -1) * actual[2].double()[:, None]
                    normalized = x.double().abs() / scale
                    midpoints = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]).double()
                    distance = (normalized[..., None] - midpoints).abs().amin(-1)
                    self.assertTrue((distance[differences] < 1e-5).all())
                    self.assertTrue(
                        ((actual_codes[differences].int() - expected_codes[differences].int()).abs() == 1).all()
                    )
                torch.testing.assert_close(actual[1].view(torch.uint8), expected[1].view(torch.uint8), rtol=0, atol=0)
                torch.testing.assert_close(actual[2], expected[2], rtol=1e-7, atol=0)
                self.assertTrue(actual[2].isfinite().all())
        with self.assertRaisesRegex(ValueError, "divisible by 16"):
            quantize_rows(x[:, :15])

    @torch.inference_mode()
    def test_batched_routing_matches_reference_and_breaks_ties_consistently(self):
        from eole.triton.looped_decode import fused_route_batch

        torch.manual_seed(51)
        x = torch.randn((8, 2304), device="cuda", dtype=torch.bfloat16)
        router = torch.randn((9, 2304), device="cuda") * 0.01
        correction = torch.randn((9,), device="cuda") * 0.01
        weights, indices = fused_route_batch(x, router, correction, 2, 8.0)
        scores = F.linear(x.float(), router).sigmoid()
        expected_indices = (scores + correction).topk(2, dim=-1).indices
        expected_weights = scores.gather(-1, expected_indices)
        expected_weights *= 8 / expected_weights.sum(-1, keepdim=True)
        torch.testing.assert_close(indices.long(), expected_indices)
        torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=1e-6)
        _, tied = fused_route_batch(torch.zeros_like(x), torch.zeros_like(router), torch.zeros_like(correction), 2, 1.0)
        torch.testing.assert_close(tied, torch.tensor([[0, 1]], device="cuda", dtype=torch.int32).expand(8, -1))

    def _weight(self, shape):
        layer = BlockFloatExpertWeight(shape, "nvfp4").cuda()
        layer.weight.random_(0, 256)
        layer.scales.copy_(torch.rand_like(layer.scales.float()).mul_(0.1).add_(0.01))
        layer.amax.copy_(torch.arange(1, shape[0] + 1, device="cuda"))
        layer.scale_denominator.fill_(3)
        layer.prepare()
        return layer

    @torch.inference_mode()
    def test_grouped_projection_matches_w4a4_reference(self):
        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            self.skipTest("requires Eole routing extension")
        from eole.modules.moe.moe_quant_utils import _moe_align_block_size
        from eole.triton.nvfp4_moe import project

        torch.manual_seed(19)
        for rows in (1, 4, 8):
            for shared in (True, False):
                with self.subTest(rows=rows, shared=shared):
                    ids = torch.arange(rows * 2, device="cuda", dtype=torch.int32).reshape(rows, 2) % 3
                    routing = _moe_align_block_size(ids, 32, 3)
                    # Neither N nor K fills the native GEMM tiles.
                    layer = self._weight((3, 80, 96))
                    x = torch.randn((rows if shared else rows * 2, 96), device="cuda", dtype=torch.bfloat16)
                    actual = project(layer, x, routing, top_k=2, shared_input=shared)
                    dequantized = reference_quantize(x)[3]
                    expected = torch.stack(
                        [
                            F.linear(dequantized[r if shared else r * 2 + k], layer(ids[r, k], torch.float32))
                            for r in range(rows)
                            for k in range(2)
                        ]
                    )
                    torch.testing.assert_close(actual.float(), expected, atol=0.03125, rtol=0.01)

    @torch.inference_mode()
    def test_two_projection_experts_match_reference(self):
        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            self.skipTest("requires Eole routing extension")
        from types import SimpleNamespace
        from eole.triton.nvfp4_moe import native_experts

        torch.manual_seed(21)
        experts = SimpleNamespace(
            gate_up=self._weight((3, 128, 96)), down=self._weight((3, 96, 64)), gate_softcap=4, up_softcap=25
        )

        def activate(x):
            gate, up = x.float().unflatten(-1, (-1, 2)).unbind(-1)
            return (4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (up / 25).tanh()).to(x.dtype)

        x = torch.randn((4, 96), device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1]], device="cuda", dtype=torch.int32)
        weights = torch.rand((4, 2), device="cuda").softmax(-1)
        actual = native_experts(experts, x, weights, ids)
        decoded = reference_quantize(x)[3]
        hidden = torch.stack(
            [
                F.linear(decoded[r], experts.gate_up(ids[r, k], torch.float32)).to(x.dtype)
                for r in range(4)
                for k in range(2)
            ]
        )
        activated = reference_quantize(activate(hidden))[3]
        routes = torch.stack(
            [
                F.linear(activated[r * 2 + k], experts.down(ids[r, k], torch.float32)).to(x.dtype)
                for r in range(4)
                for k in range(2)
            ]
        ).view(4, 2, 96)
        expected = (routes.float() * weights[..., None]).sum(1).to(x.dtype)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)

    @torch.inference_mode()
    def test_cuda_graph_replay_reads_updated_routes_and_activations(self):
        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            self.skipTest("requires Eole routing extension")
        from eole.modules.moe.moe_quant_utils import _moe_align_block_size
        from eole.triton.nvfp4_moe import project

        layer = self._weight((3, 80, 96))
        x = torch.randn((4, 96), device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], device="cuda", dtype=torch.int32)

        def run():
            return project(layer, x, _moe_align_block_size(ids, 32, 3), top_k=2, shared_input=True)

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        x.copy_(torch.randn_like(x))
        ids.copy_(torch.tensor([[2, 0], [1, 2], [2, 1], [0, 2]], device="cuda", dtype=torch.int32))
        graph.replay()
        torch.testing.assert_close(output, run(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
