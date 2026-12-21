"""The fused MoE router and shared-gate kernels must match the aten expressions."""

import unittest

import pytest
import torch


@pytest.mark.gpu
class TestRouterFusions(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("requires NVIDIA CUDA")

    def test_router_topk_matches_softmax_topk_renormalize(self):
        from eole.triton.router_topk import router_topk

        torch.manual_seed(5)
        for experts, k in ((256, 8), (128, 4), (60, 2)):
            scores = torch.randn(1, experts, dtype=torch.bfloat16, device="cuda")
            probabilities = scores.softmax(dim=-1)
            for renormalize in (False, True):
                expected_weights, expected_indices = torch.topk(probabilities, k, dim=-1, sorted=False)
                if renormalize:
                    expected_weights = expected_weights / expected_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                weights, indices = router_topk(scores, k, renormalize=renormalize)
                self.assertTrue(torch.equal(indices.sort().values, expected_indices.sort().values))
                self.assertTrue(torch.equal(weights.sort().values, expected_weights.sort().values))

    def test_add_sigmoid_gate_matches_aten_combine(self):
        from eole.triton.router_topk import add_sigmoid_gate

        torch.manual_seed(6)
        for _ in range(3):
            routed = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
            shared = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda")
            gate = torch.randn(1, 1, dtype=torch.bfloat16, device="cuda")
            expected = routed + torch.sigmoid(gate) * shared
            actual = add_sigmoid_gate(routed, shared.reshape(-1), gate.reshape(-1)).view_as(routed)
            self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
