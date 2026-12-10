"""GPU regressions for the fused kernels that Qwen4 decode relies on.

Unittest style on purpose: ``continuous_gpu.yml`` runs these modules with
``python -m unittest``, so the fused GDN gates, the fused gated norm and the
sparse-attention kernel stay covered on every decoder PR.
"""

import unittest

import torch

CUDA = unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")


@CUDA
class TestGdnFusions(unittest.TestCase):
    @torch.inference_mode()
    def test_gates_match_eager_softplus(self):
        from eole.triton.gdn_fused import gdn_gates

        heads = 8
        for tokens in (1, 4):
            with self.subTest(tokens=tokens):
                torch.manual_seed(3)
                a = torch.randn(tokens, heads, dtype=torch.bfloat16, device="cuda") * 4
                b = torch.randn(tokens, heads, dtype=torch.bfloat16, device="cuda") * 2
                dt_bias = torch.randn(heads, dtype=torch.float32, device="cuda") * 0.5
                a_log = torch.log(torch.rand(heads, dtype=torch.float32, device="cuda") * 16)

                g, beta = gdn_gates(a, b, dt_bias, a_log)

                # Bit-exact: the kernel calls the same libdevice routines as torch,
                # so any difference here is a real change in the gate value.
                expected = -a_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
                torch.testing.assert_close(g, expected, rtol=0.0, atol=0.0)
                torch.testing.assert_close(beta, torch.sigmoid(b), rtol=0.0, atol=0.0)
                self.assertEqual(g.dtype, torch.float32)
                self.assertEqual(beta.dtype, b.dtype)

    @torch.inference_mode()
    def test_gates_match_eager_softplus_across_gate_band(self):
        """Sweep the band where the decay gate is small.

        Forty random draws almost never land in x in (-15, -5), which is exactly
        where log(1 + exp(x)) loses its relative precision, so sweep it instead.
        """
        from eole.triton.gdn_fused import gdn_gates

        heads = 4
        grid = torch.linspace(-24.0, 24.0, 512, dtype=torch.bfloat16, device="cuda")
        a = grid.unsqueeze(-1).repeat(1, heads).contiguous()
        b = torch.linspace(-6.0, 6.0, 512, dtype=torch.bfloat16, device="cuda")
        b = b.unsqueeze(-1).repeat(1, heads).contiguous()
        dt_bias = torch.linspace(-1.0, 1.0, heads, dtype=torch.float32, device="cuda")
        a_log = torch.log(torch.linspace(0.5, 16.0, heads, dtype=torch.float32, device="cuda"))

        g, beta = gdn_gates(a, b, dt_bias, a_log)

        expected = -a_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias)
        torch.testing.assert_close(g, expected, rtol=0.0, atol=0.0)
        torch.testing.assert_close(beta, torch.sigmoid(b), rtol=0.0, atol=0.0)

    def test_gates_follow_weight_swap(self):
        """Swapping a parameter's storage must change the decay scale.

        The eole loader assigns ``param.data = ...`` (see ``models/checkpoint_io.py``),
        which replaces the storage without bumping ``_version`` or changing the
        object, so anything derived from ``A_log`` and kept across calls would
        silently decay with the previous checkpoint's time constant.
        """
        from eole.triton.gdn_fused import gdn_gates

        heads = 8
        torch.manual_seed(7)
        a = torch.randn(2, heads, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(2, heads, dtype=torch.bfloat16, device="cuda")
        dt_bias = torch.randn(heads, dtype=torch.float32, device="cuda")
        a_log = torch.nn.Parameter(torch.log(torch.rand(heads, dtype=torch.float32, device="cuda") * 16 + 0.5))

        def expected(log):
            return -log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)

        version = a_log._version
        first, _ = gdn_gates(a, b, dt_bias, a_log)
        self.assertTrue(torch.equal(first, expected(a_log)))

        with torch.no_grad():
            a_log.data = torch.log(torch.rand(heads, dtype=torch.float32, device="cuda") * 16 + 0.5)
        self.assertEqual(a_log._version, version, "the swap must not look like an in-place update")

        second, _ = gdn_gates(a, b, dt_bias, a_log)
        self.assertTrue(torch.equal(second, expected(a_log)))
        self.assertFalse(torch.equal(first, second))

    def test_gates_follow_inference_tensor_mutation(self):
        """Inference tensors track no version, so nothing derived may be reused."""
        from eole.triton.gdn_fused import gdn_gates

        heads = 8
        with torch.inference_mode():
            torch.manual_seed(11)
            a = torch.randn(2, heads, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(2, heads, dtype=torch.bfloat16, device="cuda")
            dt_bias = torch.randn(heads, dtype=torch.float32, device="cuda")
            a_log = torch.log(torch.rand(heads, dtype=torch.float32, device="cuda") * 16 + 0.5)

            def expected(log):
                return -log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)

            self.assertTrue(torch.is_inference(a_log))
            first, _ = gdn_gates(a, b, dt_bias, a_log)
            self.assertTrue(torch.equal(first, expected(a_log)))

            # Inference tensor: there is no version counter to detect this write.
            with self.assertRaises(RuntimeError):
                a_log._version
            a_log.mul_(0.5)
            second, _ = gdn_gates(a, b, dt_bias, a_log)
            self.assertTrue(torch.equal(second, expected(a_log)))
            self.assertFalse(torch.equal(first, second))

    @torch.inference_mode()
    def test_sigmoid_norm_matches_module(self):
        from eole.modules.gdn.kernels import SigmoidRMSNormGated
        from eole.triton.gdn_fused import sigmoid_rms_norm_gated

        dim, eps = 64, 1e-6
        for tokens in (1, 3):
            with self.subTest(tokens=tokens):
                torch.manual_seed(5)
                norm = SigmoidRMSNormGated(dim, eps).cuda()
                with torch.no_grad():
                    norm.weight.uniform_(0.5, 1.5)
                x = torch.randn(tokens, dim, dtype=torch.bfloat16, device="cuda")
                gate = torch.randn(tokens, dim, dtype=torch.bfloat16, device="cuda")

                expected = norm(x, gate)
                actual = sigmoid_rms_norm_gated(x, gate, norm.weight, eps)
                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@CUDA
class TestQSADecode(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_masked_softmax(self):
        from eole.triton.qsa_decode import qsa_decode

        heads, dim, length = 4, 32, 24
        scale = dim**-0.5
        for kv_heads in (1, 2):
            with self.subTest(kv_heads=kv_heads):
                torch.manual_seed(11)
                query = torch.randn(1, 1, heads, dim, dtype=torch.bfloat16, device="cuda")
                key = torch.randn(1, length, kv_heads, dim, dtype=torch.bfloat16, device="cuda")
                value = torch.randn(1, length, kv_heads, dim, dtype=torch.bfloat16, device="cuda")
                mask = torch.rand(1, 1, 1, length, device="cuda") > 0.4
                mask[..., 0] = True

                actual = qsa_decode(query, key, value, mask, scale)

                group = heads // kv_heads
                expected = torch.nn.functional.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key.repeat_interleave(group, dim=2).transpose(1, 2),
                    value.repeat_interleave(group, dim=2).transpose(1, 2),
                    attn_mask=mask,
                    scale=scale,
                ).transpose(1, 2)
                torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    @torch.inference_mode()
    def test_rejects_incompatible_head_counts(self):
        from eole.triton.qsa_decode import qsa_decode

        query = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16, device="cuda")
        key = torch.randn(1, 4, 3, 8, dtype=torch.bfloat16, device="cuda")
        value = torch.randn(1, 4, 3, 8, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            qsa_decode(query, key, value, torch.ones(1, 1, 1, 4, dtype=torch.bool, device="cuda"), 0.3)


if __name__ == "__main__":
    unittest.main()
