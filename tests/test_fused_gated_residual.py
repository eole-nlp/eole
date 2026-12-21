from types import SimpleNamespace

import pytest
import torch

from eole.modules.gated_residual import GatedResidual


@torch.inference_mode()
def test_folded_injection_is_excluded_from_checkpoint():
    layer = GatedResidual(8, SimpleNamespace(streams=3, rank=4), 1e-6, inject=True).eval()
    x = torch.randn(1, 1, 24)
    expected = layer._mix_gate(x)
    layer.fuse_inject()
    assert "_mix_inject_weight" in dict(layer.named_buffers())
    assert "_mix_inject_weight" not in layer.state_dict()
    torch.testing.assert_close(layer._mix_gate(x), expected)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None,
    reason="requires NVIDIA CUDA",
)
@pytest.mark.parametrize("streams", [3, 4])
@pytest.mark.parametrize("inject", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_fused_gated_residual_matches_eager(streams, inject, dtype):
    torch.manual_seed(93)
    layer = GatedResidual(2048, SimpleNamespace(streams=streams, rank=256), 1e-6, inject=inject)
    layer = layer.to(device="cuda", dtype=dtype).eval()
    layer.norm.weight.uniform_(-0.2, 0.2)
    x = torch.randn(1, 1, streams * 2048, dtype=dtype, device="cuda")
    update = torch.randn(1, 1, 2048, dtype=x.dtype, device=x.device)
    expected = layer(x)
    expected_added = layer.add(x, update, expected[1]) if inject else None
    layer.fused_decode = True
    actual = layer(x)
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2 * torch.finfo(dtype).eps)
    if inject:
        torch.testing.assert_close(
            layer.add(x, update, actual[1]),
            expected_added,
            atol=1e-3,
            rtol=2 * torch.finfo(dtype).eps,
        )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or not torch.cuda.is_bf16_supported(),
    reason="requires NVIDIA BF16 CUDA",
)
@torch.inference_mode()
def test_packed_residual_projection_epilogue_matches_separate_activations():
    from eole.triton import residual
    from eole.triton.bf16_gemv import bf16_gemv

    torch.manual_seed(12)
    x = torch.randn(1, 8192, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(260, 8192, dtype=x.dtype, device=x.device) * 0.02
    raw = bf16_gemv(x, weight)
    expected = torch.cat(
        (residual.silu_scaled(raw[:, :256], 0.25), residual.sigmoid_scaled(raw[:, 256:], 0.25, 2.0)), dim=-1
    )
    torch.testing.assert_close(bf16_gemv(x, weight, mix_rank=256, inv_streams=0.25), expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or not torch.cuda.is_bf16_supported(),
    reason="requires NVIDIA BF16 CUDA",
)
@torch.inference_mode()
def test_grouped_norm_add_matches_add_then_norm():
    from eole.triton import residual

    torch.manual_seed(21)
    hidden, streams = 2048, 4
    x = torch.randn(1, 1, streams * hidden, dtype=torch.bfloat16, device="cuda")
    update = torch.randn(1, 1, hidden, dtype=x.dtype, device=x.device)
    weights = torch.rand(1, 1, streams, dtype=x.dtype, device=x.device)
    norm_weight = torch.randn(streams * hidden, dtype=x.dtype, device=x.device) * 0.1
    eps = 1e-6

    expected_add = residual.add(x, update, weights)
    expected = residual.grouped_norm(expected_add, norm_weight, hidden, eps)

    add_out = torch.empty_like(x)
    actual = residual.grouped_norm_add(x, update, weights, norm_weight, hidden, eps, out_add=add_out)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(add_out, expected_add, atol=0, rtol=0)
    # Without the auxiliary raw-add output the fused norm is unchanged.
    torch.testing.assert_close(
        residual.grouped_norm_add(x, update, weights, norm_weight, hidden, eps), expected, atol=0, rtol=0
    )
