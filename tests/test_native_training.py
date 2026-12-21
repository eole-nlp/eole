"""CUDA inference shortcuts must preserve training gradients."""

import pytest
import torch
from torch.nn import functional as F

from eole import constants
from eole.modules.attention.rope import apply_rotary_emb
from eole.ops import _CPP_OPS_AVAILABLE

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _CPP_OPS_AVAILABLE, reason="requires Eole CUDA extension")]


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("interleave", [False, True])
def test_rotary_backward(compiled, interleave):
    # Different head counts exercise grouped-query attention.
    q = torch.randn(2, 3, 4, 64, device="cuda", requires_grad=True)
    k = torch.randn(2, 3, 2, 64, device="cuda", requires_grad=True)
    phase = torch.randn(3, 32, device="cuda")
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1)
    expected = apply_rotary_emb(q, k, cache, interleave, fp32=True)
    rotate = torch.compile(apply_rotary_emb, fullgraph=True) if compiled else apply_rotary_emb
    actual = rotate(q.clone(), k.clone(), cache, interleave)
    torch.testing.assert_close(actual, expected)
    upstream = tuple(torch.randn_like(t) for t in expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (q, k), upstream), torch.autograd.grad(expected, (q, k), upstream)
    )


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("activation", ["gated-silu", "gated-gelu", "gated-gelu-tanh"])
def test_fused_gate_backward(monkeypatch, activation, compiled):
    # GPU CI normally disables these kernels via EOLE_TORCH_COMPILE.
    monkeypatch.setattr(constants, "use_ops", True)
    x = torch.randn(4, 32, device="cuda", requires_grad=True)
    weight = (torch.randn(128, 32, device="cuda") * 0.1).requires_grad_()
    gate, up = F.linear(x, weight).chunk(2, dim=-1)
    expected = constants.ACTIVATION_FUNCTIONS[activation](gate) * up
    fused = constants.ACTIVATION_FUNCTIONS["fused-" + activation]
    if compiled:
        fused = torch.compile(fused, fullgraph=True)
    actual = fused(F.linear(x, weight))
    torch.testing.assert_close(actual, expected)
    upstream = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, weight), upstream), torch.autograd.grad(expected, (x, weight), upstream)
    )


@torch.no_grad()
def test_no_grad_keeps_native_kernels(monkeypatch):
    from unittest.mock import patch
    from eole.modules.attention import rope

    monkeypatch.setattr(constants, "use_ops", True)
    x = torch.randn(2, 128, device="cuda", requires_grad=True)
    with patch.object(constants, "silu_and_mul", wraps=constants.silu_and_mul) as gate:
        actual = constants.fused_gated_silu(x)
        gate.assert_called_once()
    torch.testing.assert_close(actual, F.silu(x[:, :64]) * x[:, 64:])

    q = torch.randn(1, 2, 1, 64, device="cuda", requires_grad=True)
    k = torch.randn_like(q)
    cache = torch.randn(2, 64, device="cuda")
    expected = apply_rotary_emb(q, k, cache, False, fp32=True)
    with patch.object(rope, "rotary_embedding", wraps=rope.rotary_embedding) as rotate:
        actual = apply_rotary_emb(q, k, cache, False)
        rotate.assert_called_once()
    torch.testing.assert_close(actual, expected)
