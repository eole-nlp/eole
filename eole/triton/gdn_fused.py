"""Fused GDN decode kernels: control gates (g, beta) and sigmoid-gated RMSNorm.

Single-token decode shapes: a/b are (1, 1, HV), output norm input is (1, 1, HV, HD).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gdn_gates_kernel(
    A,  # (N,) a projection
    B,  # (N,) beta projection
    DT,  # (HV,) dt_bias
    A_LOG,  # (HV,) log of the decay factor
    G,  # (N,)
    BETA,  # (N,)
    N: tl.constexpr,
    HV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    h = i % HV
    a = tl.load(A + i, mask=valid, other=0.0).to(tl.float32)
    b = tl.load(B + i, mask=valid, other=0.0).to(tl.float32)
    dt = tl.load(DT + h, mask=valid, other=0.0).to(tl.float32)
    a_log = tl.load(A_LOG + h, mask=valid, other=0.0).to(tl.float32)
    x = a + dt
    # Bit-exact with `-A_log.float().exp() * F.softplus(a.float() + dt_bias)`.
    # `tl.exp`/`tl.log` lower to the fast approximations, which is enough for a
    # logits test but not for speculative decoding: a 1.5e-06 difference in the
    # decay gate sends a 2047-token response down a different trajectory and
    # costs four points of draft acceptance. libdevice is what torch itself
    # calls for exp, log1p and sigmoid. The decay scale is computed here from
    # A_log rather than precomputed on the host: libdevice.exp on the fp32 cast is
    # bit-identical to torch.exp over the range A_log covers, and deriving it per
    # call means no derived state can outlive a weight swap.
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(tl.minimum(x, 20.0))))
    g = -libdevice.exp(a_log) * sp
    beta = 1.0 / (1.0 + libdevice.exp(-b))
    tl.store(G + i, g, mask=valid)
    tl.store(BETA + i, beta, mask=valid)


def gdn_gates(a, b, dt_bias, a_log):
    """a, b: (..., HV) -> g, beta: same shape, computed in one kernel."""
    # The kernel only needs raw pointers and the flattened index space, so the
    # contiguous inputs and the pre-shaped outputs are passed through as they are:
    # no flatten/reshape traffic on the host path.
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    if not a_log.is_contiguous():
        a_log = a_log.contiguous()
    n = a.numel()
    hv = a.shape[-1]
    g = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    beta = torch.empty(b.shape, dtype=b.dtype, device=b.device)
    BLOCK = 128
    _gdn_gates_kernel[(triton.cdiv(n, BLOCK),)](a, b, dt_bias, a_log, g, beta, n, hv, BLOCK, num_warps=4)
    return g, beta


@triton.jit
def _sigmoid_rms_norm_gated_kernel(
    X,  # (N, HD)
    Z,  # (N, HD)
    W,  # (HD,)
    OUT,  # (N, HD)
    N: tl.constexpr,
    HD: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < HD
    x = tl.load(X + row * HD + i, mask=valid, other=0.0).to(tl.float32)
    z = tl.load(Z + row * HD + i, mask=valid, other=0.0).to(tl.float32)
    w = tl.load(W + i, mask=valid, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / HD + EPS)
    gate = 1.0 / (1.0 + tl.exp(-z))
    normed = (x * r).to(X.dtype.element_ty).to(tl.float32)
    weighted = normed * w
    if W.dtype.element_ty != tl.float32:
        weighted = weighted.to(OUT.dtype.element_ty).to(tl.float32)
    out = weighted * gate
    tl.store(OUT + row * HD + i, out.to(OUT.dtype.element_ty), mask=valid)


def sigmoid_rms_norm_gated(x, z, weight, eps):
    """x, z: (..., HD) -> norm(x) * weight * sigmoid(z), one kernel."""
    shape = x.shape
    xf = x.contiguous().view(-1, shape[-1])
    zf = z.contiguous().view(-1, shape[-1])
    n, hd = xf.shape
    out = torch.empty_like(xf)
    BLOCK = triton.next_power_of_2(hd)
    _sigmoid_rms_norm_gated_kernel[(n,)](xf, zf, weight, out, n, hd, eps, BLOCK, num_warps=4)
    return out.view(shape)
