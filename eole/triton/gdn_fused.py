"""Fused GDN decode kernels: control gates (g, beta) and sigmoid-gated RMSNorm.

Single-token decode shapes: a/b are (1, 1, HV), output norm input is (1, 1, HV, HD).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_gates_kernel(
    A,  # (N,) a projection
    B,  # (N,) beta projection
    DT,  # (HV,) dt_bias
    ALOG,  # (HV,) A_log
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
    alog = tl.load(ALOG + h, mask=valid, other=0.0).to(tl.float32)
    x = a + dt
    # Match F.softplus: x above the threshold, log1p(exp(x)) below it. Adding one
    # to a small t destroys the relative precision of the result, and small gates
    # are exactly what a long-context decay uses, so take log1p from its series.
    t = tl.exp(tl.minimum(x, 20.0))
    t2 = t * t
    t4 = t2 * t2
    t8 = t4 * t4
    series = t * (1.0 - t * 0.5 + t2 * (1.0 / 3.0) - t2 * t * 0.25)
    series = series + t4 * t * (0.2 - t * (1.0 / 6.0) + t2 * (1.0 / 7.0) - t2 * t * 0.125)
    series = series + t8 * t * (1.0 / 9.0 - t * 0.1)
    sp = tl.where(x > 20.0, x, tl.where(t < 0.25, series, tl.log(1.0 + t)))
    g = -tl.exp(alog) * sp
    beta = 1.0 / (1.0 + tl.exp(-b))
    tl.store(G + i, g, mask=valid)
    tl.store(BETA + i, beta, mask=valid)


def gdn_gates(a, b, dt_bias, a_log):
    """a, b: (..., HV) -> g, beta: same shape, computed in one kernel."""
    flat_a = a.contiguous().view(-1)
    flat_b = b.contiguous().view(-1)
    n = flat_a.numel()
    hv = a.shape[-1]
    g = torch.empty_like(flat_a, dtype=torch.float32)
    beta = torch.empty_like(flat_b)
    BLOCK = 128
    _gdn_gates_kernel[(triton.cdiv(n, BLOCK),)](flat_a, flat_b, dt_bias, a_log, g, beta, n, hv, BLOCK, num_warps=4)
    return g.view_as(a), beta.view_as(b)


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
