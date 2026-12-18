"""Small CUDA kernels for normalized, gated residual streams."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms(value, width: tl.constexpr, eps: tl.constexpr):
    return value * tl.rsqrt(tl.sum(value * value, axis=0) / width + eps)


@triton.jit
def _grouped_norm(X, WEIGHT, OUT, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    offset = group * H + i
    x = tl.load(X + offset, i < H, 0).to(tl.float32)
    weight = tl.load(WEIGHT + offset, i < H, 0).to(tl.float32)
    tl.store(OUT + offset, _rms(x, H, EPS) * (1.0 + weight), i < H)


@triton.jit
def _mix(X, GATE, OUT, H: tl.constexpr, STREAMS: tl.constexpr, S: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    stream = tl.arange(0, S)
    offset = stream[:, None] * H + i[None, :]
    valid = (i[None, :] < H) & (stream[:, None] < STREAMS)
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    gate = tl.load(GATE + offset, valid, 0).to(tl.float32)
    dtype: tl.constexpr = X.dtype.element_ty
    gate = tl.sigmoid(gate).to(dtype).to(tl.float32)
    product = (x * gate).to(dtype).to(tl.float32)
    tl.store(OUT + i, tl.sum(product, axis=0) / STREAMS, i < H)


@triton.jit
def _add(X, UPDATE, WEIGHTS, OUT, H: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < WIDTH, 0).to(tl.float32)
    update = tl.load(UPDATE + i % H, i < WIDTH, 0).to(tl.float32)
    alpha = tl.load(WEIGHTS + i // H, i < WIDTH, 0).to(tl.float32)
    delta = (update * alpha).to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, x + delta, i < WIDTH)


@triton.jit
def _grouped_norm_add(
    X,
    UPDATE,
    ALPHA,
    WEIGHT,
    OUT,
    OUT_ADD,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_ADD: tl.constexpr,
):
    # Fused residual add + grouped norm: one pass over x instead of add then norm.
    group = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    offset = group * H + i
    x = tl.load(X + offset, i < H, 0).to(tl.float32)
    u = tl.load(UPDATE + i, i < H, 0).to(tl.float32)
    alpha = tl.load(ALPHA + group).to(tl.float32)
    delta = (u * alpha).to(X.dtype.element_ty).to(tl.float32)
    v = (x + delta).to(X.dtype.element_ty)
    if HAS_ADD:
        tl.store(OUT_ADD + offset, v, i < H)
    weight = tl.load(WEIGHT + offset, i < H, 0).to(tl.float32)
    tl.store(OUT + offset, _rms(v.to(tl.float32), H, EPS) * (1.0 + weight), i < H)


def grouped_norm(x, weight, hidden_size, eps):
    """Grouped RMS norm of one row: (streams, H) -> (streams, H)."""
    output = torch.empty_like(x)
    _grouped_norm[(weight.numel() // hidden_size,)](
        x, weight, output, hidden_size, eps, triton.next_power_of_2(hidden_size), enable_fp_fusion=False
    )
    return output


def grouped_norm_add(x, update, weights, weight, hidden_size, eps, *, out_add=None):
    """Fused ``grouped_norm(add(x, update, weights))``, writing the raw add to ``out_add``."""
    output = torch.empty_like(x)
    _grouped_norm_add[(weight.numel() // hidden_size,)](
        x,
        update,
        weights,
        weight,
        output,
        out_add if out_add is not None else x,  # unused storage when HAS_ADD is False
        hidden_size,
        eps,
        triton.next_power_of_2(hidden_size),
        out_add is not None,
        enable_fp_fusion=False,
    )
    return output


def mix(x, gate, streams):
    """Average ``streams`` gated copies of one row: (streams, H) -> (H,)."""
    if x.numel() != x.size(-1) or x.size(-1) % streams:
        raise ValueError(f"mix expects one row of streams*H values, got {tuple(x.shape)} with streams={streams}")
    hidden = x.size(-1) // streams
    output = x.new_empty((*x.shape[:-1], hidden))
    _mix[(triton.cdiv(hidden, 128),)](
        x, gate, output, hidden, streams, triton.next_power_of_2(streams), 128, enable_fp_fusion=False
    )
    return output


def add(x, update, weights):
    """Residual add of one row: (streams, H) + streams * (H,) -> (streams, H)."""
    output = torch.empty_like(x)
    _add[(triton.cdiv(x.size(-1), 256),)](
        x, update, weights, output, update.size(-1), x.size(-1), 256, enable_fp_fusion=False
    )
    return output


@triton.jit
def _silu_scaled(X, OUT, INV: tl.constexpr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = (tl.load(X + i, mask, 0).to(tl.float32) * INV).to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, (x / (1.0 + tl.exp(-x))).to(OUT.dtype.element_ty), mask)


@triton.jit
def _sigmoid_scaled(X, OUT, INV: tl.constexpr, MUL: tl.constexpr, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    x = (tl.load(X + i, mask, 0).to(tl.float32) * INV).to(X.dtype.element_ty).to(tl.float32)
    sigmoid = (1.0 / (1.0 + tl.exp(-x))).to(X.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, MUL * sigmoid, mask)


def silu_scaled(x, inv):
    """silu(x * inv) in one kernel."""
    out = torch.empty_like(x)
    n = x.numel()
    _silu_scaled[(triton.cdiv(n, 1024),)](x, out, inv, n, 1024, num_warps=4)
    return out


def sigmoid_scaled(x, inv, mul):
    """mul * sigmoid(x * inv) in one kernel."""
    out = torch.empty_like(x)
    n = x.numel()
    _sigmoid_scaled[(triton.cdiv(n, 1024),)](x, out, inv, mul, n, 1024, num_warps=4)
    return out
