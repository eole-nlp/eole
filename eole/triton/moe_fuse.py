"""Fused MoE decode epilogue kernels: silu(gate)*up and weighted route combine."""

import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(A, B, OUT, N: tl.constexpr, M, A_STRIDE, B_STRIDE, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    row, col = offs // N, offs % N
    a = tl.load(A + row * A_STRIDE + col, mask, 0).to(tl.float32)
    b = tl.load(B + row * B_STRIDE + col, mask, 0).to(tl.float32)
    activated = (a / (1.0 + tl.exp(-a))).to(A.dtype.element_ty).to(tl.float32)
    tl.store(OUT + offs, activated * b, mask)


def silu_mul(a, b):
    """Apply the shared activation to two routed banks with contiguous columns."""
    if a.shape != b.shape or a.stride(1) != 1 or b.stride(1) != 1:
        raise ValueError(f"silu_mul needs matching contiguous-column banks, got {tuple(a.shape)} and {tuple(b.shape)}")
    rows, width = a.shape
    out = a.new_empty((rows, width))
    block = 1024
    _silu_mul_kernel[(triton.cdiv(out.numel(), block),)](
        a, b, out, width, rows, a.stride(0), b.stride(0), block, num_warps=4
    )
    return out


@triton.jit
def _weighted_sum_kernel(DOWN, W, OUT, K, N, BLOCK: tl.constexpr):
    # DOWN: (K, N) routed expert outputs, W: (K,) route weights -> OUT: (N,)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    acc = tl.zeros([BLOCK], tl.float32)
    for r in range(0, K):
        w = tl.load(W + r)
        product = tl.load(DOWN + r * N + offs, mask, 0).to(tl.float32) * w.to(tl.float32)
        acc += product.to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + offs, acc.to(OUT.dtype.element_ty), mask)


def weighted_sum(down, weights):
    """down: (K, N), weights: (K,) -> (N,) sum_r down[r] * weights[r]."""
    k, n = down.shape
    out = down.new_empty((n,))
    BLOCK = 1024
    _weighted_sum_kernel[(triton.cdiv(n, BLOCK),)](down, weights, out, k, n, BLOCK, num_warps=4)
    return out
