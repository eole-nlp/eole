"""Memory-bound bf16 GEMV (M=1) for decode, replacing slow cublas gemvx calls."""

import torch
import triton
import triton.language as tl

# Below this many weight elements a cuBLAS call is cheaper than the GEMV launch
# and its build-up; measured on an RTX 5090 across the decoder projections.
MIN_GEMV_WEIGHT_ELEMENTS = 1_000_000


@triton.jit
def _gemv_kernel(
    X,
    W,
    OUT,
    K,
    N,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MIX_RANK: tl.constexpr,
    INV_STREAMS: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    valid_n = n < N
    acc = tl.zeros([BN], tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        valid_k = k < K
        x = tl.load(X + k, valid_k, 0).to(tl.float32)
        w = tl.load(W + n[:, None] * K + k[None, :], valid_n[:, None] & valid_k[None, :], 0).to(tl.float32)
        acc += tl.sum(w * x[None, :], 1)
    projected = acc.to(OUT.dtype.element_ty)
    if MIX_RANK > 0:
        scaled = (projected.to(tl.float32) * INV_STREAMS).to(OUT.dtype.element_ty).to(tl.float32)
        denominator = 1.0 + tl.exp(-scaled)
        sigmoid = (1.0 / denominator).to(OUT.dtype.element_ty).to(tl.float32)
        projected = tl.where(n < MIX_RANK, scaled / denominator, 2.0 * sigmoid).to(OUT.dtype.element_ty)
    tl.store(OUT + n, projected, valid_n)


def bf16_gemv(x, weight, out=None, *, mix_rank=0, inv_streams=1.0):
    """x: (1, K) bf16, weight: (N, K) bf16 -> (1, N).

    Single row only: the kernel indexes ``X`` without a row stride, so a
    multi-row input would silently reuse row 0.
    """
    if x.numel() != weight.size(1):
        raise ValueError(f"bf16_gemv expects one row of {weight.size(1)} values, got {tuple(x.shape)}")
    n, k = weight.shape
    if out is None:
        out = x.new_empty((1, n))
    BN = 2
    BK = min(triton.next_power_of_2(k), 2048)
    _gemv_kernel[(triton.cdiv(n, BN),)](
        x.contiguous().view(-1), weight, out.view(-1), k, n, BN, BK, mix_rank, inv_streams, num_warps=4
    )
    return out


def linear(x, weight, bias=None):
    """F.linear replacement that uses the triton GEMV for a single row."""
    if (
        bias is None
        and x.is_cuda
        and x.device == weight.device
        and x.dtype == weight.dtype
        and not torch.is_grad_enabled()
        and x.dim() >= 2
        and x.numel() == x.size(-1)
        and x.size(-1) == weight.size(1)
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
        and weight.numel() >= MIN_GEMV_WEIGHT_ELEMENTS
        and not torch.compiler.is_compiling()
    ):
        return bf16_gemv(x.reshape(1, -1), weight).view(*x.shape[:-1], -1)
    return torch.nn.functional.linear(x, weight, bias)
