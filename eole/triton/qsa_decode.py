"""Fused single-token sparse (indexer-selected) attention for CUDA-graph decode.

Flash-attention style forward pass over a compact, pre-gathered KV set with a
boolean validity mask. One program per query head; the KV loop streams blocks.
Everything has static shapes, so the kernel is CUDA-graph safe.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_decode_kernel(
    Q,  # (H, D) fp16/bf16
    K,  # (M, HK, D)
    V,  # (M, HK, D)
    MASK,  # (M,) bool
    ACC,  # (H, SPLIT, D) fp32 partials
    MM,  # (H, SPLIT) fp32 running max
    LL,  # (H, SPLIT) fp32 running sum
    scale,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0)
    split = tl.program_id(1)
    kv_head = head // (H // HK)
    offs_d = tl.arange(0, BLOCK_D)
    q = tl.load(Q + head * D + offs_d, mask=offs_d < D, other=0.0).to(tl.float32)

    m_i = -float("inf")
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros((BLOCK_D,), tl.float32)

    # This split owns positions [split * ceil(M/SPLIT), ...).
    chunk = (M + SPLIT - 1) // SPLIT
    start0 = split * chunk
    end0 = tl.minimum(start0 + chunk, M)

    for start in range(start0, end0, BLOCK_M):
        offs_m = start + tl.arange(0, BLOCK_M)
        valid = (offs_m < end0) & tl.load(MASK + offs_m, mask=offs_m < end0, other=False)
        k = tl.load(
            K + (offs_m[:, None] * HK + kv_head) * D + offs_d[None, :],
            mask=(offs_m[:, None] < end0) & (offs_d[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(valid, scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        p = tl.exp(scores - m_new)
        p = tl.where(p != p, 0.0, p)  # all-masked block: m_new == -inf -> nan
        alpha = tl.exp(m_i - m_new)
        alpha = tl.where(alpha != alpha, 0.0, alpha)
        v = tl.load(
            V + (offs_m[:, None] * HK + kv_head) * D + offs_d[None, :],
            mask=(offs_m[:, None] < end0) & (offs_d[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(ACC + (head * SPLIT + split) * D + offs_d, acc, mask=offs_d < D)
    tl.store(MM + head * SPLIT + split, m_i)
    tl.store(LL + head * SPLIT + split, l_i)


@triton.jit
def _qsa_combine_kernel(
    ACC,  # (H, SPLIT, D) fp32
    MM,  # (H, SPLIT)
    LL,  # (H, SPLIT)
    OUT,  # (H, D)
    H: tl.constexpr,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    head = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    offs_s = tl.arange(0, SPLIT)
    m = tl.load(MM + head * SPLIT + offs_s, mask=offs_s < SPLIT, other=-float("inf"))
    m_max = tl.max(m, axis=0)
    lvec = tl.load(LL + head * SPLIT + offs_s, mask=offs_s < SPLIT, other=0.0)
    p = tl.exp(m - m_max)
    p = tl.where(p != p, 0.0, p)
    l_sum = tl.sum(p * lvec, axis=0)
    acc = tl.load(
        ACC + (head * SPLIT + offs_s[:, None]) * D + offs_d[None, :],
        mask=(offs_s[:, None] < SPLIT) & (offs_d[None, :] < D),
        other=0.0,
    )
    out = tl.sum(p[:, None] * acc, axis=0) / tl.where(l_sum > 0, l_sum, 1.0)
    tl.store(OUT + head * D + offs_d, out.to(OUT.dtype.element_ty), mask=offs_d < D)


def qsa_decode(query, key, value, mask, scale):
    """query (1, 1, H, D), key/value (1, M, HK, D), mask (1, 1, 1, M) bool -> (1, 1, H, D)."""
    H = query.size(2)
    HK = key.size(2)
    D = query.size(3)
    M = key.size(1)
    if HK <= 0 or H % HK:
        raise ValueError(f"qsa_decode needs query heads divisible by KV heads, got H={H}, HK={HK}")
    if value.size(2) != HK or value.size(1) != M:
        raise ValueError("qsa_decode needs matching key/value shapes")
    SPLIT = 16 if M > 512 else 1
    out = query.new_empty((1, 1, H, D))
    acc = query.new_empty((H, SPLIT, D), dtype=torch.float32)
    mm = query.new_empty((H, SPLIT), dtype=torch.float32)
    ll = query.new_empty((H, SPLIT), dtype=torch.float32)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_M = 32 if M > 32 else triton.next_power_of_2(M)
    _qsa_decode_kernel[(H, SPLIT)](
        query[0, 0],
        key[0],
        value[0],
        mask.reshape(M).contiguous(),
        acc,
        mm,
        ll,
        scale,
        H,
        HK,
        D,
        M,
        SPLIT,
        BLOCK_M,
        BLOCK_D,
        num_warps=4,
    )
    _qsa_combine_kernel[(H,)](
        acc,
        mm,
        ll,
        out[0, 0],
        H,
        D,
        SPLIT,
        BLOCK_D,
        num_warps=4,
    )
    return out
