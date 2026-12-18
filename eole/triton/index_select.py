"""Fused indexer group scoring for single-query decode.

Replaces einsum + float() + relu + sum + masked_fill + argsort in
IndexedAttention._select (with_groups=True) with one parallel triton kernel
that computes group scores, followed by a single torch.topk.
queries: (1, 1, H, D), pooled: (1, K, D), complete: (1,) int.
Returns chosen group indices (1, 1, budget) int64.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _index_scores_kernel(
    Q,  # (H, D)
    P,  # (K, D)
    COMPLETE,  # (1,) int
    SCORES,  # (K,) fp32
    K,
    H: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
):
    pid = tl.program_id(0)
    k = pid * BK + tl.arange(0, BK)
    valid_k = k < K
    complete = tl.load(COMPLETE)
    acc = tl.zeros([BK], tl.float32)
    for h in range(0, H):
        dot = tl.zeros([BK], tl.float32)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            q = tl.load(Q + h * D + d, mask=d < D, other=0.0).to(tl.float32)
            p = tl.load(
                P + k[:, None] * D + d[None, :],
                mask=valid_k[:, None] & (d < D)[None, :],
                other=0.0,
            ).to(tl.float32)
            dot += tl.sum(p * q[None, :], axis=1)
        acc += tl.maximum(dot, 0.0)
    # Valid scores are relu sums (>= 0); invalid get a finite negative sentinel.
    tl.store(SCORES + k, tl.where(valid_k & (k < complete), acc, -1.0), mask=valid_k)


def index_select_topk(queries, pooled, complete, budget):
    """queries (1,1,H,D), pooled (1,K,D), complete (1,) -> (1,1,budget) int64."""
    h, d = queries.shape[-2], queries.shape[-1]
    k = pooled.shape[-2]
    q = queries.contiguous().view(h, d)
    p = pooled.contiguous().view(k, d)
    scores = torch.empty(k, dtype=torch.float32, device=queries.device)
    BK = 128
    BD = 64 if d >= 64 else triton.next_power_of_2(d)
    _index_scores_kernel[(triton.cdiv(k, BK),)](q, p, complete, scores, k, h, d, BK, BD, num_warps=4)
    # Select by score and then by lowest group index. Valid scores are
    # nonnegative, so their float bits have the same ordering as the values.
    score_bits = scores.view(torch.int32).to(torch.int64)
    group = torch.arange(k, device=scores.device)
    order = (score_bits << 32) | (0xFFFFFFFF - group)
    chosen = torch.topk(order, min(budget, k), sorted=False).indices
    return chosen.view(1, 1, -1)
