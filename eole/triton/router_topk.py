"""Fused MoE router for single-token decode: softmax + top-k in one kernel.

Replaces softmax + gatherTopK + gathers on a (1, E) score row. Matches
MoE._route_scores when moe_softmax_after is falsy and moe_renormalize is falsy.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _router_topk_kernel(
    SCORES,
    WEIGHTS,
    INDICES,
    E,
    K: tl.constexpr,
    RENORM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    valid = i < E
    s = tl.load(SCORES + i, valid, 0).to(tl.float32)
    s = tl.where(valid, s, float("-inf"))
    m = tl.max(s, axis=0)
    e = tl.where(valid, tl.exp(s - m), 0.0)
    # Rank the same values the eager path ranks: torch softmax returns the input
    # dtype, so the top-k selection sees bf16-rounded probabilities.
    p = (e / tl.sum(e, axis=0)).to(WEIGHTS.dtype.element_ty).to(tl.float32)
    offs = tl.arange(0, BLOCK)
    for k in range(0, K):
        # lowest index wins ties, matching a stable descending sort
        mx = tl.max(p, axis=0)
        idx = tl.min(tl.where(p == mx, offs, BLOCK), axis=0)
        tl.store(WEIGHTS + k, tl.sum(tl.where(offs == idx, p, 0.0), axis=0).to(WEIGHTS.dtype.element_ty))
        tl.store(INDICES + k, idx.to(tl.int64))
        p = tl.where(offs == idx, float("-inf"), p)
    if RENORM:
        # Match MoE._route_scores exactly: w / w.sum().clamp(min=1e-9), where the
        # bf16 reduction result is rounded before the division.
        total = 0.0
        for k in range(0, K):
            total += tl.load(WEIGHTS + k).to(tl.float32)
        denom = tl.maximum(total.to(WEIGHTS.dtype.element_ty).to(tl.float32), 1e-9)
        for k in range(0, K):
            w = tl.load(WEIGHTS + k).to(tl.float32)
            tl.store(WEIGHTS + k, (w / denom).to(WEIGHTS.dtype.element_ty))


@triton.jit
def _add_sigmoid_gate(Y, SHARED, GATE, OUT, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    g = tl.load(GATE).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-g))).to(Y.dtype.element_ty).to(tl.float32)
    y = tl.load(Y + i, mask, 0).to(tl.float32)
    s = tl.load(SHARED + i, mask, 0).to(tl.float32)
    prod = (gate * s).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, (y + prod).to(OUT.dtype.element_ty), mask)


def add_sigmoid_gate(y, shared_out, gate_logits):
    """y + sigmoid(gate_logits) * shared_out in one kernel (matches MoE.combine)."""
    out = torch.empty_like(y)
    n = y.numel()
    _add_sigmoid_gate[(triton.cdiv(n, 1024),)](
        y,
        shared_out,
        gate_logits.reshape(()),
        out,
        n,
        1024,
        num_warps=4,
        # Aten rounds the bf16 product before adding; contraction into an FMA
        # would skip that rounding.
        enable_fp_fusion=False,
    )
    return out


def router_topk(scores, k, *, renormalize=False):
    """scores: (1, E) bf16 -> weights (1, k) bf16, indices (1, k) int64 (softmaxed).

    With ``renormalize`` the top-k weights are divided by their sum, matching
    ``MoE._route_scores`` when ``moe_renormalize`` is set.
    """
    e = scores.shape[-1]
    weights = scores.new_empty((1, k))
    indices = torch.empty((1, k), dtype=torch.int64, device=scores.device)
    BLOCK = triton.next_power_of_2(e)
    _router_topk_kernel[(1,)](
        scores.contiguous().view(-1),
        weights.view(-1),
        indices.view(-1),
        e,
        k,
        renormalize,
        BLOCK,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return weights, indices
