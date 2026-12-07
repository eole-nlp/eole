"""Small-batch routed NVFP4 weight-only products for packed ModelOpt experts."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(
    X,
    WEIGHT,
    SCALES,
    OUTER,
    IDS,
    OUT,
    K: tl.constexpr,
    N: tl.constexpr,
    TOP_K: tl.constexpr,
    SHARED: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(IDS + route).to(tl.int64)
    row = route // TOP_K if SHARED else route
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    valid_n = n < N
    acc = tl.zeros([BN], tl.float32)
    outer = tl.load(OUTER + expert * N + n, valid_n, 0).to(tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        valid_k = k < K
        x = tl.load(X + row * K + k, valid_k, 0).to(tl.float32)
        packed = tl.load(
            WEIGHT + (expert * N + n[:, None]) * (K // 2) + k[None, :] // 2, valid_n[:, None] & valid_k[None, :], 0
        ).to(tl.uint32)
        codes = (packed >> ((k[None, :] % 2) * 4)) & 15
        # e4m2 decode in registers (identical to the LUT, without a gather).
        m = codes & 7
        value = tl.where(m < 4, m * 0.5, tl.where(m == 7, 6.0, m - 2.0)).to(tl.float32)
        value = tl.where(codes >= 8, -value, value)
        # One fp8 scale load per 16 k's (broadcast), with the per-row outer
        # scale folded in, instead of one scale/outer op per element.
        g = tl.arange(0, BK // 16)
        s16 = (
            tl.load(
                SCALES + (expert * N + n[:, None]) * (K // 16) + (k0 // 16 + g)[None, :],
                valid_n[:, None] & ((k0 // 16 + g) < K // 16)[None, :],
                0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
        )
        s16 = s16 * outer[:, None]
        scale = tl.reshape(tl.broadcast_to(tl.expand_dims(s16, 2), [BN, BK // 16, 16]), [BN, BK])
        weight = (value * scale).to(X.dtype.element_ty).to(tl.float32)
        acc += tl.sum(x[None, :] * weight, 1)
    tl.store(OUT + route * N + n, acc, valid_n)


def project(x, bank, ids, shared):
    weight, scales, outer = bank
    rows, top_k = ids.shape
    out_width = weight.size(1)
    in_width = x.size(1)
    if outer.ndim == 1:
        # Per-expert scalar scale: expand to one value per output row.
        outer = outer.unsqueeze(1).expand(weight.size(0), out_width).contiguous()
    result = x.new_empty((rows * top_k, out_width))
    # 8 output rows per program with 4 warps is the measured optimum on a
    # 5090 at the Qwen4 geometry (89 us/layer for gate_up+down). Wider tiles,
    # more warps and a capped K tile were all equal or slower, so do not
    # retune this without measuring.
    tile = 8
    _project[(rows * top_k, triton.cdiv(out_width, tile))](
        x.contiguous(),
        weight,
        scales.view(torch.uint8),
        outer,
        ids.contiguous(),
        result,
        in_width,
        out_width,
        top_k,
        shared,
        tile,
        triton.next_power_of_2(in_width),
        num_warps=4,
    )
    return result
