"""Eole-native low-latency kernels for single-token looped-decoder (Inkling 2 Mini) decode.

These kernels replace the external vLLM SM120 ops on the decode path: fused
expert routing, block-float expert projections with a fused softcapped SwiGLU
epilogue, and a dense BF16 GEMM for the large decode projections. Packed
NVFP4/MXFP8 weights are read with vectorized 32-bit loads and dequantized
in-kernel; every GEMM accumulates in FP32.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _route_logits(X, GW, OUT, H, E: tl.constexpr, NUM_EXPERTS, CHUNK: tl.constexpr):
    # Partial expert logits for one slice of the hidden dimension.
    experts = tl.arange(0, E)
    k = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    row = tl.program_id(1)
    x = tl.load(X + row * H + k, k < H, 0).to(tl.float32)
    gw = tl.load(GW + experts[:, None] * H + k[None, :], (experts < NUM_EXPERTS)[:, None] & (k[None, :] < H), 0)
    tl.atomic_add(OUT + row * NUM_EXPERTS + experts, tl.sum(gw * x[None, :], axis=1), experts < NUM_EXPERTS)


@triton.jit
def _route_select(LOGITS, CORR, WEIGHTS, INDICES, E: tl.constexpr, NUM_EXPERTS, TOP_K: tl.constexpr, ROUTE_SCALE):
    # One block: sigmoid, bias correction, top-k and route normalization.
    row = tl.program_id(0)
    WEIGHTS += row * TOP_K
    INDICES += row * TOP_K
    tid = tl.arange(0, E)
    scores = tl.sigmoid(tl.load(LOGITS + row * NUM_EXPERTS + tid, tid < NUM_EXPERTS, 0))
    ranked = scores + tl.load(CORR + tid, tid < NUM_EXPERTS, -1e30)
    total = tl.zeros((E,), tl.float32)
    for r in tl.static_range(TOP_K):
        index = tl.argmax(ranked, axis=0)
        value = tl.sum(tl.where(tid == index, scores, 0.0), axis=0)
        tl.store(INDICES + tid, index, tid == r)
        tl.store(WEIGHTS + tid, value, tid == r)
        total += tl.where(tid == r, value, 0.0)
        ranked = tl.where(tid == index, -1e30, ranked)
    scale = ROUTE_SCALE / (tl.sum(total, axis=0) + 1e-20)
    w = tl.load(WEIGHTS + tid, tid < TOP_K, 0)
    tl.store(WEIGHTS + tid, w * scale, tid < TOP_K)


def fused_route(x, gate_weight, score_correction, top_k, route_scale):
    """Single-token adapter for the batched router."""
    weights, indices = fused_route_batch(x, gate_weight, score_correction, top_k, route_scale)
    return weights[0], indices[0]


def fused_route_batch(x, gate_weight, score_correction, top_k, route_scale):
    """Sigmoid gate, bias-corrected top-k and route normalization on device."""
    experts, hidden = gate_weight.shape
    rows = x.numel() // hidden
    logits = x.new_zeros((rows, experts), dtype=torch.float32)
    _route_logits[(triton.cdiv(hidden, 64), rows)](
        x.reshape(-1).contiguous(),
        gate_weight,
        logits,
        hidden,
        triton.next_power_of_2(experts),
        experts,
        64,
        num_warps=4,
    )
    weights = x.new_empty((rows, top_k), dtype=torch.float32)
    indices = torch.empty((rows, top_k), dtype=torch.int32, device=x.device)
    _route_select[(rows,)](
        logits,
        score_correction,
        weights,
        indices,
        triton.next_power_of_2(experts),
        experts,
        top_k,
        route_scale,
        num_warps=8,
    )
    return weights, indices


@triton.jit
def _expert_loop(
    X,
    W,
    S,
    OUTER,
    IDX,
    N: tl.constexpr,
    K: tl.constexpr,
    NVFP4: tl.constexpr,
    SHARED: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QP8: tl.constexpr,
    SP16: tl.constexpr,
    QP4: tl.constexpr,
    SP32: tl.constexpr,
):
    route = tl.program_id(0)
    expert = tl.load(IDX + route).to(tl.int32)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    row = (expert * N + n)[:, None]
    outer = tl.load(OUTER + expert) if NVFP4 else 1.0
    acc = tl.zeros((16, BN), tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        if NVFP4:
            q = tl.arange(0, QP8)
            vq = (n[:, None] < N) & (q[None, :] < BK // 8) & ((k0 // 8) + q[None, :] < K // 8)
            v = tl.load(W + row * (K // 8) + (k0 // 8) + q[None, :], vq, 0)
            j = tl.arange(0, 8)
            code = ((v[:, :, None] >> (4 * j)[None, None, :]) & 15).to(tl.int32)
            mag = code & 7
            normal = ((126 << 23) + (mag << 22)).to(tl.float32, bitcast=True)
            magnitude = tl.where(mag < 2, mag.to(tl.float32) * 0.5, normal)
            fp4 = tl.where((code & 8) != 0, -magnitude, magnitude)
            sv = (
                (n[:, None] < N)
                & (tl.arange(0, SP16)[None, :] < BK // 16)
                & ((k0 // 16) + tl.arange(0, SP16)[None, :] < K // 16)
            )
            fp4 = tl.reshape(fp4, (BN, SP16, 16))
            s = tl.load(S + row * (K // 16) + (k0 // 16) + tl.arange(0, SP16)[None, :], sv, 0)
            s = tl.reshape(s.to(tl.float8e4nv, bitcast=True).to(tl.float32), (BN, SP16, 1))
            w = tl.reshape(fp4 * s * outer, (BN, BK)).to(tl.bfloat16)
        else:
            q = tl.arange(0, QP4)
            vq = (n[:, None] < N) & (q[None, :] < BK // 4) & ((k0 // 4) + q[None, :] < K // 4)
            v = tl.load(W + row * (K // 4) + (k0 // 4) + q[None, :], vq, 0)
            j = tl.arange(0, 4)
            b = tl.reshape((v[:, :, None] >> (8 * j)[None, None, :]) & 255, (BN, QP4, 4))
            fp8 = tl.reshape(b.to(tl.uint8).to(tl.float8e4nv, bitcast=True).to(tl.float32), (BN, SP32, 32))
            sv = (
                (n[:, None] < N)
                & (tl.arange(0, SP32)[None, :] < BK // 32)
                & ((k0 // 32) + tl.arange(0, SP32)[None, :] < K // 32)
            )
            s = tl.load(S + row * (K // 32) + (k0 // 32) + tl.arange(0, SP32)[None, :], sv, 127)
            s = tl.reshape(tl.exp2(s.to(tl.float32) - 127), (BN, SP32, 1))
            w = tl.reshape(fp8 * s, (BN, BK)).to(tl.bfloat16)
        x = tl.load(X + (0 if SHARED else route * K) + k, k < K, 0).to(tl.bfloat16)
        acc = tl.dot(tl.zeros((16, BK), tl.bfloat16) + x[None, :], tl.trans(w), acc)
    return tl.sum(acc * (tl.arange(0, 16) == 0)[:, None].to(tl.float32), axis=0), n


@triton.jit
def _gate_up_decode(
    X,
    W,
    S,
    OUTER,
    IDX,
    ACT,
    N: tl.constexpr,
    K: tl.constexpr,
    NVFP4: tl.constexpr,
    GATE_CAP,
    UP_CAP,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QP8: tl.constexpr,
    SP16: tl.constexpr,
    QP4: tl.constexpr,
    SP32: tl.constexpr,
):
    route = tl.program_id(0)
    row, n = _expert_loop(X, W, S, OUTER, IDX, N, K, NVFP4, True, BN, BK, QP8, SP16, QP4, SP32)
    pair = tl.reshape(row, (BN // 2, 2))
    even = (tl.arange(0, 2) == 0)[None, :].to(tl.float32)
    gate = tl.sum(pair * even, axis=1)
    up = tl.sum(pair * (1 - even), axis=1)
    activated = (
        GATE_CAP
        * tl.extra.cuda.libdevice.tanh(gate / GATE_CAP)
        * tl.sigmoid(gate)
        * UP_CAP
        * tl.extra.cuda.libdevice.tanh(up / UP_CAP)
    )
    column = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(ACT + route * (N // 2) + column, activated.to(tl.bfloat16), column < N // 2)


@triton.jit
def _down_decode(
    X,
    W,
    S,
    OUTER,
    IDX,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    NVFP4: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QP8: tl.constexpr,
    SP16: tl.constexpr,
    QP4: tl.constexpr,
    SP32: tl.constexpr,
):
    route = tl.program_id(0)
    row, n = _expert_loop(X, W, S, OUTER, IDX, N, K, NVFP4, False, BN, BK, QP8, SP16, QP4, SP32)
    tl.store(OUT + route * N + n, row, n < N)


def _packed_layout(projection):
    packed_cols = projection.weight.shape[2]
    input_size = packed_cols * 2 if projection.nvfp4 else packed_cols
    weight = projection.weight.view(torch.int32)
    outer = projection.outer_scale if projection.nvfp4 else projection.scales
    return weight, projection.scales.view(torch.uint8), outer, input_size


def expert_gate_up(x, indices, projection, gate_cap, up_cap, block_n=64, block_k=128):
    """Grouped gate/up projection with fused softcapped SwiGLU for one token."""
    weight, scales, outer, input_size = _packed_layout(projection)
    routes = indices.numel()
    output_size = projection.weight.size(1)
    activated = x.new_empty((routes, output_size // 2))
    _gate_up_decode[(routes, triton.cdiv(output_size, block_n))](
        x.reshape(-1).contiguous(),
        weight,
        scales,
        outer,
        indices,
        activated,
        output_size,
        input_size,
        projection.nvfp4,
        gate_cap,
        up_cap,
        block_n,
        block_k,
        triton.next_power_of_2(block_k // 8),
        triton.next_power_of_2(block_k // 16),
        triton.next_power_of_2(block_k // 4),
        triton.next_power_of_2(block_k // 32),
        num_warps=8,
        num_stages=3,
    )
    return activated


def expert_down(activated, indices, projection, block_n=64, block_k=128):
    """Grouped down projection; per-route rows are combined by the caller."""
    weight, scales, outer, input_size = _packed_layout(projection)
    routes = indices.numel()
    output_size = projection.weight.size(1)
    output = activated.new_empty((routes, output_size))
    _down_decode[(routes, triton.cdiv(output_size, block_n))](
        activated.contiguous(),
        weight,
        scales,
        outer,
        indices,
        output,
        output_size,
        input_size,
        projection.nvfp4,
        block_n,
        block_k,
        triton.next_power_of_2(block_k // 8),
        triton.next_power_of_2(block_k // 16),
        triton.next_power_of_2(block_k // 4),
        triton.next_power_of_2(block_k // 32),
        num_warps=8,
        num_stages=3,
    )
    return output


@triton.jit
def _ll_gemm(
    A,
    B,
    C,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PART_K: tl.constexpr,
):
    # Low-latency dense BF16 GEMM for tiny M: A (M, K), B (N, K) row-major,
    # C (M, N). Rows of A beyond M are masked, so M=1 broadcasts through the
    # mma M dimension while weights are streamed exactly once.
    offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.program_id(2) * PART_K + tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, PART_K, BLOCK_K):
        k = k0 + offs_k
        a = tl.load(a_ptrs, (offs_m[:, None] < M) & (k[None, :] < K), 0).to(tl.bfloat16)
        b = tl.load(b_ptrs, (offs_n[:, None] < N) & (k[None, :] < K), 0).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    tl.store(
        C + tl.program_id(2) * M * N + offs_m[:, None] * N + offs_n[None, :],
        acc.to(C.dtype.element_ty),
        (offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _ll_dotprod(A, B, C, M, N, K, MAXM: tl.constexpr, BS: tl.constexpr, VEC: tl.constexpr):
    # One CTA per output column: threads stripe K with vectorized loads and
    # reduce across lanes, so a single-token projection streams weights at
    # full bandwidth with one CTA per column (vLLM ll_bf16 dotprod style).
    n = tl.program_id(0)
    lane = tl.arange(0, BS)
    for m in tl.static_range(MAXM):
        acc = tl.zeros((BS,), tl.float32)
        for k0 in range(0, K, BS * VEC):
            k = k0 + lane[:, None] * VEC + tl.arange(0, VEC)[None, :]
            b = tl.load(B + n * K + k, k < K, 0).to(tl.float32)
            a = tl.load(A + m * K + k, (k < K) & (m < M), 0).to(tl.float32)
            acc += tl.sum(a * b, axis=1)
        total = tl.sum(acc, axis=0)
        if m < M:
            tl.store(C + m * N + n, total.to(C.dtype.element_ty))


def ll_gemm_dotprod(x, weight, out_dtype=None, bs=256, vec=8):
    """Dot-product GEMM for decode-sized batches: one CTA per output column."""
    flat = x.reshape(-1, x.size(-1))
    rows, input_size = flat.shape
    output_size = weight.size(0)
    maxm = 1 if rows == 1 else 4
    output = flat.new_empty((rows, output_size), dtype=out_dtype or x.dtype)
    _ll_dotprod[(output_size,)](
        flat.contiguous(),
        weight.contiguous(),
        output,
        rows,
        output_size,
        input_size,
        maxm,
        bs,
        vec,
        num_warps=bs // 32,
    )
    return output.view(*x.shape[:-1], output_size)


def ll_gemm(x, weight, out_dtype=None, block_n=64, block_k=128):
    """BF16 projection for decode-sized batches (M <= 16) with FP32 accumulate."""
    if x.size(-1) >= 512 and x.reshape(-1, x.size(-1)).size(0) <= 4:
        return ll_gemm_dotprod(x, weight, out_dtype=out_dtype)
    flat = x.reshape(-1, x.size(-1))
    rows, input_size = flat.shape
    output_size = weight.size(0)
    if output_size >= 8192 or output_size < 2048:
        block_n = 32
    block_m = 16 if rows <= 16 else 64
    # Narrow outputs otherwise leave most SMs idle. Split K deterministically
    # for verification-sized batches, then reduce FP32 partials before casting.
    splits = 1
    if rows <= 16 and input_size >= 1024 and output_size <= 3072:
        splits = 8 if output_size < 2048 else 4
        block_n = 32
    partials = flat.new_empty((splits, rows, output_size), dtype=torch.float32) if splits > 1 else None
    output = flat.new_empty((rows, output_size), dtype=out_dtype or x.dtype)
    _ll_gemm[(triton.cdiv(output_size, block_n), triton.cdiv(rows, block_m), splits)](
        flat.contiguous(),
        weight.contiguous(),
        output if partials is None else partials,
        rows,
        output_size,
        input_size,
        block_m,
        block_n,
        block_k,
        triton.cdiv(input_size, splits * block_k) * block_k,
        num_warps=8,
        num_stages=3,
    )
    if partials is not None:
        _ll_reduce[(triton.cdiv(rows * output_size, 256),)](partials, output, splits, rows * output_size, 256)
    return output.view(*x.shape[:-1], output_size)


@triton.jit
def _ll_reduce(P, Y, SPLITS: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split = tl.arange(0, SPLITS)
    partials = tl.load(P + split[:, None] * SIZE + x[None, :], x[None, :] < SIZE, 0)
    tl.store(Y + x, tl.sum(partials, 0), x < SIZE)
