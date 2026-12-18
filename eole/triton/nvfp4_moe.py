# SPDX-License-Identifier: Apache-2.0
# Quantization helpers adapted from vLLM (6beda2a3a), Copyright contributors to the vLLM project.
# See licenses/vllm-Apache-2.0.txt.
"""Native NVFP4 activation quantization and grouped Blackwell expert products.

Weights retain their checkpoint layout. Activations use the reference
fouroversix-MAE rule: one outer scale per row and E4M3 scales per 16 values.
The projection kernel issues block-scaled E2M1 matrix multiplication directly.
"""

import torch
import triton
import triton.language as tl

FP32_MAX = tl.constexpr(3.4028234663852886e38)


@triton.jit
def _pack_roundtrip(x):
    low, high = tl.split(x)
    packed, halves = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $3, $2; " "cvt.u32.u8 $0, b; cvt.rn.f16x2.e2m1x2 $1, b; }",
        "=r,=r,f,f",
        [low, high],
        dtype=(tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )
    low = (halves & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
    high = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return packed.to(tl.uint8), tl.join(low, high).to(tl.float32)


@triton.jit
def _block_error(x, reconstructed):
    groups: tl.constexpr = x.shape[0]
    error = tl.abs(reconstructed - x)
    for width in tl.static_range(3, -1, -1):
        low, high = tl.split(tl.reshape(error, (groups, 1 << width, 2)))
        error = low + high
    return tl.reshape(error, (groups,))


@triton.jit
def _block_scales(block_max, encoder_scale, decoder_scale):
    """The 6.0- and 4.0-based block scales of blocks with max |x| `block_max`
    and their inverses."""
    scale6 = tl.minimum(block_max * (encoder_scale * (1.0 / 6.0)), 448.0)
    scale4 = tl.minimum(block_max * (encoder_scale * 0.25), 448.0)
    scale6 = scale6.to(tl.float8e4nv).to(tl.float32)
    scale4 = scale4.to(tl.float8e4nv).to(tl.float32)
    inverse6 = tl.minimum(tl.div_rn(1.0, scale6 * decoder_scale), FP32_MAX)
    inverse4 = tl.minimum(tl.div_rn(1.0, scale4 * decoder_scale), FP32_MAX)
    return scale6, scale4, inverse6, inverse4


@triton.jit
def _quantize_block(x, encoder_scale, decoder_scale, outer_scale, BLOCK: tl.constexpr):
    x = tl.reshape(x, (BLOCK // 16, 16))
    scale6, scale4, inverse6, inverse4 = _block_scales(tl.max(tl.abs(x), 1), encoder_scale, decoder_scale)
    packed6, rounded6 = _pack_roundtrip(tl.reshape(x * inverse6[:, None], (BLOCK // 16, 8, 2)))
    packed4, rounded4 = _pack_roundtrip(tl.reshape(x * inverse4[:, None], (BLOCK // 16, 8, 2)))
    reconstructed6 = tl.reshape(rounded6, (BLOCK // 16, 16)) * scale6[:, None]
    reconstructed4 = tl.reshape(rounded4, (BLOCK // 16, 16)) * scale4[:, None]
    error6 = _block_error(x, reconstructed6 * outer_scale)
    error4 = _block_error(x, reconstructed4 * outer_scale)
    choose4 = error4 < error6
    packed = tl.reshape(tl.where(choose4[:, None], packed4, packed6), (BLOCK // 2,))
    scales = tl.where(choose4, scale4, scale6).to(tl.float8e4nv)
    return packed, scales


@triton.jit
def _scale_offset(row, group, COLS: tl.constexpr):
    # R8c4: eight rows by four block-scale columns share one contiguous tile.
    return ((row // 8) * (COLS // 4) + group // 4) * 32 + (row % 8) * 4 + group % 4


@triton.jit
def _quantize_rows(X, Q, S, OUTER, K: tl.constexpr, BLOCK: tl.constexpr, SWIZZLED: tl.constexpr, SCOLS: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    values = tl.load(X + row * K + cols, cols < K, 0).to(tl.float32)
    amax = tl.max(tl.abs(values), 0)
    encoder = tl.minimum(tl.div_rn(1536.0, amax), FP32_MAX)
    decoder = tl.div_rn(1.0, encoder)
    outer = amax * (1.0 / 1536.0)
    packed, scales = _quantize_block(values, encoder, decoder, outer, BLOCK)
    qcols = tl.arange(0, BLOCK // 2)
    groups = tl.arange(0, BLOCK // 16)
    tl.store(Q + row * (K // 2) + qcols, packed, qcols < K // 2)
    offset = _scale_offset(row, groups, SCOLS) if SWIZZLED else row * (K // 16) + groups
    tl.store(S + offset, scales, groups < K // 16)
    tl.store(OUTER + row, outer)


def quantize_rows(x, *, swizzled=False):
    """Return row-major packed E2M1, E4M3 block scales and FP32 outer scales."""
    rows, width = x.shape
    if x.device.type != "cuda" or torch.version.cuda is None or torch.cuda.get_device_capability(x.device)[0] != 12:
        raise ValueError("Native FP4 activation quantization requires Blackwell CUDA (SM120/121)")
    if width % 16:
        raise ValueError("NVFP4 activation width must be divisible by 16")
    packed = torch.empty((rows, width // 2), device=x.device, dtype=torch.uint8)
    scale_rows = triton.cdiv(rows, 8) * 8 if swizzled else rows
    scale_cols = triton.cdiv(width // 16, 4) * 4 if swizzled else width // 16
    scales = torch.empty((scale_rows, scale_cols), device=x.device, dtype=torch.float8_e4m3fn)
    outer = torch.empty((rows,), device=x.device, dtype=torch.float32)
    _quantize_rows[(rows,)](
        x.contiguous(), packed, scales, outer, width, triton.next_power_of_2(width), swizzled, scale_cols, num_warps=8
    )
    return packed, scales, outer


@triton.jit
def _native_grouped(
    A,
    AS,
    AO,
    W,
    WS,
    WO,
    SORTED,
    EXPERTS,
    COUNT,
    OUT,
    ROUTES: tl.constexpr,
    TOP_K: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SCOLS: tl.constexpr,
    SHARED: tl.constexpr,
    ROW_SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(COUNT):
        return
    route = tl.load(SORTED + block * BM + tl.arange(0, BM))
    valid = route < ROUTES
    expert = tl.load(EXPERTS + block).to(tl.int64)
    row = route // TOP_K if SHARED else route
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        packed = start * (BK // 2) + tl.arange(0, BK // 2)
        group = start * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(
            A + row[:, None].to(tl.int64) * (K // 2) + packed[None, :], valid[:, None] & (packed[None, :] < K // 2), 0
        )
        a_scale = tl.load(
            AS + _scale_offset(row[:, None].to(tl.int64), group[None, :], SCOLS),
            valid[:, None] & (group[None, :] < K // 16),
            0.0,
        )
        w = tl.load(
            W + (expert * N + col[None, :]) * (K // 2) + packed[:, None],
            (col[None, :] < N) & (packed[:, None] < K // 2),
            0,
        )
        w_scale = tl.load(
            WS + (expert * N + col[:, None]) * (K // 16) + group[None, :],
            (col[:, None] < N) & (group[None, :] < K // 16),
            0.0,
        )
        acc = tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1", acc)
    if ROW_SCALE:
        acc *= tl.load(WO + expert * N + col, col < N, 0)[None, :]
    else:
        acc *= tl.load(WO + expert)
    acc *= tl.load(AO + row, valid, 0)[:, None]
    tl.store(OUT + route[:, None].to(tl.int64) * N + col[None, :], acc, valid[:, None] & (col[None, :] < N))


def project_bank(x, bank, routing, *, top_k, shared_input):
    """Apply a packed expert bank, including banks with per-output-row scales."""
    weight, weight_scales, weight_outer = bank
    rows, experts, padded = routing
    num_routes = x.size(0) * top_k if shared_input else x.size(0)
    n = weight.size(1)
    k = x.size(1)
    packed, scales, outer = quantize_rows(x, swizzled=True)
    out = x.new_empty((num_routes, n))
    # Each nonempty expert tile contains at least one real route.
    # Tight launch bounds matter for tiny decode/verification batches.
    _native_grouped[(min(experts.numel(), num_routes), triton.cdiv(n, 64))](
        packed,
        scales,
        outer,
        weight,
        weight_scales,
        weight_outer,
        rows,
        experts,
        padded,
        out,
        num_routes,
        top_k,
        n,
        k,
        scales.size(1),
        shared_input,
        weight_outer.ndim == 2,
        32,
        64,
        512,
        num_warps=4,
        num_stages=3,
    )
    return out


def project(layer, x, routing, *, top_k, shared_input):
    """Apply one checkpoint NVFP4 expert matrix to grouped token routes."""
    if not layer.nvfp4:
        raise ValueError("Native FP4 products require NVFP4 expert weights")
    return project_bank(
        x,
        (layer.weight, layer.scales, layer.outer_scale),
        routing,
        top_k=top_k,
        shared_input=shared_input,
    )


def native_experts(experts, inputs, weights, indices):
    """Run grouped W4A4 experts on SM120/121, including both activations."""
    from eole.modules.moe.moe_quant_utils import _moe_align_block_size

    from eole.triton.looped_decoder import situ

    routing = _moe_align_block_size(indices, 32, experts.gate_up.weight.size(0))
    top_k = indices.size(1)
    gate_up = project(experts.gate_up, inputs, routing, top_k=top_k, shared_input=True)
    activated = situ(gate_up, experts.gate_softcap, experts.up_softcap)
    routes = project(experts.down, activated, routing, top_k=top_k, shared_input=False)
    routes = routes.view(inputs.size(0), top_k, inputs.size(1))
    return (routes.float() * weights[..., None]).sum(1).to(inputs.dtype)
