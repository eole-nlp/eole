"""Deterministic CUDA parity checks for each implementation module in eole.triton."""

from math import prod
import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def cuda_triton():
    if not torch.cuda.is_available():
        if os.environ.get("EOLE_REQUIRE_GPU_TESTS") == "1":
            pytest.fail("CUDA is required for Triton parity tests")
        pytest.skip("requires CUDA")
    if os.environ.get("EOLE_REQUIRE_GPU_TESTS") == "1":
        import triton  # noqa: F401
    else:
        pytest.importorskip("triton")
    with torch.inference_mode():
        yield


def grid(*shape, dtype=torch.float32):
    return torch.linspace(-24, 24, prod(shape), device="cuda").reshape(shape).to(dtype)


def check(actual, expected, *, atol=0):
    torch.testing.assert_close(actual, expected, rtol=0, atol=atol)


def test_bf16_gemv():
    from eole.triton.bf16_gemv import bf16_gemv

    x = grid(1, 257, dtype=torch.bfloat16)
    weight = torch.eye(257, device="cuda", dtype=x.dtype)[[0, 3, 128, 253, 256]]
    check(bf16_gemv(x, weight), F.linear(x, weight))


def test_block_float_moe():
    from eole.triton.block_float_moe import expert_gemv
    from tests.test_inkling2 import _expert_weight

    x = (grid(3, 96) / 24).bfloat16()
    codes = (grid(3, 5, 96).roll(17, -1) / 24).to(torch.float8_e4m3fn)
    layer = _expert_weight(
        {"w": codes, "w_scale": torch.full((3, 5, 3), 125, dtype=torch.uint8, device="cuda")}, codes.shape
    )
    ids = torch.tensor([2, 0, 1], device="cuda")
    expected = (layer(ids, x.dtype).float() @ x.float().unsqueeze(-1)).squeeze(-1).bfloat16()
    check(expert_gemv(layer, x, ids, shared_input=False), expected, atol=0.016)


def test_dflash2():
    from eole.triton.dflash2 import norm_rope

    x = grid(1, 2, 5, 32, dtype=torch.bfloat16)
    weight = (1 + grid(32) / 64).bfloat16()
    angles = grid(5, 16).repeat(1, 2)
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    eps = 1e-5
    norm = (x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()).bfloat16() * weight
    left, right = norm.chunk(2, dim=-1)
    expected = norm * cos + torch.cat((-right, left), dim=-1) * sin
    check(norm_rope(x, weight, eps, (cos, sin)), expected, atol=0.016)


def test_fp8_kv():
    from eole.triton.fp8_kv import append

    key = grid(2, 3, 1, 32)
    value = key.flip((-1,)).contiguous()
    key_cache = torch.zeros((2, 7, 1, 32), device="cuda", dtype=torch.float8_e4m3fn)
    value_cache = torch.zeros_like(key_cache)
    append(key, value, key_cache, value_cache, torch.tensor([2, -1], device="cuda"), 0.03125, 0.125)
    for cache, data, scale in ((key_cache, key, 0.03125), (value_cache, value, 0.125)):
        expected = torch.zeros_like(cache)
        expected[0, 2:5] = (data[0] / scale).clamp(-448, 448).to(cache.dtype)
        check(cache.view(torch.uint8), expected.view(torch.uint8))


def test_fused_moe():
    from eole.triton.fused_moe import fused_experts_impl

    x = grid(9, 64) / 8
    w1 = grid(2, 128, 64).roll(11, -1) / 1024
    w2 = grid(2, 64, 64).roll(7, -1) / 2048
    ids = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32).expand(9, 2).contiguous()
    weights = torch.tensor([[0.75, 0.25]], device="cuda").expand(9, 2).contiguous()
    check(fused_experts_impl(x, w1, w2, weights, ids), moe_reference(x, w1, w2, weights, ids), atol=2e-5)


@pytest.mark.parametrize(
    ("activation", "kernel_activation"),
    [("gated-silu", "silu"), ("gated-gelu", "gelu"), ("gated-gelu-tanh", "gelu"), ("relu", "relu")],
)
def test_resident_moe_activation_dispatch(activation, kernel_activation):
    from types import SimpleNamespace

    from eole.modules.mlp.transformer_mlp import MLP
    from eole.modules.moe.expert_execution import ResidentExpertExecutor

    config = SimpleNamespace(hidden_size=64, transformer_ff=64, add_ffnbias=False, mlp_activation_fn=activation)
    experts = torch.nn.ModuleList([MLP(config).cuda().half() for _ in range(2)]).eval()
    for i, expert in enumerate(experts):
        for j, param in enumerate(expert.parameters()):
            param.copy_(grid(*param.shape).roll(7 * i + 11 * j, -1) / 512)

    executor = ResidentExpertExecutor(experts, kernel_activation)
    x = (grid(9, 64) / 24).half()
    ids = torch.tensor([[1], [0], [1]], device="cuda").repeat(3, 1)
    weights = torch.ones_like(ids, dtype=x.dtype)
    executor._maybe_init_quant_weights(x.device, x.dtype)
    expected = executor.execute(x, weights, ids, training=True)
    check(executor.execute(x, weights, ids), expected, atol=0.002)
    assert (executor._w1 is not None) == (activation == "gated-silu")


def moe_reference(x, w1, w2, weights, ids):
    selected = ids.long()
    gate, up = (w1[selected] @ x.float()[:, None, :, None]).squeeze(-1).chunk(2, dim=-1)
    activated = (F.silu(gate) * up).to(x.dtype).float()
    products = (w2[selected] @ activated.unsqueeze(-1)).squeeze(-1) * weights[..., None]
    return products.to(x.dtype).sum(1)


def pack_nibbles(values, dimension):
    unpacked = values.movedim(dimension, -1).unflatten(-1, (-1, 8))
    shifts = torch.arange(8, device=values.device) * 4
    return (unpacked << shifts).sum(-1).to(torch.int32).movedim(-1, dimension).contiguous()


@pytest.mark.parametrize("kpacked", [True, False], ids=["gptq", "awq"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_moe_int4(kpacked, dtype):
    from eole.triton.fused_moe_int4 import fused_experts_int4_impl

    def bank(inputs, outputs):
        k = torch.arange(inputs, device="cuda")[None, :, None]
        n = torch.arange(outputs, device="cuda")[None, None, :]
        expert = torch.arange(3, device="cuda")[:, None, None]
        codes = (k + n * 3 + expert * 5) % 16
        groups = k[:, ::32]
        zeros = 7 + (groups // 32 + n + expert) % 3
        scales = ((1 + (n + expert + groups // 32) % 3) / 256).float()
        dequantized = ((codes - zeros.repeat_interleave(32, 1)) * scales.repeat_interleave(32, 1)).transpose(1, 2)
        return (pack_nibbles(codes, 1 if kpacked else 2), scales, pack_nibbles(zeros, 2)), dequantized

    x = (grid(11, 96) / 8).to(dtype)
    first, w1 = bank(96, 128)
    second, w2 = bank(64, 96)
    ids = (torch.arange(22, device="cuda").reshape(11, 2) + 1) % 3
    weights = torch.tensor([[0.75, 0.25]], device="cuda").expand(11, 2).contiguous()
    output = torch.full_like(x, 1000)
    actual = fused_experts_int4_impl(
        x, *first, *second, weights, ids, group_size=32, kpacked=kpacked, output_buf=output
    )
    assert actual.data_ptr() == output.data_ptr()
    check(actual, moe_reference(x, w1, w2, weights, ids), atol=3e-5)


def test_gdn_ab():
    from eole.triton.gdn_ab import project_ab

    weight = torch.eye(128, device="cuda", dtype=torch.bfloat16)[:64].contiguous()
    for rows in (1, 2, 3, 4):
        x = grid(1, rows, 128, dtype=torch.bfloat16)
        check(project_ab(x, weight), F.linear(x, weight))


def test_gdn_fused():
    from eole.triton.gdn_fused import gdn_gates

    a, b = grid(512, 4, dtype=torch.bfloat16), grid(512, 4, dtype=torch.bfloat16).flip((0,))
    bias = torch.tensor([-1.0, -0.5, 0.5, 1.0], device="cuda")
    log = torch.tensor([-1.0, 0.0, 0.5, 1.0], device="cuda")
    g, beta = gdn_gates(a, b, bias, log)
    check(g, -log.exp() * F.softplus(a.float() + bias))
    check(beta, b.sigmoid())


def test_gdn_verify():
    from eole.triton.gdn_verify import try_verify

    # A single active key coordinate makes the update a scalar interpolation
    # per value column. Its magnitude keeps the normalization epsilon below
    # one FP32 ulp, so the normalized vector is exactly a unit vector.
    values = grid(2, 4, 3, 128, dtype=torch.bfloat16)
    keys = torch.zeros_like(values)
    keys[..., 0] = 16
    decay = torch.zeros(values.shape[:-1], device="cuda")
    beta = torch.full_like(decay, 0.5, dtype=values.dtype)
    initial = values.new_zeros(2, 3, 128, 128)
    assert try_verify(keys, keys, values, decay, beta, initial.float()) is None
    actual, final = try_verify(keys, keys, values, decay, beta, initial)
    expected = []
    state = torch.zeros_like(values[:, 0])
    for row in values.unbind(1):
        updated = state.float() + (row.float() - state.float()) * 0.5
        expected.append((updated * (128**-0.5)).bfloat16())
        state = updated.bfloat16()
    check(actual, torch.stack(expected, dim=1))
    expected_state = torch.zeros_like(initial)
    expected_state[:, :, 0] = state
    check(final, expected_state)


def test_host_gather():
    from eole.triton.host_gather import gather_host_rows

    rows = grid(13, 37, dtype=torch.bfloat16).cpu()
    shards = [part.pin_memory() for part in rows.split((3, 5, 5))]
    starts = torch.tensor([0, 3, 8, 13], device="cuda")
    pointers = torch.tensor([part.data_ptr() for part in shards], device="cuda")
    ids = torch.tensor([-1, 0, 2, 3, 7, 8, 12, 13, 3])
    expected = rows[ids.clamp(0, 12)].masked_fill(((ids < 0) | (ids >= 13))[:, None], 0)
    actual = gather_host_rows(ids.cuda(), starts, pointers, width=37, dtype=rows.dtype)
    check(actual.cpu().view(torch.uint8), expected.view(torch.uint8))


def test_index_select():
    from eole.triton.index_select import index_select_topk

    pooled = grid(1, 131, 80)
    queries = torch.ones((1, 1, 2, 80), device="cuda")
    complete = torch.tensor([128], device="cuda")
    scores = (queries[0, 0] @ pooled[0, :128].T).relu().sum(0)
    expected = scores.argsort(descending=True, stable=True)[:11].sort().values
    actual = index_select_topk(queries, pooled, complete, 11)
    check(actual.flatten().sort().values, expected)


def test_looped_decode():
    from eole.triton.looped_decode import fused_route_batch

    x = grid(11, 65)
    weight = torch.eye(65, device="cuda")[[0, 12, 31, 44, 64]] / 4
    correction = torch.arange(5, device="cuda") / 64
    score = F.linear(x, weight).sigmoid()
    expected_ids = (score + correction).topk(2).indices
    expected_weights = score.gather(1, expected_ids)
    expected_weights = 2 * expected_weights / expected_weights.sum(-1, keepdim=True)
    actual_weights, actual_ids = fused_route_batch(x, weight, correction, 2, 2.0)
    check(actual_ids.long(), expected_ids)
    check(actual_weights, expected_weights, atol=5e-7)


def test_looped_decoder():
    from eole.triton.looped_decoder import situ

    x = grid(7, 38)
    gate, up = x.unflatten(-1, (-1, 2)).unbind(-1)
    expected = (4 * (gate / 4).tanh()) * gate.sigmoid() * (7 * (up / 7).tanh())
    check(situ(x, 4.0, 7.0), expected, atol=8e-6)


def test_moe_fuse():
    from eole.triton.moe_fuse import silu_mul, weighted_sum

    a = grid(7, 151)
    b = a.flip((-1,)).contiguous() / 24
    check(silu_mul(a, b), F.silu(a) * b, atol=4e-6)
    weights = torch.arange(1, 8, device="cuda") / 16
    check(weighted_sum(a, weights), (a * weights[:, None]).sum(0), atol=4e-6)


def require_blackwell():
    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("requires Blackwell SM12x")


@pytest.mark.gpu_optional
def test_nvfp4_expert_gemv():
    from eole.triton.nvfp4_expert_gemv import project

    require_blackwell()
    x = grid(2, 512, dtype=torch.bfloat16) / 16
    packed = torch.arange(2 * 17 * 256, device="cuda").reshape(2, 17, 256).byte()
    scale = torch.full((2, 17, 32), 0.125, device="cuda").to(torch.float8_e4m3fn)
    outer = torch.tensor([0.125, 0.25], device="cuda")
    ids = torch.tensor([[1], [0]], device="cuda")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    dequantized = values[codes].float() * scale.float().repeat_interleave(16, -1) * outer[:, None, None]
    expected = (dequantized[ids.flatten()] @ x.float().unsqueeze(-1)).squeeze(-1).bfloat16()
    check(project(x, (packed, scale, outer), ids, True), expected, atol=0.016)


@pytest.mark.gpu_optional
def test_nvfp4_moe():
    from eole.triton.nvfp4_moe import quantize_rows
    from tests.test_native_fp4_moe import reference_quantize

    require_blackwell()
    x = grid(7, 96, dtype=torch.bfloat16)
    x[0].zero_()
    actual = quantize_rows(x)
    expected = reference_quantize(x)
    check(actual[0], expected[0])
    check(actual[1].view(torch.uint8), expected[1].view(torch.uint8))
    check(actual[2], expected[2], atol=2e-9)


def test_qsa_decode():
    from eole.triton.qsa_decode import qsa_decode

    q = grid(1, 1, 4, 32) / 24
    k = grid(1, 515, 2, 32).roll(11, -1) / 24
    v = k.flip((1,)).contiguous()
    mask = (torch.arange(515, device="cuda") % 3 == 0).view(1, 1, 1, -1)
    scale = 32**-0.5
    key, value = (z.repeat_interleave(2, 2).transpose(1, 2) for z in (k, v))
    scores = (q.transpose(1, 2) @ key.transpose(-1, -2)) * scale
    expected = (scores.masked_fill(~mask, -torch.inf).softmax(-1) @ value).transpose(1, 2)
    check(qsa_decode(q, k, v, mask, scale), expected, atol=2e-5)


def test_relative_attention():
    from eole.triton.relative_attention import write_normalized_kv

    key, value = grid(1, 3, 2, 32), grid(1, 3, 2, 32).flip((-1,)).contiguous()
    kc = torch.zeros((1, 2, 7, 32), device="cuda")
    vc = torch.zeros_like(kc)
    positions = torch.tensor([6, 7, 8], device="cuda")
    write_normalized_kv(key, value, kc, vc, positions, 7, 2.0, 1e-5)
    expected_key, expected_value = torch.zeros_like(kc), torch.zeros_like(vc)
    expected_key[:, :, positions % 7] = (key * (2 / (key.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1)).transpose(
        1, 2
    )
    expected_value[:, :, positions % 7] = (
        value * (value.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    ).transpose(1, 2)
    check(kc, expected_key, atol=2e-7)
    check(vc, expected_value, atol=3e-7)


def test_residual():
    from eole.triton.residual import sigmoid_scaled, silu_scaled

    x = grid(9, 131)
    check(silu_scaled(x, 0.5), F.silu(x * 0.5), atol=2e-6)
    check(sigmoid_scaled(x, 1.0, 2.0), x.sigmoid() * 2, atol=3e-7)


def test_router_topk():
    from eole.triton.router_topk import router_topk

    score = grid(1, 37).roll(9, -1)
    actual_weights, actual_ids = router_topk(score, 4, renormalize=True)
    expected_weights, expected_ids = score.softmax(-1).topk(4)
    check(actual_ids.long(), expected_ids)
    check(actual_weights, expected_weights / expected_weights.sum(-1, keepdim=True), atol=3e-7)
