import pytest
import torch


@pytest.mark.gpu
@pytest.mark.gpu_optional
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires Blackwell CUDA",
)
@pytest.mark.parametrize("shared", [False, True])
@torch.inference_mode()
def test_nvfp4_project_matches_dequantized_reference(shared):
    from eole.triton.nvfp4_expert_gemv import project

    torch.manual_seed(23)
    device = "cuda"
    ids = torch.tensor([[2, 0, 1], [1, 0, 2]], device=device)
    weight = torch.randint(0, 256, (3, 17, 256), dtype=torch.uint8, device=device)
    scales = torch.rand(3, 17, 32, device=device).to(torch.float8_e4m3fn)
    outer = torch.tensor([0.125, 0.25, 0.5], device=device)
    x = torch.randn(ids.size(0) if shared else ids.numel(), 512, dtype=torch.bfloat16, device=device)
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = weight.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
    weights = (values[codes] * scales.float().repeat_interleave(16, dim=-1) * outer[:, None, None]).bfloat16()
    rows = x.repeat_interleave(ids.size(1), dim=0) if shared else x
    expected = torch.bmm(weights[ids.flatten()], rows.unsqueeze(-1)).squeeze(-1)
    actual = project(x, (weight, scales, outer), ids, shared)
    torch.testing.assert_close(actual, expected, rtol=0.005, atol=0.025)


def test_packed_prefill_caps_tokens_and_routes():
    from eole.modules.moe.nvfp4_weight_only import NVFP4WeightOnlyExperts

    packed = NVFP4WeightOnlyExperts.__new__(NVFP4WeightOnlyExperts)
    packed.prefill_w4a4 = False
    packed.prefill_max_tokens = 0
    assert packed.supports_token_count(1, 8)
    assert not packed.supports_token_count(2, 8)
    packed.prefill_max_tokens = 128
    assert packed.supports_token_count(128, 8)
    assert not packed.supports_token_count(129, 8)
    assert not packed.supports_token_count(128, 16)
    packed.prefill_w4a4 = True
    packed.prefill_max_tokens = 1024
    assert packed.supports_token_count(1024, 8)
    assert not packed.supports_token_count(1024, 16)


@pytest.mark.gpu
@pytest.mark.gpu_optional
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires Blackwell CUDA",
)
@torch.inference_mode()
def test_packed_prefill_preserves_independent_token_routes():
    from eole.modules.moe.nvfp4_weight_only import NVFP4WeightOnlyExperts

    torch.manual_seed(47)
    dtype = torch.bfloat16
    device = "cuda"
    packed = NVFP4WeightOnlyExperts.__new__(NVFP4WeightOnlyExperts)
    packed._gate_up_split = 32
    packed.banks = [
        (
            torch.randint(0, 256, (4, output, width // 2), dtype=torch.uint8, device=device),
            torch.rand(4, output, width // 16, device=device).to(torch.float8_e4m3fn),
            torch.rand(4, output, device=device) * 0.125,
        )
        for (output, width) in ((64, 64), (64, 32))
    ]
    inputs = torch.randn(5, 64, dtype=dtype, device=device)
    indices = torch.tensor([[2, 0], [1, 3], [0, 2], [3, 0], [3, 1]], device=device)
    weights = torch.randn(5, 2, dtype=dtype, device=device).softmax(-1)
    expected = torch.cat([packed(x[None], w[None], i[None]) for x, w, i in zip(inputs, weights, indices)])
    torch.testing.assert_close(packed(inputs, weights, indices), expected, atol=0.005, rtol=0.005)


@pytest.mark.gpu
@pytest.mark.gpu_optional
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires Blackwell CUDA",
)
@torch.inference_mode()
def test_native_fp4_bank_uses_outer_scale_per_output():
    from eole.modules.moe.moe_quant_utils import _moe_align_block_size
    from eole.ops import _CPP_OPS_AVAILABLE
    from eole.triton.nvfp4_moe import project_bank, quantize_rows

    if not _CPP_OPS_AVAILABLE:
        pytest.skip("requires Eole CUDA extension")
    torch.manual_seed(55)
    device = "cuda"
    ids = torch.tensor([[2, 0], [1, 2], [0, 1]], device=device)
    x = torch.randn(3, 512, device=device, dtype=torch.bfloat16)
    w = torch.randint(0, 256, (3, 64, 256), device=device, dtype=torch.uint8)
    ws = torch.rand(3, 64, 32, device=device).to(torch.float8_e4m3fn)
    wo = torch.rand(3, 64, device=device) * 0.125
    packed_x, xs, xo = quantize_rows(x)
    lut = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)

    def unpack(t):
        return lut[torch.stack((t & 15, t >> 4), dim=-1).flatten(-2).long()]

    dense_x = unpack(packed_x) * xs.float().repeat_interleave(16, dim=-1) * xo[:, None]
    dense_w = unpack(w) * ws.float().repeat_interleave(16, dim=-1) * wo[..., None]
    expected = torch.bmm(dense_w[ids.flatten()], dense_x.repeat_interleave(2, dim=0).unsqueeze(-1))
    routing = _moe_align_block_size(ids, 32, 3)
    actual = project_bank(x, (w, ws, wo), routing, top_k=2, shared_input=True)
    torch.testing.assert_close(actual, expected.squeeze(-1).bfloat16(), atol=0.005, rtol=0.005)
