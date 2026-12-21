from types import MethodType, SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from eole.config.models import TransformerDecoderConfig
from eole.modules.attention.multi_headed_attn import SelfMHA


def test_indexer_packing_preserves_qkv_bias():
    config = TransformerDecoderConfig(
        layers=1,
        hidden_size=16,
        heads=2,
        heads_kv=1,
        head_dim=8,
        add_qkvbias=True,
        indexed_attention={"group_size": 4, "token_budget": 8, "heads": 2, "head_dim": 8},
    )
    attention = SelfMHA(config, SimpleNamespace(dropout=[0.0], attention_dropout=[0.0], parallel_gpu=1))
    projections = (
        attention.linear_keys,
        attention.linear_values,
        attention.linear_query,
        attention.indexer.query_key,
    )
    for projection in projections:
        projection.reset_parameters()
    x = torch.randn(1, 1, 16)
    expected = torch.cat([projection(x) for projection in projections], dim=-1)
    attention._fuse_KVQ()
    torch.testing.assert_close(attention.linear_kvq(x), expected)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scoped_gemv_keeps_autograd():
    from eole.predict.inference import _decode_gemv_forward

    layer = torch.nn.Linear(1024, 1024, bias=False, device="cuda", dtype=torch.bfloat16).eval()
    layer.forward = MethodType(_decode_gemv_forward, layer)
    x = torch.ones(1, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), F.linear(x, layer.weight), atol=0.005, rtol=0.005)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_decode_edge_cases():
    from eole.triton.gdn_fused import gdn_gates
    from eole.triton.index_select import index_select_topk
    from eole.triton.moe_fuse import silu_mul
    from eole.triton.qsa_decode import qsa_decode

    q = torch.zeros(1, 1, 2, 8, device="cuda", dtype=torch.float16)
    pooled = q.new_zeros(1, 8, 8)
    complete = torch.tensor([8], device=q.device)
    actual = index_select_topk(q, pooled, complete, 9)
    torch.testing.assert_close(actual.flatten().sort().values, torch.arange(8, device=q.device))
    actual = index_select_topk(q, pooled, complete, 2)
    torch.testing.assert_close(actual.flatten().sort().values, torch.arange(2, device=q.device))

    kv = q.new_ones(1, 4, 1, 8)
    mask = torch.zeros(1, 1, 1, 4, dtype=torch.bool, device=q.device)
    torch.testing.assert_close(qsa_decode(q, kv, kv, mask, 8**-0.5), q)

    control = q.new_full((1, 1, 1), 20)
    log = q.new_full((1,), 10)
    decay, _ = gdn_gates(control, control, torch.zeros_like(log), log)
    torch.testing.assert_close(decay, -log.float().exp() * F.softplus(control.float()))

    bank = torch.randn(8, 96, dtype=torch.bfloat16, device=q.device)
    gate, up = bank.chunk(2, dim=-1)
    torch.testing.assert_close(silu_mul(gate, up), F.silu(gate) * up, atol=0.002, rtol=0.005)
