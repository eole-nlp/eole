"""DSpark derived weights and fixed-shape execution contracts."""

from types import SimpleNamespace
import unittest

import pytest
import torch
from torch import nn

from eole.modules.speculation.dspark import RecurrentDraftHead


class TestDraftHead(unittest.TestCase):
    @torch.inference_mode()
    def test_fold_includes_affine_bias_and_rounds_once(self):
        torch.manual_seed(17)
        cfg = SimpleNamespace(hidden_size=16, markov_rank=4, norm_eps=1e-6)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                head = RecurrentDraftHead(cfg, 24).to(dtype)
                for p in head.parameters():
                    p.normal_(0, 0.2)
                vocabulary = nn.Linear(16, 24, bias=False).to(dtype)
                vocabulary.vocab_size = 21
                head.prepare(vocabulary)
                weights = vocabulary.weight[:21].double()
                expected = (weights @ head.hidden_out.weight.double()).to(dtype)
                expected_bias = (weights @ head.hidden_out.bias.double()).to(dtype)
                torch.testing.assert_close(head.folded_vocab, expected, rtol=0, atol=0)
                torch.testing.assert_close(head.folded_bias, expected_bias, rtol=0, atol=0)
                self.assertNotIn("folded_vocab", head.state_dict())
                self.assertNotIn("folded_bias", head.state_dict())
                # Refresh explicitly after loading/replacing target or draft weights.
                head.hidden_out.bias.add_(1)
                head.prepare(vocabulary)
                torch.testing.assert_close(
                    head.folded_bias, (weights @ head.hidden_out.bias.double()).to(dtype), rtol=0, atol=0
                )


@pytest.mark.gpu
@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestDraftGraph(unittest.TestCase):
    @torch.inference_mode()
    def test_ring_updates_partial_appends_and_replay_match_eager(self):
        from eole.modules.speculation.dspark import DSparkDrafter
        from eole.predict.speculation.dspark_graph import DSparkGraphDrafter

        torch.manual_seed(41)
        cfg = SimpleNamespace(
            hidden_size=16,
            markov_rank=4,
            norm_eps=1e-6,
            layers=3,
            intermediate_size=32,
            heads=2,
            kv_heads=1,
            head_dim=8,
            target_visits=[0, 1],
            block_size=8,
            rope_theta=1000000,
            local_layers=[0, 2],
            sliding_window=8,
        )
        draft = DSparkGraphDrafter(cfg, 24).cuda().to(torch.bfloat16)
        for p in draft.parameters():
            p.normal_(0, 0.2)
        draft.register_buffer("mix_weights", draft.fuse_weight.float().softmax(-1))
        target = nn.Module()
        target.tgt_emb = nn.Embedding(24, 16).cuda().to(torch.bfloat16)
        target.generator = nn.Linear(16, 24, bias=False).cuda().to(torch.bfloat16)
        target.generator.vocab_size = 24
        target.decoder = SimpleNamespace(
            _loop_cache_capacity=32, layer_schedule=SimpleNamespace(normalize_embedding=lambda x: x)
        )
        draft.markov_head.prepare(target.generator)
        reference = DSparkDrafter(cfg, 24).cuda().to(torch.bfloat16)
        reference.register_buffer("mix_weights", draft.mix_weights.clone())
        reference.load_state_dict(draft.state_dict())
        reference.markov_head.prepare(target.generator)
        features = torch.randn(1, 5, 32, device="cuda", dtype=torch.bfloat16)
        draft.set_context(features, 0)
        reference.set_context(features, 0)
        start = 5
        for count in (1, 3, 7, 2, 4):
            anchor = torch.tensor([[3]], device="cuda")
            expected = reference.draft(target, anchor, start, 7)
            actual = draft.draft(target, anchor, start, 7)
            torch.testing.assert_close(torch.cat(actual, 1), torch.cat(expected, 1), rtol=0, atol=0)
            features = torch.randn(1, count, 32, device="cuda", dtype=torch.bfloat16)
            reference.set_context(features, start)
            draft.set_context(features, start)
            start += count
        state = draft._graph_state
        self.assertIsNotNone(state.graph.graph)
        # A new request must not retain any previous valid positions.
        draft.reset()
        self.assertFalse(state.has_prefix)
        self.assertTrue(all((positions == -1).all() for k, v, positions in state.caches))
        graph = state.graph.graph
        reference.reset()
        prefix = torch.randn(1, 4, 32, device="cuda", dtype=torch.bfloat16)
        draft.set_context(prefix, 0)
        reference.set_context(prefix, 0)
        expected = reference.draft(target, anchor, 4, 7)
        actual = draft.draft(target, anchor, 4, 7)
        torch.testing.assert_close(torch.cat(actual, 1), torch.cat(expected, 1), rtol=0, atol=0)
        self.assertIs(state.graph.graph, graph)

    @torch.inference_mode()
    def test_block_relative_attention_matches_independent_scores(self):
        from eole.triton.relative_attention import relative_attention_decode

        torch.manual_seed(27)
        heads, kv_heads, dim, extent = 4, 2, 16, 32
        for width in (3, 8):
            for window in (None, 7):
                with self.subTest(width=width, window=window):
                    capacity = 32 if window is None else window + width - 1
                    positions = torch.arange(16, 16 + width, device="cuda")
                    key = torch.randn(1, kv_heads, capacity, dim, device="cuda", dtype=torch.bfloat16)
                    value = torch.randn_like(key)
                    q = torch.randn(1, width, heads, dim, device="cuda", dtype=torch.bfloat16)
                    profiles = torch.randn(1, width, heads, extent, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
                    packed = torch.randn(1, width, heads + heads * dim, device="cuda", dtype=torch.bfloat16)
                    sink, gate = packed.split((heads, heads * dim), dim=-1)
                    actual = relative_attention_decode(q, key, value, profiles, sink, gate, positions, window)
                    expected = torch.empty_like(actual)
                    for t, p in enumerate(positions.tolist()):
                        absolute = torch.arange(max(0, p - window + 1) if window else 0, p + 1, device="cuda")
                        slots = absolute.remainder(capacity) if window else absolute
                        k = key[0, :, slots].repeat_interleave(heads // kv_heads, dim=0).float()
                        v = value[0, :, slots].repeat_interleave(heads // kv_heads, dim=0).float()
                        dot = (k * q[0, t, :, None, :].float()).sum(-1).to(torch.bfloat16)
                        bias = profiles[0, :, t, p - absolute]
                        scores = ((dot.float() * dim**-0.5).to(torch.bfloat16) + bias).float()
                        probabilities = torch.cat((scores, sink[0, t, :, None].float()), dim=-1).softmax(-1)[..., :-1]
                        out = (probabilities[..., None] * v).sum(1).to(torch.bfloat16).float()
                        expected[0, t] = (out * gate[0, t].view(heads, dim).float().sigmoid()).flatten()
                    torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.015)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("mode", ["0", "2"])
def test_graph_dispatch_does_not_inspect_quantized_head(monkeypatch, mode):
    from unittest.mock import patch

    from eole.modules.quant.compressed_float_linear import CompressedFloatLinear
    from eole.modules.speculation.dspark import DSparkDrafter
    from eole.predict.inference import Inference
    from eole.predict.speculation.dspark_graph import DSparkGraphDrafter

    monkeypatch.setattr("eole.EOLE_TORCH_COMPILE", True)
    monkeypatch.setattr("eole.EOLE_COMPILE_MODE", mode)
    decoder = SimpleNamespace(layer_schedule=SimpleNamespace(layer_ids=[0]))
    model = SimpleNamespace(generator=CompressedFloatLinear(16, 24), decoder=decoder)
    runner = SimpleNamespace(model=model, dflash2=None)
    loop = SimpleNamespace(dspark=SimpleNamespace(target_visits=[0, 1]))
    config = SimpleNamespace(dspark=True, top_k=1, model_path=["model"], hf_token=None)
    # Isolate dispatch from checkpoint loading, which still needs dense vocabulary weights.
    with patch.object(DSparkGraphDrafter, "load") as load:
        Inference._init_dspark(runner, config, SimpleNamespace(decoder=SimpleNamespace(layer_loop=loop)))
        load.assert_called_once_with("model", model, loop.dspark, None)

    drafter = DSparkGraphDrafter.__new__(DSparkGraphDrafter)
    anchor = torch.tensor([[1]], device="cpu")
    with patch.object(DSparkDrafter, "draft", autospec=True) as eager:
        assert drafter.draft(model, anchor, 3, 2) is eager.return_value
        eager.assert_called_once_with(drafter, model, anchor, 3, 2)
