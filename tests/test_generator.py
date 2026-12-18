import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from eole.predict import GeneratorLM
from eole.predict.greedy_search import GreedySearchLM


class TestGeneratorLM(unittest.TestCase):
    def test_split_src_to_prevent_padding_target_prefix_is_none_when_equal_size(  # noqa: E501
        self,
    ):
        src = torch.randint(0, 10, (6, 5, 1))
        src_len = 5 * torch.ones(5, dtype=torch.int)
        (
            src,
            src_len,
            target_prefix,
        ) = GeneratorLM.split_src_to_prevent_padding(src, src_len)
        self.assertIsNone(target_prefix)

    def test_split_src_to_prevent_padding_target_prefix_is_ok_when_different_size(  # noqa: E501
        self,
    ):
        default_length = 5
        src = torch.randint(0, 10, (6, default_length, 1))
        src_len = default_length * torch.ones(6, dtype=torch.int)
        new_length = 4
        src_len[1] = new_length
        (
            src,
            src_len,
            target_prefix,
        ) = GeneratorLM.split_src_to_prevent_padding(src, src_len)
        self.assertTupleEqual(src.shape, (6, new_length, 1))
        self.assertTupleEqual(target_prefix.shape, (6, 1, 1))
        self.assertTrue(src_len.equal(new_length * torch.ones(6, dtype=torch.int)))


class TestFastGreedyWithSpeculation(unittest.TestCase):
    """A verified chunk must survive the one-token tail that closes a request.

    ``advance_speculative`` appends to ``alive_seq`` without writing the
    fast-greedy history buffer, so enabling fast greedy on a looped decoder makes
    the tail step rebuild ``alive_seq`` from that stale buffer.
    """

    def make_strategy(self):
        strategy = GreedySearchLM.__new__(GreedySearchLM)
        strategy.alive_seq = torch.tensor([[7, 8]])
        strategy.max_length = 8
        strategy.parallel_paths = 1
        strategy.parallel_gpu = 1
        strategy.temperature = 1.0
        strategy.eos_t = torch.tensor([2])
        strategy.beams_scores = torch.zeros(1, 1)
        strategy.topk_scores = torch.zeros(1, 1)
        strategy.src_len = torch.tensor([2])
        strategy.is_finished_list = [[False]]
        strategy.return_attention = False
        strategy.target_prefix = None
        strategy.presence_penalty = 0.0
        strategy.frequency_penalty = 0.0
        strategy.min_length = 0
        strategy.ban_unk_token = False
        strategy.block_ngram_repeat = 0
        strategy.top_k = 1
        strategy.top_p = 0.0
        strategy.static_batch_size = False
        strategy.select_indices = torch.arange(1, dtype=torch.long)
        strategy.alive_attn = None
        strategy._prefix_len = 0
        strategy._penalty_forced_prefix = None
        strategy._greedy_tokens = None
        return strategy

    def make_predictor(self, speculative=True):
        predictor = GeneratorLM.__new__(GeneratorLM)
        predictor.self_speculative_decoding = speculative
        predictor.beam_size = 1
        predictor.n_best = 1
        predictor.top_k = 1
        predictor.temperature = 1.0
        predictor.min_length = 0
        predictor.ban_unk_token = False
        predictor.block_ngram_repeat = 0
        predictor.presence_penalty = 0.0
        predictor.frequency_penalty = 0.0
        predictor.self_speculative_num_tokens = 3
        predictor.max_length = 8
        predictor.global_scorer = SimpleNamespace(has_cov_pen=False)
        predictor._log = Mock()
        predictor.model = SimpleNamespace(
            decoder=SimpleNamespace(uses_layer_loop=True),
            mtp_heads=[SimpleNamespace(emb_norm=True)],
        )
        return predictor

    @staticmethod
    def make_batch():
        return {"src": torch.ones(1, 2, dtype=torch.long), "srclen": torch.tensor([2]), "left_pad": True}

    def test_greedy_ties_select_first_maximum_across_decode_paths(self):
        scores = torch.tensor([[[0.0] * 4, [-3.0, -1.0, -1.0, -2.0]]])
        for top_k, temperature in ((1, 0.5), (0, 0.0)):
            with self.subTest(top_k=top_k, temperature=temperature):
                predictor = self.make_predictor()
                predictor.model.generator = torch.nn.Identity()
                ordinary, fast = self.make_strategy(), self.make_strategy()
                for obj in (predictor, ordinary, fast):
                    obj.top_k = top_k
                    obj.temperature = temperature
                fast.enable_fast_greedy()
                drafts = torch.tensor([[0]])
                predicted = predictor._select_target_tokens(scores, drafts, ordinary)
                self.assertEqual(predicted.tolist(), [[0, 1]])
                for i, row in enumerate(scores.unbind(1)):
                    ordinary.advance(row, None)
                    fast.advance(row, None)
                    graph_ids, _ = predictor._graph_select_greedy(row.unsqueeze(1))
                    expected = predicted[:, i : i + 1]
                    torch.testing.assert_close(graph_ids, expected)
                    torch.testing.assert_close(ordinary.alive_seq[:, -1:], expected)
                    torch.testing.assert_close(fast.alive_seq, ordinary.alive_seq)
                    torch.testing.assert_close(fast.topk_scores, ordinary.topk_scores)

    def test_verified_chunk_survives_the_one_token_tail(self):
        strategy = self.make_strategy()
        predictor = self.make_predictor()
        plan = predictor._decide_decoding_path(self.make_batch(), strategy, 1, 1, True)
        self.assertTrue(plan.speculative)
        self.assertFalse(plan.graph_greedy)

        # one verified chunk, then the single-token tail that ends the request
        strategy.advance_speculative(torch.tensor([[10, 11]]), torch.zeros(1, 2, 16), 2, False)
        tail_logits = torch.zeros(1, 16)
        tail_logits[0, 3] = 5.0
        strategy.advance(tail_logits, None)

        self.assertIsNone(strategy._greedy_tokens)
        self.assertEqual(strategy.alive_seq.tolist(), [[7, 8, 10, 11, 3]])

    def test_looped_decoder_still_takes_fast_greedy_without_speculation(self):
        strategy = self.make_strategy()
        predictor = self.make_predictor(speculative=False)
        plan = predictor._decide_decoding_path(self.make_batch(), strategy, 1, 1, True)
        self.assertFalse(plan.speculative)
        self.assertIsNotNone(getattr(strategy, "_greedy_tokens", None))
