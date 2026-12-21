"""Preserve original row order across length-sorted inference buckets."""

from types import SimpleNamespace

import pytest
import torch

from eole.predict.inference import Inference


class FilteredBatches:
    bucket_size = 4

    def __init__(self, targets=False):
        self.targets = targets

    def __iter__(self):
        # The first bucket lost one row, the second lost every row. The
        # remaining examples are emitted in length order, in unequal batches.
        yield self.batch("first", [2], [2]), 0
        yield self.batch("first", [0, 1], [0, 1]), 0
        # Local indices and corpus line numbers both restart.
        yield self.batch("second", [1], [4], targets=self.targets), 2
        yield self.batch("second", [0], [3], targets=self.targets), 2

    @staticmethod
    def batch(corpus, indices, rows, targets=False):
        batch = {
            "src": torch.tensor(rows).unsqueeze(1),
            "srclen": torch.ones(len(rows), dtype=torch.long),
            "cid": [corpus] * len(rows),
            "cid_line_number": indices,
            "ind_in_bucket": indices,
        }
        if targets:
            batch["tgt"] = torch.tensor([[0, row] for row in rows])
        return batch


class EchoInference(Inference):
    """Use the real prediction builder and reporting path with a trivial model."""

    def __init__(self):
        self.vocabs = {"tgt": SimpleNamespace(ids_to_tokens=list("abcde"))}
        self.model = None
        self.n_best = 1
        self.max_length = 10
        self.phrase_table = ""
        self._tgt_eos_idx = []
        self.id_tokenization = self.replace_unk = self.report_align = False
        self.report_score = self.report_time = self.dump_beam = self.verbose = False
        self.return_gold_log_probs = False

    def predict_batch(self, batch, attn_debug=False, streamer=None, scoring=False):
        rows = batch["src"].flatten()
        return {
            "batch": batch,
            "predictions": [[row] for row in batch["src"]],
            "scores": [[-i] for i in rows.tolist()],
            "estim": [[i + 1] for i in rows.tolist()],
            "attention": [[] for _ in rows],
            "alignment": [],
            "gold_score": -rows.float(),
        }


@pytest.mark.parametrize("as_list,targets", [(False, False), (True, False), (False, True)])
def test_partial_buckets_keep_predictions_scores_and_estimates_aligned(as_list, targets):
    batches = FilteredBatches(targets)
    scores, estims, predictions = EchoInference()._predict(list(batches) if as_list else batches)
    assert predictions == [[token] for token in "abcde"]
    assert scores == [[-i] for i in range(5)]
    assert estims == [[i + 1] for i in range(5)]


def test_scoring_handles_skipped_bucket_ids():
    batches = list(FilteredBatches())
    for batch, _ in batches:
        batch["tgtlen"] = batch["srclen"]
    assert EchoInference()._score(batches) == [[-i, None, 1] for i in range(5)]
