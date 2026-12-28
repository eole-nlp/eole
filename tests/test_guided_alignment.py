from unittest.mock import Mock

import pytest
import torch

from eole.inputters.text_corpus import ParallelCorpus, ParallelCorpusIterator
from eole.inputters.text_utils import clean_example, parse_align_idx, tensorify
from eole.training.loss import LossCompute


def make_batch(tmp_path, lines):
    for name, content in (
        ("src", "a b\n" * len(lines)),
        ("tgt", "x\n" * len(lines)),
        ("align", "\n".join(lines) + "\n"),
    ):
        (tmp_path / name).write_text(content)
    corpus = ParallelCorpus("train", str(tmp_path / "src"), str(tmp_path / "tgt"), path_align=str(tmp_path / "align"))
    transform = Mock()
    transform.stats.return_value = ""
    minibatch = []
    for i, (example, _, _) in enumerate(ParallelCorpusIterator(corpus, transform, skip_empty_level="error")):
        ex = clean_example(example)
        ex["src"]["src_ids"] = [1, 2]
        ex["tgt"]["tgt_ids"] = [1, 2, 3]
        minibatch.append((ex, i))
    vocabs = {"specials": {"pad_token": "pad"}, "src": {"pad": 0}, "tgt": {"pad": 0}}
    return tensorify(vocabs, minibatch, "cpu"), LossCompute(None, None, lambda_align=1, vocabs=vocabs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mixed_guided_alignment(tmp_path, dtype):
    batch, compute = make_batch(tmp_path, ["", "1-0", "  \t"])
    assert batch["tgt"].size(0) == 3
    assert batch["align"].tolist() == [[1, 1, 1]]
    attention = torch.tensor(
        [[[1, 0], [1, 0]], [[0.5, 0.5], [1, 0]], [[1, 0], [1, 0]]], dtype=dtype, requires_grad=True
    )
    translation = torch.tensor(2.0, dtype=dtype, requires_grad=True)
    loss = compute._compute_align_loss(batch, {"align": attention}, translation)
    assert loss.item() == pytest.approx(2.693147, abs=1e-3)
    loss.backward()
    assert translation.grad.item() == 1
    assert attention.grad.nonzero().tolist() == [[1, 0, 1]]


def test_all_blank_alignments(tmp_path):
    batch, compute = make_batch(tmp_path, ["", ""])
    assert batch["align"].shape == (0, 3)
    translation = torch.tensor(2.0)
    assert compute._compute_align_loss(batch, {}, translation) is translation


def test_invalid_alignment_still_rejected():
    with pytest.raises(ValueError):
        parse_align_idx("0-0 invalid")
