"""Offline checks for the hybrid pretraining recipe."""

from pathlib import Path
import runpy

import pytest
import yaml

from eole.config.run import TrainConfig
from eole.inputters.inputter import build_vocab

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "fineweb-edu-and-more"
build_vocab_tokens = runpy.run_path(str(RECIPE / "prep_tokenizer_vocab.py"))["build_vocab_tokens"]


def test_pretraining_vocab_preserves_ids_and_specials(tmp_path):
    config = yaml.safe_load((RECIPE / "pretrain.yaml").read_text())
    eos, pad = config["eos_token"], config["pad_token"]
    assert eos != pad
    vocab = {pad: 6, "hello": 0, eos: 4, "world": 1}
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(build_vocab_tokens(vocab, 8)) + "\n")
    config.update(src_vocab=str(path), src_vocab_size=8, tgt_vocab_size=8)
    vocabs = build_vocab(TrainConfig(**config), {"src": [], "tgt": []})
    for side in ("src", "tgt"):
        assert len(vocabs[side]) == 8
        assert {tok: vocabs[side][tok] for tok in vocab} == vocab


@pytest.mark.parametrize("vocab", [{"a": -1}, {"a": 8}, {"a": 1, "b": 1}])
def test_pretraining_vocab_rejects_invalid_ids(vocab):
    with pytest.raises(ValueError):
        build_vocab_tokens(vocab, 8)
