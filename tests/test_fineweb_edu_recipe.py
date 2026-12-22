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
    vocab = {pad: 0, config["unk_token"]: 1, eos: 2, config["bos_token"]: 3, "hello": 4, "world": 5, "a": 6, "b": 7}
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


def test_packed_target_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPE))
    recipe = runpy.run_path(str(RECIPE / "train.py"))
    config = yaml.safe_load((RECIPE / "pretrain.yaml").read_text())
    training = config["training"]
    assert config["src_vocab_size"] == config["tgt_vocab_size"] == 49152
    assert config["model"]["layers"] == len(config["model"]["decoder"]["layer_types"]) == 20
    step_size = training["batch_size"] * training["accum_count"][0]
    assert divmod(recipe["TARGETS"], step_size) == (training["train_steps"] - 1, 34304)
    stream = recipe["PackedStream"].__new__(recipe["PackedStream"])
    stream.pending = list(range(1, 11))
    stream.position = 0
    assert stream.window(4) == [1, 2, 3, 4, 5]
    assert stream.window(4) == [5, 6, 7, 8, 9]
    assert stream.window(1) == [9, 10]
    assert stream.position == 9


def test_resume_preserves_unread_cursors(monkeypatch, tmp_path):
    import json

    monkeypatch.syspath_prepend(str(RECIPE))
    recipe = runpy.run_path(str(RECIPE / "train.py"))
    stream = recipe["PackedStream"].__new__(recipe["PackedStream"])
    stream.signature = "test"
    stream.restored_cursors = [{"position": 42}]
    stream.pending = [1, 2, 3, 4]
    stream.position = 10
    stream.window(2)
    path = tmp_path / "step_2.stream.json"
    stream.save(path)
    state = json.loads(path.read_text())
    assert state["sources"] == stream.restored_cursors
    assert state["pending"] == [3, 4]
    assert state["position"] == 12
