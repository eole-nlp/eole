"""Offline checks for held-out pretraining evaluation."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from eole.training.trainer import Trainer
from eole.training.statistics import Statistics

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "fineweb-edu-and-more"


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPE))
    import packed_validation

    return packed_validation


def test_article_boundaries(recipe):
    rows = ["", " = A = \n", "Body", " = = Section = = ", "", "Text", " = B = ", "End"]
    assert list(recipe.articles(rows)) == [" = A = \nBody\n = = Section = = \nText\n", " = B = \nEnd\n"]


def test_windows_replay_every_target(recipe):
    windows = recipe.Windows("mix", np.arange(1, 11), 4, device="cpu")
    for _ in range(2):
        batches = [batch for batch, _ in windows]
        assert [b["srclen"].item() for b in batches] == [4, 4, 1]
        assert [t for b in batches for t in b["tgt"].flatten().tolist()] == list(range(2, 11))
        assert all((b["src"] + 1).equal(b["tgt"]) for b in batches)


def test_disjoint_weighted_cache(recipe, tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    import prep_tokenizer_vocab as setup

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(recipe, "GROUPS", 1)
    words = ["pad", "eos", "a", "b", "c", "d", "wiki\n"]
    Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)})).save("tokenizer.json")
    config = dict(
        src_vocab_size=len(words),
        seed=13,
        eos_token="eos",
        data=dict(first=dict(path_src="x", weight=2), second=dict(path_src="y", weight=1), valid=dict(path_src="wiki")),
    )

    def source(path):
        text = ["a", "b", "c", "d"] if path == "x" else ["d", "c", "b", "a"]
        return datasets.Dataset.from_dict({"text": text}).to_iterable_dataset(num_shards=4), "text"

    monkeypatch.setattr(setup, "source", source)
    monkeypatch.setattr(recipe, "source", lambda path: ([{"text": "wiki"}], "text"))
    assert [r["text"] for r in next(setup.streams(config))[0]] == ["a", "b"]
    data = recipe.validation_data(config)
    assert data["first"].tolist() == [4, 1, 5, 1]
    assert data["second"].tolist() == [3, 1]
    assert sorted(data["mix"]) == [1, 1, 1, 3, 4, 5]
    assert data["wikitext"].tolist() == [6, 1]
    monkeypatch.setattr(recipe, "build", Mock(side_effect=AssertionError))
    cached = recipe.validation_data(config)
    assert list(cached) == ["mix", "first", "second", "wikitext"]
    assert all(np.array_equal(cached[k], v) for k, v in data.items())
    config["seed"] += 1
    with pytest.raises(ValueError, match="inputs changed"):
        recipe.validation_data(config)


def test_named_sets_keep_primary_statistics():
    trainer = Mock(batch_objective=None)
    mix = Statistics(loss=6, n_tokens=3)
    wiki = Statistics(loss=12, n_tokens=4)
    trainer.validate.side_effect = [mix, wiki]
    result = Trainer.validate(trainer, {"mix": [], "wiki": []})
    assert result is mix
    assert result.n_tokens == 3
    assert result.computed_metrics == {"mix/ppl": mix.ppl(), "mix/xent": 2, "wiki/ppl": wiki.ppl(), "wiki/xent": 3}
