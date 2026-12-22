"""Offline recovery across real streaming Parquet shards, including stochastic training."""

import copy
import random
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

RECIPE = Path(__file__).resolve().parents[1] / "recipes" / "fineweb-edu-and-more"


def test_resume_across_shards(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    monkeypatch.syspath_prepend(str(RECIPE))
    monkeypatch.chdir(tmp_path)
    packed = runpy.run_path(str(RECIPE / "train.py"))["PackedStream"]
    tokens = ["pad", "eos"] + [str(i) for i in range(60)]
    Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)})).save("tokenizer.json")
    Path("vocab.txt").write_text("\n".join(tokens))
    config = dict(
        src_vocab_size=len(tokens),
        pad_token="pad",
        eos_token="eos",
        seed=9,
        data={"a": dict(path_src="a", weight=2), "b": dict(path_src="b", weight=1)},
    )
    files = []
    for i in range(0, 60, 10):
        path = str(tmp_path / f"{i}.parquet")
        datasets.Dataset.from_dict({"text": tokens[2 + i : 12 + i]}).to_parquet(path)
        files.append(path)

    def sources(config):
        for i, spec in enumerate(config["data"].values()):
            ds = datasets.load_dataset("parquet", data_files=files[3 * i : 3 * i + 3], streaming=True, split="train")
            yield ds, "text", spec["weight"]

    monkeypatch.setitem(packed.__init__.__globals__, "streams", sources)

    def build():
        model = torch.nn.Sequential(torch.nn.Embedding(len(tokens), 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
        return model, torch.optim.AdamW(model.parameters())

    def update(batch):
        opt.zero_grad()
        loss = model(batch["src"]).square().mean()
        loss.backward()
        opt.step()
        return batch["tgt"].tolist(), loss.item(), random.random(), np.random.rand()

    model, opt = build()
    stream = packed(config)
    batches = stream.batches(4, 80, 8, 8, device="cpu")
    for _ in range(3):
        update(next(batches)[0])
    assert stream.pending
    stream.save(Path("step_3.stream.json"))
    saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
    expected = [update(b) for b, _ in batches]
    weights = model.state_dict()
    resumed = packed(config, Path("step_3"))
    model, opt = build()
    model.load_state_dict(saved[0])
    opt.load_state_dict(saved[1])
    actual = [update(b) for b, _ in resumed.batches(4, 80, 8, 8, device="cpu")]
    assert expected == actual
    assert all(torch.equal(value, weights[key]) for key, value in model.state_dict().items())
    assert resumed.pending == stream.pending
    with pytest.raises(ValueError, match="seed"):
        packed(dict(config, seed=10), Path("step_3"))
