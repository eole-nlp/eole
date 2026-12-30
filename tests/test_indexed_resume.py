"""Indexed parallel text must resume from consumed batches even with worker prefetch."""

import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors.torch import load_file

from eole import TrainingPipeline


def recipe(root, workers):
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "recipes/wmt17/smoke.yaml").read_text())
    for lang, suffix in (("en", "héllo"), ("de", "hello")):
        (root / lang).write_text("".join(f"word{i} hello {suffix}\n" for i in range(53)))
    (root / "vocab.txt").write_text("hello\nhéllo\n" + "".join(f"word{i}\n" for i in range(53)))
    config.update(
        data=dict(train=dict(path_src=str(root / "en"), path_tgt=str(root / "de"))),
        transforms=[],
        transforms_configs={},
        src_vocab=str(root / "vocab.txt"),
        tgt_vocab=str(root / "vocab.txt"),
        save_data=str(root / "data"),
    )
    config["training"].update(
        num_workers=workers,
        batch_size=2,
        bucket_size=10,
        bucket_size_init=6,
        bucket_size_increment=2,
        prefetch_factor=5,
        accum_count=[3],
        save_checkpoint_steps=5,
        model_path=str(root / "split"),
    )
    if workers == 2:
        # Exercise the WMT pipeline, including corpus wrap and subword files.
        codes = root / "codes"
        codes.write_text("#version: 0.2\nh e\n")
        config.update(
            transforms=["bpe", "filtertoolong"],
            transforms_configs=dict(bpe=dict(src_subword_model=str(codes), tgt_subword_model=str(codes))),
        )
        config["training"].update(batch_type="tokens", batch_size=40)
    return config


@pytest.mark.parametrize("workers", [0, 1, 2, 4])
def test_indexed_resume(tmp_path, workers):
    config = recipe(tmp_path, workers)
    full = TrainingPipeline(config, overrides={"training": {"model_path": str(tmp_path / "full")}}).train(
        train_steps=10
    )
    pipeline = TrainingPipeline(config)
    split = pipeline.train(train_steps=5)
    data = json.loads((split.checkpoint / "recovery.json").read_text())["data"]
    assert data["next_worker"] == 15 % max(workers, 1)
    assert len(data["cursors"]) == max(workers, 1)
    assert any(state["position"]["src"] > state["position"]["tgt"] for state in data["cursors"])
    resumed = pipeline.resume(split.checkpoint, train_steps=10)
    first, second = full.checkpoint, resumed.checkpoint
    expected, actual = [torch.load(path / "optimizer.pt", weights_only=True) for path in (first, second)]
    for left, right in zip(expected["optimizer"], actual["optimizer"], strict=True):
        assert left.pop("param_groups") == right.pop("param_groups")
    torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    torch.testing.assert_close(
        load_file(first / "model.00.safetensors"), load_file(second / "model.00.safetensors"), atol=0, rtol=0
    )
    assert (
        json.loads((full.checkpoint / "recovery.json").read_text())["data"]
        == json.loads((resumed.checkpoint / "recovery.json").read_text())["data"]
    )


def test_reject_modified_corpus(tmp_path):
    pipeline = TrainingPipeline(recipe(tmp_path, 0))
    split = pipeline.train(train_steps=5)
    (tmp_path / "en").write_text("changed\n")
    with pytest.raises(ValueError, match="unchanged input files"):
        pipeline.resume(split.checkpoint, mode="exact", train_steps=10)


def test_reject_worker_change(tmp_path):
    config = recipe(tmp_path, 0)
    split = TrainingPipeline(config).train(train_steps=5)
    config["training"]["num_workers"] = 1
    with pytest.raises(ValueError, match="unchanged training"):
        TrainingPipeline(config).resume(split.checkpoint, mode="exact", train_steps=10)


def test_decoder_only_default_resume(tmp_path):
    cfg = recipe(tmp_path, 1)
    cfg["data"]["train"].pop("path_tgt")
    cfg["model"] = dict(
        architecture="transformer_lm",
        layers=1,
        hidden_size=32,
        heads=2,
        transformer_ff=64,
        max_position_embeddings=128,
        embeddings=dict(word_vec_size=32, position_encoding_type="Rotary"),
        decoder=dict(decoder_type="transformer"),
    )
    first = TrainingPipeline(cfg).train(train_steps=5)
    cursor = json.loads((first.checkpoint / "recovery.json").read_text())["data"]["cursors"][0]
    assert cursor["position"]["src"] > 0 and cursor["position"]["tgt"] is None
    cfg["training"]["model_path"] = str(tmp_path / "whole")
    whole = TrainingPipeline(cfg).train(train_steps=10)
    cfg["training"].update(train_from=str(first.checkpoint), model_path=str(tmp_path / "restored"))
    resumed = TrainingPipeline(cfg).train(train_steps=10)
    torch.testing.assert_close(
        load_file(whole.checkpoint / "model.00.safetensors"),
        load_file(resumed.checkpoint / "model.00.safetensors"),
        atol=0,
        rtol=0,
    )


def test_missing_index_and_explicit_restart(tmp_path):
    cfg = recipe(tmp_path, 0)
    cfg["training"]["indexed_dataset"] = False
    first = TrainingPipeline(cfg).train(train_steps=5)
    assert json.loads((first.checkpoint / "recovery.json").read_text())["data"] is None
    cfg["training"].pop("indexed_dataset")
    pipeline = TrainingPipeline(cfg)
    with pytest.raises(ValueError, match="no committed cursor"):
        pipeline.resume(first.checkpoint, mode="exact", train_steps=10)
    continued = pipeline.resume(first.checkpoint, train_steps=10)
    assert json.loads((continued.checkpoint / "recovery.json").read_text())["data"]
    (tmp_path / "en").write_text((tmp_path / "en").read_text() * 2)
    with pytest.raises(ValueError, match="unchanged input files"):
        pipeline.resume(continued.checkpoint, train_steps=15)
    assert pipeline.resume(continued.checkpoint, mode="restart", train_steps=15).step == 15
