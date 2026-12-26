"""Public training workflows and parent-side progress delivery."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from eole import TrainingPipeline, TrainingProgress, TrainingResult, api
from eole.training.parallel import _collect
from tests.journey_utils import ROOT

RECIPE = ROOT / "recipes/wmt17/smoke.yaml"


def test_public_exports_and_recipe_copy(tmp_path, monkeypatch):
    assert api.TrainingPipeline is TrainingPipeline
    assert api.TrainingProgress is TrainingProgress
    assert api.TrainingResult is TrainingResult
    monkeypatch.setenv("WMT17_RUN", str(tmp_path))
    overrides = {"training": {"batch_size": 3}}
    pipeline = TrainingPipeline.from_yaml(RECIPE, overrides=overrides, devices=[0, 1], parallel_mode="tensor_parallel")
    overrides["training"]["batch_size"] = 9
    config = pipeline.config
    assert config._config_file == str(RECIPE)
    assert config.training.batch_size == 3
    assert config.training.model_path == str(tmp_path / "model")
    assert config.training.parallel_mode == "tensor_parallel"
    assert config.training.gpu_ranks == [0, 1]
    cpu = TrainingPipeline(config, devices=[])
    assert cpu.config.training.world_size == 1
    assert cpu.config.training.gpu_ranks == []
    config.training.batch_size = 100
    assert pipeline.config.training.batch_size == 3
    assert cpu.config.training.batch_size == 3


@pytest.mark.parametrize("devices", [[1], [1, 0], [0, 0], [False], [-1], "cuda"])
def test_invalid_devices(devices):
    with pytest.raises((TypeError, ValueError), match="devices"):
        TrainingPipeline.from_yaml(RECIPE, devices=devices)


def test_validation_before_launch(tmp_path):
    with pytest.raises(ValueError, match="n_sample"):
        TrainingPipeline.from_yaml(RECIPE, overrides={"n_sample": 1})
    with pytest.raises(ValueError, match="train_stepz"):
        TrainingPipeline.from_yaml(RECIPE, overrides={"training": {"train_stepz": 3}})
    pipeline = TrainingPipeline.from_yaml(RECIPE)
    with pytest.raises(ValueError, match="missing config.json"):
        pipeline.resume(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        pipeline.train(train_steps=0)
    with pytest.raises(TypeError, match="callable"):
        pipeline.train(on_progress=1)


def test_resume_does_not_change_subsequent_runs(tmp_path):
    for name in ("config.json", "vocab.json", "model.00.safetensors", "optimizer.pt"):
        (tmp_path / name).touch()
    pipeline = TrainingPipeline.from_yaml(RECIPE)
    with patch("eole.api.training.train") as launch:
        pipeline.resume(tmp_path, train_steps=10)
        resumed = launch.call_args.args[0]
        assert resumed.training.train_from == str(tmp_path)
        assert resumed.training.train_steps == 10
        pipeline.train()
        fresh = launch.call_args.args[0]
        assert fresh.training.train_from is None
        assert fresh.training.train_steps == 600


def test_parent_drains_final_messages():
    reader = Mock()
    reader.poll.side_effect = [True, True, False]
    progress = TrainingProgress(2, 2, 0.1)
    result = TrainingResult(2, Path("model"), None, False, 2)
    reader.recv.side_effect = [progress, result]
    context = Mock()
    context.join.return_value = True
    events = []
    assert _collect(context, reader, events.append) == result
    assert events == [progress]


def test_callback_failure_reaps_workers():
    process = Mock()
    context = Mock(processes=[process])
    context.join.return_value = False
    reader = Mock()
    reader.recv.return_value = TrainingProgress(1, 10, 0.1)
    callback = Mock(side_effect=ValueError("callback failed"))
    with pytest.raises(ValueError, match="callback failed"):
        _collect(context, reader, callback)
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


@pytest.mark.cpu_journey
def test_train_and_resume_cpu(tmp_path):
    vocab = str(ROOT / "tests/data/vocab-train.src")
    pipeline = TrainingPipeline.from_yaml(
        RECIPE,
        overrides={
            "transforms": [],
            "src_vocab": vocab,
            "tgt_vocab": vocab,
            "save_data": str(tmp_path / "data"),
            "training": {"model_path": str(tmp_path / "model"), "valid_steps": 2},
        },
        devices=[],
    )
    events = []
    first = pipeline.train(train_steps=2, on_progress=events.append)
    assert first.checkpoint == tmp_path / "model/step_2"
    assert first.world_size == 1 and not first.stopped_early
    assert events[-1].validation_perplexity > 0
    assert events[-1].validation_metrics["ppl"] == events[-1].validation_perplexity
    assert events[0].validation_metrics == {} and events[0].training_metrics["ppl"] > 0
    assert events[0].validation_perplexity is None
    with pytest.raises(ValueError, match="completed step 2"):
        pipeline.resume(first.checkpoint, train_steps=2)
    with pytest.raises(ValueError, match="no committed cursor"):
        pipeline.resume(first.checkpoint, mode="exact", train_steps=4)
    last = pipeline.resume(first.checkpoint, train_steps=4, on_progress=events.append)
    assert [event.step for event in events] == [1, 2, 3, 4]
    assert [event.train_steps for event in events] == [2, 2, 4, 4]
    assert last.step == 4 and (last.checkpoint / "optimizer.pt").is_file()
    assert pipeline.config.training.train_from is None
