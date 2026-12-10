"""Regression coverage for the opt-in checkpoint smoke runner."""

from argparse import Namespace
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


spec = importlib.util.spec_from_file_location(
    "model_validator_recipe", Path(__file__).resolve().parents[1] / "recipes/model-validator/run.py"
)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


@pytest.fixture
def validation(tmp_path, monkeypatch):
    args = Namespace(
        model_id="org/model",
        task="generate",
        revision="main",
        output_dir=tmp_path / "run",
        device="cuda:0",
        dtype=None,
        prompt_file=None,
        max_tokens=8,
        mmlu=False,
    )
    api = Mock()
    api.model_info.return_value.sha = "a" * 40
    download = Mock(return_value=str(tmp_path / "snapshot"))
    monkeypatch.setattr(recipe, "HfApi", lambda: api)
    monkeypatch.setattr(recipe, "snapshot_download", download)
    monkeypatch.setattr(recipe, "eole_commit", lambda: "b" * 40)
    monkeypatch.setattr(recipe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(recipe.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(recipe.torch.cuda, "get_device_name", lambda index: "Test NVIDIA GPU")
    return args, api, download


def test_resolves_revision_and_runs_cuda_generation_without_mmlu(validation, monkeypatch):
    args, api, download = validation
    commands = {}

    def run(directory, stage, command):
        commands[stage] = command
        if stage == "generate":
            (directory / "prediction.txt").write_text("generated text\n")
        return {"log": f"{stage}.log"}

    monkeypatch.setattr(recipe, "run_cli", run)
    report = json.loads(recipe.validate(args).read_text())
    api.model_info.assert_called_once_with("org/model", revision="main")
    download.assert_called_once_with("org/model", revision="a" * 40, allow_patterns=recipe.SNAPSHOT_FILES)
    assert commands["convert"][commands["convert"].index("--model_dir") + 1] == download.return_value
    predict = commands["generate"]
    assert predict[predict.index("--gpu_ranks") + 1] == "0"
    assert predict[predict.index("--compute_dtype") + 1] == "bf16"
    assert report["resolved_revision"] == "a" * 40
    assert report["device"] == {"requested": "cuda:0", "name": "Test NVIDIA GPU"}
    assert report["stages"]["generate"]["status"] == "passed"
    assert report["stages"]["mmlu"]["status"] == "skipped"
    assert "mmlu" not in commands


@pytest.mark.parametrize("stage", ["convert", "generate"])
def test_failed_stage_is_reported_without_running_mmlu(validation, monkeypatch, stage):
    args, _, _ = validation
    args.mmlu = True
    commands = []

    def run(directory, name, command):
        commands.append(name)
        if name == "convert" and stage == name:
            raise RuntimeError("Conversion failed.")
        if name == "generate":
            (directory / "prediction.txt").write_text(" \n")
        return {}

    monkeypatch.setattr(recipe, "run_cli", run)
    with pytest.raises((RuntimeError, ValueError), match="Conversion failed|no nonempty continuation"):
        recipe.validate(args)
    report = json.loads((args.output_dir / "report.json").read_text())
    assert report["stages"][stage]["status"] == "failed"
    assert report["stages"]["mmlu"]["status"] == "not_run"
    assert commands[-1] == stage


def test_existing_output_directory_is_preserved(validation):
    args, api, _ = validation
    args.output_dir.mkdir()
    original = args.output_dir / "report.json"
    original.write_text("earlier run")
    with pytest.raises(FileExistsError):
        recipe.validate(args)
    api.model_info.assert_not_called()
    assert original.read_text() == "earlier run"


def test_mmlu_is_reported_as_a_separate_stage(validation, monkeypatch):
    args, _, _ = validation
    args.device = "cpu"
    args.mmlu = True

    def run(directory, stage, command):
        if stage == "generate":
            assert "--gpu_ranks" not in command
            (directory / "prediction.txt").write_text("generated text\n")
        if stage == "mmlu":
            assert command[:2] == ["tools", "run_mmlu"]
            model_dir = directory / "checkpoint"
            model_dir.mkdir()
            (model_dir / "mmlu_results.json").write_text('{"metrics": {"acc": 0.5}}\n')
        return {"log": f"{stage}.log"}

    monkeypatch.setattr(recipe, "run_cli", run)
    report = json.loads(recipe.validate(args).read_text())
    assert report["stages"]["generate"]["status"] == "passed"
    assert report["stages"]["mmlu"]["status"] == "passed"
    assert report["stages"]["mmlu"]["results"] == "checkpoint/mmlu_results.json"


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("0.8\n0.9\n", None),
        ("0.8\n", "Expected 2 segment scores, got 1"),
        ("0.8\nNaN\n", "Expected finite segment scores"),
        ("0.8\nnot a score\n", "Expected one numeric score per segment"),
    ],
)
def test_native_comet_checks_one_finite_score_per_pair(validation, monkeypatch, payload, error):
    args, _, download = validation
    args.task = "score"
    snapshot = Path(download.return_value)
    snapshot.mkdir()
    (snapshot / "config.json").write_text(
        json.dumps({"model": {"architecture": "transformer_encoder_scorer", "scoring_type": "comet"}})
    )
    commands = []

    def run(directory, stage, command):
        commands.append(stage)
        assert command[0] == "predict"
        assert command[command.index("--model_path") + 1] == str(snapshot)
        assert command[command.index("--compute_dtype") + 1] == "fp16"
        assert command[command.index("--score_level") + 1] == "segment"
        assert Path(command[command.index("--src") + 1]).name == "test.en"
        assert Path(command[command.index("--tgt") + 1]).name == "test.de"
        assert "--with_score" in command
        (directory / "scores.txt").write_text(payload)
        return {"log": "score.log"}

    monkeypatch.setattr(recipe, "run_cli", run)
    if error:
        with pytest.raises(ValueError, match=error):
            recipe.validate(args)
    else:
        recipe.validate(args)
    report = json.loads((args.output_dir / "report.json").read_text())
    assert commands == ["score"]
    assert report["task"] == "score"
    assert report["stages"]["convert"]["status"] == "skipped"
    assert report["stages"]["mmlu"]["status"] == "skipped"
    if error:
        assert report["stages"]["score"]["status"] == "failed"
    else:
        assert report["stages"]["score"]["status"] == "passed"
        assert report["stages"]["score"]["pairs"] == 2
        assert report["stages"]["score"]["scores"] == "scores.txt"
