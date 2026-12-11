"""Exercise both CLI preflight paths without model downloads or inference."""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

from eole.bin.main import main
from eole.bin import preflight


ROOT = Path(__file__).resolve().parents[1]
SERVER_RECIPE = ROOT / "recipes/server/serve.example.yaml"
QWEN_RECIPE = ROOT / "recipes/qwen38/predict.yaml"


def run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["eole", *map(str, args)])
    main()


def test_server_quickstart_checks_preloaded_model_without_loading(monkeypatch, tmp_path, capsys):
    model_path = tmp_path / "qwen3.5-0.8B"
    model_path.symlink_to(ROOT / "tests/test_model_lm", target_is_directory=True)
    monkeypatch.setenv("EOLE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(preflight, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(preflight, "visible_device_count", lambda: 1)
    with (
        patch("eole.server.model.Model.load", side_effect=AssertionError("loaded a model")),
        patch("eole.bin.run.serve.create_app", side_effect=AssertionError("started the server")),
    ):
        run_cli(monkeypatch, "serve", "-c", SERVER_RECIPE, "--check-config")
    report = capsys.readouterr().out
    assert "Model qwen3.5-0.8B:" in report
    assert str(model_path.resolve()) in report
    assert "compute_dtype: bfloat16" in report
    assert "self_attn_backend: pytorch" in report


def test_check_config_survives_a_device_it_cannot_open(monkeypatch, tmp_path, capsys):
    """A container that reports a device but refuses to open it must not fail the check.

    Torch keeps ``is_available()`` and ``get_device_capability()`` inconsistent in
    exactly this situation, and the offline path used to let the RuntimeError
    escape as a configuration error naming no configuration field.
    """
    model_path = tmp_path / "qwen3.5-0.8B"
    model_path.symlink_to(ROOT / "tests/test_model_lm", target_is_directory=True)
    monkeypatch.setenv("EOLE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(preflight, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(preflight, "visible_device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def refuse(*args, **kwargs):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_capability", refuse)

    with (
        patch("eole.server.model.Model.load", side_effect=AssertionError("loaded a model")),
        patch("eole.bin.run.serve.create_app", side_effect=AssertionError("started the server")),
    ):
        run_cli(monkeypatch, "serve", "-c", SERVER_RECIPE, "--check-config")

    report = capsys.readouterr().out
    assert "self_attn_backend: pytorch" in report


def test_predict_reports_unset_model_directory(monkeypatch):
    monkeypatch.delenv("QWEN38_MODEL", raising=False)
    with pytest.raises(SystemExit, match="model_path uses unset environment variables: QWEN38_MODEL"):
        run_cli(monkeypatch, "predict", "-c", QWEN_RECIPE, "--check-config")


def test_predict_reports_missing_kernels_for_int4_vocab_head(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("QWEN38_MODEL", str(ROOT / "tests/test_model_lm"))
    monkeypatch.setattr(preflight, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(preflight, "_CPP_OPS_AVAILABLE", False)
    output = tmp_path / "predictions.txt"
    with pytest.raises(
        SystemExit, match="vocabulary_quantization requires CUDA, FP16/BF16 and the Eole CUDA extension"
    ):
        run_cli(
            monkeypatch,
            "predict",
            "-c",
            QWEN_RECIPE,
            "--check-config",
            "--vocabulary_quantization",
            "int4",
            "--output",
            output,
        )
    assert not output.exists()


def test_predict_reports_remote_model_as_unverified(monkeypatch, tmp_path, capsys):
    src = tmp_path / "input.txt"
    src.write_text("Test\n")
    with (
        patch("eole.models.hf_resolver.list_repo_files", side_effect=AssertionError("contacted the Hub")),
        patch("eole.bin.run.predict.predict", side_effect=AssertionError("ran prediction")),
    ):
        run_cli(monkeypatch, "predict", "--check-config", "--model_path", "org/model", "--src", src)
    report = capsys.readouterr().out
    assert "org/model (Hugging Face ID; download and metadata checks deferred)" in report
    assert str(src) in report
