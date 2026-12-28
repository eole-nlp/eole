"""Exercise both CLI preflight paths without model downloads or inference."""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch

from eole.bin.main import main
from eole.bin import preflight
from eole.config import common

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
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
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


def test_check_config_runs_the_flash_attention_probe_before_falling_back(monkeypatch, tmp_path, capsys):
    """A FlashAttention + BF16 config must reach the probe, not short-circuit past it.

    The server fixture pins ``self_attn_backend: pytorch``, which skips the probe
    entirely, so a regression that stops consulting flash-attn would leave this
    file green. Ask for flash on a copy of the fixture, take the library away and
    pin the fallback that results.
    """
    model_path = tmp_path / "qwen3.5-0.8B"
    model_path.symlink_to(ROOT / "tests/test_model_lm", target_is_directory=True)
    recipe = tmp_path / "serve.flash.yaml"
    recipe.write_text(SERVER_RECIPE.read_text().replace("self_attn_backend: pytorch", "self_attn_backend: flash"))
    monkeypatch.setenv("EOLE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(preflight, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(preflight, "visible_device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    probed = []
    monkeypatch.setattr(common, "flash_attn_available", lambda: probed.append(True) or False)

    with (
        patch("eole.server.model.Model.load", side_effect=AssertionError("loaded a model")),
        patch("eole.bin.run.serve.create_app", side_effect=AssertionError("started the server")),
    ):
        run_cli(monkeypatch, "serve", "-c", recipe, "--check-config")

    assert probed, "the flash-attention probe never ran"
    assert "self_attn_backend: pytorch" in capsys.readouterr().out


def test_check_config_reports_an_unopenable_device(monkeypatch, tmp_path):
    """An advertised device the driver refuses must fail the check, not slip through.

    Containers expose a device count while refusing to open the device, and model
    configuration validation deliberately tolerates that. ``--check-config`` is
    where the user asked a question, so it has to open the device and name it.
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
        pytest.raises(SystemExit, match="cannot be opened"),
    ):
        run_cli(monkeypatch, "serve", "-c", SERVER_RECIPE, "--check-config")


def test_check_config_reports_the_devices_it_opened(monkeypatch, tmp_path, capsys):
    model_path = tmp_path / "qwen3.5-0.8B"
    model_path.symlink_to(ROOT / "tests/test_model_lm", target_is_directory=True)
    monkeypatch.setenv("EOLE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(preflight, "get_device_type", lambda: "cuda")
    monkeypatch.setattr(preflight, "visible_device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))

    with (
        patch("eole.server.model.Model.load", side_effect=AssertionError("loaded a model")),
        patch("eole.bin.run.serve.create_app", side_effect=AssertionError("started the server")),
    ):
        run_cli(monkeypatch, "serve", "-c", SERVER_RECIPE, "--check-config")

    assert "CUDA devices opened: 0=sm120" in capsys.readouterr().out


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


def test_predict_checks_local_vad_checkpoint_only_when_enabled(monkeypatch, tmp_path, capsys):
    recipe = tmp_path / "predict.yaml"
    recipe.write_text(
        f"model_path: org/whisper\ndata_type: audio\nsrc: {recipe}\n"
        f"vad:\n  model_path: {tmp_path / 'missing-detector'}\n"
    )
    run_cli(monkeypatch, "predict", "--check-config", "-c", recipe)
    assert "vad.model_path" not in capsys.readouterr().out
    for mode in ("chunk_skip", "segment"):
        with pytest.raises(SystemExit, match="vad.model_path must point to an existing checkpoint directory"):
            run_cli(monkeypatch, "predict", "--check-config", "-c", recipe, "-vad_mode", mode)


def test_predict_defers_remote_vad_checks(monkeypatch, tmp_path, capsys):
    recipe = tmp_path / "predict.yaml"
    recipe.write_text(
        f"model_path: org/whisper\ndata_type: audio\nsrc: {recipe}\n"
        f"vad:\n  model_path: org/silero\n  revision: {'a' * 40}\nvad_mode: segment\n"
    )
    with patch("eole.models.hf_resolver.resolve_preconverted_eole_hf_repo") as resolve:
        run_cli(monkeypatch, "predict", "--check-config", "-c", recipe)
        resolve.assert_not_called()
    report = capsys.readouterr().out
    assert "vad.model_path: org/silero (Hugging Face ID; download and metadata checks deferred)" in report


def test_predict_checks_vad_package_without_loading_weights(monkeypatch, tmp_path, capsys):
    recipe = tmp_path / "predict.yaml"
    detector = tmp_path / "vad"
    detector.mkdir()
    recipe.write_text(
        f"model_path: org/whisper\ndata_type: audio\nsrc: {recipe}\n"
        f"vad:\n  model_path: {detector}\nvad_mode: segment\n"
    )
    args = ("predict", "--check-config", "-c", recipe)
    metadata = detector / "config.json"
    with pytest.raises(SystemExit, match=r"config\.json"):
        run_cli(monkeypatch, *args)

    metadata.write_text('{"model":{"architecture":"whisper","version":"6.2"}}')
    with pytest.raises(SystemExit, match="architecture"):
        run_cli(monkeypatch, *args)

    metadata.write_text('{"model":{"architecture":"silero_vad","version":"6.2"}}')
    with pytest.raises(SystemExit, match=r"model\.\*\.safetensors"):
        run_cli(monkeypatch, *args)

    weights = detector / "model.01.safetensors"
    weights.touch()
    with pytest.raises(SystemExit, match="checkpoint directory"):
        run_cli(monkeypatch, *args, "-vad", f'{{"model_path":"{weights}"}}')
    capsys.readouterr()
    run_cli(monkeypatch, *args)
    assert f"vad.model_path: {detector.resolve()}" in capsys.readouterr().out


def test_predict_reports_remote_model_as_unverified(monkeypatch, tmp_path, capsys):
    src = tmp_path / "input.txt"
    src.write_text("Test\n")
    with (
        patch("eole.models.hf_resolver.model_info", side_effect=AssertionError("contacted the Hub")),
        patch("eole.bin.run.predict.predict", side_effect=AssertionError("ran prediction")),
    ):
        run_cli(monkeypatch, "predict", "--check-config", "--model_path", "org/model", "--src", src)
    report = capsys.readouterr().out
    assert "org/model (Hugging Face ID; download and metadata checks deferred)" in report
    assert str(src) in report
