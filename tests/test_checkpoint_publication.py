"""A failed write must leave the previous checkpoint and live parameters intact."""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from eole.models import model_saver


@pytest.fixture
def saver(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 1)
    config = SimpleNamespace(
        model=SimpleNamespace(share_embeddings=False, share_decoder_embeddings=False),
        training=SimpleNamespace(freeze_encoder=False, freeze_decoder=False),
    )
    monkeypatch.setattr(model_saver, "vocabs_to_dict", lambda vocabs: {})
    monkeypatch.setattr(model_saver, "recursive_model_fields_set", lambda config: {})
    return model_saver.TrainingModelSaver(
        tmp_path, model, config, {}, torch.optim.Adam(model.parameters()), keep_checkpoint=1
    )


@pytest.mark.parametrize("failure", ["_save_weights", "_save_config", "_publish"])
def test_failed_save_can_retry(saver, tmp_path, failure):
    saver.save(1)
    original = [p.detach().clone() for p in saver.model.parameters()]
    averages = [torch.full_like(p, 42) for p in original]
    with patch.object(saver, failure, side_effect=OSError("full disk")), pytest.raises(OSError, match="full disk"):
        saver.save(2, averages)
    for param, expected in zip(saver.model.parameters(), original):
        torch.testing.assert_close(param, expected)
    for name in ("optimizer.pt", "model.00.safetensors", "vocab.json", "config.json"):
        assert (tmp_path / name).resolve() == tmp_path / "step_1" / name
    assert not (tmp_path / "step_2").exists()
    assert not list(tmp_path.glob(".checkpoint-*"))
    saver.save(2, averages)
    assert not (tmp_path / "step_1").exists()
    torch.testing.assert_close(load_file(tmp_path / "model.00.safetensors")["weight"], averages[0])
    torch.testing.assert_close(saver.model.weight, original[0])


def test_legacy_links_survive_failed_pointer_swap(saver, tmp_path, monkeypatch):
    saver.save(1)
    (tmp_path / "latest").unlink()
    for path in (tmp_path / "step_1").iterdir():
        alias = tmp_path / path.name
        alias.unlink()
        alias.symlink_to(Path("step_1") / path.name)
    replace = os.replace

    def interrupt(src, dst):
        if dst == tmp_path / "latest":
            raise OSError("interrupted")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        saver.save(2)
    for path in (tmp_path / "step_1").iterdir():
        assert (tmp_path / path.name).resolve() == path


def test_copy_fallback(saver, tmp_path):
    with patch.object(Path, "symlink_to", side_effect=PermissionError):
        saver.save(1)
        saver.save(2)
    assert (tmp_path / "optimizer.pt").is_file()
    assert not (tmp_path / "optimizer.pt").is_symlink()
    torch.testing.assert_close(load_file(tmp_path / "model.00.safetensors"), saver.model.state_dict())


def test_frozen_modules_survive_strict_resume(saver, tmp_path):
    from eole.models.checkpoint_io import CheckpointLoader

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(2, 2)
            self.decoder = torch.nn.Linear(2, 2)
            self.generator = torch.nn.Linear(2, 1)

        def _checkpoint_key_for_param(self, name):
            return name

    saver.config.training.freeze_encoder = saver.config.training.freeze_decoder = True
    saver.model = Model().requires_grad_(False)
    saver.save(1)
    resumed = Model()
    CheckpointLoader(resumed).load(tmp_path, strict=True)
    torch.testing.assert_close(resumed.state_dict(), saver.model.state_dict())
