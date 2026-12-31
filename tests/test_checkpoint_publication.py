"""A failed write must leave the previous checkpoint and live parameters intact."""

import errno
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
    with patch.object(Path, "symlink_to", side_effect=PermissionError), patch.object(
        os, "link", side_effect=PermissionError(errno.EPERM, "Operation not permitted")
    ):
        saver.save(1)
        saver.save(2)
    assert (tmp_path / "optimizer.pt").is_file()
    assert not (tmp_path / "optimizer.pt").is_symlink()
    torch.testing.assert_close(load_file(tmp_path / "model.00.safetensors"), saver.model.state_dict())


@pytest.mark.parametrize("copy", [False, True])
def test_nested_tokenizer_follows_latest_and_rollback(saver, tmp_path, monkeypatch, copy):
    relative = Path("alignment_tokenizer/tokenizer.json")

    def write_tokenizer(config_data):
        path = Path(saver.step_dir) / relative
        path.parent.mkdir()
        path.write_text(path.parents[1].name)

    monkeypatch.setattr(saver, "_save_transforms_artifacts", write_tokenizer)
    if copy:
        monkeypatch.setattr(Path, "symlink_to", Mock(side_effect=PermissionError))
        monkeypatch.setattr(os, "link", Mock(side_effect=PermissionError(errno.EPERM, "Operation not permitted")))
    saver.save(1)
    alias = tmp_path / relative
    assert alias.read_text() == "step_1"
    replace = os.replace

    def interrupt(src, dst):
        if dst == (alias if copy else tmp_path / "latest"):
            raise OSError("interrupted")
        replace(src, dst)

    with patch("os.replace", side_effect=interrupt), pytest.raises(OSError, match="interrupted"):
        saver.save(2)
    assert alias.read_text() == "step_1"
    saver.save(2)
    assert alias.read_text() == "step_2" and not (tmp_path / "step_1").exists()
    assert alias.is_symlink() != copy


def test_text_checkpoint_keeps_local_huggingface_tokenizer(tmp_path, monkeypatch):
    from eole import TrainingPipeline
    from eole.transforms.tokenize_id import HuggingfaceTokenizer
    from tests.recovery_utils import recipe, tokenizer

    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    tokenizer(tmp_path)
    original = tmp_path / "tokenizer.json"
    text = tmp_path / "train.txt"
    text.write_text("one two three\n")
    config = recipe(tmp_path, "sft", "trained")
    config["data"] = {"train": {"path_src": str(text)}}
    config["transforms"] = ["huggingface_tokenize"]
    config["transforms_configs"] = {"huggingface_tokenize": {"path": str(original)}}
    checkpoint = TrainingPipeline(config).train(train_steps=1).checkpoint
    original.rename(tmp_path / "offline.json")

    for path in (checkpoint, checkpoint.parent):
        saved = model_saver.get_metadata(str(path))["config"]
        transform = HuggingfaceTokenizer(saved)
        assert transform.path == str(path / "tokenizer.json")
        transform.warm_up()
        assert transform.apply({"src": "one two three"})["src_ids"] == [10, 11, 12]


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


def test_best_checkpoint_outlives_window_until_replaced(saver, tmp_path):
    saver.save_best(1)
    saver.save(2)
    assert (tmp_path / "step_1").is_dir()
    with patch.object(saver, "_publish", side_effect=OSError("interrupted")), pytest.raises(OSError):
        saver.save_best(3)
    assert saver.best_step == 1 and (tmp_path / "step_1").is_dir()
    saver.save_best(3)
    saver.save(4)
    assert saver.best_step == 3 and saver.last_saved_step == 4
    assert {p.name for p in tmp_path.glob("step_*")} == {"step_3", "step_4"}


def test_dpo_stops_after_tie_and_regression(saver, tmp_path):
    from eole.config.training import TrainingConfig
    from eole.training.trainer import Trainer
    from eole.training.worker import _run_training
    from eole.training.earlystopping import EarlyStopping, scorers_from_config
    from eole.training.reporting import CompositeReportMgr
    from eole.training.statistics import Statistics

    cfg = TrainingConfig(
        rl_algorithm="dpo", rl_reference_model="base", early_stopping=2, model_path=str(tmp_path), train_steps=6
    )
    optim = SimpleNamespace(training_step=1, learning_rate=lambda **kw: 0.001)
    stopper = EarlyStopping(cfg.early_stopping, scorers_from_config(cfg), consecutive=True)
    trainer = Trainer(
        saver.model,
        None,
        None,
        None,
        {},
        optim,
        cfg,
        0,
        -1,
        report_manager=CompositeReportMgr(2, []),
        model_saver=saver,
        earlystopper=stopper,
        batch_objective=SimpleNamespace(batch_size=lambda batch: 1),
    )

    def advance(*args, step):
        optim.training_step += 1

    losses = [0.8, 0.5, 0.5, 0.7, 0.9]
    validation = [Statistics(computed_metrics={"dpo_loss": x}) for x in losses]
    progress = []
    with patch.object(trainer, "_train_step", side_effect=advance), patch.object(
        trainer, "validate", side_effect=validation
    ):
        result = _run_training(SimpleNamespace(training=cfg), trainer, [({}, 0)] * 6, [], 1, 5, progress.append)
    assert result.stopped_early and result.step == 4 and result.best_step == 2
    assert result.best_checkpoint == tmp_path / "step_2" and result.best_checkpoint.is_dir()
    assert result.checkpoint == tmp_path / "step_4" and result.checkpoint.is_dir()
    assert [event.validation_metrics["dpo_loss"] for event in progress] == losses[:4]


def test_recovery_failure_leaves_previous_state(saver, tmp_path):
    saver.recovery_state = lambda step: {"step": step}
    saver.save(1)
    with patch.object(saver, "recovery_state", side_effect=OSError("interrupted")), pytest.raises(OSError):
        saver.save(2)
    assert (tmp_path / "recovery.json").resolve() == tmp_path / "step_1/recovery.json"
    assert (tmp_path / "optimizer.pt").resolve() == tmp_path / "step_1/optimizer.pt"
    assert not (tmp_path / "step_2").exists()
