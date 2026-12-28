import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import save_file

from eole.config.run import PredictConfig
from eole.models import hf_resolver
from eole.models.hf_checkpoint import HuggingfaceFiles
from eole.models.hf_resolver import is_hf_model_directory, resolve_preconverted_eole_hf_repo
from eole.models.registry import get_model_class
from eole.modules.vad.silero import SileroVAD
from eole.predict import build_predictor, get_infer_class
from eole.scorers.eole_comet import _resolve_model_dir as resolve_comet_model_dir
from eole.scorers.eole_metricx import _resolve_model_dir as resolve_metricx_model_dir


class TestHfEoleResolver(unittest.TestCase):
    def test_local_hf_config_defers_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            config_path = model_dir / "config.json"
            config_path.write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}), encoding="utf-8")
            (model_dir / "model.safetensors").touch()

            self.assertTrue(is_hf_model_directory(model_dir))
            config = PredictConfig(model_path=str(model_dir), src="dummy")
            self.assertIsNone(config.model)

            config_path.write_text(json.dumps({"model": {"architecture": "transformer_lm"}}), encoding="utf-8")
            self.assertFalse(is_hf_model_directory(model_dir))

    def test_build_predictor_loads_preconverted_hf_repo_as_local_eole_model(self):
        class FakeModelClass:
            @staticmethod
            def for_inference(config, device_id):
                return object(), {"src": object()}, SimpleNamespace(architecture="transformer_encoder_scorer")

        class FakePredictor:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        config = SimpleNamespace(
            model_path=["owner/model"],
            hf_token="token",
            model=SimpleNamespace(),
            _update_with_model_config=MagicMock(),
            update=MagicMock(),
        )

        with (
            patch("eole.predict.resolve_preconverted_eole_hf_repo", return_value="/tmp/eole-model") as resolve,
            patch("eole.predict.get_model_class", return_value=FakeModelClass) as get_model,
            patch("eole.predict.get_infer_class", return_value=FakePredictor),
            patch("eole.predict.GNMTGlobalScorer.from_config", return_value=object()),
            patch("eole.models.hf_loader.load_hf_model") as load_hf_model,
        ):
            predictor = build_predictor(config)

        self.assertIsInstance(predictor, FakePredictor)
        self.assertEqual(config.model_path, ["/tmp/eole-model"])
        config._update_with_model_config.assert_called_once()
        resolve.assert_called_once_with("owner/model", token="token", revision=None)
        get_model.assert_called_once_with(config.model)
        load_hf_model.assert_not_called()

    def test_build_predictor_falls_back_to_generic_hf_loader(self):
        class FakePredictor:
            def __init__(self, *args, **kwargs):
                pass

        config = SimpleNamespace(
            model_path=["owner/model"],
            hf_token=None,
            update=MagicMock(),
        )
        model_config = SimpleNamespace(architecture="transformer_encoder_scorer")

        with (
            patch("eole.predict.resolve_preconverted_eole_hf_repo", return_value=None),
            patch("eole.models.hf_loader.load_hf_model", return_value=(object(), {}, model_config)) as load_hf_model,
            patch("eole.predict.get_infer_class", return_value=FakePredictor),
            patch("eole.predict.GNMTGlobalScorer.from_config", return_value=object()),
        ):
            build_predictor(config)

        load_hf_model.assert_called_once_with(config, 0)

    def test_comet_scorer_resolves_preconverted_hf_repo(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("eole.scorers.eole_comet.resolve_preconverted_eole_hf_repo", return_value="/tmp/comet") as resolve,
        ):
            self.assertEqual(resolve_comet_model_dir("owner/comet"), "/tmp/comet")

        resolve.assert_called_once_with("owner/comet")

    def test_metricx_scorer_resolves_preconverted_hf_repo(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch(
                "eole.scorers.eole_metricx.resolve_preconverted_eole_hf_repo", return_value="/tmp/metricx"
            ) as resolve,
        ):
            self.assertEqual(resolve_metricx_model_dir("owner/metricx"), "/tmp/metricx")

        resolve.assert_called_once_with("owner/metricx")

    def test_missing_model_config_errors_are_clear(self):
        with self.assertRaisesRegex(ValueError, "Model config is missing"):
            get_model_class(None)

        with self.assertRaisesRegex(ValueError, "Model config is missing"):
            get_infer_class(None)


SHA = "a" * 40


@pytest.fixture
def hub(tmp_path, monkeypatch):
    names = ["config.json", "vocab.json", "model.00.safetensors", "model.01.safetensors"]
    info = SimpleNamespace(sha=SHA, siblings=[SimpleNamespace(rfilename=name) for name in names])

    def config(local_dir, **kwargs):
        path = Path(local_dir) / "config.json"
        path.write_bytes((Path(__file__).parent / "test_model" / "config.json").read_bytes())
        return str(path)

    def download(local_dir, **kwargs):
        directory = Path(local_dir)
        (directory / "vocab.json").write_text("{}")
        for name in names[2:]:
            save_file({"weight": torch.ones(1)}, directory / name)

    mocks = SimpleNamespace(
        model_info=MagicMock(return_value=info),
        hf_hub_download=MagicMock(side_effect=config),
        snapshot_download=MagicMock(side_effect=download),
    )
    for key, mock in vars(mocks).items():
        monkeypatch.setattr(hf_resolver, key, mock)
    monkeypatch.setattr(hf_resolver, "hf_cache_dir", lambda _: tmp_path)
    return mocks


@pytest.mark.parametrize("cached", [False, True])
def test_vad_rejects_translation_model_before_downloading_weights(hub, cached):
    if cached:
        assert resolve_preconverted_eole_hf_repo("owner/model")
        hub.snapshot_download.reset_mock()
    with pytest.raises(FileNotFoundError, match="owner/model"):
        SileroVAD.from_file("owner/model")
    hub.snapshot_download.assert_not_called()


def test_pinned_inventory_and_offline_reuse(hub):
    result = resolve_preconverted_eole_hf_repo("owner/model", token="token")
    for call in [hub.hf_hub_download, hub.snapshot_download]:
        assert call.call_args.kwargs["revision"] == SHA
        assert call.call_args.kwargs["token"] == "token"
    hub.model_info.side_effect = RuntimeError("offline")
    assert resolve_preconverted_eole_hf_repo("owner/model") == result
    assert resolve_preconverted_eole_hf_repo("owner/model", revision=SHA) == result
    assert hub.model_info.call_count == 1
    assert resolve_preconverted_eole_hf_repo("owner/model", revision="b" * 40) is None
    assert hub.model_info.call_args.kwargs["revision"] == "b" * 40


@pytest.mark.parametrize("damage", ["missing", "empty", "truncated"])
def test_cached_shard_damage_rejected_and_repaired(hub, damage):
    directory = Path(resolve_preconverted_eole_hf_repo("owner/model"))
    shard = directory / "model.01.safetensors"
    if damage == "missing":
        shard.unlink()
    elif damage == "empty":
        shard.write_bytes(b"")
    else:
        shard.write_bytes(shard.read_bytes()[:-1])
    download = hub.snapshot_download.side_effect
    hub.snapshot_download.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="download failed"):
        resolve_preconverted_eole_hf_repo("owner/model")
    hub.snapshot_download.side_effect = download
    assert resolve_preconverted_eole_hf_repo("owner/model") == str(directory)


def test_partial_download_never_becomes_a_cache_hit(hub):
    def interrupted(local_dir, **kwargs):
        directory = Path(local_dir)
        (directory / "vocab.json").write_text("{}")
        save_file({"weight": torch.ones(1)}, directory / "model.00.safetensors")
        raise OSError("missing second shard")

    hub.snapshot_download.side_effect = interrupted
    with pytest.raises(RuntimeError, match="download failed"):
        resolve_preconverted_eole_hf_repo("owner/model")
    hub.snapshot_download.side_effect = None
    with pytest.raises(RuntimeError, match="Incomplete"):
        resolve_preconverted_eole_hf_repo("owner/model")
    assert hub.snapshot_download.call_count == 2


def test_offline_or_transformers_repo_defers_to_generic_loader(hub):
    hub.model_info.side_effect = RuntimeError("offline")
    assert resolve_preconverted_eole_hf_repo("owner/model") is None
    hub.model_info.side_effect = None
    hub.model_info.return_value.siblings = [SimpleNamespace(rfilename="model.safetensors")]
    assert resolve_preconverted_eole_hf_repo("owner/model") is None
    hub.snapshot_download.assert_not_called()


def test_remote_config_download_failure(hub):
    hub.hf_hub_download.side_effect = RuntimeError("rate limited")
    with pytest.raises(RuntimeError, match="config validation failed"):
        resolve_preconverted_eole_hf_repo("owner/model")


def test_revision_reaches_transformers_assets_and_lazy_shards(tmp_path):
    args = SimpleNamespace(model_dir="owner/model", output=str(tmp_path), token=None, revision=SHA)
    with patch("eole.models.hf_checkpoint.hf_hub_download", return_value="/cached/file") as download:
        hf = HuggingfaceFiles.fetch(args)
    assert all(call.kwargs["revision"] == SHA for call in download.call_args_list)
    hf.wmap_path = str(tmp_path / "model.safetensors.index.json")
    (tmp_path / "weights.safetensors").write_bytes(b"stale shard from a different revision")
    with patch("huggingface_hub.hf_hub_download", return_value="/cached/weights.safetensors") as shard:
        hf._get_raw_ckpt(str(tmp_path), "weights.safetensors")
    assert shard.call_args.kwargs["revision"] == SHA


def test_server_resolves_pinned_snapshot(hub, tmp_path):
    from eole.server.model import Model

    model = Model(model_path="owner/model", models_root=str(tmp_path), revision=SHA)
    model.maybe_retrieve_model()
    assert Path(model.local_path).name == SHA
    assert hub.model_info.call_args.kwargs["revision"] == SHA


def test_revision_requires_a_single_hub_id():
    assert PredictConfig(model_path="owner/model", revision=SHA, src="dummy").revision == SHA
    with pytest.raises(ValueError, match="commit SHA"):
        PredictConfig(model_path="owner/model", revision="main", src="dummy")
    with pytest.raises(ValueError, match="one Hugging Face"):
        PredictConfig(model_path=["owner/model", "owner/other"], revision=SHA, src="dummy")


def test_pinned_predictor_switches_to_validated_local_config(hub):
    config = PredictConfig(model_path="owner/model", revision=SHA, src="dummy")
    with patch("eole.predict._load_local_eole_model", side_effect=RuntimeError("ready to load")):
        with pytest.raises(RuntimeError, match="ready to load"):
            build_predictor(config)
    assert Path(config.model_path[0]).name == SHA
    assert config.model is not None


if __name__ == "__main__":
    unittest.main()
