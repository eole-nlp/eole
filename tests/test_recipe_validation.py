"""Regression checks for recipe discovery and offline server config validation."""

from unittest.mock import patch

from pydantic import ValidationError
import pytest

from tests.test_recipes import check_recipes


def test_nested_yml_server_config_uses_runtime_loader(tmp_path, capsys):
    nested = tmp_path / "workspace" / "examples"
    nested.mkdir(parents=True)
    config_path = nested / "serve.yml"
    config_path.write_text(
        "models_root: /models\n"
        "models:\n"
        "  - id: chat\n"
        "    path: example/checkpoint\n"
        "    preload: true\n"
        "    config:\n"
        "      batch_size: 1\n",
        encoding="utf-8",
    )
    with patch("eole.server.model.Model.load", side_effect=AssertionError("recipe check loaded a model")):
        check_recipes(tmp_path)
    assert f"Config validated [serve]: {config_path}" in capsys.readouterr().out

    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("batch_size: 1", "batch_size: invalid"),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="batch_size") as raised:
        check_recipes(tmp_path)
    assert f"Recipe: {config_path}" in raised.value.__notes__


def test_metric_fragment_is_validated_as_training_config(tmp_path):
    fragment = tmp_path / "comet-valid-metrics.yaml"
    fragment.write_text("valid_metrics: [EOLE-COMET]\ncomet_batch_size: invalid\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="comet_batch_size"):
        check_recipes(tmp_path)
