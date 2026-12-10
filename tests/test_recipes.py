"""Validate repository recipe configs without running inference or training."""

from argparse import ArgumentParser
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from eole.config.cli import read_config_file
from eole.config.recipes import LiveCodeBenchConfig, Qwen38ValidationConfig
from eole.config.run import PredictConfig, TrainConfig
from eole.server.model import Server


RECIPES = Path(__file__).resolve().parents[1] / "recipes"
BENCHMARK_CONFIGS = {
    "livecodebench": LiveCodeBenchConfig,
    "qwen38_validation": Qwen38ValidationConfig,
}
# The remaining recipe environment variables are paths. Leave their placeholders
# intact so this check is independent of locally downloaded models and datasets.
RECIPE_CHECK_ENV = {"COMET_BATCH": "16", "CUDA_VISIBLE_DEVICES": ""}
WHISPER_EVAL = Path("whisper/eval/eval_config.yaml")


def validate_recipe(path, relative_path):
    config = read_config_file(path)
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping.")
    if "recipe_type" in config:
        BENCHMARK_CONFIGS[config["recipe_type"]](**config)
        return "benchmark"
    if "models" in config:
        server = Server()
        server.start(path, load_preloaded=False)
        for model in server.models.values():
            model.build_config(os.path.expandvars(model.model_path))
        return "serve"
    if path.name.endswith("-valid-metrics.yaml"):
        # The scoring guides document these keys as top-level training overrides.
        parent = read_config_file(RECIPES / "wmt17/smoke.yaml")
        TrainConfig(**{**parent, **config})
        return "training fragment"
    if relative_path == WHISPER_EVAL:
        # eval_librispeech.py supplies these inputs on the predict CLI.
        PredictConfig(
            **{
                **config,
                "model_path": "${EOLE_MODEL_DIR}/whisper-base-en-eole",
                "src": "audio_files.txt",
                "output": "hyp.txt",
            }
        )
        return "prediction fragment"
    if "training" in config or "data" in config:
        TrainConfig(**config)
        return "train"
    PredictConfig(**config)
    return "predict"


def check_recipes(recipes_dir):
    root = Path(recipes_dir)
    paths = sorted(path for path in root.rglob("*") if path.suffix in {".yaml", ".yml"} and path.is_file())
    if not paths:
        raise ValueError(f"No recipe YAML files found under {root}.")
    with patch.dict(os.environ, RECIPE_CHECK_ENV, clear=True):
        for path in paths:
            try:
                kind = validate_recipe(path, path.relative_to(root))
            except Exception as error:
                error.add_note(f"Recipe: {path}")
                raise
            print(f"Config validated [{kind}]: {path}")
    print(f"Validated {len(paths)} recipe configurations. Recipe execution is reported by separate CI steps.")


class TestRecipes(unittest.TestCase):
    def test_recipe_configs_parse(self):
        check_recipes(RECIPES)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("recipes_dir", nargs="?", type=Path, default=RECIPES)
    check_recipes(parser.parse_args().recipes_dir)
