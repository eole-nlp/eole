"""Validate every recipe YAML parses into its config class.

Run as a script (``python eole/tests/test_recipes.py recipes``) or via
unittest discovery; the check itself lives in :func:`check_recipes`.
"""

from argparse import ArgumentParser
from eole.config.run import TrainConfig, PredictConfig
from eole.config.recipes import Qwen38ValidationConfig, LiveCodeBenchConfig
from glob import glob
import os
import unittest
import yaml


def check_recipes(recipes_dir):
    configs_to_check = glob(os.path.join(recipes_dir, "*", "*.yaml"))

    for config_path in configs_to_check:
        print(f"Checking: {config_path}")
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        if config_dict.get("recipe_type") == "qwen38_validation":
            Qwen38ValidationConfig(**config_dict)
        elif config_dict.get("recipe_type") == "livecodebench":
            LiveCodeBenchConfig(**config_dict)
        elif "training" in config_dict.keys() or "model" in config_dict.keys():
            # must be a TrainConfig
            try:
                # pop data to prevent missing data error
                config_dict["data"] = {}
                train_config = TrainConfig(**config_dict)
            except Exception as e:
                raise e
        elif "models" in config_dict.keys():
            # server example config, ignore for now
            pass
        else:
            # must be a PredictConfig
            try:
                predict_config = PredictConfig(**config_dict)
            except Exception as e:
                raise e


class TestRecipes(unittest.TestCase):
    def test_recipe_configs_parse(self):
        check_recipes(os.path.join(os.path.dirname(__file__), "..", "..", "recipes"))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("recipes_dir", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "..", "recipes"))
    args = parser.parse_args()
    check_recipes(args.recipes_dir)
