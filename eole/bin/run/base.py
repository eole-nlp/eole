"""Base class for commands driven by a YAML config (``train``, ``predict``, ...).

Kept out of ``eole/bin/run/__init__.py`` so that package stays a manifest that
imports no config code: ``eole.bin`` reads every manifest to build the CLI, and
pulling ``eole.config`` in there would drag torch into ``eole --help``.
"""

import os
from argparse import ArgumentParser

import yaml

from eole.bin.base import BaseBin
from eole.config import get_non_default_values
from eole.config.cli import add_model


class RunBin(BaseBin):
    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--config",
            "-config",
            "-c",
            required=cls.require_config,
            help="Path of main YAML config file.",
        )
        add_model(parser, cls.config_class)

    @classmethod
    def build_config(cls, args):
        if args.config is not None:
            with open(args.config) as f:
                config_dict = yaml.safe_load(os.path.expandvars(f.read()))
        else:
            config_dict = {}

        # update config with non default values from command line args
        _parser = ArgumentParser()
        add_model(_parser, cls.config_class)
        defaults = vars(_parser.parse_args([]))
        stuff_to_update = get_non_default_values(args, defaults)
        config_dict.update(stuff_to_update)

        # pop extra fields added by argparse, not supported in pydantic configs
        for _key in ("bin", "sub_bin", "config"):
            config_dict.pop(_key, None)

        config = cls.config_class(**config_dict)
        if hasattr(config, "_config_file"):
            config._config_file = args.config
        return config

    @classmethod
    def run(cls, args):
        raise NotImplementedError
