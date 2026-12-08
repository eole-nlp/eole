"""Base class for commands driven by a YAML config (``train``, ``predict``, ...).

Kept out of ``eole/bin/run/__init__.py`` so that package stays a manifest that
imports no config code: ``eole.bin`` reads every manifest to build the CLI, and
pulling ``eole.config`` in there would drag torch into ``eole --help``.
"""

from eole.bin.base import BaseBin
from eole.config.cli import add_config_args, config_from_args, read_config_file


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
        add_config_args(parser, cls.config_class)

    @classmethod
    def build_config(cls, args):
        config_dict = read_config_file(args.config)
        # explicit command line flags win over the YAML file
        config_dict.update(config_from_args(args))
        config = cls.config_class(**config_dict)
        if hasattr(config, "_config_file"):
            config._config_file = args.config
        return config

    @classmethod
    def run(cls, args):
        raise NotImplementedError
