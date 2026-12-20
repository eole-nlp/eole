#!/usr/bin/env python
"""Train models with dynamic data."""

from argparse import ArgumentParser

from eole.bin.run.base import RunBin
from eole.config.run import TrainConfig
from eole.training import train
from eole.utils.logging import logger


class Train(RunBin):
    """Training command-line interface."""

    config_class = TrainConfig
    require_config = True

    @classmethod
    def run(cls, args):
        """
        Execute training from command-line arguments.

        Args:
            args: Parsed command-line arguments.
        """
        config = cls.build_config(args)

        try:
            train(config)
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise


def _get_parser():
    """
    Get argument parser for sphinx-argparse documentation.

    Returns:
        ArgumentParser with all training arguments.
    """
    parser = ArgumentParser(description="Train neural machine translation models")
    Train.add_args(parser)
    return parser


if __name__ == "__main__":
    # Allow direct execution for testing
    parser = _get_parser()
    args = parser.parse_args()
    Train.run(args)
