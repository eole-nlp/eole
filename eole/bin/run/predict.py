#!/usr/bin/env python
# -*- coding: utf-8 -*-
from eole.predict.engine import InferenceEnginePY
from eole.predict.ct2_engine import InferenceEngineCT2
from eole.constants import ModelType
from argparse import ArgumentParser
from eole.utils.device import use_gpu
from eole.utils.misc import set_random_seed
from torch.profiler import profile, record_function, ProfilerActivity
from eole.config.run import PredictConfig
from eole.bin.run.base import RunBin


def model_type(config) -> ModelType:
    if config.decoder is None:
        return ModelType.ENCODER
    elif config.encoder is None:
        return ModelType.DECODER
    else:
        return ModelType.ENCODER_DECODER


def predict(config):
    set_random_seed(config.seed, use_gpu(config))
    if config.engine == "eole":
        engine = InferenceEnginePY(config)
    elif config.engine == "ct2":
        engine = InferenceEngineCT2(config, model_type(config.model))
    else:
        raise ValueError("You need to use --engine with 'eole' or 'ct2'")
    try:
        engine.infer_file()
    finally:
        engine.terminate()


class Predict(RunBin):
    config_class = PredictConfig
    require_config = False

    @classmethod
    def add_args(cls, parser):
        from eole.bin.preflight import add_check_config_arg

        super().add_args(parser)
        add_check_config_arg(parser)

    @classmethod
    def run(cls, args):
        if getattr(args, "check_config", False):
            from eole.bin.preflight import check_predict, run_preflight

            return run_preflight(check_predict, cls.build_config, args)
        config = cls.build_config(args)

        if config.profile:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                profile_memory=True,
                with_stack=True,
            ) as prof:
                with record_function("Predict"):
                    predict(config)
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=40))
        else:
            predict(config)


def _get_parser():
    # Patch to allow autodoc with sphinx-argparse
    parser = ArgumentParser()
    Predict.add_args(parser)
    return parser
