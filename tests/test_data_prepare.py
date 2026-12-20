#!/usr/bin/env python
# -*- coding: utf-8 -*-
import copy
import unittest
import glob
import os
from eole.training.worker import TrainingInitializer
from eole.constants import CorpusName

SAVE_DATA_PREFIX = "tests/data/test_data_prepare"


def get_default_opts():
    import yaml

    with open("tests/data/data.yaml") as f:
        data_config = yaml.safe_load(f)["data"]
    # TODO: handle "config" override in pydantic model
    default_opts = {
        "data": data_config,
        "src_vocab": "tests/data/vocab-train.src",
        "tgt_vocab": "tests/data/vocab-train.tgt",
        # Add minimal model config
        "model": {
            "architecture": "transformer",
            "layers": 2,
            "hidden_size": 512,
        },
        # Add minimal training config for the refactored code
        "training": {
            "train_from": None,
            "update_vocab": False,
        },
    }
    from eole.config.run import TrainConfig

    opt = TrainConfig(**default_opts)
    opt._validate_data_config()
    # Inject some dummy training options that may needed when build fields
    return opt


default_opts = get_default_opts()


class TestData(unittest.TestCase):
    def __init__(self, *args, **kwargs):
        super(TestData, self).__init__(*args, **kwargs)
        self.opt = default_opts

    def dataset_build(self, opt):
        try:
            # Old: prepare_transforms_vocabs(opt, {})
            # New: use TrainingInitializer
            initializer = TrainingInitializer(opt)
            transforms_cls = {}  # Empty dict as before
            vocabs, transforms = initializer._prepare_vocabs_and_transforms(opt, transforms_cls, metadata=None)
        except SystemExit as err:
            print(err)
        except IOError as err:
            if opt.skip_empty_level != "error":
                raise err
            else:
                print(f"Catched IOError: {err}")
        finally:
            # Remove the generated *pt files.
            for pt in glob.glob(SAVE_DATA_PREFIX + "*.pt"):
                os.remove(pt)
            if self.opt.save_data:
                # Remove the generated data samples
                sample_path = os.path.join(os.path.dirname(self.opt.save_data), CorpusName.SAMPLE)
                if os.path.exists(sample_path):
                    for f in glob.glob(sample_path + "/*"):
                        os.remove(f)
                    os.rmdir(sample_path)


def _add_test(param_setting, methodname):
    """
    Adds a Test to TestData according to settings
    Args:
        param_setting: list of tuples of (param, setting)
        methodname: name of the method that gets called
    """

    def test_method(self):
        if param_setting:
            opt = copy.deepcopy(self.opt)
            for param, setting in param_setting:
                setattr(opt, param, setting)
        else:
            opt = self.opt
        getattr(self, methodname)(opt)

    if param_setting:
        name = "test_" + methodname + "_" + "_".join(str(param_setting).split())
    else:
        name = "test_" + methodname + "_standard"
    setattr(TestData, name, test_method)
    test_method.__name__ = name


class TestTrainingInitializer(unittest.TestCase):
    def test_resume_preserves_current_topology(self):
        config = copy.deepcopy(default_opts)
        previous = copy.deepcopy(default_opts)
        previous.training.world_size = 4
        previous.training.gpu_ranks = [2, 3]
        previous.training.parallel_mode = "tensor_parallel"
        previous.training.master_port = 12345
        updated = TrainingInitializer(config)._update_config_with_metadata({"config": previous})
        self.assertEqual(updated.training.gpu_ranks, config.training.gpu_ranks)
        self.assertEqual(updated.training.world_size, config.training.world_size)
        self.assertEqual(updated.training.parallel_mode, config.training.parallel_mode)
        self.assertEqual(updated.training.master_port, config.training.master_port)

    def test_resume_preserves_source_config_path(self):
        config = copy.deepcopy(default_opts)
        config.training.train_from = "checkpoint.pt"
        config._config_file = "train.yaml"
        checkpoint_config = copy.deepcopy(default_opts)

        updated = TrainingInitializer(config)._update_config_with_metadata({"config": checkpoint_config})

        self.assertEqual(updated._config_file, "train.yaml")


test_databuild = [
    [],
    [("src_vocab_size", 1), ("tgt_vocab_size", 1)],
    [("src_vocab_size", 10000), ("tgt_vocab_size", 10000)],
    # [("src_seq_len", 1)], # *_seq_len do not exist anymore it seems
    # [("src_seq_len", 5000)],
    # [("src_seq_length_trunc", 1)], # moved to transform opts, out of data config scope
    # [("src_seq_length_trunc", 5000)],
    # [("tgt_seq_len", 1)],
    # [("tgt_seq_len", 5000)],
    # [("tgt_seq_length_trunc", 1)],
    # [("tgt_seq_length_trunc", 5000)],
    [("share_vocab", True)],
    [("save_data", SAVE_DATA_PREFIX), ("n_sample", 30)],
    [("save_data", SAVE_DATA_PREFIX), ("n_sample", 30), ("skip_empty_level", "error")],
]

for p in test_databuild:
    _add_test(p, "dataset_build")
