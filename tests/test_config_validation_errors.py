"""Config validation fails with ``ValueError``, not ``assert``.

``assert`` is stripped under ``python -O``, so a check written that way can stop
running without anyone noticing, and under Pydantic it surfaces as
``AssertionError`` instead of a validation error with a field attached. These tests
cover the checks that used to be asserts, and keep new ones from creeping back.
"""

import ast
import pathlib

import pytest
import torch
from pydantic import ValidationError

from eole.config.data import DataConfig
from eole.config.models import EmbeddingsConfig, PositionEncodingType
from eole.config.training import TrainingConfig

CONFIG_ROOT = pathlib.Path(__file__).resolve().parents[1] / "eole" / "config"


def test_config_package_does_not_use_assert():
    offenders = [
        f"{path.name}:{node.lineno}"
        for path in sorted(CONFIG_ROOT.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Assert)
    ]

    assert offenders == [], (
        "assert statements are skipped under `python -O`: raise ValueError so the check always runs "
        f"and reports as a validation error ({offenders})"
    )


def test_mismatched_dropout_schedule_is_a_validation_error():
    with pytest.raises(ValidationError, match="Number of dropout values must match dropout_steps values"):
        TrainingConfig(dropout=[0.1, 0.2], dropout_steps=[0])


def test_mismatched_accum_count_schedule_is_a_validation_error():
    with pytest.raises(ValidationError, match="Number of accum_count values must match number of accum_steps"):
        TrainingConfig(accum_count=[1, 2], accum_steps=[0])


def test_int8_compute_dtype_is_rejected():
    with pytest.raises(ValidationError, match="int8 compute_dtype is currently only used for inference"):
        TrainingConfig(compute_dtype=torch.int8)


def test_update_vocab_requires_train_from():
    with pytest.raises(ValidationError, match="-update_vocab needs -train_from option"):
        TrainingConfig(update_vocab=True)


def test_learned_positions_require_n_positions():
    with pytest.raises(ValidationError, match="n_positions must be set"):
        EmbeddingsConfig(position_encoding_type=PositionEncodingType.Learned)


def test_positional_encoding_owns_normalization():
    with pytest.raises(ValidationError, match="embeddings normalization is already handled"):
        EmbeddingsConfig(position_encoding_type=PositionEncodingType.SinusoidalConcat, normalize=True)


def test_build_vocab_requires_a_target_vocab_when_not_sharing():
    config = DataConfig(data={}, src_vocab="dummy")

    with pytest.raises(ValueError, match="-tgt_vocab is required if not -share_vocab"):
        config._validate_vocab_config(build_vocab_only=True)


def test_top_p_is_a_probability():
    from eole.config.inference import DecodingConfig

    assert DecodingConfig(top_p=1.0).top_p == 1.0
    with pytest.raises(ValidationError, match="top_p"):
        DecodingConfig(top_p=1.01)
