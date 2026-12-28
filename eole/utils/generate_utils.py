"""Compatibility imports for eole.predict.generate_utils."""

from eole.predict.generate_utils import (
    GenerationConfig,
    build_predictor_from_model,
    generate_from_batch,
    generate_and_score,
)

__all__ = ["GenerationConfig", "build_predictor_from_model", "generate_from_batch", "generate_and_score"]
