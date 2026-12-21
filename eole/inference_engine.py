"""Compatibility imports for the original inference engine module."""

from eole.predict.engine import InferenceEngine, InferenceEnginePY
from eole.predict.ct2_engine import InferenceEngineCT2

__all__ = ["InferenceEngine", "InferenceEnginePY", "InferenceEngineCT2"]
