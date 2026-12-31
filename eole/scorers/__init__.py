"""Module for dynamic scoring"""

from functools import cache
from pathlib import Path
import importlib

from .scorer import Scorer, build_scorers

_SCORERS = {}


def get_scorers_cls(metric_names):
    """Returns a dict with scorers related to the metrics
    indicated in `metric_names`."""
    _load_builtin_scorers()
    scorers_cls = {}
    for name in metric_names:
        if name not in _SCORERS.keys():
            raise ValueError("specified metric not supported!")
        scorers_cls[name] = _SCORERS[name]
    return scorers_cls


def load_scorer_modules(module_names):
    """Import external modules that register custom scorers."""
    _load_builtin_scorers()
    for module_name in module_names:
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise ValueError(f"scorer_modules: cannot import {module_name!r}: {exc}") from exc


__all__ = ["get_scorers_cls", "build_scorers", "load_scorer_modules"]


def register_scorer(metric):
    """Scorer register that can be used to add new scorer class."""

    def register_scorer_cls(cls):
        if metric in _SCORERS.keys():
            raise ValueError("Cannot register duplicate scorer for metric ({})".format(metric))
        if not issubclass(cls, Scorer):
            raise ValueError("scorer ({}: {}) must extend Scorer".format(metric, cls.__name__))
        _SCORERS[metric] = cls
        return cls

    return register_scorer_cls


@cache
def _load_builtin_scorers():
    """Defer registration so conversion tools can import input templates alone."""
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.name.startswith(("_", ".")):
            continue
        if path.suffix == ".py" or path.is_dir():
            importlib.import_module(f"{__name__}.{path.stem}")


def __getattr__(name):
    if name == "AVAILABLE_SCORERS":
        _load_builtin_scorers()
        return _SCORERS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
