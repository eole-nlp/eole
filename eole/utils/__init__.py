"""Module defining various utilities."""

from eole.utils.misc import use_gpu, set_random_seed
from eole.utils.alignment import make_batch_align_matrix
from eole.utils.report_manager import build_report_manager
from eole.utils.statistics import Statistics
from eole.utils.attention_entropy import (
    compute_attention_entropy,
    compute_attention_entropy_from_dict,
    aggregate_attention_entropy,
    compute_batch_attention_entropy,
)

__all__ = [
    "use_gpu",
    "set_random_seed",
    "build_report_manager",
    "Statistics",
    "MultipleOptimizer",
    "Optimizer",
    "EarlyStopping",
    "scorers_from_config",
    "make_batch_align_matrix",
    "compute_attention_entropy",
    "compute_attention_entropy_from_dict",
    "aggregate_attention_entropy",
    "compute_batch_attention_entropy",
]


def __getattr__(name):
    # Keep ordinary utility imports independent of the training launcher.
    if name in {"MultipleOptimizer", "Optimizer"}:
        from eole.utils import optimizers

        return getattr(optimizers, name)
    if name in {"EarlyStopping", "scorers_from_config"}:
        from eole.utils import earlystopping

        return getattr(earlystopping, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
