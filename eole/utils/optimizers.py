"""Compatibility imports for eole.training.optimizers."""

from eole.training.optimizers import (
    build_torch_optimizer,
    make_learning_rate_decay_fn,
    noam_decay,
    noamwd_decay,
    cosine_decay,
    exponential_decay,
    rsqrt_decay,
    MultipleOptimizer,
    Optimizer,
    OPTIMI_AVAILABLE,
)

__all__ = [
    "build_torch_optimizer",
    "make_learning_rate_decay_fn",
    "noam_decay",
    "noamwd_decay",
    "cosine_decay",
    "exponential_decay",
    "rsqrt_decay",
    "MultipleOptimizer",
    "Optimizer",
    "OPTIMI_AVAILABLE",
]
