"""Compatibility imports for the original trainer module."""

from eole.training.trainer import BatchProcessor, GradientSynchronizer, ScheduledParameter, Trainer, build_trainer

__all__ = ["BatchProcessor", "GradientSynchronizer", "ScheduledParameter", "Trainer", "build_trainer"]
