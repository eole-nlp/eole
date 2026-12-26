"""Small, serializable values shared by training workers and their caller."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TrainingProgress:
    """One completed optimizer step. The target is None for single-pass jobs."""

    step: int
    train_steps: int | None
    learning_rate: float
    validation_perplexity: float | None = None
    training_metrics: dict[str, float] = field(default_factory=dict)
    validation_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of a successful run. Steps are absolute, including on resume."""

    step: int
    model_path: Path
    checkpoint: Path | None
    stopped_early: bool
    world_size: int
    best_step: int | None = None
    best_checkpoint: Path | None = None
