"""Python workflow for native training and checkpoint continuation."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from eole.api.execution import local_gpu_ranks
from eole.config.cli import read_config_file
from eole.config.run import TrainConfig
from eole.training import train
from eole.training.events import TrainingProgress, TrainingResult


def _merge(values, overrides):
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(values.get(key), dict):
            _merge(values[key], value)
        else:
            values[key] = deepcopy(value)


class TrainingPipeline:
    """Reusable training recipe. Each call launches a fresh job.

    Pass a TrainConfig or a nested mapping, or use from_yaml. Overrides follow
    the YAML structure. An explicit devices list selects a single-host launch
    using consecutive visible CUDA devices from zero, or CPU for an empty list.
    Omit devices to retain the recipe's global ranks for multi-host runs.
    """

    def __init__(
        self,
        config: TrainConfig | Mapping[str, Any],
        *,
        overrides: Mapping[str, Any] | None = None,
        devices: Sequence[int] | None = None,
        parallel_mode: Literal["data_parallel", "tensor_parallel"] | None = None,
    ):
        if isinstance(config, TrainConfig):
            values = config.model_dump(exclude_unset=True, round_trip=True)
        elif isinstance(config, Mapping):
            values = deepcopy(dict(config))
        else:
            raise TypeError("Expected a TrainConfig or a configuration mapping")
        if overrides is not None:
            _merge(values, overrides)
        training = values.setdefault("training", {})
        if not isinstance(training, dict):
            raise ValueError("training must be a mapping")
        if devices is not None:
            ranks = local_gpu_ranks(devices)
            training.update(gpu_ranks=ranks, world_size=max(1, len(ranks)))
        if parallel_mode is not None:
            training["parallel_mode"] = parallel_mode
        self._config = TrainConfig(**values)
        if isinstance(config, TrainConfig):
            self._config._config_file = config._config_file
        if self._config.n_sample:
            raise ValueError("TrainingPipeline requires n_sample=0. Use the CLI to export samples.")

    @classmethod
    def from_yaml(cls, path: str | Path, **options) -> "TrainingPipeline":
        """Read a recipe using the same environment expansion as the CLI."""
        pipeline = cls(read_config_file(path), **options)
        pipeline._config._config_file = str(path)
        return pipeline

    @property
    def config(self) -> TrainConfig:
        """Return a detached copy of the validated recipe."""
        return self._config.model_copy(deep=True)

    def train(
        self, *, train_steps: int | None = None, on_progress: Callable[[TrainingProgress], None] | None = None
    ) -> TrainingResult:
        """Run the recipe, including any configured fine-tuning options."""
        return self._run(None, train_steps, on_progress)

    def resume(
        self,
        checkpoint: str | Path,
        *,
        mode: Literal["auto", "restart", "exact"] | None = None,
        train_steps: int | None = None,
        on_progress: Callable[[TrainingProgress], None] | None = None,
    ) -> TrainingResult:
        """Continue from a saved optimizer state up to an absolute step target."""
        path = Path(checkpoint).expanduser().resolve()
        for filename in ("config.json", "vocab.json", "model.00.safetensors", "optimizer.pt"):
            if not (path / filename).is_file():
                raise ValueError(f"Cannot resume from {path}: missing {filename}")
        if mode not in (None, "auto", "restart", "exact"):
            raise ValueError("Expected auto, restart or exact resume mode")
        return self._run(path, train_steps, on_progress, mode)

    def _run(self, checkpoint, train_steps, on_progress, mode=None):
        config = self.config
        running = config.training
        if on_progress is not None and not callable(on_progress):
            raise TypeError("on_progress must be callable")
        if train_steps is not None:
            if type(train_steps) is not int or train_steps < 1 or running.single_pass:
                raise ValueError("train_steps must be a positive integer for a step-based run")
            running.train_steps = train_steps
        if not running.single_pass and running.train_steps < 1:
            raise ValueError("train_steps must be positive for step-based training")
        if checkpoint is not None:
            if running.reset_optim == "keep_states":
                raise ValueError("resume requires the saved step counter. Use train() for reset_optim=keep_states.")
            running.resume_mode = mode or running.resume_mode
            if running.resume_mode == "exact":
                running.reset_optim = "none"
            if running.comet_data is not None or running.reset_optim in ("all", "states"):
                raise ValueError("resume requires a training job that restores optimizer state")
            running.train_from = str(checkpoint)
        return train(config, on_progress=on_progress)
