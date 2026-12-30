# Train and resume from Python

Run the [vocabulary preparation step](README.md#1-learn-subwords-and-build-the-vocabulary)
from the repository root. Keep `WMT17_RUN` set in the shell that starts Python.
The example uses the bundled English–German data and writes to a fresh
`python-model` directory under that run.

```python
import os
from pathlib import Path

from eole import TrainingPipeline, TrainingProgress


def report(event: TrainingProgress):
    if event.step % 100 == 0:
        print(event.step, event.train_steps, event.learning_rate, event.validation_perplexity)


def main():
    output = Path(os.environ["WMT17_RUN"]) / "python-model"
    pipeline = TrainingPipeline.from_yaml(
        "recipes/wmt17/smoke.yaml",
        devices=[],
        overrides={"training": {"model_path": str(output), "valid_steps": 100}},
    )
    first = pipeline.train(train_steps=200, on_progress=report)
    if first.checkpoint is None:
        raise RuntimeError("Training did not save a checkpoint")
    final = pipeline.resume(first.checkpoint, train_steps=600, on_progress=report)
    print(final.step, final.checkpoint, final.stopped_early)


if __name__ == "__main__":
    main()
```

The second call runs from step 201 through step 600. The target is an absolute
optimizer step. Use a new output directory when repeating the example.
The saver refuses to overwrite an existing step.

## Configure a run

- `TrainingPipeline.from_yaml(path)` expands environment variables like the CLI.
  Resolve relative paths from the current working directory.
- `TrainingPipeline(config)` accepts a nested mapping or a `TrainConfig`.
  Both constructors accept `overrides`. Mappings merge recursively and lists
  replace existing lists. Explicit `devices` and `parallel_mode` take precedence.
- Each launch uses a fresh copy. Reading `pipeline.config` returns a copy too.
  Use `train()` for a recipe that already specifies fine-tuning or optimizer
  reset options. Use `resume()` with a native training checkpoint containing
  optimizer state. Keep the same tensor-parallel layout when resuming.
  For the full single-GPU recipe, use `pipeline.resume(checkpoint)`
  to [restore indexed data positions](README.md#resume-an-indexed-run). Keep
  the same number of loader workers. Pass `mode="exact"` to require a saved
  cursor or `mode="restart"` to start data iteration over.
- The CLI handles `n_sample` exports. COMET training supports one process and
  exports a selected model without a resumable optimizer checkpoint.

## Choose devices

| Selection | Execution |
| --- | --- |
| Omit `devices` | Keep the recipe's world size and global ranks |
| `devices=[]` | CPU |
| `devices=[0]` | First visible GPU |
| `devices=[0, 1]` | Two visible GPUs on this host |

For two GPUs, change the constructor inside `main()` to the following.

```python
pipeline = TrainingPipeline.from_yaml(
    "recipes/wmt17/smoke.yaml",
    devices=[0, 1],
    parallel_mode="data_parallel",
    overrides={"training": {"model_path": str(output), "valid_steps": 100}},
)
```

Use `parallel_mode="tensor_parallel"` for models that support splitting weights.
Select physical GPUs before starting Python, for example with
`CUDA_VISIBLE_DEVICES=1,3 python train.py`. The two devices then appear as
0 and 1. Distributed jobs use PyTorch spawn, so run an importable script
with the main guard shown above. For multi-host training, start one script
on each host with the appropriate global ranks and rendezvous settings in
its recipe. Omit `devices` to preserve those assignments.

## Progress and results

The optional callback receives one immutable `TrainingProgress` per completed
optimizer step. Validation perplexity is available on text validation steps.
In distributed runs the lowest rank on each host emits events. Its parent calls the callback,
so the callback can close over local state. Keep it short. A callback exception
propagates to the caller and stops local workers. An event does not guarantee
that a checkpoint has been published yet.

A successful call returns a `TrainingResult` with `step`, `model_path`,
`checkpoint`, `stopped_early` and `world_size`. Paths are `pathlib.Path` objects.
The checkpoint is `None` if no resumable checkpoint was saved, including
when `training.keep_checkpoint` is zero.
