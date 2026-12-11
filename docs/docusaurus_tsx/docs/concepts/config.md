---
sidebar_position: 1
description: How Eole scopes and validates YAML configuration.
---

# Configuration

Eole validates each run with Pydantic. Use `eole train -c train.yaml`,
`eole predict -c predict.yaml`, or `eole serve -c serve.yaml` according to
the kind of configuration you have.

| Scope | Where settings go |
| --- | --- |
| Training data and vocabulary | Top-level `data`, `src_vocab`, and related fields |
| Model architecture | `model` in a training file, usually supplied by the checkpoint when fine-tuning |
| Training loop | `training`, including `compute_dtype`, `gpu_ranks`, and the optimizer |
| Transforms | `transforms` selects the default pipeline, and `transforms_configs` configures it |
| Prediction | Top-level `model_path`, `src`, device, and decoding settings in a prediction file |
| Server | `models` with an ID, a checkpoint path, and optional per-model `config` |

For a complete training example, follow the
[CPU translation tutorial](../../../../recipes/wmt17/README.md#run-the-small-example-on-cpu).
For prediction and serving, start with the
[direct Hugging Face recipe](../../../../recipes/hf/README.md) or
[chat server recipe](../../../../recipes/server/README.md).

## Overrides and local checks

CLI flags override top-level YAML fields, even when the value equals the
default. Edit nested settings in YAML. Checkpoint defaults fill compatible
fields you have not set. Paths can reference environment variables such as
`${EOLE_MODEL_DIR}`.

Run `eole predict -c predict.yaml --check-config` or
`eole serve -c serve.yaml --check-config` to validate the local configuration
before loading weights. See the [run configuration reference](../reference/Config/run.md)
for fields and the [command line guide](command_line.md) for examples.
