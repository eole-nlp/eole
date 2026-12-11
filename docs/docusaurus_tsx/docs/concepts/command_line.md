---
sidebar_position: 2
description: Recap of command line utilities and how to call them.
---

# Command Line

`eole` is the single command line utility used to run various tools. These tools are categorized into several groups:

## Categories of Tools

### Main Entrypoints
- **`build_vocab`**
- **`train`**
- **`predict`**
- **`serve`**

### Model Conversion Tools
- **`convert`**
  - Subcommands: `HF`, `GGUF`, `T5`, `COMET`, `MetricX`, and `onmt_config` for OpenNMT-py YAML migration.

### Model Management Tools
- **`model`**
  - Subcommands: `lora`, `extract_embeddings`, and `average`. The CLI also lists `release`, which is currently unimplemented.

### Miscellaneous Tools
- **`tools`**
  - Subcommands: `LM_scoring`, `oracle_comet`, `run_mmlu`, `spm_to_vocab`, `mbr_bleu`, `embeddings_to_torch`, `oracle_bleu`, `eval_hellaswag`, and `load_test`

## Usage

The main entrypoints are typically used with a `yaml` configuration file. Top-level run parameters can be overridden with CLI flags; edit nested YAML fields directly. Dotted overrides are not supported.

Each flag keeps the type of its config field, so `--beam_size 3` reaches the config
as an integer and a malformed value fails at parse time. Boolean fields also accept
a `--no-` form, which is how a value set to `true` in YAML is turned off from the
command line:

```sh
eole predict -c predict.yaml --no-stepwise_penalty -beam_size 3
```

A flag given explicitly always wins over the YAML file, including when its value
equals the config default.

Use `eole predict -c predict.yaml --check-config` or
`eole serve -c serve.yaml --check-config` to validate local paths and runtime requirements before loading weights.

### Examples

```sh
eole build_vocab -c your_config.yaml
eole train -c your_config.yaml
eole predict -c your_config.yaml
```

## Additional Tools

All other tools have specific arguments that can be inspected via the command helpstring `-h`.

### Example

```sh
eole convert HF -h
eole model lora -h
eole serve -h
```

## Native EOLE COMET Scoring

EOLE supports native scoring with pre-converted [Unbabel COMET](https://github.com/Unbabel/COMET)
metrics through `EOLE-COMET`, `EOLE-COMET-KIWI`, and `EOLE-XCOMET`. These hosted
EOLE models can be used directly for validation scoring or with
`eole predict --with_score`. See the
[EOLE-COMET Hugging Face collection](https://huggingface.co/collections/eole-nlp/eole-comet)
for all published COMET-family EOLE conversions.

```sh
eole predict \
  --model_path eole-nlp/wmt22-comet-da-eole-fp16 \
  --src /path/to/src.txt \
  --tgt /path/to/mt.txt \
  --ref /path/to/ref.txt \
  --output /path/to/scores.txt \
  --with_score
```

Use the hosted defaults in your training config with:

- `valid_metrics: ["EOLE-COMET"]`, `valid_metrics: ["EOLE-COMET-KIWI"]`, or `valid_metrics: ["EOLE-XCOMET"]`

Set `comet_model` only when you want to override the default hosted EOLE model.
Validation metrics configured with `valid_metrics` use `comet_compute_dtype` and
default to fp16. Direct `eole predict` scoring uses the regular inference dtype
knob; pass `--compute_dtype fp32` if you need fp32 CLI scoring.

Raw Unbabel COMET repos still need conversion before EOLE can load them:

```sh
eole convert COMET --model Unbabel/wmt22-comet-da --output /path/to/converted/wmt22-comet-da
eole convert COMET --model Unbabel/wmt22-cometkiwi-da --output /path/to/converted/wmt22-cometkiwi-da
eole convert COMET --model Unbabel/XCOMET-XL --token "$HF_TOKEN" --output /path/to/converted/XCOMET-XL
```

For a current translation quality estimation workflow, see [native XCOMET-XXL and COMET-KIWI](../../../../recipes/scoring/comet26/README.md#score-translations-with-native-eole).
The [COMET conversion recipe](../../../../recipes/scoring/comet_native/README.md) covers more checkpoints and parity checks.

## Native EOLE MetricX Scoring

EOLE supports native scoring with pre-converted [Google MetricX](https://github.com/google-research/metricx)
models through `EOLE-METRICX` and `EOLE-METRICX-QE`. Both scorers default to the
hosted fp32 EOLE model `eole-nlp/metricx-24-hybrid-large-v2p6-eole`. See the
[EOLE-MetricX Hugging Face collection](https://huggingface.co/collections/eole-nlp/eole-metricx)
for all published MetricX EOLE conversions.

```sh
eole predict \
  --model_path eole-nlp/metricx-24-hybrid-large-v2p6-eole \
  --src /path/to/src.txt \
  --tgt /path/to/mt.txt \
  --ref /path/to/ref.txt \
  --output /path/to/metricx-scores.txt \
  --with_score \
  --compute_dtype fp32
```

Omit `--ref` to score in QE mode. MetricX scores are lower-is-better raw error
scores. Validation metrics configured with `valid_metrics` use
`metricx_compute_dtype` and default to fp32 for stability. Direct `eole predict`
scoring uses `--compute_dtype`.

Use the hosted defaults in your training config with:

- `valid_metrics: ["EOLE-METRICX"]` for reference-based scoring
- `valid_metrics: ["EOLE-METRICX-QE"]` for reference-free scoring

Set `metricx_model` only when you want to override the default hosted EOLE model.
Raw Google MetricX repos still need conversion before EOLE can load them:

```sh
eole convert MetricX --model google/metricx-24-hybrid-large-v2p6 --dtype fp32 --output /path/to/converted/metricx-24-hybrid-large-v2p6-eole
```

See the [MetricX recipe](../../../../recipes/scoring/metricx_native/README.md) for
hosted model IDs, conversion options, and MetricX-23/24 input modes.


## Serving and speculative decoding

Use [the server recipe](../../../../recipes/server/README.md) for YAML configuration and
API examples. [Qwen3.8/MTP](../../../../recipes/qwen38/README.md) and
[Claude Code](../../../../recipes/claude-code/README.md) document native drafting,
verification, current parity limitations, and the local client setup.
