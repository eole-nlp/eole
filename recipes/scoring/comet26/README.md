# COMET-26 adaptation

Adapt a native Eole COMET score head on WMT23–26 human translation
judgments. XCOMET accepts optional references. Kiwi uses the source and
hypothesis. The [published checkpoints](https://huggingface.co/collections/eole-nlp/eole-comet)
and [release results](RESULTS.md) cover five Unbabel starting models.

## Score translations with native Eole

Use [XCOMET-XXL WMT26](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16)
directly from its Eole-format Hugging Face repository. Provide a source
sentence and its machine translation on corresponding lines in the input files.
This example runs in FP16 on GPU 0 with one input segment per batch.

```bash
eole predict \
  --model_path eole-nlp/xcomet26-xxl-eole-fp16 \
  --gpu_ranks 0 --compute_dtype fp16 --self_attn_backend pytorch \
  --batch_type sents --batch_size 1 \
  --src source.txt --tgt translation.txt --output scores.txt --with_score
```

Add `--ref reference.txt` to score with human references. The command writes
one scalar score per line. Higher scores indicate better predicted translation
quality. Compare scores using the same checkpoint and reference mode.

The FP16 weight file is about 21.4 GB on disk. Allow additional GPU memory for
inference, which depends on the segment lengths and batching. For a smaller
reference-free scorer, use
[COMET-KIWI WMT26](https://huggingface.co/eole-nlp/wmt26-cometkiwi-eole-fp16)
with the same inputs and omit `--ref`. See the [release results](RESULTS.md)
for held-out quality evaluation and native score agreement checks.

## Prepare judgments

Use the extracted [MT Metrics Eval archive](https://github.com/google-research/mt-metrics-eval)
and [WMT26 human annotations](https://github.com/wmt-conference/wmt26-general-mt/releases/tag/humeval).
The recipe used the WMT26 filtering code at revision
`63aa5d24311a7e7e3e8173528f3771c7e8b4be78`.

```bash
export COMET_DATA=/path/to/comet26/prepared
python prepare_data.py \
  --archive /path/to/mt-metrics-eval-v2 \
  --wmt26-repo /path/to/wmt26-general-mt \
  --annotations /path/to/wmt26-annotations.json \
  --output "$COMET_DATA"
```

Preparation retains WMT23–24 replay, uses WMT25 for validation, and holds
out complete WMT26 news documents and a software block. It excludes
matching source text from training. WMT26 cESA ratings are normalized
per annotator and direction before averaging. Preference training uses
unclipped values. The scalar term uses a bounded transformation based on
unanimous endpoint judgments. Reference-mode rows use independently
authored or human-post-edited references.

## Convert the original model and train

Install SciPy for the ranking metrics used during training and evaluation.

```bash
python -m pip install scipy
```

```bash
export COMET_BASE=/path/to/native-base
export COMET_OUT=/path/to/training-output
export COMET_BATCH=24
eole convert COMET --model Unbabel/XCOMET-XL --dtype fp16 --output "$COMET_BASE"
CUDA_VISIBLE_DEVICES=0 eole train -c finetune.yaml
```

For offline conversion, pass the local checkpoint directory as
`--model` and matching tokenizer/config files as `--encoder_assets`.
Use the same YAML for every size. `COMET_BATCH` controls native feature
extraction. The release used 48 for Kiwi-22, 24 for the XL models, and
16 for the XXL models.

`training.comet_data` selects the COMET scoring objective in the regular
`eole train` workflow. Eole loads the checkpoint vocabulary and SentencePiece
transform, packs the native scorer inputs, and caches the frozen encoder
features in `$COMET_OUT/features`. Start with a new output directory when
moving from the earlier standalone trainer or changing the checkpoint or input.
`training.batch_size` is the number of preference pairs sampled from each
pair pool per scoring mode. Each batch also includes scalar examples.

Eole runs the training loop, optimizer, gradient accumulation, and validation.
The COMET objective combines same-source and cross-source ranking with per-view
scalar regression. XCOMET retains its original span head and inference blend.
Validation runs at updates 30, 60, 120, 240, 480, and the final configured update
when reached. The scorer exporter uses WMT25 preference agreement and Spearman
to select a head, evaluates the WMT26 news and software holdouts and the
human-translation anchors, and checks the exported scores against the cached
ones. The native FP16 scorer is written to `$COMET_OUT/selected` and the
comparison to `$COMET_OUT/evaluation.json`.

Reproducing the benchmark requires the release input versions and is
subject to GPU numerical differences. See the [benchmark manifest](benchmark-manifest.json)
for row counts and input hashes. Use [native Eole scoring](../comet_native/README.md)
to run the exported checkpoint.

## Reproduce the extended evaluation

Run [evaluate.py](evaluate.py) from this directory with Eole installed.
Scoring uses local model directories. Reporting uses NumPy, pandas and SciPy
on CPU and can be repeated without loading any weights.

### Save predictions

Use the prepared data and converted base above. The adapted directory can be
the training output or a downloaded [COMET26 release](https://huggingface.co/collections/eole-nlp/eole-comet).
Pair each adapted model with the **exact original checkpoint** used to train it.
The script loads the adapted model once and evaluates the original estimator
from the base safetensors file on the same frozen features.

```bash
python -m pip install pandas scipy
export RUN=/path/to/new-evaluation
export WMT22=/path/to/mt-metrics-eval-v2/wmt22
python evaluate.py score --name xcomet26-xl \
  --base "$COMET_BASE" --adapted "$COMET_OUT/selected" \
  --data "$COMET_DATA" --wmt22 "$WMT22" --splits news software paper \
  --output "$RUN/predictions"
```

The optional `paper` split reads WMT22 MQM news from the
[archive](https://data.statmt.org/wmt26/mt-metrics-eval-v2.tgz). Omit
`--wmt22` and `--splits` for WMT26 only. Repeat the command with the
corresponding base and adapted directories for each model. The reported
FP16 runs used these names and batch sizes.

| --name | --batch-size | Modes |
|---|---:|---|
| wmt26-cometkiwi | 24 | QE |
| wmt26-cometkiwi-xl | 16 | QE |
| wmt26-cometkiwi-xxl | 4 | QE |
| xcomet26-xl | 16 | QE and reference |
| xcomet26-xxl | 16 | QE and reference |

For the FP32 baseline use the local [MetricX conversion](https://huggingface.co/eole-nlp/metricx-24-hybrid-large-v2p6-eole/tree/64f0e8e48ff3bc9b00220b353652c226ae363b42).
Both modes are scored. Raw errors are negated so higher scores always win.

```bash
python evaluate.py score --metricx /path/to/metricx-24-hybrid-large-v2p6-eole \
  --data "$COMET_DATA" --batch-size 16 --output "$RUN/predictions"
```

Predictions use `MODEL.SPLIT.MODE.jsonl`. Repeating a run replaces its
matching files. Keep this directory outside the repository as it contains
translation text and human ratings. Use a fresh directory for different
data versions. The default device is `cuda:0`.

### Generate tables

```bash
python evaluate.py report "$RUN"/predictions/*.jsonl --output "$RUN/tables"
```

The command aggregates all supplied runs and writes the applicable
[extended results](RESULTS.md#extended-evaluation) CSVs. It uses seed 26
per run and 1,000 paired source bootstrap draws for segment metrics and
2,000 for winner scores. Use `--draws 0` for point estimates only.
Constant scores produce undefined correlations. The macro average retains
undefined values instead of dropping directions.

- `results.csv`, `winners.csv` and `diagnostics.csv` contain COMET metrics,
  selections and reference-mode XCOMET Pearson diagnostics.
- `metricx-qe.csv` and `metricx-ref.csv` contain MetricX results.
- `paper.csv` compares the original XCOMET and span scores with Table 1
  when the named XCOMET runs include WMT22 references.
- Add `--wmt22 "$WMT22"` to **report** for `controls.csv` from archived scores.
  Add `--releases /path/to/models` for `holdouts.csv` when each supplied
  COMET model has `/path/to/models/MODEL-eole-fp16/evaluation.json`.
- The WMT19 upstream speed and parity measurements use the separate
  [scoring benchmark](../../../benchmarks/scoring/README.md).
