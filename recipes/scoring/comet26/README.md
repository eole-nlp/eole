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
