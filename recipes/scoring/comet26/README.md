# COMET-26 adaptation

Adapt a native Eole COMET score head on WMT23–26 human translation
judgments. XCOMET accepts optional references. Kiwi uses the source and
hypothesis. The [published checkpoints](https://huggingface.co/collections/eole-nlp/eole-comet)
and [release results](RESULTS.md) cover five Unbabel starting models.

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

The YAML opts into native frozen-encoder head training with
`training.comet_data`. The joint objective combines same-source and
cross-source ranking with per-view scalar regression. XCOMET retains
its original span head and inference blend. The trainer selects on
WMT25 preference agreement and Spearman, evaluates both WMT26
holdouts and human-written score anchors, and verifies the native
export. It writes the model to `$COMET_OUT/selected` and the comparison
to `$COMET_OUT/evaluation.json`.

Reproducing the benchmark requires the release input versions and is
subject to GPU numerical differences. See the [benchmark manifest](benchmark-manifest.json)
for row counts and input hashes. Use [native Eole scoring](../comet_native/README.md)
to run the exported checkpoint.
