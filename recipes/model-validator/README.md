# Checkpoint smoke tests

Run this opt-in check from a source checkout with Eole installed. It resolves
the requested Hugging Face revision to a commit SHA and downloads that
snapshot. The default task converts a text-generation model and checks for a
nonempty continuation. The scoring task checks an existing native Eole COMET
checkpoint against two bundled translation pairs.

## Try a verified checkpoint

From the repository root, with a CUDA-enabled Eole environment:

```bash
bash recipes/model-validator/run.sh Qwen/Qwen3.5-0.8B \
  --revision 2fc06364715b967f1860aea9cf38778875588b17 \
  --device cuda:0 \
  --prompt-file recipes/hf/prompts.txt \
  --output-dir runs/qwen35-08b-smoke
```

This revision converted and generated on an RTX 5090 using Eole source
`83452adb`, PyTorch 2.15.0 with CUDA 13.2, BF16 and PyTorch attention. The
run used the optional FLA kernels for gated-delta layers. It checked the
conversion and generation path for the selected checkpoint.

Use a new output directory for each run. Allow disk space for both the Hub
cache and the converted checkpoint. For gated checkpoints, authenticate with
`hf auth login` or set `HF_TOKEN` in the environment. If you omit
`--revision`, the runner resolves the current `main` to a SHA and records it.
CPU defaults to FP32. On CUDA, generation defaults to BF16 and scoring to
FP16. Use `--dtype` to override the precision.

## Score two translations with native COMET

Use the pinned WMT26 COMET-KIWI checkpoint to check reference-free translation
quality estimation. The runner loads the Eole-format snapshot directly and
scores the two English–German pairs from the bundled WMT17 fixtures.

```bash
bash recipes/model-validator/run.sh eole-nlp/wmt26-cometkiwi-eole-fp16 \
  --task score \
  --revision 83da8ac8b3898bad89d833b5192ed653b0f1e12b \
  --device cuda:0 \
  --output-dir runs/comet-kiwi-smoke
```

This revision produced two finite segment scores on an RTX 5090 using FP16,
PyTorch 2.15.0 with CUDA 13.2, and the PyTorch attention backend. A repeat
with batch size one reserved a peak of 1.10 GiB through PyTorch's CUDA
allocator. The score stage checks the number and validity of the scores. For
custom inputs and optional references with XCOMET, see the
[native scoring recipe](../scoring/comet26/README.md#score-translations-with-native-eole).

## Read the result

- `report.json` records the checkpoint revision, Eole version and source commit
  when available, device, dtype, attention backend, and each stage's status
  and duration.
- `convert.log`, `generate.log`, and `prediction.txt` provide the evidence for
  conversion and generation. The converted model is under `checkpoint/`.
- `score.log` and `scores.txt` provide the scoring evidence. The score stage
  records the number of input pairs.
- Add `--mmlu` to run a separate, longer evaluation after generation. Its stage
  records the path to the MMLU result. See the [MMLU recipe](../mmlu/README.md)
  for the evaluation method.

The runner exits nonzero if a requested stage fails and preserves the report
and logs. This is an execution smoke test. Use the separate MMLU stage for
benchmark results, and tensor comparison tools for numerical parity.
