# Checkpoint conversion and generation smoke test

Run this opt-in check for one Hugging Face text-generation checkpoint from a
source checkout with Eole installed. It resolves the requested revision to a
commit SHA, downloads that snapshot, converts it to Eole, and checks for a
nonempty continuation from a short prediction.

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
CPU defaults to FP32 and CUDA to BF16. Use `--dtype` to override the precision.

## Read the result

- `report.json` records the checkpoint revision, Eole version and source commit
  when available, device, dtype, attention backend, and each stage's status
  and duration.
- `convert.log`, `generate.log`, and `prediction.txt` provide the evidence for
  conversion and generation. The converted model is under `checkpoint/`.
- Add `--mmlu` to run a separate, longer evaluation after generation. Its stage
  records the path to the MMLU result. See the [MMLU recipe](../mmlu/README.md)
  for the evaluation method.

The runner exits nonzero if a requested stage fails and preserves the report
and logs. This is an execution smoke test. Use the separate MMLU stage for
benchmark results, and tensor comparison tools for numerical parity.
