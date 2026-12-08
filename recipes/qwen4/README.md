# Qwen4-35B-A3B NVFP4 text inference

Run from the repository root. This recipe benchmarks decode throughput for the
RadixArk Qwen4-35B-A3B checkpoint with packed NVFP4 experts, one sequence, and
no MTP. It converts the model, then measures warm decode over a 500-token
response.

Qwen4 is a different generation from [Qwen3.5](../qwen35/README.md) and
[Qwen3.8](../qwen38/README.md); the checkpoint loads through the
`Qwen4MoeForConditionalGeneration` mapping in `eole/bin/convert/HF_mappings.py`.

## Prepare the checkpoint

Install Eole in a CUDA-enabled environment with the CUDA toolkit and build tools
from the [installation guide](../../README.md#installation), then convert the
RadixArk NVFP4 checkpoint once. It is already stored in compressed-tensors NVFP4
form, so the conversion keeps those tensors rather than quantizing them:

```bash
export EOLE_MODEL_DIR=/path/to/models
export QWEN4_HF=/path/to/Qwen4-35B-A3B-NVFP4
eole convert HF --model_dir "$QWEN4_HF" \
  --output "$EOLE_MODEL_DIR/Qwen4-35B-A3B-NVFP4-eole"
```

The converted directory is what the benchmark loads; `EOLE_MODEL_DIR` must point
at its parent.

## Run the benchmark

```bash
CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0 BENCH_RUNS=4 MAXLEN=500 CTX=8192 \
    MAPPED_NGRAM_HOST_MEMORY=1 NVFP4_PREFILL_MAX_TOKENS=0 \
    python recipes/qwen4/benchmark.py
```

`BENCH_RUNS=4` runs one warmup and three measured requests. Throughput counts
the 499 tokens after the first token of each 500-token response. On a single
loaded RTX 5090 model, five interleaved warm rounds measured median throughput
of **155.0 tok/s** with the cleanup, 155.4 tok/s with the previous immediate
feedback path, and 158.1 tok/s with the previous deferred feedback path. The
comparison swapped the generator and greedy search paths while holding the
model and kernels fixed. All runs produced identical token IDs. A separate
session running the recipe measured 148.7 tok/s with the cleanup.

With a fixed CUDA context, Eole selects extended graph replay, grouped NVFP4
weight-only decode, and the compatible projection fusions on its own. The
benchmark asks for an INT4 vocabulary head (group size 128), batch size 1, beam
size 1, greedy selection, and no MTP.

## Flags

| Setting | Effect |
| --- | --- |
| `MAPPED_NGRAM_HOST_MEMORY=1` | Lets the GPU fetch n-gram rows from 19.07 GiB of pinned host RAM. Without it Eole stages the rows through the CPU. |
| `NVFP4_PREFILL_MAX_TOKENS` | `0` keeps packed prefill off, which is what the numbers above use. `128` tests packed short prefill. |
| `NVFP4_PREFILL_ARITHMETIC` | `w4a16` by default; `w4a4` enables native FP4 activation quantization for packed prefill on Blackwell. |
| `CTX` | Fixed context length of the decode graph. |
| `MAXLEN` | Generated tokens per request. |
