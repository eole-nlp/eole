# Translation benchmarks

Measure warm, closed-batch, greedy text generation. Start in the repository
root with [TranslateGemma](../../recipes/translategemma/README.md) converted
and checked. Use the same original HF snapshot for all runs. The benchmark
records per-file hashes, plus the config revision when available from HF local
download metadata. The operator must check that converted weights came from
the same snapshot.

## Freeze the input

```bash
export TG="$HOME/models/tg4"
export OUT="$PWD/runs/tg4"
mkdir -p "$OUT"
python -m benchmarks.translation.prepare --dataset wmt19 --source en --target de \
  --output "$OUT/data.json"
```

For a quick check add `--limit 16` to prepare. Label subset results explicitly.
For local parallel data such as FLORES devtest, pass a dataset label and
`--files source.txt reference.txt`. Use one aligned, nonempty UTF-8 sentence per
line and the language codes expected by the translation template. Keep the
dataset and output text private when required by their licenses.

## Run the Eole and Transformers reference profile

Install `nvidia-ml-py` in the benchmark environment. Expose one idle GPU at a
time. Run the full WMT19 benchmark at batch sizes 8, 16, and 32. For the
16-sentence smoke test, use `batches=(8)` and a separate output directory.
Use new output paths for every configuration.

```bash
export CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=0
common=(--data "$OUT/data.json" --snapshot "$TG/hf" --limit 256 --warmups 5 --repeats 3)
batches=(8 16 32)
for batch in "${batches[@]}"; do
  run_dir="$OUT/batch-$batch"
  mkdir -p "$run_dir"
  python -m benchmarks.translation.run "${common[@]}" --batch-size "$batch" \
    --engine eole --weights "$TG/eole" --output "$run_dir/eole.json"
  python -m benchmarks.translation.run "${common[@]}" --batch-size "$batch" \
    --engine transformers --output "$run_dir/hf.json"
  python -m benchmarks.translation.report "$run_dir/eole.json" "$run_dir/hf.json"
done
```

Use `--device cpu` on both runs for FP32 execution (converted BF16 weights
retain their original rounding). GPU runs request BF16. Each invocation loads
one engine. Both engines load a multimodal checkpoint and run text-only inputs.
The unused vision weights can affect memory measurements. A report contains the actual translations and raw timings.

## Interpreting a report

- Each measured batch starts with the same ordered prompt IDs on the host
  and ends with generated IDs back on the host. Timing includes adapter work,
  padding, transfers and synchronization. It excludes template rendering,
  source tokenization, detokenization, scoring, model initialization and
  warmup. The last batch can be smaller. No requests overlap.
- The model receives at most 4096 tokens including the output budget. Reject
  overlong examples instead of silently truncating. The default generation cap
  is 256 tokens. Target counts exclude the prompt and stop token. Check
  empty outputs, cap hits and actual translations before interpreting speed.
- Rates use total work divided by summed batch times in each repeat. The
  table shows median rates and nearest-rank p50 and p95 across all measured
  batches. Few samples give unreliable percentiles. JSON also includes source
  Unicode characters per second, initialization time and warmup durations.
- NVML samples total device memory every 20 ms during warmup and measurement.
  Brief peaks may be missed. Other processes contribute to the total.
- BLEU defaults to 13a, zh for Chinese and char for Japanese and Korean.
  Override with `--tokenize`. Compare identical SacreBLEU signatures. chrF
  uses the package defaults. The renderer rejects mismatched profiles and
  non-repeatable token sequences within a run. Inspect raw JSON for differences
  between engines. Similar BLEU alone does not establish token parity.

## Compare Eole, Transformers, CTranslate2 and vLLM

Use the original pinned snapshot from the recipe. Convert CTranslate2
independently from that same directory with CTranslate2 4.9.2 or newer.
Its Gemma 3 generator keeps the text model. The translation workloads use
text inputs only, and the engines can differ in resident vision weights.

```bash
ct2-transformers-converter --model "$TG/hf" --output_dir "$TG/ct2" --quantization bfloat16
export DATA="$OUT/data.json"
CUDA_VISIBLE_DEVICES=0 EOLE_CONTEXT_LENGTH=512 BATCH_SIZES="8 16" \
  RESULTS="$OUT/gpu0" bash benchmarks/translation/compare.sh
```

Check GPU names and indices with `nvidia-smi -L`. To test another device,
change the visible index and use a new results directory. Each invocation runs
one GPU sequentially, with one Python process per engine and batch size.
The default sweep uses batch sizes 8, 16, and 32, five warmup batches, three
repeats and 256 new tokens. It preserves completed JSON files if a later
profile fails. For a smaller smoke run on the frozen input use

```bash
CUDA_VISIBLE_DEVICES=0 RESULTS="$OUT/smoke" BATCH_SIZES=8 WARMUPS=1 REPEATS=1 \
  bash benchmarks/translation/compare.sh
```

Use a small dataset prepared with `--limit 16` for that run. Each requested
batch must fit within the dataset. `MAX_TOKENS` overrides the output cap.
For CPU checks, set `DEVICE=cpu`, omit vLLM and convert the CT2 checkpoint
with `--quantization float32` into a separate directory tree.

The script accepts `EOLE_PYTHON`, `HF_PYTHON`, `CT2_PYTHON` and `VLLM_PYTHON`
as paths to separate Python interpreters. Each defaults to `python`. Install
PyTorch, Transformers with the TranslateGemma tokenizer, the same SacreBLEU
version and nvidia-ml-py in each GPU environment alongside the selected
engine. Use a vLLM build with `language_model_only` support. Keep the vLLM
environment separate when its PyTorch pin conflicts with Eole.

CTranslate2 converts input IDs to token strings inside the timed adapter.
vLLM uses offline generation on prompt IDs, disables detokenization and
prefix caching and reserves 85% of device memory for its runtime including
the KV cache. This reservation affects the memory column. The GPU sweep defaults to Eole compile mode 0, FlashAttention KV cache, and
fused K/V/Q and MLP gate/up projections. Use `EOLE_PROFILE=eager EOLE_CONTEXT_LENGTH=4096` to reproduce the original
eager reference profile. CPU runs select the eager profile automatically.
`EOLE_CONTEXT_LENGTH` defaults to 4096. The WMT19 command above uses 512
because the longest observed prompt uses 169 tokens and the generation cap is
256. The runner rejects a prompt if its length plus the generation cap exceeds
the selected context. Peak memory includes resident weights and runtime allocations.

### RTX 5090 validation

The four engines completed the 16-sentence batch-8 smoke test. These results
use all 1,997 WMT19 English–German segments, five warmup batches, three
measured passes and BF16 greedy decoding with a 256-token cap. Eole mode 0
uses FlashAttention 2.8.3, fused projections and a static 512-token context.
Instrumentation observed 45,524 decoder CUDA graph replays at batch 8 and
25,864 at batch 16, with zero failed capture signatures.

The eager Eole and Transformers baselines reuse the matching #609 profiles.
CTranslate2 4.9.2 used Transformers 5.25.1. vLLM 0.34.0 used Transformers
5.22.2, its default compilation and CUDA graphs, and
`gpu_memory_utilization=0.85`. The two environments reported PyTorch
2.15.0+cu132. Peak VRAM is sampled whole-device usage.

| Batch | Engine | Sent/s | Target tok/s | p50 ms | p95 ms | Peak MiB | BLEU | chrF | Cap / empty |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | Eole mode 0 | 15.50 | 558.91 | 496.9 | 717.2 | 12,889 | 28.05 | 59.31 | 0 / 0 |
| 8 | Eole eager | 7.14 | 257.74 | 1076.5 | 1567.3 | 9,884 | 27.96 | 59.28 | 0 / 0 |
| 8 | Transformers | 3.87 | 139.51 | 1991.5 | 2966.9 | 9,878 | 27.97 | 59.26 | 0 / 0 |
| 8 | CTranslate2 | 10.57 | 380.38 | 734.8 | 1087.7 | 10,038 | 28.10 | 59.35 | 0 / 0 |
| 8 | vLLM | 17.77 | 640.29 | 436.4 | 625.0 | 30,801 | 28.08 | 59.29 | 0 / 0 |
| 16 | Eole mode 0 | 25.27 | 911.66 | 618.0 | 849.1 | 13,031 | 28.02 | 59.28 | 0 / 0 |
| 16 | Eole eager | 12.23 | 441.56 | 1278.1 | 1778.7 | 10,242 | 27.96 | 59.26 | 0 / 0 |
| 16 | Transformers | 6.72 | 242.21 | 2313.2 | 3199.6 | 10,732 | 27.95 | 59.27 | 0 / 0 |
| 16 | CTranslate2 | 17.16 | 617.68 | 919.0 | 1222.8 | 10,358 | 28.07 | 59.29 | 0 / 0 |
| 16 | vLLM | 29.82 | 1074.76 | 523.7 | 695.9 | 30,852 | 28.03 | 59.25 | 0 / 0 |

All runs completed with zero empty or capped translations. The first
partial Eole batch of each run triggered a separate compilation. The raw
batch timings retain that cost and the table shows median throughput across
the three passes.

The batch-16 vLLM result uses `VLLM_ENABLE_V1_MULTIPROCESSING=0`. It
produced one continuation hash across three full-corpus passes. Default
vLLM ran at 29.77 sentences/s with 31,381 MiB peak VRAM, and one decoded
sentence varied across repeats. [vLLM reproducibility guidance](https://docs.vllm.ai/en/stable/usage/reproducibility/)
