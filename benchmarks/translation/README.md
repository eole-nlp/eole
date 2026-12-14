# Translation benchmarks

Measure warm, closed-batch, greedy text generation. Start in the repository
root with [TranslateGemma](../../recipes/translategemma/README.md) converted
and checked. Use the same original HF snapshot for all runs. The benchmark
records per-file hashes, plus the config revision when available from HF local
download metadata. The operator must check that converted weights came from
the same snapshot. No result for the gated 4B model is included here.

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

## Run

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
