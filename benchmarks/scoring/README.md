# Neural scoring parity and throughput

Run from the repository root. Use two environments so upstream dependencies
can be pinned independently. Install Eole in the native environment. In the
upstream environment install PyTorch and either `unbabel-comet` or Google's
[MetricX](https://github.com/google-research/metricx) requirements with its
checkout on PYTHONPATH. Record both checkout commits alongside results.
Use matching weights from the same revision. The checkpoint label identifies
the original weights and revision, while each model path is backend specific.

Use aligned UTF-8 files with one segment per line, in the same order. For
example, point EOLE_MODEL at a converted wmt22-comet-da directory, COMET_CKPT
at its original .ckpt file and UPSTREAM_PYTHON at the other interpreter.

```bash
set -e
for bs in 1 8 32; do
  common=(--metric comet --checkpoint "Unbabel/wmt22-comet-da@$REVISION"
          --src src.txt --mt mt.txt --ref ref.txt --device cuda --dtype fp32
          --batch-size "$bs" --repeats 3)
  python benchmarks/scoring/run.py "${common[@]}" --engine native \
    --model "$EOLE_MODEL" --output "native-$bs.json"
  "$UPSTREAM_PYTHON" benchmarks/scoring/run.py "${common[@]}" --engine upstream \
    --model "$COMET_CKPT" --output "upstream-$bs.json"
  python benchmarks/scoring/report.py "native-$bs.json" "upstream-$bs.json" > "comparison-$bs.json"
done
```

| Metric | Upstream model | Reference |
| --- | --- | --- |
| comet | COMET regression .ckpt | required |
| kiwi | COMETKiwi .ckpt | omit |
| xcomet | XCOMET .ckpt | required |
| metricx | google/metricx-24-hybrid-large-v2p6 | required |
| metricx-qe | same MetricX-24 hybrid model | omit |

For MetricX-24 use the matching mT5 tokenizer and input limit (defaults
`--tokenizer google/mt5-large --max-length 1536` for upstream, native uses
converted assets). For XCOMET the comparison covers segment scores only.
Use CPU fp32 for smoke tests. Repeat with fp16 or bf16 where supported.
Converted low-precision weights retain rounding error even at fp32.

Each process warms up on one batch, then measures full passes in file order
including tokenization and score transfer, excluding model loading and file I/O.
Throughput uses median elapsed time. CUDA peak allocated bytes include model
weights and exclude non-PyTorch allocations. OOM fails the run to preserve batch
size. Compare like hardware and settings for speed. Inspect the final pass's
absolute errors and corpus means alongside Pearson and tie-aware Spearman
(null for constant scores). Correlation alone cannot establish parity.
