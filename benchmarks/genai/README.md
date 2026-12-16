# Gemma 3 1B IT generation benchmark

On one RTX 5090, Eole reached **398.3 output tokens/s at batch 1**
and **1,239.3 tokens/s at batch 4**. That is 28.1% and 10.3% ahead
of CTranslate2 on these prompts. vLLM had the highest measured rate at
both batch sizes. At batch 1 its lead over Eole was only 1.8%.

## GPU · 500-word essays

The default GPU workload asks for “Generate a 500-word text about …”
on four topics, in order — George Orwell, the history of the printing
press, Elon Musk and what lies beyond the Milky Way. During a pilot the
meaning-of-life question produced long runs of whitespace, so we replaced
it before timing the final workload. Each request can generate up to
**1,536 new tokens**, with the same stops on all engines. The word count
is an instruction to the model. The actual work is measured in tokens.

NVIDIA GeForce RTX 5090, BF16, December 16, 2026. Tokens/pass is the total
over all four prompts in the first measured pass. Median latency covers
one request at batch 1 and all four requests at batch 4.

| Engine | Batch 1 tok/s | Batch 4 tok/s | Tokens/pass B1 | Tokens/pass B4 | Median B1 ms | Median B4 ms |
|:--|--:|--:|--:|--:|--:|--:|
| Transformers | 38.65 | 136.15 | 3,320 | 3,355 | 21,643.6 | 24,641.3 |
| CTranslate2 | 310.94 | 1,123.66 | 3,288 | 3,150 | 2,672.3 | 2,803.3 |
| Eole | 398.32 | 1,239.30 | 2,888 | 3,037 | 1,772.3 | 2,450.6 |
| vLLM | 405.33 | 1,382.89 | 3,205 | 3,226 | 1,974.4 | 2,332.8 |

All 96 measured responses stopped before the cap. The 32 first-pass
responses ranged from 526 to 716 whitespace-separated words including
headings and follow-up questions. The engines received identical prompt
IDs. Each profile repeated its outputs exactly over three passes, but
none of the other engines matched a full HF essay token for token.
For example, Eole generated fewer tokens than vLLM at batch 1, so it
finished the median request sooner despite a slightly lower token rate.

### Why the short benchmark differs

With the original prompts and a 64-token cap, Eole measured 330.71
tokens/s at batch 1. A separate timing probe on that workload measured
about 17 ms for the first step, 167 ms for the next 63 tokens and 7 ms
for other work per request. At longer lengths, each response spreads
the first-step cost over more tokens. On the original prompts with a
2,048-token cap and a 4,096-token context, Eole reached 387.15 tokens/s
including prefill.

The [January log](results.md) reported 380.6 tokens/s using a different
timer that subtracted the first step. Replaying the old script on this
checkout with that timer gave 331.5 tokens/s with the default context and
401.7 with `context_length=4096`. These runs generated different token
totals (2,831 and 2,815). They show sensitivity to cache configuration
and do not establish a version-to-version regression.

## CPU · batch 1, FP32

On a Ryzen 9 5900X, **Eole with `cpu_backend=onednn` reached 8.27
tokens/s on the rerun**, 29.7% above the original native PyTorch
baseline. The first oneDNN run was 23.7% faster than that same baseline.
All runs used identical weights and prompt IDs and returned identical
token IDs on every timed request. The integrated backend enabled direct
oneDNN SGEMM on 183 linear projections.

| Eole CPU backend | Output tok/s | Median request | Slowest request |
|:--|--:|--:|--:|
| `native` | 6.38 | 10.04 s | 10.46 s |
| `onednn` first run | 7.89 | 8.04 s | 8.34 s |
| `onednn` rerun | 8.27 | 7.71 s | 7.89 s |

The rerun measured 8.18, 8.32 and 8.27 tokens/s over three passes.
Other processes used about two logical cores on average during sampling.
We did not measure background load during the first run, so the cause
of the difference is uncertain. Percentage changes use unrounded rates.

For comparison, the earlier experiments used benchmark-only projection
overrides. Use the integrated results above when estimating prediction
performance.

| Earlier CPU experiment | Output tok/s | Median request |
|:--|--:|--:|
| CT2 4.9.2, default oneDNN | 9.72 | 6.55 s |
| Eole, native PyTorch | 6.47 | 9.89 s |
| Eole, PyTorch prepacked linear | 8.08 | 7.92 s |
| Eole, direct oneDNN SGEMM | 8.41 | 7.61 s |

These are separate runs of the **short** workload with identical prompts,
weights, 12 OpenMP threads and CUDA hidden. The original four prompts
ask for 200 words about Orwell, the meaning of life, who Elon Musk is
and what lies beyond the Milky Way. Every request reached 64 new tokens.
Using fixed lengths isolates the CPU projection changes. No CPU results in
this table use the GPU essay workload.

### Where CPU time goes

In a 16-token Eole profile, `aten::mm` accounted for 90.9% of self CPU
operator time. MKL verbose output confirmed FP32 SGEMM calls. The
262,144 × 1,152 vocabulary projection alone took about 42 ms in a
separate trace. CT2 reported AVX2, oneDNN SGEMM and no MKL by default.
In an earlier 16-token A/B check, forcing `CT2_USE_MKL=1` reduced CT2
from 9.36 to 7.07 tokens/s. That change also enabled CT2's MKL packing
path, so it does not isolate the math library alone.

The following screen uses the original Orwell prompt and **16 new
tokens** at batch 1. All nine cases returned identical token IDs across
three timed requests. Compare rates within this table.

| Variant in cpu.py | Change | Output tok/s |
|:--|:--|--:|
| `ct2` | CTranslate2 reference | 9.28 |
| `native` | Unmodified Eole | 6.15 |
| `fused` | Eole KVQ and gate/up fusion only | 6.11 |
| `head` | Direct oneDNN SGEMM for the vocabulary head only | 6.75 |
| `decoder` | Direct oneDNN SGEMM for the 182 decoder projections only | 7.44 |
| `mkldnn` | PyTorch MKLDNN linear, all projections | 7.64 |
| `packed` | PyTorch oneDNN linear with weights reordered once | 7.88 |
| `sgemm` | Direct oneDNN SGEMM for all 183 projections | 8.40 |
| `fused_sgemm` | Fusion and direct oneDNN SGEMM, 105 projections | 8.29 |

The decoder-only change improved throughput more than replacing just
the vocabulary projection. Changing both gave the best result. Fusion
alone was within run-to-run variation. The packed experiment keeps extra copies of
the weights. The opt-in Eole backend uses direct SGEMM and keeps the
original weight for both embedding lookup and vocabulary projection.

### Use oneDNN in Eole

The default `cpu_backend: native` needs no extra library. For eager FP32
CPU prediction, install a system oneDNN runtime exporting `dnnl_sgemm`.
PyTorch's built-in MKLDNN support alone does not provide this shared
library. If discovery fails, set `EOLE_ONEDNN_LIBRARY` to the absolute path
of a trusted oneDNN library before starting Python. Explicitly requesting
oneDNN without a usable library raises an error at model setup.

```yaml
engine: eole
gpu_ranks: []
compute_dtype: fp32
cpu_backend: onednn
```

The equivalent prediction flags are `--cpu_backend onednn --compute_dtype fp32`.
Only plain FP32 CPU linear layers are eligible. Custom projections, gradient
tracking and autocast retain PyTorch's implementation. Check the startup
log for the number of enabled projections. The benchmark runner below
selects the same backend as prediction, using the converted weights from
the reproduction steps.

```bash
DEVICE=cpu OMP_NUM_THREADS=12 EOLE_CPU_BACKEND=onednn RESULTS="$PWD/gemma-onednn" \
  bash benchmarks/genai/compare.sh
```

## Equal context, different cache layouts

The checkpoint supports 32,768 positions. Every engine gets the same
**4,096-token per-request context budget**, including the prompt. The
runner rejects an over-budget request before loading any engine. Each
uses Gemma's attention pattern, including 512-token local windows.
Allocating identical numbers of bytes is not possible with these APIs.

| Engine | KV cache in the essay run |
|:--|:--|
| Eole | Explicit `context_length=4096`, static shapes and FlashAttention KV cache on GPU. An unspecified context can select the model maximum. |
| Transformers | Static cache with `max_cache_len=4096` and automatic compilation disabled. Local layers can use shorter buffers. |
| CTranslate2 | The standard generator grows its cache as tokens arrive. It has no fixed capacity option. We enforce the same prompt and output budgets on the host. |
| vLLM | `max_model_len=4096` per request, paged allocation from a shared pool, prefix caching disabled. The 85% memory setting reserves space for many sequences. |

See the [Eole allocator](../../eole/decoders/kv_cache.py) and the
[CT2 4.9.2 cache implementation](https://github.com/OpenNMT/CTranslate2/blob/270f605ba80d3c4dc5a73e6a40351420b3deab25/src/layers/attention.cc#L653-L674).
The memory sample in each JSON report covers the whole GPU. It includes
reserved pools and does not measure live KV storage alone.

## Timing and checks

Each process loads one engine for one batch size. The four prompts are
formatted with the snapshot's chat template, including exactly one BOS.
Batch 1 makes four sequential requests per pass. Batch 4 submits all four
requests together. Generation is greedy with no overlapping requests.
We discard one full warmup pass and time three passes. EOS and end-of-turn
(IDs 1 and 106) terminate a response. The runner rejects empty, padded or
overlong continuations.

Timing starts with unpadded IDs on the host and ends with generated IDs
back on the host. It includes prefill, decoding, padding, engine adapter
work, transfers and synchronization. CT2 converts IDs to vocabulary
strings inside the timer. Model loading, chat formatting, tokenization
and final text decoding are outside it.

Rates are medians of three pass rates. Each rate divides all output tokens
in a pass by summed batch times, excluding prompts and stops. A latency
sample covers one complete batch. There are 12 samples at batch 1 and
three at batch 4, so the nearest-rank p95 is the slowest sample. Output
lengths differ even with greedy decoding. Check actual token counts and
stop behavior before comparing latency. Exact matches in the report
compare first-pass token IDs against HF at the same batch size, or CT2
for the CPU pair. They do not measure writing quality.

## Environment

- Eole checkout based on `2cf01c50` (0.7.1) with the Gemma 3 text conversion
  fix included here. CUDA uses compile mode 0, fused KVQ and gate/up
  projections, and FlashAttention 2.8.3. CPU uses eager PyTorch FP32.
- Transformers 5.25.1 with SDPA, CT2 4.9.2, vLLM 0.34.0 with Transformers
  5.22.2, default compilation and CUDA graphs. All weights came from the
  same BF16 snapshot. FP32 CPU execution retains the source rounding.
- Python 3.12.13, PyTorch 2.15.0+cu132, driver 610.43.02. OpenMP used two
  threads on GPU runs and 12 on CPU runs. The source checkout takes
  precedence over any installed Eole distribution shown in package metadata.

## Reproduce

Run from the checkout root. Use access to [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it)
and a fresh directory. An existing complete snapshot can be symlinked as
`$MODELS/hf` instead of downloading again.

```bash
export MODELS="$HOME/models/gemma3-1b-bench"
mkdir -p "$MODELS"
hf download google/gemma-3-1b-it --revision dcc83ea841ab6100d6b47a070329e1ba4cf78752 \
  --local-dir "$MODELS/hf"
python -m eole.bin.main convert HF --model_dir "$MODELS/hf" --output "$MODELS/eole"
ct2-transformers-converter --model "$MODELS/hf" --output_dir "$MODELS/ct2" --quantization bfloat16
```

Use the converter in this checkout. The snapshot omits both the output head
and the tying flag. The converted Eole config must set
`model.share_decoder_embeddings` to true. A conversion that loses this
default can emit padding throughout. The runner rejects padded, empty and
overlong continuations.

Each interpreter needs PyTorch, Transformers and SacreBLEU (shared
benchmark utilities). Install nvidia-ml-py for GPU monitoring, plus the
engine being run. Eole on CUDA also needs FlashAttention. Set
`EOLE_PYTHON`, `HF_PYTHON`, `CT2_PYTHON` or `VLLM_PYTHON` to separate
interpreters as needed. Each defaults to `python`. Make CUDA libraries
visible to CT2. Use a single idle GPU and new output directories.

```bash
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 RESULTS="$PWD/gemma-gpu" \
  bash benchmarks/genai/compare.sh
DEVICE=cpu OMP_NUM_THREADS=12 RESULTS="$PWD/gemma-cpu" \
  bash benchmarks/genai/compare.sh
```

Select `PROFILE=essays` (GPU default, 1,536 new tokens) or `PROFILE=short`
(CPU default, original four prompts and 64 new tokens). `MAX_TOKENS`
overrides the cap. `REPEATS` overrides the three measured passes. The
Python equivalents are `--profile`, `--limit` and `--repeats`. For a single run
or to rebuild a table from the saved JSON files, run

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  python -m benchmarks.genai.run --models "$MODELS" --engine eole --batch 1 --output eole-single.json
python -m benchmarks.genai.report gemma-gpu/*.json
```

JSON files include prompt and generated IDs, first-pass text, raw timings,
artifact hashes, initialization time, environment and sampled whole-GPU
memory. The renderer checks settings and prompt IDs across profiles and
converted hashes across batch sizes. Keep CPU and GPU reports separate.
The [historical runs](results.md) used different settings and should be
read separately.

## Reproduce the CPU experiments

The regular CPU comparison uses the original short workload on both
engines. To isolate changes in Eole, use [cpu.py](cpu.py). This
experimental runner changes the loaded model only in its own process.
It leaves the saved checkpoint and Eole defaults untouched. Use a fresh
directory and a trusted system oneDNN library providing `dnnl_sgemm`.
Omit `--dnnl` to skip the direct SGEMM cases. The PyTorch packing
experiments use private operators from the PyTorch build listed above.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 EOLE_TORCH_COMPILE=0
python -m benchmarks.genai.cpu --models "$MODELS" --output cpu-screen \
  --dnnl /usr/lib/x86_64-linux-gnu/libdnnl.so.3.6
```

The screen uses one original prompt, a cap of 16 new tokens, one warmup
and three timed requests per variant. Setup, including any packing, is
excluded. `--variants` selects a subset. `--all-prompts --limit 64`
replays the original four-prompt CPU workload. Compare generated IDs
in the JSON files as well as rates. A change in the order of floating
point operations can change greedy output even when weights match.

To repeat the two longer experimental CPU checks, use

```bash
python -m benchmarks.genai.cpu --models "$MODELS" --output cpu-validation \
  --dnnl /usr/lib/x86_64-linux-gnu/libdnnl.so.3.6 \
  --all-prompts --limit 64 --variants sgemm packed
```
