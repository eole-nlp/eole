# Qwen3.8-27B and native MTP speculative decoding

Run from the repository root on a checkout containing MTP support (after the
0.6.0 release). This recipe uses the model's native multi-token prediction head
to draft tokens, then verifies a chunk with the main model. No separate draft
model is needed. Qwen3.8 is loaded through the vision-language architecture:
its MTP heads support text inference, but auxiliary MTP training loss is not
implemented for that architecture. The checkpoint-compatibility training warning
does not mean its inference heads are missing.

## Hardware and checkpoint

An RTX 5090 has 32 GB VRAM. Full BF16 27B weights exceed that capacity; use a
compatible INT4 checkpoint with its **MTP weights retained**, or multiple GPUs
for an appropriately configured BF16 deployment. The default examples are
single-GPU; see [INT4 tensor parallelism](#int4-tensor-parallelism) for two-GPU text inference.

Install Eole in a CUDA-enabled environment with the CUDA toolkit and build tools
from the [installation guide](../../README.md#installation). For this configuration
install FlashAttention and the hybrid-attention kernels used by Qwen:

```bash
MAX_JOBS=2 python -m pip install -e . --no-build-isolation
MAX_JOBS=2 python -m pip install flash-attn --no-build-isolation
python -m pip install "fla-core==0.6.0"
MAX_JOBS=2 python -m pip install causal-conv1d --no-build-isolation
```

INT4 AutoRound/GPTQ checkpoints require a supported packing layout and Eole's
Marlin CUDA extension. Build/install Eole while CUDA and the CUDA toolkit are
available; inspect backend diagnostics before measuring. Installing a package
does not prove its kernels are selected.

The recommended INT4 checkpoint for this recipe is
[`RedHatAI/Qwen3.8-27B-INT4`](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4).
Choose either preparation option below; both use the same local path and recipe
YAMLs. Pre-converted packages require Eole 0.6.4 or newer and the same runtime
kernels and GPU memory as a checkpoint you convert yourself.

```bash
export EOLE_MODEL_DIR=/path/to/models
export QWEN38_MODEL="$EOLE_MODEL_DIR/Qwen3.8-27B-INT4"
```

### Download the pre-converted Eole checkpoint

The public [Eole INT4 package](https://huggingface.co/eole-nlp/Qwen3.8-27B-INT4-eole)
contains converted weights, configuration, tokenizer, vision weights and MTP heads.
Download it directly; no conversion or HF token is required:

```bash
hf download eole-nlp/Qwen3.8-27B-INT4-eole --local-dir "$QWEN38_MODEL"
```

Use a new directory for the download. For reproducible deployments, add
`--revision COMMIT_SHA`; validated commit pins are recorded in the
[RunPod model catalog](../runpod/models.json). These are Eole-format checkpoints,
loaded with Eole rather than Transformers. Downloading them skips conversion,
not runtime kernel installation or first-use compilation.

### Convert the original HF checkpoint yourself

Alternatively, let the converter download the original HF checkpoint, or pass
an existing local HF directory as `--model_dir`:

```bash
python eole/bin/main.py convert HF \
  --model_dir RedHatAI/Qwen3.8-27B-INT4 \
  --output "$QWEN38_MODEL" \
  --dtype bf16 \
  --check-tensors
```

Use a new output directory for conversion. Add `--token "$HF_TOKEN"` if
Hugging Face authentication is needed. The converter accepts a repository ID
or a local HF model directory; it converts existing INT4 weights rather than
quantizing BF16 weights. Source weight downloads stay in the HF cache.

If you already have the converted RedHat checkpoint, set the two path variables
above to its location. Prediction, serving, MTP, and validation YAMLs all use
`QWEN38_MODEL`; they do not need separate model-path edits.

### Compressed-tensors INT4 layout

RedHat uses symmetric grouped W4A16 `pack-quantized` weights.

The converter transposes packed INT4 words and scales into Eole's GPTQ layout;
it does not dequantize and re-quantize the weights. Inference uses the existing
AutoRound/GPTQ backend selection, including Marlin when available. Exact module
paths from the checkpoint preserve unquantized projections, vision weights, and
MTP heads. GDN kernels and normalization are unchanged.

Supported exports have one `Linear` weight-only configuration group, symmetric
4-bit integer weights, and group size 32, 64, or 128. Static activation ordering
without saved group indices is accepted. Asymmetric weights, activation
quantization, reordered groups, transformed/sparse exports, and packed weights
requiring sliced or unmapped module transformations are rejected.

FP8 KV-cache scales in the source are not used: conversion logs a warning and
Eole retains its floating-point KV cache. `--check-tensors` may list those cache
scale tensors as unused. This is weight-format support, not FP8-cache support.
CPU tests verify packed-value equivalence, sharded conversion, and mixed-precision
module selection. The converted RedHat checkpoint has been exercised with compiled, MTP-disabled
GPU inference; the targeted comparison below records the results. RedHat MTP
eager greedy output was measured on 2026-12-17: 4 of 8 prompts with a 512-token
output limit produced the same text as ordinary greedy decoding. See the
[greedy comparison](#compare-against-ordinary-greedy-decoding).

For a BF16 deployment with sufficient memory, either convert `Qwen/Qwen3.8-27B`
into a separate output directory, or download the public
[Eole BF16 package](https://huggingface.co/eole-nlp/Qwen3.8-27B-BF16-eole):

```bash
export QWEN38_MODEL="$EOLE_MODEL_DIR/Qwen3.8-27B-BF16"
hf download eole-nlp/Qwen3.8-27B-BF16-eole --local-dir "$QWEN38_MODEL"
```

The full BF16 weights do not fit a single 32 GB GPU. Both preparation options
retain the original precision; downloading a pre-converted package does not
quantize it.

Quantized checkpoints are not all equivalent: some omit MTP tensors. Conversion cannot recreate missing trained
heads. Check the converted artifact before loading:

```bash
python recipes/qwen38/check_checkpoint.py "$QWEN38_MODEL"
```

The checker requires decoder `num_mtp_heads > 0`, saved `mtp_heads.*` tensors,
and a chat template. It prints tensor names and quantization metadata without
loading weights onto the GPU. A successful check establishes artifact contents,
not GPU kernel compatibility or model quality.

## Serve with MTP

```bash
eole serve -c recipes/qwen38/serve.yaml --host 127.0.0.1
```

`top_k: 1` deliberately selects greedy decoding, including for API clients that
send a nonzero temperature. This recipe does not use sampling. It sets one
sequence/hypothesis and disables prefix caching/chunked prefill to provide a
simple baseline. Start with the conservative 32K context and lower it if VRAM
is tight; the model's advertised maximum context is not a VRAM guarantee.

```bash
curl --fail-with-body http://127.0.0.1:5000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27B","max_tokens":256,"messages":[{"role":"user","content":"Write a short Python function that reverses a string."}]}'
```

Look for `MTP draft acceptance` in server logs. A fallback warning means the
request used ordinary decoding; merely setting the flag does not demonstrate
speculation. Image inputs, batches larger than one, beam search, forced prefixes,
and unsupported decoding constraints currently fall back.

### Pack inference projections

For compatible Marlin INT4/INT8 checkpoints, these inference options reduce
projection launches without requantizing the weights:

```yaml
fuse_kvq: true
fuse_gate: true
```

`fuse_kvq` packs self-attention K/V/Q and GDN input QKV/Z projections.
`fuse_gate` packs MLP gate/up projections. Both options default to false.
Fusion runs during inference setup, before Marlin repacking; incompatible
pairs keep their original projections and log a warning. Other quantization
backends retain their existing behavior. MoE expert stacking is unchanged.

For dense BF16 GDN A/B projections of shape 48×5120, supported NVIDIA Ampere+
GPUs also use a paired kernel automatically for single-token decoding and
MTP verification with two to four rows. This requires single-GPU inference
with batch and beam size one. Other configurations keep the existing
path. The packed A/B buffer adds about 47 MB for this 48-GDN-layer model and
is not stored in checkpoints. This dispatch is independent of the fusion flags.

Packing and parallel reductions can change floating-point rounding, generated
continuations and MTP acceptance. FP32 normalization and the original BF16
vocabulary head are unchanged. See the [projection benchmarks](packed-projections.md)
for measured throughput, limitations and reproduction commands.

The verifier uses the same per-row A/B reduction and convolution update as
single-token CUDA decoding. It rounds low-precision recurrent caches between
tokens during verification and replay. The [paired measurements](../../benchmarks/parity/RESULTS.md#qwen38-mtp)
show where BF16 vocabulary scores can still differ.

### Sample with MTP

MTP also supports target sampling while keeping its draft proposals greedy. In
an inference configuration (or a served model's `config`), use:

```yaml
beam_size: 1
n_best: 1
self_speculative_decoding: true
self_speculative_num_tokens: 3
temperature: 0.6
top_k: 20
top_p: 0.95
presence_penalty: 1.0
frequency_penalty: 0.0
```

The target samples each verification position conditional on the preceding
proposals. Eole accepts matching proposals and emits the first differing target
sample as the correction; if every draft matches, it emits a sampled bonus.
This preserves the ordinary target sampling distribution. It does not promise
identical text with MTP on/off for the same seed: speculative rounds draw and
may discard additional random samples. Acceptance and speed depend on sampling
settings and the generated text; greedy performance does not predict sampled
performance.

Presence/frequency penalties count generated tokens, not prompt or BOS tokens.
They apply to ordinary decoding too and require `beam_size: 1`; `top_k: 1`
selects penalized greedy decoding. Sampling retains Eole's existing filtering
order (temperature, top-p, then top-k). Defaults and the unpenalized greedy fast path are unchanged.

A reproducible BF16-vocabulary-head benchmark is available:

```bash
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  python recipes/qwen38/benchmark_mtp_sampling.py \
  --model "$QWEN38_MODEL" --output /tmp/mtp-sampling.json
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  python recipes/qwen38/benchmark_mtp_sampling.py \
  --model "$QWEN38_MODEL" --output /tmp/ordinary-sampling.json --no-mtp
```

This uses three original Eole text fixtures covering Python code, an English
mystery, and Chinese-to-English translation, with thinking disabled. The default
is a 64K cache reservation, 4,096 output tokens and seeds 42/43. Compare actual
output lengths and draft acceptance as well as speed. The decoder checkpoint
may be INT4; by default the benchmark uses its original dense BF16 vocabulary
head. Optional head quantization is described below. Output JSON records the fixture revision and SHA-256
so measurements can be tied to the exact prompts used.

### Optional vocabulary-head quantization

Inference can quantize the dense vocabulary projection at load time:

```yaml
vocabulary_quantization: int8  # none (default), int8, or int4
vocabulary_quantization_group_size: 128  # 32, 64, or 128
```

This uses symmetric, group-wise round-to-nearest quantization and the existing
Marlin CUDA kernel. It requires a bias-free dense FP16/BF16 generator with
Marlin-compatible dimensions, the Eole CUDA extension, and single-GPU inference.
The checkpoint and any tied input embeddings remain unchanged. Quantization
is performed again when loading the model; it is not a calibrated checkpoint
conversion or an on-disk quantization cache.

The same projection serves ordinary decoding, MTP target verification, and
MTP draft token selection. Therefore this setting can change the final output,
including with greedy decoding. INT4 is more aggressive than INT8; speed
measurements do not establish equivalent output quality. Decoder quantization
and normalization are unchanged.

Use the sampling benchmark above with `--head int8` or `--head int4`; omit
the option (or use `--head none`) for the original BF16 head. The benchmark
retains the same prompts, sampling configuration, context reservation and seeds.
For the current packed-projection comparison, also pass `--fuse-gate`;
KVQ/GDN input fusion is already enabled by the harness.

For a real coding client continue with [Claude Code](../claude-code/README.md).

## Compare against ordinary greedy decoding

Stop the server first so only one process owns the checkpoint. The two inference
YAML files use the same model, prompt, precision, and decode settings; only MTP
and the output filename differ. The prompt fixture is one preformatted Qwen chat
per line, with Eole's `｟newline｠` marker for embedded newlines.

```bash
eole predict -c recipes/qwen38/predict.yaml
eole predict -c recipes/qwen38/predict-mtp.yaml
```

These save `/tmp/qwen38-baseline.txt` and `/tmp/qwen38-mtp.txt`. Compare the text
and inspect `report_time` / draft-acceptance logs.

**Greedy outputs can differ.** Both paths select the lowest token ID among
equal maximum scores. MTP verifies several tokens in one forward pass, while
ordinary decoding runs one token per pass. The 2026-12-17 investigation
observed BF16 log-probability differences of about 0.01–0.1. Rounding the GDN
recurrent state once per chunk instead of once per token may contribute.
When the two highest scores are close, a small change can switch the winner
and alter the rest of the completion.

On an RTX 5090 with torch 2.15 and fla-core 0.6, the eager runs used eight
prompts and a 512-token output limit. Decoded text matched on 3/8 prompts
for Frozenlock with the pre-2026-10-08 RoPE config, 2/8 with the current
config, and 4/8 for RedHat. These comparisons measure text agreement only.
Evaluate task quality separately, for example by running tests on generated
code. Check for fallback in the logs because target prefixes, nonzero
`min_length`, unknown-token banning and n-gram blocking disable MTP.

A separate [study of the first divergent token](../../benchmarks/parity/RESULTS.md#qwen38-mtp)
records target score margins and compares draft lengths one and three on a
different set of prompts.

For repeated warm measurements,
the benchmark reads those **same inference YAML files**:

Run all four configurations explicitly, so inherited environment variables do
not change the comparison. Stop other GPU model workloads first. From the
repository root, with `QWEN38_MODEL` set:

```bash
BENCH_DIR="/tmp/eole-qwen38-bench-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BENCH_DIR"
nvidia-smi > "$BENCH_DIR/gpu.txt"
git rev-parse HEAD > "$BENCH_DIR/commit.txt"

for COMPILE in 0 1; do
  if [ "$COMPILE" = 0 ]; then MODE=eager; else MODE=compiled; fi
  for PATH_MODE in baseline mtp; do
    if [ "$PATH_MODE" = baseline ]; then
      CONFIG=recipes/qwen38/predict.yaml
    else
      CONFIG=recipes/qwen38/predict-mtp.yaml
    fi
    EOLE_TORCH_COMPILE="$COMPILE" EOLE_COMPILE_MODE=0 \
      python recipes/qwen38/benchmark.py -c "$CONFIG" --runs 5 \
      --output "$BENCH_DIR/$MODE-$PATH_MODE.json" \
      > "$BENCH_DIR/$MODE-$PATH_MODE.log" 2>&1 || exit 1
  done
done
echo "$BENCH_DIR"
```

Each invocation loads one engine, excludes one warmup, and measures five runs
of the same prompt. Compile mode 0 requests CUDA graphs; backend diagnostics do
not prove graph capture. Check measured runs for remaining warmup or timing
outliers. Outputs include wall time, peak allocated VRAM, decoded text, and
approximate retokenized output counts. Use Eole's logs for internal generated
counts, decode timing, and acceptance; retokenization can change token counts.
EOS can end a completion early, so verify equal generated lengths. Request wall
time includes prefill, decoding, and other overhead. `report_time` also enables
MTP GPU phase profiling, whose instrumentation is included in these timings.
The harness fails if an MTP run reports fallback or never logs draft acceptance.

Record GPU/driver, PyTorch/kernel versions, checkpoint ID, precision,
prompt/output lengths, compile mode, and draft acceptance with shared results. Try `self_speculative_num_tokens: 1`,
`2`, and `3` in a local YAML copy; more drafts can be slower when rejected.

## Startup preparation and the local verifier cache

`serve.yaml` preloads Qwen and runs a short inference warmup before accepting HTTP
requests. In single-GPU compile mode 0 with MTP, only the full verification chunk
is compiled; shorter final chunks execute eagerly. The first compilation is saved
locally, and the same in-memory program serves requests immediately. Restarts
reload the compatible program without tracing the whole decoder again.

Compiled text inference also prepares the prefill kernels, MTP prefix cache and
first-token selection before the step-0 timer starts. This preparation runs once
per batch layout, preserves the sampling RNG, and clears temporary model state;
it does not repeat for every new chat length. Its time appears under warmup,
and remains part of the total request latency. Vision requests retain their
existing warmup behavior.

This also applies to ordinary local Python inference with `InferenceEnginePY`:

```bash
export EOLE_VERIFIER_CACHE_DIR="$HOME/.cache/eole/verifiers"
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  python -m eole.bin.main predict -c recipes/qwen38/predict-mtp.yaml
```

The cache directory defaults to `~/.cache/eole/verifiers` (or under `XDG_CACHE_HOME`).
Use `speculative_verifier_cache: ""` to disable persistence. Artifacts are local,
trusted executable files, keyed by source/runtime, GPU, model layout and cache
shape. They are regenerated when incompatible; unsupported serialization falls
back to ordinary compilation. No downloadable artifact is needed. Mode 2,
non-MTP and tensor-parallel compilation behavior is unchanged. Container/Pod
restarts benefit only while the cache storage is retained.

## Run the complete local validation

`validation.yaml` names the checkpoint, baseline/MTP inference YAML files,
server YAML, loopback port, output directory, and optional Claude Code check.
Set `QWEN38_MODEL` as above or edit `model_path` in a local copy. Run from the
repository root in a terminal that can access the GPU:

```bash
python recipes/qwen38/run_validation.py -c recipes/qwen38/validation.yaml
```

This runs eager baseline/MTP benchmarks sequentially, starts the configured
loopback server, runs the API smoke checks, and optionally asks Claude Code to
read a sentinel file in an isolated directory (`claude: true`). It stops only
the server it started. Logs, JSON results, and a `SUCCESS` marker are saved in
the configured output directory. A failure preserves logs and exits nonzero.
Set `claude: false` for API-only checks. Use a fresh output directory per run.
Inspect `comparison.json`, MTP acceptance in `server.log`, and the Claude Read
tool block before calling the integration validated. The sentinel exercise does
not establish a complete file-editing workflow; use the Claude recipe's coding
task for that additional check.

## Targeted INT4 comparison (2026-10-08)

The converted RedHat checkpoint passed two of four medium LiveCodeBench tasks
that the corrected-RoPE Frozenlock AutoRound checkpoint failed. Both models
were rerun on the same Eole code with identical prompts, BF16 compute, compiled
inference, MTP disabled, greedy decoding, and an 8192-token output budget.
Neither model reached that budget on these tasks.

| Task | Frozenlock AutoRound | RedHat INT4 |
|---|---|---|
| `atcoder/abc392_d` | Fail | Fail |
| `atcoder/abc396_d` | Fail | Pass |
| `leetcode/3779` | Fail | Fail |
| `leetcode/3722` | Fail | Pass |

This motivates the RedHat default, but the tasks were deliberately selected
from AutoRound failures; 2/4 is not an overall LiveCodeBench score. See the
[comparison record](int4-comparison-results.json). Run this recipe's MTP validation
on your own hardware before using the historical throughput figures as a guide.

## Historical Frozenlock RTX 5090 example (2026-10-07)

These measurements use the previous Frozenlock default, not RedHat.
The recipe's prompt fixture was run at commit
`ff2ab2eb3edfe5c09e449284b62c16f050973081` with the local converted
`Frozenlock/Qwen3.8-27B-int4-Autoround` checkpoint, INT4 weights / BF16 compute,
PyTorch 2.12.1+cu132, FlashAttention 2.8.3, FLA 0.5.2, and Triton 3.7.1.
The driver was 610.43.02 and the pre-run power limit was 575 W; sustained power
and clocks were not recorded. One warmup was excluded per configuration; each
of five measured runs generated 256 tokens with batch size one. Compiled runs
used mode 0; CUDA graph capture was requested but not verified.

| Configuration | Median request wall time | Median reported decode throughput | End-to-end throughput | Maximum peak allocated GPU memory |
|---|---|---|---|---|
| Eager, ordinary greedy | 11.12 s | 23.3 tokens/s | 23.0 tokens/s | 19.25 GB |
| Eager, MTP (three drafts) | 3.85 s | 69.2 tokens/s | 66.4 tokens/s | 19.65 GB |
| Compiled, ordinary greedy | 4.24 s | 63.0 tokens/s | 60.3 tokens/s | 23.59 GB |
| Compiled, MTP (three drafts) | 2.64 s | 115.1 tokens/s | 97.0 tokens/s | 23.92 GB |

End-to-end throughput is 256 divided by median request wall time; reported
decode throughput comes from Eole's internal timing and excludes prefill and
some request overhead. Memory is PyTorch peak allocated memory in decimal GB,
not total process VRAM. Medians include all five runs. Compiled baseline run 2
was slower (5.22 s versus 4.20–4.26 s for the others); it was retained.
Compiled MTP wall time ranged from 2.636 to 2.648 s.

**Compare MTP against the baseline with the same compilation setting.**
Compilation alone brings baseline decode throughput from 23.3 to 63.6 tokens/s.
Adding MTP to the compiled baseline gives about **1.81× reported decode
throughput** and **1.61× end-to-end throughput** on this fixture. In eager mode,
the corresponding gains are 2.97× and 2.89×. The eager comparison alone does
not describe the benefit over compiled ordinary decoding.

MTP accepted 186/204 drafts (91.2%) in every eager run and 184/211 (87.2%) in
every compiled run. Text was repeatable within each configuration, but MTP and
baseline outputs differed in both modes. These fixed-length timings do not
establish exact greedy parity or complete/correct generated code. Use longer
output limits for coding tasks and validate the resulting files. See the
[greedy comparison](#compare-against-ordinary-greedy-decoding) for possible
sources of divergence in eager mode.

The [recorded measurements](benchmark-results.json) preserve all five timings,
decode rates, output hashes, backend diagnostics, and comparison limits. This
is one short prompt, not a general ranking across workloads or engines.

34 CPU fallback tests exercise native MTP and greedy verification; those tests
alone do not certify GPU behavior. The live API run confirmed text generation
and active MTP, and exposed XML numeric tool arguments being returned as
strings. That server conversion bug has a schema-aware fix and regression
tests. The live text, numeric tool round-trip, text SSE, and tool SSE checks
passed after the fix. Claude Code 2.1.79 passed Read, Write, and Bash checks,
including a generated three-test suite. Its configured output budget was
2048 tokens. See the
[implementation review](https://github.com/eole-nlp/eole/blob/main/docs/mtp-inference-review.md)
for rounding and backend limitations.

Quantization module selection uses the existing `quant_layers` and
`quant_exclude_modules` settings. Bare include names such as `down_proj` select
that leaf name anywhere in the model. Dotted entries select exact paths from the
model root, and shell-style globs such as
`decoder.transformer_layers.*.mlp.down_proj` select decoder projections only.
`*` can span path components. Exclusions take precedence; excluding a parent
skips its entire subtree. Bare exclusions retain their legacy behavior of
matching parent names anywhere in the model.

For compressed-tensors conversion, `quant_layers` is populated with exact Eole
paths from the packed weight inventory, preserving floating-point decoder and
MTP modules. Loading rejects selections that conflict with stored packed weights.
All quantization backends share these matching rules. Bits and group size remain
global settings; per-module quantization parameters are not supported.

## INT4 tensor parallelism

For a converted RedHat INT4 checkpoint, use the two-GPU greedy recipe:

```bash
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
  python -m eole.bin.main predict -c recipes/qwen38/predict-tp.yaml
```

It sets `world_size: 2`, `gpu_ranks: [0, 1]`, and
`parallel_mode: tensor_parallel`. Its context limit starts at 2048 tokens;
choose a larger value according to the memory available on both GPUs.

Packed GPTQ weights are partitioned before Marlin repacking. Attention and MLP
projections are sharded; GDN projections and recurrent state remain replicated.
Tensor parallelism can reduce weight memory without guaranteeing faster decoding.
`setup.py` targets all visible GPU architectures, including both `sm_120` and
`sm_89` on a mixed RTX 5090/4090 system. `CUDA_VISIBLE_DEVICES` controls which
GPUs are included. Rebuild Eole after adding a GPU with a different architecture:

```bash
MAX_JOBS=2 python -m pip install -e . --no-build-isolation
```

Restart inference processes after rebuilding. A binary built only for an RTX
5090 cannot execute its native kernels on an RTX 4090.

For greedy, batch-one MTP inference, set `self_speculative_decoding: true` in
the two-GPU recipe. The MTP KV cache uses each rank's local KV-head count.
Two-GPU RedHat INT4 text generation was checked with and without MTP;
this is a compatibility check, not a throughput benchmark.

### Bound CUDA graphs with tensor parallelism

Compile modes 0 and 2 use bound CUDA graphs for eligible static-cache,
FlashAttention FP16/BF16 decoding on both ranks. Full MTP verification chunks
can replay a graph; drafting and partial final chunks stay outside it. No
additional opt-in setting is needed.

Tensor-parallel workers share token choices, beam parents/scores, and MTP
verification decisions from rank 0 so numerical differences or sampling cannot
make ranks follow different histories. Only the selected tensors are transferred,
not the full vocabulary. A separate CPU Gloo group coordinates allocation and
capture readiness; these checks do not run on graph replay steps.

If allocation fails before recording, all ranks use the uncaptured fallback.
If recording fails after NCCL operations may have been captured, the request
aborts on all ranks; restart the inference workers before retrying. Single-GPU
capture failures retain their uncaptured fallback.

Beam search and other ineligible configurations retain their existing decoder
path. The legacy compiled tensor-parallel beam path can still hang at worker
shutdown; bound greedy/MTP decoding does not fix that separate path. Streaming
inference remains limited to single-process mode.

## FP8 KV cache for standalone inference

For single-GPU text inference with FP8 target KV, add these settings to the
prediction YAML and run the usual `eole predict -c …` command:

```yaml
kv_cache_dtype: fp8_e4m3
dynamic_shapes: false
batch_size: 1
beam_size: 1
self_attn_backend: flash
prefill_cache_size: 0
```

Use an unpadded text input and a context limit large enough for the input,
output budget and any speculative verifier scratch. FP8 KV requires a working
FlashAttention backend, FlashInfer, Triton and an NVIDIA GPU with compute
capability 8.9 or newer. Optional calibrated `kv_cache_scales` uses one
`[key_scale, value_scale]` pair per decoder layer,
with `null` for GDN layers. See the [serving recipe](../serving/README.md#fp8-target-kv-cache)
for the continuous server settings.

Start with the default unit scales. To test calibrated scales, pass
representative, preformatted prompts as a JSON array
of strings. Keep the calibration inputs separate from the prompts used to
evaluate the resulting scales.

```bash
EOLE_TORCH_COMPILE=0 python recipes/qwen38/calibrate_fp8_kv.py \
  --model "$QWEN38_MODEL" --prompts calibration-prompts.json \
  --context-length 8192 --output kv-scales.json --report kv-ranges.json
```

Copy the resulting `kv_cache_scales` list into your prediction YAML or the
model's `continuous` block. The script measures post-RoPE K and projected V
ranges during native-cache prefill. Each scale allows 10% headroom above the
largest magnitude seen in the calibration prompts. The optional report lists the
exact maximum and sampled p50, p95, p99 and p99.9 absolute magnitudes for K
and V in each attention layer. A large gap can flag a layer whose scale is
driven by outliers. On two held-out inventory prompts, max-based calibration
produced earlier output divergence from BF16 KV than unit scales. Evaluate
scales on held-out prompts representative of the lengths and tasks you serve.

On an RTX 4090, Qwen3.8-27B INT4 in standalone greedy mode could allocate a
65,536-token FP8 cache but ran out of memory embedding a nearly 64K prompt.
The configured context capacity also needs enough VRAM for prompt processing.

## Native NVFP4 / FP8 checkpoint

`RedHatAI/Qwen3.8-27B-NVFP4` uses NVFP4 W4A4 MLP projections and FP8 W8A8
attention projections, with native vision, vocabulary and MTP weights. This is
a separate format from INT4 GPTQ; no conversion to integer codes is performed.
The initial backend supports **single-GPU SM120 (RTX 5090)** inference with
BF16 or FP16 activations. Install the optional FlashInfer dependency:

```bash
python -m pip install '.[nvfp4]'
python eole/bin/main.py convert HF \
  --model_dir RedHatAI/Qwen3.8-27B-NVFP4 \
  --output "$EOLE_MODEL_DIR/Qwen3.8-27B-NVFP4" \
  --nshards 4 --check-tensors
export QWEN38_MODEL="$EOLE_MODEL_DIR/Qwen3.8-27B-NVFP4"
```

Use the prediction YAMLs above with this model path. Runtime vocabulary
quantization remains independent of the checkpoint's projection format.
Rebuild the Eole CUDA extension to enable its small-row FP8 E4M3 MMA kernel:
`MAX_JOBS=1 python setup.py build_ext --inplace`. It handles 1–16 rows with
input widths divisible by 512 and output widths divisible by 64. Other shapes,
large prefill batches and older extensions retain PyTorch scaled GEMM. Dynamic
per-token activation quantization and per-channel checkpoint scales are preserved.
NVFP4 continues to use FlashInfer CUDA; no extra weight layout is retained.

FP8 Q/K/V and GDN input projections support `fuse_kvq`. NVFP4 gate/up
projections support `fuse_gate` when both calibrated global scales match;
otherwise they keep their independent projections.
The KV cache uses the compute dtype by default. To use FP8 KV, configure it
through Eole's [standalone KV-cache settings](#fp8-kv-cache-for-standalone-inference).
Conversion ignores the checkpoint's KV-cache scales. Normalization runs in FP32.

FlashInfer may compile its GPU kernels on first use. To bound compilation
parallelism on a desktop, set `MAX_JOBS=1 FLASHINFER_NVCC_THREADS=1`.
Static, symmetric ModelOpt NVFP4 exports with group size 16 are also supported
(see below). Mixed ModelOpt FP8/NVFP4 exports, including the NVIDIA export,
remain unsupported; unsupported schemes fail validation.

This mixed export is not uniformly 4-bit: attention/GDN projections and the
last eight MLP layers use FP8, and the vocabulary head stays BF16. Its decoder
projections, scales and vocabulary head total about **20.37 GB**, compared with
**15.14 GB** for the RedHat INT4 checkpoint with the same native vocabulary head
(decimal GB; excludes embeddings, vision and attention/recurrent state). At
batch size one this extra weight traffic can outweigh native FP4 arithmetic
benefits. NVFP4 throughput claims against BF16/FP8 or at larger batch sizes
do not establish a speedup over this INT4 checkpoint.

Run a local greedy smoke test (add `--mode mtp` in place of `--mode none`
to exercise the native MTP head):

```bash
MAX_JOBS=1 FLASHINFER_NVCC_THREADS=1 \
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
python recipes/qwen38/dflash2.py \
  --model "$QWEN38_MODEL" --mode none --max-tokens 256 --repeats 2
```

Initial RTX 5090 measurements favor the existing INT4 checkpoint for
single-sequence decoding. Native FP4/FP8 tensor-core projections benefit larger
matrix batches; format support alone does not guarantee lower decode latency.


### Matched single-sequence and batch-8 decoding

RTX 5090, PyTorch 2.15.0+cu132, Triton 3.9.0, FLA 0.6.0, FlashAttention
2.8.3, FlashInfer 0.7.2, `TRITON_DEFAULT_FP_FUSION=1`. BF16 compute and
vocabulary heads, greedy/no speculation, compile mode 0 and CUDA graphs,
fusion enabled, context 1024, prefill chunks 128 and expandable allocation.
Code/English/translation are the existing recipe fixtures with thinking disabled.
Each sequence generates 128 tokens. Throughput is the median of two steady
96-step windows after 16 initial steps, excluding prefill, compilation and graph
setup. Batch-8 figures are aggregate tokens/second for a true eight-sequence
batch; divide by eight for per-sequence speed, not independent HTTP concurrency.

| Checkpoint / FP8 backend | Batch | Code | English | Translation |
|---|---:|---:|---:|---:|
| RedHat INT4 / Marlin | 1 | 85.4 | 85.8 | 85.3 |
| RedHat INT4 / Marlin | 8 | 492.9 | 490.4 | 490.9 |
| RedHat NVFP4 / previous ATen FP8 | 1 | 56.0 | 55.7 | 55.9 |
| RedHat NVFP4 / previous ATen FP8 | 8 | 355.5 | 353.8 | 353.2 |
| RedHat NVFP4 / CUDA W8A8 | 1 | 62.1 | 61.9 | 62.1 |
| RedHat NVFP4 / Marlin W8A16 | 1 | 65.1 | 64.9 | 65.1 |
| RedHat NVFP4 / CUDA W8A8 | 8 | 391.7 | 393.4 | 390.9 |
| RedHat NVFP4 / Marlin W8A16 | 8 | 397.6 | 395.4 | 394.6 |

CUDA W8A8 improves the mixed checkpoint by about 11% over its original ATen
path. Marlin adds about 5% for a single sequence; its batch-8 gain is marginal,
around 1%, and prefill is not uniformly faster. Native W8A8 remains the default.
Neither backend surpasses the INT4 checkpoint here; the exports have different
quantization and weight coverage. These are speed measurements, not quality
scores or a claim of bit-identical generation. The native/Marlin pair was rerun
together; INT4 and ATen rows retain the earlier same-settings controls. An INT4
single-sequence rerun after the Marlin rebuild remained about 85 tok/s.

The default `fp8_backend: native` retains W8A8 and the small-row CUDA FP8
kernel. `fp8_backend: marlin` is an opt-in W8A16 alternative: FP8 codes are
repacked after fusion and the original GPU layout is released. Marlin handles
both prefill and decoding, including attention/GDN and the last eight FP8 MLP
layers. NVFP4 projections continue using FlashInfer. No full weight duplicate is
retained; peak VRAM rises by only about 7 MiB for the scale arrays.

Marlin removes FP8 activation rounding and applies channel scales in the compute
dtype with its exponent-bias adjustment. This changes arithmetic and can change
continuations, although the checkpoint's weight codes are not requantized.
Normalization remains unchanged. The verifier cache distinguishes backend choices.

```bash
MAX_JOBS=1 python setup.py build_ext --inplace
CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 TRITON_DEFAULT_FP_FUSION=1 \
python recipes/qwen38/benchmark_batch_decode.py \
  --model "$QWEN38_MODEL" --batch 1 --fp8-backend marlin \
  --repeats 2 --output /tmp/qwen-marlin-batch1.json
```

Use `--fp8-backend native` for W8A8 and `--batch 8` for batching. Add
`--fp8-torch-reference` with the native backend to compare against the original
ATen FP8 path. For normal inference YAMLs, set `fp8_backend: marlin` at the root.

Projection figures below are GPU microseconds with activation preparation
included, warm CUDA-graph replay, and a read-only 256 MiB cache eviction outside
each timed interval. INT8 pairs use 30 measured repetitions; FP8 pairs use 40.
NVFP4 uses earlier FP4 MLP layers of the same shapes as the last eight FP8 layers.
INT8 is group-32 W8A8 measured against its previous Triton implementation;
these are projection tests, not a full INT8-checkpoint benchmark.

| Projection (N × K) | Rows | INT8 Triton | INT8 CUDA | FP8 CUDA W8A8 | FP8 Marlin W8A16 | NVFP4 CUDA |
|---|---:|---:|---:|---:|---:|---:|
| gdn_qkvz (16384 × 5120) | 1 | 59.4 | 59.4 | 63.5 | 55.3 | — |
| gdn_qkvz (16384 × 5120) | 8 | 192.5 | 114.3 | 59.4 | 55.3 | — |
| gate_up (34816 × 5120) | 1 | 116.7 | 118.4 | 138.8 | 112.6 | 67.6 |
| gate_up (34816 × 5120) | 8 | 894.8 | 229.4 | 118.8 | 112.6 | 67.6 |
| down (5120 × 17408) | 1 | 61.4 | 63.5 | 63.3 | 59.0 | 42.6 |
| down (5120 × 17408) | 8 | 214.7 | 137.2 | 61.4 | 59.4 | 41.0 |

The INT8 CUDA kernel shares weight loads across up to eight rows; single-row
speed is approximately unchanged. Its activation rounding policy is preserved.

Rebuilding the dense Marlin translation unit with FP8 dispatch took **9m49s**
on the local Ryzen 5900X with `MAX_JOBS=1`, targeting both SM89 and SM120.
The full incremental extension build took **12m05s** (including bindings and
INT8/FP8 objects); the resulting complete extension is **43.7 MiB**. These are
local measurements, not a clean-build estimate or the isolated FP8 size increase.
The mixed backend remains SM120-only even with Marlin selected.

The small-row FP8 path checks the **selected compiled CUDA image**, not only the
physical GPU: pre-SM89 PTX JIT-compiled on a newer GPU uses the PyTorch FP8
fallback. Direct calls to the custom operator reject that image before launch.
The optional source also builds for SM75 without emitting unsupported async-copy
instructions. Marlin FP8 requires an SM80+ compiled image. The one-time image
probe runs during preparation, outside CUDA-graph capture.


### Gittensor ModelOpt NVFP4 checkpoint

`gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090` was tested at revision
`5b7a687fc8211a5d631c8ca6a593dd37eb26ce33`. This export quantizes all text
projections and the vocabulary head to NVFP4, rather than mixing FP8 and NVFP4.
Conversion preserves the packed codes and block scales and translates the
ModelOpt global-scale convention without requantizing weights.

```bash
python -m eole.bin.main convert HF \
  --model_dir gittensor-model-hub/Qwen3.8-27B-NVFP4-RTX5090 \
  --output "$EOLE_MODEL_DIR/Qwen3.8-27B-NVFP4-Gittensor" \
  --nshards 4 --dtype bf16 --check-tensors
```

Use `vocabulary_quantization: none` to retain its already-NVFP4 vocabulary
head. This checkpoint has no MTP weights or FP8 projections. Configure the KV
cache through the same Eole settings as for the mixed checkpoint.

Fresh RTX 5090 controls using the matched decoding procedure above (Torch
2.15, compile mode 0, greedy, no speculation, 128 output tokens, two repeats):

| Checkpoint / vocabulary head | Batch | Code tok/s | English tok/s | Translation tok/s |
| --- | ---: | ---: | ---: | ---: |
| RedHat INT4 / BF16 | 1 | 85.5 | 85.5 | 85.7 |
| Gittensor NVFP4 / NVFP4 | 1 | 85.2 | 84.8 | 84.6 |
| RedHat INT4 / BF16 | 8 | 493.8 | 493.3 | 490.8 |
| Gittensor NVFP4 / NVFP4 | 8 | 482.7 | 480.8 | 479.9 |

Batch-8 figures are aggregate throughput. Peak allocated VRAM was 18.53 GiB
at batch 1 and 20.32 GiB at batch 8 for Gittensor, versus 18.43 and 20.22 GiB
for INT4. The checkpoints have different quantization coverage and vocabulary
head formats, so this compares complete checkpoints rather than isolated
kernels. All 2,495 converted tensors passed source-equality checks; a generation
smoke test passed, but these timings do not establish equivalent model quality.
