# DFlash2 decoding

DFlash2 runs the BF16 `incoai/Qwen3.8-27B-DFlash2` drafter with a
converted Qwen3.8-27B target. It supports single-GPU, batch-one, text-only
greedy inference. The seven-token proposal is verified in one eight-token
target pass, using Eole's existing attention/GDN state commit and rollback.

The drafter shares the target's embeddings and vocabulary projection. Its
five-layer backbone uses PyTorch SDPA. Compile mode 0 replays the complete
proposal block through one CUDA graph, prepared during model loading. Fixed
context K/V buffers retain only committed target states; speculative noise K/V
is temporary. Target verification uses the existing compile/CUDA graph path.
Intermediate target features and drafter context are bounded by its 2,048-token
sliding window. Chunked prefill is supported; persistent prefix reuse is disabled
for this path because existing prefix entries do not contain intermediate features.

## Try locally

Use the normal Eole environment and a converted target checkpoint. Download the
separate HF-format drafter without converting it:

```bash
hf download incoai/Qwen3.8-27B-DFlash2 \
  --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
  --include config.json model.safetensors \
  --local-dir /path/to/Qwen3.8-27B-DFlash2

EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
python recipes/qwen38/dflash2.py \
  --model /path/to/Qwen3.8-27B-INT4 \
  --drafter /path/to/Qwen3.8-27B-DFlash2 \
  --mode dflash2 --max-tokens 512 --repeats 2
```

Use `--mode none` and `--mode mtp` for controls with the same target and prompt.
The recipe defaults to native BF16 vocabulary heads, a 4,096-token target cache,
and fused projections. `--context-length` and `--prompt` can be adjusted.

In a regular `PredictConfig`, set:

```yaml
dflash2_model: /path/to/Qwen3.8-27B-DFlash2
batch_size: 1
beam_size: 1
top_k: 1
compute_dtype: bf16
gpu_ranks: [0]
```

`dflash2_model` enables the external drafter and derives the proposal length from
its checkpoint. `self_speculative_num_tokens` continues to control native MTP.
This implementation has no workspace selector or deployment-template integration yet.

There are two independent quantization settings:

- `dflash2_quantization: none` keeps BF16 drafter projections; `int8` uses group-32
  runtime RTN Marlin projections. Norms, convolution controls and the selector stay native.
- `vocabulary_quantization: none`, `int8` or `int4` controls the shared vocabulary
  projection used by both the target and drafter. This changes target logits as
  well as proposals. The measured quantized heads use group size 128.

`fuse_kvq` and `fuse_gate` also pack the compatible INT8 drafter projections.
BF16 drafter gate/up packing is an experiment, not enabled by those flags in this PR.
The default HF checkpoint block size is 8, giving seven proposals. The graph path
uses the checkpoint block size; `self_speculative_num_tokens` does not override it.
Any integer block size from 2 through the drafter sliding-window size is supported,
including non-powers of two. For example, setting `dflash_config.block_size` to 10
in the local drafter `config.json` gives nine draft tokens. Restart/reload the
engine after changing it; each size needs its own verifier compilation.
The upstream default remains 8.


## Block-size sweep

These rows are from the sweep session. The matched comparison below was
measured in a separate session with the same settings.

RTX 5090; PyTorch 2.15.0/CUDA 13.2, Triton 3.9.0,
`TRITON_DEFAULT_FP_FUSION=1`. Same target, INT8 group-128 vocabulary head,
packed INT8 drafter, fixtures and benchmark settings as below: compile mode 0,
batch-one greedy, 64,000 context, 2,048 output cap, 128-token warmup per fixture,
three measured repetitions, GPU phase profiling off. Median decode tokens/s:

| Block | Drafts | Code tok/s | English tok/s | Translation tok/s |
|---:|---:|---:|---:|---:|
| 7 | 6 | 227.5 | 131.9 | 209.9 |
| 8 | 7 | 251.4 | 138.5 | 216.5 |
| 9 | 8 | 277.7 | 146.7 | 260.4 |
| 10 | 9 | 287.8 | 151.3 | 256.5 |
| 11 | 10 | 282.2 | 145.5 | 259.6 |

Fresh-process confirmation: block 8 measured 252.0 / 138.7 / 216.6 tok/s;
block 10 measured 289.0 / 152.8 / 257.1 (code / English / translation).
Relative to block 8 on this same stack, block 10 improved throughput by
14.5% / 9.2% / 18.5%. Larger blocks did not improve every workload.

Code and English reached the output cap; translation ended naturally at
698 / 720 / 722 / 719 / 698 timed tokens for blocks 7 through 11.
Each pair's three repetitions produced identical text, but text can differ
between block sizes. This is an end-to-end throughput comparison, not a
quality evaluation or identical-token replay. These measurements used the
same padded ring-write implementation introduced here.

## Matched benchmark: INT8 vocabulary heads

This separate rerun measured all five decoding profiles, including block 10.
Use the block-size sweep above to compare block sizes.

All rows below use the same converted RedHat Qwen3.8-27B INT4 target and shared
INT8 group-128 vocabulary head. This is the configuration of the original
optimization table, not the INT4-head configuration used in the local Orwell script.
DFlash2 uses block size 8 (seven proposals) unless specified; native MTP uses three proposals.

RTX 5090; Torch 2.15.0/CUDA 13.2; Triton 3.9.0; FLA 0.6.0; FlashAttention 2.8.3.
`TRITON_DEFAULT_FP_FUSION=1`. All five rows were rerun on this stack.
The code, English mystery and Chinese-to-English prompts are the same
[`mtp-sampling-fixtures.json`](../mtp-sampling-fixtures.json) fixtures throughout.
Batch one, greedy, thinking disabled, context capacity 64,000, output cap 2,048,
BF16 KV cache, prefix reuse off, fused target projections and compile mode 0.
Each fixture gets a 128-token warmup and three measured repetitions. Optional
phase-event profiling is off. Values are median decode tokens/s, excluding the
first token, prefill and warmup.

| Variant | Code | English | Translation |
| --- | ---: | ---: | ---: |
| Ordinary greedy | 85.9 | 85.7 | 85.3 |
| Native MTP, 3 drafts | 191.1 | 136.9 | 180.2 |
| DFlash2, BF16 drafter | 221.7 | 139.3 | 208.4 |
| DFlash2, INT8 drafter with packed projections | 252.2 | 139.0 | 217.3 |
| DFlash2, INT8 drafter, 9 draft tokens | **289.8** | **152.9** | **256.7** |

Target verification is compiled and graph-replayed in the speculative cases.
The drafter graph records eager kernels; it does not itself use `torch.compile`.
All rows use INT8 vocabulary heads, including the BF16-drafter row.

Code and English reached the 2,048-token output cap (2,047 timed tokens).
Translation ended naturally at 698 / 698 / 698 / 720 / 719 timed tokens,
respectively. All three repetitions of each profile/workload produced identical
text, but different profiles can follow different continuations.

Compilation and kernel substitutions can change rounding, proposal acceptance
and generated sequences. These are observed end-to-end results, not isolated
kernel speedups. No quality evaluation was performed.

## Reproduce the pinned code comparison

From the repository root, use an Eole installation with DFlash2 CUDA support.
The commands use the same Python fixture, INT8 vocabulary head, context
capacity and output cap as the code column above. Set aside GPU 0 for both runs.

```bash
target=eole-nlp/Qwen3.8-27B-INT4-eole
target_rev=d4a1a9ceefb98bf052a0055269655615b2426393
drafter=incoai/Qwen3.8-27B-DFlash2
drafter_rev=015e795645c74b1a0eeef3b570031fb62e769bc5

hf download "$target" --revision "$target_rev" --local-dir checkpoints/qwen38-int4
hf download "$drafter" config.json model.safetensors --revision "$drafter_rev" \
  --local-dir checkpoints/qwen38-dflash2

export EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 TRITON_DEFAULT_FP_FUSION=1
common=(--model checkpoints/qwen38-int4 --target-origin "$target@$target_rev"
        --fixture scenario_code_python --vocabulary-quantization int8
        --context-length 64000 --max-tokens 2048 --warmup-tokens 128 --repeats 3)

python recipes/qwen38/dflash2.py "${common[@]}" --mode none \
  --output runs/dflash2-code-baseline.json
python recipes/qwen38/dflash2.py "${common[@]}" --mode dflash2 \
  --drafter checkpoints/qwen38-dflash2 --drafter-origin "$drafter@$drafter_rev" \
  --drafter-quantization int8 --block-size 10 --output runs/dflash2-code-block10.json
```

The block-size override uses a temporary configuration and leaves the checkpoint
as downloaded. Each JSON report records the supplied source revisions, local
artifact hashes, runtime and per-run timing. Decode throughput starts after the
first token and excludes the separate warmup request. Output hashes let you check
whether repeated runs produced the same text. These runs use Eole's built-in
timing, which also collects speculative phase timings in DFlash2 mode.

<!-- BEGIN PINNED CODE RESULTS -->

Measured on NVIDIA GeForce RTX 5090 at Eole commit `d6dd2cb0`.

| Decoding mode | Median decode tok/s | Relative to greedy |
| --- | ---: | ---: |
| [Greedy baseline](code-baseline-result.json) | 75.5 | 1.00× |
| [DFlash2 block 10](code-block10-result.json) | 258.2 | 3.42× |

<!-- END PINNED CODE RESULTS -->

Each mode repeated its own output across all three runs. The two modes
generated different continuations. The matched table above records an
earlier run from #505.

### Measurement protocol

- Compare modes on the same GPU in one session, with matching software,
  checkpoint revision and hashes, rendered fixture, and decode settings.
  Run the profiles sequentially. Record GPU clocks or concurrent load when
  investigating a change in throughput.
- Use one 128-token warmup and three measured attempts per profile. Divide each
  run's timed decode tokens by its first-to-last-token time and take the median
  of those rates. Compute relative throughput from the unrounded medians.
- Keep every measured repetition, including slower runs. Publish the JSON
  reports alongside the table. Use output hashes to check repeatability
  separately from throughput.
- To update the pinned comparison, review the new JSON reports, replace the
  two checked-in result files, and run
  `python recipes/qwen38/dflash2/render_results.py` from the repository root.
  The documentation build checks that the table matches the reports.

## Historical PyTorch 2.14.1 / Triton 3.8 results

The tables below predate the full PyTorch 2.15 rerun above. They are retained
for context; differences from the new table are not isolated optimization gains.

### Why the other tables had different numbers

The following are graph-only BF16 drafter baselines, not successive optimization
stages. Only the shared head setting and/or checkpoint block size changes:

| Shared vocabulary head | Block size | Code | English | Translation |
| --- | ---: | ---: | ---: | ---: |
| INT8 group 128 | 8 | 223.6 | 140.1 | 212.5 |
| INT4 group 128 | 8 | 272.4 | 132.7 | 193.1 |
| INT4 group 128 | 4 | 205.3 | 144.9 | 172.9 |

Switching INT8 to INT4 heads at block size 8 changes acceptance from
55.3% / 29.7% / 51.6% to 67.3% / 25.7% / 43.3%, respectively. Translation
length changes from 719 to 1,065 generated tokens. The 272.4 code figure is
therefore not a further optimization gain over 223.0. Head projection cost and
output/acceptance changes both contribute. A shorter translation is not evidence
of better quality.

The block-size-4 runs use a temporary four-position drafter configuration with
three proposals; block size 8 proposes seven. Longer blocks help when later
proposals are accepted often enough to offset verification cost. These fixtures
do not establish one universally optimal block size.

## Earlier implementation checkpoints

These historical rows all used INT8 group-128 vocabulary heads and block size 8:

| Earlier stage | Code | English | Translation |
| --- | ---: | ---: | ---: |
| MLP-only graph baseline | 191.2 | 115.0 | 158.2 |
| Fused Q/K normalization and RoPE | 211.3 | 120.1 | 168.4 |
| Full-drafter graph, BF16 | 223.0 | 139.7 | 212.6 |
| Full graph, unpacked INT8 drafter projections | 229.2 | 134.7 | 220.7 |
| Full graph, packed INT8 drafter projections | 240.7 | 140.2 | 222.3 |

The MLP-only graph implementation has been removed; full-drafter replay replaces
it. The initial short binary-search measurements used a different prompt, native
BF16 heads and a 4,096-token context, so they are omitted from this comparison.
Earlier Ninfer results used different mixed weights, proposal heads and FP8 KV
cache; they do not isolate an engine-only difference and are not included here.

## Packing and startup

With INT8 drafter projections, `fuse_kvq` packs noise Q/K/V and context K/V;
`fuse_gate` packs MLP gate/up. Original projections are released after replacement.
Context K/V needs separate Marlin packing, adding about 55 MB compared with the
unpacked INT8 drafter. BF16 drafter projection packing is not enabled.

Drafter graph preparation is about one second. This is startup work, separate
from target-verifier compilation (about a minute cold in these tests, or a few
seconds to load a saved verifier). Warmup is excluded from the throughput tables.

## Supported scope and numerical behaviour

The small-model drafter calculation was compared with the upstream reference
across cache updates and sliding-window eviction (maximum FP32 difference 3e-8).
Tests cover split-half RoPE, dynamic convolution, selector transitions, bounded
context, chunked feature collection, real CUDA graph replay, ring wraparound,
partial appends, stable-buffer request resets, packed projections, and target
verification with ordinary and GDN decoders, including incorrect proposals.

Target FP32 normalization is unchanged. Drafter Q/K normalization remains FP32
and preserves intermediate BF16 casts. Reduction ordering can still affect
rounding, acceptance and later trajectories. Repeated runs are deterministic
within each tested configuration, but bit-identical output to single-token
ordinary decoding has not been established. The tables measure throughput,
not task quality; they do not establish a quality gain or loss.

DFlash2 supports single-GPU, batch-one, beam-one, text-only greedy
inference. Sampling, tensor parallelism, vision inputs and other compile modes
remain outside its tested scope.

The adapted drafter implementation retains the upstream MIT notice in
[`licenses/dflash-MIT.txt`](../../../licenses/dflash-MIT.txt).

Unsupported requests are rejected explicitly rather than falling back with the
external drafter still loaded. Disable `dflash2_model` for sampling, multiple
sequences/hypotheses, image inputs, attention output, target prefixes or decode
constraints. The normal native-MTP fallback behaviour is unchanged.

## Measure variation across processes

Repeated requests in one process share model state and warmed kernels. Use
the sweep to measure how much warmed throughput changes across independent
process launches. From the repository root, set the checkpoint paths,
revisions, and compile environment as in the pinned comparison, then run:

```bash
python recipes/qwen38/dflash2_sweep.py \
  --model checkpoints/qwen38-int4 --target-origin "$target@$target_rev" \
  --drafter checkpoints/qwen38-dflash2 --drafter-origin "$drafter@$drafter_rev" \
  --block-sizes 8 10 --processes 3 --repeats 3 --output-dir runs/dflash2-sweep
```

Each block size runs once per round and the starting block rotates between
rounds. For blocks 8 and 10, the first two rounds run 8 → 10 and 10 → 8.
Only one child uses the GPU at a time. Each process loads the model and
warms up before measuring three requests. Processes inherit the environment
and may reuse compiler caches.

The sweep writes one full benchmark JSON per process. Its `summary.json`
records launch order and the **min, median, and max of the process medians**
for each block size. Use a new output directory for each sweep. If a
process fails, the command exits and leaves any completed child reports
for diagnosis.

## Find idle gaps in the decode graph

To profile an exclusive GPU, start from the checkpoint paths, revisions, and
`common` array under [Reproduce the pinned code comparison](#reproduce-the-pinned-code-comparison).
Capture a warmed request separately from the unprofiled throughput runs:

```bash
mkdir -p runs
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --output=runs/dflash2-trace \
  python recipes/qwen38/dflash2.py "${common[@]}" --mode dflash2 \
  --drafter checkpoints/qwen38-dflash2 --drafter-origin "$drafter@$drafter_rev" \
  --drafter-quantization int8 --block-size 10 --repeats 1 --trace-cycles \
  --output runs/dflash2-profiled.json
nsys export --type=sqlite --output=runs/dflash2-trace.sqlite runs/dflash2-trace.nsys-rep
python recipes/qwen38/dflash2_trace.py runs/dflash2-trace.sqlite \
  --benchmark-report runs/dflash2-profiled.json --output runs/dflash2-idle.json
```

The analyzer writes an enriched copy of the profiled benchmark JSON with a
`gpu_trace` section. It matches launch correlations inside the measured NVTX ranges to GPU
timestamps. Each round spans its first through last attributed GPU activity.
Busy time is the union of recorded kernel, copy, and memset intervals in that
CUDA context. Idle time is the uncovered span. The report gives gap count,
p50, p95, and the maximum gap with its trace timestamps inside each round. It reports between-round idle
separately. Draft, verify, and commit include kernel counts and the union of
kernel durations for each annotated phase. Phase totals can overlap and omit
work launched outside those three phase ranges.

These are gaps in the recorded CUDA context. Other GPU workloads, unrecorded
activity, and profiling overhead can affect the result. A busy span can still
be bandwidth-bound or have low occupancy. Keep the same checkpoint, prompt,
compiler settings, and capture options when comparing traces, and validate any
speedup in an unprofiled run.
