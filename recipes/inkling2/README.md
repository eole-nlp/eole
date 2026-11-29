# Inkling 2 Mini text and image inference

Eole runs [Thinking Machines’ Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
through the shared transformer decoder and vision encoder. The decoder visits
the central 12 of its 24 physical layers three times. Each of the 48 visits
maintains its own attention and convolution state.

## Download and run

Run these commands from the Eole checkout. The target checkpoint takes about
19 GiB on disk and uses NVFP4 and MXFP8 experts with BF16 dense weights.
The optional DSpark drafter adds about 607 MiB.

```bash
hf download thinkingmachines/Inkling-2-Mini \
  --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 \
  --local-dir /path/to/Inkling-2-Mini \
  config.json generation_config.json model.safetensors.index.json \
  model-00001-of-00001.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json chat_template.jinja mtp.safetensors

EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 PYTHONPATH=. \
  python recipes/inkling2/predict.py --model /path/to/Inkling-2-Mini \
    --max-new-tokens 128 "What is the capital of France? Reply with only the city name."
```

Add `--image /path/to/photo.jpg` for an image prompt. Repeat `--image` to
attach multiple images in order.

```bash
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 PYTHONPATH=. \
  python recipes/inkling2/predict.py --model /path/to/Inkling-2-Mini \
    --image /path/to/photo.jpg "Describe the photo in one sentence."
```

The script renders the chat template, calls `InferenceEnginePY.infer_list()`,
and reports Eole’s timings. Use `--gpu 1` to select the second visible GPU.
For scripting, use the same `PredictConfig`. Set `data_type="image"` and pass
a dictionary with `text` and `images` to `infer_list()` for an image prompt.
The keys of `images` correspond to placeholders such as `{image0}` in the
rendered prompt.

## Try DSpark speculative decoding

Add `--dspark` to either example, or set `dspark=True` in `PredictConfig`.
Eole loads the bundled `mtp.safetensors` and verifies up to seven proposals
per block. Use `--draft-tokens 3` to cap the proposal count at three.
DSpark supports unconstrained greedy decoding for a single sequence.
With compile mode `0` or `2` on NVIDIA SM89 or newer and the Eole CUDA
extension, the target verifier captures full blocks. The first two
blocks warm up the kernels and capture occurs on the third. Shortened
blocks at the output limit execute eagerly. DSpark throughput depends
on draft acceptance and the cost of running several tokens through the
target's routed experts.

## Convert to an Eole checkpoint

Conversion preserves the source tensor dtypes and packed expert weights. It
converts the vision encoder and projector along with the text decoder and
copies the separate `mtp.safetensors` when present.

```bash
eole convert HF --model_dir /path/to/Inkling-2-Mini --output /path/to/Inkling-2-Mini-eole
```

Use the converted directory as `--model` in the examples. If you have an
earlier text-only conversion, convert the original checkpoint into a new
directory to get the vision encoder.

## Runtime details

This recipe runs one unpadded sequence on one device with `batch_size=1`,
`beam_size=1`, and native KV cache precision. Continuous batching and
persistent prefix caching are unavailable. Longer inputs need additional
GPU memory.

On NVIDIA GPUs with compute capability 8.9 or newer, BF16 inference with
the Eole CUDA extension groups prompt tokens by expert on the GPU and
reads NVFP4 and MXFP8 weights directly during prefill. It uses 512-token
chunks by default. The PyTorch fallback dequantizes selected expert
weights and uses 128-token chunks. Set `prefill_chunk_size` in
`PredictConfig` to override the default.

For plain decode, `EOLE_TORCH_COMPILE=1` with mode `0` or `2` enables packed
expert kernels and CUDA graph replay on those GPUs. The graph warms on the
first two decode steps and captures on the third. New Triton kernel shapes
can add first-use latency. Different reduction orders across execution
paths can change greedy output.


On Blackwell, single-token graph decode uses fused KV updates and split
relative attention by default. Set `--legacy-relative-attention` (or
`relative_attention_backend="default"`) to use the reference attention path.
Fixed caches above 8,192 positions and multi-token verification use the
reference attention path automatically. The fused backend retains FP32
probabilities through its value reduction, which can change greedy output.

Decode has no vLLM dependency. On Hopper/Blackwell, the native kernels in
`eole/triton/looped_decode.py` provide routing, block-float expert projections
with softcapped SwiGLU, and small-batch BF16 dense projections. The supporting
normalization, convolution and gate kernels live in `looped_decoder.py`;
the split relative-attention kernel lives in `relative_attention.py`.

## RTX 5090 benchmark

Measurement snapshot: `a17c0402` (before the later short-block expert optimization).

Measured November 29, 2026 with the official mixed NVFP4/MXFP8 checkpoint
converted to Eole, a native BF16 vocabulary head, PyTorch 2.15.0+cu132,
Triton 3.9.0, compile mode 0, and one sequence. Every setting used the prompt
"Generate a 500 word text talking about George Orwell.", reasoning effort
`none`, and a 2,048-token output limit. Each setting ran in a fresh process
with three consecutive requests on the same engine.

| Setting | First-request decode tok/s | Warmed requests, tok/s | Mean warmed tok/s | Warmed draft acceptance |
| --- | ---: | ---: | ---: | ---: |
| Plain, reference attention | 118.5 | 121.5 / 120.7 | 121.1 | — |
| Plain, fused attention (default) | 143.1 | 148.1 / 147.5 | **147.8** | — |
| DSpark, 3 drafts | 54.7 | 57.9 / 57.8 | 57.9 | 23.9% |
| DSpark, 7 drafts | 46.1 | 48.1 / 48.0 | 48.1 | 10.7% |

Decode throughput uses Eole's first-to-last-token interval and excludes
prefill and model loading. The first request includes decode graph warmup
and capture, but uses an existing local Triton kernel cache; it is not a
measurement of first-ever compilation. Warmed prefill was 0.13–0.16 s for
this short prompt. The default fused path was about 22% faster than reference
attention. DSpark's low acceptance and verification cost made it slower
than plain decoding on this workload; other prompts can behave differently.

The plain runs generated 1,056–1,436 decode tokens; DSpark generated 1,125
with three drafts and 1,242 with seven. BF16 reductions and atomic routing
can produce different greedy continuations, including between repeated
requests. These results measure throughput, not output equivalence or a
quality evaluation. The tests compare kernel/reference math, distributions,
ring wraparound, and speculative state commits within numerical tolerances.

To reproduce the repeated-request measurement, run from the checkout:

```bash
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 PYTHONPATH=. \
  python recipes/inkling2/predict.py --model /path/to/Inkling-2-Mini-eole \
    --repeat 3 --max-new-tokens 2048 \
    "Generate a 500 word text talking about George Orwell."
```

Add `--legacy-relative-attention` for the reference row, or `--dspark
--draft-tokens 3` / `--dspark --draft-tokens 7` for the speculative rows.
All rows use native BF16 vocabulary weights; no INT8/INT4 head quantization
is applied. The native expert checkpoint formats remain NVFP4/MXFP8.


### Shared code, English and translation fixtures

The benchmark runner reuses all three message bundles from
[`mtp-sampling-fixtures.json`](../qwen38/mtp-sampling-fixtures.json): Python
photo-archive tooling, an English mystery, and Chinese-to-English translation.
System and user messages are preserved and rendered with Inkling's own chat
template, with reasoning effort `none`.

It matches the Qwen front-page benchmark's batch-one greedy selection,
64,000-token configured context limit, 2,048-token output cap,
`TRITON_DEFAULT_FP_FUSION=1`, 128-token warmup per fixture, and three measured
repetitions. Medians exclude prefill and the first output token; request-local
graph capture remains inside decode timing. Speculative phase-event profiling
is disabled, matching the Qwen benchmark. The earlier Orwell diagnostic table
had phase profiling enabled.

| Mode | Code tok/s | English tok/s | Translation tok/s |
| --- | ---: | ---: | ---: |
| Plain, fused attention (default) | 148.8 | 147.9 | 147.6 |
| DSpark, 3 drafts | 83.5 | 99.1 | 86.6 |
| DSpark, 7 drafts | 85.5 | 105.3 | 73.1 |

| DSpark proposals | Code acceptance | English acceptance | Translation acceptance |
| --- | ---: | ---: | ---: |
| DSpark, 3 drafts | 49.1% | 64.5% | 51.7% |
| DSpark, 7 drafts | 30.7% | 41.8% | 24.6% |

Acceptance is the fraction of proposed draft tokens accepted, median over
three runs. Plain decoding was faster on all three fixtures. Seven proposals
helped code and English slightly relative to three, but hurt translation.
These are execution-speed measurements, not a quality evaluation.
All code and English runs reached the output cap; translation runs generated
1,659–2,047 decode tokens, excluding the first. Peak allocated VRAM was
18.55–18.68 GiB for plain decoding and 19.17–19.31 GiB for DSpark.

Inkling bounds its actual per-visit cache allocation to the prompt plus output
budget, within the configured context limit. Setting 64,000 therefore does not
force a 64K cache allocation as in Qwen's fixed-cache path. Inkling also keeps
its BF16 vocabulary head; the Qwen front-page table uses INT8 vocabulary heads.
The models, tokenizers and speculative architectures differ, so these tables
compare throughput on shared workloads rather than model quality or identical
execution paths.

Run all three decode modes from the checkout:

```bash
for mode in plain dspark3 dspark7; do
  EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 TRITON_DEFAULT_FP_FUSION=1 PYTHONPATH=. \
    python recipes/inkling2/benchmark.py --model /path/to/Inkling-2-Mini-eole \
      --mode "$mode" --output "/tmp/inkling-benchmark/$mode.json"
done
```

The JSON reports store every repetition's token count, decode time, acceptance,
peak allocated GPU memory, and generated text, plus environment and fixture
metadata. They are written to the selected output directory and are not bundled
with the recipe.


### Verifier audit

A controlled comparison of the recurrent draft head against the reference's
folded-head kernels produced identical proposals for 281/281 sampled tokens.
A reconstruction using reference-style feature mixing and residual normalization
agreed on approximately 97–99% of sampled proposals. This is not a universal
bit-exactness guarantee. Target block verification and sequential evaluation
from identical caches changed 3 greedy decisions in 128 sampled positions;
BF16 kernel/reduction differences remain observable.

The audit corrected an intermediate BF16 round in DFlare feature mixing:
weighted target features and their RMS normalization now stay FP32 until the
projection input. Tests also cover graph replay and partial state commits at
four- and eight-token verification widths, retaining the independent PyTorch
comparison at width three.

A fixed-block RTX 5090 microprofile (80 synthetic prefix tokens, 336 cache
positions, 12 warmed graph replays, committing two inputs per replay) measured
target verification plus commit at 15.9 ms for four tokens and 24.3 ms for eight. Expert gate/up and down projections
occupied 6.4/12.7 ms of GPU time respectively. The current expert kernels unpack
FP4 weights into BF16 and run BF16 matrix products; short verification blocks
repeat these kernels per token. Native FP4 batched expert multiplication is the
next performance target. The precision correction alone does not establish a
throughput gain.

As an independent check on the same code prompt and official checkpoint,
the isolated vLLM reference with seven drafts accepted 32–37% of proposals
and decoded at 305–331 tok/s in two 2,048-token requests. Eole's earlier
seven-draft code acceptance was 30.7%. Different target kernel arithmetic and
continuations prevent an exact per-token comparison, but modest acceptance
alone does not account for Eole's verifier cost.
