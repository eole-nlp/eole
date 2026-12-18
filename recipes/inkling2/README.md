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


On Blackwell, graph decode and verification blocks up to 16 tokens use
split relative attention by default. Single-token decode also fuses KV updates.
Set `--legacy-relative-attention` (or
`relative_attention_backend="default"`) to use the reference attention path.
Visits with fixed caches above 8,192 positions use the reference attention
path automatically. The fused backend retains FP32 probabilities through its value reduction, which can change greedy output.

Decode has no vLLM dependency. On Hopper/Blackwell, the native kernels in
`eole/triton/looped_decode.py` provide routing, block-float expert projections
with softcapped SwiGLU, and small-batch BF16 dense projections. The supporting
normalization, convolution and gate kernels live in `looped_decoder.py`;
the split relative-attention kernel lives in `relative_attention.py`.

DSpark uses a separate fixed-buffer graph for the complete drafter, including
committed context updates and sequential recurrent sampling. The affine
recurrent vocabulary correction is folded once at model load, including its
bias. Context caches contain committed target features only; rejected
proposals never enter them. Target convolution histories are committed with
one batched copy kernel. CPU and non-graph execution retain an eager path.
The generation log reports whether both drafter and verifier graphs captured.

## Native FP4 experts on Blackwell

Use `--native-fp4` on an SM120/121 GPU (RTX 5090 or compatible RTX Blackwell)
to execute NVFP4 expert projections with native block-scaled E2M1 matrix
instructions:

```bash
EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 PYTHONPATH=. \
  python recipes/inkling2/predict.py --model /path/to/Inkling-2-Mini-eole \
    --native-fp4 --dspark --draft-tokens 7 --max-new-tokens 2048 \
    "Write a Python command-line tool with tests."
```

For a `PredictConfig` or YAML, set `block_float_expert_backend: native_fp4`.
The default remains `weight_only`. The native backend requires BF16 compute,
CUDA SM120/121, and Eole's existing routing extension. It needs no additional
weights, vLLM installation, or new C++ extension build. Triton compiles new
kernel shapes on first use; compile modes 0 and 2 support CUDA graph replay.

The 20 physical NVFP4 expert layers use W4A4 arithmetic: input and intermediate
activations are quantized with the reference fouroversix-MAE scale selection,
with an outer scale per row and E4M3 scales per 16 values. Routed tokens are
grouped on the GPU for both expert projections. The four physical MXFP8 layers
retain their weight-only BF16 activation path. Dense projections, vocabulary
weights and KV precision retain their existing settings.

Activation quantization changes the target computation, so generated text and
draft acceptance can differ from `weight_only`; no end-to-end quality score is
claimed. The tests compare against independently dequantized W4A4 arithmetic,
including zero rows, partial tiles, routing and graph replay with changed inputs.
The quantization helpers are adapted from vLLM under Apache-2.0; the license is
included in the source and package metadata.

## RTX 5090 benchmark

Measured November 30, 2026 with the official mixed NVFP4/MXFP8 checkpoint,
native BF16 vocabulary weights, PyTorch 2.15.0+cu132, Triton 3.9.0, compile
mode 0, `TRITON_DEFAULT_FP_FUSION=1`, and batch-one greedy decoding.

The benchmark reuses the code, English and translation message bundles from
[`mtp-sampling-fixtures.json`](../qwen38/mtp-sampling-fixtures.json), preserving
system/user messages and rendering Inkling's template with reasoning effort
`none`. Each setting uses a fresh engine, a 128-token warmup per fixture,
a 2,048-token output cap and three measured repetitions. Values are median
decode tokens/s, excluding prefill and the first output token. Request-local
graph capture remains inside the decode interval; phase-event profiling is off.

| Expert backend | Mode | Code tok/s | English tok/s | Translation tok/s |
| --- | --- | ---: | ---: | ---: |
| Weight-only (default) | Plain | 143.1 | 143.5 | 143.5 |
| Native FP4 | Plain | 138.2 | 137.7 | 137.8 |
| Weight-only (default) | DSpark, 7 drafts | 131.0 | 123.3 | 117.2 |
| Native FP4 | DSpark, 7 drafts | 176.3 | 197.6 | 187.2 |

Compared with the earlier native-FP4 seven-draft results (104.5 / 113.7 /
113.5 tok/s), the current medians improve by approximately 69% / 74% / 65%.
Native FP4 plus DSpark is faster than plain decoding on these fixtures;
weight-only DSpark remains slower. Plain throughput stays close to the earlier
baseline (about 143–145 tok/s).

Generated continuations and acceptance vary between runs. Native-FP4 code
runs ranged from 162.8 to 204.7 tok/s; the table reports the median, not the
best run. Folding and BF16 reduction order can change proposals, while W4A4
also changes the target computation. These are speed measurements without
an end-to-end quality or bit-identical-output claim.

| Seven-draft backend | Code acceptance | English acceptance | Translation acceptance |
| --- | ---: | ---: | ---: |
| Weight-only | 36.5% | 33.5% | 31.3% |
| Native FP4 | 27.8% | 34.2% | 32.4% |

Acceptance is the median fraction of proposed tokens accepted. All 36 measured
requests completed. JSON reports retain per-request tokens, timing, generated
text, acceptance, peak allocated VRAM, fixture hashes and runtime metadata.

```bash
for mode in plain dspark7; do
  EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 TRITON_DEFAULT_FP_FUSION=1 PYTHONPATH=. \
    python recipes/inkling2/benchmark.py --model /path/to/Inkling-2-Mini-eole \
      --mode "$mode" --output "/tmp/inkling-benchmark/$mode.json"
done
```

Repeat with `--native-fp4` and a different output directory for the native rows.
`--mode dspark3` is also supported. The configured context limit is 64,000,
but Inkling bounds actual per-visit cache allocation to prompt plus output
budget. It does not allocate a full fixed 64K cache as Qwen does. Model,
tokenizer and vocabulary-head differences also apply when comparing these
results with Qwen's front-page table, which uses INT8 vocabulary heads.

### Correctness and performance checks

Tests check the folded affine bias and storage precision, fixed-buffer drafting
against eager proposals through partial appends and sliding-window wraparound,
and graph reuse after request reset. Multi-token relative attention is compared
against independently constructed scores, including strided projections and
ring caches. Target graph replay and accepted-state commits cover both
weight-only and native FP4 verification.

On the shared code fixture, a separate vLLM reference measured 175.2 tok/s
plain and 301.7 tok/s with seven drafts, using BF16 KV and the same official
checkpoint. Eole is closer after these changes but remains slower. These
figures compare the same workload, not identical generated continuations.

A separate Nsight Systems trace of warmed 2,048-token code requests measures
full eight-input speculative cycles. Times below are sums of GPU kernel
execution, except the explicitly identified gaps; profiler overhead applies.

| Cost per cycle | Eole, native FP4 | vLLM |
| --- | ---: | ---: |
| Target plus vocabulary kernels | 12.30 ms | 9.00 ms |
| Drafter/context kernels | 2.41 ms | 1.56 ms |
| Commit/other kernels | 0.05 ms | 0.09 ms |
| Time outside kernel execution | 1.76 ms | 0.21 ms |
| Total cycle interval | 16.53 ms | 10.86 ms |

The NVFP4 expert matrix products themselves are approximately matched
(3.90 versus 3.88 ms/cycle). Remaining differences are in the target's other
operations and graph scheduling, plus the drafter. The gaps above are not all
CPU execution time. These cycle measurements complement throughput because
acceptance and generated continuations differ.

Validation: 1,007 CPU tests run, 116 skipped, no failures; 78 focused GPU tests
passed on RTX 5090, with the final 19 Inkling/DSpark tests repeated after the
last safety checks. No CUDA extension rebuild is required.
