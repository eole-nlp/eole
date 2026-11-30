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
| Weight-only (default) | Plain | **145.2** | **144.5** | **144.9** |
| Native FP4 | Plain | 138.7 | 140.2 | 140.0 |
| Weight-only (default) | DSpark, 7 drafts | 90.4 | 105.6 | 91.7 |
| Native FP4 | DSpark, 7 drafts | **104.5** | **113.7** | **113.5** |

Native FP4 improves seven-draft throughput by 15.5%, 7.7% and 23.8%,
respectively, but does not yet beat plain decoding. Plain throughput decreases
by 3–4.5%, so weight-only remains the default. Native FP4 adds activation
quantization and changes generated continuations; these are end-to-end
throughput measurements, not an output-equivalence or quality evaluation.

| Seven-draft backend | Code acceptance | English acceptance | Translation acceptance |
| --- | ---: | ---: | ---: |
| Weight-only | 31.9% | 40.4% | 33.4% |
| Native FP4 | 26.9% | 28.0% | 27.9% |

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

A matched fixed-block RTX 5090 microprofile uses 80 synthetic prefix tokens,
336 cache positions and 12 warmed graph replays, committing two inputs per
replay. It isolates target verification plus commit from the drafter and
vocabulary projection.

| Verification width | Weight-only | Native FP4 | Reduction |
| --- | ---: | ---: | ---: |
| 4 tokens | 15.48 ms | 11.59 ms | 25.2% |
| 8 tokens | 23.49 ms | 13.05 ms | 44.4% |

Dense BF16 projections,
attention and the four MXFP8 expert layers remain on their existing paths.

As an independent check on the same code prompt and official checkpoint,
the isolated vLLM reference with seven drafts accepted 32–37% of proposals
and decoded at 305–331 tok/s in two 2,048-token requests. Eole's earlier
seven-draft code acceptance was 30.7%. Different target kernel arithmetic and
continuations prevent an exact per-token comparison, but modest acceptance
alone does not account for Eole's verifier cost.
