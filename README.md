# EOLE

[![Documentation](https://img.shields.io/badge/docs-latest-blue.svg)](https://eole-nlp.github.io/eole/)

Eole is an open language modeling toolkit built on PyTorch, originally spun off
from OpenNMT-py. Train, fine-tune, evaluate, and serve encoder, decoder, and
encoder-decoder models in a compact, modular codebase built for experimentation.

Use it for language generation, machine translation, neural translation scoring,
vision and OCR, and speech recognition. Bring supported Hugging Face checkpoints
or train your own architecture.

## Start here

Browse the [documentation website](https://eole-nlp.github.io/eole/) or pick a workflow below.

### Choose your workflow

| I want to… | Start here |
|---|---|
| Use Eole in a browser | [Run the workspace locally or on RunPod](#a-local-workspace-included) |
| Run a model from the CLI or serve an API | [Direct Hugging Face inference](recipes/hf/README.md) · [Small chat API](#quickstart-serve-a-small-chat-model) |
| Train or fine-tune a model | [Python training and resume](recipes/wmt17/python.md) · [CPU translation tutorial](#try-eole-on-cpu) · [Qwen LoRA](recipes/finetuning/README.md) |
| Build a 350M language model on one GPU | [Pretrain and evaluate](recipes/fineweb-edu-and-more/README.md) · [Fine-tune on conversations](recipes/fineweb-edu-and-more/SFT.md) |
| Transcribe audio, generate text or score translations | [Python pipeline examples](recipes/python-pipelines.md) |
| Translate and score text in Python | [Batch translation, document review and speech subtitles](recipes/translation/python.md) · [Multi-GPU](recipes/translation/python.md#translate-on-multiple-gpus) |
| Estimate translation quality | [Native COMET and XCOMET-XXL](recipes/scoring/comet26/README.md#score-translations-with-native-eole) |

Use the [model and hardware guide](docs/model-compatibility.md) to choose a
checkpoint for chat, translation, scoring, OCR, or speech. The
[recipe index](recipes/README.md) covers advanced serving, evaluation, and more
models.

The CPU and chat API quickstarts below use configs and fixtures from a source
checkout. If you installed Eole from a wheel, get the source for that version.

### Try Eole on CPU

Follow the [small translation tutorial](recipes/wmt17/README.md#run-the-small-example-on-cpu)
to build a vocabulary, train a tiny English–German Transformer, and translate
two sentences with the saved checkpoint. The example uses bundled data.

For faster FP32 CPU prediction on supported machines, try
`eole predict --cpu_backend onednn --compute_dtype fp32` with your usual
model and input arguments and no GPU ranks. This optional backend uses
the system oneDNN shared library for dense linear projections. PyTorch
remains the default. See the [setup and CPU measurements](benchmarks/genai/README.md#use-onednn-in-eole).

### Quickstart: serve a small chat model

Use an NVIDIA GPU and a Python environment with [compatible CUDA-enabled
PyTorch](#installation). This example uses PyTorch attention and the Qwen3.5-0.8B checkpoint
from Hugging Face. The first run downloads the weights and writes a converted
checkpoint under `models/`.

```bash
git clone https://github.com/eole-nlp/eole
cd eole
EOLE_SKIP_CUDA_BUILD=1 python -m pip install -e .
export EOLE_MODEL_DIR="$PWD/models"
mkdir -p "$EOLE_MODEL_DIR"
eole convert HF --model_dir Qwen/Qwen3.5-0.8B \
  --output "$EOLE_MODEL_DIR/qwen3.5-0.8B"
eole serve -c recipes/server/serve.example.yaml --check-config &&
eole serve -c recipes/server/serve.example.yaml --host 127.0.0.1
```

The configuration check verifies the checkpoint path and local runtime requirements
without loading weights. In a second terminal, wait for the preloaded model and
send a request.

```bash
curl --fail --silent --show-error --retry 60 --retry-delay 2 --retry-connrefused \
  http://127.0.0.1:5000/ready &&
curl --fail-with-body http://127.0.0.1:5000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-0.8B","messages":[{"role":"user","content":"Explain machine translation in one sentence."}],"max_tokens":128,"temperature":0}'
```

The response contains the generated text in `choices[0].message.content`.
Interactive API documentation is available at `http://127.0.0.1:5000/docs`.
See the server recipe for [quickstart troubleshooting](recipes/server/README.md#troubleshoot-the-quickstart)
and [examples for the supported APIs](recipes/server/README.md#openai-style-chat).
See [operating the inference API](recipes/server/operations.md) for admission limits, deadlines, monitoring and graceful shutdown.

## A local workspace, included

Chat with text and images, translate documents, extract OCR Markdown, and ask
questions over a local document collection. Watch GPU usage and run a warmed
benchmark from the bundled browser UI, with no frontend build step.

- **On your own GPU:** [Run the workspace locally](recipes/ui/README.md)
  or [start from Docker](docs/docker.md#quick-start-run-the-workspace-locally).
- **On a rented GPU:** Follow the [RunPod quickstart](recipes/runpod/README.md)
  to launch the authenticated workspace with Chat, Translate, and Documents
  (OCR) preconfigured. Create the password secret and attach the required
  250 GB model volume before deploying.

[![Deploy on RunPod](https://img.shields.io/badge/RunPod-Deploy%20Eole-673AB7?style=for-the-badge)](https://console.runpod.io/deploy?template=e9e19ozt9c&type=gpu)

![Eole workspace: Chat, Translate, Documents (OCR), Knowledge (RAG), Monitor and Benchmark](recipes/ui/images/showcase.gif)

[Watch the 39-second MP4 tour](recipes/ui/images/showcase.mp4) ·
[Chat workspace](recipes/ui/README.md) ·
[Hy-MT2 translation workspace](recipes/translation/README.md) ·
[Knowledge (RAG)](recipes/rag/README.md)

The edited tour uses real local results: RedHat Qwen3.8-27B INT4 for visual chat,
RAG answers and benchmarking, Hy-MT2-7B for translation, and DeepSeek-OCR for
page extraction. The complete workspace menu stays visible. Model loading and
compilation waits are omitted; the displayed generation measurements come from
Eole's inference worker on an RTX 5090. Benchmark numbers measure post-first-token
decode speed and depend on the prompt, settings and hardware.

## Qwen3.8-27B speculative decoding

DFlash2 delivered **3.4× the greedy decode throughput** on the code workload.
Measured on one **RTX 5090** with the RedHat Qwen3.8-27B INT4 target, shared
INT8 vocabulary heads. DFlash2 uses seven draft tokens unless specified;
native MTP uses three draft tokens:

| Decoding mode | Code tok/s | English tok/s | Translation tok/s |
| --- | ---: | ---: | ---: |
| Ordinary greedy | 85.9 | 85.7 | 85.3 |
| Native MTP, 3 drafts | 191.1 | 136.9 | 180.2 |
| DFlash2, BF16 drafter | 221.7 | 139.3 | 208.4 |
| DFlash2, INT8 drafter with packed projections | 252.2 | 139.0 | 217.3 |
| DFlash2, INT8 drafter, 9 draft tokens | **289.8** | **152.9** | **256.7** |

Median warmed decode throughput over three runs per fixture; batch-one greedy,
64,000-token context capacity, 2,048-token output cap. Speed depends on proposal
acceptance and workload. See the [recipe](recipes/qwen38/dflash2/README.md) for
settings, supported scope and numerical limitations. All rows were rerun with
PyTorch 2.15.0 / Triton 3.9.0 and `TRITON_DEFAULT_FP_FUSION=1`.
See the [block-size sweep](recipes/qwen38/dflash2/README.md#block-size-sweep)
for the comparison of six through ten draft tokens. The recipe includes
[commands and JSON reports for a pinned code comparison](recipes/qwen38/dflash2/README.md#reproduce-the-pinned-code-comparison).

DFlash2 output is not guaranteed bit-identical to single-token decoding; these
speed measurements are not a model-quality evaluation.

## Highlights in 0.7.5

- [Resume indexed text training](recipes/wmt17/README.md#resume-an-indexed-run) with multiple data workers and compare [Muon and AdamW on WMT17](recipes/wmt17/muon.md).
- [Fine-tune Cohere Transcribe 2 or Nano](recipes/cohere_asr_v2/README.md#fine-tune-on-paired-audio-and-text) and [time words with Wav2Vec2](recipes/wav2vec2/README.md).
- [Dictate messages and translation input](recipes/ui/README.md#dictation-in-chat-and-translate) with a local speech model.
- Check the [upgrade notes](CHANGELOG.md#upgrading-from-074) for the PyTorch 2.15 minimum, compilation settings and checkpoint recovery.

## Highlights in 0.7.4

- [Pretrain a 350M hybrid decoder](recipes/fineweb-edu-and-more/README.md), evaluate held-out data and resume a packed token stream.
- [Fine-tune on conversations](recipes/fineweb-edu-and-more/SFT.md) with loss on the final answer or all assistant turns.
- [Train with preferences or rewards](recipes/rl/README.md) using DPO, REINFORCE or GRPO. Compare [GRPO and supervised training on GSM8K](recipes/rl/gsm/README.md).
- Read the [upgrade notes](CHANGELOG.md#upgrading-from-073) before continuing a decoder-only training run.

## Highlights in 0.7.3

- [Translate and score documents](recipes/translation/python.md) or [train and resume a model](recipes/wmt17/python.md) directly from Python, including on multiple GPUs.
- [Set serving limits and deadlines](recipes/server/operations.md) and monitor traffic. Decoding overrides now apply only to the current request.
- Follow the [annotated Transformer and Eole courses](docs/courses/README.md) with runnable examples.
- Before resuming training, read the [checkpoint and REINFORCE upgrade notes](CHANGELOG.md#upgrading-from-072).

## Highlights in 0.7.2

- Transcribe audio with [Cohere Transcribe 2 and Nano](recipes/cohere_asr_v2/README.md) or [align an existing transcript](recipes/cohere_asr_v2/README.md#align-an-existing-transcript) to get word timestamps.
- [Batch Whisper files](recipes/whisper/README.md#batching-audio-files) and compare [throughput, memory use and word error rate](benchmarks/audio/README.md#whisper-results-on-rtx-5090) with CTranslate2.
- Try [oneDNN for FP32 CPU prediction](benchmarks/genai/README.md#use-onednn-in-eole) or keep the default PyTorch backend.
- Set `adjust_corpus_weights: true` under `training` to account for filtered examples. You can also load checkpoints from compiled training without `torch.compile`.
- [Pin a Hub checkpoint](recipes/hf/README.md#pin-a-checkpoint) by commit SHA and [limit pending requests](recipes/server/README.md#limit-pending-requests) per model. See the [0.7.2 release notes](CHANGELOG.md#072) for checkpoint recovery and cache changes.

## Highlights in 0.7.1

- Install the lean core with `pip install eole` or use `pip install "eole[all]"` for every optional feature. See the [migration notes](CHANGELOG.md#071).
- Run `eole doctor` to check your installation, CUDA kernels, and optional backends.
- Try [TranslateGemma 4B](recipes/translategemma/README.md) or [rerank translation candidates](recipes/scoring/README.md#rerank-translation-candidates-during-file-prediction) with batched quality estimation.

## Highlights in 0.7.0

- Start with the redesigned [documentation](https://eole-nlp.github.io/eole/), with CPU and NVIDIA quickstarts and guides for the [local workspace](recipes/ui/README.md) and [RunPod deployment](recipes/runpod/README.md).
- Estimate translation quality with the native [COMET-26 recipe](recipes/scoring/comet26/README.md) and the [XCOMET-XXL WMT26 checkpoint](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16).
- Run [Qwen4 NVFP4](recipes/qwen4/README.md) on Blackwell or try [Inkling 2 Mini](recipes/inkling2/README.md) for text and vision.
- Reproduce the [DFlash2 code comparison](recipes/qwen38/dflash2/README.md#reproduce-the-pinned-code-comparison) from pinned JSON results and measure throughput spread across independent processes.

Eole supports **PyTorch >= 2.15.0 and < 2.17**. The default [Docker image](docs/docker.md)
uses PyTorch 2.15.0 with CUDA 13.2.1. See the [changelog](CHANGELOG.md#072) for release details.

## Features

- **Training and fine-tuning:** Transformer encoder, decoder, and encoder-decoder
  architectures, RNN encoder-decoder models, LoRA, quantized fine-tuning, dynamic
  data transforms, tensor parallelism, and mixed or pure BF16 training.
- **Efficient inference:** FlashAttention KV caching, CUDA and Triton kernels,
  fused projections, quantized dense and MoE inference, chunked prefill, prefix
  caching, and optional `torch.compile` / CUDA graphs. Availability depends on
  model, hardware, installed kernels, and configuration.
- **Multi-token prediction:** Auxiliary MTP heads for decoder-only training and
  native speculative decoding for compatible checkpoints, including Qwen3.8-27B.
  The Qwen recipe covers standalone greedy decoding and sampling.
- **Serving:** FastAPI server with native inference, OpenAI-style Chat and Responses,
  and Anthropic-style Messages. The dedicated Responses backend supports continuous
  greedy text serving with optional MTP, DFlash2, and FP8 target KV.
- **Evaluation:** BLEU, chrF, TER, perplexity, native COMET/KIWI/XCOMET and MetricX
  scorers, custom scorer modules, and scorer-based early stopping.
- **Reinforcement learning:** [REINFORCE](recipes/rl/README.md) for encoder-decoder models with registered scorer rewards,
  batch-mean baselines, and an optional frozen reference-model KL penalty.
  DPO, GRPO, and PPO are planned, not implemented.

## Supported Hugging Face model families

See the [model and hardware guide](docs/model-compatibility.md) for exact
checkpoint IDs, loading steps, and the evidence behind each example.

| Family / task | Examples and notes |
|---|---|
| Qwen | Qwen, Qwen2, Qwen3 (including MoE); Qwen3.5 text/vision; Qwen3.8-27B with MTP |
| Gemma | [Gemma 3 text quickstart](recipes/gemma3/README.md), Gemma 3 vision, and Gemma 4 support |
| Mistral | Mistral, Mixtral, Mathstral, and supported multimodal / Ministral variants |
| Llama and Phi | Llama3.x and Phi2/3 |
| Translation | [Hy-MT2-7B](recipes/translation/README.md) is the local workspace default. See also [NLLB](recipes/nllb/README.md). |
| OCR and vision | HunyuanOCR, DeepSeek-OCR, Pixtral, and supported vision-language checkpoints |
| Speech | Whisper, [Cohere Transcribe 2 and Nano](recipes/cohere_asr_v2/README.md), [Wav2Vec2](recipes/wav2vec2/README.md), [Silero VAD](recipes/silero_vad/README.md) |
| Translation scoring | COMET, COMET-KIWI, XCOMET, MetricX, and MetricX-QE |

Support is architecture-specific; this table does not imply every checkpoint,
quantization format, or modality in a family is supported. Consult the relevant
recipe and converter for the exact configuration. Supported HF checkpoints can
also be used [directly for inference](recipes/hf/README.md); conversion creates a reusable Eole artifact.

## Performance and reproducibility

See the [inference benchmarks](https://github.com/eole-nlp/eole/blob/main/benchmarks/genai/README.md) for Gemma 3 1B GPU and CPU results and reproduction scripts, and the [compilation guide](https://github.com/eole-nlp/eole/blob/main/docs/TORCHCOMPILE_README.md) for
`torch.compile` configuration. Separate compilation/warmup from repeated warm
runs. Throughput depends on model, precision, prompt length, generation length,
and batch size; benchmark results are not a universal ranking of engines.

The [MTP recipe](recipes/qwen38/README.md) includes a baseline comparison and
acceptance diagnostics. GPU speedup and production BF16/quantized token parity
must be measured on the chosen checkpoint.

## Installation

### From a wheel

The default install is CPU-complete: training on local corpora, prediction,
checkpoint conversion, and serving all work out of the box.

```bash
python -m pip install eole
```

Optional features install as extras:

| Extra | Provides |
|---|---|
| `eole[train]` | Hugging Face `datasets` corpora and TensorBoard logging |
| `eole[transforms]` | The terminology, inline tags, clean language-id, and fuzzymatch transforms |
| `eole[ct2]` | The CTranslate2 inference backend |
| `eole[fla]` | Gated DeltaNet GPU kernels from `fla-core==0.6.2` |
| `eole[audio]` | Speech input with `torchcodec` |
| `eole[ui]`, `eole[translation]`, `eole[ocr]`, `eole[rag]`, `eole[wer]`, `eole[trackio]`, `eole[nvfp4]` | Workspace, document, RAG, speech-evaluation, tracking, and NVFP4 extras |
| `eole[all]` | Every optional extra above, including GPU-specific packages |

Combine several extras in one command, for example
`python -m pip install "eole[train,ui]"`.

The PyPI wheel is pure Python. On a GPU, unquantized inference runs on
PyTorch and Triton kernels, with PyTorch implementations standing in when
the compiled `eole._ops` extension is absent. The extension is required by
the quantized routes: Marlin INT4 checkpoints, runtime INT8 quantization,
W8A8 dense quantization, and FP8 Marlin. Build it from source (next) or use
the Docker image.

Prebuilt CUDA wheels target Linux x86-64 and CPython 3.12. The release
workflow builds separate CUDA 13.2 wheels for PyTorch 2.15 and 2.16.
Availability varies by release. Run `eole doctor --check-wheels` to query
GitHub for an exact match to your installed Eole, Python, platform, PyTorch
and CUDA build. The default `eole doctor` runs offline.

For example, to install the 0.7.5 wheel for PyTorch 2.15 and CUDA 13.2,
download the index first because GitHub serves
release assets as binary downloads and pip requires HTML for a remote index.

```bash
version=0.7.5
index=$(mktemp --suffix=.html) && \
  curl -fsSL "https://github.com/eole-nlp/eole/releases/download/${version}/wheel-index.html" -o "$index" && \
  python -m pip install "eole[all]==${version}+cu132torch215" --find-links "$index"
```

Run `eole doctor` to check the installed variant and compiled kernels.
For 0.7.1, set `version=0.7.1` above to work around the remote index URL
printed by that version of `eole doctor`.

To validate a locally built CUDA wheel, run `bash tests/run_wheel_gpu.sh dist/*.whl`
from the matching checkout with one wheel in `dist`. You need a compatible NVIDIA
GPU and network access to download dependencies. The script installs the wheel in
a temporary environment and runs Marlin, FLA, cached decoding and SFT checks
outside the source tree. Set `GPU_PYTHON`, `TORCH_VERSION` and `CUDA_VERSION`
for a different build (defaults are `python3`, `2.15.0` and `13.2.1`).

### From source

- Python >= 3.11 (current CI uses Python 3.12).
- PyTorch >= 2.15.0 and < 2.17, with a CUDA build compatible with your GPU and driver.
- To compile CUDA extensions: the CUDA toolkit (`nvcc`), a compatible C++ compiler,
  and the build dependencies below. The CUDA runtime bundled with PyTorch alone
  does not provide `nvcc`.

Install CUDA-enabled PyTorch first in your chosen environment, then run from the
repository root:

```bash
python -m pip install "setuptools<69" wheel packaging ninja psutil
python -c 'import torch; print(torch.__version__, torch.version.cuda); print("GPU available:", torch.cuda.is_available())'
nvcc --version
MAX_JOBS=2 python -m pip install -e . --no-build-isolation
```

Source installs use the same extras as the wheel; add them to the same command,
for example `MAX_JOBS=2 python -m pip install -e ".[all]" --no-build-isolation`.

`setup.py` builds Eole's `eole._ops` CUDA extension, including normalization,
rotary embeddings, activations, and Marlin quantization kernels. It enables
the extension when PyTorch is installed and a GPU is visible, or when an explicit
`TORCH_CUDA_ARCH_LIST` is provided for a GPU-less CUDA-toolkit build. Official
Docker builds use the latter to bundle multi-architecture ops; see
[Docker instructions](docs/docker.md).
`--no-build-isolation` lets the build use that PyTorch installation. `MAX_JOBS`
limits compilation memory use; increase it if your machine has sufficient RAM.

### Build kernels for running directly from a clone

If your environment already contains Eole's Python dependencies and you prefer
to run scripts without installing the package, build the extension in place:

```bash
# Run from the repository root, with CUDA-enabled PyTorch and build tools above.
MAX_JOBS=2 python setup.py build_ext --inplace
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m eole.bin.main --help
```

This builds `eole/_ops*.so`; it does not install Python dependencies or the
`eole` console command. Use `python -m eole.bin.main` in place of `eole` in recipes.
Rebuild after changing PyTorch, CUDA, Python, or extension sources. The current
build targets the visible GPU's compute capability; it is not a universal wheel
for every GPU architecture. A successful command on a CPU-only environment may
skip the extension entirely. Check it in the GPU environment:

```bash
python -c 'import torch; from eole import _ops; assert torch.cuda.is_available(); print("Eole CUDA extension loaded")'
```

### FlashAttention and hybrid-attention kernels

Install these separately in the same Python environment. FlashAttention is
optional for the small-model quickstart, which uses `self_attn_backend: pytorch`.
For recipes selecting `self_attn_backend: flash`, follow the
[FlashAttention installation requirements](https://github.com/Dao-AILab/flash-attention#installation-and-features):

```bash
MAX_JOBS=2 python -m pip install flash-attn --no-build-isolation
python -c 'from flash_attn import flash_attn_func, flash_attn_with_kvcache; print("FlashAttention interfaces loaded")'
```

Use a release or wheel compatible with your GPU, Python, PyTorch, and CUDA
versions. The Qwen3.8 measurements used FlashAttention 2.8.3; installing a newer
package alone does not reproduce that environment.

PyTorch selects the compatible Triton version on Linux. The default Docker
image uses PyTorch 2.15.0 and Triton 3.9.x.
For Qwen3.5/Qwen3.8 fast gated-delta computation, use the `fla` extra or install
[FLA kernels (`fla-core`)](https://pypi.org/project/fla-core/):

```bash
python -m pip install "fla-core==0.6.2"
```

Eole also supports the separate CUDA convolution package:

```bash
MAX_JOBS=2 python -m pip install causal-conv1d --no-build-isolation
```

When `causal-conv1d` is absent, Eole can use FLA's convolution implementation;
without either, it has a PyTorch fallback. FLA uses Triton kernels compiled at
runtime. Import checks confirm availability, not kernel execution or backend
selection; inspect the recipe's backend diagnostics during a GPU run. INT4
Marlin recipes require Eole's compiled CUDA extension.

Optional feature stacks install as pip extras rather than through this file:
`eole[transforms]` provides the `spacy` and `rapidfuzz` imports used by the
terminology, inline tags, clean language-id, and fuzzymatch transforms, and
`eole[train]` provides the TensorBoard logging that some training recipes
enable. Other optional task dependencies install as before:

```bash
python -m pip install -r requirements.opt.txt
```

Use `HF_TOKEN` with `--token "$HF_TOKEN"` for checkpoints requiring Hugging Face
authentication. See individual recipes for model-specific requirements.

### Docker

Requires Docker, a compatible NVIDIA driver, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Use a [published image](https://github.com/eole-nlp/eole/pkgs/container/eole) or
build an image from your checkout (the default is PyTorch 2.15.0 / CUDA 13.2.1).
Images include the Chat, Translate, Documents and Knowledge dependencies. The [Docker guide](docs/docker.md) covers GPU
prerequisites, local builds, CUDA kernels, model/data mounts, YAML inference and
training, and serving an API endpoint.

Release images contain that release's features; use a current checkout image for
newer features such as MTP. Eole's CUDA extension must be built with GPU access,
which a normal Docker image build does not provide.

## Documentation and contributing

- [Full documentation](https://eole-nlp.github.io/eole)
- [Architecture map](docs/ARCHITECTURE.md): package layout, import rules, and where to add a model, backend or endpoint
- [Recipes](recipes/README.md) and [release changelog](https://github.com/eole-nlp/eole/blob/main/CHANGELOG.md)
- [Training precision](https://github.com/eole-nlp/eole/blob/main/docs/training-precision.md)
- [Contributing](https://github.com/eole-nlp/eole/blob/main/CONTRIBUTING.md)

Use [Discussions](https://github.com/eole-nlp/eole/discussions) for questions and
feature proposals, and [Issues](https://github.com/eole-nlp/eole/issues) for bugs.
