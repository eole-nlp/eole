# Recipes

Start with [direct HF inference](hf/README.md) for one CLI prompt, the
[server quickstart](server/README.md) for an API, or the
[browser workspace](ui/README.md) for an interactive session. Choose a task
below for the model, commands, and expected output.

## Inference, workspace, and serving

| Workflow | Recipe |
|---|---|
| Translate and score text, documents and speech subtitles | [Python translation API](translation/python.md) |
| Direct inference from a supported Hugging Face model ID | [HF inference](hf/README.md) |
| Browser Chat, translation, OCR, RAG, and benchmarks | [Local workspace](ui/README.md) |
| Deploy the workspace on a rented GPU with authentication | [RunPod deployment](runpod/README.md) |
| FastAPI server, native inference, OpenAI-style chat, Anthropic-style Messages | [Server](server/README.md) |
| Qwen3.8-27B text inference, MTP verification, and baseline comparison | [Qwen3.8 / MTP](qwen38/README.md) |
| Qwen4-35B-A3B NVFP4 decode throughput | [Qwen4](qwen4/README.md) |
| Inkling 2 Mini text and image prompts with optional DSpark decoding | [Inkling 2 Mini](inkling2/README.md) |
| Use Codex with local Qwen | [Codex](codex/README.md) |
| Run concurrent Responses requests and benchmark tool loops | [Continuous serving](serving/README.md) |
| Use Claude Code with local Qwen | [Claude Code](claude-code/README.md) |
| Qwen3.5 text, vision, streaming, and serving | [Qwen3.5](qwen35/README.md) |
| Qwen3.8-27B with a separate speculative drafter | [DFlash2](qwen38/dflash2/README.md) |
| Small Gemma text model | [Gemma 3](gemma3/README.md) |
| Mistral and Mixtral inference | [Mistral](mistral/README.md), [Mixtral](mixtral/README.md) |

## Translation, documents, and speech

| Workflow | Recipe |
|---|---|
| Default translation workspace for text, documents, subtitles and glossaries | [Hy-MT2-7B](translation/README.md) |
| Serve the original Hunyuan-MT-7B checkpoint through the API | [Hunyuan-MT-7B](hunyuan/README.md) |
| TranslateGemma 4B text conversion and greedy parity check | [TranslateGemma](translategemma/README.md) |
| NLLB conversion and translation | [NLLB](nllb/README.md) |
| Ask questions about local documents and inspect cited passages | [Knowledge (RAG)](rag/README.md) |
| Image understanding | [Pixtral](pixtral/README.md), [Qwen3.5](qwen35/README.md) |
| OCR and document extraction | [HunyuanOCR](hunyuanocr/README.md), [DeepSeek-OCR](deepseekocr/README.md) |
| Speech recognition and timestamps | [Whisper](whisper/README.md), [Cohere Transcribe 2 and Nano](cohere_asr_v2/README.md), [Wav2Vec2](wav2vec2/README.md) |
| Extract speech features or align an existing transcript | [Wav2Vec2](wav2vec2/README.md#extract-contextual-features), [Cohere reference alignment](cohere_asr_v2/README.md#align-an-existing-transcript) |
| Detect speech intervals | [Silero VAD](silero_vad/README.md) standalone or with [Whisper](whisper/README.md#voice-activity-detection) or [Cohere Transcribe](cohere_asr_v2/README.md#voice-activity-detection) |

## Training and fine-tuning

| Workflow | Recipe |
|---|---|
| Fine-tune a chat model with LoRA on one GPU | [Qwen LoRA](finetuning/README.md) |
| Fine-tune speech recognition with audio and transcripts | [Cohere Transcribe 2 and Nano](cohere_asr_v2/README.md#fine-tune-on-paired-audio-and-text) |
| Train a Transformer on CPU, then scale to WMT on GPU | [English–German translation tutorial](wmt17/README.md) |
| Train a language model from scratch | [WikiText-103](wiki_103/README.md), [FineWeb](fineweb10B/README.md) |
| Pretrain a 350M hybrid language model on streamed text | [FineWeb-Edu and more](fineweb-edu-and-more/README.md) |
| Fine-tune the hybrid checkpoint on conversations | [Supervised fine-tuning and generation](fineweb-edu-and-more/SFT.md) |
| Train on streamed synthetic parallel text | [NewsPalm](NewsPalm-synthetic/README.md) |
| Scorer-reward fine-tuning (REINFORCE) | [RL](rl/README.md) |

## Evaluation and performance

| Workflow | Recipe |
|---|---|
| Native COMET, KIWI, XCOMET, MetricX; training validation and custom scorers | [Scoring overview](scoring/README.md) |
| Smoke-test generation or native COMET scoring at a pinned checkpoint revision | [Model validator](model-validator/README.md) |
| Python code generation graded by executable tests | [LiveCodeBench](livecodebench/README.md) |
| Knowledge benchmark with a small Qwen model | [MMLU](mmlu/README.md) |
| GPT-2 inference and HellaSwag reference results | [GPT-2](gpt2/README.md) |
| Reproduce inference measurements | [Generation benchmarks](https://github.com/eole-nlp/eole/blob/main/benchmarks/genai/README.md) |

## Recipe validation

Run `python tests/test_recipes.py recipes` from the repository root to check
`.yaml` and `.yml` configs, including nested recipes. It reports each file
as a server, training, prediction, benchmark, or fragment config. The
`*-valid-metrics.yaml` files are tested as training overrides, and the Whisper
evaluation config is tested with the inputs its runner supplies.

This check validates configuration without downloading checkpoints or running
inference. The PR workflow runs the WMT17 CPU recipe separately as a smoke
test. See the [model and hardware guide](../docs/model-compatibility.md) for
links to published checkpoint runs and evaluation results.

## Contributing a recipe

Use a single `README.md` so the documentation build can include the recipe.
Specify the working directory, exact checkpoint, dependencies, expected output,
and limitations. Keep scripts configurable, avoid machine-specific paths, and
state what was actually tested. Link the recipe here and from the main README
when it is a useful starting point. Respect model and dataset licenses.
