# Quickstart

Choose what you want to run first. The [installation instructions](index.md#installation)
cover Python and CUDA, and the [model and hardware guide](../../model-compatibility.md)
helps you pick a checkpoint.

## Open the browser workspace

Use [Eole Workspace](workspace.md) on your own GPU or on RunPod for chat,
translation, OCR, and document search. The workspace guide links to the setup
for each environment.

## Generate with a supported Hugging Face model

- **CLI** · [Run direct Hugging Face inference](../../../recipes/hf/README.md) from
  a YAML configuration. The recipe uses a small Qwen checkpoint and one NVIDIA GPU.
- **Chat API** · [Convert a small checkpoint and serve it](index.md#quickstart-serve-a-small-chat-model).
  The quickstart waits for readiness and sends
  an OpenAI-compatible request.

## Train a small translation model

[Run the English–German CPU tutorial](../../../recipes/wmt17/README.md#run-the-small-example-on-cpu).
It uses bundled data to build a vocabulary, train a tiny Transformer, and
translate two sentences with the resulting checkpoint.

## Fine-tune a pretrained model

[Fine-tune Qwen with LoRA](../../../recipes/finetuning/README.md) for a short
single-GPU run with bundled data. Follow the [REINFORCE recipe](../../../recipes/rl/README.md)
for scorer-reward fine-tuning with your own data.

## Score translations

[Run native COMET](../../../recipes/scoring/comet26/README.md#score-translations-with-native-eole)
to estimate translation quality from aligned source and translation files. The
recipe includes the [XCOMET-XXL checkpoint](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16)
with optional references and a smaller COMET-KIWI checkpoint for reference-free scoring.

## Contribute

Start with the [contributor guide](contributing.md) for the architecture map,
CPU checks, and documentation build.
