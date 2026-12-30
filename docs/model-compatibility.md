# Model and hardware guide

Choose a checkpoint for the task you want to run. The settings below describe
the linked examples. A tested GPU identifies the setup used for the reported
result. Weight sizes describe checkpoint storage, and inference also needs
memory for activations, caches, and backend workspaces.

| Task | Checkpoint and loading path | Runtime setup | Verification and recipe |
| --- | --- | --- | --- |
| Small chat model | `Qwen/Qwen3.5-0.8B`. Use the HF ID directly for CLI prediction, or convert it to Eole for the server quickstart. | NVIDIA GPU with BF16 support and PyTorch attention. | Pinned checkpoint conversion and generation passed on an RTX 5090. [Reproduce the smoke run](../recipes/model-validator/README.md#try-a-verified-checkpoint) · [Direct HF prediction](../recipes/hf/README.md) · [Serve the converted checkpoint](../README.md#quickstart-serve-a-small-chat-model) |
| High-throughput chat and text generation | `eole-nlp/Qwen3.8-27B-INT4-eole` is the pre-converted package for `RedHatAI/Qwen3.8-27B-INT4`. | Eole's Marlin CUDA extension, FlashAttention and hybrid-attention kernels as configured in the recipe. DFlash2 also loads a drafter. | DFlash2 decode benchmark on an RTX 5090 (32 GB), batch one, with 64,000-token context capacity. [Model setup](../recipes/qwen38/README.md#hardware-and-checkpoint) · [Benchmark](../recipes/qwen38/dflash2/README.md) |
| Translate text and documents | Download `eole-nlp/Hy-MT2-7B-eole`, or convert `tencent/Hy-MT2-7B`. | BF16, FlashAttention, packed projections, and a 16,384-token context in the workspace recipe. About 14 GB of weights. | [Python workflow checks](../recipes/translation/python.md#verification-scope) and workspace translation on one RTX 5090. [Translation setup](../recipes/translation/README.md#showcase-hy-mt2-7b) |
| Estimate translation quality without references | Use `eole-nlp/wmt26-cometkiwi-eole-fp16` directly with the native Eole scorer. | Source and translation inputs. The example uses FP16 and PyTorch attention on one NVIDIA GPU. | Pinned checkpoint scored two inputs on an RTX 5090. [Reproduce the smoke run](../recipes/model-validator/README.md#score-two-translations-with-native-comet) · [Scoring command](../recipes/scoring/comet26/README.md#score-translations-with-native-eole) · [Results](../recipes/scoring/comet26/RESULTS.md) |
| Score translations with optional human references | Use [`eole-nlp/xcomet26-xxl-eole-fp16`](https://huggingface.co/eole-nlp/xcomet26-xxl-eole-fp16) directly with the native Eole scorer. | FP16 and PyTorch attention on one NVIDIA GPU in the example, with batch size one. About 21.4 GB of weights on disk. | Both reference-free and reference-based scoring evaluated on the WMT26 holdouts, with native score checks. [Scoring command](../recipes/scoring/comet26/README.md#score-translations-with-native-eole) · [Results](../recipes/scoring/comet26/RESULTS.md) |
| Extract text from images or PDFs | Download `eole-nlp/DeepSeek-OCR-eole`, or convert `deepseek-ai/DeepSeek-OCR`. | BF16 on NVIDIA with FlashAttention in the example. PDF handling also needs PyMuPDF and img2pdf for the CLI helper. | Documents (OCR) tested as part of the [RTX 5090 workspace showcase](../recipes/ui/README.md#combined-showcase-chat-translate-documents-ocr-and-knowledge-rag). [Standalone image and PDF commands](../recipes/deepseekocr/README.md) |
| Transcribe English audio | Convert `openai/whisper-base.en` to Eole and point the prediction YAML at the converted directory. | One NVIDIA GPU and FFmpeg libraries for audio decoding with TorchCodec. | Prediction YAML is covered by the recipe configuration checks. [Whisper recipe](../recipes/whisper/README.md#quick-start) |
| Extract speech features, transcribe or align text | `facebook/wav2vec2-base-960h` (English) or `facebook/wav2vec2-base-10k-voxpopuli-ft-fr` (French), direct HF or converted. | FP32 on CPU or CUDA. TorchCodec and FFmpeg for files. | Converted checkpoints matched Transformers' greedy frame decisions on 64 English and two French clips on CPU and RTX 3090. [Wav2Vec2 recipe](../recipes/wav2vec2/README.md) |
| Transcribe multilingual audio | Convert `CohereLabs/cohere-transcribe-2.0` or `CohereLabs/cohere-transcribe-2.0-nano`. | TorchCodec and FFmpeg. Greedy FP32 decoding on CUDA. | Both models matched the published transcripts and refined word times for 28 clips across 14 languages in clean and verbatim modes. [Cohere recipe](../recipes/cohere_asr_v2/README.md) |
| Fine-tune speech recognition | Converted Transcribe 2 or Nano with plain transcripts. | One BF16-capable GPU, TorchCodec, FFmpeg and `eole[train,audio,wer]`. | Short CUDA training and WER checks on Nano and on Transcribe 2 with a frozen encoder. [Fine-tuning recipe](../recipes/cohere_asr_v2/README.md#fine-tune-on-paired-audio-and-text) |

For checkpoint digests, paired precision tests and task-level measurements,
see the [inference comparison registry](../benchmarks/parity/README.md).

For a browser setup, use the [local workspace](../recipes/ui/README.md) or
the [RunPod deployment](../recipes/runpod/README.md). For other supported
checkpoints and configurations, browse the [recipe index](../recipes/README.md).
