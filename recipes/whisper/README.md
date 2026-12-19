# Whisper

> **NOTE:** To make your life easier, run these commands from the recipe directory (here `recipes/whisper`).

## Supported models

Any HuggingFace Whisper checkpoint can be converted:

| Model | HuggingFace ID | Languages |
|-------|----------------|-----------|
| tiny | `openai/whisper-tiny` | Multilingual |
| tiny.en | `openai/whisper-tiny.en` | English only |
| base | `openai/whisper-base` | Multilingual |
| base.en | `openai/whisper-base.en` | English only |
| small | `openai/whisper-small` | Multilingual |
| small.en | `openai/whisper-small.en` | English only |
| medium | `openai/whisper-medium` | Multilingual |
| medium.en | `openai/whisper-medium.en` | English only |
| large-v3 | `openai/whisper-large-v3` | Multilingual |
| large-v3-turbo | `openai/whisper-large-v3-turbo` | Multilingual |

## Prerequisites

Audio decoding requires FFmpeg libraries to be installed on your system:

```bash
apt install ffmpeg          # Debian/Ubuntu
brew install ffmpeg         # macOS
```

## Quick start

### Set environment variables

```
export EOLE_MODEL_DIR=<where_to_store_models>
```

### Download and convert model

```
eole convert HF --model_dir openai/whisper-base.en --output ${EOLE_MODEL_DIR}/whisper-base-en-eole
```

### Download sample audio files (optional)

```
bash download_samples.sh
```

This downloads a few public-domain audio clips and converts them to 16kHz mono WAV.
Requires `wget` and `ffmpeg`.

### Run inference

The included `audio_files.txt` lists the English sample files. After downloading, run:

```
eole predict -config whisper_predict.yaml -model_path ${EOLE_MODEL_DIR}/whisper-base-en-eole -src ./audio_files.txt -output ./transcription.txt
```

Each line in the output corresponds to the audio file on the same line in the input.

## Batching audio files

Set `batch_size` above one to decode multiple files together. For example,
add these settings to your prediction YAML for plain text output:

```yaml
batch_size: 8
condition_on_previous_text: false
fallback_temperatures: [0.0]
timestamps: none
```

Use `timestamps: segment` for segment times. Word timestamps, conditioning
on previous text or multiple fallback temperatures switch decoding back
to one file at a time.

## Output modes

### Plain text (default)

```
eole predict -config whisper_predict.yaml -src ./audio_files.txt -output ./text.txt
```

### Segment timestamps

Outputs JSON with start/end times for each segment:

```
eole predict -config whisper_predict.yaml -src ./audio_files.txt -output ./segments.json -timestamps segment
```

### Word timestamps

Outputs JSON with per-word timing via cross-attention DTW alignment:

```
eole predict -config whisper_predict.yaml -src ./audio_files.txt -output ./words.json -timestamps word
```

Note: word-level timestamps require a model with `alignment_heads` in its `generation_config.json` (e.g. `whisper-base.en`, `whisper-small`, `whisper-large-v3`).

### Combined timestamps

Use `-timestamps both` for one JSON object per input line. `text`, `segments`
and `words` come from the same decode. Times are in seconds from the start of
that recording. `meta` includes `timestamps`, `language` and `task`.
Whisper uses timestamp tokens for segments and cross-attention for words.
[Cohere Transcribe](../cohere_asr_v2/README.md#timestamps)
uses the same format with decoding chunks and native word alignment.

Whisper processes files sequentially for `word` and `both`. In lower precision,
this can change the transcript slightly compared with batched plain-text decoding.

## Language and task

Multilingual Whisper models support specifying the source language and task.

### Language hint

Force a specific source language (useful when auto-detection is unreliable):

```
eole predict -config whisper_predict.yaml -src ./audio_files.txt -language fr
```

### Translation (to English)

Translation requires a multilingual model (not `.en` variants). First convert one:

```
eole convert HF --model_dir openai/whisper-small --output ${EOLE_MODEL_DIR}/whisper-small-eole
```

Then run with `task: translate` on a French audio sample (included in `download_samples.sh`):

```
echo "samples/fr0.wav" > ./french_audio.txt
eole predict -config whisper_predict.yaml -model_path ${EOLE_MODEL_DIR}/whisper-small-eole -src ./french_audio.txt -output ./translation.txt -language fr -task translate
```

Or with segment timestamps:

```
eole predict -config whisper_predict_translate.yaml -model_path ${EOLE_MODEL_DIR}/whisper-small-eole -src ./french_audio.txt -output ./translation.json
```

## Prompt conditioning

Use `initial_prompt` to condition the decoder output style and vocabulary.
The prompt text is prepended as previous context using the `<|startofprev|>` mechanism:

```
eole predict -config whisper_predict.yaml -src ./audio_files.txt -initial_prompt "This is a presidential radio address."
```

This can help with:
- Spelling of proper nouns and domain-specific terms
- Output formatting and punctuation style
- Steering the model toward a particular topic or register

## Evaluation (WER)

### WER scorer plugin

Eole includes a `WerScorer` plugin for computing Word Error Rate during training evaluation. It works like the existing BLEU and TER scorers:

```python
scoring_metrics: ["WER"]
```

Requires the `wer` extra:

```bash
pip install eole[wer]           # published install
pip install -e .[wer]           # local/dev install
```

### LibriSpeech test-clean benchmark

To measure WER on the standard LibriSpeech test-clean dataset (~2620 utterances, ~5.4 hours):

#### 1. Download dataset

```bash
cd eval  # from recipes/whisper
bash download_librispeech.sh
```

This downloads and extracts `test-clean.tar.gz` (~350MB) from OpenSLR.

#### 2. Run evaluation

```bash
python eval_librispeech.py --model_path $EOLE_MODEL_DIR/whisper-base-en-eole
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--model_path` | required | Path to converted eole model |
| `--data_dir` | `./LibriSpeech/test-clean` | LibriSpeech directory |
| `--gpu` | 0 | GPU device ID (-1 for CPU) |
| `--beam_size` | 5 | Beam search width |
| `--condition_on_previous_text` | false | Condition on previous segment |
| `--output_dir` | `./results` | Where to write results |

The script normalises text using `EnglishTextNormalizer` from the `whisper-normalizer` package (same normaliser used by OpenAI and whisper.cpp) before computing WER via `jiwer`.

## Config reference

| Field | Type | Default  | Description                                                     |
|-------|------|----------|-----------------------------------------------------------------|
| `model_path` | str  | required | Path to converted eole model                                    |
| `src` | str  | required | File listing audio paths (one per line)                         |
| `output` | str  | required | Output file path                                                |
| `beam_size` | int  | 5        | Beam search width                                               |
| `length_penalty` | str  | "avg"    | Length penalty strategy. Use `none` for Whisper models           |
| `max_length` | int  | 250      | Maximum output tokens                                           |
| `batch_size` | int  | 1        | Files per batch. See [batching](#batching-audio-files). |
| `gpu_ranks` | list | []       | GPU device IDs                                                  |
| `seed` | int  | -1       | Random seed. Set to 0+ for deterministic fallback sampling      |
| `timestamps` | str  | "none"   | Output mode: "none", "segment", "word", "both"                  |
| `language` | str  | null     | Source language code (e.g. "en", "fr", "zh")                    |
| `task` | str  | null     | "transcribe" or "translate"                                     |
| `initial_prompt` | str  | null     | Text prompt for decoder conditioning                            |
| `condition_on_previous_text` | bool | false    | Condition next segment on previous segment's text               |
| `fallback_temperatures` | list | [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] | Temperature cascade. Beam search at t=0, sampling at t>0. `[0.0]` to disable |
| `compression_ratio_threshold` | float | 2.4 | Retry at next temperature if gzip compression ratio exceeds this |
| `logprob_threshold` | float | -1.0 | Retry at next temperature if avg log probability is below this   |
| `no_speech_threshold` | float | 0.6 | Low logprob only triggers fallback when no-speech prob is also below this |
