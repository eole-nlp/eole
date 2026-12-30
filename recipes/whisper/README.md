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

## Voice activity detection

By default Whisper transcribes the full recording. To skip silence, add a
[Silero VAD checkpoint](../silero_vad/README.md#use-a-converted-model) to your
prediction YAML:

```yaml
vad:
  model_path: eole-nlp/silero-vad-v6.2-eole
vad_mode: segment
timestamps: both
```

For a **multilingual** checkpoint such as `whisper-base-eole`, also set the
source language and task explicitly (for example, `language: en` and
`task: transcribe`). VAD detects speech, not its language. See
[Language and task](#language-and-task) below.

Or use the existing English recipe from this directory:

```bash
eole predict -config whisper_predict.yaml -src ./audio_files.txt -output ./captions.jsonl \
  -vad eole-nlp/silero-vad-v6.2-eole -vad_mode segment -timestamps both
```

| `vad_mode` | What Whisper decodes |
|---|---|
| `none` (default) | Normal timestamp seeking. The detector is neither loaded nor run. |
| `chunk_skip` | Normal timestamp seeking, skipping whole windows with no speech before computing mel features. Partly silent windows are **not** trimmed. |
| `segment` | Detected speech grouped into windows up to Whisper's chunk length (normally 30 s). Each window is decoded with the no-timestamps prompt; the window boundaries supply the segment times. |

Both modes run the detector on CPU at the model's sample rate. Eole caches the
Hub checkpoint on first use. To avoid downloads, pass a local detector directory
instead. Silence produces an empty transcript and empty caption lists, not a
missing output row. This differs from `no_speech_threshold`, which controls
retrying a window **after** Whisper has decoded it.

The `vad.detector` default is `silero`. The Whisper checkpoint cannot supply
`vad` or enable `vad_mode`. Configuring a detector path alone leaves it off.
Under `vad`, override the detector defaults for `threshold` (0.5), `min_speech_duration_ms` (250),
`min_silence_duration_ms` (100) and `speech_pad_ms` (30). In `segment` mode,
`max_merge_gap_ms` (2000) limits the pause between padded spans grouped in one
window. Internal pauses stay in the audio. Longer gaps separate windows, and
continuous speech longer than one window is split without dropping the tail.
A segment is a decoding window, not necessarily a sentence.

All output modes below work with VAD. By default word times use Whisper's own
cross-attention heads. In `segment` mode this alignment excludes encoder
padding and uses the original recording offsets.
After alignment, Eole checks word edges against the **unmerged** speech spans.
If an edge falls in a pause of at least 250 ms, it trims that edge to the
adjacent speech boundary when at least 80 ms of the word would remain. This
leaves the audio, decoding windows and segment times unchanged. `none` and
`chunk_skip` do not apply this VAD refinement.

With the Python API, configure the detector once. Only `vad_mode` is a
per-request VAD setting. This example uses multilingual Whisper Base for
English transcription:

```python
import os

from eole.config.run import PredictConfig
from eole.predict.engine import InferenceEnginePY

root = os.environ["EOLE_MODEL_DIR"]
config = PredictConfig(
    model_path=f"{root}/whisper-base-eole",
    data_type="audio",
    language="en",
    task="transcribe",
    src="audio_files.txt",
    compute_dtype="fp32",
    vad={"model_path": f"{root}/silero-vad-v6.2-eole"},
)
engine = InferenceEnginePY(config)
try:
    settings = {"vad_mode": "segment", "timestamps": "both"}
    scores, _, captions = engine.infer_list(["clip.wav"], settings=settings)
    # The next request uses the engine defaults again (no VAD, plain text).
    scores, _, predictions = engine.infer_list(["other.wav"])
finally:
    engine.terminate()
```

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

The default alignment requires a model with `alignment_heads` in its
`generation_config.json` (e.g. `whisper-base.en`, `whisper-small`,
`whisper-large-v3`). In all VAD modes, trailing punctuation stays in the
word text. When Whisper aligns it as a separate token after the word starts,
the word can end at the punctuation rather than extending through a pause
until the next word. Adjacent word timestamps need not touch.

### Choose a separate word aligner

Set `alignment.model_path` in the prediction recipe to keep Whisper's text,
segments and scores but time its words with another model. This works even
when Whisper has no alignment heads. For example:

```yaml
model_path: ./whisper-base-eole
data_type: audio
src: audio.txt
language: en
task: transcribe
timestamps: both
alignment:
  model_path: ./wav2vec2-en
```

Use a local converted [Wav2Vec2 CTC](../wav2vec2/README.md#convert-and-transcribe)
checkpoint for the spoken language, or change just `alignment.model_path` to a
[Cohere Transcribe 2 or Nano](../cohere_asr_v2/README.md#timestamps) directory
with alignment heads and both tokenizers. The CLI shorthand is
`--alignment ./wav2vec2-en`. Omit `alignment` for Whisper's own word timing.
The choice belongs to the recipe or `PredictConfig`, not the checkpoint or a
request. Use `--check-config` to validate metadata and sample rates offline.

The engine loads the aligner once, in FP32 on the transcription device, on
first use. `none` and `segment` skip it. VAD still selects windows independently.
For `word` and `both`, the aligner receives only the committed speech and text
of each window, without Whisper DTW or pause trimming. Times are relative to
the original recording. `both` reports any missing words on the affected
segment in `unaligned_words` and `alignment_error`. Don't use word alignment
with `task: translate`: the text must be in the spoken language.

In Python, `engine.align_audio(audio, text, language="en")` uses the same
configured aligner for a supplied transcript, without decoding or applying VAD.
Whisper's own attention timing cannot align an arbitrary transcript.

### Combined timestamps

Use `-timestamps both` for one JSON object per input line. `text`, `segments`
and `words` come from the same decode. Times are in seconds from the start of
that recording. `meta` includes `timestamps`, `language` and `task`.
Whisper uses timestamp tokens (or VAD windows in `segment` mode) for segments
and cross-attention for words unless `alignment` is set.
[Cohere Transcribe](../cohere_asr_v2/README.md#timestamps)
uses the same format with decoding chunks and native word alignment.

Whisper processes files sequentially for `word` and `both`. In lower precision,
this can change the transcript slightly compared with batched plain-text decoding.

## Language and task

For multilingual Whisper, set **both** `language` and `task`, with or without
VAD. Eole puts the requested tokens in the decoder prompt; it does not run
an automatic language-detection pass. Omitting the task can produce repetitive
text even when the language is set. English-only `.en` checkpoints do not need
language or task hints.

### Transcription in the source language

For French audio and a converted multilingual model, for example:

```bash
echo "samples/fr0.wav" > ./french_audio.txt
eole predict -config whisper_predict.yaml -model_path "$EOLE_MODEL_DIR/whisper-small-eole" \
  -src ./french_audio.txt -language fr -task transcribe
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

With `condition_on_previous_text: true`, Whisper keeps the most recent prompt
and transcript tokens that fit its history budget (at most half of `max_length`,
including the previous-context marker). History resets between recordings.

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
| `vad` | mapping | null | [Detector and speech boundary settings](#voice-activity-detection) |
| `vad_mode` | str | "none" | `none`, `chunk_skip` or `segment` |
| `language` | str  | null     | Source language code (e.g. "en", "fr", "zh")                    |
| `task` | str  | null     | "transcribe" or "translate"                                     |
| `initial_prompt` | str  | null     | Text prompt for decoder conditioning                            |
| `condition_on_previous_text` | bool | false    | Condition next segment on previous segment's text               |
| `fallback_temperatures` | list | [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] | Temperature cascade. Beam search at t=0, sampling at t>0. `[0.0]` to disable |
| `compression_ratio_threshold` | float | 2.4 | Retry at next temperature if gzip compression ratio exceeds this |
| `logprob_threshold` | float | -1.0 | Retry at next temperature if avg log probability is below this   |
| `no_speech_threshold` | float | 0.6 | Low logprob only triggers fallback when no-speech prob is also below this |
