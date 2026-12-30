# Cohere Transcribe 2 and Nano

Use [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) or
[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) for
transcription, word alignment or [fine-tuning](#fine-tune-on-paired-audio-and-text).
Audio decoding requires `torchcodec` and FFmpeg.

## Convert and transcribe

```bash
eole convert HF --model_dir CohereLabs/cohere-transcribe-2.0-nano \
  --output ./nano --check-tensors

# One audio path per line, in input order.
printf '%s\n' /path/to/recording.wav > audio.txt
eole predict --model_path ./nano --src audio.txt --output transcript.txt \
  --language en --transcript_mode clean --compute_dtype fp32
```

For the larger model, change `--model_dir` to `CohereLabs/cohere-transcribe-2.0`
and choose a different output directory. Keep the default `--tokenizer hf`:
transcription needs `tokenizer.json` even for plain text output.
A local HF checkpoint directory with its
`processor_config.json`, `tokenizer.json` and `alignment_tokenizer/tokenizer.json`
can also be used directly as `--model_path`.
Add `--gpu_ranks 0` for CUDA. Use `--batch_size` to process several files at once.

- Default decoding is greedy (`--beam_size 1`). Use FP32 for comparison with
  Cohere's published greedy transcripts. Lower precision can change the text.
- `--transcript_mode verbatim` (default) retains fillers and repetitions.
  `clean` requests an edited transcript.
- Omit `--language` or pass `auto` to let the model infer the language without
  returning a language label. Explicit codes: `ar de el en es fr it ja ko nl pl pt vi zh`.
- By default, longer recordings split at low-energy points in the final five seconds of
  each 35-second window. Chunks are decoded independently, then joined per file.

Neither model supports translation or free-form text prompts.

## Fine-tune on paired audio and text

Run from the repository root with FFmpeg installed. [finetune.yaml](finetune.yaml)
uses Eole's native trainer and AdamW on one BF16-capable GPU. The example
below downloads a pre-converted Nano checkpoint from Hugging Face. If you
[converted Nano above](#convert-and-transcribe), skip `hf download`.
`COHERE_MODEL` must point to a local Eole checkpoint directory, not a Hub ID.

```bash
python -m pip install -e '.[train,audio,wer]' 'datasets>=4.2'
export COHERE_MODEL="$PWD/nano"
export COHERE_DATA="$PWD/fleurs-en"
export COHERE_OUTPUT="$PWD/nano-finetuned"

hf download eole-nlp/cohere-transcribe-2.0-nano-eole --local-dir "$COHERE_MODEL"
python -m recipes.cohere_asr_v2.prepare_fleurs --config en_us --output "$COHERE_DATA"
eole train -c recipes/cohere_asr_v2/finetune.yaml

eole predict --model_path "$COHERE_OUTPUT" --gpu_ranks 0 --compute_dtype fp32 \
  --src "$COHERE_DATA/valid_audio_paths.txt" --batch_size 4 --output predictions.jsonl \
  --language en --transcript_mode verbatim --timestamps both
```

If an older checkpoint fails validation on `model.project_encoder_output`,
reconvert it with the current CLI.

[prepare_fleurs.py](prepare_fleurs.py) streams `google/fleurs` train and
validation, writes 16 kHz mono WAVs and uses `raw_transcription` to keep case
and punctuation. Use a new data directory. Even a small subset can require a
large initial download from the audio shards. For a short pipeline check, add
`--limit 16` to preparation and set `train_steps: 3`, `warmup_steps: 1`,
`valid_steps: 1` and `save_checkpoint_steps: 3` in a copy of the YAML.

**Your own recordings:** skip preparation and place these four UTF-8 files
in `$COHERE_DATA`. Each audio path must have one matching, nonempty transcript
on the same line number. Use absolute paths and plain text, without control
tokens or EOS.

| Split | One audio path per line | One transcript per line |
|---|---|---|
| Training | `train_audio_paths.txt` | `train_transcripts.txt` |
| Validation | `valid_audio_paths.txt` | `valid_transcripts.txt` |

Training does not chunk a recording or truncate its transcript. Split each
recording **and its text** into matching clips first (20 ms to 35 s for the
published models). The decoder prompt plus tokenized transcript must fit the
checkpoint context (4,096 positions). The FLEURS script skips out-of-window
clips. Before the first training step, Eole checks the file counts, clip
lengths and transcripts for both splits. It reports invalid pairs rather than
skipping them, so validation predictions stay aligned with their references.
Use 16 kHz PCM WAVs to avoid decoding each clip twice.

- Set `inference.language` and `inference.transcript_mode` once for the run.
  The YAML uses English (`en`) and `verbatim`. For example, use `--config fr_fr`
  with `language: fr`. Match your labels to the desired style. The checkpoint
  supplies the prompt for both training and WER decoding. Only transcript tokens
  and EOS count toward loss and token normalization.
- The example updates the encoder, projection and decoder for 200 optimizer
  steps, with 4 clips per batch and 4 batches per update. It reports greedy
  validation WER every 50 steps after lowercasing and removing punctuation.
  `inference.max_length` limits generation, not training targets.
- For the larger Transcribe 2 model, use `eole-nlp/cohere-transcribe-2.0-eole`
  in the `hf download` command and choose separate directories for
  `COHERE_MODEL` and `COHERE_OUTPUT`. To reduce memory,
  set `training.freeze_encoder: true` and lower `batch_size`. The projection
  and decoder still train. For FP32, set `compute_dtype: fp32` and `use_amp: false`.
- Timestamp heads stay frozen. Encoder changes can still affect word timing,
  so evaluate it separately. Each `step_N` directory includes both tokenizers,
  the vocabulary and frozen weights. The output root points to the latest step.
  To continue an interrupted run, set `COHERE_MODEL` to a saved `step_N`,
  change `reset_optim` to `none` and keep `train_steps` above `N`. This restores
  the optimizer and step count, not the exact audio iterator position.

On an RTX 3090, short runs with four English FLEURS clips per split verified
training, WER and checkpointing for Nano and for Transcribe 2 with its encoder
frozen. Nano also resumed and produced word timestamps without the base
directory. These checks verify the pipeline, not model quality.

## Voice activity detection

Both models can use the same [Silero VAD checkpoint](../silero_vad/README.md#use-a-converted-model)
as Whisper. Pass a Hugging Face ID or local path:

```bash
eole predict --model_path ./nano --src audio.txt --output captions.jsonl \
  --data_type audio --language en --compute_dtype fp32 --timestamps both \
  --vad eole-nlp/silero-vad-v6.2-eole --vad_mode segment
```

| `--vad_mode` | What Cohere decodes |
|---|---|
| `none` (default) | All energy-based chunks. The detector is neither loaded nor run. |
| `chunk_skip` | Only energy-based chunks that overlap detected speech. The original chunk boundaries do not change. |
| `segment` | Speech spans grouped into windows up to the checkpoint's chunk length (normally 35 s). Longer continuous speech is split without dropping samples. |

In `segment` mode, `vad.max_merge_gap_ms` (default 2000) limits the pause
between padded speech spans in one window. Pauses inside windows stay in the
audio. All times refer to the original recording. Word timing still uses
Cohere's native alignment heads. With either VAD mode, a recording with no
detected speech keeps its output row with empty text and no captions.

Configure `vad` once on the engine. You can override `vad_mode` per request,
for example `engine.infer_list(["recording.wav"], settings={"vad_mode": "chunk_skip"})`.
See [Silero VAD](../silero_vad/README.md#detect-speech) for boundary settings.

## Timestamps

```bash
eole predict --model_path ./nano --src audio.txt --output captions.jsonl \
  --language en --transcript_mode verbatim --timestamps both --compute_dtype fp32
```

Like [Whisper](../whisper/README.md#word-timestamps), each file produces one
line. `start` and `end` are seconds from the start of the original recording.

| `--timestamps` | Output |
|---|---|
| `none` (default) | Plain transcript. |
| `segment` | JSON array of `{start, end, text, score}`. Cohere segments are **decoding chunks**, not sentence boundaries. |
| `word` | JSON array of `{start, end, text}` from the native alignment heads. Chinese and Japanese use tokenizer pieces. |
| `both` | JSON object with `text`, `segments`, `words` and `meta`. Use `text` rather than joining the words to preserve punctuation and spacing. |

`meta` records `timestamps` (`both`), `language` (the requested language, not
a detection result) and `task` (`transcribe`).

By default, the learned boundary head refines CTC times on a 10 ms grid.
Add `--no-refine_word_timestamps` to `--timestamps word` or `--timestamps both`
to skip that head and use CTC times directly (normally an 80 ms grid).
This does not change the transcript or the output format.

No external alignment model is required. If requested boundary refinement is
infeasible, the model falls back to CTC times. Words that cannot be aligned are
omitted from `words`. Inspect the segment's `alignment_error` and
`unaligned_words` in `both` mode for details.

Conversion includes the alignment heads and a separate alignment tokenizer.
Reconvert older text-only checkpoints for word timing. `none` and `segment`
skip alignment computation.

To use another model for timing, set `alignment.model_path` in the prediction
recipe. For example, keep Cohere's English transcription and time its words
with [Wav2Vec2](../wav2vec2/README.md):

```yaml
model_path: ./nano
src: audio.txt
data_type: audio
language: en
timestamps: both
alignment:
  model_path: ./wav2vec2-en
```

The external aligner uses each original audio chunk, not padded features.
It replaces native word timing and also handles `engine.align_audio()` when
configured. Conversely, a converted Cohere checkpoint with its alignment
heads and tokenizers can [time Whisper output](../whisper/README.md#choose-a-separate-word-aligner)
without loading Cohere's decoder.

## Align an existing transcript

Use `align_audio` to time a script or corrected transcript without running
transcription. Pass one text for the entire recording, even when the audio
spans several chunks. The text should match the speech in the original
language: forced alignment finds timings, not whether the text is correct.
`align_audio` always uses the full recording, even if VAD is enabled for
transcription. Cohere's native aligner uses energy-based chunking.

```python
from pathlib import Path

from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY

config = PredictConfig(model_path="./nano", src="audio.txt", compute_dtype="fp32")
engine = InferenceEnginePY(config)
try:
    text = Path("corrected.txt").read_text(encoding="utf-8")
    result = engine.align_audio("recording.wav", text, language="en")
    for word in result["words"]:
        print(word["start"], word["end"], word["text"])
    if result["alignment_error"]:
        print(result["alignment_error"], result["unaligned_words"])
finally:
    engine.terminate()
```

`align_audio` takes an audio path directly (not the `src` list) or a mono
floating-point tensor sampled at 16 kHz. Pass `refine_word_timestamps=False`
for CTC-only timing. The result preserves the supplied `text` and gives word
times in seconds from the start of the recording. `unaligned_words` lists
untimed words by text and zero-based index. Pieces with no CTC labels, such
as standalone punctuation, are not counted. Use a single-process Python engine.

## Check a sample transcription

The HF repositories include `tests/samples.json` and `tests/audio/`. With a
local copy of the matching checkpoint's `tests/` directory, select a sample
and pass its `language` and mode explicitly. For example, for Nano:

```bash
printf '%s\n' /path/to/tests/audio/en_us-1671__row_000110.wav > sample.txt
eole predict --model_path ./nano --src sample.txt --output sample.out \
  --language en --transcript_mode verbatim --compute_dtype fp32 --beam_size 1
```

Compare `sample.out` with `outputs.verbatim.transcript` for that sample, not
`reference` (the human transcription) or `nemo_transcript`. Add `--timestamps both`
and compare each word's `[text, start, end]` with `outputs.verbatim.words`, not
`ctc_words` (before refinement). The published fixtures use batch size one
with TF32 disabled.
