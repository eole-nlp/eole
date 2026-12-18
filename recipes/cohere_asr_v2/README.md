# Cohere Transcribe 2 and Nano

Use [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) or
[Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) for
speech-to-text inference. Audio decoding requires `torchcodec` and FFmpeg.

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
- Longer recordings split at low-energy points in the final five seconds of
  each 35-second window. Chunks are decoded independently, then joined per file.

This recipe does not support translation, text prompts or training.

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
| `segment` | JSON array of `{start, end, text, score}`. Cohere segments are **decoding chunks**, not detected speech or sentence boundaries. |
| `word` | JSON array of `{start, end, text}` from the native CTC and word boundary heads. Chinese and Japanese use tokenizer pieces. |
| `both` | JSON object with `text`, `segments`, `words` and `meta`. Use `text` rather than joining the words to preserve punctuation and spacing. |

`meta` records `timestamps` (`both`), `language` (the requested language, not
a detection result) and `task` (`transcribe`).

No external alignment model is required. If boundary refinement is infeasible,
the model falls back to coarser CTC times. Words that cannot be aligned are
omitted from `words`. Inspect the segment's `alignment_error` and
`unaligned_words` in `both` mode for details.

Conversion includes the alignment heads and a separate alignment tokenizer.
Reconvert older text-only checkpoints for word timing. `none` and `segment`
skip alignment computation.

## Check a reference transcript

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
