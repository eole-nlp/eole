# Whisper transcription benchmark

Measure warm, closed-batch, greedy speech transcription. Start in the
repository root with a converted Whisper checkpoint and a frozen audio
dataset. The benchmark records per-clip digests, and the runner rejects any
clip that no longer matches its recorded hash.

The workload targets **single-chunk transcription**: every frozen clip is at
most 30 seconds, so each request is exactly one Whisper window on every
engine. Long-form chunking (Eole's timestamp seeking, other engines' splitters)
is out of scope for this profile and belongs to a separate long-form run.

## Whisper results on RTX 5090

At batch 8, Eole and CTranslate2 (CT2) were within 1% on small. Eole's
median throughput was 14.1% higher on medium and 11.5% higher on large-v3.
CT2 used less GPU memory on all three models. Eole had slightly lower word
error rate (WER) on small and slightly higher WER on medium and large-v3.

These measurements cover **64 FLEURS en_us clips (610.56 seconds)** on one
RTX 5090. Both engines used BF16, greedy decoding and the same no-timestamps
prompt. Eole used compile mode 0 with FlashAttention and CT2 used version
4.8.1. Each pair matched on checkpoint snapshot, input hashes and benchmark
settings. The runs were recorded in separate sessions.

RTFx is audio seconds transcribed per wall-clock second. Higher is faster.
Rates are medians of three runs after two warmup batches. Latencies are
pooled across measured batches and include feature extraction through text
decoding. Peak MiB is sampled whole-device usage. WER uses Whisper English
normalization. A difference of a few words can move WER on this small sample.

### Batch 8 with automatic Whisper cache sizing

Eole used the 448-position decoder cache from [#635](https://github.com/eole-nlp/eole/pull/635)
without a context override. All 64 transcripts per model matched the earlier
Eole batch-8 results with the larger cache.

| Whisper model | Engine | RTFx | Files/s | p50 ms | p95 ms | Peak MiB | WER % |
|:--|:--|--:|--:|--:|--:|--:|--:|
| small | Eole | 448.04 | 46.96 | 167.8 | 183.4 | 2,568 | 5.50 |
| small | CT2 | 445.65 | 46.71 | 170.3 | 184.3 | 2,378 | 5.64 |
| medium | Eole | 273.55 | 28.67 | 276.9 | 330.2 | 4,536 | 3.85 |
| medium | CT2 | 239.66 | 25.12 | 312.2 | 338.9 | 4,202 | 3.71 |
| large-v3 | Eole | 153.89 | 16.13 | 480.5 | 540.2 | 7,302 | 3.78 |
| large-v3 | CT2 | 138.08 | 14.47 | 540.3 | 587.7 | 6,826 | 3.64 |

Throughput varied across runs. Eole medium ranged from 237.7 to 273.6 RTFx.
An earlier CT2 large-v3 run on the same clips reached 150.8 RTFx, which
would put Eole's lead at about 2% for that comparison. Treat the percentages
above as observations for this workload.

### Batch 1 before the cache change

These earlier Eole measurements used the 8,192-position cache from
[#634](https://github.com/eole-nlp/eole/pull/634). They provide a historical
reference. Comparing these tables mixes changes in batch size and cache
capacity, so the ratio does not isolate the effect of batching.

| Whisper model | Engine | RTFx | Files/s | p50 ms | p95 ms | Peak MiB | WER % |
|:--|:--|--:|--:|--:|--:|--:|--:|
| small | Eole | 178.61 | 18.72 | 50.5 | 72.5 | 2,248 | 5.57 |
| small | CT2 | 201.55 | 21.13 | 44.8 | 65.8 | 1,802 | 5.64 |
| medium | Eole | 102.23 | 10.72 | 87.6 | 126.1 | 3,792 | 3.85 |
| medium | CT2 | 101.36 | 10.62 | 89.0 | 127.3 | 3,146 | 3.85 |
| large-v3 | Eole | 68.91 | 7.22 | 133.1 | 191.1 | 6,252 | 3.71 |
| large-v3 | CT2 | 73.25 | 7.68 | 125.3 | 178.9 | 5,034 | 3.71 |

## Engines

| Engine | Weights | Notes |
|:--|:--|:--|
| Eole | converted Eole checkpoint | Single-window AudioPredictor batches. |
| Transformers | original HF snapshot | `WhisperForConditionalGeneration.generate` with SDPA. |
| CTranslate2 | converted CT2 directory | Raw `ctranslate2.models.Whisper`, batched. |
| vLLM | original HF snapshot | Offline generation, audio passed as multimodal data. |

All engines receive the same forced decoder prefix
(`<|startoftranscript|><|lang|><|transcribe|><|notimestamps|>`), run greedy
with no temperature fallback, and see the language passed explicitly. Timing
starts with the waveform on the host and ends with decoded transcripts back on
the host, so each engine's own feature extraction and text decoding is inside
the timer, exactly as in its serving pipeline. Decoding the frozen WAV files
is outside the timer for every engine.

### Eole profiles

`EOLE_PROFILE` selects Eole's inference profile, defaulting to `mode0` on
CUDA and `eager` on CPU, as in the translation benchmark:

- `mode0` runs `EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0` with
  FlashAttention (`--eole-flash`). The fused KVQ projection stays off:
  Whisper carries Q/V biases but no K bias, which that fusion does not
  support. Compilation happens during the first warmup batch and is
  excluded from the measured runs.
- `eager` runs plain PyTorch SDPA, FP32 on CPU with the selectable
  `EOLE_CPU_BACKEND`.

A change in the order of floating point operations (compile, fused kernels,
BF16) can change greedy token choices even with identical weights; inspect
transcripts rather than expecting bit-equality across engines.

### Whisper decoder capacity

Eole bounds the decoder KV cache by the learned target positions, typically
448, including for previously converted checkpoints. The encoder still sees
the full audio window. A smaller `context_length` can further limit the cache.
Keep `max_length` within that capacity. Eole counts forced tokens after the
start token toward `max_length`, so the benchmark adds three forced steps to
the generated token budget for the standard four-token prefix.

### Batched audio and Eole

The benchmark pads each clip independently and calls AudioPredictor.predict_batch
with a verified no-timestamps prefix. It records generated token counts excluding
the forced prefix and EOS. The production CLI uses timestamp seeking for long
audio. Set fallback_temperatures to [0.0], disable previous-text conditioning
and use segment or plain text output to batch that path.

## Freeze the input

```bash
export MODELS="$HOME/models/whisper-small-bench"
export OUT="$PWD/runs/whisper-small"
mkdir -p "$OUT"
python -m benchmarks.audio.prepare --dataset google/fleurs --config en_us --split test \
    --language en --limit 64 --output "$OUT/data.json"
```

The clips are re-encoded as 16 kHz mono PCM-16 WAVs next to the manifest, so
every engine decodes the same bytes regardless of the source format. For a
quick check add `--limit 8`. For local recordings, pass a file list and
references instead:

```bash
python -m benchmarks.audio.prepare --files clips.txt references.txt \
    --language en --output "$OUT/data.json"
```

Clips longer than 30 seconds are rejected: they would switch engines from
one window to their own long-form paths and stop being comparable. For
Chinese, Japanese or Korean the report adds a CER column.

## Reproduce

Download the original snapshot once and convert it for each engine. The
operator must check that converted weights came from the same snapshot; the
report records the HF download revision when the metadata file is present.

```bash
export MODELS="$HOME/models/whisper-small-bench"
hf download openai/whisper-small --local-dir "$MODELS/hf"
python -m eole.bin.main convert HF --model_dir "$MODELS/hf" --output "$MODELS/eole"
ct2-transformers-converter --model "$MODELS/hf" --output_dir "$MODELS/ct2" --quantization bfloat16
```

Use the Eole converter in this checkout. Any Whisper size works the same way;
`whisper-medium` only needs a larger `max_model_len` budget in vLLM if you
raise the token cap. Each interpreter needs PyTorch, Transformers, the
`jiwer` and `whisper-normalizer` scoring packages, `torchcodec` to decode the
frozen clips and SacreBLEU (shared benchmark utilities). Install nvidia-ml-py
for GPU monitoring, plus the engine being run. Set `EOLE_PYTHON`,
`HF_PYTHON`, `CT2_PYTHON` or `VLLM_PYTHON` to separate interpreters as
needed. Each defaults to `python`. Use one idle GPU and a new output
directory.

```bash
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 RESULTS="$PWD/runs/whisper-small/gpu0" \
    DATA="$PWD/runs/whisper-small/data.json" MODELS="$MODELS" \
    bash benchmarks/audio/compare.sh
```

The sweep runs batch sizes 1 and 8 over Transformers, CTranslate2, Eole and
vLLM. Eole runs the compiled `mode0` profile by
default; `EOLE_PROFILE=eager` reproduces the uncompiled reference path. For a
smaller smoke run use `BATCHES=1 WARMUPS=2 REPEATS=1 ENGINES="eole
transformers"` with a small frozen set. For CPU checks set `DEVICE=cpu`; the
CPU sweep runs CTranslate2 and Eole at batch 1 only, converts the CT2
checkpoint with `--quantization float32` into a separate tree, and selects
Eole's eager FP32 path. `LANGUAGE` overrides the spoken language, `EOLE_CPU_BACKEND` selects Eole's CPU linear
backend, and `MODEL_ID` sets the display name recorded in the reports
(default `openai/whisper-small`).

For a single run, or to rebuild the table from saved JSON files:

```bash
CUDA_VISIBLE_DEVICES=0 EOLE_TORCH_COMPILE=1 EOLE_COMPILE_MODE=0 \
    python -m benchmarks.audio.run --data "$OUT/data.json" \
    --snapshot "$MODELS/hf" --weights "$MODELS/eole" --engine eole \
    --batch-size 1 --language en --eole-flash --output eole.json
python -m benchmarks.audio.report runs/whisper-small/gpu0/*-bs1.json
```

The sweep writes one table per batch size (`bs1.md`, `bs8.md`). Reports with
different batch sizes are not comparable and must be rendered separately.

## Interpreting a report

- RTFx is audio seconds per wall second: higher is faster. It is the primary
  speed metric because transcript token counts are not comparable across
  engines. Files/s, p50 and p95 batch latency cover the per-request view.
- Each measured batch starts with the same ordered waveforms on the host and
  ends with transcripts back on the host. Timing includes each engine's
  feature extraction, generation and text decoding. It excludes file
  decoding, scoring, model initialization and warmup. No requests overlap.
- WER uses `jiwer` after text normalization. The default is the Whisper
  English normalizer for English and the basic normalizer otherwise;
  `--normalize` overrides. Compare identical normalization signatures.
- The renderer rejects mismatched profiles, duplicate engines and
  non-repeatable transcripts within a run. Inspect raw JSON for differences
  between engines. Peak memory samples whole-device usage every 20 ms and
  includes other processes.
- Whisper pays a fixed 30-second encoder pass per request regardless of clip
  length. RTFx on short clips reflects that constant cost; interpret
  absolute RTFx values together with the audio-seconds column in the header.

## Scope and next steps

This profile covers Whisper only, in single 30-second windows, English by
default. A multilingual sweep changes only `LANGUAGE` and the frozen set. The
planned extensions, in order, are: word-timestamp parity checks, a long-form
profile that compares chunking strategies, and a second model family
(Cohere's Conformer-based `cohere-transcribe-2.0-nano`) once its encoder is
integrated in Eole. CTranslate2 supports only Whisper for audio and vLLM
serves Cohere's model from a separate weights repository, so the engine
columns for a second model differ from Whisper's.
