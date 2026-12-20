# Translate and score text in Python

Import `TranslationPipeline` from `eole.api` or use the shortcut
`from eole import TranslationPipeline`. Use it for one sentence, a batch or a document. It loads a
converted Eole checkpoint in the current Python process. Use a context manager
to reuse the weights and close the engine when finished. Use one caller at a time.
The pipeline runs in one process on CPU or the first visible CUDA device.
It does not distribute a batch or split a model across devices.

From the root of a checkout containing this API, install with
`EOLE_SKIP_CUDA_BUILD=1 python -m pip install -e .`. The GPU examples assume
CUDA-enabled PyTorch, BF16 support and enough memory for the translation
model, its attention cache and any selected quality model.

## Translate with Hy-MT2

Follow the [Hy-MT2 setup](README.md#showcase-hy-mt2-7b) to set
`HY_MT2_MODEL` and download the converted model. No server is needed.

```python
import os
from eole import TranslationPipeline

with TranslationPipeline(os.environ["HY_MT2_MODEL"], device="cuda") as pipeline:
    result = pipeline.translate(
        "Please open the Settings page.",
        source_lang="English",
        target_lang="French",
        glossary={"Settings": "Paramètres"},
    )
    print(result.translation)
    # Veuillez ouvrir la page Paramètres.
```

You can also pass a preconverted Hub ID such as `eole-nlp/Hy-MT2-7B-eole`
as the model and optionally pin `revision` to a full commit SHA. For raw
checkpoints, run the conversion first. Use language names with instruction
models. Omitting `source_lang` leaves the source unspecified. Glossary entries
are prompt instructions and need review.

## Pick translations for review

Use a reference-free scorer to prioritize a review queue. This example uses a
converted COMET-Kiwi checkpoint and ranks the weakest estimates first.

```python
import os
from eole import TranslationPipeline

with TranslationPipeline(
    os.environ["HY_MT2_MODEL"],
    device="cuda",
    quality_model="eole-nlp/wmt22-cometkiwi-da-eole-fp16",
    batch_size=3,
    max_tokens=128,
) as pipeline:
    rows = pipeline.translate_batch(
        ["The meeting has been postponed.", "The train leaves at noon.", "Thank you."],
        source_lang="English",
        target_lang="French",
        estimate_quality=True,
    )
    for row in sorted(rows, key=lambda r: r.quality_score, reverse=not rows[0].higher_is_better):
        print(f"{row.quality_score:.3f}", row.source, row.translation)
```

Results follow source order before sorting. Scoring uses clean source text
and translations, excluding prompts. Scores are raw metric values. Calibrate
review thresholds for your model, domain and language pair. Higher is better
for the default `EOLE-COMET-KIWI`. For a compatible
[MetricX quality model](../scoring/README.md#native-metricx), set
`metric="EOLE-METRICX-QE"` and review high scores first.

Scoring is opt-in. The scorer loads once per scored call, so prefer a batch
over repeated single sentences. The translation model remains resident.
Lower `batch_size` to reduce working memory. CPU defaults to FP32, CUDA to
BF16 for translation and FP16 for scoring. `compute_dtype` controls translation.

## Translate a document

Inside the same context manager, pass the document contents as a string.

```python
doc = pipeline.translate_document(
    '{"title": "The meeting has been postponed.", "time": 12}',
    format="json",
    target_lang="French",
    estimate_quality=True,
)
print(doc.translation)
# {"title": "La réunion a été reportée.", "time": 12}
print(doc.segments[0].quality_score)
```

The Python and browser workflows share a parser. JSON keys and numbers,
paragraph separators and subtitle timing lines stay outside generation.
Supported formats are `text`, `markdown`, `json`, `srt` and `vtt`. Markdown
formatting relies on model instructions. Split documents above 200 segments.
Check the returned text before publishing. Empty translations, changed
recognized placeholders or tags, and reaching the output limit raise an
error. For a length error, split long passages or increase `max_tokens`.

## Start on CPU

After the [tiny English–German training run](../wmt17/README.md#run-the-small-example-on-cpu),
use the saved model directly. A fixed-direction encoder-decoder takes raw
source text. Omit language and glossary instructions.

```python
import os
from pathlib import Path
from eole import TranslationPipeline

model = Path(os.environ["WMT17_RUN"]) / "model/step_600"
with TranslationPipeline(model, beam_size=2, batch_size=2, max_tokens=20) as pipeline:
    rows = pipeline.translate_batch(["We have a red book .", "I see the blue book ."])
    print([row.translation for row in rows])
```

This tiny model exercises the training and inference loop. Expect translation errors.

## Turn speech into subtitles

Prepare [Whisper and its audio dependencies](../whisper/README.md#quick-start).
From the repository root, transcribe one English recording with timing metadata.

```bash
printf '%s\n' /absolute/path/to/clip.wav > audio-files.txt
eole predict -c recipes/whisper/whisper_predict.yaml \
  --src audio-files.txt --timestamps both --output clip.jsonl
```

After transcription exits, load Hy-MT2. Keeping these steps separate lets you
release the speech model before loading the translation model.

```python
import json
import os
from pathlib import Path
from eole.api import TranslationPipeline, translate_subtitles

record = json.loads(Path("clip.jsonl").read_text(encoding="utf-8"))
with TranslationPipeline(os.environ["HY_MT2_MODEL"], device="cuda") as pipeline:
    cues = translate_subtitles(
        pipeline, record, source_lang="English", target_lang="French", format="vtt"
    )
Path("clip.fr.vtt").write_text(cues, encoding="utf-8")
```

Use `format="srt"` for SubRip. For multiple recordings, process each JSON line
separately. The helper accepts `both` or `segment` output and creates one plain
text cue per ASR segment with times rounded to milliseconds. It rejects empty,
overlapping or reversed cues. It preserves segment timing without realigning
translated words. Review cue length and reading speed, especially for models
that return long decoding chunks.

## Verification scope

| Path | Local check | What it establishes |
| --- | --- | --- |
| Tiny WMT17 Transformer, CPU FP32 | Both test sentences matched CLI beam search at beam size two | Training checkpoint and Python API work together |
| Hy-MT2-7B BF16 and WMT22 COMET-Kiwi FP16, RTX 5090 | Three English–French pairs and a JSON document scored using local converted weights | Source order and metadata survived generation and scoring |
| Whisper Tiny and Hy-MT2-7B, RTX 5090 | One 10.56-second FLEURS English clip produced French SRT and WebVTT | Both formats preserved the cue boundaries |

These checks cover integration. They do not measure translation accuracy,
subtitle readability or quality-score calibration across languages.
