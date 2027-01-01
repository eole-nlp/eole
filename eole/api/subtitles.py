"""Translate one Eole timestamped transcription without regenerating cue times."""

from collections.abc import Callable
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from typing import Literal

from .document_batches import translate_batches
from .translation import TranslationPipeline


def _milliseconds(value, index):
    if type(value) not in (int, float):
        raise ValueError(f"Expected numeric timestamps in segment {index}")
    seconds = Decimal(str(value))
    if not seconds.is_finite() or seconds < 0:
        raise ValueError(f"Invalid timestamp in segment {index}")
    return int((seconds * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def _timestamp(ms, separator):
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{ms:03}"


def translate_subtitles(
    pipeline: TranslationPipeline,
    transcript: dict | list,
    *,
    format: Literal["srt", "vtt"] = "srt",
    source_lang: str = "auto",
    target_lang: str | None = None,
    glossary: dict[str, str] | None = None,
    chunk_size: int = 200,
    on_progress: Callable[[int, int], None] | None = None,
    checkpoint_dir: str | Path | None = None,
) -> str:
    """Use one cue per segment from a single --timestamps both or segment record.

    Times are absolute seconds rounded to milliseconds. Reject invalid or
    overlapping cues before inference. No word-level retiming is performed.
    """
    if format not in ("srt", "vtt"):
        raise ValueError("Expected srt or vtt")
    segments = transcript.get("segments") if isinstance(transcript, dict) else transcript
    if not isinstance(segments, list) or not segments:
        raise ValueError("Expected a nonempty list of timed segments")
    sources, times = [], []
    previous_end = 0
    separator = "," if format == "srt" else "."
    for i, segment in enumerate(segments, 1):
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str) or not segment["text"].strip():
            raise ValueError(f"Missing text in segment {i}")
        start = _milliseconds(segment.get("start"), i)
        end = _milliseconds(segment.get("end"), i)
        if start < previous_end or end <= start:
            raise ValueError(f"Overlapping or empty time range in segment {i}")
        previous_end = end
        times.append(f"{_timestamp(start, separator)} --> {_timestamp(end, separator)}")
        sources.append(segment["text"].strip())
    results = translate_batches(
        sources,
        lambda batch: pipeline.translate_batch(
            batch, source_lang=source_lang, target_lang=target_lang, glossary=glossary
        ),
        chunk_size=chunk_size,
        on_progress=on_progress,
        checkpoint_dir=checkpoint_dir,
        identity=lambda: [sources, times, format, source_lang, target_lang, glossary, pipeline._document_config()],
    )
    cues = ["WEBVTT"] if format == "vtt" else []
    for i, (time_range, result) in enumerate(zip(times, results, strict=True), 1):
        # Keep plain text from injecting cue separators, arrows or markup.
        text = escape(" ".join(result.translation.split()), quote=False)
        cues.append(f"{i}\n{time_range}\n{text}")
    return "\n\n".join(cues) + "\n"
