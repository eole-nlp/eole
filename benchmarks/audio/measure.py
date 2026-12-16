"""Closed-batch transcription timing. Engine adapters consume waveforms and
return one (transcript, token count) row per input; token counts are None for
engines whose serving path does not expose them."""

import hashlib
import json
from statistics import median
from time import perf_counter

from benchmarks.translation.measure import percentile, timed

CJK = ("zh", "ja", "ko")


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def build_normalizer(mode):
    """Return the text normalizer applied before scoring, or None."""
    if mode == "none":
        return None
    if mode == "lowercase":
        import jiwer

        return jiwer.Compose(
            [
                jiwer.ToLowerCase(),
                jiwer.RemovePunctuation(),
                jiwer.Strip(),
                jiwer.RemoveMultipleSpaces(),
            ]
        )
    if mode == "whisper_en":
        from whisper_normalizer.english import EnglishTextNormalizer

        return EnglishTextNormalizer()
    if mode == "whisper_basic":
        from whisper_normalizer.basic import BasicTextNormalizer

        return BasicTextNormalizer()
    raise ValueError(f"Unknown normalization mode: {mode}")


def apply_normalizer(normalizer, texts):
    return [normalizer(text) for text in texts] if normalizer is not None else list(texts)


def quality(predictions, references, language, normalizer):
    """Return corpus WER in percent, plus CER for Chinese, Japanese and Korean."""
    from jiwer import cer, wer

    hypotheses = apply_normalizer(normalizer, predictions)
    truths = apply_normalizer(normalizer, references)
    result = {"wer": 100 * wer(truths, hypotheses)}
    if language in CJK:
        result["cer"] = 100 * cer(truths, hypotheses)
    return result


def measure(transcribe, examples, *, batch_size, limit, warmups, repeats, language, normalizer, synchronize):
    """Time one profile. Return the raw measurements and all distinct transcript sets."""
    rows = examples
    if not rows or batch_size < 1 or batch_size > len(rows) or min(limit, repeats) < 1 or warmups < 0:
        raise ValueError("Invalid batch size, repetition count, warmup count or generation cap")
    waveforms = [row["waveform"] for row in rows]
    batches = [waveforms[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    warm = [timed(transcribe, batches[i % len(batches)], synchronize)[0] for i in range(warmups)]
    runs, transcripts = [], {}
    for _ in range(repeats):
        batch_seconds, outputs = [], []
        for batch in batches:
            seconds, batch_outputs = timed(transcribe, batch, synchronize)
            batch_seconds.append(seconds)
            outputs.extend(batch_outputs)
        texts = [text for text, _ in outputs]
        counts = [count for _, count in outputs]
        key = digest(texts)
        if key not in transcripts:
            transcripts[key] = dict(
                texts=texts,
                token_counts=counts,
                empty=sum(not text.strip() for text in texts),
                capped=sum(count == limit for count in counts if count is not None),
                counts_available=any(count is not None for count in counts),
                **quality(texts, [row["reference"] for row in rows], language, normalizer),
            )
        audio_seconds = sum(row["seconds"] for row in rows)
        total = sum(batch_seconds)
        runs.append(
            dict(
                batch_seconds=batch_seconds,
                seconds=total,
                transcripts_sha256=key,
                audio_seconds=audio_seconds,
                rtfx=audio_seconds / total,
                files_s=len(rows) / total,
            )
        )
    combined = [duration for run in runs for duration in run["batch_seconds"]]
    return dict(
        warmup_seconds=warm,
        runs=runs,
        transcripts=transcripts,
        median_rtfx=median(run["rtfx"] for run in runs),
        median_files_s=median(run["files_s"] for run in runs),
        batch_p50_ms=1000 * percentile(combined, 0.50),
        batch_p95_ms=1000 * percentile(combined, 0.95),
    )
