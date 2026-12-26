"""Select audio chunks independently of feature extraction and decoding."""

from functools import partial
from typing import NamedTuple


class AudioChunk(NamedTuple):
    """Absolute, half-open sample offsets into the original waveform."""

    start_sample: int
    end_sample: int


def merge_speech_chunks(speech, max_chunk_samples, max_gap_samples) -> list[AudioChunk]:
    """Group ordered speech intervals without removing gaps or exceeding the decoder window."""
    if max_chunk_samples <= 0 or max_gap_samples < 0:
        raise ValueError("Expected a positive window and a non-negative gap.")
    chunks = []
    for start, end in speech:
        if chunks:
            previous = chunks[-1]
            if end - previous.start_sample <= max_chunk_samples and start - previous.end_sample <= max_gap_samples:
                chunks[-1] = AudioChunk(previous.start_sample, end)
                continue
        # Divide continuous speech evenly rather than leaving a tiny final window.
        count = (end - start + max_chunk_samples - 1) // max_chunk_samples
        for remaining in range(count, 0, -1):
            stop = start + (end - start) // remaining
            chunks.append(AudioChunk(start, stop))
            start = stop
    return chunks


def chunks_with_speech(chunks, speech) -> list[AudioChunk]:
    """Keep whole chunks that overlap speech. Both inputs are ordered by sample offset."""
    spans = iter(speech)
    span = next(spans, None)
    kept = []
    for chunk in chunks:
        while span is not None and span.end_sample <= chunk.start_sample:
            span = next(spans, None)
        if span is None:
            break
        if span.start_sample < chunk.end_sample:
            kept.append(chunk)
    return kept


def energy_chunks(waveform, max_chunk_samples, search_window_samples, energy_window_samples) -> list[AudioChunk]:
    """Split at quiet points near each window's end without dropping or duplicating samples."""
    if max_chunk_samples <= 0 or not 0 <= search_window_samples < max_chunk_samples or energy_window_samples <= 0:
        raise ValueError("Expected positive windows and a search window shorter than the chunk (zero disables search).")
    chunks = []
    start = 0
    total = waveform.shape[0]
    while start < total:
        end = min(start + max_chunk_samples, total)
        if end < total and search_window_samples:
            search_start = end - search_window_samples
            if search_window_samples <= energy_window_samples:
                end = (search_start + end) // 2
            else:
                # The reference excludes the final exact-fit window and prefers the earliest tie.
                windows = waveform[search_start : end - 1].unfold(0, energy_window_samples, energy_window_samples)
                energy = windows.square().mean(dim=1).sqrt()
                end = search_start + int(energy.argmin()) * energy_window_samples
        chunks.append(AudioChunk(start, end))
        start = end
    return chunks


def _energy_chunker(audio):
    return partial(
        energy_chunks,
        max_chunk_samples=round(audio.chunk_length * audio.sample_rate),
        search_window_samples=round(audio.chunking.search_window_seconds * audio.sample_rate),
        energy_window_samples=audio.chunking.energy_window_samples,
    )


AUDIO_CHUNKERS = {"energy": _energy_chunker}


def build_audio_chunker(audio):
    """Bind a checkpoint's chunking settings once, before processing any recordings."""
    return AUDIO_CHUNKERS[audio.chunking.strategy](audio)
