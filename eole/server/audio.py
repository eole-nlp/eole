"""Bounded transcription on the server's existing inference queue."""

import asyncio

from eole.inputters.audio_utils import load_audio
from eole.predict.streamer import GenerationCancelled

MAX_BYTES = 8 * 1024 * 1024
MAX_SECONDS = 120


class InvalidAudio(ValueError):
    """The recording or selected model cannot be used for transcription."""


def decode_recording(data: bytes, sample_rate: int):
    """Decode a bounded upload to mono samples, never interpreting it as a server path."""
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        raise InvalidAudio("Expected an encoded audio recording of at most 8 MiB.")
    try:
        waveform = load_audio(data, sample_rate=sample_rate, max_seconds=MAX_SECONDS)
    except (RuntimeError, ValueError) as exc:
        raise InvalidAudio(f"Send a valid audio recording of at most {MAX_SECONDS} seconds.") from exc
    if waveform.numel() < sample_rate // 10:
        raise InvalidAudio("The recording is too short.")
    return waveform


def check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled()


async def transcribe(model, recording: bytes, *, cancel_event=None) -> str:
    """Transcribe one encoded recording. The caller prepares and holds the model lease."""
    check_cancelled(cancel_event)
    engine = model.engine
    if engine.config.world_size != 1 or engine.config.data_type != "audio":
        raise InvalidAudio("Transcription requires a single-process audio model.")
    waveform = await asyncio.to_thread(decode_recording, recording, engine.predictor.sample_rate)
    check_cancelled(cancel_event)
    settings = {"task": "transcribe", "timestamps": "none", "n_best": 1}
    task = asyncio.create_task(model.infer_async([waveform], settings=settings))
    try:
        _, predictions = await asyncio.shield(task)
    finally:
        # Drain the worker before the caller releases the model on disconnect.
        if not task.done():
            await asyncio.shield(task)
    check_cancelled(cancel_event)
    return predictions[0][0].strip()
