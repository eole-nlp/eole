"""Timestamp requests and caption output shared by audio predictors."""

import json
from typing import get_args

from eole.config.inference import TimestampMode


def wants_words(mode):
    return mode in ("word", "both")


def timestamp_mode(settings, default):
    """Resolve a request without carrying the previous request's mode forward."""
    mode = settings.get("timestamps", settings.get("timestamps_output", default))
    if settings.get("timestamps_output", mode) != mode:
        raise ValueError("Conflicting timestamps and timestamps_output settings.")
    if mode not in get_args(TimestampMode):
        raise ValueError(f"Unsupported timestamps mode: {mode}")
    return mode


def format_transcription(mode, text, segments, words, *, language, task):
    """Serialize captions in absolute seconds. Keep the legacy single-level JSON arrays."""
    if mode == "none":
        return text
    if mode == "segment":
        payload = segments
    elif mode == "word":
        payload = words
    elif mode == "both":
        payload = {
            "text": text,
            "segments": segments,
            "words": words,
            "meta": {"timestamps": mode, "language": language, "task": task},
        }
    else:
        raise ValueError(f"Unsupported timestamps mode: {mode}")
    return json.dumps(payload, ensure_ascii=False)
