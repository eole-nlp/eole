"""Resolve per-request audio options without changing the predictor's model settings."""

from eole.config.inference import DecodingConfig
from eole.predict.audio_timestamps import timestamp_mode

# Only search options can be forwarded to Inference.update_settings. In particular,
# mel bins are not a sequence length and the decoder prompt belongs to the model.
_SEARCH_FIELDS = {
    "beam_size",
    "n_best",
    "min_length",
    "max_length",
    "top_k",
    "top_p",
    "temperature",
    "presence_penalty",
    "frequency_penalty",
    "ban_unk_token",
    "block_ngram_repeat",
    "ratio",
    "stepwise_penalty",
    "verbose",
}


def audio_defaults(config):
    fields = _SEARCH_FIELDS | {
        "ignore_when_blocking",
        "language",
        "task",
        "initial_prompt",
        "condition_on_previous_text",
        "vad_mode",
        "transcript_mode",
        "refine_word_timestamps",
        "timestamps",
    }
    return {key: getattr(config, key) for key in fields}


def audio_request(defaults, overrides, vad=None):
    """Validate against the engine defaults, never the previous request."""
    if "alignment" in overrides:
        raise ValueError("Configure alignment on the engine, not the request.")
    if "vad" in overrides:
        raise ValueError("Configure vad on the engine; requests may only change vad_mode.")
    values = {key: overrides.get(key, default) for key, default in defaults.items()}
    values["timestamps"] = timestamp_mode(overrides, defaults["timestamps"])
    request = DecodingConfig(**values)
    if request.vad_mode != "none" and vad is None:
        raise ValueError("vad_mode requires a detector configured with vad.model_path.")
    if not 1 <= request.n_best <= request.beam_size:
        raise ValueError("Transcription requires 1 <= n_best <= beam_size.")
    return request


def search_settings(request, vocab):
    settings = request.model_dump(include=_SEARCH_FIELDS)
    settings["ignore_when_blocking"] = set(request.ignore_when_blocking)
    settings["_exclusion_idxs"] = {vocab[token] for token in request.ignore_when_blocking}
    return settings
