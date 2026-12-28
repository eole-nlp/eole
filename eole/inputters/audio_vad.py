"""Speech intervals on the original audio timeline."""

from functools import partial
from math import isfinite

from eole.inputters.audio_chunking import AudioChunk
from eole.modules.vad.vad import VADBase


# Speech boundaries and padding follow the Silero Team's get_speech_timestamps():
# https://github.com/snakers4/silero-vad/blob/v6.2.1/src/silero_vad/utils_vad.py#L212-L455
def _speech_intervals(probabilities, hop_length, length, threshold, min_speech, min_silence):
    """End speech at the first low score once enough silence has elapsed."""
    negative_threshold = max(threshold - 0.15, 0.01)
    start = silence = None
    for i, probability in enumerate(probabilities):
        sample = i * hop_length
        if probability >= threshold:
            silence = None
            if start is None:
                start = sample
        elif start is not None and probability < negative_threshold:
            if silence is None:
                silence = sample
            if sample - silence >= min_silence:
                if silence - start > min_speech:
                    yield AudioChunk(start, silence)
                start = silence = None
    if start is not None and length - start > min_speech:
        yield AudioChunk(start, length)


def speech_chunks(
    waveform,
    model: VADBase,
    *,
    threshold=None,
    min_speech_duration_ms=None,
    min_silence_duration_ms=None,
    speech_pad_ms=None,
) -> list[AudioChunk]:
    """Detect speech in a mono waveform sampled at ``model.sample_rate``.

    Omitted settings use the detector's checkpoint defaults. Return non-overlapping,
    half-open sample intervals, sharing short gaps between adjacent intervals.
    """
    defaults = model.inference
    if threshold is None:
        threshold = defaults.threshold
    if min_speech_duration_ms is None:
        min_speech_duration_ms = defaults.min_speech_duration_ms
    if min_silence_duration_ms is None:
        min_silence_duration_ms = defaults.min_silence_duration_ms
    if speech_pad_ms is None:
        speech_pad_ms = defaults.speech_pad_ms
    if not 0 < threshold <= 1:
        raise ValueError("Speech threshold must be in (0, 1].")
    durations = (min_speech_duration_ms, min_silence_duration_ms, speech_pad_ms)
    if not all(isfinite(value) and value >= 0 for value in durations):
        raise ValueError("Speech and silence durations and padding must be finite and non-negative.")
    length = waveform.numel()
    intervals = _speech_intervals(
        model.probabilities(waveform).tolist(),
        model.hop_length,
        length,
        threshold,
        min_speech_duration_ms * model.sample_rate / 1000,
        min_silence_duration_ms * model.sample_rate / 1000,
    )
    pad = int(speech_pad_ms * model.sample_rate / 1000)
    chunks = []
    for start, end in intervals:
        if chunks:
            previous = chunks[-1]
            gap_pad = min(pad, (start - previous.end_sample) // 2)
            chunks[-1] = AudioChunk(previous.start_sample, previous.end_sample + gap_pad)
            start -= gap_pad
        else:
            start = max(0, start - pad)
        chunks.append(AudioChunk(start, end))
    if chunks:
        last = chunks[-1]
        chunks[-1] = AudioChunk(last.start_sample, min(length, last.end_sample + pad))
    return chunks


def _load_silero(path, sample_rate, **kwargs):
    from eole.modules.vad.silero import SileroVAD

    return SileroVAD.from_file(path, sample_rate, **kwargs)


VAD_LOADERS = {"silero": _load_silero}


def build_speech_detector(config, sample_rate, *, token=None):
    """Bind settings per predictor, loading the model only on the first enabled recording."""
    if config is None:
        return None
    load = partial(VAD_LOADERS[config.detector], config.model_path, sample_rate, token=token, revision=config.revision)
    overrides = config.speech_overrides()
    model = None

    def detect(waveform):
        nonlocal model
        if model is None:
            model = load()
        return speech_chunks(waveform, model, **overrides)

    return detect
