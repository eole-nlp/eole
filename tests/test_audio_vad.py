"""Speech segmentation depends on the detector's score cadence, not its input windows."""

import pytest
import torch

from eole.config.run import VADConfig
from eole.inputters.audio_chunking import AudioChunk
from eole.inputters.audio_vad import VAD_LOADERS, build_speech_detector, speech_chunks
from eole.modules.vad.vad import VADBase


class FixedScoresVAD(VADBase):
    def __init__(self, scores, sample_rate, hop_length):
        super().__init__(sample_rate, hop_length)
        self.scores = torch.tensor(scores)

    def probabilities(self, waveform):
        return self.scores


def _chunks(scores, *, rate=16000, hop=512, trim=0, **settings):
    model = FixedScoresVAD(scores, rate, hop)
    return speech_chunks(torch.zeros(len(scores) * hop - trim), model, **settings)


def test_detector_uses_standalone_defaults_and_engine_overrides(monkeypatch):
    scores = [0.1, 0.5] + [0.4] * 8 + [0.1] * 5
    waveform = torch.zeros(len(scores) * 512)
    model = FixedScoresVAD(scores, 16000, 512)
    config = VADConfig(model_path="local.safetensors")
    monkeypatch.setitem(VAD_LOADERS, config.detector, lambda path, rate: model)
    detect = build_speech_detector(config, 16000)
    assert detect(waveform) == speech_chunks(waveform, model) == [AudioChunk(32, 5600)]
    config.threshold = 0.6
    assert not build_speech_detector(config, 16000)(waveform)
    assert detect(waveform) == [AudioChunk(32, 5600)]
    with pytest.raises(ValueError, match="detector"):
        VADConfig(detector="unknown", model_path="local.safetensors")


def test_score_spacing_and_padding_at_fractional_samples_per_ms():
    # Each score covers 10 ms at 44.1 kHz. A 15 ms pad contributes 661 whole samples.
    scores = [0.0, 0.0, 0.9, 0.8, 0.0, 0.0]
    chunks = _chunks(
        scores, rate=44100, hop=441, min_speech_duration_ms=10, min_silence_duration_ms=10, speech_pad_ms=15
    )
    assert chunks == [AudioChunk(2 * 441 - 661, 4 * 441 + 661)]


@pytest.mark.parametrize("rate,hop", [(0, 512), (16000, -1)])
def test_invalid_timing(rate, hop):
    with pytest.raises(ValueError, match="positive"):
        FixedScoresVAD([], rate, hop)


def test_silence_hysteresis_and_final_partial_window():
    assert not _chunks([])
    assert not _chunks([0.0] * 12)
    assert not _chunks([0.9] * 7 + [0.0] * 5)  # 224 ms is below the default minimum.
    # A brief dip recovers, but five low frames confirm the end at the first low frame.
    scores = [0.4, 0.5, 0.2, 0.2, 0.6] + [0.4] * 4 + [0.1] * 5 + [0.8] * 9
    assert _chunks(scores, trim=123) == [AudioChunk(32, 9 * 512 + 480), AudioChunk(14 * 512 - 480, 23 * 512 - 123)]
    assert not _chunks([0.8] * 8, trim=96)  # Exactly 250 ms is excluded, not rounded up to 256 ms.


def test_padding_splits_a_short_gap_and_clamps_to_the_recording():
    scores = [0.9] * 8 + [0.0, 0.0] + [0.9] * 8
    assert _chunks(scores, rate=8000, hop=256, min_silence_duration_ms=32, speech_pad_ms=50) == [
        AudioChunk(0, 9 * 256),
        AudioChunk(9 * 256, 18 * 256),
    ]
    assert _chunks(scores, threshold=0.95) == []
    assert _chunks(scores, speech_pad_ms=0) == [AudioChunk(0, 18 * 512)]


@pytest.mark.parametrize(
    "options",
    [
        {"threshold": 1.1},
        {"threshold": 0},
        {"speech_pad_ms": -1},
        {"min_speech_duration_ms": -5},
        {"min_silence_duration_ms": float("nan")},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        _chunks([], **options)
