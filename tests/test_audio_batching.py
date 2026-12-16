from unittest.mock import Mock, patch

import torch

from eole.inputters.audio_utils import tensorify_audio
from eole.predict.audio_predictor import AudioPredictor


def predictor():
    p = object.__new__(AudioPredictor)
    p.model = torch.nn.Linear(1, 1)
    p.no_timestamps_token_id = 100
    p.chunk_samples = p.n_frames = p.sample_rate = 4
    p._mel_transform = None
    p._fallback_temperatures = [0.0]
    p.condition_on_previous_text = False
    p.timestamps_output = "none"
    return p


def test_sequential_features():
    for attr, value in [
        ("condition_on_previous_text", True),
        ("timestamps_output", "word"),
        ("_fallback_temperatures", [0.0, 0.2]),
    ]:
        p = predictor()
        assert p._can_batch_audio()
        setattr(p, attr, value)
        assert not p._can_batch_audio()


def test_independent_seeks_and_row_removal():
    p = predictor()
    clips = [torch.arange(n, dtype=torch.float) + offset for n, offset in [(6, 10), (2, 20), (8, 30)]]
    batch = tensorify_audio([({"src": x, "audio_file": str(i)}, i) for i, x in enumerate(clips)], "cpu")
    assert batch["srclen"].tolist() == [6, 2, 8]
    assert batch["audio_file"] == ["0", "1", "2"]
    p._decode_with_fallback_batch = Mock(side_effect=lambda batch: [([int(x[0])], 1.0) for x in batch["src"]])
    p._parse_timestamp_tokens = lambda ids, seek, beg: ([{"text": ids[0], "end": 99}], 2 if ids[0] == 10 else 4)
    with patch("eole.predict.audio_predictor.log_mel_spectrogram", side_effect=lambda x, *a, **k: x):
        rows = p._predict_with_timestamps_batched(batch["src"], "cpu")
    assert [[s["text"] for s in row] for row in rows] == [[10, 12], [20], [30, 34]]
    assert [row[-1]["end"] for row in rows] == [1.5, 0.5, 2]
