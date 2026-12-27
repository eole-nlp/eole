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
    p.vad_mode = "none"
    return p


def test_sequential_features():
    for attr, value in [
        ("condition_on_previous_text", True),
        ("timestamps_output", "word"),
        ("timestamps_output", "both"),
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
    p.timestamp_resolution = 0.5
    p._tgt_eos_idx = [0]
    p._decode_token_ids = lambda ids: str(ids[0])

    def decode(batch):
        return [([int(x[0]), 102 if x[0] == 10 else 103, 0], 1.0) for x in batch["src"]]

    p._decode_with_fallback_batch = decode
    with patch("eole.predict.audio_predictor.log_mel_spectrogram", side_effect=lambda x, *a, **k: x):
        rows = p._predict_with_timestamps_batched(batch["src"], "cpu")
    assert [[s["text"] for s in row] for row in rows] == [["10", "12"], ["20"], ["30", "34"]]
    assert [row[-1]["end"] for row in rows] == [1.5, 0.5, 2]


def test_audio_warmup_skips_repeated_shape(monkeypatch):
    from eole.predict import translator

    monkeypatch.setattr(translator, "EOLE_COMPILE_MODE", "0")
    p = predictor()
    p.data_type = "audio"
    p.warmup_time = []
    p._log = Mock()
    p.model = Mock()
    p.model.tgt_emb = torch.nn.Embedding(3, 4)
    p._tgt_pad_idx = 0
    decoder = p.model.decoder
    decoder.compiled_shapes = set()
    strategy = Mock(current_predictions=torch.ones(2, dtype=torch.long), src_len=torch.tensor([4, 4]))
    memory = torch.zeros(2, 4, 4)
    p._warmup_compile_translation(strategy, memory, None)
    assert decoder._forward_eager.call_args.kwargs["src_pad_mask"] is None
    decoder.compiled_shapes.add((2, 4))
    p._warmup_compile_translation(strategy, memory, None)
    decoder._init_cache.assert_called_once()
    p.data_type = "text"
    strategy.src_len = torch.tensor([2, 4])
    p._warmup_compile_translation(strategy, memory, None)
    mask = decoder._forward_eager.call_args.kwargs["src_pad_mask"]
    assert mask.tolist() == [[[False, False, True, True]], [[False, False, False, False]]]


def test_whisper_length_includes_forced_tokens():
    import pytest

    p = predictor()
    p.model.decoder = Mock(kvcache_maxsize=8)
    p._decoder_prefix_ids = [1, 2, 3, 4]
    p.max_length = 8
    batch = {"src": torch.zeros(1, 80, 10), "srclen": torch.tensor([10])}
    with patch("eole.predict.translator.Translator.predict_batch") as translate:
        p.predict_batch(batch, attn_debug=False)
        translate.assert_called_once()
        assert batch["tgt"].tolist() == [[1, 2, 3, 4]]
        p.max_length = 9
        with pytest.raises(ValueError, match="exceeds decoder capacity"):
            p.predict_batch(batch, attn_debug=False)
        p.max_length = 8
        batch["tgt"] = torch.ones(1, 9, dtype=torch.long)
        with pytest.raises(ValueError, match="prefix length"):
            p.predict_batch(batch, attn_debug=False)
        translate.assert_called_once()
