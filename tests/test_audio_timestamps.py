"""Shared caption contract and Whisper request handling."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eole.config.inference import DecodingConfig
from eole.predict.audio_predictor import AudioPredictor
from eole.predict.audio_settings import audio_defaults
from eole.predict.audio_timestamps import format_transcription, timestamp_mode


def test_timestamp_contract_preserves_caption_fields_and_gaps():
    segments = [dict(text="one", start=1, end=2, score=-0.3), dict(text="two", start=4, end=5, score=0)]
    words = [dict(text="one", start=1.1, end=1.5), dict(text="two", start=4.1, end=4.5)]
    metadata = dict(language="en", task="transcribe")

    def output(mode):
        return format_transcription(DecodingConfig(timestamps=mode).timestamps, "one two", segments, words, **metadata)

    assert output("none") == "one two"
    assert json.loads(output("segment")) == segments
    assert json.loads(output("word")) == words
    assert json.loads(output("both")) == dict(
        text="one two", segments=segments, words=words, meta=dict(timestamps="both", **metadata)
    )


@pytest.mark.parametrize(
    "settings",
    [dict(timestamps="invalid"), dict(timestamps="both", timestamps_output="segment")],
)
def test_invalid_or_conflicting_timestamp_modes_are_rejected(settings):
    with pytest.raises(ValueError):
        timestamp_mode(settings, "none")


@pytest.fixture
def whisper():
    p = object.__new__(AudioPredictor)
    config = DecodingConfig(language="en", task="transcribe", max_length=64, beam_size=3)
    p._defaults = audio_defaults(config)
    p._vad_config = None
    p.model = torch.nn.Linear(1, 1)
    p.model.decoder = SimpleNamespace(kvcache_maxsize=128)
    p.max_length, p.beam_size, p.n_best, p.top_k = 64, 3, 1, 0
    p._sot_id, p._startofprev_id = 4, 5
    p._tgt_vocab = SimpleNamespace(lookup_token=lambda key: {"<|en|>": 1, "<|fr|>": 2, "<|transcribe|>": 3}.get(key, 0))
    p._fallback_temperatures = [0.0]
    p.condition_on_previous_text = p.verbose = p.report_time = p.report_score = False
    p.data_type = "audio"
    p.max_length_ratio = 0
    p.word_timestamp_heads = [[0, 0]]
    return p


def test_whisper_search_settings_are_request_scoped(whisper):
    p = whisper
    p.update_settings(language="fr", max_length=32, beam_size=2, n_best=2, top_k=1, max_length_ratio=0.01)
    assert (p.max_length, p.beam_size, p.n_best, p.top_k, p.max_length_ratio) == (32, 2, 2, 1, 0)
    assert p._max_prompt_length == 15
    for bad in (dict(max_length=2), dict(max_length=129), dict(beam_size=1, n_best=2)):
        with pytest.raises(ValueError):
            p.update_settings(language="en", **bad)
        assert p._decoder_prefix_ids == [4, 2, 3]
        assert (p.max_length, p.beam_size, p.n_best, p.top_k) == (32, 2, 2, 1)
    p.update_settings()
    assert (p.max_length, p.beam_size, p.n_best, p.top_k) == (64, 3, 1, 0)
    assert p._max_prompt_length == 31


def test_whisper_validates_the_effective_prompt_length(whisper):
    p = whisper
    p._tokenizer = Mock()
    p._tokenizer.encode.return_value.ids = list(range(100))
    p.update_settings(initial_prompt="long prompt", condition_on_previous_text=True)
    prefix = p._build_conditioned_prefix(p._initial_prompt_tokens)
    assert prefix == [5, *range(69, 100), 4, 1, 3]
    with pytest.raises(ValueError, match="prefix length"):
        p.update_settings(initial_prompt="long prompt")
    assert p.condition_on_previous_text
    p.update_settings()
    assert not p._initial_prompt_tokens and p._tgt_start_with == 4


def test_whisper_both_uses_word_path_and_matching_request_metadata(whisper):
    p = whisper
    p.word_timestamp_heads = None
    with pytest.raises(ValueError, match="word_timestamp_heads"):
        p.update_settings(timestamps="both")
    p.word_timestamp_heads = [[0, 0]]
    p.update_settings(timestamps_output="both", language="fr", condition_on_previous_text=True)
    assert p._decoder_prefix_ids == [4, 2, 3] and not p._can_batch_audio()
    with pytest.raises(ValueError, match="Language"):
        p.update_settings(language="unknown", timestamps="segment")
    assert p._decoder_prefix_ids == [4, 2, 3] and p.timestamps_output == "both"
    segments = [dict(text="Été", start=1, end=2, score=-0.5)]
    words = [dict(text="Été", start=1.1, end=1.9)]
    p._predict_with_timestamps = Mock(return_value=(segments, words))
    batch = {"src_type": "waveform", "src": [torch.zeros(10), torch.zeros(15)]}
    scores, _, predictions = p._predict([(batch, 0)])
    assert scores == [[-0.5], [-0.5]] and p._predict_with_timestamps.call_count == 2
    assert json.loads(predictions[0][0]) == dict(
        text="Été",
        segments=segments,
        words=words,
        meta=dict(timestamps="both", language="fr", task="transcribe"),
    )
    p.update_settings()
    assert p._decoder_prefix_ids == [4, 1, 3] and p._can_batch_audio() and p.timestamps_output == "none"
