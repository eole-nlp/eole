"""Whisper window selection, prompts and absolute caption times with an offline detector."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eole.config.run import PredictConfig, VADConfig
from eole.inputters.audio_chunking import AudioChunk
from eole.modules.vad.silero import SileroVAD
from eole.predict.alignment import build_aligner
from eole.predict.audio_predictor import AudioPredictor
from eole.predict.inference import request_settings
from eole.predict.translator import Translator


def test_prediction_vad_config(tmp_path):
    options = dict(model_path=str(tmp_path), src="unused", data_type="audio")
    for path in ("./vad", "org/silero"):
        config = PredictConfig(**options, vad=path)
        assert config.vad == VADConfig(model_path=path)
        assert config.vad_mode == "none" and not config.vad.speech_overrides()
    config = PredictConfig(**options, vad=' {"model_path":"./vad","threshold":0.6}')
    assert config.vad.speech_overrides() == {"threshold": 0.6}
    with pytest.raises(ValueError, match="vad"):
        PredictConfig(**options, vad='{"model_path":')
    with pytest.raises(ValueError, match="vad.model_path"):
        PredictConfig(**options, vad_mode="chunk_skip")
    with pytest.raises(ValueError, match="vad_mode"):
        PredictConfig(**options, vad_mode="unknown")
    with pytest.raises(ValueError, match="Whisper"):
        PredictConfig(**options, engine="ct2", vad=config.vad)
    for invalid in (dict(threshold=0), dict(speech_pad_ms=-1), dict(max_merge_gap_ms=-1)):
        with pytest.raises(ValueError):
            VADConfig(model_path="./vad", **invalid)


def test_only_the_operator_can_configure_alignment(tmp_path):
    checkpoint = dict(model={"architecture": "whisper"}, inference=dict(alignment={"model_path": "other/model"}))
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    options = dict(model_path=str(tmp_path), src="unused", data_type="audio")
    assert PredictConfig(**options).alignment is None
    for value in ("./local", {"model_path": "./local"}, '{"model_path":"./local"}'):
        options["alignment"] = value
        assert PredictConfig(**options).alignment.model_path == "./local"
    with pytest.raises(ValueError, match="translated"):
        PredictConfig(**options, task="translate", timestamps="both")
    with pytest.raises(ValueError, match="engine=eole"):
        PredictConfig(**options, engine="ct2")
    with pytest.raises(ValueError, match="data_type=audio"):
        PredictConfig(**{**options, "data_type": "text"})


def test_vad_revision_is_independent_of_transcription_revision(tmp_path):
    config = PredictConfig(
        model_path="org/whisper",
        revision="a" * 40,
        src="unused",
        data_type="audio",
        vad=json.dumps(dict(model_path="org/silero", revision="b" * 40)),
    )
    assert config.revision == "a" * 40 and config.vad.revision == "b" * 40
    with pytest.raises(ValueError, match="commit SHA"):
        VADConfig(model_path="org/silero", revision="main")
    with pytest.raises(ValueError, match="vad.revision requires"):
        VADConfig(model_path=str(tmp_path), revision="a" * 40)


@pytest.mark.parametrize("settings", [{"vad_mode": "segment"}, {"vad": {"model_path": "org/model-chosen"}}])
def test_predict_config_ignores_checkpoint_vad_settings(tmp_path, settings):
    checkpoint = dict(model={"architecture": "whisper"}, inference=dict(max_length=96, **settings))
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    options = dict(model_path=str(tmp_path), src="unused", data_type="audio")
    config = PredictConfig(**options)
    assert config.vad is None and config.vad_mode == "none" and config.max_length == 96
    options["vad"] = dict(model_path="./vad")
    assert PredictConfig(**options).vad_mode == "none"
    config = PredictConfig(**options, vad_mode="chunk_skip")
    assert config.vad.model_path == "./vad" and config.vad_mode == "chunk_skip"


@pytest.fixture
def whisper(tmp_path, monkeypatch):
    import pyonmttok

    tokens = ["<unk>", "<|sot|>", "<|en|>", "<|transcribe|>", "<|startofprev|>", "<|eos|>", "one", " two", " last"]
    vocab = pyonmttok.build_vocab_from_tokens(tokens)
    config = PredictConfig(
        model_path=str(tmp_path),
        src="unused",
        data_type="audio",
        language="en",
        task="transcribe",
        fallback_temperatures=[0.0],
        vad=dict(model_path="./vad", max_merge_gap_ms=100),
    )
    model_config = SimpleNamespace(
        encoder=SimpleNamespace(
            sample_rate=16000, chunk_length=1, n_fft=400, hop_length=160, num_mel_bins=80, timestamp_resolution=0.02
        ),
        no_timestamps_token_id=10,
        word_timestamp_heads=[[0, 0]],
        add_estimator=False,
        estimator_type="average",
    )
    model = torch.nn.Linear(1, 1)
    model.decoder = SimpleNamespace(kvcache_maxsize=448)
    predictor = AudioPredictor(
        model,
        {"src": vocab, "tgt": vocab, "decoder_start_token": "<|sot|>", "specials": {"eos_token": "<|eos|>"}},
        config,
        model_config,
        global_scorer=SimpleNamespace(has_cov_pen=False),
        device_id=-1,
        prepare_projections=False,
        report_score=False,
    )
    monkeypatch.setattr("eole.predict.audio_predictor.log_mel_spectrogram", lambda audio, *a, **kw: audio)
    return predictor


def _predict(predictor, *waveforms):
    batch = {"src_type": "waveform", "src": list(waveforms)}
    return predictor._predict([(batch, 0)])


def test_detector_is_lazy_reused_and_not_request_configurable(whisper, monkeypatch):
    model = SileroVAD()
    model.probabilities = Mock(return_value=torch.zeros(10))
    load = Mock(return_value=model)
    monkeypatch.setattr(SileroVAD, "from_file", load)
    waveform = torch.zeros(5120)
    whisper._decode_with_fallback = Mock(return_value=([6, 5], -1))
    assert _predict(whisper, waveform)[2] == [["one"]]
    load.assert_not_called()
    for mode in ("segment", "chunk_skip"):
        with request_settings(whisper, dict(vad_mode=mode, timestamps="both")):
            scores, _, predictions = _predict(whisper, waveform)
            payload = json.loads(predictions[0][0])
            assert scores == [[0.0]] and not payload["text"] and not payload["words"] and not payload["segments"]
        assert whisper.vad_mode == "none" and whisper._decoder_prefix_ids == [1, 2, 3]
    load.assert_called_once_with("./vad", 16000, token=None, revision=None)
    assert model.probabilities.call_count == 2 and whisper._decode_with_fallback.call_count == 1
    with pytest.raises(ValueError, match="engine"):
        whisper.update_settings(vad=dict(model_path="./other"))
    whisper._vad_config = None
    with pytest.raises(ValueError, match="vad.model_path"):
        whisper.update_settings(vad_mode="segment")


def test_failed_detector_load_is_not_silence(whisper, monkeypatch):
    load = Mock(side_effect=FileNotFoundError)
    monkeypatch.setattr(SileroVAD, "from_file", load)
    for _ in range(2):
        with pytest.raises(FileNotFoundError), request_settings(whisper, dict(vad_mode="segment")):
            _predict(whisper, torch.zeros(100))
        assert whisper.vad_mode == "none"
    assert load.call_count == 2


def test_segment_prompt_and_suppression_are_request_scoped(whisper, monkeypatch):
    monkeypatch.setattr(Translator, "_decode_and_generate", lambda *a, **kw: (torch.zeros(1, 16), None))

    def logits(step):
        return whisper._decode_and_generate(None, None, None, step=step)[0]

    with request_settings(whisper, dict(vad_mode="segment")):
        assert whisper._decoder_prefix_ids == [1, 2, 3, 10]
        assert logits(2).isfinite().all() and logits(None).isfinite().all()
        assert logits(3)[:, :10].isfinite().all() and logits(3)[:, 10:].isneginf().all()
    assert logits(3).isfinite().all()
    with pytest.raises(ValueError, match="prefix length"):
        whisper.update_settings(vad_mode="segment", max_length=3)
    assert whisper.vad_mode == "none" and whisper._decoder_prefix_ids == [1, 2, 3]


@pytest.mark.parametrize("timestamps", ["none", "segment", "word", "both"])
def test_segment_windows_use_original_samples_and_unpadded_word_times(whisper, timestamps):
    whisper.update_settings(vad_mode="segment", timestamps=timestamps, condition_on_previous_text=True)
    whisper._detect_speech = Mock(return_value=[AudioChunk(32, 3232), AudioChunk(4032, 6432), AudioChunk(32032, 38432)])
    waveform = torch.arange(38432, dtype=torch.float)
    prefixes = []

    def decode(batch):
        prefixes.append(whisper._decoder_prefix_ids)
        start = 32 if len(prefixes) == 1 else 32032
        torch.testing.assert_close(batch["src"][0, :6400], waveform[start : start + 6400])
        assert not batch["src"][0, 6400:].any()
        return [6, 7, 5], -0.5

    def attention(ids, mel, device, prefix):
        # The first two text tokens are predicted by the last prompt row and the following row.
        weights = torch.zeros(1, 1, len(prefix) + len(ids), 50)
        weights[0, 0, len(prefix) - 1, :10] = 1
        weights[0, 0, len(prefix), 10:20] = 1
        return [weights]

    whisper._decode_with_fallback = decode
    whisper._collect_cross_attention = attention
    whisper._tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join({6: "one", 7: " two"}[i] for i in ids))
    scores, _, predictions = _predict(whisper, waveform)
    assert scores == [[-0.5]]
    assert prefixes == [[1, 2, 3, 10], [4, 6, 7, 1, 2, 3, 10]]
    assert whisper._decoder_prefix_ids == prefixes[0]
    output = predictions[0][0]
    if timestamps == "none":
        assert output == "one two one two"
        return
    result = json.loads(output)
    if timestamps in ("both", "segment"):
        segments = result["segments"] if timestamps == "both" else result
        assert [(s["start"], s["end"]) for s in segments] == [(0.002, 0.402), (2.002, 2.402)]
    if timestamps in ("both", "word"):
        words = result["words"] if timestamps == "both" else result
        assert [w["text"] for w in words] == ["one", "two"] * 2
        assert [(w["start"], w["end"]) for w in words] == [
            (0.002, 0.202),
            (0.202, 0.402),
            (2.002, 2.202),
            (2.202, 2.402),
        ]


@pytest.mark.parametrize("mode", ["none", "chunk_skip", "segment"])
def test_external_aligner_uses_only_committed_samples_without_whisper_heads(whisper, monkeypatch, mode):
    config = PredictConfig(model_path="org/whisper", src="unused", data_type="audio", alignment="./ctc")
    whisper.external_aligner = build_aligner(config, whisper.sample_rate, whisper._dev)
    whisper.word_timestamp_heads = None
    whisper._collect_cross_attention = Mock(side_effect=AssertionError("unexpected DTW"))
    whisper._detect_speech = Mock(return_value=[AudioChunk(32, 8032), AudioChunk(12032, 16000)])
    whisper._decode_with_fallback = Mock(return_value=([6, 5], -1.0))
    waveform = torch.arange(16000, dtype=torch.float)
    aligned = []

    def align(samples, text, *, language, refine_word_timestamps):
        assert language == "en" and refine_word_timestamps is None
        offset = int(samples[0])
        assert torch.equal(samples, waveform[offset : offset + len(samples)])
        aligned.append((offset, len(samples), text))
        return dict(text=text, words=[dict(text=text, start=0, end=0.02)], alignment_error=None, unaligned_words=[])

    load = Mock(return_value=SimpleNamespace(align_audio=align))
    monkeypatch.setattr("eole.predict.alignment.providers.load_aligner", load)
    for timestamps in ("none", "segment"):
        with request_settings(whisper, dict(timestamps=timestamps)):
            _predict(whisper, waveform)
    load.assert_not_called()
    with pytest.raises(ValueError, match="engine"):
        whisper.update_settings(alignment={"model_path": "other/model"})
    with pytest.raises(ValueError, match="translated"):
        whisper.update_settings(task="translate", timestamps="word")
    if mode == "segment":
        whisper._decode_with_fallback = Mock(side_effect=[([6, 5], -1.0), ([7, 5], -0.5)])
        expected = [(32, 8000, "one"), (12032, 3968, "two")]
    else:
        # The uncommitted second word is decoded again in the next window.
        whisper._decode_with_fallback = Mock(side_effect=[([11, 6, 36, 7], -1.0), ([11, 7, 36, 5], -0.5)])
        expected = [(0, 8000, "one"), (8000, 8000, "two")]
    with request_settings(whisper, dict(vad_mode=mode, timestamps="both", condition_on_previous_text=True)):
        result = json.loads(_predict(whisper, waveform)[2][0][0])
    load.assert_called_once_with("./ctc", 16000, torch.device("cpu"))
    assert aligned == expected and result["text"] == "one two"
    assert [word["start"] for word in result["words"]] == [start / 16000 for start, _, _ in expected]
    assert whisper.timestamps_output == "none" and whisper.external_aligner.provider is load.return_value


def _mock_two_word_alignment(whisper):
    """The two words meet halfway through the window, inside the pause."""
    whisper._decode_with_fallback = Mock(return_value=([6, 7, 5], -0.5))
    weights = torch.zeros(1, 1, 6, 50)
    weights[0, 0, 3, :25] = 1
    weights[0, 0, 4, 25:] = 1
    whisper._collect_cross_attention = Mock(return_value=[weights])


@pytest.mark.parametrize("timestamps", ["word", "both"])
def test_segment_word_times_use_original_gaps_without_changing_windows(whisper, timestamps):
    _mock_two_word_alignment(whisper)
    whisper._vad_config = VADConfig(model_path="./vad")
    whisper._tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join({6: "one", 7: " two"}[i] for i in ids))
    whisper._detect_speech = Mock(return_value=[AudioChunk(32, 4832), AudioChunk(11232, 16032)])
    with request_settings(whisper, dict(vad_mode="segment", timestamps=timestamps)):
        result = json.loads(_predict(whisper, torch.ones(16032))[2][0][0])
    whisper._detect_speech.assert_called_once()
    whisper._decode_with_fallback.assert_called_once()
    whisper._collect_cross_attention.assert_called_once()
    if timestamps == "both":
        assert result["segments"] == [dict(text="one two", start=0.002, end=1.002, score=-0.5)]
        result = result["words"]
    assert result == [dict(text="one", start=0.002, end=0.302), dict(text="two", start=0.702, end=1.002)]


@pytest.mark.parametrize("mode", ["none", "chunk_skip"])
def test_timestamp_seeking_does_not_trim_word_edges_to_speech_spans(whisper, mode):
    _mock_two_word_alignment(whisper)
    whisper.update_settings(vad_mode=mode, timestamps="word")
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 4800), AudioChunk(11200, 16000)])
    words = json.loads(_predict(whisper, torch.ones(16000))[2][0][0])
    assert words == [dict(text="one", start=0, end=0.5), dict(text="two", start=0.5, end=1)]
    assert whisper._detect_speech.call_count == (1 if mode == "chunk_skip" else 0)


@pytest.mark.parametrize("mode", ["none", "chunk_skip", "segment"])
@pytest.mark.parametrize("capacity", [8, 448])
def test_full_decoder_context_aligns_the_last_word_without_eos(whisper, mode, capacity):
    whisper.model.decoder.kvcache_maxsize = capacity
    whisper.update_settings(max_length=capacity, vad_mode=mode, timestamps="word")
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 6400)])
    # Search returns a prediction for the final input position, not an extra decoder position.
    ids = [7] * (capacity - len(whisper._decoder_prefix_ids)) + [8]
    whisper._decode_with_fallback = Mock(return_value=(ids, -1.0))

    def attention(inputs, mel, device, prefix):
        assert len(prefix) + len(inputs) == capacity and inputs == ids[:-1]
        return [torch.zeros(1, 1, capacity, 50)]

    whisper._collect_cross_attention = attention
    words = json.loads(_predict(whisper, torch.zeros(6400))[2][0][0])
    assert [word["text"] for word in words] == ["two"] * (len(ids) - 1) + ["last"]
    assert all(0 <= word["start"] <= word["end"] <= 0.4 for word in words)
    assert words[-1]["end"] == 0.4


@pytest.mark.parametrize("mode", ["none", "chunk_skip", "segment"])
@pytest.mark.parametrize("condition", [False, True])
def test_word_alignment_replays_decode_prefix_for_each_window(whisper, mode, condition):
    whisper._tokenizer = Mock()
    whisper._tokenizer.encode.return_value.ids = [8]
    whisper._tokenizer.decode.return_value = "one"
    whisper.update_settings(
        vad_mode=mode, timestamps="word", initial_prompt="last", condition_on_previous_text=condition
    )
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 32000)])
    decoded, aligned = [], []

    def decode(batch):
        decoded.append(whisper._decoder_prefix_ids.copy())
        return [6, 5], -1.0

    def attention(inputs, mel, device, prefix):
        aligned.append(prefix.copy())
        return [torch.zeros(1, 1, len(prefix) + len(inputs), 50)]

    whisper._decode_with_fallback = decode
    whisper._collect_cross_attention = attention
    _predict(whisper, torch.ones(32000))
    controls = [1, 2, 3, 10] if mode == "segment" else [1, 2, 3]
    initial = [4, 8, *controls]
    second = [4, 8, 6, *controls] if condition else initial
    assert decoded == [initial, second]
    assert aligned == decoded


def test_alignment_uses_the_bounded_initial_prompt(whisper):
    whisper._tokenizer = Mock()
    whisper._tokenizer.encode.return_value.ids = [7] * 460
    whisper._tokenizer.decode.return_value = "one"
    whisper.update_settings(
        initial_prompt="long", condition_on_previous_text=True, max_length=80, vad_mode="chunk_skip", timestamps="word"
    )
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 16000)])
    whisper._decode_with_fallback = Mock(return_value=([6, 5], -1.0))

    def attention(inputs, mel, device, prefix):
        assert prefix == [4, *([7] * 39), 1, 2, 3]
        return [torch.zeros(1, 1, len(prefix) + len(inputs), 50)]

    whisper._collect_cross_attention = attention
    assert json.loads(_predict(whisper, torch.zeros(16000))[2][0][0])[0]["text"] == "one"


def test_segment_word_boundary_is_independent_of_encoder_padding(whisper):
    whisper.update_settings(vad_mode="segment", timestamps="word")
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 6400)])
    whisper._decode_with_fallback = Mock(return_value=([6, 7, 5], -1.0))
    base = torch.full((1, 1, 6, 50), 0.001)
    base[0, 0, 3, :17] = 0.032
    base[0, 0, 4, 17:20] = 0.1
    results = []
    for row in (3, 4):
        # Only the padded 30 frames differ. Each attention row still sums to one.
        weights = base.clone()
        weights[0, 0, row, 20:23] = 0.1
        weights[..., 23:] += (1 - weights.sum(-1, keepdim=True)) / 27
        whisper._collect_cross_attention = Mock(return_value=[weights])
        results.append(json.loads(_predict(whisper, torch.ones(6400))[2][0][0]))
    assert results[0] == results[1]
    assert results[0][1] == dict(text="two", start=0.34, end=0.4)


@pytest.mark.parametrize("samples", [1, 320, 640, 960])
def test_shorter_than_median_filter_padding(whisper, samples):
    whisper.update_settings(vad_mode="segment", timestamps="word")
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, samples)])
    whisper._decode_with_fallback = Mock(return_value=([6, 5], -1.0))
    whisper._collect_cross_attention = Mock(return_value=[torch.ones(1, 1, 5, 50)])
    words = json.loads(_predict(whisper, torch.ones(samples))[2][0][0])
    assert words == [dict(text="one", start=0, end=samples / 16000)]


@pytest.mark.parametrize("ending,expected_end", [([5], 0.5), ([7, 5], 1.0), ([7], 1.0)])
def test_chunk_skip_word_time_follows_the_last_text_segment(whisper, ending, expected_end):
    whisper.update_settings(vad_mode="chunk_skip", timestamps="both")
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 8000)])
    whisper._decode_with_fallback = Mock(return_value=([11, 6, 36, *ending], -1.0))
    whisper._collect_cross_attention = Mock(return_value=[torch.zeros(1, 1, 6 + len(ending), 50)])
    result = json.loads(_predict(whisper, torch.ones(16000))[2][0][0])
    assert result["words"][-1]["end"] == result["segments"][-1]["end"] == expected_end


@pytest.mark.parametrize("mode", ["none", "chunk_skip"])
@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize("samples", [12000, 16000])
def test_timestamp_seek_commits_trailing_text_once(whisper, mode, truncated, samples):
    whisper.update_settings(vad_mode=mode, timestamps="both", condition_on_previous_text=True)
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, samples)])
    prefixes = []

    def decode(batch):
        prefixes.append(whisper._decoder_prefix_ids)
        if batch["src"][0, 0] == 0:
            return [11, 6, 36, 7] if truncated else [11, 6, 36, 7, 5], -1.0
        assert batch["src"][0, 0] == 8000
        return [11, 7, 36, 5], -0.5

    def attention(ids, mel, device, prefix):
        weights = torch.zeros(1, 1, len(prefix) + len(ids), 50)
        if 6 in ids and 7 in ids:
            weights[0, 0, len(prefix) + 1, :25] = 1
            weights[0, 0, len(prefix) + 3, 25:] = 1
        return [weights]

    whisper._decode_with_fallback = decode
    whisper._collect_cross_attention = attention
    result = json.loads(_predict(whisper, torch.arange(samples, dtype=torch.float))[2][0][0])
    end = samples / whisper.sample_rate
    assert result["text"] == "one two"
    assert result["segments"] == [
        dict(text="one", start=0, end=0.5, score=-1.0),
        dict(text="two", start=0.5, end=end, score=-0.5 if truncated else -1.0),
    ]
    assert result["words"] == [dict(text="one", start=0, end=0.5), dict(text="two", start=0.5, end=end)]
    expected = [[1, 2, 3]]
    if truncated:
        expected.append([4, 11, 6, 36, 1, 2, 3])
    assert prefixes == expected


@pytest.mark.parametrize("mode", ["none", "chunk_skip"])
def test_batched_timestamp_seek_preserves_repeated_speech_in_next_window(whisper, mode):
    whisper.update_settings(vad_mode=mode, timestamps="segment")
    whisper._detect_speech = lambda waveform: [AudioChunk(0, len(waveform))]
    rows = []

    def decode(batch):
        rows.append(batch["src"][:, 0].tolist())
        if len(rows) == 1:
            return [([11, 6, 36, 7, 5], -1.0), ([11, 6, 36, 7], -1.0)]
        return [([11, 7, 36, 5], -0.5), ([11, 8, 36, 5], -0.5)]

    whisper._decode_with_fallback_batch = decode
    predictions = _predict(whisper, torch.arange(24000.0), torch.arange(32000.0, 48000.0))[2]
    assert rows == [[0, 32000], [16000, 40000]]
    first, second = [json.loads(result[0]) for result in predictions]
    assert [(s["text"], s["start"], s["end"]) for s in first] == [("one", 0, 0.5), ("two", 0.5, 1), ("two", 1, 1.5)]
    assert [(s["text"], s["start"], s["end"]) for s in second] == [("one", 0, 0.5), ("last", 0.5, 1)]


@pytest.mark.parametrize("mode", ["chunk_skip", "segment"])
def test_mixed_batched_files_drop_silent_rows_and_keep_input_order(whisper, mode):
    whisper.update_settings(vad_mode=mode, timestamps="segment")
    whisper._detect_speech = Mock(
        side_effect=[[], [AudioChunk(16000, 24000), AudioChunk(40000, 48000)], [AudioChunk(0, 1)]]
    )
    rows = []

    def decode(batch):
        rows.append(batch["src"][:, 0].tolist())
        # A 0.5 s advance in chunk_skip makes the second window start at 2.5 s, not 2 s.
        return [([6, 36, 5] if mode == "chunk_skip" else [6, 5], -1.0) for _ in batch["src"]]

    whisper._decode_with_fallback_batch = decode
    scores, _, results = _predict(whisper, torch.zeros(1), torch.arange(64000.0), torch.ones(1))
    assert rows == [[16000, 1], [40000]]
    assert scores == [[0.0], [-1.0], [-1.0]]
    silent, first, second = [json.loads(result[0]) for result in results]
    assert not silent and len(second) == 1
    assert [(s["start"], s["end"]) for s in first] == [(1, 1.5), (2.5, 3)]
    if mode == "segment":
        assert second[0]["end"] == 1 / whisper.sample_rate


@pytest.mark.parametrize("limit,history", [(4, []), (8, [4, 7, 6, 8])])
def test_conditioned_history_reserves_space_for_control_tokens(whisper, limit, history):
    whisper.update_settings(vad_mode="segment", max_length=limit, condition_on_previous_text=True)
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 32000)])
    prefix = [1, 2, 3, 10]
    prompts = []

    def decode(batch):
        prompts.append(whisper._decoder_prefix_ids)
        return [6, 7, 6, 8, 5] if limit == 8 else [6], -1.0

    whisper._decode_with_fallback = decode
    _predict(whisper, torch.ones(32000))
    assert prompts == [prefix, history + prefix]


def test_conditioned_prompt_does_not_survive_an_interrupted_recording(whisper):
    whisper.update_settings(vad_mode="segment", condition_on_previous_text=True)
    whisper._detect_speech = Mock(return_value=[AudioChunk(0, 32000)])
    whisper._decode_with_fallback = Mock(side_effect=[([6, 5], -1.0), RuntimeError("interrupted")])
    with pytest.raises(RuntimeError, match="interrupted"):
        _predict(whisper, torch.ones(32000))
    assert whisper._decoder_prefix_ids == [1, 2, 3, 10] and whisper._tgt_start_with == 1
