"""Cohere Transcribe 2 inference contracts without downloading checkpoints."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eole.config import recursive_model_fields_set
from eole.config.models import AudioFeatureConfig, CohereASRV2ModelConfig, ConformerEncoderConfig, build_model_config
from eole.config.run import PredictConfig
from eole.encoders import str2enc
from eole.encoders.conformer import ConformerEncoder
from eole.inference_engine import InferenceEnginePY
from eole.inputters.audio_chunking import AudioChunk, build_audio_chunker
from eole.inputters.audio_utils import NormalizedLogMel
from eole.models import AudioEncoderDecoderModel, CheckpointLoader, get_model_class
from eole.models.hf_checkpoint import HuggingfaceFiles
from eole.models.hf_config import build_config_dict, check_generation_config
from eole.models.hf_loader import build_train_config
from eole.models.hf_mappings import KEY_MAPS, global_weights
from eole.models.hf_tokenizer_assets import prepare_alignment_tokenizer
from eole.predict import AudioPredictor, get_infer_class
from eole.predict.inference import request_settings
from eole.predict.transcription import PromptedTranscriptionPredictor, _join_transcriptions
from eole.utils.misc import sequence_mask

PROMPT = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|{transcript_mode}|>", "<|{language}|>"]


@pytest.fixture(params=[(768, 24, 4), (1280, 48, 8)], ids=["nano", "full"])
def cohere_hf(tmp_path, request):
    width, enc_layers, dec_layers = request.param
    common = dict(
        num_attention_heads=8, rms_norm_eps=2.44140625e-10, attention_bias=False, rope_parameters={"rope_theta": 10000}
    )
    config = dict(
        architectures=["CohereAsrV2ForConditionalGeneration"],
        tie_word_embeddings=True,
        encoder_config=dict(
            **common,
            num_hidden_layers=enc_layers,
            hidden_size=width,
            intermediate_size=3 * width,
            mlp_bias=True,
            attention_output_bias=True,
            subsampling_conv_channels=256,
            num_mel_bins=128,
            subsampling_factor=8,
            conv_kernel_size=9,
            convolution_bias=True,
            feed_forward_residual_scale=0.5,
        ),
        decoder_config=dict(
            **common,
            num_hidden_layers=dec_layers,
            hidden_size=1024,
            head_dim=128,
            intermediate_size=3072,
            mlp_bias=False,
            num_key_value_heads=4,
            max_position_embeddings=4096,
        ),
    )
    processor = dict(
        feature_extractor=dict(
            sampling_rate=16000,
            feature_size=128,
            max_audio_clip_s=35,
            n_fft=512,
            win_length=400,
            hop_length=160,
            preemphasis=0.97,
            dither=1e-5,
            overlap_chunk_second=4,
            min_energy_window_samples=800,
        ),
        subsampling_factor=8,
        prompt_template=PROMPT,
        prompt_slots={"language": {"values": ["en"], "auto": "unklang"}},
    )
    for filename, contents in [
        ("config", config),
        ("tokenizer_config", {}),
        ("processor_config", processor),
        ("generation_config", {"max_length": 512}),
    ]:
        (tmp_path / f"{filename}.json").write_text(json.dumps(contents))
    return HuggingfaceFiles.fetch(SimpleNamespace(model_dir=str(tmp_path), token=None, output=str(tmp_path / "out")))


def test_convert_cohere_dimensions_and_dispatch(cohere_hf):
    enc = cohere_hf.config["encoder_config"]
    converted = CohereASRV2ModelConfig(**build_config_dict(cohere_hf)[0])
    restored = build_model_config(recursive_model_fields_set(converted))
    assert isinstance(restored, CohereASRV2ModelConfig)
    assert get_infer_class(restored) is PromptedTranscriptionPredictor
    assert get_model_class(converted) is AudioEncoderDecoderModel
    assert str2enc[converted.encoder.encoder_type] is ConformerEncoder
    assert converted.encoder.hidden_size == enc["hidden_size"]
    assert converted.encoder.layers == enc["num_hidden_layers"]
    assert converted.encoder.rope_config.rotary_dim == enc["hidden_size"] // 8
    assert converted.decoder.hidden_size == 1024
    assert converted.decoder.layers == cohere_hf.config["decoder_config"]["num_hidden_layers"]
    assert converted.decoder.heads_kv == 4 and converted.decoder.cross_attn_heads_kv == 8
    assert converted.decoder.max_position_embeddings == 4096
    assert converted.share_decoder_embeddings and restored.alignment_head is None
    mapping = KEY_MAPS[cohere_hf.arch]
    assert mapping["encoder_projection.weight"] == "transf_decoder._decoder.encoder_bridge.weight"
    assert mapping["encoder"][".conv.batch_norm.running_var"] == ".conv.batch_norm.running_var"
    assert not any(callable(value) for value in mapping.values())


def test_convert_cohere_processor_and_generation(cohere_hf):
    converted = CohereASRV2ModelConfig(**build_config_dict(cohere_hf)[0])
    assert converted.decoder_prompt == PROMPT
    assert converted.audio_features.chunking.search_window_seconds == 4
    assert converted.audio_features.chunking.energy_window_samples == 800
    assert check_generation_config(cohere_hf) == {"max_length": 511, "beam_size": 1, "data_type": "audio"}
    features = cohere_hf.processor_config["feature_extractor"]
    del features["overlap_chunk_second"], features["min_energy_window_samples"]
    defaults = CohereASRV2ModelConfig(**build_config_dict(cohere_hf)[0])
    assert defaults.audio_features.chunking == AudioFeatureConfig().chunking
    features["feature_size"] = 80
    with pytest.raises(ValueError, match="mel bin"):
        build_config_dict(cohere_hf)


def test_cohere_requires_decoder_tokenizer(cohere_hf, tmp_path):
    with pytest.raises(ValueError, match="tokenizer.json"):
        build_train_config(cohere_hf, tmp_path)
    cohere_hf.tokenizer_json = str(tmp_path / "tokenizer.json")
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(ValueError, match="--tokenizer hf"):
        build_train_config(cohere_hf, tmp_path, tokenizer_pref="onmt", use_env_path=True)
    assert not (tmp_path / "bpe.model").exists()


@pytest.fixture
def aligned_hf(cohere_hf):
    boundary = 18 if cohere_hf.config["encoder_config"]["num_hidden_layers"] == 24 else 24
    cohere_hf.config["alignment_head_config"] = dict(
        word_timestamp_layer=8,
        word_boundary_layer=boundary,
        hidden_size=256,
        kernel_size=5,
        vocab_size=14965,
        word_boundary_dilations=[1, 2, 4, 8],
    )
    cohere_hf.processor_config.update(
        word_boundary_window_frames=48, word_boundary_penalty=0.05, word_boundary_min_duration_frames=6
    )
    return cohere_hf


def test_convert_cohere_alignment_config(aligned_hf):
    model = build_config_dict(aligned_hf)[0]
    restored = build_model_config(recursive_model_fields_set(CohereASRV2ModelConfig(**model)))
    head = aligned_hf.config["alignment_head_config"]
    assert restored.alignment_head.word_boundary_layer == head["word_boundary_layer"]
    assert restored.alignment_head.word_boundary_window_frames == 48
    model["alignment_head"]["word_boundary_layer"] = restored.encoder.layers
    with pytest.raises(ValueError, match="within the encoder"):
        CohereASRV2ModelConfig(**model)


def test_convert_cohere_alignment_weights(aligned_hf):
    model = build_config_dict(aligned_hf)[0]
    with pytest.raises(ValueError, match="Missing required checkpoint tensor: aux_ctc"):
        dict(global_weights(aligned_hf, model))
    params = ["weight", "bias"]
    modules = ["enc_proj", "mel_proj", "out"] + [f"blocks.{i}.{m}" for i in range(4) for m in ("norm", "conv", "pw")]
    keys = {f"aux_ctc.boundary_head.{m}.{p}" for p in params for m in modules}
    keys.update({"aux_ctc.boundary_head.sub", "aux_ctc.heads.8.net.1.weight", "aux_ctc.heads.8.net.1.bias"})
    aligned_hf.source_keys = Mock(return_value=keys)
    weights = {k: v for k, v in global_weights(aligned_hf, model) if k.startswith("alignment_head.")}
    assert len(weights) == 33
    assert weights["alignment_head.ctc.weight"] == "aux_ctc.heads.8.net.1.weight"
    assert weights["alignment_head.boundary.enc_proj.weight"] == (
        "aux_ctc.boundary_head.enc_proj.weight",
        ".unsqueeze(-1)",
    )


def test_alignment_tokenizer_is_distinct_and_validated(tmp_path):
    from tokenizers import Tokenizer, models

    path = tmp_path / "ctc.json"
    Tokenizer(models.WordLevel({"a": 0, "b": 1, "▁": 2})).save(str(path))
    output = tmp_path / "converted"
    config = SimpleNamespace(word_start_token="▁", vocab_size=3)
    prepare_alignment_tokenizer(path, config, output)
    assert (output / "alignment_tokenizer/tokenizer.json").read_bytes() == path.read_bytes()
    assert not (output / "tokenizer.json").exists()
    config.vocab_size = 4
    with pytest.raises(ValueError, match="blank"):
        prepare_alignment_tokenizer(path, config, output)


def test_whisper_keeps_its_predictor_and_audio_topology():
    config = build_model_config({"architecture": "whisper"})
    assert get_infer_class(config) is AudioPredictor
    assert get_model_class(config) is AudioEncoderDecoderModel


def test_conformer_rejects_even_convolution_kernel():
    with pytest.raises(ValueError, match="odd kernel"):
        ConformerEncoderConfig(conv_kernel_size=8)


def test_batch_norm_scalar_checkpoint_buffer():
    norm = torch.nn.BatchNorm1d(4)
    loader = CheckpointLoader(norm)
    args = ("conv", norm, "num_batches_tracked", norm.num_batches_tracked, ["conv.num_batches_tracked"])
    loader._load_param(*args, torch.tensor(23), tp_offset=1)
    assert norm.num_batches_tracked.item() == 23
    with pytest.raises(ValueError, match="scalar"):
        loader._load_param(*args, torch.tensor([23]), tp_offset=0)


@torch.inference_mode()
def test_normalized_features_and_encoder_ignore_padded_frames():
    generator = torch.Generator().manual_seed(7)
    frontend = NormalizedLogMel(AudioFeatureConfig(), num_mel_bins=16)
    waveform = torch.randn(20480, generator=generator)
    short, short_len = frontend(waveform)
    long, long_len = frontend(torch.randn(24160, generator=generator))
    assert torch.equal(short, frontend(waveform)[0])
    assert short_len == 128 and short.shape == (16, 129)
    assert not short[:, short_len:].count_nonzero()
    assert short[:, :short_len].mean(-1).abs().max() < 1e-5
    assert (short[:, :short_len].std(-1) - 1).abs().max() < 1e-4
    with pytest.raises(ValueError, match="two feature hops"):
        frontend(waveform[:319])

    config = ConformerEncoderConfig(
        hidden_size=16,
        heads=2,
        head_dim=8,
        transformer_ff=32,
        layers=1,
        num_mel_bins=16,
        subsampling_channels=4,
        position_encoding_type="Rotary",
        rope_config={},
        query_norm=True,
        key_norm=True,
        mlp_activation_fn="gated-silu",
    )
    encoder = ConformerEncoder(config).eval()
    model = SimpleNamespace(encoder=encoder, encoder_projection=torch.nn.Linear(16, 24, bias=False))
    for param in encoder.parameters():
        param.normal_(std=0.1, generator=generator)
    single, _ = encoder(short[None], pad_mask=sequence_mask(torch.tensor([short_len]), short.size(-1)))
    # The extra centered STFT frame survives subsampling but is not a valid key.
    assert single.size(1) == 17
    padded = torch.nn.functional.pad(short, (0, long.size(-1) - short.size(-1)), value=100)
    features = torch.stack([padded, long])
    input_lengths = torch.tensor([short_len, long_len])
    memory, lengths, hidden = AudioEncoderDecoderModel.encode_audio(model, features, input_lengths)
    assert hidden is None
    model.alignment_head = Mock()
    model.alignment_head.required_layers.return_value = (0,)
    timed, _, hidden = AudioEncoderDecoderModel.encode_audio(model, features, input_lengths, with_alignment=True)
    model.alignment_head.required_layers.assert_called_once_with(True)
    assert list(hidden) == [0]
    torch.testing.assert_close(timed, memory)
    torch.testing.assert_close(encoder.layer_norm(hidden[0][0, :16]), single[0, :16])
    assert lengths.tolist() == [16, 19] and memory.shape == (2, 19, 24)
    torch.testing.assert_close(memory[0, :16], model.encoder_projection(single[0, :16]))
    # Reference alignment must not execute blocks beyond the final requested tap.
    unused = torch.nn.Module()
    unused.forward = Mock(side_effect=AssertionError("unexpected encoder block"))
    encoder.transformer_layers.append(unused)
    taps = AudioEncoderDecoderModel.encode_for_alignment(model, features, input_lengths, refine=False)
    model.alignment_head.required_layers.assert_called_with(False)
    torch.testing.assert_close(taps[0], hidden[0])
    predictor = object.__new__(PromptedTranscriptionPredictor)
    predictor.data_type = "audio"
    mask = predictor._source_padding_mask(memory, lengths)
    assert mask.shape == (2, 1, 19) and mask.sum(-1).tolist() == [[3], [0]]


def _make_prompted(tmp_path, *, audio=None, **options):
    import pyonmttok
    from tokenizers import Tokenizer, models

    tokens = ["<unk>", *PROMPT[:4], "<|verbatim|>", "<|clean|>", "<|unklang|>", "<|en|>"]
    vocab = pyonmttok.build_vocab_from_tokens(tokens)
    Tokenizer(models.WordLevel(vocab.tokens_to_ids)).save(str(tmp_path / "tokenizer.json"))
    config = PredictConfig(
        model_path=str(tmp_path), src="unused", data_type="audio", beam_size=1, max_length=511, **options
    )
    model_config = SimpleNamespace(
        audio_features=audio or AudioFeatureConfig(),
        encoder=SimpleNamespace(num_mel_bins=128),
        decoder_prompt=PROMPT,
        languages=["en"],
        auto_language_token="unklang",
        add_estimator=False,
        estimator_type="average",
    )
    return PromptedTranscriptionPredictor(
        SimpleNamespace(decoder=SimpleNamespace(kvcache_maxsize=512), alignment_head=None),
        {"src": vocab, "tgt": vocab, "decoder_start_token": PROMPT[0], "specials": {"unk_token": "<unk>"}},
        config,
        model_config,
        global_scorer=SimpleNamespace(has_cov_pen=False),
        device_id=-1,
        prepare_projections=False,
    )


@pytest.fixture
def prompted(tmp_path):
    return _make_prompted(tmp_path)


def test_prompt_overrides_validate_and_reset_between_requests(prompted):
    p = prompted
    p.update_settings(language="en", transcript_mode="clean", timestamps="segment")
    assert p._prefix == [1, 2, 3, 4, 6, 8]
    with pytest.raises(ValueError, match="reconvert"):
        p.update_settings(timestamps="word")
    with pytest.raises(ValueError, match="vad.model_path"):
        p.update_settings(vad_mode="segment")
    for bad in [dict(language="fi"), dict(transcript_mode="raw"), dict(task="translate")]:
        with pytest.raises(ValueError):
            p.update_settings(**bad)
        assert p._prefix == [1, 2, 3, 4, 6, 8]
    assert p.timestamps_output == "segment"
    p.aligner = Mock()
    p.update_settings(timestamps_output="both", refine_word_timestamps=False)
    assert p.timestamps_output == "both" and not p.refine_word_timestamps
    p.update_settings()
    assert p.refine_word_timestamps
    assert p._prefix == [1, 2, 3, 4, 5, 7] and p.timestamps_output == "none"
    assert p.transcript_mode == "verbatim"


def test_cohere_checkpoint_accepts_operator_vad(cohere_hf, tmp_path):
    model = CohereASRV2ModelConfig(**build_config_dict(cohere_hf)[0])
    checkpoint = dict(model=recursive_model_fields_set(model), inference=dict(data_type="audio", vad_mode="segment"))
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    options = dict(model_path=str(tmp_path), src="unused", vad=dict(model_path="./vad"))
    assert PredictConfig(**options).vad_mode == "none"
    config = PredictConfig(**options, vad_mode="segment")
    assert config.model.architecture == "cohere_asr_v2" and config.vad_mode == "segment"


def test_cohere_vad_is_lazy_and_request_scoped(tmp_path, monkeypatch):
    from eole.modules.vad.silero import SileroVAD

    model = SileroVAD()
    model.probabilities = Mock(return_value=torch.zeros(10))
    load = Mock(return_value=model)
    monkeypatch.setattr(SileroVAD, "from_file", load)
    p = _make_prompted(tmp_path, hf_token="token", vad=dict(model_path="org/silero", revision="a" * 40))
    p.predict_batch = Mock()
    p._decode_segments = Mock(return_value=[(dict(text="hello", score=-1), [])])
    waveform = torch.zeros(5120)
    assert next(p._predict_waveforms([waveform], False, None))[2] == ["hello"]
    load.assert_not_called()
    for mode in ("segment", "chunk_skip"):
        with request_settings(p, dict(vad_mode=mode, beam_size=2, n_best=2, timestamps="segment")):
            assert next(p._predict_waveforms([waveform], False, None)) == ([0, 0], [1, 1], ["[]", "[]"])
            with pytest.raises(ValueError, match="engine"):
                p.update_settings(vad=dict(model_path="./other"))
            assert p.vad_mode == mode
        assert p.vad_mode == "none" and p.n_best == 1
    load.assert_called_once_with("org/silero", 16000, token="token", revision="a" * 40)
    assert model.probabilities.call_count == 2 and p.predict_batch.call_count == 1


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("chunk_skip", [(0, 1600), (3200, 4800), (4800, 6400)]),
        ("segment", [(100, 1600), (3200, 4400), (4400, 5600), (5800, 5801)]),
    ],
)
def test_cohere_vad_keeps_original_clips_and_word_offsets(tmp_path, mode, expected):
    p = _make_prompted(
        tmp_path,
        audio=AudioFeatureConfig(chunk_length=0.1, chunking={"search_window_seconds": 0}),
        vad=dict(model_path="./vad", max_merge_gap_ms=10),
    )
    # The first 160-sample gap fits. The last 200-sample gap separates a sub-hop tail.
    speech = [AudioChunk(100, 1040), AudioChunk(1200, 1600), AudioChunk(3200, 5600), AudioChunk(5800, 5801)]
    p._detect_speech = Mock(side_effect=[[], speech])
    p.aligner = Mock()
    p.aligner.align.side_effect = lambda text, lang, span, project: (
        [dict(text=text, start=span.start_sample / 16000, end=span.end_sample / 16000)],
        {},
    )
    p.features.batch = Mock(wraps=p.features.batch)
    p.update_settings(vad_mode=mode, timestamps="both", refine_word_timestamps=False)
    tokens = torch.tensor([*p._prefix[1:], 1])
    p.predict_batch = Mock(return_value={"predictions": [[tokens]], "scores": [[-1]]})
    audio = torch.arange(8000.0)
    silent, spoken = list(p._predict_waveforms([torch.zeros_like(audio), audio], False, None))
    assert p._detect_speech.call_count == 2 and p.predict_batch.call_count == len(expected)
    assert not json.loads(silent[2][0])["words"]
    result = json.loads(spoken[2][0])
    for field in ("segments", "words"):
        assert [(item["start"], item["end"]) for item in result[field]] == [(a / 16000, b / 16000) for a, b in expected]
    for call, (start, end) in zip(p.features.batch.call_args_list, expected, strict=True):
        torch.testing.assert_close(call.args[0][0], audio[start:end])


@pytest.fixture
def audio_engine(tmp_path):
    engine = object.__new__(InferenceEnginePY)
    engine.config = SimpleNamespace(world_size=1)
    engine.continuous = None
    engine.predictor = _make_prompted(tmp_path, vad=dict(model_path="./missing-detector"), vad_mode="segment")
    return engine


@pytest.mark.parametrize("options,refine", [({}, True), ({"refine_word_timestamps": False}, False)])
def test_reference_alignment_is_independent_of_decoding(audio_engine, options, refine):
    p = audio_engine.predictor
    assert p.vad_mode == "segment"

    def align(text, language, chunks, project):
        assert (text, language, chunks) == ("Hello!", None, [AudioChunk(0, 1600)])
        project(chunks[0], [0, 1], 10)
        return [], {}

    p.aligner = SimpleNamespace(align_recording=align)
    p.model.encode_for_alignment = Mock(return_value={})
    p.model.alignment_head = Mock()
    p.update_settings(language="en", timestamps="both", refine_word_timestamps=False)
    result = audio_engine.align_audio(torch.ones(1600), "Hello!", **options)
    assert result == dict(text="Hello!", words=[], alignment_error=None, unaligned_words=[])
    assert p.model.encode_for_alignment.call_args.kwargs["refine"] is refine
    assert p.model.alignment_head.call_args.kwargs["refine"] is refine
    assert p.language == "en" and not p.refine_word_timestamps and p.timestamps_output == "both"


def test_reference_alignment_rejects_invalid_inputs_and_unsupported_models(audio_engine):
    audio = torch.ones(1600)
    with pytest.raises(ValueError, match="reconvert"):
        audio_engine.align_audio(audio, "hello")
    audio_engine.predictor.aligner = Mock()
    with pytest.raises(ValueError, match="transcript"):
        audio_engine.align_audio(audio, "  ")
    with pytest.raises(ValueError, match="language"):
        audio_engine.align_audio(audio, "x", language="fi")
    with pytest.raises(ValueError, match="mono"):
        audio_engine.align_audio(audio[None], "x")
    with pytest.raises(ValueError, match="two feature hops"):
        audio_engine.align_audio(audio[:1], "x")
    audio_engine.predictor = object()
    with pytest.raises(ValueError, match="alignment"):
        audio_engine.align_audio(audio, "x")
    audio_engine.config.world_size = 2
    with pytest.raises(ValueError, match="single"):
        audio_engine.align_audio(audio, "x")


def test_audio_search_keeps_required_prompt_and_ignores_mel_bin_count(prompted):
    p = prompted
    p.update_settings(language="en", tgt_file_prefix=False, max_length_ratio=0.01, report_align=True)
    p._predict_batch_with_strategy = Mock()
    p.predict_batch({"src": torch.zeros(2, 128, 400), "srclen": torch.tensor([300, 400])})
    batch, strategy = p._predict_batch_with_strategy.call_args.args
    assert strategy.max_length == 511 and not p.report_align
    p.model.decoder.map_state = Mock()
    p._init_translation_strategy(batch, strategy, torch.zeros(2, 50, 8), torch.tensor([38, 50]))
    assert strategy.target_prefix.tolist() == [[2, 3, 4, 5, 8]] * 2


def test_cohere_search_overrides_reset_and_invalid_requests_are_atomic(prompted):
    p = prompted
    p.update_settings(beam_size=2, n_best=2, max_length=9, language="en", ignore_when_blocking=[PROMPT[0]])
    assert p._exclusion_idxs == {1}
    for bad in (dict(max_length=5), dict(max_length=513), dict(n_best=2), dict(top_p=-1), dict(timestamps="word")):
        with pytest.raises(ValueError):
            p.update_settings(**bad)
        assert (p.beam_size, p.n_best, p.max_length, p.language) == (2, 2, 9, "en")
        assert p._exclusion_idxs == {1}
    p.update_settings(beam_size=1)
    assert (p.beam_size, p.n_best, p.max_length, p.language) == (1, 1, 511, None)
    assert not p._exclusion_idxs
    p.update_settings(max_length=9, top_k=1, temperature=0.5)
    p.update_settings()
    assert (p.max_length, p.top_k, p.temperature) == (511, 0, 1.0)


def test_external_alignment_uses_original_cohere_clips_without_native_taps(tmp_path, monkeypatch):
    p = _make_prompted(tmp_path, alignment="./ctc", vad="./vad", vad_mode="segment", language="en", timestamps="both")
    p._detect_speech = Mock(return_value=[AudioChunk(100, 1700)])
    audio = torch.arange(2400.0)
    p.model.src_emb = None
    p.model.encode_audio = Mock(return_value=(torch.ones(1, 2, 8), torch.tensor([2]), None))
    p._run_encoder({"src": torch.zeros(1, 128, 11), "srclen": torch.tensor([10])})
    assert not p.model.encode_audio.call_args.kwargs and p.aligner is None
    p.predict_batch = Mock(return_value={"predictions": [[torch.tensor([*p._prefix[1:], 1])]], "scores": [[-0.5]]})
    p.tokenizer = Mock()
    p.tokenizer.decode_batch.return_value = ["hello"]
    provider = Mock()
    provider.align_audio.return_value = dict(
        text="hello", words=[dict(text="hello", start=0, end=0.08)], unaligned_words=[], alignment_error=None
    )
    load = Mock(return_value=provider)
    monkeypatch.setattr("eole.predict.alignment.providers.load_aligner", load)
    with request_settings(p, dict(timestamps="segment")):
        segments = json.loads(next(p._predict_waveforms([audio], False, None))[2][0])
    load.assert_not_called()
    with request_settings(p, dict(refine_word_timestamps=False)):
        result = json.loads(next(p._predict_waveforms([audio], False, None))[2][0])
    assert result["segments"] == segments and result["text"] == "hello"
    assert result["words"] == [dict(text="hello", start=100 / 16000, end=1380 / 16000)]
    torch.testing.assert_close(provider.align_audio.call_args.args[0], audio[100:1700])
    assert provider.align_audio.call_args.kwargs == dict(language="en", refine_word_timestamps=False)
    assert p.refine_word_timestamps
    with pytest.raises(ValueError, match="engine"):
        p.update_settings(alignment="./other")


@pytest.mark.parametrize("refine", [True, False])
def test_only_word_modes_capture_states_once_before_beam_search(refine):
    p = object.__new__(PromptedTranscriptionPredictor)
    p.model = Mock(src_emb=None)
    p.refine_word_timestamps = refine
    memory, lengths = torch.ones(2, 5, 8), torch.tensor([3, 5])
    for mode in ("none", "segment", "word", "both"):
        p.timestamps_output = mode
        batch = {"src": torch.randn(2, 4, 40), "srclen": torch.tensor([24, 40])}
        hidden = {0: memory} if mode in ("word", "both") else None
        p.model.encode_audio.return_value = memory, lengths, hidden
        _, _, actual, sizes = p._run_encoder(batch)
        assert actual is memory and sizes is lengths
        assert batch.get("alignment_states") is hidden
        expected = {} if hidden is None else {"with_alignment": True, "refine_alignment": refine}
        assert p.model.encode_audio.call_args.kwargs == expected
        p.model.encode_audio.assert_called_once()
        p.model.reset_mock()


def test_mixed_length_chunks_keep_rows_ranks_and_absolute_times():
    p = object.__new__(PromptedTranscriptionPredictor)
    audio = AudioFeatureConfig(chunk_length=0.1, chunking={"search_window_seconds": 0})
    p.chunker = build_audio_chunker(audio)
    p.sample_rate = audio.sample_rate
    p._prefix, p.n_best, p._dev = [10, 11, 12], 2, "cpu"
    p.features = NormalizedLogMel(audio, 16)
    p.timestamps_output, p.language, p.vad_mode = "segment", "en", "none"
    p.tokenizer = Mock()
    p.tokenizer.decode_batch.side_effect = lambda rows, **kw: [chr(ids[0]) for ids in rows]
    choices = {5: ("XY", [-3, -4]), 10: ("AB", [-1, -2]), 2: ("CD", [-1, -10])}
    calls = []

    def predict(batch, *args):
        lengths = batch["srclen"].tolist()
        calls.append(lengths)
        return {
            "predictions": [[torch.tensor([11, 12, ord(c)]) for c in choices[n][0]] for n in lengths],
            "scores": [choices[n][1] for n in lengths],
        }

    p.predict_batch = predict
    clips = [torch.ones(800), torch.ones(1601)]
    short, long = list(p._predict_waveforms(clips, False, None))
    assert calls == [[5, 10], [2]]  # A one-sample tail is padded only for feature extraction.
    assert short[0] == [-3, -4] and long[0] == [-1, -1.5]
    assert json.loads(short[2][0]) == [dict(start=0, end=0.05, text="X", score=-3)]
    assert json.loads(long[2][1]) == [
        dict(start=0, end=0.1, text="B", score=-2),
        dict(start=0.1, end=1601 / 16000, text="C", score=-1),
    ]
    p.timestamps_output = "none"
    assert [row[2] for row in p._predict_waveforms(clips, False, None)] == [["X", "Y"], ["A C", "B C"]]

    p.timestamps_output = "both"
    p.chunker = lambda clip: [AudioChunk(0, 400), AudioChunk(800, 1600)] if len(clip) > 800 else []
    p.aligner = Mock()
    p.aligner.align.side_effect = lambda text, lang, span, project: (
        [dict(text=text, start=span.start_sample / 16000, end=span.end_sample / 16000)],
        {},
    )
    silent, speech = list(p._predict_waveforms(clips, False, None))
    assert json.loads(silent[2][0])["words"] == [] and silent[0] == [0, 0]
    assert speech[0] == [-2, -2.5]
    for index, text in enumerate(("X", "Y")):
        payload = json.loads(speech[2][index])
        assert payload["text"] == f"C {text}"
        assert payload["words"] == [dict(text="C", start=0, end=0.025), dict(text=text, start=0.05, end=0.1)]
        assert [s["text"] for s in payload["segments"]] == ["C", text]
        assert payload["segments"][1]["start"] == 0.05
        assert payload["meta"] == dict(timestamps="both", language="en", task="transcribe")


def test_three_chunks_can_change_more_than_one_rank(prompted):
    p = prompted
    p.update_settings(beam_size=4, n_best=4)
    p.chunker = lambda clip: [AudioChunk(i, i + 800) for i in range(0, len(clip), 800)]
    p.predict_batch = Mock()
    p._decode_segments = Mock(
        side_effect=[
            [(dict(text=c, score=score), []) for c, score in zip(letters, [0, second, -11, -12])]
            for letters, second in [("ABCD", -2), ("EFGH", -10), ("IJKL", -3)]
        ]
    )
    scores, _, texts = next(p._predict_waveforms([torch.ones(2400)], False, None))
    assert texts == ["A E I", "B E I", "A E J", "B E J"]
    assert scores == pytest.approx([0, -2 / 3, -1, -5 / 3])


def test_chunk_joining_uses_language_or_adjacent_characters():
    assert _join_transcriptions([" one ", "", " two "], "en") == "one two"
    assert _join_transcriptions(["你好", "世界"], "zh") == "你好世界"
    assert _join_transcriptions(["これは", "テストです"], "auto") == "これはテストです"
    assert _join_transcriptions(["안녕", "세계"], None) == "안녕 세계"
    assert _join_transcriptions(["abc", "日本語"], None) == "abc 日本語"
    assert _join_transcriptions(["𠀀𠀁", "𠀂a"], None) == "𠀀𠀁𠀂a"


@pytest.mark.parametrize("language", [None, "auto"])
def test_mixed_language_chunk_boundaries(language):
    assert _join_transcriptions(["今天我们讨论人工智能", "New", "York"], language) == "今天我们讨论人工智能 New York"
    assert _join_transcriptions(["This is English", "你", " ", "好"], language) == "This is English 你好"
    assert _join_transcriptions(["New York は", "東京", "です today"], language) == "New York は東京です today"


@pytest.mark.parametrize("language", [None, "auto"])
def test_cjk_punctuation_at_chunk_boundaries(language):
    assert _join_transcriptions(["你好，", "世界。"], language) == "你好，世界。"
    assert _join_transcriptions(["你好", "，世界。"], language) == "你好，世界。"
    assert _join_transcriptions(["今日は。", "明日も。"], language) == "今日は。明日も。"
    assert _join_transcriptions(["彼は", "「", "はい", "」と答えた。"], language) == "彼は「はい」と答えた。"
    assert _join_transcriptions(["有羽毛,", "会飞。", "29岁的玛拉"], language) == "有羽毛,会飞。29岁的玛拉"
    assert _join_transcriptions(["Hello,", "世界。"], language) == "Hello, 世界。"
    assert _join_transcriptions(["你好。", "29 years", "in", "New York"], language) == "你好。 29 years in New York"
    assert _join_transcriptions(["你好。", "New", "York"], language) == "你好。 New York"
    assert _join_transcriptions(["Hello,", "world!"], language) == "Hello, world!"
