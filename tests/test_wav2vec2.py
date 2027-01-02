"""Offline Wav2Vec2 conversion, contextual features, transcription and CTC timing."""

import json
import os
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from eole.bin import get_command
from eole.bin.main import build_parser
from eole.config.models import Wav2Vec2ModelConfig, build_model_config
from eole.config.run import PredictConfig
from eole.encoders.wav2vec2 import Wav2Vec2Encoder
from eole.predict.engine import InferenceEnginePY
from eole.data.vocab_io import dict_to_vocabs
from eole.models import Wav2Vec2Model, get_model_class
from eole.models.hf_loader import HFLoader
from eole.predict import get_infer_class
from eole.predict.alignment import SpeechAligner, build_aligner
from eole.predict.alignment.providers import resolve_alignment_checkpoint
from eole.predict.alignment.wav2vec2 import Wav2Vec2WordAligner
from eole.predict.audio.wav2vec2 import Wav2Vec2CTC, Wav2Vec2Predictor

TOKENS = ["A", "<pad>", "_", "É", "B", "'", "<unk>", "<s>", "</s>"]
SPECIALS = dict(pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>")
VOCABS = dict_to_vocabs(dict(src=TOKENS, tgt=TOKENS, specials=SPECIALS))


def test_encoder_only_features_and_convolution_grid():
    config = build_model_config(
        dict(architecture="wav2vec2", encoder=dict(hidden_size=8, heads=2, layers=1, pos_groups=2, conv_dim=[4] * 7))
    )
    assert config.decoder is None and config.encoder.data_type == "audio"
    assert get_model_class(config) is Wav2Vec2Model and get_infer_class(config) is Wav2Vec2Predictor
    model = Wav2Vec2Model.build_blocks(config, None).eval()
    assert isinstance(model.encoder, Wav2Vec2Encoder) and model.src_emb is model.ctc_head is None
    assert (model.encoder.stride, model.encoder.receptive_field) == (320, 400)
    assert model.encoder.output_lengths(torch.tensor([0, 399, 400, 719, 720, 16000])).tolist() == [0, 0, 1, 1, 2, 49]
    # Eole's transformer projections skip initialization until checkpoint load.
    for module in model.encoder.transformer_layers.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
    audio = torch.randn(2, 16000)
    features = model(audio).dec_out
    assert features.shape == (2, 49, 8)
    torch.testing.assert_close(features[0], model(audio[:1]).dec_out[0], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="CTC head"):
        model.emissions(audio)
    with pytest.raises(ValueError, match="unpadded"):
        model.encoder(audio, pad_mask=torch.zeros_like(audio))
    with pytest.raises(ValueError, match="400 samples"):
        model(audio[:, :399])


@pytest.mark.parametrize("options", [dict(conv_dim=[4]), dict(conv_stride=[0] * 7), dict(pos_groups=3), dict(heads=7)])
def test_invalid_encoder_config(options):
    with pytest.raises(ValueError, match="Wav2Vec2"):
        Wav2Vec2ModelConfig(encoder=options)


@pytest.mark.parametrize(
    "options",
    [dict(mlp_activation_fn="relu"), dict(position_encoding_type="Rotary"), dict(add_qkvbias=False), dict(heads_kv=1)],
)
def test_fixed_architecture_also_applies_to_model_overrides(options):
    with pytest.raises(ValueError, match="Wav2Vec2"):
        Wav2Vec2ModelConfig(**options)


def test_alignment_preflight_validates_ctc_metadata_without_opening_weights(tmp_path):
    model = dict(architecture="wav2vec2", ctc_vocab_size=len(TOKENS), word_delimiter_token="_")
    (tmp_path / "config.json").write_text(json.dumps(dict(model=model)))
    (tmp_path / "model.00.safetensors").touch()
    vocab = dict(src=TOKENS, tgt=TOKENS, specials=SPECIALS)
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(vocab))
    resolve_alignment_checkpoint(tmp_path, 16000)
    for specials in ({}, {**SPECIALS, "pad_token": "missing"}, {**SPECIALS, "pad_token": "_"}):
        path.write_text(json.dumps({**vocab, "specials": specials}))
        with pytest.raises(ValueError, match="CTC blank"):
            resolve_alignment_checkpoint(tmp_path, 16000)


@pytest.fixture
def hf(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "original")
    monkeypatch.setattr("eole.models.hf_loader._hf_cache_dir", lambda _: str(tmp_path / "cache"))
    config = dict(
        architectures=["Wav2Vec2ForCTC"],
        model_type="wav2vec2",
        vocab_size=len(TOKENS),
        pad_token_id=0,
        hidden_size=8,
        intermediate_size=12,
        num_attention_heads=2,
        num_hidden_layers=1,
        conv_dim=[4, 4],
        conv_kernel=[3, 3],
        conv_stride=[2, 2],
        num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=2,
        feat_extract_norm="group",
        hidden_act="gelu",
    )
    for name, data in {
        "config": config,
        "preprocessor_config": dict(feature_size=1, sampling_rate=16000, do_normalize=True),
        "tokenizer_config": dict(**SPECIALS, word_delimiter_token="_"),
        "vocab": {token: i for i, token in reversed(list(enumerate(TOKENS)))},
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    return tmp_path


def _weights(modern):
    """Fixed HF-style weights with a bias towards 'A' for greedy decoding."""
    generator = torch.Generator().manual_seed(7)
    state = {"wav2vec2.masked_spec_embed": torch.zeros(8)}
    prefix = "wav2vec2.encoder.layers.0."
    for name, module in {
        "wav2vec2.feature_extractor.conv_layers.0.conv": nn.Conv1d(1, 4, 3, bias=False),
        "wav2vec2.feature_extractor.conv_layers.0.layer_norm": nn.GroupNorm(4, 4),
        "wav2vec2.feature_extractor.conv_layers.1.conv": nn.Conv1d(4, 4, 3, bias=False),
        "wav2vec2.feature_projection.layer_norm": nn.LayerNorm(4),
        "wav2vec2.feature_projection.projection": nn.Linear(4, 8),
        "wav2vec2.encoder.pos_conv_embed.conv": nn.utils.parametrizations.weight_norm(
            nn.Conv1d(8, 8, 4, groups=2), dim=2
        ),
        "wav2vec2.encoder.layer_norm": nn.LayerNorm(8),
        **{prefix + "attention." + key + "_proj": nn.Linear(8, 8) for key in ("q", "k", "v", "out")},
        prefix + "layer_norm": nn.LayerNorm(8),
        prefix + "feed_forward.intermediate_dense": nn.Linear(8, 12),
        prefix + "feed_forward.output_dense": nn.Linear(12, 8),
        prefix + "final_layer_norm": nn.LayerNorm(8),
        "lm_head": nn.Linear(8, len(TOKENS)),
    }.items():
        for key, tensor in module.state_dict().items():
            if not modern:
                key = {
                    "parametrizations.weight.original0": "weight_g",
                    "parametrizations.weight.original1": "weight_v",
                }.get(key, key)
            tensor.uniform_(-0.5, 0.5, generator=generator)
            state[name + "." + key] = tensor
    state["lm_head.bias"][0] = 10
    return state


@pytest.mark.parametrize("modern", [False, True])
def test_hf_conversion_and_engine_roundtrip(hf, modern):
    state = _weights(modern)
    if modern:
        save_file(state, hf / "model.safetensors")
    else:
        torch.save(state, hf / "pytorch_model.bin")
    converted = hf / "converted"
    command = get_command("convert", "HF")
    args = build_parser(command).parse_args(
        ["convert", "HF", "--model_dir", str(hf), "--output", str(converted), "--check-tensors"]
    )
    command.load().run(args)
    assert json.loads((converted / "vocab.json").read_text())["tgt"] == TOKENS
    assert json.loads((hf / "vocab.json").read_text())["<pad>"] == 1
    audio = torch.arange(83, dtype=torch.float32).sin()
    # First, middle and last logits from Transformers 5.23.0 Wav2Vec2ForCTC.eval() with Wav2Vec2FeatureExtractor.
    hf_logits = torch.tensor(
        [
            [9.829878, -0.548489, -0.164587, 0.648755, -0.482432, 0.022273, -0.024263, -0.181832, 0.036701],
            [9.829920, -0.547604, -0.174290, 0.642197, -0.483090, 0.016288, -0.021975, -0.179255, 0.039322],
            [9.830641, -0.548468, -0.165238, 0.648783, -0.481263, 0.022153, -0.025686, -0.182656, 0.036350],
        ]
    )
    features = []
    for path in [hf, converted]:
        config = PredictConfig(model_path=str(path), src="unused")
        engine = InferenceEnginePY(config)
        try:
            predictor = engine.predictor
            assert predictor.ctc.aligner.blank == 1 and predictor.ctc.aligner.delimiter == 2
            assert config.data_type == "audio" and config.beam_size == 1 and not config.transforms
            assert config.compute_dtype == torch.float32
            model = predictor.model
            assert not nn.utils.parametrize.is_parametrized(model.encoder.position)
            query = model.encoder.transformer_layers[0].self_attn.linear_query
            torch.testing.assert_close(query.weight, state["wav2vec2.encoder.layers.0.attention.q_proj.weight"])
            features.append(model(audio[None]).dec_out)
            assert features[-1].shape == (1, 20, 8)
            logits = model.emissions(audio[None])
            assert logits.shape == (1, 20, len(TOKENS))
            torch.testing.assert_close(logits[0, [0, 10, -1]], hf_logits, atol=1e-5, rtol=1e-5)
            result = engine.infer_list([audio, audio[:43]], {"timestamps": "both", "language": "en"})[2]
            for row, frames in zip(result, [20, 10]):
                caption = json.loads(row[0])
                assert caption["words"] == [dict(text="A", start=0, end=frames * 4 / 16000)]
                assert caption["text"] == "A" and caption["meta"]["language"] == "en"
            assert engine.infer_list([audio])[2] == [["A"]]
            assert engine.align_audio(audio, "a!")["words"][0]["text"] == "a!"
            for settings in (dict(beam_size=2), dict(task="translate"), dict(initial_prompt="x"), dict(top_k=2)):
                with pytest.raises(ValueError, match="Wav2Vec2"):
                    engine.infer_list([audio], settings)
            with pytest.raises(ValueError, match="non-finite"):
                engine.infer_list([audio * float("nan")])
        finally:
            engine.terminate()
    from eole.api.transcription import TranscriptionPipeline

    with TranscriptionPipeline(converted) as pipeline:
        results = pipeline.transcribe_batch([audio, audio[:43]], timestamps="both")
        assert [r.text for r in results] == ["A", "A"]
        assert results[0].words[0].end == 80 / 16000
        assert pipeline.transcribe(audio, timestamps="segment").segments[0].text == "A"
        assert pipeline.align(audio, "a!").words[0].text == "a!"
        with pytest.raises(ValueError, match="Whisper"):
            pipeline.transcribe(audio, task="translate")
    torch.testing.assert_close(*features)
    os.environ["MODEL_PATH"] = "whisper"
    with pytest.raises(ValueError, match="sample rate"):
        resolve_alignment_checkpoint(converted, 8000)
    with pytest.raises(ValueError, match="converted Eole"):
        resolve_alignment_checkpoint(hf, 16000)
    config = PredictConfig(model_path="org/whisper", data_type="audio", src="unused", alignment=str(converted))
    auxiliary = build_aligner(config, 16000, torch.device("cpu"))
    assert isinstance(auxiliary.provider, SpeechAligner)
    assert os.environ["MODEL_PATH"] == "whisper"
    torch.testing.assert_close(auxiliary.provider.model(audio[None]).dec_out, features[0])
    with pytest.raises(ValueError, match="refinement"):
        auxiliary.align_audio(audio, "a", refine_word_timestamps=True)
    segments = [{"text": "a"}, {"text": "B52 a"}]
    words = auxiliary.align_segments(audio, segments, offset=16000, language="en", refine=True)
    assert len(words) == 2 and words[0]["start"] >= 1
    assert segments[1]["unaligned_words"] == [dict(text="B52", index=0)]
    assert "alignment_error" not in segments[0]


@pytest.mark.parametrize(
    "config",
    [dict(do_stable_layer_norm=True), dict(conv_bias=True), dict(add_adapter=True), dict(feat_extract_norm="layer")],
)
def test_reject_unknown_topology(hf, config):
    path = hf / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **config}))
    with pytest.raises(ValueError, match="Wav2Vec2 Base"):
        HFLoader.load(str(hf))


@pytest.mark.parametrize("vocab", [dict(A=0), {"fr": {"a": 0}}, {**dict(zip(TOKENS, range(len(TOKENS)))), "A": 1}])
def test_reject_invalid_vocabulary(hf, vocab):
    (hf / "vocab.json").write_text(json.dumps(vocab))
    with pytest.raises(ValueError, match="character vocabulary"):
        HFLoader.load(str(hf))


def _scores(path):
    return np.eye(len(TOKENS), dtype=np.float32)[path] * 10 - 10


def test_ctc_repeats_normalization_and_unalignable_words():
    aligner = Wav2Vec2WordAligner(VOCABS, "_", 16000, 320)
    path = [7, 0, 0, 1, 0, 2, 3, 5, 4, 8]
    assert aligner.decode(np.array(path)) == [
        dict(text="AA", start=0.02, end=0.1),
        dict(text="É'B", start=0.12, end=0.18),
    ]
    text = "aa, — 52 e\u0301’b!"
    path[0] = path[-1] = aligner.blank
    result = aligner.align(text, [_scores(path[:3]), _scores(path[3:])])
    assert result["text"] == text and result["alignment_error"]
    assert result["words"] == [dict(text="aa,", start=0.02, end=0.1), dict(text="e\u0301’b!", start=0.12, end=0.18)]
    assert result["unaligned_words"] == [dict(text="52", index=1)]
    for scores in ([], [_scores([0, 0])], [_scores([1, 1, 1, 1])]):
        failed = aligner.align("aa", scores)
        assert not failed["words"] and failed["unaligned_words"] == [dict(text="aa", index=0)]


def test_ctc_rejects_partial_words_with_unsupported_vowel_signs():
    tokens = ["क", "ि", *TOKENS]
    vocabs = dict_to_vocabs(dict(src=tokens, tgt=tokens, specials=SPECIALS))
    aligner = Wav2Vec2WordAligner(vocabs, "_", 16000, 320)
    scores = np.eye(len(tokens), dtype=np.float32)
    result = aligner.align("B52 का", [scores[:1]])
    assert not result["words"] and result["alignment_error"]
    assert result["unaligned_words"] == [dict(text="B52", index=0), dict(text="का", index=1)]
    assert aligner.align("कि", [scores[:2]])["words"] == [dict(text="कि", start=0, end=0.04)]


def test_overlapping_context_has_one_sample_grid_and_one_ctc_collapse():
    config = Wav2Vec2ModelConfig(
        encoder=dict(hidden_size=8, heads=2, layers=1, pos_groups=2, conv_dim=[4] * 7),
        word_delimiter_token="_",
        ctc_vocab_size=len(TOKENS),
    )
    model = Wav2Vec2Model.build_blocks(config, VOCABS)
    path = [1, 0, 0, 0, 2, 4, 4, 1]
    audio = torch.arange(7 * 320 + 500, dtype=torch.float)

    def emissions(clip):
        start = int(clip[0, 0]) // 320
        frames = model.encoder.output_lengths(clip.size(1))
        return torch.from_numpy(_scores(path[start : start + frames]))[None]

    model.emissions = Mock(side_effect=emissions)
    ctc = Wav2Vec2CTC(model, VOCABS, config)
    ctc.window, ctc.context = 3, 1
    words, _ = ctc.transcribe(audio)
    assert words == [dict(text="A", start=0.02, end=0.08), dict(text="B", start=0.1, end=0.14)]
    assert model.emissions.call_count == 3
    assert model.emissions.call_args.args[0][0, -1] == audio[-1]
    assert ctc.align_audio(audio, "A B")["words"] == words
    with pytest.raises(ValueError, match="400 samples"):
        ctc.transcribe(audio[:399])
