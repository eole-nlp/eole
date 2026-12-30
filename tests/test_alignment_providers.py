"""Interchangeable reference alignment without downloads or a transcription decoder."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, normalizers

from eole.config.inference import InferenceConfig
from eole.config.models import build_model_config
from eole.config.run import PredictConfig
from eole.inference_engine import InferenceEnginePY
from eole.models import build_encoder
from eole.modules.alignment.heads import AudioAlignmentHead
from eole.predict.alignment import SpeechAligner, build_aligner, load_aligner
from eole.predict.alignment.providers import resolve_alignment_checkpoint


@pytest.fixture
def cohere(tmp_path):
    model = dict(
        architecture="cohere_asr_v2",
        audio_features={},
        languages=["en", "ja"],
        auto_language_token="auto",
        decoder_prompt=["start"],
        encoder=dict(
            hidden_size=16,
            heads=2,
            head_dim=8,
            transformer_ff=32,
            layers=3,
            num_mel_bins=16,
            subsampling_channels=4,
            position_encoding_type="Rotary",
            rope_config={},
        ),
        alignment_head=dict(
            word_timestamp_layer=0,
            word_boundary_layer=1,
            vocab_size=4,
            hidden_size=4,
            kernel_size=3,
            word_boundary_dilations=[1],
            word_boundary_window_frames=4,
            word_boundary_penalty=0.1,
            word_boundary_min_duration_frames=1,
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(dict(model=model)))
    vocab = {"a": 0, "日": 1, "本": 2, "▁": 3}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.normalizer = normalizers.Replace(" ", "▁")
    tokenizer.decoder = decoders.Metaspace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "alignment_tokenizer").mkdir()
    tokenizer.save(str(tmp_path / "alignment_tokenizer/tokenizer.json"))
    (tmp_path / "model.00.safetensors").touch()
    return tmp_path


def _weights(path):
    config = build_model_config(json.loads((path / "config.json").read_text())["model"])
    encoder = build_encoder(config, InferenceConfig())
    head = AudioAlignmentHead(config.encoder, config.alignment_head)
    state = {f"encoder.{k}": v for k, v in encoder.state_dict().items()}
    state.update({f"alignment_head.{k}": v for k, v in head.state_dict().items()})
    for tensor in state.values():
        if tensor.is_floating_point():
            tensor.fill_(0.01)
    state["decoder.unused"] = torch.zeros(1)
    return state


def test_cohere_provider_loads_only_timing_layers_and_reuses_them_for_references(cohere, monkeypatch):
    save_file(_weights(cohere), cohere / "model.00.safetensors")
    config = PredictConfig(
        model_path="org/whisper",
        data_type="audio",
        src="unused",
        language="en",
        alignment=dict(model_path=str(cohere)),
        vad="./missing-detector",
        vad_mode="segment",
    )
    monkeypatch.setenv("MODEL_PATH", "primary")
    external = build_aligner(config, 16000, torch.device("cpu"))
    engine = object.__new__(InferenceEnginePY)
    engine.config = config
    engine.continuous = None
    engine.predictor = SimpleNamespace(external_aligner=external)
    audio = torch.ones(8000)
    rng = torch.get_rng_state()
    result = engine.align_audio(audio, "a a")
    assert result["text"] == "a a" and len(result["words"]) == 2
    assert torch.equal(rng, torch.get_rng_state()) and os.environ["MODEL_PATH"] == "primary"
    provider = external.provider
    assert isinstance(provider, SpeechAligner)
    assert provider.model.decoder is None and len(provider.model.encoder.transformer_layers) == 2
    assert not provider.model.training
    with pytest.raises(ValueError, match="language"):
        engine.align_audio(audio, "a", language="fi")
    segments = [{"text": "a"}, {"text": "a"}]
    words = external.align_segments(audio, segments, offset=123, language="en", refine=True)
    assert external.provider is provider
    assert [w["text"] for w in words] == ["a", "a"]
    for word, reference in zip(words, result["words"], strict=True):
        assert word["start"] == pytest.approx(reference["start"] + 123 / 16000)
        assert word["end"] == pytest.approx(reference["end"] + 123 / 16000)
    # A very short VAD tail cannot be timed. Use the whole window's script to count targets.
    segments = [{"text": "日本"}, {"text": "!"}, {"text": "aa"}, {"text": "日本"}]
    assert external.align_segments(audio[:1], segments, offset=100, language="auto", refine=False) == []
    assert "alignment_error" not in segments[1]
    for index, text in [(0, "日本"), (2, "aa"), (3, "日本")]:
        assert segments[index]["unaligned_words"] == [dict(text=w, index=i) for i, w in enumerate(text)]


def test_provider_requires_all_used_weights(cohere):
    state = _weights(cohere)
    del state["alignment_head.ctc.weight"]
    save_file(state, cohere / "model.00.safetensors")
    with pytest.raises(RuntimeError, match="alignment_head.ctc.weight"):
        load_aligner(cohere, 16000)


def test_preflight_requires_matching_audio_and_tokenizers_but_does_not_open_weights(cohere):
    resolve_alignment_checkpoint(cohere, 16000)
    with pytest.raises(ValueError, match="sample rate"):
        resolve_alignment_checkpoint(cohere, 8000)
    tokenizer = cohere / "alignment_tokenizer/tokenizer.json"
    Tokenizer(models.WordLevel({"▁": 0})).save(str(tokenizer))
    with pytest.raises(ValueError, match="blank"):
        resolve_alignment_checkpoint(cohere, 16000)
    tokenizer.unlink()
    with pytest.raises(ValueError, match="reconvert"):
        resolve_alignment_checkpoint(cohere, 16000)


def test_only_local_alignment_capable_checkpoints_are_accepted(tmp_path):
    with pytest.raises(FileNotFoundError, match="alignment.model_path"):
        resolve_alignment_checkpoint("org/missing-aligner", 16000)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(dict(model=dict(architecture="whisper"))))
    with pytest.raises(ValueError, match="reference alignment"):
        resolve_alignment_checkpoint(tmp_path, 16000)
    path.write_text(json.dumps(dict(model=dict(architecture="wav2vec2"))))
    with pytest.raises(FileNotFoundError, match="weights"):
        resolve_alignment_checkpoint(tmp_path, 16000)
    (tmp_path / "model.00.safetensors").touch()
    with pytest.raises(ValueError, match="CTC head"):
        resolve_alignment_checkpoint(tmp_path, 16000)
    with pytest.raises(ValueError, match="speech model"):
        PredictConfig(
            model_path="org/text",
            model={"architecture": "transformer_lm"},
            src="unused",
            data_type="audio",
            alignment="./ctc",
        )
