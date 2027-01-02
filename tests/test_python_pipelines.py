import json
import socket
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from eole import GenerationPipeline, ScoringPipeline, TranscriptionPipeline
from eole.api import TranslationResult, translate_subtitles

LM = "tests/test_model_lm"
PROMPTS = ["the", "he has", "I have", "you can"]


def test_generation_usage_and_stream():
    with GenerationPipeline(LM, batch_size=2, max_tokens=80) as pipeline:
        rows = pipeline.generate_batch(PROMPTS, max_tokens=10)
        assert rows == [pipeline.generate(p, max_tokens=10) for p in PROMPTS]
        assert [(r.finish_reason, r.prompt_tokens, r.completion_tokens) for r in rows[:2]] == [
            ("length", 2, 10),
            ("stop", 3, 8),
        ]
        full = pipeline.generate("the")
        assert "".join(pipeline.stream("the")) == full.text
        assert pipeline.generate("the", stop=full.text[3:12]).text == full.text[:3]
        assert "".join(pipeline.stream("the", stop=full.text[3:12])) == full.text[:3]
        assert pipeline.generate_batch([]) == []
        with pytest.raises(ValueError):
            pipeline.generate("the", max_tokens=81)
    with pytest.raises(RuntimeError):
        pipeline.generate("the")


@pytest.mark.distributed
@pytest.mark.skipif(torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available(), reason="Needs two GPUs")
@pytest.mark.parametrize("mode", ["data_parallel", "tensor_parallel"])
def test_parallel_usage(mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    options = dict(compute_dtype="fp32", max_tokens=10, batch_size=2)
    with GenerationPipeline(LM, device="cuda", **options) as single:
        rows = single.generate_batch(PROMPTS)
    with GenerationPipeline(LM, devices=[0, 1], master_port=port, parallel_mode=mode, **options) as pipeline:
        assert pipeline.generate_batch(PROMPTS) == rows
        assert pipeline.generate(PROMPTS[0]) == rows[0]
        with pytest.raises(ValueError, match="single process"):
            list(pipeline.stream("the"))


def test_chat_and_split_stop():
    with patch("eole.api.generation.InferenceEnginePY") as factory, GenerationPipeline(LM) as pipeline:
        pipeline._config.chat_template = "{{ messages[0].content }}"
        engine = factory.return_value
        engine.infer_list.return_value = (None, None, [["Hi"]])
        engine.generation_usage = [(2, 1, False)]
        messages = [{"role": "user", "content": "Hello"}]
        assert pipeline.chat(messages).text == "Hi"
        assert engine.infer_list.call_args.args[0] == ["Hello"]
        pipeline.generate("Hello", temperature=0.8)
        settings = engine.infer_list.call_args.kwargs["settings"]
        assert (settings["temperature"], settings["top_p"]) == (0.8, 1.0)
        engine.infer_list_stream.return_value = iter(["Hi<", "end", ">ignored"])
        assert "".join(pipeline.stream_chat(messages, stop="<end>")) == "Hi"
        assert engine.infer_list_stream.call_args.kwargs["cancel_event"].is_set()
    engine.terminate.assert_called_once_with(release_weights=True)


def test_cohere_subtitles():
    config = SimpleNamespace(model=SimpleNamespace(architecture="cohere_asr_v2"), language="en")
    with patch("eole.api.transcription.inference_config", return_value=config), patch(
        "eole.api.transcription.InferenceEnginePY"
    ) as factory, TranscriptionPipeline("asr") as pipeline:
        segment = {"start": 0.2, "end": 2, "text": "Hello"}
        factory.return_value.infer_list.return_value = (None, None, [[json.dumps([segment])]])
        transcript = pipeline.transcribe("a.wav", timestamps="segment")
        assert transcript.text == "Hello"
        assert "00:00:00,200 --> 00:00:02,000" in transcript.to_srt()
        assert transcript.to_vtt().startswith("WEBVTT")
        translator = Mock()
        translator.translate_batch.return_value = [TranslationResult("Hello", "Bonjour")]
        for cues in (transcript, transcript.segments):
            assert "Bonjour" in translate_subtitles(translator, cues, target_lang="French")
        with pytest.raises(ValueError, match="Whisper"):
            pipeline.transcribe("a.wav", task="translate")


@pytest.mark.parametrize(
    "metric,ref,higher",
    [
        ("EOLE-COMET", "Bonjour", True),
        ("EOLE-XCOMET", None, True),
        ("EOLE-COMET-KIWI", None, True),
        ("EOLE-METRICX", "Bonjour", False),
        ("EOLE-METRICX-QE", None, False),
    ],
)
def test_scoring(metric, ref, higher):
    with ScoringPipeline("model", metric=metric) as pipeline, patch.object(
        pipeline._scorer, "score_segments", return_value=[0.7]
    ) as score:
        row = pipeline.score("Hi", "Salut", ref)
        assert row.score == 0.7 and row.higher_is_better is higher
        score.assert_called_once_with(["Salut"], [ref] if ref else None, ["Hi"])
        if metric != "EOLE-XCOMET":
            with pytest.raises(ValueError):
                pipeline.score("Hi", "Salut", None if ref else "Bonjour")
        score.return_value = [float("nan")]
        with pytest.raises(ValueError, match="finite"):
            pipeline.score("Hi", "Salut", ref)
    with pytest.raises(RuntimeError):
        pipeline.score("Hi", "Salut", ref)
