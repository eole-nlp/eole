"""Public multi-GPU translation, ordering, scoring and worker ownership."""

from pathlib import Path
import shutil
import socket
from unittest.mock import patch

import pytest
import torch

from eole import TranslationPipeline
from eole.api import translate_subtitles

CHECKPOINT = Path(__file__).parent / "test_model"
LM = Path(__file__).parent / "test_model_lm"


@pytest.fixture
def cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: True, raising=False)


@pytest.mark.parametrize(
    "options, ranks",
    [({}, []), ({"device": "cpu"}, []), ({"devices": []}, []), ({"device": "cuda"}, [0]), ({"devices": [0]}, [0])],
)
def test_single_process_options(cuda, options, ranks):
    with patch("eole.api.translation.InferenceEnginePY") as factory, TranslationPipeline(CHECKPOINT, **options):
        config = factory.call_args.args[0]
        assert config.gpu_ranks == ranks
        assert config.world_size == 1
        assert config.compute_dtype == (torch.bfloat16 if ranks else torch.float32)


@pytest.mark.parametrize(
    "options, error",
    [
        ({"device": "cpu", "devices": [0]}, "either"),
        ({"devices": [1]}, "visible devices"),
        ({"devices": [0, 0]}, "visible devices"),
        ({"devices": [False]}, "visible devices"),
        ({"devices": [0, 1, 2]}, "visible CUDA"),
        ({"devices": [0], "parallel_mode": "tensor_parallel"}, "at least two"),
        ({"parallel_mode": "pipeline"}, "parallel_mode"),
        ({"master_port": 0}, "master_port"),
        ({"quality_device": "cpu"}, "quality_model"),
    ],
)
def test_reject_invalid_launch_before_checkpoint_resolution(cuda, options, error):
    with patch("eole.api.translation._checkpoint") as resolve, pytest.raises(ValueError, match=error):
        TranslationPipeline(CHECKPOINT, **options)
    resolve.assert_not_called()


def test_reject_missing_nccl(cuda, monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: False)
    with pytest.raises(ValueError, match="NCCL"):
        TranslationPipeline(CHECKPOINT, devices=[0, 1])


def test_reject_invalid_tensor_split_before_spawn(cuda, monkeypatch):
    with patch("torch.multiprocessing.get_context") as spawn:
        with pytest.raises(ValueError, match="Transformer decoder"):
            TranslationPipeline(CHECKPOINT, devices=[0, 1], parallel_mode="tensor_parallel")
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
        with pytest.raises(ValueError, match="divisible"):
            TranslationPipeline(LM, devices=[0, 1, 2], parallel_mode="tensor_parallel")
    spawn.assert_not_called()


def test_quality_runs_once_on_complete_ordered_cues(cuda):
    source = "1\n00:00:00,000 --> 00:00:01,000\nOne\n\n2\n00:00:01,000 --> 00:00:02,000\nTwo\n"
    with (
        patch("eole.api.translation.InferenceEnginePY") as factory,
        patch("eole.api.translation.build_qe") as build,
        TranslationPipeline(
            CHECKPOINT, devices=[0, 1], quality_model="qe", quality_device="cpu", master_port=34567
        ) as pipeline,
    ):
        config = factory.call_args.args[0]
        assert config.world_size == 2 and config.gpu_ranks == [0, 1]
        assert config.parallel_mode == "data_parallel" and config.master_port == 34567
        engine = factory.return_value
        engine.infer_list.return_value = (None, None, [["Un"], ["Deux"]])
        engine.output_limit_reached = True
        with pytest.raises(ValueError, match="max_tokens"):
            pipeline.translate_document(source, format="srt", estimate_quality=True)
        build.assert_not_called()
        engine.output_limit_reached = False
        build.return_value.score_segments.return_value = [0.8, 0.3]
        doc = pipeline.translate_document(source, format="srt", estimate_quality=True)
        assert doc.translation == source.replace("One", "Un").replace("Two", "Deux")
        assert [row.quality_score for row in doc.segments] == [0.8, 0.3]
        build.assert_called_once()
        assert build.call_args.args[0].device == "cpu"
        build.return_value.score_segments.assert_called_once_with(["Un", "Deux"], None, ["One", "Two"])
    pipeline.close()
    engine.terminate.assert_called_once_with(release_weights=True)


@pytest.mark.distributed
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not torch.distributed.is_available() or not torch.distributed.is_nccl_available(),
    reason="requires two GPUs and NCCL",
)
@pytest.mark.parametrize("mode", ["data_parallel", "tensor_parallel"])
def test_two_gpu_translation(tmp_path, mode):
    # The tiny LM can complete prompts. Use the source line as its chat template
    # to compare execution modes without requiring an external translation model.
    model = tmp_path / "lm"
    shutil.copytree(LM, model)
    (model / "chat_template.jinja").write_text("{{ messages[0].content.split('\\n')[-1] }}")
    inputs = ["the", "I have", "he has", "the", "you can"]
    options = dict(batch_size=2, beam_size=2, compute_dtype="fp32", max_tokens=80)
    with TranslationPipeline(model, device="cuda", **options) as single:
        baseline = single.translate_batch(inputs, target_lang="German")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with TranslationPipeline(model, devices=[0, 1], parallel_mode=mode, master_port=port, **options) as pipeline:
        workers = list(pipeline._engine._parallel.processes)
        assert pipeline.translate_batch(inputs, target_lang="German") == baseline
        assert pipeline.translate(inputs[0], target_lang="German") == baseline[0]
        cues = [dict(start=i, end=i + 1, text=text) for i, text in enumerate(inputs)]
        subtitle = translate_subtitles(pipeline, cues, format="vtt", target_lang="German")
        assert subtitle.startswith("WEBVTT")
        assert subtitle.count("-->") == len(inputs)
        assert "00:00:04.000 --> 00:00:05.000" in subtitle
    assert len(workers) == 2 and not any(worker.is_alive() for worker in workers)
