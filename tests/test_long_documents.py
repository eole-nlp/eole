"""Bounded document translation and checkpoint recovery with a fresh pipeline."""

from pathlib import Path
from unittest.mock import patch

import pytest

from eole import TranslationPipeline
from eole.api import translate_subtitles
from eole.data.documents import Document

MODEL = Path(__file__).parent / "test_model"


@pytest.fixture
def engine():
    with patch("eole.api.translation.InferenceEnginePY") as factory:
        model = factory.return_value
        model.output_limit_reached = False
        model.infer_list.side_effect = translate
        yield model


def translate(batch):
    return None, None, [[line.replace("Hello", "Bonjour")] for line in batch]


@pytest.mark.parametrize("fmt", ["srt", "vtt"])
def test_resume_500_cues(engine, tmp_path, fmt):
    def cue(i):
        start = f"00:{i // 60:02}:{i % 60:02}"
        return f"{i + 1}\r\n{start},000 --> {start},900\r\n<i>Hello {i}</i>\r\n"

    text = "\r\n".join(cue(i) for i in range(500))
    if fmt == "vtt":
        text = "\ufeffWEBVTT\r\n\r\n" + text.replace(",", ".").replace(".900", ".900 align:start")
    with pytest.raises(ValueError, match="200 segments"):
        Document(text, fmt)

    def fail_second(batch):
        if batch[0] == "<i>Hello 128</i>":
            raise RuntimeError("interrupted")
        return translate(batch)

    options = dict(format=fmt, chunk_size=128, checkpoint_dir=tmp_path)
    engine.infer_list.side_effect = fail_second
    with TranslationPipeline(MODEL) as pipeline, pytest.raises(RuntimeError, match="interrupted"):
        pipeline.translate_document(text, **options)
    engine.infer_list.reset_mock()
    engine.infer_list.side_effect = translate
    progress = []
    with TranslationPipeline(MODEL) as pipeline:
        doc = pipeline.translate_document(text, on_progress=lambda n, total: progress.append((n, total)), **options)
        assert [len(call.args[0]) for call in engine.infer_list.call_args_list] == [128, 128, 116]
        assert progress == [(128, 500), (256, 500), (384, 500), (500, 500)]
        assert doc.translation == text.replace("Hello", "Bonjour")
        assert len(doc.segments) == 500
        engine.infer_list.reset_mock()
        assert pipeline.translate_document(text, **options) == doc
        with pytest.raises(ValueError, match="changed"):
            pipeline.translate_document(text.replace("Hello 1", "Hello 2"), **options)
        with pytest.raises(ValueError, match="changed"):
            pipeline.translate_document(text, target_lang="French", **options)
        engine.infer_list.assert_not_called()


def test_json_callback_failure_commits_first(engine, tmp_path):
    source = '{"a":"Hello", "b":[2, "Hello 2"]}'

    def interrupt(done, total):
        assert (done, total) == (1, 2)
        raise RuntimeError("pause")

    with TranslationPipeline(MODEL) as pipeline:
        options = dict(format="json", chunk_size=1, checkpoint_dir=tmp_path)
        with pytest.raises(RuntimeError, match="pause"):
            pipeline.translate_document(source, on_progress=interrupt, **options)
        doc = pipeline.translate_document(source, **options)
        assert doc.translation == source.replace("Hello", "Bonjour")
        assert engine.infer_list.call_count == 2
        (tmp_path / "batch-0.json").write_text("[]")
        with pytest.raises(ValueError, match="results"):
            pipeline.translate_document(source, **options)


def test_transcript_batches(engine, tmp_path):
    segments = [dict(start=i, end=i + 1, text=f"Hello {i}") for i in range(500)]
    with TranslationPipeline(MODEL) as pipeline:
        result = translate_subtitles(pipeline, segments, checkpoint_dir=tmp_path)
        assert [len(c.args[0]) for c in engine.infer_list.call_args_list] == [200, 200, 100]
        assert result.count("Bonjour") == 500
        assert translate_subtitles(pipeline, segments, checkpoint_dir=tmp_path) == result
        assert engine.infer_list.call_count == 3


@pytest.mark.parametrize("size", [0, -1, True, 0.5])
def test_bad_chunk_size(engine, size):
    with TranslationPipeline(MODEL) as pipeline, pytest.raises(ValueError, match="chunk_size"):
        pipeline.translate_document("Hello", chunk_size=size)
    engine.infer_list.assert_not_called()
