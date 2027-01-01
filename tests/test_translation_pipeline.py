"""Public Python workflow tests without a GPU, network or optional scorers."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from eole import TranslationPipeline, TranslationResult
from eole.predict import GeneratorLM

CHECKPOINT = Path(__file__).parent / "test_model"


@pytest.fixture
def engine():
    with patch("eole.api.translation.InferenceEnginePY") as factory:
        model = factory.return_value
        model.output_limit_reached = False
        model.infer_list.return_value = (None, None, [["Bonjour"], ["Au revoir"]])
        yield model


def test_raw_batch_and_cleanup(engine):
    with TranslationPipeline(CHECKPOINT) as pipeline:
        results = pipeline.translate_batch(["Hello", "Goodbye"])
        assert results == [TranslationResult("Hello", "Bonjour"), TranslationResult("Goodbye", "Au revoir")]
        engine.infer_list.assert_called_once_with(["Hello", "Goodbye"])
        assert pipeline.translate_batch([]) == []
        with pytest.raises(ValueError, match="Fixed-direction"):
            pipeline.translate("Hello", target_lang="French")
    pipeline.close()
    engine.terminate.assert_called_once_with(release_weights=True)
    with pytest.raises(RuntimeError, match="closed"):
        pipeline.translate("Hello")


def test_prompted_translation_scores_clean_text_once(engine, tmp_path):
    for name in ("config.json", "vocab.json"):
        (tmp_path / name).write_bytes((CHECKPOINT / name).read_bytes())
    (tmp_path / "chat_template.jinja").write_text("USER: {{ messages[0].content }}")
    scorer = Mock(higher_is_better=False)
    scorer.score_segments.return_value = [2.4, 3.2]
    with (
        patch("eole.api.translation.get_infer_class", return_value=GeneratorLM),
        patch("eole.api.translation.build_qe", return_value=scorer) as build,
        TranslationPipeline(tmp_path, quality_model="qe", metric="EOLE-METRICX-QE") as pipeline,
    ):
        with pytest.raises(ValueError, match="target_lang"):
            pipeline.translate("Hello")
        with pytest.raises(ValueError, match="different"):
            pipeline.translate("Hello", source_lang="English", target_lang="english")
        results = pipeline.translate_batch(
            ["Hello", "Goodbye"],
            source_lang="English",
            target_lang="French",
            glossary={"Hello": "Bonjour"},
            estimate_quality=True,
        )
        prompts = engine.infer_list.call_args.args[0]
        assert prompts[0].startswith('USER: Reference the following translations:\n"Hello" translates to "Bonjour"')
        assert "English" in prompts[0] and "French" in prompts[0]
        assert prompts[0].endswith("Hello") and prompts[1].endswith("Goodbye")
        build.assert_called_once()
        scorer.score_segments.assert_called_once_with(["Bonjour", "Au revoir"], None, ["Hello", "Goodbye"])
        assert results[0] == TranslationResult("Hello", "Bonjour", 2.4, "EOLE-METRICX-QE", False)
        assert results[1].quality_score == 3.2
        engine.infer_list.return_value = (None, None, [["Bonjour"]])
        assert pipeline.translate("Hello", target_lang="French").quality_score is None
        build.assert_called_once()


@pytest.mark.parametrize("scores", [[], [float("nan"), 1], [1, float("inf")]])
def test_invalid_quality_scores(engine, scores):
    with (
        patch("eole.api.translation.build_qe") as build,
        TranslationPipeline(CHECKPOINT, quality_model="qe") as pipeline,
    ):
        build.return_value.score_segments.return_value = scores
        with pytest.raises(ValueError, match="finite"):
            pipeline.translate_batch(["Hello", "Goodbye"], estimate_quality=True)


def test_validate_before_generation(engine):
    with TranslationPipeline(CHECKPOINT) as pipeline:
        for inputs in ("one", ["one", " "], [None]):
            with pytest.raises(ValueError, match="nonempty"):
                pipeline.translate_batch(inputs)
        with pytest.raises(ValueError, match="quality_model"):
            pipeline.translate("Hello", estimate_quality=True)
        engine.infer_list.assert_not_called()


def test_refuse_incomplete_outputs_before_scoring(engine):
    with (
        patch("eole.api.translation.build_qe") as build,
        TranslationPipeline(CHECKPOINT, quality_model="qe") as pipeline,
    ):
        with pytest.raises(RuntimeError, match="one translation"):
            pipeline.translate("Hello", estimate_quality=True)
        engine.infer_list.return_value = (None, None, [["Bonjour"]])
        with pytest.raises(ValueError, match="placeholder"):
            pipeline.translate("Hello {{name}}", estimate_quality=True)
        engine.output_limit_reached = True
        with pytest.raises(ValueError, match="max_tokens"):
            pipeline.translate("Hello", estimate_quality=True)
        build.assert_not_called()


def test_pinned_converted_model(engine):
    with patch("eole.api.translation.resolve_preconverted_eole_hf_repo", return_value=str(CHECKPOINT)) as resolve:
        with TranslationPipeline("org/converted", revision="a" * 40):
            resolve.assert_called_once_with("org/converted", revision="a" * 40)
        with pytest.raises(ValueError, match="revision"):
            TranslationPipeline(CHECKPOINT, revision="a" * 40)


def test_document_scores_json_values_in_order(engine):
    source = '{"hello": "Hello", "meta": [12, true, "Goodbye"], "blank": ""}'
    with (
        patch("eole.api.translation.build_qe") as build,
        TranslationPipeline(CHECKPOINT, quality_model="qe") as pipeline,
    ):
        build.return_value.score_segments.return_value = [0.8, 0.6]
        doc = pipeline.translate_document(source, format="json", estimate_quality=True)
        assert doc.translation == '{"hello": "Bonjour", "meta": [12, true, "Au revoir"], "blank": ""}'
        assert [r.quality_score for r in doc.segments] == [0.8, 0.6]
        engine.infer_list.assert_called_once_with(["Hello", "Goodbye"])


def test_document_preserves_subtitle_metadata_and_rejects_line_changes(engine):
    original = "WEBVTT\r\n\r\n00:00:01.000 --> 00:00:02.000\r\nHello\r\n"
    with TranslationPipeline(CHECKPOINT) as pipeline:
        engine.infer_list.return_value = (None, None, [["Bonjour"]])
        assert pipeline.translate_document(original, format="vtt").translation == original.replace("Hello", "Bonjour")
        engine.infer_list.return_value = (None, None, [["Un\nDeux"]])
        with pytest.raises(ValueError, match="subtitle"):
            pipeline.translate_document(original, format="vtt")


def test_public_api_exports():
    from eole import api

    assert api.TranslationPipeline is TranslationPipeline
    assert api.TranslationResult is TranslationResult
    assert callable(api.translate_subtitles)


def test_close_releases_cyclic_weights_before_reloading():
    import weakref
    from types import SimpleNamespace
    from eole.predict.engine import InferenceEnginePY

    class Layer:
        pass

    engine = InferenceEnginePY.__new__(InferenceEnginePY)
    engine.config = SimpleNamespace(world_size=1, gpu_ranks=[])
    engine.predictor = SimpleNamespace(model=Layer(), output_limit_reached=True)
    engine.predictor.model.cycle = engine.predictor.model
    layer = weakref.ref(engine.predictor.model)
    assert engine.output_limit_reached
    with patch("eole.api.translation.InferenceEnginePY", return_value=engine):
        with TranslationPipeline(CHECKPOINT):
            pass
    assert layer() is None


def test_bom_vtt_preserves_cue_settings_and_overlaps(engine):
    source = (
        "\ufeffWEBVTT\r\n\r\ncue1\r\n00:01.000 --> 00:03.000 align:start\r\nOne\r\n\r\n"
        "00:02.500 --> 00:04.000\r\nTwo\r\n"
    )
    with TranslationPipeline(CHECKPOINT) as pipeline:
        engine.infer_list.return_value = (None, None, [["Un"], ["Deux"]])
        result = pipeline.translate_document(source, format="vtt")
        assert result.translation == source.replace("One", "Un").replace("Two", "Deux")


@pytest.mark.parametrize(
    "end", ["00:00:01,999", "00:00:02,000", "00:60:00,000", "00:00:60,000", "bad", "00:00:03,000x"]
)
def test_invalid_subtitle_rejected_before_inference(engine, end):
    with TranslationPipeline(CHECKPOINT) as pipeline:
        with pytest.raises(ValueError, match="timestamp|after start"):
            pipeline.translate_document(f"1\n00:00:02,000 --> {end}\nHello\n", format="srt")
        engine.infer_list.assert_not_called()


@pytest.mark.parametrize(
    "metric,higher,values", [("EOLE-COMET-KIWI", True, [1, 2, 1, 1]), ("EOLE-METRICX-QE", False, [2, 1, 1, 1])]
)
def test_file_and_pipeline_choose_same_candidates(engine, tmp_path, metric, higher, values):
    from types import SimpleNamespace
    from eole.predict.rerank import rerank_file

    scorer = Mock(higher_is_better=higher)
    scorer.score_segments.return_value = values
    sources = ["Hello", "Bye"]
    source = tmp_path / "source"
    source.write_text("Hello\nBye\n")
    engine.infer_list.return_value = ([[-1, -2], [-1, -2]], None, [["a", "b"], ["c", "d"]])
    with (
        patch("eole.api.translation.build_qe", return_value=scorer),
        patch("eole.predict.rerank.build_qe", return_value=scorer),
        TranslationPipeline(
            CHECKPOINT, beam_size=3, n_best=2, rerank=True, quality_model="qe", metric=metric
        ) as pipeline,
    ):
        result = pipeline.translate_batch(sources)
        config = SimpleNamespace(reranking=pipeline._quality, src=source)
        _, _, selected = rerank_file(config, *engine.infer_list.return_value)
        assert [r.translation for r in result] == [g[0] for g in selected] == ["b", "c"]
        assert [c.original_rank for c in result[0].candidates] == [2, 1]
        assert result[0].candidates[0].generation_score == -2
        assert result[0].quality_score == values[1]


def test_document_filters_before_ranking_and_releases_scorer(engine):
    engine.infer_list.return_value = ([[-1, -2, -3]], None, [["broken", "X {{x}}", "Y {{x}}\nZ"]])
    with (
        patch("eole.api.translation.build_qe") as build,
        TranslationPipeline(
            CHECKPOINT, beam_size=3, rerank=True, quality_model="qe", keep_quality_model=True
        ) as pipeline,
    ):
        build.return_value.score_segments.return_value = [0.8]
        source = "WEBVTT\n\n00:01.000 --> 00:02.000\nHello {{x}}\n"
        doc = pipeline.translate_document(source, format="vtt")
        assert doc.translation == source.replace("Hello", "X")
        assert doc.segments[0].candidates[0].original_rank == 2
        build.return_value.score_segments.assert_called_once_with(["X {{x}}"], None, ["Hello {{x}}"])
        pipeline.translate_document(source, format="vtt")
        build.assert_called_once()
        pipeline.release_quality_model()
        pipeline.translate_document(source, format="vtt")
        assert build.call_count == 2
        with pytest.raises(ValueError, match="No valid"):
            pipeline.translate("Hello {{other}}")


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_best=0),
        dict(n_best=2, beam_size=2),
        dict(rerank=True),
        dict(rerank=True, beam_size=2, quality_model="q", quality_weight=2),
    ],
)
def test_bad_reranking_options(engine, kwargs):
    with pytest.raises(ValueError):
        TranslationPipeline(CHECKPOINT, **kwargs)
