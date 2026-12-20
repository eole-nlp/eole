from unittest.mock import Mock

import pytest

from eole import TranslationResult
from eole.subtitles import translate_subtitles


def test_translate_only_speech_preserve_timing():
    segments = [{"start": 0.0005, "end": 59.9998, "text": " One. "}, {"start": 3600, "end": 3601, "text": "Two."}]
    pipeline = Mock()
    pipeline.translate_batch.return_value = [
        TranslationResult("One.", "Un."),
        TranslationResult("Two.", "Deux.\n\n& <"),
    ]
    srt = translate_subtitles(pipeline, {"segments": segments, "words": []}, target_lang="French")
    pipeline.translate_batch.assert_called_once_with(
        ["One.", "Two."], source_lang="auto", target_lang="French", glossary=None
    )
    assert srt == "1\n00:00:00,001 --> 00:01:00,000\nUn.\n\n2\n01:00:00,000 --> 01:00:01,000\nDeux. &amp; &lt;\n"
    assert translate_subtitles(pipeline, segments, format="vtt") == "WEBVTT\n\n" + srt.replace(",", ".")


@pytest.mark.parametrize(
    "invalid",
    [
        {},
        [],
        [None],
        [{"text": "", "start": 1, "end": 2}],
        [{"text": "One", "start": 0, "end": 0.0001}],
        [{"text": "One", "start": -1, "end": 1}],
        [{"text": "One", "start": True, "end": 1}],
        [{"text": "One", "start": 0, "end": float("inf")}],
        [{"text": "One", "start": 0, "end": 2}, {"text": "Two", "start": 1, "end": 3}],
    ],
)
def test_bad_cues_fail_before_generation(invalid):
    pipeline = Mock()
    with pytest.raises(ValueError):
        translate_subtitles(pipeline, invalid)
    pipeline.translate_batch.assert_not_called()
