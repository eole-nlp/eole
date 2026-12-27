"""Native timing without external checkpoints, torchaudio or a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from eole.inputters.audio_chunking import AudioChunk
from eole.modules.alignment.heads import AudioAlignmentHead
from eole.predict.alignment import ctc
from eole.predict.alignment.cohere import CohereWordAligner
from eole.predict.alignment.ctc import forced_align, label_spans, place_word_boundaries
from eole.predict.alignment.vad import trim_word_pauses
from eole.predict.alignment.whisper import align_words


@pytest.mark.parametrize("exact_times", [False, True])
def test_whisper_keeps_trailing_punctuation_text_but_not_its_duration(exact_times):
    # A decimal point is internal; repeated marks and final punctuation are trailing.
    pieces = [" 3", ".", "14", "?", "!", " next", "。"]
    weights = torch.eye(len(pieces)).repeat_interleave(5, dim=1).unsqueeze(0)
    words = align_words(
        weights,
        dict(enumerate(pieces)),
        AudioChunk(16032, 27232),
        sample_rate=16000,
        resolution=0.02,
        filter_width=1,
        exact_times=exact_times,
    )
    assert [word["text"] for word in words] == ["3.14?!", "next。"]
    times = [t for word in words for t in (word["start"], word["end"])]
    assert times == ([1.002, 1.302, 1.502, 1.602] if exact_times else [1.0, 1.3, 1.5, 1.6])


@pytest.mark.parametrize("pieces", [[" one", "."], ["?", "!"], [" word."]])
def test_whisper_does_not_collapse_a_word_to_zero_at_a_punctuation_tie(pieces):
    words = align_words(
        torch.ones(1, len(pieces), 1),
        dict(enumerate(pieces)),
        AudioChunk(0, 320),
        sample_rate=16000,
        resolution=0.02,
        filter_width=7,
        exact_times=True,
    )
    assert words == [dict(text="".join(pieces).strip(), start=0.0, end=0.02)]


@pytest.mark.parametrize("rate", [8000, 16000])
def test_vad_trims_both_edges_across_consecutive_pauses(rate):
    speech = [AudioChunk(0, rate), AudioChunk(rate * 5 // 4, rate * 2), AudioChunk(rate * 3, rate * 4)]
    words = [dict(text="word", start=a, end=b) for a, b in [(0.92, 1.1), (1.1, 2.5), (2.5, 3.08)]]
    trim_word_pauses(words, speech, rate)
    assert [(w["start"], w["end"]) for w in words] == [(0.92, 1.0), (1.25, 2.0), (3.0, 3.08)]


@pytest.mark.parametrize(
    "start,end",
    [
        (0.5, 1.1),  # gap one sample short of 250 ms
        (1.95, 2.3),  # would leave less than 80 ms before the gap
        (2.5, 3.05),  # would leave less than 80 ms after the gap
        (2.1, 2.9),  # neither edge touches speech
        (1.7, 3.2),  # speech on both sides, no safe trim
    ],
)
def test_vad_leaves_ambiguous_word_times_alone(start, end):
    speech = [AudioChunk(0, 8000), AudioChunk(9999, 16000), AudioChunk(24000, 32000)]
    words = [dict(text="word", start=start, end=end)]
    trim_word_pauses(words, speech, 8000)
    assert words == [dict(text="word", start=start, end=end)]


@pytest.mark.parametrize("labels,path", [([1, 1], [2, 1, 2, 1]), ([0, 1], [0, 1, 1, 2]), ([], [2, 2])])
def test_ctc_paths(labels, path):
    actual = forced_align(np.eye(3)[path], labels, blank=2)
    assert actual.tolist() == path
    assert [path[a] for a, _ in label_spans(actual, 2)] == labels


def test_ctc_ties_and_invalid_targets():
    assert forced_align(np.zeros((5, 3)), [1, 2], 0).tolist() == [1, 2, 2, 2, 2]
    for labels in ([1, 1], [0], [-1], [3]):
        with pytest.raises(ValueError):
            forced_align(np.zeros((2, 3)), labels, 0)


def test_masked_ctc_scores_require_a_finite_path_to_an_allowed_end():
    scores = np.array([[0, -np.inf], [-np.inf, 0]])
    assert forced_align(scores, [1], blank=0).tolist() == [0, 1]
    assert forced_align(scores[:1], [1], blank=0, allow_partial=True).tolist() == [0]
    with pytest.raises(ValueError, match="No finite CTC path"):
        forced_align(scores[:1], [1], blank=0)


def test_forced_cut_rejects_unreachable_end_states():
    scores = [np.array([[0, -np.inf, -np.inf]])] * 10
    with pytest.raises(ValueError, match="No finite CTC path"):
        ctc.align_chunks(scores, [1, 2] * 5, blank=0)


@pytest.mark.parametrize("labels", [[1, 2, 1, 2, 1, 2, 1], [1, 1, 2, 2, 1]])
def test_blank_cut_must_leave_room_for_remaining_labels_and_repeats(labels):
    scores = [np.array([[0, -1, -1]] * 2)] * 4
    expected = forced_align(np.concatenate(scores), labels, blank=0)
    assert ctc.align_chunks(scores, labels, blank=0) == label_spans(expected, blank=0)


@pytest.mark.parametrize("lookahead", [ctc._LOOKAHEAD, ctc._MAX_WINDOW_CHUNKS])
def test_continuous_speech_keeps_alignment_windows_bounded(monkeypatch, lookahead):
    monkeypatch.setattr(ctc, "_LOOKAHEAD", lookahead)
    labels = [1, 2] * 200
    scores = [np.eye(3)[[1, 2] * 5]] * 40
    align = Mock(wraps=ctc._state_path)
    monkeypatch.setattr(ctc, "_state_path", align)
    assert ctc.align_chunks(scores, labels, blank=0) == [(i, i + 1) for i in range(len(labels))]
    assert max(len(call.args[0]) for call in align.call_args_list) <= ctc._MAX_WINDOW_CHUNKS * len(scores[0])


def test_forced_cut_reserves_separators_for_repeated_labels():
    labels = [1, 1, 2, 2] * 40
    scores = [np.array([[0, -1, -1]] * 6)] * 40
    expected = forced_align(np.concatenate(scores), labels, blank=0)
    assert ctc.align_chunks(scores, labels, blank=0) == label_spans(expected, blank=0)


def test_sustained_label_and_repeat_across_many_chunks():
    path = [1] * 95 + [0] + [1] * 104
    scores = np.split(np.eye(3)[path], 20)
    assert ctc.align_chunks(scores, [1, 1], blank=0) == [(0, 95), (96, 200)]


def test_boundary_constraints_and_fallback():
    scores = np.zeros((16, 2))
    scores[[1, 8], 0] = 5
    scores[[7, 14], 1] = 5
    anchors = [(0, 8), (8, 16)]
    assert place_word_boundaries(scores, anchors, 3, 0.05, 6) == [(1, 7), (8, 14)]
    assert place_word_boundaries(scores, anchors, 3, 0.05, 8) is None


@torch.inference_mode()
def test_selected_ctc_classes_and_unpadded_boundary_scores():
    encoder = SimpleNamespace(hidden_size=8, num_mel_bins=4, subsampling_factor=8)
    config = SimpleNamespace(
        word_timestamp_layer=0,
        word_boundary_layer=1,
        hidden_size=4,
        kernel_size=3,
        word_boundary_dilations=[1, 2],
        vocab_size=7,
    )
    head = AudioAlignmentHead(encoder, config).eval()
    hidden = {i: torch.randn(2, 5, 8) for i in head.layers}
    mel = torch.randn(4, 13)
    classes = [0, 2, 6]
    logits, boundaries = head(hidden, 1, mel, classes)
    full = head.ctc(hidden[0].transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(logits, full[1, :2, classes])
    assert boundaries.shape == (13, 2)
    torch.testing.assert_close(boundaries, head.boundary(hidden[1][1:, :2], mel[None])[0])
    assert head.required_layers(refine=True) == (0, 1)
    assert head.required_layers(refine=False) == (0,)
    coarse, skipped = head({0: hidden[0]}, 1, mel, classes, refine=False)
    torch.testing.assert_close(coarse, logits)
    assert skipped is None
    head.ctc.bfloat16()
    low_precision, _ = head(hidden, 1, mel, classes)
    assert low_precision.dtype == torch.float32 and head.ctc.weight.dtype == torch.bfloat16


@pytest.fixture
def aligner():
    aligner = object.__new__(CohereWordAligner)
    aligner.factor, aligner.hop, aligner.sample_rate, aligner.blank = 8, 1, 100, 4
    aligner.config = SimpleNamespace(
        word_boundary_window_frames=3, word_boundary_penalty=0.05, word_boundary_min_duration_frames=6
    )
    aligner.tokenizer = Mock()
    aligner.tokenizer.normalizer.normalize_str.side_effect = str.strip
    aligner.tokenizer.decoder.decode.side_effect = lambda pieces: pieces[0]
    aligner.splitter = Mock()
    aligner.splitter.pre_tokenize_str.side_effect = lambda text: [(word, None) for word in text.split()]
    aligner.ctc_tokenizer = Mock()
    aligner.ctc_tokenizer.encode.side_effect = lambda text, **kwargs: SimpleNamespace(
        ids=[4] + [int(c) for c in text if c in "0123"]
    )
    return aligner


def test_target_normalization_keeps_original_word_text(aligner):
    targets, labels = aligner._targets("１ß ! 2.3", "de")
    assert [call.args[0] for call in aligner.ctc_tokenizer.encode.call_args_list] == ["1ss", "!", "2.3"]
    assert targets == [("１ß", 0, 1), ("2.3", 1, 3)] and labels == [1, 2, 3]
    aligner.tokenizer.encode.return_value.tokens = ["日本1", "語2"]
    assert aligner._targets("日本1語2", "auto")[0] == [("日本1", 0, 1), ("語2", 1, 2)]


@pytest.mark.parametrize("language", ["zh", "ja", "auto", None])
def test_byte_fallback_preserves_character_and_token_boundaries(aligner, language):
    from tokenizers import Tokenizer, decoders, models

    pieces = [f"<0x{byte:02X}>" for byte in range(256)] + ["れ", "た", "れた"]
    vocab = {piece: i for i, piece in enumerate(pieces)}
    tokenizer = Tokenizer(models.BPE(vocab, [("れ", "た")], byte_fallback=True))
    tokenizer.decoder = decoders.ByteFallback()
    aligner.tokenizer = aligner.ctc_tokenizer = tokenizer
    aligner.blank = len(vocab)

    text = "磁れた俄亥𠀀"
    targets, labels = aligner._targets(text, language)
    assert targets == [("磁", 0, 3), ("れた", 3, 4), ("俄", 4, 7), ("亥", 7, 10), ("𠀀", 10, 14)]
    assert labels == tokenizer.encode(text).ids


def test_absolute_times_and_refinement(aligner):
    def project(classes, length):
        assert classes.tolist() == [1, 2, 4] and length == 16
        boundary = torch.full((length, 2), -10.0)
        boundary[[1, 8], 0] = boundary[[7, 14], 1] = 10
        return torch.eye(3)[:2] * 20, boundary

    words, diagnostics = aligner.align("1 2", "en", AudioChunk(100, 116), project)
    assert not diagnostics
    assert words == [dict(text="1", start=1.01, end=1.07), dict(text="2", start=1.08, end=1.14)]


def test_ctc_only_skips_refinement_without_reporting_a_fallback(aligner):
    project = Mock(return_value=(torch.eye(3)[:2] * 20, None))
    words, diagnostics = aligner.align("1 2", "en", AudioChunk(100, 113), project)
    assert not diagnostics
    assert words == [dict(text="1", start=1.0, end=1.08), dict(text="2", start=1.08, end=1.13)]


@pytest.mark.parametrize("refine", [False, True])
def test_reference_word_crosses_partial_chunk_frames(aligner, refine):
    chunks = [AudioChunk(0, 13), AudioChunk(13, 30)]

    def project(chunk, classes, length):
        assert classes.tolist() == [1, 2, 3, 4]
        path = [3, 0] if chunk == chunks[0] else [1, 2, 3]
        boundary = torch.full((length, 2), -10.0)
        if chunk == chunks[0]:
            boundary[7, 0] = 10
        else:
            boundary[7, 1] = boundary[9, 0] = boundary[16, 1] = 10
        return torch.eye(4)[path] * 20, boundary if refine else None

    words, diagnostics = aligner.align_recording("12 3", "en", chunks, project)
    assert not diagnostics
    times = [(0.07, 0.20), (0.22, 0.29)] if refine else [(0.08, 0.21), (0.21, 0.29)]
    assert words == [dict(text=w, start=a, end=b) for w, (a, b) in zip(["12", "3"], times)]


def test_long_reference_only_reports_whole_words_and_indexes_missing_tail(aligner):
    chunks = [AudioChunk(i, i + 16) for i in range(0, 80, 16)]
    paths = iter([[0, 3], [3, 1], [1, 3], [3, 2], [2, 0]])

    def project(chunk, classes, length):
        return torch.eye(4)[next(paths)] * 20, None

    words, diagnostics = aligner.align_recording("1 2 3 11 2 3 123 123", "en", chunks, project)
    assert words == [
        dict(text="1", start=0, end=0.08),
        dict(text="2", start=0.24, end=0.40),
        dict(text="3", start=0.56, end=0.72),
    ]
    assert "Insufficient" in diagnostics["alignment_error"]
    assert diagnostics["unaligned_words"] == [
        {"text": word, "index": i} for i, word in enumerate(["11", "2", "3", "123", "123"], 3)
    ]


def test_incomplete_reference_keeps_both_alignment_diagnostics(aligner):
    chunks = [AudioChunk(0, 4), AudioChunk(4, 8)]
    logits = iter(torch.eye(4)[:2] * 20)

    def project(chunk, classes, length):
        return next(logits)[None], torch.zeros(length, 2)

    words, diagnostics = aligner.align_recording("1 2 3", "en", chunks, project)
    assert words == [dict(text="1", start=0, end=0.04), dict(text="2", start=0.04, end=0.08)]
    assert diagnostics["unaligned_words"] == [{"text": "3", "index": 2}]
    assert "Insufficient audio" in diagnostics["alignment_error"]
    assert "using CTC times" in diagnostics["alignment_error"]


def test_split_frames_and_short_or_empty_transcripts(aligner):
    project = Mock(return_value=(torch.tensor([[20.0, 0.0, 0.0]]), torch.zeros(8, 2)))
    span = AudioChunk(0, 8)
    words, diagnostics = aligner.align("1 2", "en", span, project)
    assert [w["end"] for w in words] == [0.04, 0.08]
    assert "using CTC" in diagnostics["alignment_error"]
    words, diagnostics = aligner.align("1 1", "en", span, project)
    assert not words and "Insufficient" in diagnostics["alignment_error"]
    assert [w["index"] for w in diagnostics["unaligned_words"]] == [0, 1]
    assert aligner.align("", "en", span, project) == ([], {})
    project.assert_called_once()
    aligner.hop = 4
    project.return_value = torch.tensor([[20.0, 0.0]]), torch.zeros(1, 2)
    words, _ = aligner.align("1", "en", AudioChunk(12, 13), project)
    assert words == [dict(text="1", start=0.12, end=0.13)]
