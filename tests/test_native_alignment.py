"""Native timing without external checkpoints, torchaudio or a GPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from eole.inputters.audio_chunking import AudioChunk
from eole.modules.alignment.heads import AudioAlignmentHead
from eole.predict.alignment.cohere import CohereWordAligner
from eole.predict.alignment.ctc import forced_align, label_spans, place_word_boundaries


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
