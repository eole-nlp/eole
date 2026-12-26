"""Energy splits and speech windows use half-open spans, independent of the ASR model."""

import pytest
import torch

from eole.inputters.audio_chunking import AudioChunk, chunks_with_speech, energy_chunks, merge_speech_chunks


def test_speech_merging_limits_span_and_gap_without_compacting_silence():
    speech = [AudioChunk(2, 5), AudioChunk(7, 12), AudioChunk(13, 14), AudioChunk(17, 19)]
    assert merge_speech_chunks(speech, 10, 2) == [(2, 12), (13, 14), (17, 19)]
    assert merge_speech_chunks(speech, 10, 0) == speech
    assert not merge_speech_chunks([], 10, 2)


def test_long_speech_is_split_without_losing_a_tail():
    speech = [AudioChunk(7, 28), AudioChunk(29, 31)]
    assert merge_speech_chunks(speech, 10, 1) == [(7, 14), (14, 21), (21, 31)]
    with pytest.raises(ValueError, match="positive window"):
        merge_speech_chunks(speech, 0, 1)


def test_skip_only_non_overlapping_chunks():
    chunks = [AudioChunk(0, 5), AudioChunk(5, 12), AudioChunk(12, 19), AudioChunk(19, 20)]
    speech = [AudioChunk(5, 6), AudioChunk(10, 19)]
    assert chunks_with_speech(chunks, speech) == chunks[1:3]
    assert not chunks_with_speech(chunks, [])


def test_energy_chunk_boundaries_are_absolute_and_contiguous():
    waveform = torch.ones(730)
    waveform[320:330] = 0
    waveform[650:660] = 0
    assert energy_chunks(waveform, 350, 50, 10) == [AudioChunk(0, 320), AudioChunk(320, 650), AudioChunk(650, 730)]
    assert energy_chunks(waveform[:350], 350, 50, 10) == [AudioChunk(0, 350)]
    assert not energy_chunks(waveform[:0], 350, 50, 10)


def test_energy_search_excludes_last_exact_fit_and_uses_earliest_tie():
    waveform = torch.ones(351)
    waveform[340:350] = 0
    assert energy_chunks(waveform, 350, 50, 10) == [(0, 300), (300, 351)]
    assert energy_chunks(torch.zeros(701), 350, 50, 10) == [(0, 300), (300, 600), (600, 701)]
    assert energy_chunks(waveform, 350, 10, 10) == [(0, 345), (345, 351)]
    assert energy_chunks(waveform, 350, 0, 10) == [(0, 350), (350, 351)]


@pytest.mark.parametrize("sizes", [(0, 0, 1), (10, 10, 1), (10, -1, 1), (10, 2, 0)])
def test_invalid_windows(sizes):
    with pytest.raises(ValueError, match="windows"):
        energy_chunks(torch.zeros(20), *sizes)
