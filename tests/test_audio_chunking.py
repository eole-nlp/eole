"""Energy splits use half-open sample spans, independent of the ASR model."""

import pytest
import torch

from eole.inputters.audio_chunking import AudioChunk, energy_chunks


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
