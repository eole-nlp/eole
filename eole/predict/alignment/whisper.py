"""Turn Whisper decoder cross-attention into word times on the recording timeline."""

from itertools import pairwise

import numpy as np
import torch

from eole.inputters.audio_chunking import AudioChunk
from eole.inputters.audio_utils import dynamic_time_warping, median_filter

_TRAILING_PUNCTUATION = ".,!?;:…。！？，；：、"


def text_tokens(token_ids, vocab, tokenizer, eos_ids, timestamp_begin):
    """Map positions in the generated sequence to text pieces, retaining leading spaces."""
    pieces = {}
    for index, token_id in enumerate(token_ids):
        if token_id in eos_ids:
            break
        if token_id >= timestamp_begin:
            continue
        token = vocab.lookup_index(token_id)
        if token.startswith("<|") and token.endswith("|>"):
            continue
        if tokenizer is not None:
            token = tokenizer.decode([token_id], skip_special_tokens=False)
        pieces[index] = token
    return pieces


def _token_frames(weights, rows, filter_width):
    """Find the first frame visited for each text token in a monotone DTW path."""
    if weights.size(1) > 1:
        std, mean = torch.std_mean(weights, dim=1, keepdim=True)
        weights = (weights - mean) / (std + 1e-6)
    # Reflection padding requires more frames than the filter's half-width.
    if weights.size(-1) > filter_width // 2:
        weights = median_filter(weights, filter_width)
    scores = weights.mean(dim=0)[rows]
    tokens, frames = dynamic_time_warping(-scores.cpu().float().numpy())
    _, first = np.unique(tokens, return_index=True)
    return frames[first]


def align_words(weights, pieces, window: AudioChunk, *, sample_rate, resolution, filter_width, exact_times):
    """Align text pieces to a window, then group them at space boundaries.

    ``weights`` has shape (selected heads, decoder rows, audio frames). Its
    first row corresponds to the first generated token, including non-text IDs.
    """
    start, end = window
    # Crop *before* temporal smoothing: reflected edges must not see encoder padding.
    frames = max(1, round((end - start) / (sample_rate * resolution)))
    starts = _token_frames(weights[..., :frames], list(pieces), filter_width)

    def seconds(frame):
        offset = frame * resolution
        if exact_times:
            return (start + round(offset * sample_rate)) / sample_rate
        return round(start / sample_rate + offset, 2)

    times = [seconds(frame) for frame in starts]
    times.append(end / sample_rate if exact_times else round(end / sample_rate, 2))
    return _group_words(list(pieces.values()), times)


def _group_words(tokens, times):
    """Group pieces by leading spaces. The last time is the end of the window."""
    boundaries = [i for i, token in enumerate(tokens) if i == 0 or token.startswith(" ")]
    boundaries.append(len(tokens))

    words = []
    for first, stop in pairwise(boundaries):
        text = "".join(tokens[first:stop]).strip()
        if not text:
            continue
        # Trailing punctuation can occupy the entire pause before the next word.
        spoken_end = stop
        while spoken_end > first and not tokens[spoken_end - 1].strip(_TRAILING_PUNCTUATION):
            spoken_end -= 1
        if times[spoken_end] <= times[first]:  # DTW tie or punctuation-only group
            spoken_end = stop
        words.append({"text": text, "start": times[first], "end": times[spoken_end]})
    return words
