"""CTC forced alignment and optional boundary placement on a finer time grid."""

from itertools import accumulate

import numpy as np


def required_frames(labels):
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def forced_align(log_probs, labels, blank, *, allow_partial=False):
    """Find a CTC path, optionally leaving a suffix of the transcript for later frames."""
    scores = np.asarray(log_probs, dtype=np.float32)
    frames, classes = scores.shape
    if allow_partial:
        labels = labels[:frames]  # At most one new label per frame.
    if not 0 <= blank < classes or any(i == blank or not 0 <= i < classes for i in labels):
        raise ValueError("Invalid CTC label or blank.")
    if not allow_partial and frames < required_frames(labels):
        raise ValueError("Too few frames for the CTC labels and adjacent repeats.")
    if not len(labels):
        return np.full(frames, blank, dtype=np.int64)

    # Interleave blanks. Only different labels may skip the blank between them.
    states = np.full(2 * len(labels) + 1, blank, dtype=np.int64)
    states[1::2] = labels
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[3::2] = states[3::2] != states[1:-2:2]
    back = np.zeros((frames, len(states)), dtype=np.int8)
    prev = np.full(len(states) + 2, -np.inf, dtype=np.float32)
    prev[2:4] = scores[0, states[:2]]
    for t in range(1, frames):
        stay, advance = prev[2:], prev[1:-1]
        skip = np.where(can_skip, prev[:-2], -np.inf)
        jump = (skip > advance) & (skip > stay)
        step = (advance > stay) & (advance >= skip)
        back[t] = np.where(jump, 2, step)
        prev[2:] = np.where(jump, skip, np.where(step, advance, stay)) + scores[t, states]

    # Ending on any state is equivalent to appending free frames for the remaining labels.
    if allow_partial:
        index = int(prev[2:].argmax())
    else:
        index = len(states) - (1 if prev[-1] > prev[-2] else 2)
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = states[index]
        index -= int(back[t, index])
    return path


def label_spans(path, blank):
    """Collapse consecutive emissions into half-open spans, excluding blanks."""
    cuts = np.flatnonzero(path[1:] != path[:-1]) + 1
    return [(int(a), int(b)) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(path)]) if a < b and path[a] != blank]


def align_chunks(scores, labels, blank):
    """Align one transcript across chunks, committing only cuts surrounded by CTC blanks."""
    offsets = list(accumulate(map(len, scores), initial=0))
    spans = []
    first_chunk = 0
    for cut in range(1, len(scores) + 1):
        first_label = len(spans)
        if first_label == len(labels):
            break
        # Look two chunks ahead. If speech crosses the cut, reconsider it in the next window.
        stop = min(cut + 2, len(scores))
        window = np.concatenate(scores[first_chunk:stop])
        # One extra label is enough to detect overflow without copying the whole remaining transcript.
        remaining = labels[first_label : first_label + len(window) + 1]
        partial = stop < len(scores) or required_frames(remaining) > len(window)
        path = forced_align(window, remaining, blank, allow_partial=partial)
        offset = offsets[first_chunk]
        end = offsets[cut] - offset
        if cut < len(scores) and not (path[end - 1] == path[end] == blank):
            continue
        spans.extend((offset + a, offset + b) for a, b in label_spans(path[:end], blank))
        first_chunk = cut
    return spans


def place_word_boundaries(scores, anchors, window, penalty, min_duration):
    """Maximize start/end scores near anchors, subject to ordered, non-overlapping words."""
    if not anchors:
        return []
    back = []
    previous_low = best = best_position = None
    for i, anchor in enumerate(np.asarray(anchors).flat):
        low = max(0, anchor - window)
        high = min(len(scores), anchor + window + 1)
        if low >= high:
            return None
        positions = np.arange(low, high)
        values = scores[low:high, i % 2] - penalty * np.abs(positions - anchor)
        if best is not None:
            gap = min_duration if i % 2 else 0
            limit = np.minimum(positions - gap - previous_low, len(best) - 1)
            values += np.where(limit >= 0, best[limit.clip(min=0)], -np.inf)
            back.append((low, best_position[limit.clip(min=0)]))
        if not np.isfinite(values).any():
            return None
        # Prefix maxima prefer the latest equal candidate; the final argmax prefers the first.
        best = np.maximum.accumulate(values)
        best_position = np.maximum.accumulate(np.where(values == best, positions, 0))
        previous_low = low
    path = [low + int(values.argmax())]
    for low, indices in reversed(back):
        path.append(int(indices[path[-1] - low]))
    path.reverse()
    return list(zip(path[::2], path[1::2]))
