"""CTC forced alignment and optional boundary placement on a finer time grid."""

from itertools import accumulate

import numpy as np


def required_frames(labels):
    return len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))


def _ctc_states(labels, blank, classes):
    if not 0 <= blank < classes or any(i == blank or not 0 <= i < classes for i in labels):
        raise ValueError("Invalid CTC label or blank.")
    states = np.full(2 * len(labels) + 1, blank, dtype=np.int64)
    states[1::2] = labels
    return states


def _state_path(scores, states, start, min_end):
    """Continue from the last committed CTC state, ending at or beyond min_end."""
    frames = len(scores)
    # Each frame advances at most two states. Only distinct labels may skip a blank.
    states = states[start : start + 2 * frames + 1]
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[2:] = states[2:] != states[:-2]
    back = np.zeros((frames, len(states)), dtype=np.int8)
    prev = np.full(len(states) + 2, -np.inf, dtype=np.float32)
    prev[2] = 0.0
    for t in range(frames):
        stay, advance = prev[2:], prev[1:-1]
        skip = np.where(can_skip, prev[:-2], -np.inf)
        jump = (skip > advance) & (skip > stay)
        step = (advance > stay) & (advance >= skip)
        back[t] = np.where(jump, 2, step)
        prev[2:] = np.where(jump, skip, np.where(step, advance, stay)) + scores[t, states]

    first = max(0, min_end - start)
    index = first + int(prev[2 + first :].argmax())
    if not np.isfinite(prev[2 + index]):
        raise ValueError("No finite CTC path reaches an allowed end state.")
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = start + index
        index -= int(back[t, index])
    return path


def forced_align(log_probs, labels, blank, *, allow_partial=False):
    """Find a CTC path, optionally leaving a suffix of the transcript for later frames."""
    scores = np.asarray(log_probs, dtype=np.float32)
    if allow_partial:
        labels = labels[: len(scores)]
    states = _ctc_states(labels, blank, scores.shape[1])
    if not allow_partial and len(scores) < required_frames(labels):
        raise ValueError("Too few frames for the CTC labels and adjacent repeats.")
    min_end = 0 if allow_partial else len(states) - 2
    return states[_state_path(scores, states, start=0, min_end=min_end)]


def label_spans(path, blank):
    """Collapse consecutive emissions into half-open spans, excluding blanks."""
    cuts = np.flatnonzero(path[1:] != path[:-1]) + 1
    return [(int(a), int(b)) for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(path)]) if a < b and path[a] != blank]


def _state_deadlines(states, frames):
    """Latest cut at each state that leaves enough frames to finish the transcript."""
    # Compute required_frames for every suffix in one pass. Only blanks between repeats cost a frame.
    labels = states[1::2]
    steps = np.zeros_like(states)
    steps[1::2] = 1
    steps[2:-1:2] = labels[:-1] == labels[1:]
    progress = np.cumsum(steps)
    return progress + (frames - progress[-1])


_LOOKAHEAD = 2
_MAX_WINDOW_CHUNKS = 8


def align_chunks(scores, labels, blank):
    """Prefer blank cuts, carrying the active CTC state through continuous speech."""
    if not len(scores) or not len(labels):
        return []
    offsets = list(accumulate(map(len, scores), initial=0))
    states = _ctc_states(labels, blank, scores[0].shape[1])
    deadlines = _state_deadlines(states, offsets[-1])
    feasible = deadlines[0] >= 0
    aligned = np.full(offsets[-1], blank, dtype=np.int64)
    first_chunk = 0
    state = 0
    for cut in range(1, len(scores) + 1):
        if state == len(states) - 1:
            break
        stop = min(cut + _LOOKAHEAD, first_chunk + _MAX_WINDOW_CHUNKS, len(scores))
        offset = offsets[first_chunk]
        window = np.concatenate(scores[first_chunk:stop], dtype=np.float32)
        at_limit = stop - first_chunk >= _MAX_WINDOW_CHUNKS
        # At the limit we must commit even during speech. Constrain the end of the
        # path so every earlier cut also leaves enough frames for the suffix.
        min_end = state
        if feasible and (at_limit or stop == len(scores)):
            min_end = np.searchsorted(deadlines, offsets[stop])
        path = _state_path(window, states, state, min_end)
        end = offsets[cut] - offset
        last = path[end - 1]
        if cut < len(scores) and not at_limit:
            if states[last] != blank or states[path[end]] != blank:
                continue
            if feasible and offsets[cut] > deadlines[last]:
                continue
        aligned[offset : offsets[cut]] = states[path[:end]]
        state = last
        first_chunk = cut
    # Collapse once so a label spanning a forced cut is counted only once.
    return label_spans(aligned, blank)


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
