"""Refine word times against speech intervals on the original recording timeline."""

from itertools import pairwise

_MIN_PAUSE_SECONDS = 0.25
_MIN_WORD_SECONDS = 0.08


def trim_word_pauses(words, speech, sample_rate):
    """Trim ordered, non-overlapping words in place, using the unmerged speech spans.

    Only move edges inside a long enough pause. Leave words that span the
    entire pause or lie wholly inside it alone: neither has a safe cut.
    """
    min_pause = _MIN_PAUSE_SECONDS * sample_rate
    min_word = _MIN_WORD_SECONDS * sample_rate
    index = 0
    for previous, following in pairwise(speech):
        left, right = previous.end_sample, following.start_sample
        if right - left < min_pause:
            continue
        while index < len(words):
            word = words[index]
            start = round(word["start"] * sample_rate)
            end = round(word["end"] * sample_rate)
            if left <= start < right and end - right >= min_word:
                word["start"] = right / sample_rate
            if left < end <= right and left - start >= min_word:
                word["end"] = left / sample_rate
            # Keep the current word if its end could fall in a later pause.
            if end > right:
                break
            index += 1
