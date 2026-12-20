"""Device selection shared by single-host Python workflows."""

from collections.abc import Sequence


def local_gpu_ranks(devices: Sequence[int]) -> list[int]:
    """Map visible devices to Eole's consecutive local worker indices."""
    if isinstance(devices, (str, bytes)):
        raise TypeError("devices must be a sequence of CUDA indices or [] for CPU")
    ranks = list(devices)
    if any(type(rank) is not int for rank in ranks) or ranks != list(range(len(ranks))):
        raise ValueError("Use visible devices [0, 1, ...] or [] for CPU. Set CUDA_VISIBLE_DEVICES before launch.")
    return ranks
