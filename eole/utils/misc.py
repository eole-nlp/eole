"""Shared tensor, random seed, path and dependency helpers."""

import os
import random

import numpy as np
import torch


def optional_dependency_error(feature, extra, package):
    """Build the ImportError raised when an optional dependency is missing.

    Args:
        feature: what the caller asked for, e.g. "The fuzzymatch transform".
        extra: pip extra that provides the dependency, e.g. "transforms".
        package: the missing import name, e.g. "rapidfuzz".

    Returns:
        :obj:`ImportError`: the caller chains it with ``from`` the original error.
    """
    return ImportError(
        f"{feature} requires {package} from the eole[{extra}] extra. "
        f'Install it with: python -m pip install "eole[{extra}]"'
    )


def check_path(path, exist_ok=False, log=print):
    """Check if `path` exists, makedirs if not else warning/IOError."""
    if os.path.exists(path):
        if exist_ok:
            log(f"path {path} exists, may overwrite...")
        else:
            raise IOError(f"path {path} exists, stop.")
    else:
        if os.path.dirname(path) != "":
            os.makedirs(os.path.dirname(path), exist_ok=True)


def sequence_mask(lengths, max_len=None):
    """
    Creates a boolean mask from sequence lengths.
    """
    max_len = max_len or lengths.max()
    return torch.arange(0, max_len, device=lengths.device) >= lengths.unsqueeze(1)


def tile(x, count, dim=0):
    """
    Tiles x on dimension dim count times.
    """
    return x.repeat_interleave(count, dim)


def set_random_seed(seed, is_cuda):
    """Sets the random seed."""
    if seed > 0:
        torch.manual_seed(seed)
        # Keep dataset shuffling consistent across ranks.
        random.seed(seed)
        # Some cuDNN algorithms are nondeterministic even with a fixed seed.
        torch.backends.cudnn.deterministic = True
        np.random.seed(seed)

    if is_cuda and seed > 0:
        # These ensure same initialization in multi gpu mode
        torch.cuda.manual_seed(seed)
