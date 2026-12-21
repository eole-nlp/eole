"""Shared helpers for the end-to-end CPU journey tests.

The journey tests drive the ``eole`` console script in fresh subprocesses
rather than calling into the package in-process: the minimal-install CI job
must exercise the package installed in its virtual environment (an
in-process call would import the repository checkout and never touch it),
and the threading and compile environment variables only take effect when
set before Eole and PyTorch initialize. Every journey runs with GPUs hidden
and torch compile off, on CPU.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def eole_executable():
    """The ``eole`` console script of the environment running the tests."""
    sibling = Path(sys.executable).with_name("eole")
    if sibling.is_file():
        return str(sibling)
    on_path = shutil.which("eole")
    if on_path:
        return on_path
    pytest.fail("no `eole` console script found next to the running python or on PATH")


def journey_environment(**overrides):
    """The environment every journey subprocess runs with.

    The GPU, compile and threading variables are only read when Eole and
    PyTorch initialize, so they must be part of the environment the fresh
    process starts with; setting them in-process (after pytest collection
    has imported both) comes too late.
    """
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "EOLE_TORCH_COMPILE": "0",
        "OMP_NUM_THREADS": "4",
    }
    environment.update(overrides)
    return environment


def run_eole(environment, *args):
    """Run one ``eole`` command in a fresh process, failing with its output.

    The commands run from the repository root because journey configs locate
    the recipe corpus files relative to it, and through the console script
    so the package of the running environment is the one under test: a
    script's import path starts at its own directory, never at the cwd.
    """
    result = subprocess.run(
        [eole_executable(), *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        timeout=300,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(
            f"`eole {' '.join(args)}` failed with status {result.returncode}:\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    return result
