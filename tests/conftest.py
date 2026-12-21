"""Apply the GPU runner contract to all pytest files in the suite."""

import os

import pytest

REQUIRED = os.environ.get("EOLE_REQUIRE_GPU_TESTS") == "1"
DISTRIBUTED = os.environ.get("EOLE_REQUIRE_DISTRIBUTED_TESTS") == "1"


def pytest_sessionstart(session):
    if not REQUIRED:
        return
    try:
        import torch

        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError("no NVIDIA CUDA device is visible")
        torch.cuda.get_device_properties(0)

        import flash_attn  # noqa: F401
        import fla  # noqa: F401
        import triton  # noqa: F401

        from eole.ops import _CPP_OPS_AVAILABLE

        if not _CPP_OPS_AVAILABLE:
            raise RuntimeError("Eole's compiled CUDA extension could not be loaded")
    except (ImportError, OSError, RuntimeError, AssertionError) as error:
        pytest.exit(f"EOLE_REQUIRE_GPU_TESTS=1: {error}", returncode=pytest.ExitCode.USAGE_ERROR)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    required_gpu = REQUIRED and item.get_closest_marker("gpu") and not item.get_closest_marker("gpu_optional")
    if report.skipped and (DISTRIBUTED or required_gpu):
        report.outcome = "failed"
        suite = "distributed" if DISTRIBUTED else "GPU"
        report.longrepr = f"Required {suite} test was skipped: {report.longrepr}"
    return report
