"""Apply the GPU runner contract to all pytest files in the suite."""

import os

import pytest

REQUIRED = os.environ.get("EOLE_REQUIRE_GPU_TESTS") == "1"
DISTRIBUTED = os.environ.get("EOLE_REQUIRE_DISTRIBUTED_TESTS") == "1"
# Architecture-specific and optional fixture skips retain their own messages.
GPU_PREREQUISITE_SKIPS = {
    "Arbitrary-block graphs require CUDA",
    "Batched drafter RoPE requires CUDA",
    "CUDA DFlash2 continuous test",
    "CUDA MTP integration",
    "CUDA graph tests require CUDA",
    "CUDA integration test",
    "CUDA required for Marlin kernels",
    "CUDA required",
    "CUDA unavailable",
    "Drafter target lifetime checks require CUDA",
    "Eole CUDA extension required",
    "FLA convolution adapter unavailable",
    "FLA is optional",
    "FLA norm adapter unavailable",
    "FLA norm dispatch requires CUDA inputs",
    "FLA norm unavailable",
    "FLA unavailable",
    "Fixed-buffer replay requires CUDA",
    "Fused Q/K normalization requires CUDA",
    "Hybrid overlap requires CUDA",
    "Marlin execution requires CUDA",
    "Marlin packing requires CUDA",
    "Ring writes require CUDA",
    "requires CUDA",
    "requires Eole CUDA extension",
    "requires Eole MoE routing extension",
    "requires Eole routing extension",
    "requires NVIDIA CUDA",
}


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
    if DISTRIBUTED and report.skipped:
        report.outcome = "failed"
        report.longrepr = f"Required distributed test was skipped: {report.longrepr}"
    if REQUIRED and report.skipped and isinstance(report.longrepr, tuple):
        _, _, reason = report.longrepr
        reason = reason.removeprefix("Skipped: ")
        if reason in GPU_PREREQUISITE_SKIPS:
            report.outcome = "failed"
            report.longrepr = f"Required GPU coverage was skipped: {reason}"
    return report
