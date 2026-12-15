"""Diagnose the local Eole installation: variant, kernels, and backends.

``eole doctor`` answers the two questions behind most support reports —
which installation variant is in use, and whether the compiled CUDA kernels
are actually loadable — and prints the exact command that fixes the common
case: a GPU machine running the pure-Python wheel. The report is read-only:
it loads no models and touches no files. It exits non-zero only when the
environment visibly cannot run the quantized routes, so it can gate scripts.
"""

import importlib.util
from importlib import metadata

import torch

import eole
from eole.bin.base import BaseBin
from eole.ops import _CPP_OPS_AVAILABLE, _DYNAMIC_QUANT_OPS_AVAILABLE

# The torch / CUDA combination of the wheels published by the Build CUDA
# Wheels workflow (its dispatch defaults). The doctor prints the matching
# install line when the compiled extension is missing on a GPU machine.
PUBLISHED_VARIANT = "cu132torch215"
WHEEL_INDEX = "https://github.com/eole-nlp/eole/releases/download/{version}/wheel-index.html"


def installed_version():
    """Version of the installed eole distribution, or ``None`` without one."""
    try:
        return metadata.version("eole")
    except metadata.PackageNotFoundError:
        return None


def fix_line(version):
    """The prebuilt-wheel install command for the release of ``version``."""
    base = version.split("+", 1)[0]
    return (
        f'python -m pip install "eole[all]=={base}+{PUBLISHED_VARIANT}" '
        f"--find-links {WHEEL_INDEX.format(version=base)}"
    )


def _ops_file():
    """Path of the compiled extension when importable, else ``None``."""
    try:
        from eole import _ops

        return getattr(_ops, "__file__", None)
    except ImportError:
        return None


def _optional_backends():
    """(module, install hint) pairs of the optional runtime backends."""
    return (
        ("flash_attn", "flash-attn"),
        ("fla", "fla-core==0.6.0"),
        ("causal_conv1d", "causal-conv1d"),
        ("ctranslate2", '"eole[ct2]"'),
        ("torchcodec", '"eole[audio]"'),
    )


def collect_report():
    """Return ``(lines, problems)`` describing this installation.

    ``problems`` carries the entries that make the environment visibly unable
    to run the quantized GPU routes; a CPU machine without kernels reports
    clean.
    """
    lines = []
    problems = []

    version = installed_version()
    if version is None:
        lines.append("installed: not pip-installed (running from a source checkout)")
    elif "+" in version:
        lines.append(f"installed: {version} (prebuilt CUDA wheel variant)")
    else:
        lines.append(f"installed: {version} (pure-Python wheel or source install)")
    lines.append(f"package: {eole.__file__}")

    lines.append(f"torch: {torch.__version__} (CUDA build {torch.version.cuda or 'none'})")
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        lines.append(f"CUDA: available, {count} device(s)")
        for rank in range(count):
            try:
                capability = torch.cuda.get_device_capability(rank)
                name = torch.cuda.get_device_name(rank)
                lines.append(f"device {rank}: {name} (sm_{capability[0]}{capability[1]})")
            except (RuntimeError, AssertionError) as error:
                lines.append(f"device {rank}: cannot open ({error})")
                problems.append(f"CUDA device {rank} cannot be opened: {error}")
        cuda_visible = True
    else:
        lines.append("CUDA: not available (CPU-only torch build, no driver, or no visible device)")
        cuda_visible = False

    ops_file = _ops_file()
    if ops_file:
        lines.append(f"Eole CUDA extension: {ops_file}")
    else:
        lines.append("Eole CUDA extension: not installed")
        if cuda_visible and not _CPP_OPS_AVAILABLE:
            if version is None:
                problems.append(
                    "a GPU is visible but the source checkout has no compiled kernels; "
                    "build them with `MAX_JOBS=2 python setup.py build_ext --inplace` "
                    "or install the prebuilt wheel"
                )
            elif "+" in version:
                problems.append(
                    f"the CUDA wheel variant {version} is installed but its extension "
                    "does not load; reinstall it with the --force-reinstall flag of the "
                    "command below, or rebuild from source"
                )
            else:
                problems.append(
                    "a GPU is visible but the compiled eole._ops extension is missing; "
                    "the quantized routes (Marlin INT4, runtime INT8, W8A8, FP8 Marlin) "
                    "will not run"
                )
    dynamic_status = "loaded" if _DYNAMIC_QUANT_OPS_AVAILABLE else "not available"
    lines.append(f"dynamic quantization kernels (runtime INT8, W8A8): {dynamic_status}")

    for module, hint in _optional_backends():
        available = importlib.util.find_spec(module) is not None
        lines.append(f"{module}: {'available' if available else f'missing (pip install {hint})'}")

    if problems and cuda_visible and version is not None and "+" not in version:
        lines.append("")
        lines.append("Prebuilt kernels for this release install with:")
        lines.append(fix_line(version))

    return lines, problems


class Doctor(BaseBin):
    """Print the installation report.

    Exits with status 1 when the report carries a problem, 0 otherwise.
    """

    @classmethod
    def add_args(cls, parser):
        return None  # the report takes no options

    @classmethod
    def run(cls, args):
        lines, problems = collect_report()
        for line in lines:
            print(line)
        print()
        if not problems:
            print("No problems detected.")
            return
        for problem in problems:
            print(f"problem: {problem}")
        raise SystemExit(1)
