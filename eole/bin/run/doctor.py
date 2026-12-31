"""Diagnose the local Eole installation: variant, kernels, and backends.

``eole doctor`` answers the two questions behind most support reports —
which installation variant is in use, and whether the compiled CUDA kernels
are actually loadable. The default report is offline. Use --check-wheels
to query GitHub for a compatible release asset before installing.

By default the exit code is 1 only when the environment visibly cannot run
the quantized routes, so a CPU installation is a healthy report. Deployment
validation raises the bar explicitly with ``--require``:

    eole doctor --require cuda      # a usable CUDA device is visible
    eole doctor --require marlin    # the compiled Marlin kernels load
    eole doctor --require int8      # the runtime INT8 / W8A8 kernels load
"""

import importlib
import importlib.util
import re
from importlib import metadata

import httpx
from packaging.tags import sys_tags
import torch

import eole
from eole.bin.base import BaseBin
from eole.ops import _CPP_OPS_AVAILABLE, _DYNAMIC_QUANT_OPS_AVAILABLE

RELEASE_API = "https://api.github.com/repos/eole-nlp/eole/releases/tags/"
RELEASE_DOWNLOAD = "https://github.com/eole-nlp/eole/releases/download/"

# The GPTQ Marlin entry points of the compiled extension. Importing the
# extension only proves the file loaded; an older build can predate these
# kernels, so the requirement checks the symbols like the dynamic
# quantization detection does.
MARLIN_KERNELS = ("gptq_marlin_gemm", "gptq_marlin_repack")


def installed_version():
    """Version of the installed eole distribution, or ``None`` without one."""
    try:
        return metadata.version("eole")
    except metadata.PackageNotFoundError:
        return None


def wheel_variant_tag():
    """Return the candidate variant for the installed torch and CUDA build."""
    cuda = torch.version.cuda
    if not cuda:
        return None
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if not match:
        return None
    return f"cu{cuda.replace('.', '')}torch{match.group(1)}{match.group(2)}"


def wheel_advice(version):
    """Match actual release assets against this interpreter and installed torch."""
    base = version.split("+", 1)[0]
    variant = wheel_variant_tag()
    if not variant or not re.fullmatch(r"[0-9]+(?:[.][0-9]+){2}", base):
        return "Cannot identify a CUDA release for this installation."
    try:
        response = httpx.get(RELEASE_API + base, timeout=5)
        response.raise_for_status()
        assets = {
            asset["name"]: asset.get("digest")
            for asset in response.json()["assets"]
            if asset.get("state") == "uploaded"
        }
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as error:
        return f"Could not verify GitHub release {base} ({type(error).__name__})."
    for tag in sys_tags():
        filename = f"eole-{base}+{variant}-{tag}.whl"
        if filename in assets:
            # Construct the URL from local tags, never from arbitrary release text.
            url = f"{RELEASE_DOWNLOAD}{base}/{filename.replace('+', '%2B')}"
            digest = assets[filename]
            if isinstance(digest, str) and re.fullmatch("sha256:[0-9a-f]{64}", digest):
                url += "#sha256=" + digest.removeprefix("sha256:")
            flags = " --force-reinstall --no-deps" if "+" in version else ""
            return f'Compatible CUDA wheel found. Install with:\npython -m pip install{flags} "{url}"'
    return f"No compatible CUDA wheel for Eole {base}+{variant} on this Python ABI and platform."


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
        ("fla", "fla-core==0.6.2"),
        ("causal_conv1d", "causal-conv1d"),
        ("ctranslate2", '"eole[ct2]"'),
        ("torchcodec", '"eole[audio]"'),
    )


def _marlin_kernel_module():
    """The compiled extension when importable, else ``None``."""
    try:
        from eole import _ops

        return _ops
    except ImportError:
        return None


def marlin_kernels_available():
    """Whether the compiled extension exposes the GPTQ Marlin kernels."""
    if not _CPP_OPS_AVAILABLE:
        return False
    ops = _marlin_kernel_module()
    return ops is not None and all(hasattr(ops, name) for name in MARLIN_KERNELS)


def collect_report(*, check_wheels=False):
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
                problems.append(f"the CUDA wheel variant {version} is installed but its extension does not load")
            else:
                problems.append(
                    "a GPU is visible but the compiled eole._ops extension is missing; "
                    "the quantized routes (Marlin INT4, runtime INT8, W8A8, FP8 Marlin) "
                    "will not run"
                )
    dynamic_status = "loaded" if _DYNAMIC_QUANT_OPS_AVAILABLE else "not available"
    lines.append(f"dynamic quantization kernels (runtime INT8, W8A8): {dynamic_status}")
    marlin_status = "loaded" if marlin_kernels_available() else "not available"
    lines.append(f"Marlin kernels ({', '.join(MARLIN_KERNELS)}): {marlin_status}")

    for module, hint in _optional_backends():
        if importlib.util.find_spec(module) is None:
            lines.append(f"{module}: missing (pip install {hint})")
            continue
        try:
            importlib.import_module(module)
            lines.append(f"{module}: loads")
        except Exception as error:  # noqa: BLE001 - a broken backend is the finding
            # The package exists (find_spec succeeded), so a failure here —
            # including a ModuleNotFoundError raised for one of its own
            # dependencies — means the backend is broken, not missing.
            lines.append(f"{module}: installed but fails to load ({error})")

    if check_wheels and version is not None:
        lines.append(wheel_advice(version))
    elif problems and cuda_visible and version is not None:
        lines.append("Run `eole doctor --check-wheels` to check GitHub for a compatible CUDA wheel.")
    if problems and cuda_visible and version is not None:
        lines.append(
            "To build the extension from source with the CUDA toolkit and your installed torch, "
            "run `MAX_JOBS=2 python -m pip install . --no-build-isolation` from the matching Eole checkout."
        )

    return lines, problems


REQUIREMENTS = {
    "cuda": ("a visible, usable CUDA device", lambda: torch.cuda.is_available()),
    "marlin": ("the compiled Marlin kernels", marlin_kernels_available),
    "int8": ("the runtime INT8 / W8A8 kernels", lambda: _DYNAMIC_QUANT_OPS_AVAILABLE),
}


class Doctor(BaseBin):
    """Print the installation report.

    Exits with status 1 when the report carries a problem or when any
    ``--require`` capability is unmet, 0 otherwise.
    """

    @classmethod
    def add_args(cls, parser):
        parser.add_argument(
            "--check-wheels",
            action="store_true",
            help="Check GitHub for a published wheel matching Python, platform, torch and CUDA.",
        )
        parser.add_argument(
            "--require",
            action="append",
            default=[],
            metavar="CAPABILITY",
            choices=tuple(REQUIREMENTS),
            help="Exit non-zero unless this capability is available: "
            + ", ".join(f"{name} ({help})" for name, (help, _) in REQUIREMENTS.items()),
        )

    @classmethod
    def run(cls, args):
        lines, problems = collect_report(check_wheels=args.check_wheels)
        for line in lines:
            print(line)
        print()

        unmet = [
            f"--require {name} ({REQUIREMENTS[name][0]}) is not satisfied"
            for name in (args.require or [])
            if not REQUIREMENTS[name][1]()
        ]
        if not problems and not unmet:
            print("No problems detected.")
            return
        for problem in problems:
            print(f"problem: {problem}")
        for missed in unmet:
            print(f"problem: {missed}")
        raise SystemExit(1)
