"""Diagnose the local Eole installation: variant, kernels, and backends.

``eole doctor`` answers the two questions behind most support reports —
which installation variant is in use, and whether the compiled CUDA kernels
are actually loadable — and prints the exact command that fixes the common
case: a GPU machine running the pure-Python wheel. The report is read-only:
it loads no models and touches no files.

By default the exit code is 1 only when the environment visibly cannot run
the quantized routes, so a CPU installation is a healthy report. Deployment
validation raises the bar explicitly with ``--require``:

    eole doctor --require fla       # all FLA interfaces used by GDN load
    eole doctor --require cuda      # a usable CUDA device is visible
    eole doctor --require marlin    # the compiled Marlin kernels load
    eole doctor --require int8      # the runtime INT8 / W8A8 kernels load
"""

import importlib
import importlib.util
import re
from importlib import metadata

import torch

import eole
from eole.bin.base import BaseBin
from eole.ops import _CPP_OPS_AVAILABLE, _DYNAMIC_QUANT_OPS_AVAILABLE

WHEEL_INDEX = "https://github.com/eole-nlp/eole/releases/download/{version}/wheel-index.html"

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
    """The wheel tag of the installed torch / CUDA combination.

    Derived from the local torch build, so the suggested command always
    targets the wheel compiled for the stack the user actually runs; the
    published combinations are whatever the releases list on their
    ``wheel-index.html`` page.
    """
    cuda = torch.version.cuda
    if not cuda:
        return None
    match = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if not match:
        return None
    return f"cu{cuda.replace('.', '')}torch{match.group(1)}{match.group(2)}"


def fix_line(version, force_reinstall=False):
    """The prebuilt-wheel install command for the release of ``version``."""
    base = version.split("+", 1)[0]
    variant = wheel_variant_tag()
    if variant is None:
        return None
    # GitHub serves release assets as octet-stream, which pip rejects for remote indexes.
    command = (
        "index=$(mktemp --suffix=.html) && "
        f'curl -fsSL {WHEEL_INDEX.format(version=base)} -o "$index" && '
        f'python -m pip install "eole[all]=={base}+{variant}" --find-links "$index"'
    )
    return f"{command} --force-reinstall" if force_reinstall else command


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


def fla_report(cuda_visible):
    from eole.ops.fla_backend import INTERFACES, probe
    from eole.modules.gdn import kernels as gdn

    available = importlib.util.find_spec("fla") is not None
    try:
        version = metadata.version("fla-core")
    except metadata.PackageNotFoundError:
        version = "unknown"
    issues = []
    for name in INTERFACES:
        functions, detail = probe(name)
        if functions is None:
            issues.append(f"{name} ({detail})")
    if not available and version == "unknown":
        status = "missing (pip install fla-core==0.6.0)"
    elif issues:
        status = f"{version} installed but incompatible: " + ", ".join(issues)
    else:
        status = f"{version} interfaces loaded"
    providers = dict(convolution="PyTorch", norm="PyTorch", prefill="PyTorch", decode="PyTorch")
    if cuda_visible:
        if gdn.causal_conv1d_fn is not None:
            providers["convolution"] = "FLA" if gdn.causal_conv1d_fn.__module__ == gdn.__name__ else "causal-conv1d"
        if gdn._fla_rmsnorm_gated:
            providers["norm"] = "FLA"
        if gdn.chunk_gated_delta_rule is not None:
            providers["prefill"] = "FLA"
        if gdn.fused_recurrent_gated_delta_rule is not None:
            providers["decode"] = "FLA"
    device = "CUDA" if cuda_visible else "CPU"
    routes = ", ".join(f"{key}={value}" for key, value in providers.items())
    return [f"fla: {status}", f"GDN ({device}): {routes}"], available and not issues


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
                    "does not load; the reinstall command below restores it, or rebuild "
                    "from source"
                )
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

    lines.extend(fla_report(cuda_visible)[0])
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

    if problems and cuda_visible and version is not None:
        reinstall = "+" in version
        line = fix_line(version, force_reinstall=reinstall)
        if line:
            lines.append("")
            lines.append(
                "Restore the prebuilt kernels for this release with:"
                if reinstall
                else "Prebuilt kernels for this release install with:"
            )
            lines.append(line)
            lines.append(
                "Wheels exist only for the combinations a release lists on its "
                "wheel-index.html page; if none matches this torch build, install "
                "the published torch first or build the extension from source."
            )

    return lines, problems


REQUIREMENTS = {
    "fla": ("FLA convolution, gated norm and delta rule interfaces", lambda: fla_report(torch.cuda.is_available())[1]),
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
        lines, problems = collect_report()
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
