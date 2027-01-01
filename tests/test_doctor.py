"""Exercise the doctor report without requiring a GPU or an installed wheel."""

import httpx
import pytest
import torch

from eole.bin.run import doctor


class _OpsStub:
    gptq_marlin_gemm = object()
    gptq_marlin_repack = object()


def _cpu(monkeypatch, version="0.7.1"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(doctor, "_CPP_OPS_AVAILABLE", False)
    monkeypatch.setattr(doctor, "_DYNAMIC_QUANT_OPS_AVAILABLE", False)
    monkeypatch.setattr(doctor, "_ops_file", lambda: None)
    monkeypatch.setattr(doctor, "_marlin_kernel_module", lambda: None)
    monkeypatch.setattr(doctor, "installed_version", lambda: version)
    monkeypatch.setattr(doctor, "_optional_backends", lambda: ())


def _gpu(monkeypatch, capability=(9, 0), name="H100", version="0.7.1", ops_file=None, marlin=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    monkeypatch.setattr(doctor, "installed_version", lambda: version)
    monkeypatch.setattr(doctor, "_ops_file", lambda: ops_file)
    monkeypatch.setattr(doctor, "_CPP_OPS_AVAILABLE", ops_file is not None)
    monkeypatch.setattr(doctor, "_DYNAMIC_QUANT_OPS_AVAILABLE", ops_file is not None)
    monkeypatch.setattr(
        doctor,
        "_marlin_kernel_module",
        lambda: _OpsStub() if (ops_file and marlin) else (object() if ops_file else None),
    )
    monkeypatch.setattr(doctor, "_optional_backends", lambda: ())
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch, "__version__", "2.15.0+cu132")


def test_cpu_without_kernels_is_not_a_problem(monkeypatch):
    _cpu(monkeypatch)
    lines, problems = doctor.collect_report()
    assert not problems
    assert "Eole CUDA extension: not installed" in lines
    assert "CUDA: not available (CPU-only torch build, no driver, or no visible device)" in lines


def test_gpu_without_kernels_names_the_fix(monkeypatch):
    _gpu(monkeypatch)
    lines, problems = doctor.collect_report()
    assert problems, "a visible GPU without the kernels must be reported"
    text = "\n".join(lines)
    assert "device 0: H100 (sm_90)" in text
    assert "eole doctor --check-wheels" in text
    assert "will not run" in "\n".join(problems)


def test_default_does_not_query_github_or_guess_wheel(monkeypatch):
    _gpu(monkeypatch)
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: pytest.fail("unexpected network call"))
    lines, _ = doctor.collect_report()
    text = "\n".join(lines)
    assert "releases/download" not in text
    assert "build the extension from source" in text


def test_marlin_requirement_checks_the_kernel_symbols(monkeypatch, capsys):
    # An extension whose build predates the Marlin kernels must fail --require
    # marlin even though the file imports and CUDA is available.
    _gpu(monkeypatch, ops_file="/x/eole/_ops.so", marlin=False)
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, require=["marlin"])
    assert excinfo.value.code == 1
    assert "--require marlin (the compiled Marlin kernels) is not satisfied" in capsys.readouterr().out

    _gpu(monkeypatch, ops_file="/x/eole/_ops.so", marlin=True)
    _run(monkeypatch, require=["marlin"])
    assert "No problems detected." in capsys.readouterr().out


def test_backend_with_a_missing_dependency_is_broken_not_missing(monkeypatch):
    _cpu(monkeypatch)
    monkeypatch.setattr(doctor, "_optional_backends", lambda: (("torch", "torch"),))

    def raise_transitive(name):
        raise ModuleNotFoundError(f"No module named 'leftpad' (needed by {name})")

    monkeypatch.setattr(doctor.importlib, "import_module", raise_transitive)
    lines, _ = doctor.collect_report()
    assert "torch: installed but fails to load (No module named 'leftpad' (needed by torch))" in lines
    assert not any(line.startswith("torch: missing") for line in lines)


def test_gpu_with_a_broken_variant_wheel_prints_the_reinstall(monkeypatch):
    _gpu(monkeypatch, version="0.7.1+cu132torch215", ops_file=None)
    lines, problems = doctor.collect_report()
    assert problems
    assert "does not load" in "\n".join(problems)
    text = "\n".join(lines)
    assert "--check-wheels" in text


def test_source_checkout_without_kernels_points_at_the_build(monkeypatch):
    _gpu(monkeypatch, version=None, ops_file=None)
    lines, problems = doctor.collect_report()
    assert problems
    assert "build_ext --inplace" in "\n".join(problems)
    assert "installed: not pip-installed (running from a source checkout)" in lines


def test_clean_gpu_environment_reports_no_problems(monkeypatch):
    _gpu(monkeypatch, capability=(12, 0), name="RTX 5090", version="0.7.1+cu132torch215", ops_file="/x/eole/_ops.so")
    lines, problems = doctor.collect_report()
    assert not problems
    text = "\n".join(lines)
    assert "device 0: RTX 5090 (sm_120)" in text
    assert "/x/eole/_ops.so" in text
    assert "dynamic quantization kernels (runtime INT8, W8A8): loaded" in text


def test_optional_backends_report_load_failures(monkeypatch):
    _cpu(monkeypatch)
    monkeypatch.setattr(
        doctor,
        "_optional_backends",
        lambda: (("torch", "torch"), ("definitely_not_installed", "pkg")),
    )
    lines, _ = doctor.collect_report()
    text = "\n".join(lines)
    assert "torch: loads" in text
    assert "definitely_not_installed: missing (pip install pkg)" in text


@pytest.mark.parametrize("torch_minor", [15, 16])
def test_check_wheels_matches_uploaded_asset(monkeypatch, torch_minor):
    _gpu(monkeypatch)
    monkeypatch.setattr(torch, "__version__", f"2.{torch_minor}.0+cu132")
    tag = "cp312-cp312-linux_x86_64"
    monkeypatch.setattr(doctor, "sys_tags", lambda: [tag])
    version = f"0.7.5+cu132torch2{torch_minor}"
    filename = f"eole-{version}-{tag}.whl"
    assets = [{"name": filename, "state": "uploaded"}]

    def get(url, timeout):
        assert url == doctor.RELEASE_API + "0.7.5" and timeout > 0
        return httpx.Response(200, request=httpx.Request("GET", url), json={"assets": assets})

    monkeypatch.setattr(httpx, "get", get)
    assert filename.replace("+", "%2B") in doctor.wheel_advice("0.7.5")
    assets[0]["digest"] = "sha256:" + "f" * 64
    command = doctor.wheel_advice(version)
    assert "--force-reinstall --no-deps" in command
    assert "#sha256=" + "f" * 64 in command
    for wrong in ("torch299", "cp311", "aarch64", "cu131", "0.7.4"):
        prefix = {"cp311": "cp312", "aarch64": "x86_64", "cu131": "cu132", "0.7.4": "0.7.5"}.get(
            wrong, f"torch2{torch_minor}"
        )
        assets[0]["name"] = filename.replace(prefix, wrong)
        assert "No compatible" in doctor.wheel_advice("0.7.5")
    assets[0].update(name=filename, state="starter")
    assert "No compatible" in doctor.wheel_advice("0.7.5")


def test_check_wheels_unavailable(monkeypatch):
    _gpu(monkeypatch)

    def offline(*args, **kwargs):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(httpx, "get", offline)
    lines, problems = doctor.collect_report(check_wheels=True)
    assert problems and "Could not verify" in "\n".join(lines)
    monkeypatch.setattr(torch.version, "cuda", None)
    assert "Cannot identify" in doctor.wheel_advice("0.7.5")


def _run(monkeypatch, require):
    class Args:
        pass

    args = Args()
    args.check_wheels = False
    args.require = require
    doctor.Doctor.run(args)


def test_doctor_command_exit_codes(monkeypatch, capsys):
    _gpu(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, require=None)
    assert excinfo.value.code == 1
    assert "problem:" in capsys.readouterr().out

    _gpu(monkeypatch, capability=(12, 0), name="RTX 5090", version="0.7.1+cu132torch215", ops_file="/x/eole/_ops.so")
    _run(monkeypatch, require=[])
    assert "No problems detected." in capsys.readouterr().out


def test_require_flags_gate_on_the_requested_capabilities(monkeypatch, capsys):
    _cpu(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, require=["cuda"])
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "--require cuda (a visible, usable CUDA device) is not satisfied" in out

    # A CPU environment stays healthy without explicit requirements.
    _run(monkeypatch, require=[])
    assert "No problems detected." in capsys.readouterr().out

    _gpu(monkeypatch, ops_file="/x/eole/_ops.so")
    monkeypatch.setattr(doctor, "_DYNAMIC_QUANT_OPS_AVAILABLE", False)
    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, require=["cuda", "marlin", "int8"])
    assert excinfo.value.code == 1
    problems = [line for line in capsys.readouterr().out.splitlines() if line.startswith("problem:")]
    assert problems == ["problem: --require int8 (the runtime INT8 / W8A8 kernels) is not satisfied"]
