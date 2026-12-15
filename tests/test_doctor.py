"""Exercise the doctor report without requiring a GPU or an installed wheel."""

import pytest

import torch

from eole.bin.run import doctor


def _cpu(monkeypatch, version="0.7.1"):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(doctor, "_CPP_OPS_AVAILABLE", False)
    monkeypatch.setattr(doctor, "_DYNAMIC_QUANT_OPS_AVAILABLE", False)
    monkeypatch.setattr(doctor, "_ops_file", lambda: None)
    monkeypatch.setattr(doctor, "installed_version", lambda: version)


def _gpu(monkeypatch, capability=(9, 0), name="H100", version="0.7.1", ops_file=None):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    monkeypatch.setattr(doctor, "installed_version", lambda: version)
    monkeypatch.setattr(doctor, "_ops_file", lambda: ops_file)
    monkeypatch.setattr(doctor, "_CPP_OPS_AVAILABLE", ops_file is not None)
    monkeypatch.setattr(doctor, "_DYNAMIC_QUANT_OPS_AVAILABLE", ops_file is not None)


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
    assert doctor.fix_line("0.7.1") in text
    assert "will not run" in "\n".join(problems)


def test_gpu_with_a_broken_variant_wheel_asks_for_a_reinstall(monkeypatch):
    _gpu(monkeypatch, version="0.7.1+cu132torch215", ops_file=None)
    lines, problems = doctor.collect_report()
    assert problems
    assert "does not load" in "\n".join(problems)
    assert not any("wheel-index.html" in line for line in lines), "the fix line is for pure installs"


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


def test_optional_backends_report_their_install_hints(monkeypatch):
    _cpu(monkeypatch)
    lines, _ = doctor.collect_report()
    text = "\n".join(lines)
    assert "missing (pip install" in text
    for module, hint in doctor._optional_backends():
        assert module in text


def test_fix_line_matches_the_documented_install():
    assert doctor.fix_line("0.7.1") == (
        'python -m pip install "eole[all]==0.7.1+cu132torch215" '
        "--find-links https://github.com/eole-nlp/eole/releases/download/0.7.1/wheel-index.html"
    )


def test_doctor_command_exit_codes(monkeypatch, capsys):
    _gpu(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        doctor.Doctor.run(None)
    assert excinfo.value.code == 1
    assert "problem:" in capsys.readouterr().out

    _gpu(monkeypatch, capability=(12, 0), name="RTX 5090", version="0.7.1+cu132torch215", ops_file="/x/eole/_ops.so")
    doctor.Doctor.run(None)
    assert "No problems detected." in capsys.readouterr().out
