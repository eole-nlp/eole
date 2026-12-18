"""The CUDA probe used by config validation must never raise.

Configuration is validated on machines that cannot open a device: CPU-only
wheels, containers with a driver but no device, a laptop running
``--check-config``. Torch raises ``RuntimeError`` from ``get_device_capability``
in those cases, so the probe has to answer "no CUDA" instead of failing
validation with an error that names nothing the user configured.
"""

import pytest
import torch

from eole.config import common
from eole.config.training import TrainingConfig


def _refuse_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    def refuse(*args, **kwargs):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(torch.cuda, "get_device_capability", refuse)


def test_capability_is_none_when_torch_reports_a_device_it_cannot_open(monkeypatch):
    _refuse_device(monkeypatch)
    assert common.cuda_capability() is None


def test_capability_is_none_without_a_visible_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert common.cuda_capability() is None


def test_capability_is_none_on_a_cpu_only_build(monkeypatch):
    monkeypatch.setattr(common.torch, "version", type("V", (), {"cuda": None})())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert common.cuda_capability() is None


def test_config_falls_back_instead_of_failing_on_an_unopenable_device(monkeypatch):
    _refuse_device(monkeypatch)
    monkeypatch.setattr(common, "flash_attn_available", lambda: True)

    config = TrainingConfig(self_attn_backend="flash", compute_dtype="bfloat16")

    assert config.self_attn_backend == "pytorch"


@pytest.mark.parametrize(
    "capability, flash_attn, expected",
    [
        ((9, 0), True, "flash"),
        ((8, 0), True, "flash"),
        ((7, 5), True, "pytorch"),
        ((9, 0), False, "pytorch"),
    ],
)
def test_config_keeps_flash_only_when_the_device_and_library_allow_it(monkeypatch, capability, flash_attn, expected):
    monkeypatch.setattr(common, "cuda_capability", lambda: capability)
    monkeypatch.setattr(common, "flash_attn_available", lambda: flash_attn)

    config = TrainingConfig(self_attn_backend="flash", compute_dtype="bfloat16")

    assert config.self_attn_backend == expected
