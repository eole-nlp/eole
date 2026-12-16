"""OneDNN is optional. Exercise dispatch even on machines without libdnnl."""

from ctypes.util import find_library
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from eole.config.run import PredictConfig
from eole.modules import onednn
from eole.predict.inference import prepare_inference_projections


@pytest.fixture
def gemm(monkeypatch):
    op = Mock(side_effect=lambda rows, weight: rows @ weight.T)
    monkeypatch.setattr(onednn, "load_sgemm", lambda: op)
    return op


def config(**kwargs):
    return PredictConfig(model_path="test/unused", src="unused", **kwargs)


def test_native_default_and_opt_in(gemm, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).eval()
    loader = Mock(return_value=gemm)
    monkeypatch.setattr(onednn, "load_sgemm", loader)
    prepare_inference_projections(model, config())
    loader.assert_not_called()
    x = torch.randn(2, 4)
    reference = model(x)
    prepare_inference_projections(model, config(cpu_backend="onednn", compute_dtype="fp32"))
    with torch.inference_mode():
        torch.testing.assert_close(model(x), reference)
    assert gemm.call_count == 2


@pytest.mark.parametrize("kwargs", [{"gpu_ranks": [0]}, {"engine": "ct2"}, {"compute_dtype": "bf16"}])
def test_incompatible_config(kwargs):
    with pytest.raises(ValueError, match="cpu_backend=onednn"):
        config(cpu_backend="onednn", **kwargs)


def test_missing_library(monkeypatch, tmp_path):
    onednn.load_sgemm.cache_clear()
    monkeypatch.setenv("EOLE_ONEDNN_LIBRARY", str(tmp_path / "missing.so"))
    with pytest.raises(RuntimeError, match="EOLE_ONEDNN_LIBRARY"):
        onednn.prepare_onednn(nn.Linear(4, 2))


def test_tied_weight_and_fallbacks(gemm):
    head = nn.Linear(5, 12, bias=False)
    embedding = nn.Embedding(12, 5)
    head.weight = embedding.weight
    assert onednn.prepare_onednn(head) == 1
    assert onednn.prepare_onednn(head) == 0
    assert head.weight is embedding.weight
    assert list(head.state_dict()) == ["weight"]
    x = torch.randn(2, 5, 3).transpose(1, 2)
    head(x).sum().backward()
    assert embedding.weight.grad is not None
    with torch.no_grad():
        assert head(torch.empty(0, 5)).shape == (0, 12)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert head(x).dtype == torch.bfloat16
        gemm.assert_not_called()
        head.load_state_dict({"weight": torch.randn_like(head.weight)})
        torch.testing.assert_close(head(x), x @ embedding.weight.T)
        gemm.assert_called_once()
        torch.testing.assert_close(head.double()(x.double()), x.double() @ head.weight.T)
        gemm.assert_called_once()


def test_preserve_specialized_layers(gemm):
    class Specialized(nn.Linear):
        pass

    custom = nn.Linear(5, 5)
    custom.forward = lambda x: x
    model = nn.ModuleList([Specialized(5, 5), custom, nn.Linear(5, 5).half()])
    assert onednn.prepare_onednn(model) == 0


@pytest.mark.parametrize("bias", [True, False])
def test_system_sgemm(bias):
    if not find_library("dnnl"):
        pytest.skip("System oneDNN is optional")
    layer = nn.Linear(32, 19, bias=bias).eval()
    assert onednn.prepare_onednn(layer) == 1
    with torch.no_grad():
        for x in (torch.randn(32), torch.randn(7, 32), torch.randn(3, 32, 4).transpose(1, 2)):
            torch.testing.assert_close(layer(x), nn.functional.linear(x, layer.weight, layer.bias))
    with pytest.raises(ValueError, match="dimensions"):
        onednn.load_sgemm()(torch.randn(1, 31), layer.weight)
