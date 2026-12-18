"""Optional oneDNN FP32 linear projections for eager CPU inference."""

import ctypes
import os
from ctypes.util import find_library
from functools import cache
from types import MethodType

import torch
from torch import nn


def _supported(t):
    return (
        t.device.type == "cpu"
        and t.dtype == torch.float32
        and t.layout == torch.strided
        and not t.is_nested
        and not t.is_neg()
    )


@cache
def load_sgemm(library=None):
    """Use oneDNN's row-major FP32 GEMM for X @ W.T, without repacking W."""
    path = library or os.environ.get("EOLE_ONEDNN_LIBRARY") or find_library("dnnl")
    try:
        if not path:
            raise OSError("libdnnl was not found")
        fn = ctypes.CDLL(str(path)).dnnl_sgemm
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            "cpu_backend=onednn requires the oneDNN shared library with dnnl_sgemm. "
            "Install libdnnl or set EOLE_ONEDNN_LIBRARY to its absolute path."
        ) from exc
    dim, scalar, ptr = ctypes.c_int64, ctypes.c_float, ctypes.c_void_p
    fn.argtypes = [ctypes.c_char, ctypes.c_char, dim, dim, dim, scalar, ptr, dim, ptr, dim, scalar, ptr, dim]
    fn.restype = ctypes.c_int

    def project(x, weight):
        if any(not _supported(t) or not t.is_contiguous() for t in (x, weight)):
            raise ValueError("Expected contiguous CPU FP32 inputs")
        m, k = x.shape
        n, width = weight.shape
        if width != k or min(m, n, k) < 1:
            raise ValueError("Incompatible projection dimensions")
        out = x.new_empty(m, n)
        status = fn(b"N", b"T", m, n, k, 1, x.data_ptr(), k, weight.data_ptr(), k, 0, out.data_ptr(), n)
        if status:
            raise RuntimeError(f"oneDNN SGEMM failed with status {status}")
        return out

    return project


def _linear_forward(self, x):
    # The raw SGEMM call cannot participate in autograd or autocast. Always
    # read current parameters so tied embeddings and state_dict loads work.
    weight = self.weight
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled("cpu")
        or not _supported(x)
        or not _supported(weight)
        or not weight.is_contiguous()
        or x.ndim == 0
        or not x.numel()
        or not weight.numel()
        or x.shape[-1] != weight.shape[1]
    ):
        return nn.functional.linear(x, weight, self.bias)

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    out = load_sgemm()(rows, weight)
    if self.bias is not None:
        out.add_(self.bias)
    return out.view(*x.shape[:-1], weight.shape[0])


def prepare_onednn(model):
    """Keep the original parameters, hooks and custom Linear subclasses intact."""
    load_sgemm()
    count = 0
    for layer in model.modules():
        if (
            type(layer) is nn.Linear
            and "forward" not in vars(layer)
            and _supported(layer.weight)
            and layer.weight.is_contiguous()
        ):
            layer.forward = MethodType(_linear_forward, layer)
            count += 1
    return count
