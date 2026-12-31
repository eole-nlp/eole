"""Device selection, backend configuration and autocast."""

from contextlib import nullcontext

import torch


def use_gpu(config):
    """
    Creates a boolean if gpu used
    """
    return hasattr(config, "gpu_ranks") and len(config.gpu_ranks) > 0


def clear_gpu_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
        if hasattr(torch.mps, "clear_graph_cache"):
            torch.mps.clear_graph_cache()


def get_device_type():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def get_device(device_id=None):
    if device_id == -1:
        return torch.device("cpu")

    device = "cpu"
    if torch.cuda.is_available():
        device = f"cuda:{device_id}" if device_id is not None else "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"

    return torch.device(device)


def configure_cuda_backends():
    """Configure CUDA backend optimizations."""
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def get_autocast(enabled=True, device_type="auto", dtype=None):
    if not enabled:
        return nullcontext()

    if device_type == "auto":
        device_type = get_device_type()

    if device_type == "cuda":
        return torch.amp.autocast("cuda", dtype=dtype or torch.float16)
    elif device_type == "mps":
        return torch.amp.autocast(device_type="mps")
    else:
        return torch.cpu.amp.autocast()
