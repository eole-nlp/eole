"""Device selection shared by single-host Python workflows."""

from collections.abc import Sequence
import os
from pathlib import Path

import torch

from eole.models.hf_resolver import is_hf_model_id, resolve_preconverted_eole_hf_repo


def local_gpu_ranks(devices: Sequence[int]) -> list[int]:
    """Map visible devices to Eole's consecutive local worker indices."""
    if isinstance(devices, (str, bytes)):
        raise TypeError("devices must be a sequence of CUDA indices or [] for CPU")
    ranks = list(devices)
    if any(type(rank) is not int for rank in ranks) or ranks != list(range(len(ranks))):
        raise ValueError("Use visible devices [0, 1, ...] or [] for CPU. Set CUDA_VISIBLE_DEVICES before launch.")
    return ranks


def _checkpoint(model, revision):
    path = os.path.expanduser(os.fspath(model))
    if not path.strip():
        raise ValueError("model must be a nonempty checkpoint path or repository ID")
    if is_hf_model_id(path):
        resolved = resolve_preconverted_eole_hf_repo(path, revision=revision)
        if not resolved:
            raise ValueError(f"Cannot resolve {path} as a converted Eole checkpoint")
        path = resolved
    elif revision:
        raise ValueError("revision requires a Hugging Face repository ID")
    if not (Path(path) / "config.json").is_file() or not (Path(path) / "vocab.json").is_file():
        raise ValueError(f"Expected a converted Eole checkpoint at {path}")
    return str(path)


def inference_ranks(device, devices, parallel_mode="data_parallel", master_port=10000, quality_device=None):
    if device is not None and devices is not None:
        raise ValueError("Specify either device or devices")
    if device not in (None, "cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if parallel_mode not in ("data_parallel", "tensor_parallel"):
        raise ValueError("parallel_mode must be data_parallel or tensor_parallel")
    if type(master_port) is not int or not 1 <= master_port <= 65535:
        raise ValueError("master_port must be between 1 and 65535")
    ranks = local_gpu_ranks(devices) if devices is not None else ([0] if device == "cuda" else [])
    if parallel_mode == "tensor_parallel" and len(ranks) < 2:
        raise ValueError("tensor_parallel requires at least two visible GPUs")
    required = max(len(ranks), int(quality_device == "cuda"))
    if required and torch.cuda.device_count() < required:
        raise ValueError(f"Inference requires {required} visible CUDA device(s)")
    if len(ranks) > 1 and (not torch.distributed.is_available() or not torch.distributed.is_nccl_available()):
        raise ValueError("Multi-GPU inference requires PyTorch with NCCL")
    return ranks


class InferencePipeline:
    """One reusable engine. Calls on a pipeline must not overlap."""

    def _active(self):
        if self._engine is None:
            raise RuntimeError(f"{type(self).__name__} is closed")
        return self._engine

    def __enter__(self):
        if self._engine is None:
            raise RuntimeError("Pipeline is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._engine is not None:
            engine, self._engine = self._engine, None
            engine.terminate(release_weights=True)


def inference_config(
    model, revision, device, devices, parallel_mode, master_port, batch_size, compute_dtype, **options
):
    from eole.config.run import PredictConfig

    ranks = inference_ranks(device, devices, parallel_mode, master_port)
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return PredictConfig(
        model_path=_checkpoint(model, revision),
        src="in-memory",
        gpu_ranks=ranks,
        world_size=max(1, len(ranks)),
        parallel_mode=parallel_mode,
        master_ip="127.0.0.1",
        master_port=master_port,
        batch_size=batch_size,
        batch_type="sents",
        compute_dtype=compute_dtype or ("bf16" if ranks else "fp32"),
        n_best=1,
        max_length_ratio=0,
        min_length=0,
        top_p=0.0,
        **options,
    )
