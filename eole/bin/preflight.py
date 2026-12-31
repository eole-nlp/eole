"""Offline checks for predict and serve configurations."""

import os
from pathlib import Path
import re

import torch
from pydantic import ValidationError
from yaml import YAMLError

from eole.config.vad import resolve_silero_checkpoint
from eole.constants import InferenceConstants
from eole.models.hf_resolver import is_hf_model_directory, is_hf_model_id
from eole.ops import _CPP_OPS_AVAILABLE, _DYNAMIC_QUANT_OPS_AVAILABLE
from eole.utils.device import get_device_type

_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}|\$([A-Za-z_][A-Za-z_0-9]*)")


def visible_device_count():
    """Number of CUDA devices CUDA advertises, 0 when unknown.

    Only bounds the rank check: an advertised device is not necessarily an
    openable one, which is what the per-rank open in ``_check_runtime`` is for.
    Kept separate from ``torch.cuda`` so callers and tests can pin the count
    without rewriting the torch module, which leaks into every later CUDA probe
    in the process.
    """
    try:
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except (RuntimeError, AssertionError):
        return 0


def add_check_config_arg(parser):
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Check configuration and local requirements without loading weights or contacting Hugging Face.",
    )


def run_preflight(check, *args):
    try:
        check(*args)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'config'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        raise SystemExit(f"Configuration check failed: {details}") from None
    except YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise SystemExit(f"Configuration check failed: invalid YAML{location}") from None
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise SystemExit(f"Configuration check failed: {error}") from None
    print("Local configuration checks passed. Model loading and kernel execution were not tested.")


def _path_setting(setting, value):
    missing = sorted({a or b for a, b in _ENV_REFERENCE.findall(value) if (a or b) not in os.environ})
    if missing:
        names = ", ".join(missing)
        raise ValueError(f"{setting} uses unset environment variables: {names}. Export them or set {setting} directly.")
    return value


def _check_model_path(value, engine):
    _path_setting("model_path", value)
    if engine == "eole" and is_hf_model_id(value):
        print(f"  model_path: {value} (Hugging Face ID; download and metadata checks deferred)")
        return
    path = Path(value)
    print(f"  model_path: {path.resolve()}")
    if not path.is_dir():
        raise ValueError(f"model_path must point to an existing checkpoint directory: {path.resolve()}")
    if engine == "eole" and is_hf_model_directory(path):
        return
    required = ["config.json", "vocab.json"]
    if engine == "ct2":
        required.append(f"{InferenceConstants.CT2_DIR}/model.bin")
    missing = [name for name in required if not (path / name).is_file()]
    if engine == "eole" and not any(shard.is_file() for shard in path.glob("model.*.safetensors")):
        missing.append("model.*.safetensors")
    if missing:
        raise ValueError(
            f"{path.resolve()} is missing {', '.join(missing)}. Point model_path at a complete checkpoint."
        )


def _check_runtime(config, engine):
    ranks = config.gpu_ranks
    device = get_device_type() if ranks else "cpu"
    dtype = str(config.compute_dtype).removeprefix("torch.")
    devices = f"{device} (gpu_ranks={ranks})" if ranks else device
    print(f"  engine: {engine}")
    print(f"  device: {devices}; compute_dtype: {dtype}")
    if engine == "eole":
        print(f"  self_attn_backend: {config.self_attn_backend} (after local config validation)")
        print(f"  Eole CUDA extension: {'available' if _CPP_OPS_AVAILABLE else 'unavailable'}")
        if config.quant_type == "autoround" and config.quant_layers:
            from eole.modules.quant.autoround_linear import _get_autoround_quant_linear_cls

            try:
                backend, marlin = _get_autoround_quant_linear_cls(
                    "gptq" in config.autoround_packing_format, config.autoround_sym, force_pytorch=device != "cuda"
                )
            except ImportError as error:
                raise ValueError(
                    f"{error}. Install the fallback package or build the optional Marlin CUDA kernels."
                ) from None
            print(f"  AutoRound: {'Marlin' if marlin else backend.__module__}")
        cuda_settings = [
            name for name in ("dense_quantization", "vocabulary_quantization") if getattr(config, name) != "none"
        ]
        if cuda_settings:
            named_settings = ", ".join(cuda_settings)
            extension_ready = (
                _DYNAMIC_QUANT_OPS_AVAILABLE if config.dense_quantization == "w8a8" else _CPP_OPS_AVAILABLE
            )
            if device != "cuda" or not extension_ready or dtype not in {"fp16", "bf16"}:
                raise ValueError(
                    f"{named_settings} requires CUDA, FP16/BF16 and the Eole CUDA extension. "
                    "Select an NVIDIA GPU and rebuild the kernels (see Installation), or disable runtime quantization."
                )
    if ranks and device == "cpu":
        raise ValueError(
            f"gpu_ranks={ranks} requests a GPU, but none is visible. Check the driver and device visibility."
        )
    if device == "cuda":
        # An advertised device is not an openable one: containers can expose a
        # count while the driver refuses the device, and configuration
        # validation deliberately tolerates that. The explicit check has to
        # open what the run will open and say so.
        requested = ranks or [0]
        visible = visible_device_count()
        if any(rank < 0 or rank >= visible for rank in requested):
            raise ValueError(f"gpu_ranks={ranks} is outside the visible CUDA device range ({visible} visible).")
        opened = []
        for rank in requested:
            try:
                capability = torch.cuda.get_device_capability(rank)
            except (RuntimeError, AssertionError) as error:
                raise ValueError(
                    f"gpu_ranks={ranks} requires CUDA device {rank}, but it cannot be opened: {error}. "
                    "Check the driver, the container device permissions and CUDA_VISIBLE_DEVICES."
                ) from None
            opened.append(f"{rank}=sm{capability[0]}{capability[1]}")
        print(f"  CUDA devices opened: {', '.join(opened)}")


def check_predict(build_config, args):
    config = build_config(args)
    if config.engine not in {"eole", "ct2"}:
        raise ValueError("engine must be eole or ct2.")
    for value in config.model_path:
        _check_model_path(value, config.engine)
    if config.alignment:
        from eole.predict.alignment.providers import audio_sample_rate, resolve_alignment_checkpoint

        path = Path(_path_setting("alignment.model_path", config.alignment.model_path))
        print(f"  alignment.model_path: {path.resolve()}")
        resolve_alignment_checkpoint(path, audio_sample_rate(config.model) if config.model else 16000)
    if config.vad_mode != "none":
        value = _path_setting("vad.model_path", config.vad.model_path)
        if is_hf_model_id(value):
            print(f"  vad.model_path: {value} (Hugging Face ID; download and metadata checks deferred)")
        else:
            path = Path(value)
            print(f"  vad.model_path: {path.resolve()}")
            resolve_silero_checkpoint(path)
    for field in ("src", "tgt", "ref", "src_subword_vocab"):
        value = getattr(config, field)
        if value is not None:
            path = Path(_path_setting(field, value))
            print(f"  {field}: {path.resolve()}")
            if not path.is_file():
                raise ValueError(f"{field} is not a file: {path.resolve()}. Set {field} to an existing input file.")
    output = Path(_path_setting("output", config.output))
    print(f"  output: {output.resolve()}")
    if output.is_dir() or not output.parent.is_dir():
        raise ValueError("output must be a file path in an existing directory.")
    _check_runtime(config, config.engine)


def check_serve(config_path):
    from eole.server.model import Server

    server = Server()
    server.start(config_path, load_preloaded=False)
    _path_setting("models_root", os.path.expandvars(server.models_root))
    if server.traffic.marker is not None:
        _path_setting("serving.drain_file", str(server.traffic.marker))
    if not server.models:
        raise ValueError("Define at least one entry under models.")
    for model in server.models.values():
        print(f"Model {model.model_id}:")
        path = os.path.expandvars(model.model_path)
        _check_model_path(path, "eole")
        _check_runtime(model.build_config(path), "eole")
