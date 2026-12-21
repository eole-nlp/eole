"""Describe selected inference implementations without importing optional packages."""

from collections import Counter
from importlib import metadata
import sys

import torch


def _version(distributions, module):
    for distribution in distributions:
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            pass
    loaded = sys.modules.get(module)
    return getattr(loaded, "__version__", "unavailable")


def _kernel_name(fn):
    if fn is None:
        return "PyTorch conv1d"
    from eole.modules.gdn import kernels as gdn  # canonical namespace: dispatchers read kernel globals from here

    name = getattr(fn, "__name__", type(fn).__name__)
    module = getattr(fn, "__module__", "")
    if name.startswith("_torch_"):
        return f"PyTorch ({name})"
    if fn is gdn.fused_recurrent_gated_delta_rule:
        return "FLA fused_recurrent_gated_delta_rule (Triton JIT)"
    if fn in (gdn.causal_conv1d_fn, gdn.causal_conv1d_update):
        if module.startswith("eole."):
            return f"FLA {name} (Triton JIT)"
        return f"causal-conv1d {name} (extension)"
    return f"{module}.{name}" + (" (Triton JIT)" if module.startswith("fla.") else "")


def _selected_gdn_kernel(layer, attr):
    """Resolve built-in dispatchers for the layer's current device; preserve overrides."""
    from eole.modules.gdn import kernels as gdn  # canonical namespace: dispatchers read kernel globals from here

    fn = getattr(layer, attr)
    dispatchers = {
        "_causal_conv1d_fn": (gdn._causal_conv1d_dispatch, gdn.causal_conv1d_fn, None),
        "_causal_conv1d_update": (
            gdn._causal_conv1d_update_dispatch,
            gdn.causal_conv1d_update,
            gdn._torch_causal_conv1d_update,
        ),
        "_chunk_gated_delta_rule": (
            gdn._chunk_gated_delta_rule_dispatch,
            gdn.chunk_gated_delta_rule,
            gdn._torch_chunk_gated_delta_rule,
        ),
        "_recurrent_gated_delta_rule": (
            gdn._recurrent_gated_delta_rule_dispatch,
            gdn.fused_recurrent_gated_delta_rule,
            gdn._torch_recurrent_gated_delta_rule,
        ),
    }
    dispatcher, accelerated, fallback = dispatchers[attr]
    if fn is not dispatcher:
        return fn
    parameter = next(layer.parameters(), None)
    if parameter is not None and parameter.is_cuda and accelerated is not None:
        return accelerated
    return fallback


def _gdn_norm_name(layer):
    norm = getattr(layer, "norm", None)
    name = type(norm).__module__ + "." + type(norm).__name__
    if getattr(norm, "_fla_backend", False):
        parameter = next(layer.parameters(), None)
        name += (
            " (FLA; inference compile adapter)"
            if parameter is not None and parameter.is_cuda
            else " (PyTorch fallback)"
        )
    return name


def inference_backend_summary(model, compile_enabled, compile_mode, speculative=False, num_drafts=0):
    """Return selected paths; graph capture and SDPA dispatch are runtime decisions."""
    from eole.modules.gdn.gated_delta_net import GatedDeltaNet

    decoder = getattr(model, "decoder", None)
    if decoder is None:
        return []
    parameters = next(model.parameters(), None)
    device = str(parameters.device) if parameters is not None else "unknown"
    dtype = str(parameters.dtype) if parameters is not None else "unknown"
    compiled = compile_enabled and (
        hasattr(decoder, "_forward_compile")
        if compile_mode in ("0", "1")
        else any(hasattr(layer, "_forward_compile") for layer in getattr(decoder, "transformer_layers", []))
    )
    looped = getattr(decoder, "uses_layer_loop", False) is True
    extended_graph = getattr(decoder, "extended_decode_cuda_graph", False) is True
    graphs_enabled = (
        getattr(decoder, "_loop_graph_supported", False)
        if looped
        else extended_graph or (compiled and compile_mode in ("0", "2"))
    )
    scope = "decoder" if compile_mode in ("0", "1") else "layers"
    dspark = looped and speculative and bool(getattr(decoder, "_dspark_visits", ()))
    verifier = "compiled" if not looped and compiled and compile_mode in ("0", "1") else "eager"
    if dspark and getattr(decoder, "loop_verifier_graph_supported", False):
        verifier = "CUDA graph (full block)"
    lines = [
        f"Inference runtime: torch={torch.__version__}, CUDA build={torch.version.cuda}, "
        f"device={device}, dtype={dtype}",
        f"Inference compile: enabled={compile_enabled}, mode={compile_mode}, "
        f"{scope} path={'packed' if looped and graphs_enabled else 'compiled' if compiled else 'eager'}, "
        f"CUDA graphs requested={graphs_enabled}; capture not verified",
        f"Inference speculation: enabled={speculative}, drafts={num_drafts if speculative else 0}, "
        f"verifier={verifier if speculative else 'unused'}",
    ]
    if looped:
        expert_prefill = "GPU-grouped packed weights" if decoder.grouped_expert_prefill else "PyTorch dequantization"
        lines.append(f"Inference expert prefill: {expert_prefill}, chunk size={decoder.prefill_chunk_size or 128}")
        native_fp4_layers = sum(getattr(module, "native_fp4", False) is True for module in model.modules())
        if native_fp4_layers:
            lines.append(f"Inference expert arithmetic: native NVFP4 W4A4, physical layers={native_fp4_layers}")
    layers = list(getattr(decoder, "transformer_layers", []))
    flash_layers = [layer for layer in layers if hasattr(getattr(layer, "self_attn", None), "flash_attn_with_kvcache")]
    fp8_layers = [layer for layer in flash_layers if getattr(layer.self_attn, "_fp8_kv_scales", None) is not None]
    if fp8_layers:
        lines.append(
            f"Inference target KV: FP8 E4M3, layers={len(fp8_layers)}, "
            "decode/verify=Triton split-KV, prompt prefill=FlashInfer FA2"
        )
        flash_layers = [layer for layer in flash_layers if layer not in fp8_layers]
    mtp_flash_layers = sum(
        hasattr(getattr(getattr(head, "layer", None), "self_attn", None), "flash_attn_with_kvcache")
        for head in getattr(model, "mtp_heads", [])
    )
    ops = sys.modules.get("eole.ops")
    flash_module = sys.modules.get("flash_attn")
    flash_fn = getattr(flash_module, "flash_attn_with_kvcache", None)
    provider = getattr(flash_fn, "__module__", "unavailable")
    flash_active = bool(flash_layers) and parameters is not None and parameters.is_cuda
    mtp_flash_selected = mtp_flash_layers if speculative and parameters is not None and parameters.is_cuda else 0
    lines.append(
        f"Inference attention: FlashAttention KV-cache selected={flash_active}, layers={len(flash_layers)}, "
        f"MTP layers selected={mtp_flash_selected}, "
        f"flash-attn={_version(('flash-attn', 'flash-attn-4'), 'flash_attn')}, provider={provider}; "
        "other attention calls use PyTorch SDPA/manual attention (SDPA kernel chosen at runtime)"
    )
    gdn_layers = [module for module in decoder.modules() if isinstance(module, GatedDeltaNet)]
    lines.append(
        f"Inference extensions: eole CUDA/C++ available={getattr(ops, '_CPP_OPS_AVAILABLE', False)}, "
        f"fla-core={_version(('fla-core', 'flash-linear-attention'), 'fla')}, "
        f"causal-conv1d={_version(('causal-conv1d',), 'causal_conv1d')}, "
        f"triton={_version(('triton',), 'triton')}"
    )
    for attr, phase in (
        ("_causal_conv1d_fn", "conv prefill"),
        ("_causal_conv1d_update", "conv decode"),
        ("_chunk_gated_delta_rule", "GDN prefill"),
        ("_recurrent_gated_delta_rule", "GDN decode"),
    ):
        if gdn_layers:
            selected = Counter(_kernel_name(_selected_gdn_kernel(layer, attr)) for layer in gdn_layers)
            lines.append(
                f"Inference {phase}: " + ", ".join(f"{name} [layers={count}]" for name, count in selected.items())
            )
    if gdn_layers:
        norms = Counter(_gdn_norm_name(layer) for layer in gdn_layers)
        lines.append(
            "Inference GDN norm/gate: " + ", ".join(f"{name} [layers={count}]" for name, count in norms.items())
        )
    if gdn_layers and speculative:
        stencil = "compiled PyTorch stencil + SiLU" if verifier == "compiled" else "PyTorch grouped conv1d + SiLU"
        if parameters is not None and parameters.is_cuda:
            stencil = "batched conv decode with private histories"
        lines.append(f"Inference conv verify: {stencil}")
        lines.append(
            "Inference GDN verify/replay: round low-precision state per token (fused for supported BF16 heads)"
        )
    if dspark:
        requested = compiled and compile_mode in ("0", "2")
        lines.append(
            f"Inference DSpark: full drafter CUDA graph requested={requested}, "
            "target cache committed through the accepted prefix"
        )
    elif speculative:
        mtp_recurrent = "compiled layers" if compiled and compile_mode in ("2", "3") else "eager"
        lines.append(
            f"Inference MTP: context refresh=eager, recurrent head={mtp_recurrent}, vocabulary projection=eager"
        )
    quantized = Counter(
        type(module).__name__
        for module in model.modules()
        if type(module).__name__.endswith("Linear") and type(module).__name__ not in ("Linear", "SoftcappedLinear")
    )
    if quantized:
        lines.append(
            "Inference quantized projections: " + ", ".join(f"{name}={count}" for name, count in quantized.items())
        )
    return lines
