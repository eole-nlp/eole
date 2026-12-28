"""Prepare inference projections and report selected backends without running kernels."""

from collections import Counter
from importlib import metadata
import sys
from types import MethodType

import torch


def _decode_gemv_forward(module, x):
    if torch.is_grad_enabled():
        return torch.nn.Linear.forward(module, x)
    from eole.triton.bf16_gemv import linear

    return linear(x, module.weight, module.bias)


def _fuse_residual_and_router(model, config):
    """Fuse the gated-residual injections and the MoE router/shared gate."""
    if not isinstance(model, torch.nn.Module):
        return
    from eole.modules.gated_residual import GatedResidual
    from eole.modules.moe.moe import MoE

    fuse_residual = getattr(config, "fuse_gated_residual", True)
    for module in model.modules():
        if getattr(module, "checkpoint_weight_layout", None) == "compressed_float":
            module.post_init()
        if isinstance(module, GatedResidual):
            if fuse_residual:
                module.fused_decode = True
            module.fuse_inject()
        elif isinstance(module, MoE):
            module._fuse_router_shared_gate()


def _map_ngram_tables(model, config, extended_graph):
    """Pin the ngram tables in host memory so a decode step only gathers rows."""
    if not (extended_graph and getattr(config, "mapped_ngram_host_memory", False) and torch.version.cuda):
        return
    from eole.modules.ngram_embedding import NgramEmbedding
    from eole.utils.logging import logger

    for module in model.decoder.modules():
        if isinstance(module, NgramEmbedding) and module.table_scale.is_cuda:
            try:
                mapped_bytes = module.prepare_mapped_lookup(module.table_scale.device)
                logger.info("Mapped %.2f GiB of pinned host n-gram weights for decode", mapped_bytes / 2**30)
            except (RuntimeError, ValueError) as exc:
                logger.warning("Mapped n-gram host lookup unavailable, using staged rows: %s", exc)


def _prepare_shared_expert_gemv(module):
    """Concatenate a bf16 shared expert into one bank for single-row decode."""
    shared = module.shared_experts
    if (
        shared is not None
        and getattr(shared, "up_proj", None) is not None
        and type(shared.gate_up_proj) is torch.nn.Linear
        and type(shared.up_proj) is torch.nn.Linear
        and type(shared.down_proj) is torch.nn.Linear
        and shared.gate_up_proj.bias is None
        and shared.up_proj.bias is None
        and shared.down_proj.bias is None
        and shared.gate_up_proj.weight.is_cuda
        and shared.gate_up_proj.weight.dtype == torch.bfloat16
    ):
        with torch.no_grad():
            module._shared_gemv = (
                torch.cat([shared.gate_up_proj.weight, shared.up_proj.weight], dim=0).contiguous(),
                shared.down_proj.weight.contiguous(),
            )


def _prepare_weight_only_experts(model, config, extended_graph):
    """Keep the packed NVFP4 experts resident so decode never dequantises them."""
    backend = getattr(config, "nvfp4_expert_backend", "auto")
    if backend != "weight_only" and not (backend == "auto" and extended_graph):
        return
    from eole.modules.moe.moe import MoE
    from eole.modules.moe.nvfp4_weight_only import NVFP4WeightOnlyExperts
    from eole.utils.logging import logger

    count = 0
    for module in model.modules():
        if not (
            isinstance(module, MoE)
            and module.activation_function == "silu"
            and NVFP4WeightOnlyExperts.supports(module.experts)
        ):
            continue
        native_prefill = getattr(config, "nvfp4_prefill_arithmetic", "w4a16") == "w4a4"
        if native_prefill:
            from eole.ops import _CPP_OPS_AVAILABLE

            device = module.experts[0].gate_up_proj.qweight.device
            if (
                torch.version.cuda is None
                or torch.cuda.get_device_capability(device)[0] != 12
                or not _CPP_OPS_AVAILABLE
            ):
                raise ValueError("Grouped W4A4 prefill requires NVIDIA Blackwell and the Eole CUDA extension")
        module._weight_only_experts = NVFP4WeightOnlyExperts(
            module.experts,
            prefill_max_tokens=getattr(config, "nvfp4_prefill_max_tokens", 0),
            prefill_w4a4=native_prefill,
        )
        _prepare_shared_expert_gemv(module)
        count += 1
    if backend == "weight_only" and not count:
        raise ValueError("Weight-only expert decoding requires resident NVFP4 SiLU experts")
    logger.info("Grouped NVFP4 weight-only decode: %d layers", count)


def _check_dense_quantization(config):
    """Validate the dense quantisation request and return the setting."""
    dense_quantization = getattr(config, "dense_quantization", "none")
    if dense_quantization != "none" and getattr(config, "parallel_gpu", 1) > 1:
        raise ValueError("Runtime dense quantization currently requires single-GPU inference")
    if dense_quantization == "w8a8":
        from eole.ops import _DYNAMIC_QUANT_OPS_AVAILABLE

        if not _DYNAMIC_QUANT_OPS_AVAILABLE:
            raise ValueError("W8A8 decoder quantization requires rebuilt Eole CUDA kernels")
    return dense_quantization


def _quantize_vocabulary(model, config):
    """Replace the output head with its quantised form when asked."""
    vocabulary_quantization = getattr(config, "vocabulary_quantization", "none")
    if vocabulary_quantization == "none":
        return
    from eole.modules.quant.vocabulary_quantization import quantize_vocabulary_head

    if getattr(config, "parallel_gpu", 1) > 1:
        raise ValueError("Runtime vocabulary quantization currently requires single-GPU inference")
    model.generator = quantize_vocabulary_head(
        model.generator,
        int(vocabulary_quantization[3:]),
        config.vocabulary_quantization_group_size,
    )


def _fuse_layer_projections(model, config, extended_graph, dense_quantization):
    """Fuse the KVQ/gate projections layer by layer.

    Returns the number of decoder layers that dense quantisation replaced.
    """
    from eole.config.inference import resolve_auto_flag
    from eole.modules.quant.autoround_linear import finalize_deferred_autoround_linear

    fuse_kvq = resolve_auto_flag(getattr(config, "fuse_kvq", None), auto=extended_graph)
    fuse_gate = resolve_auto_flag(getattr(config, "fuse_gate", None), auto=extended_graph)
    single_row = getattr(config, "batch_size", 1) == 1 and getattr(config, "beam_size", 1) == 1
    dense_count = 0

    decoder = getattr(model, "decoder", None)
    if decoder is not None and hasattr(decoder, "transformer_layers"):
        for layer in decoder.transformer_layers:
            if dense_quantization != "none":
                from eole.modules.quant.dense_quantization import quantize_decoder_layer

                dense_count += quantize_decoder_layer(layer)
            linear_attn = getattr(layer, "linear_attn", None)
            if linear_attn is not None and getattr(config, "parallel_gpu", 1) == 1 and single_row:
                linear_attn.prepare_ab_projections()
            if linear_attn is not None and fuse_kvq:
                linear_attn._fuse_QKVZ()
            self_attn = getattr(layer, "self_attn", None)
            if fuse_kvq and self_attn is not None:
                self_attn._fuse_KVQ()
            mlp = getattr(layer, "mlp", None)
            mlp = getattr(mlp, "shared_experts", mlp)
            if fuse_gate and getattr(mlp, "up_proj", None) is not None:
                mlp._fuse_gate()
            # Repack and release temporary fused layouts before the next layer.
            if finalize_deferred_autoround_linear(layer, w8a8=dense_quantization == "w8a8"):
                # Return unused allocator blocks from concatenation/repacking.
                # This is setup only, never part of decoding.
                torch.cuda.empty_cache()

    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "transformer_layers"):
        for layer in encoder.transformer_layers:
            self_attn = getattr(layer, "self_attn", None)
            if fuse_kvq and self_attn is not None:
                self_attn._fuse_KVQ()
            mlp = getattr(layer, "mlp", None)
            mlp = getattr(mlp, "shared_experts", mlp)
            if fuse_gate and getattr(mlp, "up_proj", None) is not None:
                mlp._fuse_gate()
            # Repack and release temporary fused layouts before the next layer.
            if finalize_deferred_autoround_linear(layer):
                # Return unused allocator blocks from concatenation/repacking.
                # This is setup only, never part of decoding.
                torch.cuda.empty_cache()
    return dense_count


def _prepare_decode_gemv(model, config, extended_graph):
    """Route the remaining bf16 linears through the single-row GEMV kernel."""
    from eole.config.inference import resolve_auto_flag
    from eole.modules.quant.autoround_linear import finalize_deferred_autoround_linear
    from eole.utils.logging import logger

    if not isinstance(model, torch.nn.Module):
        return
    finalize_deferred_autoround_linear(model)
    if not resolve_auto_flag(getattr(config, "fuse_decode_gemv", None), auto=extended_graph):
        return
    from eole.triton.bf16_gemv import MIN_GEMV_WEIGHT_ELEMENTS

    gemv_count = 0
    for module in model.modules():
        if (
            type(module) is torch.nn.Linear
            and module.bias is None
            and module.weight.is_cuda
            and module.weight.dtype == torch.bfloat16
            and module.weight.numel() >= MIN_GEMV_WEIGHT_ELEMENTS
        ):
            module.forward = MethodType(_decode_gemv_forward, module)
            gemv_count += 1
    if gemv_count:
        logger.info("Single-row bf16 decode GEMV projections: %d", gemv_count)


def _prepare_marlin_fp8(model, config):
    """Switch the FP8 projections to the Marlin W8A16 kernel when requested."""
    if getattr(config, "fp8_backend", "native") != "marlin" or not isinstance(model, torch.nn.Module):
        return
    from eole.utils.logging import logger

    count = 0
    for module in model.modules():
        if getattr(module, "checkpoint_weight_layout", None) == "compressed_float":
            module.prepare_marlin()
            count += int(module.marlin_qweight is not None)
    if count:
        logger.info("Marlin FP8 W8A16 projections: %d", count)
    else:
        logger.warning("fp8_backend=marlin selected, but this model has no FP8 projections; no effect")
    torch.cuda.empty_cache()


def prepare_inference_projections(model, config):
    """Prepare every fused or quantised projection once, before decoding starts."""
    from eole.modules.moe.hybrid_experts import prepare_hybrid_experts
    from eole.utils.logging import logger

    extended_graph = getattr(getattr(model, "decoder", None), "extended_decode_cuda_graph", False)
    _fuse_residual_and_router(model, config)
    _map_ngram_tables(model, config, extended_graph)
    _prepare_weight_only_experts(model, config, extended_graph)
    dense_quantization = _check_dense_quantization(config)
    _quantize_vocabulary(model, config)
    dense_count = _fuse_layer_projections(model, config, extended_graph, dense_quantization)
    _prepare_decode_gemv(model, config, extended_graph)
    _prepare_marlin_fp8(model, config)
    # Release native dense/head weights before allocating bounded expert banks.
    prepare_hybrid_experts(model, config)
    if getattr(config, "cpu_backend", "native") == "onednn":
        from eole.modules.onednn import prepare_onednn

        count = prepare_onednn(model)
        logger.info("oneDNN CPU FP32 linear projections: %d", count)
    if dense_quantization != "none":
        logger.info("Runtime %s decoder projections: %d (group size 32)", dense_quantization, dense_count)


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
    from eole.modules.gdn.layer import GatedDeltaNet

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
        lines.append("Inference conv verify: batched conv decode with private histories")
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
