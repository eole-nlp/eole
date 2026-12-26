"""Resolve optional FLA interfaces once for both eager and compiled GDN."""

from functools import lru_cache
from importlib import import_module

INTERFACES = {
    "convolution": (
        ("fla.modules.causal_conv1d", "fla.modules.convolution"),
        ("causal_conv1d", "causal_conv1d_update"),
    ),
    "gated norm": (
        ("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate"),
        ("FusedRMSNormGated", "rms_norm_gated"),
    ),
    "delta rule": (
        ("fla.ops.gated_delta_rule",),
        ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"),
    ),
}


@lru_cache(maxsize=None)
def probe(name):
    paths, symbols = INTERFACES[name]
    failures = []
    for path in paths:
        try:
            module = import_module(path)
            functions = tuple(getattr(module, symbol) for symbol in symbols)
            if not all(map(callable, functions)):
                raise TypeError("expected callable kernels")
            return functions, path
        except Exception as error:  # Optional binary dependencies can also fail at load time.
            failures.append(f"{path}: {error}")
    return None, "; ".join(failures)


def kernels(name):
    functions, detail = probe(name)
    if functions is None:
        raise ImportError(detail)
    return functions
