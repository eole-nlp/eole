import os

__version__ = "0.6.8"
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
EOLE_TORCH_COMPILE = os.environ.get("EOLE_TORCH_COMPILE", "0") == "1"

if EOLE_TORCH_COMPILE:
    # FLA can use Triton's default cache before Inductor initializes its own.
    # Pin that default early: switching caches during warmup can select different
    # autotuned kernels for the first request and subsequent requests.
    # Mirror Triton's default without importing an optional CUDA dependency.
    os.environ.setdefault(
        "TRITON_CACHE_DIR",
        os.path.join(os.environ.get("TRITON_HOME", os.path.expanduser("~/")), ".triton", "cache"),
    )

    # Inductor defaults to $TMPDIR/torchinductor_<user>, which is tmpfs on most
    # systems and holds ~900 MB for the Qwen3.8 recipe. Keep it on disk instead,
    # next to the Triton cache, so a reboot does not trigger a full recompile.
    # See eole/compile_cache.py.
    from eole.compile_cache import configure as _configure_compile_cache

    _configure_compile_cache()

EOLE_COMPILE_MODE = os.environ.get("EOLE_COMPILE_MODE", "2")
# Mode = 0 : Decoder Level - cudagraphs True
# Mode = 1 : Decoder Level - cudagraphs False
# Mode = 2 : Decoder Layer Level - cudagraphs True
# Mode = 3 : Decoder Layer Level - cudagraphs False
