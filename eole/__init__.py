import os

from eole.compile_cache import configure as _configure_compile_cache

__version__ = "0.7.5"
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
EOLE_TORCH_COMPILE = os.environ.get("EOLE_TORCH_COMPILE", "0") == "1"

# Triton and Inductor both cache compiled kernels, and both default to locations
# that a container throws away: Triton to $TRITON_HOME/.triton, Inductor to
# $TMPDIR/torchinductor_<user>, which is tmpfs on most systems and holds ~900 MB
# for the Qwen3.8 recipe. Pin both under one eole-owned directory at import
# time, before FLA or Inductor read their defaults: switching caches later in a
# run can select different autotuned kernels for the first request than for the
# rest. See eole/compile_cache.py.
_configure_compile_cache()

EOLE_COMPILE_MODE = os.environ.get("EOLE_COMPILE_MODE", "2")
# Mode = 0 : Decoder Level - cudagraphs True
# Mode = 1 : Decoder Level - cudagraphs False
# Mode = 2 : Decoder Layer Level - cudagraphs True
# Mode = 3 : Decoder Layer Level - cudagraphs False


def __getattr__(name):
    # Keep version checks and CLI discovery independent of inference imports.
    if name in {
        "GenerationPipeline",
        "GenerationResult",
        "ScoringPipeline",
        "ScoringResult",
        "TranscriptionPipeline",
        "Transcript",
        "TimedText",
        "AlignmentResult",
        "TranslationPipeline",
        "TranslationResult",
        "TrainingPipeline",
        "TrainingProgress",
        "TrainingResult",
    }:
        from eole import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
