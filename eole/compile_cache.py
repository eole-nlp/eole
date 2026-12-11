"""Where the artifacts compiled at first decode are kept between processes.

Torch puts its Inductor cache in ``$TMPDIR/torchinductor_<user>``. On most
distributions that is tmpfs: the Qwen3.8 27B decode recipe writes about 900 MB
there, which counts as RAM while resident, and a reboot, a tmp cleanup or a
fresh container drops it, so the next start pays the full graph compile again.
The Triton kernel cache has the same problem when it is left at its default.

``configure()`` moves the Inductor cache next to the Triton one under
``$XDG_CACHE_HOME/eole`` and keys it by the torch version, so an upgrade never
reuses artifacts from a different compiler. An explicit environment variable
always wins, and ``EOLE_DISABLE_COMPILE_CACHE=1`` opts out.
"""

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _installed(name):
    try:
        return version(name)
    except PackageNotFoundError:  # source checkout without metadata
        return "unknown"


def _environment(environ):
    return os.environ if environ is None else environ


def cache_root(environ=None):
    """Directory eole owns for regenerable build products."""
    env = _environment(environ)
    base = env.get("XDG_CACHE_HOME") or os.path.join(env.get("HOME", "~"), ".cache")
    return Path(base) / "eole"


def inductor_cache_dir(environ=None):
    """Versioned Inductor cache directory, independent of ``TMPDIR``."""
    return cache_root(environ) / "inductor" / f"torch{_installed('torch')}"


def configure(environ=None):
    """Pin the compile caches and return the variables that were set.

    Only sets variables that are still unset, so an explicit
    ``TORCHINDUCTOR_CACHE_DIR`` from the user or a scheduler is untouched.
    """
    env = _environment(environ)
    if env.get("EOLE_DISABLE_COMPILE_CACHE") == "1":
        return {}
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_cache_dir(env)))
    return {"TORCHINDUCTOR_CACHE_DIR": env["TORCHINDUCTOR_CACHE_DIR"]}
