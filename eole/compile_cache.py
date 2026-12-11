"""Where the artifacts compiled at first decode are kept between processes.

Torch puts its Inductor cache in ``$TMPDIR/torchinductor_<user>``. On most
distributions that is tmpfs: the Qwen3.8 27B decode recipe writes about 900 MB
there, which counts as RAM while resident, and a reboot, a tmp cleanup or a
fresh container drops it, so the next start pays the full graph compile again.
The Triton kernel cache has the same problem when it is left at its default.

``configure()`` moves both caches under ``$XDG_CACHE_HOME/eole`` - Inductor
keyed by the torch version, Triton by the Triton version - so one mounted
directory is enough to keep a container warm, and an upgrade never reuses
artifacts from a different compiler. An explicit environment variable
always wins, and ``EOLE_DISABLE_COMPILE_CACHE=1`` opts out.

When the inferred directory cannot be written - a read-only container, a cache
root on a read-only mount, a relative ``XDG_CACHE_HOME`` - the variable is left
unset so torch keeps its temporary default, which at worst costs a recompile
instead of failing the import.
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


def _home_directory(env):
    """Absolute home directory, falling back to the password database."""
    home = env.get("HOME")
    if home:
        return Path(home)
    expanded = os.path.expanduser("~")
    return None if expanded == "~" else Path(expanded)


def cache_root(environ=None):
    """Directory eole owns for regenerable build products, or ``None``."""
    env = _environment(environ)
    xdg = env.get("XDG_CACHE_HOME")
    # The XDG spec says a relative value is invalid and must be ignored.
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / "eole"
    home = _home_directory(env)
    if home is None:
        return None
    return home / ".cache" / "eole"


def inductor_cache_dir(environ=None):
    """Versioned Inductor cache directory, independent of ``TMPDIR``."""
    root = cache_root(environ)
    return None if root is None else root / "inductor" / f"torch{_installed('torch')}"


def triton_cache_dir(environ=None):
    """Versioned Triton cache directory, next to the Inductor one."""
    root = cache_root(environ)
    return None if root is None else root / "triton" / f"triton{_installed('triton')}"


def _writable(directory):
    """True when ``directory`` can be created, or already accepts writes.

    Walks up to the nearest existing parent instead of creating anything, so
    importing eole stays free of filesystem side effects. Every probe failure
    means "cannot use it" rather than an exception: Python 3.12 propagates
    ``PermissionError`` from ``Path.exists`` when an ancestor directory is not
    searchable, and importing eole - or running ``eole --help`` - must never
    depend on the state of a cache directory.
    """
    try:
        candidate = directory
        while not candidate.exists():
            parent = candidate.parent
            if parent == candidate:
                return False
            candidate = parent
        return candidate.is_dir() and os.access(candidate, os.W_OK | os.X_OK)
    except (OSError, ValueError):
        return False


def _pin(env, variable, directory, configured, require_writable=True):
    if variable in env or directory is None:
        return
    if require_writable and not _writable(directory):
        return
    env[variable] = str(directory)
    configured[variable] = env[variable]


def configure(environ=None):
    """Pin the compile caches and return the variables that were set.

    Only sets variables that are still unset, so an explicit
    ``TRITON_CACHE_DIR`` or ``TORCHINDUCTOR_CACHE_DIR`` from the user or a
    scheduler is untouched, ``TRITON_HOME`` keeps Triton where it already
    points, and the library defaults are left in place when the eole directory
    is unusable.
    """
    env = _environment(environ)
    if env.get("EOLE_DISABLE_COMPILE_CACHE") == "1":
        return {}
    configured = {}
    triton_home = env.get("TRITON_HOME")
    if triton_home:
        # Mirror Triton's own default rather than relocating it: the user already
        # chose where it goes, and FLA can read that default before Inductor
        # initializes, so both have to agree. Not probed for writability: Triton
        # would fail on an unusable TRITON_HOME with or without this pin.
        _pin(
            env,
            "TRITON_CACHE_DIR",
            Path(triton_home) / ".triton" / "cache",
            configured,
            require_writable=False,
        )
    else:
        _pin(env, "TRITON_CACHE_DIR", triton_cache_dir(env), configured)
    _pin(env, "TORCHINDUCTOR_CACHE_DIR", inductor_cache_dir(env), configured)
    return configured
