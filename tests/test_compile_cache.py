"""Where the compile caches live, and how they get there.

Torch's Inductor default is ``$TMPDIR/torchinductor_<user>``, which is tmpfs on
most distributions: the Qwen3.8 27B recipe leaves ~900 MB there and loses it on
reboot, paying the full graph compile again. These tests pin the replacement
location, the version key, the escape hatches, and the cases where eole must
stay out of the way.
"""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from eole import compile_cache

READ_ONLY_ROOT = Path("/sys")
read_only_available = pytest.mark.skipif(os.access(READ_ONLY_ROOT, os.W_OK), reason="needs a read-only directory")


@pytest.fixture
def locked_cache_root(tmp_path):
    """A cache root whose own permissions make every path under it unreachable."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        yield locked
    finally:
        locked.chmod(0o755)


def _require_enforced_permissions(directory):
    if os.geteuid() == 0:
        pytest.skip("root bypasses directory permissions")
    if os.access(directory, os.R_OK):
        pytest.skip("this filesystem does not enforce directory permissions")


def _subprocess_environment(**overrides):
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TRITON_HOME", "EOLE_DISABLE_COMPILE_CACHE"}
    }
    env["EOLE_TORCH_COMPILE"] = "1"
    env.update(overrides)
    return env


def test_defaults_under_xdg_cache_home():
    env = {"XDG_CACHE_HOME": "/scratch/cache", "HOME": "/home/someone"}
    assert compile_cache.cache_root(env) == Path("/scratch/cache/eole")


def test_falls_back_to_home_when_xdg_is_unset():
    env = {"HOME": "/home/someone"}
    assert compile_cache.cache_root(env) == Path("/home/someone/.cache/eole")


def test_relative_xdg_cache_home_is_ignored():
    """The XDG spec calls a relative value invalid; using it would scatter caches."""
    env = {"XDG_CACHE_HOME": "relative/cache", "HOME": "/home/someone"}
    assert compile_cache.cache_root(env) == Path("/home/someone/.cache/eole")


def test_home_fallback_is_absolute_when_home_is_unset():
    root = compile_cache.cache_root({})
    assert root is not None, "the password database should still give a home directory"
    assert root.is_absolute()
    assert "~" not in root.parts


def test_inductor_path_is_keyed_by_the_torch_version():
    env = {"XDG_CACHE_HOME": "/scratch/cache"}
    directory = compile_cache.inductor_cache_dir(env)
    assert directory.parent == Path("/scratch/cache/eole/inductor")
    assert directory.name == f"torch{version('torch')}"


def test_triton_path_is_keyed_by_the_triton_version():
    env = {"XDG_CACHE_HOME": "/scratch/cache"}
    directory = compile_cache.triton_cache_dir(env)
    assert directory.parent == Path("/scratch/cache/eole/triton")
    assert directory.name == f"triton{version('triton')}"


def test_writable_accepts_a_directory_it_could_create(tmp_path):
    assert compile_cache._writable(tmp_path / "eole" / "inductor" / "torch9")


@read_only_available
def test_writable_rejects_a_read_only_tree():
    assert not compile_cache._writable(READ_ONLY_ROOT / "eole" / "inductor")


def test_configure_pins_both_caches_under_one_root(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    configured = compile_cache.configure(env)
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(compile_cache.inductor_cache_dir(env))
    assert env["TRITON_CACHE_DIR"] == str(compile_cache.triton_cache_dir(env))
    assert Path(env["TRITON_CACHE_DIR"]).is_relative_to(tmp_path)
    assert Path(env["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(tmp_path)
    assert configured == {
        "TRITON_CACHE_DIR": env["TRITON_CACHE_DIR"],
        "TORCHINDUCTOR_CACHE_DIR": env["TORCHINDUCTOR_CACHE_DIR"],
    }


def test_an_explicit_triton_cache_directory_wins(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path), "TRITON_CACHE_DIR": "/scheduler/triton"}
    compile_cache.configure(env)
    assert env["TRITON_CACHE_DIR"] == "/scheduler/triton"


def test_triton_home_is_not_relocated(tmp_path):
    """TRITON_HOME already places Triton's cache; eole mirrors it, never moves it."""
    env = {"XDG_CACHE_HOME": str(tmp_path), "TRITON_HOME": "/opt/triton"}
    compile_cache.configure(env)
    assert env["TRITON_CACHE_DIR"] == "/opt/triton/.triton/cache"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(compile_cache.inductor_cache_dir(env))


def test_an_explicit_cache_directory_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(compile_cache, "_writable", lambda directory: False)
    env = {"XDG_CACHE_HOME": str(tmp_path), "TORCHINDUCTOR_CACHE_DIR": "/scheduler/warm"}
    compile_cache.configure(env)
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/scheduler/warm"


def test_an_unusable_directory_leaves_the_variable_unset(tmp_path, monkeypatch):
    """A read-only cache root must fall back to torch's default, not break it."""
    monkeypatch.setattr(compile_cache, "_writable", lambda directory: False)
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    assert compile_cache.configure(env) == {}
    assert "TORCHINDUCTOR_CACHE_DIR" not in env
    assert "TRITON_CACHE_DIR" not in env


@read_only_available
def test_a_read_only_xdg_root_is_not_pinned():
    env = {"XDG_CACHE_HOME": str(READ_ONLY_ROOT)}
    assert compile_cache.configure(env) == {}
    assert "TORCHINDUCTOR_CACHE_DIR" not in env
    assert "TRITON_CACHE_DIR" not in env


def test_probe_errors_count_as_unusable(monkeypatch, tmp_path):
    """``Path.exists`` raises PermissionError on py3.12 for an unsearchable ancestor."""

    def refuse(self, *args, **kwargs):
        raise PermissionError("Permission denied")

    monkeypatch.setattr(Path, "exists", refuse)
    env = {"XDG_CACHE_HOME": str(tmp_path)}
    assert compile_cache._writable(tmp_path / "eole" / "inductor") is False
    assert compile_cache.configure(env) == {}
    assert "TRITON_CACHE_DIR" not in env
    assert "TORCHINDUCTOR_CACHE_DIR" not in env


def test_writable_rejects_an_inaccessible_ancestor(locked_cache_root):
    _require_enforced_permissions(locked_cache_root)
    assert compile_cache._writable(locked_cache_root / "eole" / "inductor") is False


def test_an_inaccessible_cache_root_leaves_the_variables_unset(locked_cache_root):
    _require_enforced_permissions(locked_cache_root)
    env = {"XDG_CACHE_HOME": str(locked_cache_root)}
    assert compile_cache.configure(env) == {}
    assert "TRITON_CACHE_DIR" not in env
    assert "TORCHINDUCTOR_CACHE_DIR" not in env


def test_importing_eole_survives_an_inaccessible_cache_root(locked_cache_root):
    """`eole --help` must not depend on the state of a cache directory."""
    _require_enforced_permissions(locked_cache_root)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, eole; print(os.environ.get('TORCHINDUCTOR_CACHE_DIR', 'unset'));"
            " print(os.environ.get('TRITON_CACHE_DIR', 'unset'))",
        ],
        capture_output=True,
        text=True,
        env=_subprocess_environment(XDG_CACHE_HOME=str(locked_cache_root)),
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines() == ["unset", "unset"]


def test_opt_out_leaves_the_variable_alone(tmp_path):
    env = {"XDG_CACHE_HOME": str(tmp_path), "EOLE_DISABLE_COMPILE_CACHE": "1"}
    assert compile_cache.configure(env) == {}
    assert "TORCHINDUCTOR_CACHE_DIR" not in env
    assert "TRITON_CACHE_DIR" not in env


def test_importing_eole_pins_the_cache_without_creating_it(tmp_path):
    """The wiring, not just the helper: importing eole must set the variable."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, eole; print(os.environ['TORCHINDUCTOR_CACHE_DIR']); print(os.environ['TRITON_CACHE_DIR'])",
        ],
        capture_output=True,
        text=True,
        env=_subprocess_environment(XDG_CACHE_HOME=str(tmp_path)),
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    inductor, triton = result.stdout.strip().splitlines()
    assert inductor == str(tmp_path / "eole" / "inductor" / f"torch{version('torch')}")
    assert triton == str(tmp_path / "eole" / "triton" / f"triton{version('triton')}")
    assert not (tmp_path / "eole").exists(), "importing eole must not touch the filesystem"


@read_only_available
def test_importing_eole_with_a_read_only_cache_root_keeps_the_defaults():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, eole; print(os.environ.get('TORCHINDUCTOR_CACHE_DIR', 'unset'));"
            " print(os.environ.get('TRITON_CACHE_DIR', 'unset'))",
        ],
        capture_output=True,
        text=True,
        env=_subprocess_environment(XDG_CACHE_HOME=str(READ_ONLY_ROOT)),
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    assert result.stdout.strip().splitlines() == ["unset", "unset"]


def test_opt_out_is_honoured_on_import(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, eole; print(os.environ.get('TORCHINDUCTOR_CACHE_DIR', 'unset'));"
            " print(os.environ.get('TRITON_CACHE_DIR', 'unset'))",
        ],
        capture_output=True,
        text=True,
        env=_subprocess_environment(XDG_CACHE_HOME=str(tmp_path), EOLE_DISABLE_COMPILE_CACHE="1"),
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    assert result.stdout.strip().splitlines() == ["unset", "unset"]
