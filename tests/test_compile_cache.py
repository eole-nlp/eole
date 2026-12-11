"""Where the compile caches live, and how they get there.

Torch's Inductor default is ``$TMPDIR/torchinductor_<user>``, which is tmpfs on
most distributions: the Qwen3.8 27B recipe leaves ~900 MB there and loses it on
reboot, paying the full graph compile again. These tests pin the replacement
location, the version key and the escape hatches.
"""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from eole import compile_cache


def test_defaults_under_xdg_cache_home():
    env = {"XDG_CACHE_HOME": "/scratch/cache", "HOME": "/home/someone"}
    assert compile_cache.cache_root(env) == Path("/scratch/cache/eole")


def test_falls_back_to_home_when_xdg_is_unset():
    env = {"HOME": "/home/someone"}
    assert compile_cache.cache_root(env) == Path("/home/someone/.cache/eole")


def test_inductor_path_is_keyed_by_the_torch_version():
    env = {"XDG_CACHE_HOME": "/scratch/cache"}
    directory = compile_cache.inductor_cache_dir(env)
    assert directory.parent == Path("/scratch/cache/eole/inductor")
    assert directory.name == f"torch{version('torch')}"


def test_configure_sets_the_variable_when_it_is_free():
    env = {"XDG_CACHE_HOME": "/scratch/cache"}
    configured = compile_cache.configure(env)
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(compile_cache.inductor_cache_dir(env))
    assert configured == {"TORCHINDUCTOR_CACHE_DIR": env["TORCHINDUCTOR_CACHE_DIR"]}


def test_an_explicit_cache_directory_wins():
    env = {"XDG_CACHE_HOME": "/scratch/cache", "TORCHINDUCTOR_CACHE_DIR": "/scheduler/warm"}
    compile_cache.configure(env)
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/scheduler/warm"


def test_opt_out_leaves_the_variable_alone():
    env = {"XDG_CACHE_HOME": "/scratch/cache", "EOLE_DISABLE_COMPILE_CACHE": "1"}
    assert compile_cache.configure(env) == {}
    assert "TORCHINDUCTOR_CACHE_DIR" not in env


def test_importing_eole_pins_the_cache_without_creating_it(tmp_path):
    """The wiring, not just the helper: importing eole must set the variable."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"TORCHINDUCTOR_CACHE_DIR", "EOLE_DISABLE_COMPILE_CACHE"}
    }
    env.update(EOLE_TORCH_COMPILE="1", XDG_CACHE_HOME=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", "import os, eole; print(os.environ['TORCHINDUCTOR_CACHE_DIR'])"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    assert result.stdout.strip() == str(tmp_path / "eole" / "inductor" / f"torch{version('torch')}")
    assert not (tmp_path / "eole").exists(), "importing eole must not touch the filesystem"


def test_opt_out_is_honoured_on_import(tmp_path):
    env = {key: value for key, value in os.environ.items() if key != "TORCHINDUCTOR_CACHE_DIR"}
    env.update(EOLE_TORCH_COMPILE="1", EOLE_DISABLE_COMPILE_CACHE="1", XDG_CACHE_HOME=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", "import os, eole; print(os.environ.get('TORCHINDUCTOR_CACHE_DIR', 'unset'))"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
    )
    assert result.stdout.strip() == "unset"
