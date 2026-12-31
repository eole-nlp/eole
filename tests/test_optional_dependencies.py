"""Tests for the optional dependency guards and their error messages."""

import ast
import sys
from pathlib import Path

import pytest

from eole.utils.misc import optional_dependency_error

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_message_names_the_extra_and_package():
    error = optional_dependency_error("The fuzzymatch transform", "transforms", "rapidfuzz")
    message = str(error)
    assert "requires rapidfuzz" in message
    assert "eole[transforms]" in message
    assert 'python -m pip install "eole[transforms]"' in message


def test_ct2_guard_names_the_extra(monkeypatch):
    """Blocking ctranslate2 makes the guarded import raise the documented error."""
    monkeypatch.setitem(sys.modules, "ctranslate2", None)
    from eole.predict.ct2_engine import InferenceEngineCT2

    engine = InferenceEngineCT2.__new__(InferenceEngineCT2)
    with pytest.raises(ImportError, match=r"eole\[ct2\]"):
        engine._build_ct2_predictor()


def _extras_declared_in_setup():
    """Return every extra name declared in setup.py."""
    tree = ast.parse((REPO_ROOT / "setup.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.targets and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "OPTIONAL_STACKS" and isinstance(node.value, ast.Dict):
                names.update(key.value for key in node.value.keys)
        if isinstance(node, ast.keyword) and node.arg == "extras_require" and isinstance(node.value, ast.Dict):
            names.update(key.value for key in node.value.keys if isinstance(key, ast.Constant))
    return names


def _extras_used_by_guards():
    """Return the extra named by every optional_dependency_error call site."""
    names = set()
    sources = list((REPO_ROOT / "eole").rglob("*.py")) + list((REPO_ROOT / "tests").glob("*.py"))
    for path in sources:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "optional_dependency_error"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
            ):
                names.add(node.args[1].value)
    return names


def test_guard_extras_exist_in_setup():
    """Guards must name extras that setup.py actually declares."""
    declared = _extras_declared_in_setup()
    used = _extras_used_by_guards()
    assert used, "no optional_dependency_error call sites found"
    missing = used - declared
    assert not missing, f"guards name extras that setup.py does not declare: {sorted(missing)}"


def test_all_includes_every_extra(monkeypatch):
    import runpy
    from unittest.mock import patch

    monkeypatch.setenv("EOLE_SKIP_CUDA_BUILD", "1")
    with patch("setuptools.setup") as setup:
        runpy.run_path(str(REPO_ROOT / "setup.py"))
    extras = setup.call_args.kwargs["extras_require"]
    assert set(extras["all"]) == {dep for name, stack in extras.items() if name != "all" for dep in stack}
