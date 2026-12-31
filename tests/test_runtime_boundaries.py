"""Enforce package boundaries, including imports inside functions and type guards."""

import ast
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "eole"
INTERFACES = {"api", "bin", "server"}
EXECUTION = {"predict", "training"}
FORBIDDEN = {
    "predict": INTERFACES,
    "training": INTERFACES,
    "scorers": INTERFACES | {"training"},
    "models": {"bin"},
    "data": INTERFACES | EXECUTION,
    "transforms": INTERFACES | EXECUTION,
    "decoders": INTERFACES | EXECUTION,
    "modules": INTERFACES | EXECUTION,
    "config": {"predict", "server", "bin"},
}


def internal_imports(path):
    parent = ".".join(path.parent.relative_to(ROOT.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), parent)
            if module in {"eole", "eole.utils"}:
                names = [f"{module}.{alias.name}" for alias in node.names]
            else:
                names = [module]
        else:
            continue
        for name in names:
            if name.startswith("eole."):
                yield node.lineno, name.removeprefix("eole.")


def test_runtime_import_boundaries():
    violations = []
    for path in ROOT.rglob("*.py"):
        source = path.relative_to(ROOT)
        package = source.parts[0]
        for line, name in internal_imports(path):
            target = name.split(".", 1)[0]
            if target in FORBIDDEN.get(package, ()):
                violations.append(f"{source}:{line} imports eole.{name}")
            if package == "utils" and target not in {"utils", "config", "constants"}:
                violations.append(f"{source}:{line} imports eole.{name}")
    assert not violations, "\n".join(violations)


def test_utility_import_does_not_load_runtimes():
    # A fresh interpreter avoids depending on which tests ran first.
    code = """
import sys
import eole.utils.logging
assert "torch" not in sys.modules
assert not {"eole.predict", "eole.training", "eole.scorers"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)


def test_metricx_templates_do_not_load_scorer_implementations():
    code = """
import sys
from eole.scorers.metricx_inputs import metricx_input_templates
assert "eole.scorers.eole_metricx" not in sys.modules
from eole.scorers import get_scorers_cls
assert "BLEU" in get_scorers_cls(["BLEU"])
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)
