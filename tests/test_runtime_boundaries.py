"""Shared prediction and training code must work without interface modules."""

import ast
from importlib.util import resolve_name
from pathlib import Path


def test_runtime_imports_do_not_depend_on_interfaces():
    root = Path(__file__).resolve().parents[1] / "eole"
    interfaces = {"api", "bin", "server", "inference_engine", "trainer"}
    violations = []
    for package in ("predict", "training"):
        for path in (root / package).rglob("*.py"):
            parent = ".".join(path.parent.relative_to(root.parent).parts)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = resolve_name("." * node.level + (node.module or ""), parent)
                    names = [f"{module}.{alias.name}" for alias in node.names]
                else:
                    continue
                for name in names:
                    if name.startswith("eole.") and name.split(".")[1] in interfaces:
                        violations.append(f"{path.relative_to(root)}:{node.lineno} imports {name}")
    assert not violations, "\n".join(violations)


def test_legacy_inference_imports_share_the_runtime_classes():
    from eole import inference_engine
    from eole.predict import continuous_service, ct2_engine, engine
    from eole.server import continuous

    assert inference_engine.InferenceEngine is engine.InferenceEngine
    assert inference_engine.InferenceEnginePY is engine.InferenceEnginePY
    assert inference_engine.InferenceEngineCT2 is ct2_engine.InferenceEngineCT2
    assert continuous.ContinuousService is continuous_service.ContinuousService
    assert continuous.StreamRequest is continuous_service.StreamRequest
