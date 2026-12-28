"""Enforce package boundaries, including imports inside functions and type guards."""

import ast
import subprocess
import sys
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "eole"
INTERFACES = {"api", "bin", "server", "inference_engine", "trainer"}
FORBIDDEN = {
    "predict": INTERFACES,
    "training": INTERFACES,
    "scorers": INTERFACES | {"training"},
    "models": {"bin"},
    "config": {"predict", "server", "bin"},
}

# Only these utility modules may re-export higher-level implementations.
COMPATIBILITY_IMPORTS = {
    "cnn_factory": "modules.legacy.cnn_factory",
    "comet_scorer": "scorers.comet_inputs",
    "earlystopping": "training.earlystopping",
    "generate_utils": "predict.generate_utils",
    "inference_backends": "predict.backends",
    "loss": "training.loss",
    "optimizers": "training.optimizers",
    "scorer": "scorers.common",
    "scoring_utils": "training.validation",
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
            target, _, member = name.partition(".")
            if target in FORBIDDEN.get(package, ()):
                violations.append(f"{source}:{line} imports eole.{name}")
            if target == "utils" and member in COMPATIBILITY_IMPORTS:
                if source != Path("utils/__init__.py") or member not in {"earlystopping", "optimizers"}:
                    violations.append(f"{source}:{line} should import eole.{COMPATIBILITY_IMPORTS[member]}")
            if package == "utils" and target not in {"utils", "config", "constants"}:
                if path.parent != ROOT / "utils" or name != COMPATIBILITY_IMPORTS.get(path.stem):
                    violations.append(f"{source}:{line} imports eole.{name}")
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize("legacy,owner", COMPATIBILITY_IMPORTS.items())
def test_utility_compatibility_exports(legacy, owner):
    module = import_module(f"eole.utils.{legacy}")
    implementation = import_module(f"eole.{owner}")
    assert module.__all__
    for name in module.__all__:
        assert getattr(module, name) is getattr(implementation, name)


def test_legacy_inference_imports_share_the_runtime_classes():
    from eole import inference_engine
    from eole.predict import continuous_service, ct2_engine, engine
    from eole.server import continuous

    assert inference_engine.InferenceEngine is engine.InferenceEngine
    assert inference_engine.InferenceEnginePY is engine.InferenceEnginePY
    assert inference_engine.InferenceEngineCT2 is ct2_engine.InferenceEngineCT2
    assert continuous.ContinuousService is continuous_service.ContinuousService
    assert continuous.StreamRequest is continuous_service.StreamRequest


def test_utility_import_does_not_load_runtimes():
    # A fresh interpreter avoids depending on which tests ran first.
    code = """
import sys
import eole.utils
assert not {"eole.predict", "eole.training", "eole.scorers"} & sys.modules.keys()
from eole.utils import EarlyStopping, Optimizer
assert EarlyStopping.__module__ == "eole.training.earlystopping"
assert Optimizer.__module__ == "eole.training.optimizers"
"""
    subprocess.run([sys.executable, "-c", code], cwd=ROOT.parent, check=True)


def test_legacy_training_exports():
    from eole import utils
    from eole.training import earlystopping, optimizers

    assert utils.Optimizer is optimizers.Optimizer
    assert utils.MultipleOptimizer is optimizers.MultipleOptimizer
    assert utils.EarlyStopping is earlystopping.EarlyStopping
    assert utils.scorers_from_config is earlystopping.scorers_from_config
