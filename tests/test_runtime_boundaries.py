"""Enforce package boundaries, including imports inside functions and type guards."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "eole"
INTERFACES = {"api", "bin", "server", "inference_engine", "trainer"}
FORBIDDEN = {
    "predict": INTERFACES,
    "training": INTERFACES,
    "scorers": INTERFACES | {"training"},
    "models": {"bin"},
    "config": {"predict", "server", "bin"},
}

COMPATIBILITY_IMPORTS = {
    "comet_scorer.py": {"scorers.comet_inputs"},
    "scorer.py": {"scorers.common"},
    "scoring_utils.py": {"training.validation"},
    "loss.py": {"training.loss"},
    "optimizers.py": {"training.optimizers"},
}

# Existing upward imports only. Remove entries when moving their callers.
UTILS_EXCEPTIONS = {
    "chat_template.py": {"transforms.sft"},
    "cnn_factory.py": {"modules.legacy.weight_norm"},
    "earlystopping.py": {"scorers"},
    "generate_utils.py": {"predict", "predict.prediction"},
    "inference_backends.py": {"modules.gdn", "modules.gdn.gated_delta_net"},
}


def internal_imports(path):
    parent = ".".join(path.parent.relative_to(ROOT.parent).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), parent)
            names = [f"eole.{alias.name}" for alias in node.names] if module == "eole" else [module]
        else:
            continue
        for name in names:
            if name.startswith("eole."):
                yield node.lineno, name.removeprefix("eole.")


def test_runtime_imports_do_not_depend_on_interfaces():
    violations = []
    for package, forbidden in FORBIDDEN.items():
        for path in (ROOT / package).rglob("*.py"):
            for line, name in internal_imports(path):
                if name.split(".")[0] in forbidden:
                    violations.append(f"{path.relative_to(ROOT)}:{line} imports eole.{name}")
    assert not violations, "\n".join(violations)


def test_utils_dependencies():
    root = ROOT / "utils"
    actual = {}
    for path in root.rglob("*.py"):
        for _, name in internal_imports(path):
            if name.split(".")[0] not in {"utils", "config", "constants"}:
                actual.setdefault(path.relative_to(root).as_posix(), set()).add(name)
    # Exact equality also catches obsolete exceptions.
    assert actual == UTILS_EXCEPTIONS | COMPATIBILITY_IMPORTS


def test_legacy_inference_imports_share_the_runtime_classes():
    from eole import inference_engine
    from eole.predict import continuous_service, ct2_engine, engine
    from eole.server import continuous

    assert inference_engine.InferenceEngine is engine.InferenceEngine
    assert inference_engine.InferenceEnginePY is engine.InferenceEnginePY
    assert inference_engine.InferenceEngineCT2 is ct2_engine.InferenceEngineCT2
    assert continuous.ContinuousService is continuous_service.ContinuousService
    assert continuous.StreamRequest is continuous_service.StreamRequest


def test_legacy_optimizer_exports():
    from eole import utils
    from eole.training import optimizers
    from eole.utils import optimizers as legacy

    assert utils.Optimizer is legacy.Optimizer is optimizers.Optimizer
    assert utils.MultipleOptimizer is legacy.MultipleOptimizer is optimizers.MultipleOptimizer
    assert legacy.build_torch_optimizer is optimizers.build_torch_optimizer


def test_legacy_loss_export():
    from eole.training.loss import LossCompute
    from eole.utils.loss import LossCompute as LegacyLossCompute

    assert LegacyLossCompute is LossCompute


def test_legacy_scoring_exports():
    from eole.scorers import comet_inputs, common
    from eole.training import validation
    from eole.utils import comet_scorer, scorer, scoring_utils

    assert scoring_utils.ScoringPreparator is validation.ScoringPreparator
    assert scorer.build_segment_rows is common.build_segment_rows
    assert comet_scorer.build_comet_training_rows is comet_inputs.build_comet_training_rows
