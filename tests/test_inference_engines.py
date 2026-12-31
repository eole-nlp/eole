"""Inference engine journeys over the checked-in test models.

This module replaces the argparse script the PR workflow used to invoke
three times (Eole decoder-only and encoder-decoder models, plus a CT2 decoder-only
model): each journey builds an engine from the shared inference config
and generates from a 10-sentence sample of the test set, through both the
file and the list entry points, asserting one ``n_best``-sized prediction
per input sentence. The ctranslate2 model is the converted checkpoint
committed under ``tests/ctranslate2``. The journeys are marked
``cpu_journey`` so the GPU suite skips them.
"""

import math

import pytest
import yaml

from eole.config.run import PredictConfig
from eole.utils.misc import set_random_seed
from eole.utils.device import use_gpu

from tests.journey_utils import ROOT

pytestmark = pytest.mark.cpu_journey

INFERENCE_CONFIG = ROOT / "tests" / "data" / "inference-engine_py.yaml"
LM_MODEL = ROOT / "tests" / "test_model_lm"
SEQ2SEQ_MODEL = ROOT / "tests" / "test_model"
# The converted ctranslate2 checkpoint lives in tests/ctranslate2.
CT2_MODEL_ROOT = ROOT / "tests"


def build_engine(model, engine, model_type=None):
    """Build one inference engine from the shared config."""
    config = PredictConfig(**yaml.safe_load(INFERENCE_CONFIG.read_text()))
    set_random_seed(config.seed, use_gpu(config))
    config.model_path = [str(model)]
    if engine == "ct2":
        from eole.predict.ct2_engine import InferenceEngineCT2

        config.src_subword_vocab = config.get_model_path() + "/vocabulary.json"
        return InferenceEngineCT2(config, model_type=model_type), config
    from eole.predict.engine import InferenceEnginePY

    return InferenceEnginePY(config), config


def generate(engine, config, input_file, method):
    """Generate through one entry point, asserting one prediction per input."""
    # ``infer_file`` writes its predictions to ``config.output``, which
    # defaults to ``pred.txt`` in the working directory: keep the output of
    # the journey in its temporary run directory instead.
    output = input_file.parent / "pred.txt"
    engine.config.output = str(output)
    try:
        if method == "file":
            engine.config.src = str(input_file)
            scores, _, preds = engine.infer_file()
        else:
            src = input_file.read_text().splitlines()
            scores, _, preds = engine.infer_list(src)
    finally:
        engine.terminate()
    lines = input_file.read_text().splitlines()
    assert len(preds) == len(lines), f"{len(preds)} predictions for {len(lines)} inputs"
    for pred in preds:
        assert (
            isinstance(pred, list) and len(pred) == config.n_best
        ), f"each input must yield {config.n_best} hypotheses, got {pred!r}"
        assert all(isinstance(hypothesis, str) for hypothesis in pred)
    assert len(scores) == len(preds), f"{len(scores)} scores for {len(preds)} predictions"
    for score in scores:
        assert len(score) == config.n_best, f"each prediction must carry {config.n_best} scores, got {score!r}"
        for value in score:
            assert math.isfinite(float(value)), f"non-finite score in {score!r}"
    if method == "file":
        written = output.read_text().splitlines()
        # One hypothesis per line; an embedded newline only adds lines.
        assert (
            len(written) >= len(lines) * config.n_best
        ), f"{len(written)} hypothesis lines written for {len(lines)} inputs"
        assert any(line.strip() for line in written), "the written predictions are empty"
    return preds


@pytest.fixture
def sample_input(tmp_path):
    """A 10-sentence sample of the test set, as the workflow steps used."""
    corpus = (ROOT / "tests" / "data" / "src-test.txt").read_text().splitlines(keepends=True)
    input_file = tmp_path / "input.txt"
    input_file.write_text("".join(corpus[:10]))
    return input_file


@pytest.mark.parametrize("method", ["file", "list"])
def test_py_lm_engine(sample_input, method):
    engine, config = build_engine(LM_MODEL, "eole")
    generate(engine, config, sample_input, method)


@pytest.mark.parametrize("method", ["file", "list"])
def test_ct2_lm_engine(sample_input, method):
    engine, config = build_engine(CT2_MODEL_ROOT, "ct2", model_type="decoder")
    generate(engine, config, sample_input, method)


@pytest.mark.parametrize("method", ["file", "list"])
def test_py_seq2seq_engine(sample_input, method):
    engine, config = build_engine(SEQ2SEQ_MODEL, "eole")
    generate(engine, config, sample_input, method)
