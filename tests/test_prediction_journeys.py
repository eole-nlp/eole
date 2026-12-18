"""Prediction journeys over the checked-in test models.

These journeys replace the hand-written prediction blocks the PR workflow
used to run as sequential shell steps: they drive the ``eole predict``
command in fresh subprocesses against the small RNN and decoder-only
checkpoints committed under ``tests/``. The journeys that train on the
corpus they predict reproduce it exactly, so their outputs are compared
with the golden files the shell steps diffed against; the nucleus- and
multi-beam-sampling goldens remain per torch major version, as they always
were. The journeys run on CPU in fresh subprocesses (see
``tests/journey_utils``) and are marked ``cpu_journey``.
"""

import pytest
import torch

from tests.journey_utils import ROOT, journey_environment, run_eole

pytestmark = pytest.mark.cpu_journey

DATA = ROOT / "tests" / "data"
ENVIRONMENT = journey_environment()


def head_of(source, target, lines=10):
    """Write the first ``lines`` lines of ``source`` to ``target``."""
    corpus = source.read_text().splitlines(keepends=True)
    target.write_text("".join(corpus[:lines]))
    return target


def predict_output(output, *args):
    """Run one ``eole predict`` journey, returning its output text."""
    run_eole(ENVIRONMENT, "predict", *args, "-out", str(output))
    return output.read_text()


def assert_matches_golden(output, golden):
    assert output == golden.read_text(), f"predictions differ from the golden file {golden}"


def torch_major_golden(name):
    """The golden file the sampling variants keep per torch major version."""
    golden = DATA / "data_lm" / f"{name}-sol{torch.__version__[0]}.txt"
    if not golden.is_file():
        raise AssertionError(f"no golden file for torch {torch.__version__}: {golden} is missing")
    return golden


def test_rnn_translates(tmp_path):
    # The plain greedy translation of a 10-sentence sample of the test set:
    # one beam, one hypothesis per sentence.
    src = head_of(DATA / "src-test.txt", tmp_path / "src.txt")
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model"),
        "-src",
        str(src),
        "-verbose",
        "-beam_size",
        "1",
    )
    assert len(output.splitlines()) == 10


def test_rnn_ensemble_translates(tmp_path):
    # The same translation through an ensemble of two checkpoints.
    src = head_of(DATA / "src-test.txt", tmp_path / "src.txt")
    model = str(ROOT / "tests" / "test_model")
    output = predict_output(tmp_path / "hyp.txt", "-model_path", model, model, "-src", str(src), "-verbose")
    assert len(output.splitlines()) == 10


def test_rnn_beam_search_matches_the_reference(tmp_path):
    # Beam search over the morph corpus reproduces it exactly.
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model2"),
        "-src",
        str(DATA / "morph" / "src.valid"),
        "-verbose",
        "-batch_size",
        "10",
        "-beam_size",
        "10",
        "-tgt",
        str(DATA / "morph" / "tgt.valid"),
    )
    assert_matches_golden(output, DATA / "morph" / "tgt.valid")


def test_rnn_sampling_at_zero_temperature_matches_the_reference(tmp_path):
    # Random sampling at a near-zero temperature collapses to the argmax
    # continuation, which the training corpus reproduces exactly.
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model2"),
        "-src",
        str(DATA / "morph" / "src.valid"),
        "-verbose",
        "-batch_size",
        "10",
        "-beam_size",
        "1",
        "-seed",
        "1",
        "-top_k",
        "-1",
        "-temperature",
        "0.0001",
        "-tgt",
        str(DATA / "morph" / "tgt.valid"),
    )
    assert_matches_golden(output, DATA / "morph" / "tgt.valid")


def test_lm_generates(tmp_path):
    # The decoder-only model continues the 10-sentence sample.
    src = head_of(DATA / "src-test.txt", tmp_path / "src.txt")
    output = predict_output(
        tmp_path / "hyp.txt", "-model_path", str(ROOT / "tests" / "test_model_lm"), "-src", str(src), "-verbose"
    )
    assert len(output.splitlines()) == 10, "each input sentence must get one continuation"


def test_lm_beam_search_matches_the_reference(tmp_path):
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model_lm"),
        "-src",
        str(DATA / "data_lm" / "src-gen.txt"),
        "-verbose",
        "-batch_size",
        "1",
        "-beam_size",
        "10",
        "-ban_unk_token",
        "-length_penalty",
        "none",
    )
    assert_matches_golden(output, DATA / "data_lm" / "gen-beam-sol.txt")


def test_lm_sampling_at_zero_temperature_matches_the_reference(tmp_path):
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model_lm"),
        "-src",
        str(DATA / "data_lm" / "src-gen.txt"),
        "-verbose",
        "-batch_size",
        "1",
        "-beam_size",
        "1",
        "-seed",
        "1",
        "-top_k",
        "-1",
        "-temperature",
        "0.0001",
        "-ban_unk_token",
        "-length_penalty",
        "none",
    )
    assert_matches_golden(output, DATA / "data_lm" / "gen-sampling-sol.txt")


def test_lm_nucleus_sampling_matches_the_reference(tmp_path):
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model_lm"),
        "-src",
        str(DATA / "data_lm" / "src-gen.txt"),
        "-verbose",
        "-batch_size",
        "1",
        "-beam_size",
        "1",
        "-seed",
        "3",
        "-top_k",
        "-1",
        "-top_p",
        "0.95",
        "-temperature",
        "1",
        "-ban_unk_token",
        "-length_penalty",
        "none",
    )
    assert_matches_golden(output, torch_major_golden("gen-nucleus-sampling"))


def test_lm_multi_beam_sampling_matches_the_reference(tmp_path):
    output = predict_output(
        tmp_path / "hyp.txt",
        "-model_path",
        str(ROOT / "tests" / "test_model_lm"),
        "-src",
        str(DATA / "data_lm" / "src-gen.txt"),
        "-verbose",
        "-batch_size",
        "1",
        "-beam_size",
        "10",
        "-seed",
        "2",
        "-top_k",
        "50",
        "-top_p",
        "0.95",
        "-temperature",
        "1",
        "-length_penalty",
        "avg",
        "-ban_unk_token",
        "-min_length",
        "5",
    )
    assert_matches_golden(output, torch_major_golden("gen-sampling-beams"))
