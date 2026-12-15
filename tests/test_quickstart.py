"""The CPU quickstart journey, end to end.

This module is the single implementation of the WMT17 smoke that the PR
workflow used to run as two hand-written shell blocks (the lint job and the
minimal-install job). It learns the recipe's BPE codes, builds the shared
vocabulary, trains the 600-step tiny transformer, predicts the test set and
scores the output with sacrebleu, using the recipe's own config file. The
whole journey runs in seconds on the bundled 16-sentence corpus, so it is
part of the regular CPU suite.

The ``eole`` commands run in fresh subprocesses through the console script
of the running environment, not in-process: the minimal-install CI job must
exercise the package installed in its virtual environment (an in-process
call would import the repository checkout and never touch it), and the
threading and compile environment variables only take effect when set
before Eole and PyTorch initialize. The test is marked ``quickstart`` so
the GPU suite can skip this CPU-only journey.
"""

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import sacrebleu
from subword_nmt.learn_bpe import learn_bpe

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "recipes/wmt17"
SMOKE_CONFIG = SMOKE / "smoke.yaml"

pytestmark = pytest.mark.quickstart

# The 600-step run is deterministic (seed 42 in the smoke config) and scores
# around BLEU 25 on the two-sentence test set; the floor only has to catch a
# broken pipeline, not measure quality.
MIN_BLEU = 10.0


def eole_executable():
    """The ``eole`` console script of the environment running the tests."""
    sibling = Path(sys.executable).with_name("eole")
    if sibling.is_file():
        return str(sibling)
    on_path = shutil.which("eole")
    if on_path:
        return on_path
    pytest.fail("no `eole` console script found next to the running python or on PATH")


def run_eole(environment, *args):
    """Run one ``eole`` command in a fresh process, failing with its output.

    The commands run from the repository root because the recipe's config
    locates its corpus files relative to it, and through the console script
    so the package of the running environment is the one under test: a
    script's import path starts at its own directory, never at the cwd.
    """
    result = subprocess.run(
        [eole_executable(), *args],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(
            f"`eole {' '.join(args)}` failed with status {result.returncode}:\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )


def test_wmt17_quickstart_trains_predicts_and_scores(tmp_path):
    run_dir = tmp_path / "wmt17-run"
    run_dir.mkdir()
    # Fresh subprocesses read these before Eole or PyTorch initialize, which
    # is the only time the compile and threading variables take effect.
    environment = {
        **os.environ,
        "WMT17_RUN": str(run_dir),
        "CUDA_VISIBLE_DEVICES": "",
        "EOLE_TORCH_COMPILE": "0",
        "OMP_NUM_THREADS": "4",
    }

    corpus = (SMOKE / "smoke/train.en").read_text() + (SMOKE / "smoke/train.de").read_text()
    with (run_dir / "codes").open("w") as codes:
        learn_bpe(io.StringIO(corpus), codes, 64)

    run_eole(environment, "build_vocab", "-c", str(SMOKE_CONFIG), "--n_sample", "-1", "--num_threads", "1")
    run_eole(environment, "train", "-c", str(SMOKE_CONFIG))

    hypothesis = run_dir / "test.hyp.de"
    run_eole(
        environment,
        "predict",
        "--model_path",
        str(run_dir / "model/step_600"),
        "--src",
        str(SMOKE / "smoke/test.en"),
        "--output",
        str(hypothesis),
        "--beam_size",
        "2",
        "--max_length",
        "20",
        "--compute_dtype",
        "fp32",
    )

    references = (SMOKE / "smoke/test.de").read_text().splitlines()
    outputs = hypothesis.read_text().splitlines()
    assert len(outputs) == len(references), f"{len(outputs)} hypotheses for {len(references)} references"

    bleu = sacrebleu.BLEU(tokenize="none").corpus_score(outputs, [references])
    assert bleu.score > MIN_BLEU, f"BLEU {bleu.score} fell below the {MIN_BLEU} floor"
    chrf = sacrebleu.CHRF().corpus_score(outputs, [references])
    assert chrf.score > 0.0, f"chrF {chrf.score} did not compute"
