"""The CPU quickstart journey, end to end.

This module is the single implementation of the WMT17 smoke that the PR
workflow used to run as two hand-written shell blocks (the lint job and the
minimal-install job). It learns the recipe's BPE codes, builds the shared
vocabulary, trains the 600-step tiny transformer, predicts the test set and
scores the output with sacrebleu, using the recipe's own config file. The
whole journey runs in seconds on the bundled 16-sentence corpus, so it is
part of the regular CPU suite.

It is marked ``quickstart`` so the GPU suite can skip this CPU-only journey,
and the minimal-install CI job selects it explicitly to prove the journey
works with the lean core install alone.
"""

import io
import sys
from pathlib import Path

import pytest
import sacrebleu
from subword_nmt.learn_bpe import learn_bpe

from eole.bin.main import main

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "recipes/wmt17"
SMOKE_CONFIG = SMOKE / "smoke.yaml"

pytestmark = pytest.mark.quickstart

# The 600-step run is deterministic (seed 42 in the smoke config) and scores
# around BLEU 25 on the two-sentence test set; the floor only has to catch a
# broken pipeline, not measure quality.
MIN_BLEU = 10.0


def run_cli(monkeypatch, *args):
    """Run one ``eole`` command in-process, exactly as typed on the CLI."""
    monkeypatch.setattr(sys, "argv", ["eole", *args])
    main()


def test_wmt17_quickstart_trains_predicts_and_scores(tmp_path, monkeypatch):
    run_dir = tmp_path / "wmt17-run"
    run_dir.mkdir()
    monkeypatch.setenv("WMT17_RUN", str(run_dir))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("EOLE_TORCH_COMPILE", "0")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    corpus = (SMOKE / "smoke/train.en").read_text() + (SMOKE / "smoke/train.de").read_text()
    with (run_dir / "codes").open("w") as codes:
        learn_bpe(io.StringIO(corpus), codes, 64)

    run_cli(monkeypatch, "build_vocab", "-c", str(SMOKE_CONFIG), "--n_sample", "-1", "--num_threads", "1")
    run_cli(monkeypatch, "train", "-c", str(SMOKE_CONFIG))

    hypothesis = run_dir / "test.hyp.de"
    run_cli(
        monkeypatch,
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
