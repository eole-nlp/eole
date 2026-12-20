"""The CPU quickstart journey, end to end.

This module is the single implementation of the WMT17 smoke that the PR
workflow used to run as two hand-written shell blocks (the lint job and the
minimal-install job). It learns the recipe's BPE codes, builds the shared
vocabulary, trains the 600-step tiny transformer, predicts the test set and
scores the output with sacrebleu, using the recipe's own config file. The
whole journey runs in seconds on the bundled 16-sentence corpus, so it is
part of the regular CPU suite.

The ``eole`` commands run in fresh subprocesses through the console script
of the running environment (see ``tests/journey_utils``), and the test is
marked ``cpu_journey`` so the GPU suite can skip this CPU-only journey.
"""

import io
import json
import subprocess
import sys

import pytest
import sacrebleu
from subword_nmt.learn_bpe import learn_bpe

from tests.journey_utils import ROOT, journey_environment, run_eole

SMOKE = ROOT / "recipes/wmt17"
SMOKE_CONFIG = SMOKE / "smoke.yaml"

pytestmark = pytest.mark.cpu_journey

# The 600-step run is deterministic (seed 42 in the smoke config) and scores
# around BLEU 25 on the two-sentence test set; the floor only has to catch a
# broken pipeline, not measure quality.
MIN_BLEU = 10.0


def test_wmt17_quickstart_trains_predicts_and_scores(tmp_path):
    run_dir = tmp_path / "wmt17-run"
    run_dir.mkdir()
    environment = journey_environment(WMT17_RUN=str(run_dir))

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

    # Exercise the installed Python API outside the source tree, with the
    # same trained model and beam settings as the CLI above.
    script = """
import json
import sys
from pathlib import Path
from eole import TranslationPipeline

sources = Path(sys.argv[2]).read_text().splitlines()
with TranslationPipeline(sys.argv[1], beam_size=2, batch_size=2, max_tokens=20) as pipeline:
    results = pipeline.translate_batch(sources)
    assert [r.source for r in results] == sources
    Path("python.json").write_text(json.dumps([r.translation for r in results]))
with TranslationPipeline(sys.argv[1], max_tokens=1) as pipeline:
    try:
        pipeline.translate(sources[0])
    except ValueError as exc:
        assert "max_tokens" in str(exc)
    else:
        raise AssertionError("Truncated output was returned as a complete translation")
"""
    subprocess.run(
        [sys.executable, "-c", script, str(run_dir / "model/step_600"), str(SMOKE / "smoke/test.en")],
        env=environment,
        cwd=run_dir,
        check=True,
    )
    assert json.loads((run_dir / "python.json").read_text()) == outputs
