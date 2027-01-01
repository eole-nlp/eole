"""Run from the pinned 0.7.5 checkout, first with its source and then with the installed candidate."""

import json
import os
import sys
from pathlib import Path

import pytest

import eole


def check_candidate(run):
    from eole import api
    from eole.data.documents import Document
    from eole.predict.engine import InferenceEnginePY
    from eole.training.optimizers import Optimizer

    assert Path(eole.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert all(callable(symbol) for symbol in (Document, InferenceEnginePY, Optimizer))
    for name in ("TrainingPipeline", "TrainingProgress", "TrainingResult", "TranslationPipeline", "TranslationResult"):
        assert getattr(eole, name) is getattr(api, name)
    assert callable(api.translate_subtitles) and callable(api.TranslatedDocument)

    checkpoint = run / "model/step_600"
    sources = Path("recipes/wmt17/smoke/test.en").read_text().splitlines()
    with api.TranslationPipeline(checkpoint, beam_size=2, batch_size=2, max_tokens=20) as pipeline:
        results = pipeline.translate_batch(sources)
    assert [r.translation for r in results] == json.loads((run / "python.json").read_text())

    os.environ["WMT17_RUN"] = str(run)
    recipe = "recipes/wmt17/smoke.yaml"
    changed = api.TrainingPipeline.from_yaml(recipe, overrides={"training": {"learning_rate": 0.01}})
    with pytest.raises(ValueError, match="unchanged training"):
        changed.resume(checkpoint, mode="exact", train_steps=601)

    trainer = api.TrainingPipeline.from_yaml(recipe)
    steps = []
    result = trainer.resume(
        checkpoint, mode="exact", train_steps=601, on_progress=lambda event: steps.append(event.step)
    )
    assert steps == [601], steps
    assert result.step == 601 and result.checkpoint is not None
    assert (result.checkpoint / "optimizer.pt").is_file()


if __name__ == "__main__":
    root = Path(sys.argv[2]).resolve()
    if sys.argv[1] == "prepare":
        from tests.test_quickstart import test_wmt17_quickstart_trains_predicts_and_scores

        assert Path(eole.__file__).resolve().parent == Path.cwd() / "eole"
        assert eole.__version__ == "0.7.5"
        test_wmt17_quickstart_trains_predicts_and_scores(root)
    else:
        check_candidate(root / "wmt17-run")
