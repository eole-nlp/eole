from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eole.config.inference import InferenceConfig
from eole.config.models import TransformerModelConfig
from eole.config.data import NestedAllTransformsConfig
from eole.training.validation import ScoringPreparator


@pytest.mark.parametrize("ratio", [0, 3.5])
def test_text_validation_preserves_inference_settings(tmp_path, monkeypatch, ratio):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    corpus = tmp_path / "valid.txt"
    corpus.write_text("example\n", encoding="utf-8")
    config = SimpleNamespace(
        dump_preds=None,
        model=TransformerModelConfig(),
        training=SimpleNamespace(get_model_path=lambda: str(tmp_path), compute_dtype="fp32", num_workers=2),
        data={"valid": SimpleNamespace(path_src=str(corpus), path_tgt=str(corpus))},
        share_vocab=False,
        transforms=[],
        transforms_configs=NestedAllTransformsConfig(),
        inference=InferenceConfig(max_length=256, max_length_ratio=ratio, language="fr", task="translate"),
    )

    with patch("eole.training.validation.Translator") as translator, patch(
        "eole.training.validation.build_dynamic_dataset_iter"
    ):
        translator.return_value._predict.return_value = (None, None, [])
        ScoringPreparator({}, config).translate(model=None, gpu_rank=-1, step=1)

    predict_config = translator.call_args.args[2]
    assert predict_config.max_length_ratio == ratio
    assert predict_config.max_length == 256
    assert (predict_config.language, predict_config.task) == ("fr", "translate")
    assert translator.call_args.kwargs["prepare_projections"] is False
    assert config.training.num_workers == 2
