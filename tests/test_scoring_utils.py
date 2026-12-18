from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eole.config.inference import InferenceConfig
from eole.config.models import TransformerModelConfig
from eole.config.data import NestedAllTransformsConfig
from eole.utils.scoring_utils import ScoringPreparator


@pytest.mark.parametrize("ratio", [0, 3.5])
def test_validation_forwards_max_length_ratio(tmp_path, monkeypatch, ratio):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path))
    corpus = tmp_path / "valid.txt"
    corpus.write_text("example\n", encoding="utf-8")
    config = SimpleNamespace(
        dump_preds=None,
        model=TransformerModelConfig(),
        training=SimpleNamespace(get_model_path=lambda: str(tmp_path), compute_dtype="fp32"),
        data={"valid": SimpleNamespace(path_src=str(corpus), path_tgt=str(corpus))},
        share_vocab=False,
        transforms=[],
        transforms_configs=NestedAllTransformsConfig(),
        inference=InferenceConfig(max_length=256, max_length_ratio=ratio),
    )

    with patch("eole.utils.scoring_utils.Translator") as translator, patch(
        "eole.utils.scoring_utils.build_dynamic_dataset_iter"
    ):
        translator.return_value._predict.return_value = (None, None, [])
        ScoringPreparator({}, config).translate(model=None, gpu_rank=-1, step=1)

    predict_config = translator.call_args.args[2]
    assert predict_config.max_length_ratio == ratio
    assert predict_config.max_length == 256
