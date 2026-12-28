"""Generate and score an in-memory batch without loading a checkpoint."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eole.predict.generate_utils import generate_and_score, generate_from_batch


def test_generation_rebuilds_references_for_scoring():
    model = torch.nn.Linear(1, 1)
    batch = {"src": torch.tensor([[1]]), "srclen": [1], "tgt": torch.tensor([[0, 2, 3]])}

    def predict_batch(batch, attn_debug):
        assert not model.training and not torch.is_grad_enabled()
        return dict(
            batch=batch,
            predictions=[[torch.tensor([1, 3])]],
            scores=[[0.5]],
            estim=[[]],
            gold_score=[0],
            attention=[[]],
            alignment=[[]],
        )

    predictor = SimpleNamespace(
        model=model,
        predict_batch=predict_batch,
        vocabs={"tgt": SimpleNamespace(ids_to_tokens=["<s>", "answer", "reference", "</s>"])},
        n_best=1,
        replace_unk=False,
        phrase_table="",
        _tgt_eos_idx=[3],
        id_tokenization=False,
    )
    scorer = Mock()
    scorer.compute_score.return_value = [0.75]
    result = generate_and_score(predictor, batch, {"metric": {"scorer": scorer}}, return_token_ids=True)
    scorer.compute_score.assert_called_once_with(["answer"], ["reference"], None)
    assert result["rewards"] == {"metric": [0.75]}
    assert result["token_ids"][0][0].tolist() == [1, 3]
    assert model.training


@pytest.mark.parametrize("training", [True, False])
def test_prediction_error_preserves_model_mode(training):
    model = torch.nn.Linear(1, 1).train(training)
    predictor = SimpleNamespace(model=model, predict_batch=Mock(side_effect=RuntimeError("failed")))
    with pytest.raises(RuntimeError, match="failed"):
        generate_from_batch(predictor, {})
    assert model.training == training
