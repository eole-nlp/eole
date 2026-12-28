from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from eole.models import model
from eole.training.loss import LossCompute


@pytest.mark.parametrize("kind,expected", [("average", 3.0), ("last_token", 4.0)])
def test_encoder_decoder_estimator(kind, expected, monkeypatch):
    config = SimpleNamespace(
        decoder=SimpleNamespace(hidden_size=1), share_embeddings=False, add_estimator=True, estimator_type=kind
    )
    embedding = Mock(word_padding_idx=0)
    decoder = Mock(return_value=(torch.tensor([[[9.0], [2.0], [4.0]]]), {}))
    monkeypatch.setattr(model, "build_src_emb", Mock(return_value=embedding))
    monkeypatch.setattr(model, "build_tgt_emb", Mock(return_value=embedding))
    monkeypatch.setattr(model, "build_encoder", Mock(return_value=Mock(return_value=(None, None))))
    monkeypatch.setattr(model, "build_decoder", Mock(return_value=decoder))
    network = model.EncoderDecoderModel.build_blocks(config, {})
    network.estimator = torch.nn.Identity()
    tokens = torch.tensor([[0, 1, 2, 3]])
    assert network(tokens, tokens, None).estim.item() == expected


def test_attention_entropy_warns_for_invalid_aggregation():
    config = SimpleNamespace(log_attention_entropy=True, attention_entropy_aggregation="invalid")
    with patch("eole.training.loss.logger.warning") as warning:
        assert LossCompute._compute_attention_entropy(config, {"std": torch.ones(1, 1, 1)}) == 0.0
    warning.assert_called_once()


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_attention_entropy_propagates_unexpected_failure(error):
    config = SimpleNamespace(log_attention_entropy=True)
    with patch("eole.training.loss.compute_batch_attention_entropy", side_effect=error("bad shape")):
        with pytest.raises(error, match="bad shape"):
            LossCompute._compute_attention_entropy(config, {"std": torch.ones(1, 1, 1)})


@pytest.mark.parametrize(
    "error", [torch.cuda.OutOfMemoryError("allocation failed"), RuntimeError("CUDA out of memory")]
)
def test_training_recovers_only_from_cuda_oom(error):
    from eole.training.trainer import BatchProcessor

    processor = BatchProcessor(None, None, Mock(training_step=1), 1, "data_parallel", False, False, 0, 1)
    batch = dict(src=None, tgt=None, srclen=torch.tensor([1]), images=None, prefix_len=None)
    stats = SimpleNamespace(n_src_tokens=0)
    with patch.object(processor, "_compute_loss", side_effect=error), patch("eole.training.trainer.clear_gpu_cache"):
        assert not processor.process_batch(batch, 1, 1, stats, stats)
    with patch.object(processor, "_compute_loss", side_effect=ValueError("CUDA out of memory")):
        with pytest.raises(ValueError):
            processor.process_batch(batch, 1, 1, stats, stats)


@pytest.mark.parametrize("shift", [0, 1], ids=["decoder-only", "encoder-decoder"])
def test_supervised_loss_and_gradients(shift):
    targets = torch.tensor([[2, 1, 0]])
    batch = {
        "tgt": torch.cat([torch.tensor([[3]]), targets], dim=1) if shift else targets,
        "srclen": [3],
        "cid": ["train"],
        "cid_line_number": [0],
    }
    hidden = torch.randn(1, 3, 5, requires_grad=True)
    projection = torch.nn.Linear(5, 4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1, reduction="sum")
    compute = LossCompute(criterion, projection, tgt_shift_index=shift, vocabs={"specials": {}})
    loss, stats, _ = compute(batch, hidden, {})
    expected = criterion(projection(hidden[0, :2]), targets[0, :2])
    inputs = (hidden, *projection.parameters())
    assert stats.n_tokens == 2
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, inputs), torch.autograd.grad(expected, inputs))
