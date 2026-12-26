import pytest
import torch

from eole.modules.attention.rmsnorm import RMSNorm, GemmaRMSNorm
from eole.training.rollout import cached_group


class Decoder:
    cache_seqlens = None

    def _init_cache(self, emb, mask):
        self.cache_seqlens = 0

    def _extend_cache(self, **kwargs):
        pass

    def _disable_cache(self):
        self.cache_seqlens = None


class Policy:
    decoder = Decoder()
    tgt_emb = torch.nn.Identity()
    generator = torch.nn.Identity()

    def __call__(self, ids, lengths_placeholder, lengths, step):
        assert step == self.decoder.cache_seqlens
        self.decoder.cache_seqlens += ids.size(1)
        scores = torch.zeros(2, 1, 5)
        scores[:, :, 0] = 50
        scores[0, :, 1] = 10
        scores[1, :, 2 if step == 0 else 1] = 10
        return scores, None, None


def test_cache_ragged_eos_and_cleanup():
    model = Policy()
    rows = cached_group(model, torch.tensor([2, 3]), 2, 0, 1, 4, greedy=True)
    assert [row.tolist() for row, _ in rows] == [[1], [2, 1]]
    for row, lp in rows:
        assert lp.shape == row.shape
        assert (lp > -0.01).all()
    assert model.decoder.cache_seqlens is None
    model.generator = None
    with pytest.raises(TypeError):
        cached_group(model, torch.tensor([2, 3]), 2, 0, 1, 4)
    assert model.decoder.cache_seqlens is None


@pytest.mark.parametrize("layer", [RMSNorm, GemmaRMSNorm])
def test_eval_rescoring_preserves_gradients(layer):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = layer(128).to(device).eval()
    x = torch.randn(2, 3, 128, device=device, requires_grad=True)
    norm(x).sum().backward()
    assert x.grad.abs().sum() > 0 and norm.weight.grad.abs().sum() > 0


def test_left_padded_prompts_use_prefix_width_for_decode():
    model = Policy()
    ids = torch.tensor([[0, 0, 2], [2, 3, 4]])
    rows = cached_group(model, ids, 2, 0, 1, 4, greedy=True)
    assert [row.tolist() for row, _ in rows] == [[1], [2, 1]]
