import torch
from eole.training.completion import score_completions


class Toy(torch.nn.Embedding):
    def forward(self, x, tgt, lengths):
        return super().forward(x), None, None

    def generator(self, x):
        return x


def test_conditional_alignment():
    model = Toy(6, 6)
    p = [torch.tensor([2, 3]), torch.tensor([4])]
    r = [torch.tensor([4, 1]), torch.tensor([1])]
    out = score_completions(model, p, r, 0)
    lp = model.weight.log_softmax(-1)
    expected = torch.stack([lp[3, 4] + lp[4, 1], lp[4, 1]])
    torch.testing.assert_close(out["sequence_log_probs"], expected)
    assert out["padding_mask"].tolist() == [[True, True], [True, False]]
    out["sequence_log_probs"].sum().backward()
    assert not model.weight.grad[2].any()
