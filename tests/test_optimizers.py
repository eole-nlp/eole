import unittest
from types import SimpleNamespace

import torch
from torch import nn

from eole.utils.optimizers import build_torch_optimizer


class TestSparseAdam(unittest.TestCase):
    def check_step(self, model, expected):
        config = SimpleNamespace(
            optim="sparseadam", learning_rate=0.01, adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8, use_amp=True
        )
        optimizer = build_torch_optimizer(model, config)
        self.assertEqual([type(opt) for opt in optimizer.optimizers], expected)
        before = model[0].weight.detach().clone()
        model(torch.tensor([1, 2])).sum().backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model[0].weight))

    def test_tied_generator(self):
        model = nn.Sequential(nn.Embedding(8, 4, sparse=True), nn.Linear(4, 8, bias=False))
        model[1].weight = model[0].weight
        self.check_step(model, [torch.optim.Adam])

    def test_sparse_only(self):
        self.check_step(nn.Sequential(nn.Embedding(8, 4, sparse=True)), [torch.optim.SparseAdam])

    def test_dense_only(self):
        self.check_step(nn.Sequential(nn.Embedding(8, 4)), [torch.optim.Adam])

    def test_mixed(self):
        model = nn.Sequential(nn.Embedding(8, 4, sparse=True), nn.Linear(4, 8))
        self.check_step(model, [torch.optim.Adam, torch.optim.SparseAdam])
