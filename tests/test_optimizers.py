import unittest
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from eole.config.training import TrainingConfig
from eole.training.optimizers import Optimizer, build_torch_optimizer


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


class TestMuon(unittest.TestCase):
    def test_partition_and_resume(self):
        config = SimpleNamespace(
            optim="muon",
            learning_rate=0.01,
            adam_beta1=0.9,
            adam_beta2=0.998,
            adam_eps=1e-8,
            weight_decay=0.0,
            use_amp=False,
        )
        for tied in (True, False):
            model = nn.Sequential(nn.Embedding(8, 4), nn.Linear(4, 4), nn.LayerNorm(4))
            model.add_module("generator", nn.Linear(4, 8))
            if tied:
                model.generator.weight = model[0].weight
            model.generator.bias.requires_grad_(False)
            optimizer = build_torch_optimizer(model, config)
            muon, adam = optimizer.optimizers
            self.assertIsInstance(muon, torch.optim.Muon)
            self.assertIsInstance(adam, torch.optim.AdamW)
            self.assertEqual(muon.param_groups[0]["params"], [model[1].weight])
            expected = {p for p in model.parameters() if p.requires_grad}
            self.assertCountEqual(adam.param_groups[0]["params"], expected - {model[1].weight})
            model(torch.tensor([1, 2])).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            restored = build_torch_optimizer(model, config)
            restored.load_state_dict(optimizer.state_dict())
            self.assertEqual(set(restored.state), expected)

    def test_kahan_precision_selection(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for amp in (True, False):
                cfg = TrainingConfig(optim="muon", compute_dtype=dtype, use_amp=amp)
                model = nn.Linear(8, 8, dtype=dtype)
                opt = build_torch_optimizer(model, cfg)
                model.weight.grad = torch.randn_like(model.weight)
                opt.step()
                active = not amp and dtype != torch.float32
                self.assertEqual("kahan_comp" in opt.state[model.weight], active)
                self.assertEqual(type(opt.optimizers[0]) is torch.optim.Muon, not active)
                self.assertIsInstance(opt.optimizers[1], torch.optim.AdamW)
                self.assertNotIn(model.bias, opt.state)

    def test_compensated_updates_and_resume(self):
        generator = torch.Generator().manual_seed(42)
        for dtype in (torch.bfloat16, torch.float16):
            config = TrainingConfig(
                optim="muon", learning_rate=0.001, weight_decay=0, use_amp=False, compute_dtype=dtype
            )
            model = nn.Linear(8, 16, bias=False, dtype=dtype)
            p = model.weight
            nn.init.ones_(p)
            opt = build_torch_optimizer(model, config)
            ref = nn.Parameter(torch.zeros_like(p))
            native = torch.optim.Muon([ref], lr=0.001, weight_decay=0, adjust_lr_fn="match_rms_adamw")
            expected = torch.ones_like(p)
            residual = torch.zeros_like(p)
            grad = torch.randn(p.shape, dtype=dtype, generator=generator)
            for i in range(32):
                p.grad = ref.grad = grad.clone()
                # Native Muon applied to the residual preserves fused add rounding.
                with torch.no_grad():
                    ref.copy_(residual)
                native.step()
                residual.copy_(ref.detach())
                previous = expected.clone()
                expected.add_(residual)
                residual.add_(previous.sub_(expected))
                opt.step()
                self.assertTrue(torch.equal(p, expected))
                self.assertTrue(torch.equal(p.grad, grad))
                self.assertTrue(torch.equal(opt.state[p]["kahan_comp"], residual))
                self.assertTrue(torch.equal(opt.state[p]["momentum_buffer"], native.state[ref]["momentum_buffer"]))
                if i == 12:
                    saved = deepcopy(opt.state_dict())
                    opt = build_torch_optimizer(model, config)
                    opt.load_state_dict(saved)
            self.assertTrue((p != 1).any())

    def test_native_checkpoint_and_fp32_exception(self):
        model = nn.Sequential(nn.Linear(4, 4, bias=False, dtype=torch.bfloat16), nn.Linear(4, 4, bias=False))
        cfg = TrainingConfig(optim="muon", compute_dtype="bf16", use_amp=True)
        native = build_torch_optimizer(model, cfg)
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        native.step()
        cfg.use_amp = False
        opt = build_torch_optimizer(model, cfg)
        opt.load_state_dict(native.state_dict())
        opt.step()
        self.assertIn("kahan_comp", opt.state[model[0].weight])
        self.assertNotIn("kahan_comp", opt.state[model[1].weight])


@pytest.mark.parametrize("limit,amp", [(1.0, False), (1.0, True), (0.0, False)])
def test_muon_global_clipping(limit, amp):
    model = nn.Linear(2, 1)
    cfg = TrainingConfig(optim="muon", use_amp=amp)
    opt = Optimizer(build_torch_optimizer(model, cfg), 0.01, max_grad_norm=limit, use_amp=amp)
    if amp:
        opt._scaler = torch.amp.GradScaler("cpu", init_scale=8)
    opt.backward(3 * model.weight[0, 0] + 4 * model.bias[0])
    opt.step()
    # Both groups must use the same coefficient, computed after AMP unscaling.
    expected = torch.tensor([3.0, 4.0])
    if limit:
        expected /= 5
    torch.testing.assert_close(torch.stack([model.weight.grad[0, 0], model.bias.grad[0]]), expected)


def test_global_clipping_sparse_and_dense():
    model = nn.Sequential(nn.Embedding(4, 1, sparse=True), nn.Linear(1, 1))
    cfg = TrainingConfig(optim="sparseadam", use_amp=True)
    opt = Optimizer(build_torch_optimizer(model, cfg), 0.01, max_grad_norm=1)
    # Duplicate indices contribute as a single summed row. The dense weight is unused.
    opt.backward(1.5 * model[0](torch.tensor([1, 1])).sum() + 4 * model[1].bias[0])
    opt.step()
    assert model[0].weight.grad.is_sparse
    torch.testing.assert_close(model[0].weight.grad.coalesce().values(), torch.tensor([[0.6]]))
    torch.testing.assert_close(model[1].bias.grad, torch.tensor([0.8]))


def test_single_optimizer_clips_like_pytorch():
    model = nn.Linear(2, 1)
    reference = deepcopy(model)
    opt = Optimizer(torch.optim.SGD(model.parameters(), lr=0.1), 0.1, max_grad_norm=1.0)
    baseline = torch.optim.SGD(reference.parameters(), lr=0.1)
    x = torch.tensor([[3.0, 4.0]])
    opt.backward(model(x).sum())
    opt.step()
    reference(x).sum().backward()
    nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    baseline.step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
