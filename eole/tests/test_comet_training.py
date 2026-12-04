import unittest
from copy import deepcopy
from unittest.mock import Mock

import torch
from torch.nn import functional as F

from eole.comet_training import CometObjective, combined, sample_mode, training_batches
from eole.trainer import Trainer, TrainerConfig
from eole.utils import Statistics
from eole.utils.optimizers import Optimizer


class TestCometTraining(unittest.TestCase):
    def test_shared_trainer_matches_joint_head_update_with_accumulation(self):
        generator = torch.Generator().manual_seed(7)
        device = torch.device("cpu")
        head = torch.nn.Linear(4, 1)
        reference = deepcopy(head)
        weights = [0.12, 0.33, 0.33, 0.22]
        training = {}
        for mode, views in (("qe", 1), ("ref", 3)):
            cache = {
                "features": torch.rand(8, views, 4, generator=generator),
                "target": torch.rand(8, generator=generator),
                "penalty": torch.rand(8, generator=generator),
            }
            training[mode] = cache, [torch.tensor([[0, 1], [2, 3]])], [torch.tensor([[4, 5], [6, 7]])]

        objective = CometObjective(deepcopy(head), weights, combined, device)
        objective.validate = Mock(return_value=Statistics())
        saver = Mock()
        trainer = Trainer(
            head,
            train_loss=None,
            valid_loss=None,
            scoring_preparator=None,
            valid_scorers={},
            optim=Optimizer(torch.optim.AdamW(head.parameters(), lr=0.01), 0.01, max_grad_norm=1.0, use_amp=False),
            config=TrainerConfig(accum_count=[2], n_gpu=0, gpu_rank=-1),
            model_saver=saver,
            batch_objective=objective,
        )
        torch.manual_seed(9)
        trainer.train(training_batches(training, 2, seed=13), train_steps=1, valid_iter={}, valid_steps={1})

        optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
        torch.manual_seed(9)
        batches = training_batches(training, 2, seed=13)
        for _ in range(2):
            batch, _ = next(batches)
            for cache, pairs in batch.values():
                features, penalty, target = sample_mode(cache, pairs, device)
                scores = reference(features).squeeze(-1).clamp(max=1)
                if scores.shape[1] == 1:
                    regression = scores[:, 0] * sum(weights[:3])
                else:
                    regression = sum(scores[:, i] * weight for i, weight in enumerate(weights[:3]))
                preferred, other = (regression + penalty * weights[3])[:8].reshape(-1, 2).T
                pair_loss = F.softplus((other - preferred) / 0.12)
                raw = reference(features[-4:]).squeeze(-1)
                loss = (
                    0.65 * pair_loss[:2].mean()
                    + 0.35 * pair_loss[2:].mean()
                    + 0.5 * (raw - target[:, None]).square().mean()
                )
                (loss / 4).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        optimizer.step()

        torch.testing.assert_close(head.state_dict(), reference.state_dict())
        objective.validate.assert_called_once_with(head, {}, 1)
        saver.save.assert_called_once_with(1, moving_average=None)
