"""Decoder-only pretraining targets are shifted before reaching the trainer."""

from types import SimpleNamespace

import torch

from eole.training.trainer import Trainer


def test_decoder_only_token_normalization():
    trainer = object.__new__(Trainer)
    trainer.config = SimpleNamespace(normalization="tokens", zero_out_prompt_loss=False)
    trainer.accum_count_scheduler = SimpleNamespace(current_value=2)
    trainer.batch_objective = None
    trainer.train_loss = SimpleNamespace(tgt_shift_index=0, padding_idx=7)
    short = {"tgt": torch.tensor([[2, 0]])}  # one predicted token plus EOS
    padded = {"tgt": torch.tensor([[3, 0, 7], [5, 6, 0]])}
    batches = [(short, 0), (padded, 0), (short, 1)]
    assert [count for _, count in trainer._accum_batches(batches)] == [7, 2]
