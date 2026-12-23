"""Group-relative policy optimization for text decoders."""

import torch

from eole.training.rollout import cached_group, split_examples
from eole.training.completion import score_completions
from eole.training.trainer_rl import RLTrainer
from eole.utils.misc import get_autocast
from eole.utils.statistics import Statistics


def advantages(rewards, size):
    groups = rewards.float().reshape(-1, size)
    if not groups.isfinite().all():
        raise ValueError("Nonfinite reward")
    scale = groups.std(dim=1, unbiased=False, keepdim=True)
    return ((groups - groups.mean(1, keepdim=True)) / scale.clamp_min(1e-8)).flatten()


def clipped_loss(current, old, mask, advantage, clip, reference=None, beta=0):
    ratio = (current - old.detach()).exp()
    weight = advantage.detach()[:, None]
    loss = -torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
    if beta:
        delta = reference.detach() - current
        loss = loss + beta * (delta.expm1() - delta)
    return (loss.masked_fill(~mask, 0).sum(1) / mask.sum(1)).mean()


class GRPOTrainer(RLTrainer):
    replica = None

    def _generate(self, prompts, pad, eos):
        width = self.config.rl_rollout_batch_size
        self.behavior = None
        if width == 1:
            return super()._generate(prompts, pad, eos)
        model = self.replica if self.replica is not None else self.model
        device = next(model.parameters()).device
        size = self.config.rl_num_rollouts
        rows = []
        with torch.cuda.device(device) if device.type == "cuda" else torch.no_grad():
            for i in range(0, len(prompts), size):
                p = prompts[i].to(device)
                for j in range(0, size, width):
                    rows.extend(cached_group(model, p, min(width, size - j), pad, eos, self.config.rl_gen_max_length))
        self.behavior = [lp.to(prompts[0].device) for _, lp in rows]
        return [row.to(prompts[0].device) for row, _ in rows]

    def _accum_batches(self, iterator):
        for batches, count in super()._accum_batches(iterator):
            self.samples = None
            for _ in range(self.config.rl_updates_per_group):
                yield batches, count

    def _score(self, model, prompts, answers):
        return score_completions(model, prompts, answers, self.rl_loss_compute.padding_idx, exclude_pad=True)

    @torch.no_grad()
    def _collect(self, batches):
        if self.replica is not None:
            self.replica.load_state_dict(self.model.state_dict())
        chunks = []
        size = self.config.rl_score_batch_size
        for batch in batches:
            prompts, answers, rewards = self._rollout(batch)
            adv = advantages(rewards, self.config.rl_num_rollouts)
            for i in range(0, len(prompts), size):
                sl = slice(i, i + size)
                p, a = prompts[sl], answers[sl]
                if self.behavior is None:
                    old = self._score(self.model, p, a)["token_log_probs"]
                else:
                    old = torch.nn.utils.rnn.pad_sequence(self.behavior[sl], batch_first=True)
                ref = None
                if self.reference_model is not None:
                    device = next(self.reference_model.parameters()).device
                    with torch.cuda.device(device) if device.type == "cuda" else torch.no_grad():
                        ref = self._score(self.reference_model, [x.to(device) for x in p], [x.to(device) for x in a])[
                            "token_log_probs"
                        ].to(old.device)
                chunks.append((p, a, rewards[sl], adv[sl], old, ref))
        return chunks

    def _train_step(self, batches, normalization, total_stats, report_stats, step=0):
        self.optim.zero_grad(set_to_none=True)
        training = self.model.training
        self.model.eval()
        try:
            if self.samples is None:
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    self.samples = self._collect(batches)
            rewards = torch.cat([chunk[2] for chunk in self.samples])
            groups = rewards.reshape(-1, self.config.rl_num_rollouts)
            metrics = dict(
                reward=rewards.mean().item(),
                flat_groups=(groups.std(1, unbiased=False) == 0).float().mean().item(),
                grpo_loss=0.0,
            )
            for prompts, answers, _, adv, old, ref in self.samples:
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    out = self._score(self.model, prompts, answers)
                    loss = clipped_loss(
                        out["token_log_probs"],
                        old,
                        out["padding_mask"],
                        adv,
                        self.config.rl_clip,
                        ref,
                        self.config.rl_kl_coef,
                    )
                portion = len(prompts) / len(rewards)
                self.optim.backward(loss * portion)
                metrics["grpo_loss"] += loss.item() * portion
            if self.config.rl_sft_coef:
                metrics["gold_nll"] = self._backward_gold(batches)
            stats = Statistics(
                loss=(metrics["grpo_loss"] + self.config.rl_sft_coef * metrics.get("gold_nll", 0.0)) * len(rewards),
                n_sents=len(rewards),
                n_batchs=1,
                n_tokens=sum(len(a) for chunk in self.samples for a in chunk[1]),
                computed_metrics=metrics,
            )
            total_stats.update(stats)
            report_stats.update(stats)
        finally:
            self.model.train(training)
        self.gradient_synchronizer.synchronize()
        self.optim.step()

    def _backward_gold(self, batches):
        """Normalize over gold tokens across accumulated batches, once per prompt."""
        examples = [split_examples(batch, self.rl_loss_compute.padding_idx) for batch in batches]
        count = sum(len(r) for _, refs in examples for r in refs)
        size = self.config.rl_score_batch_size
        total = 0.0
        for prompts, refs in examples:
            for start in range(0, len(refs), size):
                sl = slice(start, start + size)
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    out = self._score(self.model, prompts[sl], refs[sl])
                    nll = -out["sequence_log_probs"].sum() / count
                self.optim.backward(self.config.rl_sft_coef * nll)
                total += nll.item()
        return total
