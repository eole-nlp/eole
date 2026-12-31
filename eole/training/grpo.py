"""Group-relative policy optimization for text decoders."""

import torch

from eole.training.rollout import cached_group, split_examples
from eole.training.completion import score_completions
from eole.training.trainer_rl import RLTrainer
from eole.utils.device import get_autocast
from eole.training.statistics import Statistics


def advantages(rewards, size):
    groups = rewards.float().reshape(-1, size)
    if not groups.isfinite().all():
        raise ValueError("Nonfinite reward")
    scale = groups.std(dim=1, unbiased=False, keepdim=True)
    return ((groups - groups.mean(1, keepdim=True)) / scale.clamp_min(1e-8)).flatten()


def first_success(rewards, size):
    """Mark the first full-reward sample of each group. Groups without one stay empty."""
    if not rewards.isfinite().all():
        raise ValueError("Nonfinite reward")
    hits = rewards.reshape(-1, size) >= 1
    return (hits & (hits.cumsum(1) == 1)).float().flatten()


def sampled_kl(current, reference, mask):
    """Mean sampled KL per completion, averaged over all policy samples."""
    delta = reference.detach() - current
    penalty = (delta.expm1() - delta).masked_fill(~mask, 0)
    return (penalty.sum(1) / mask.sum(1)).mean()


def filtered_loss(out, selected, accepted, portion, reference=None, beta=0):
    """Normalize imitation over accepted answers, KL over all answers."""
    mask = out["padding_mask"]
    nll = -out["sequence_log_probs"] / mask.sum(1)
    loss = (nll * selected).sum() / max(accepted, 1)
    if beta:
        loss = loss + beta * portion * sampled_kl(out["token_log_probs"], reference, mask)
    return loss


def clipped_loss(current, old, mask, advantage, clip, reference=None, beta=0):
    ratio = (current - old.detach()).exp()
    weight = advantage.detach()[:, None]
    loss = -torch.minimum(ratio * weight, ratio.clamp(1 - clip, 1 + clip) * weight)
    loss = (loss.masked_fill(~mask, 0).sum(1) / mask.sum(1)).mean()
    if beta:
        loss = loss + beta * sampled_kl(current, reference, mask)
    return loss


class GRPOTrainer(RLTrainer):
    replica = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counters = dict(
            collected_groups=0, generated_responses=0, schedule_steps=0, applied_updates=0, skipped_updates=0
        )
        self.collection_update = 0

    def _generate(self, prompts, pad, eos):
        width = self.config.rl_rollout_batch_size
        self.behavior = None
        if width == 1:
            return super()._generate(prompts, pad, eos)
        model = self.replica if self.replica is not None else self.model
        device = next(model.parameters()).device
        # Keep absolute positions independent of neighboring prompts. Restore the
        # original order before matching rewards and behavior scores to groups.
        buckets = {}
        for index, prompt in enumerate(prompts):
            buckets.setdefault(len(prompt), []).append(index)
        rows = [None] * len(prompts)
        with torch.cuda.device(device) if device.type == "cuda" else torch.no_grad():
            for indices in buckets.values():
                for start in range(0, len(indices), width):
                    part = indices[start : start + width]
                    chunk = [prompts[i] for i in part]
                    p = chunk[0] if all(x is chunk[0] for x in chunk) else torch.stack(chunk)
                    samples = cached_group(model, p.to(device), len(chunk), pad, eos, self.config.rl_gen_max_length)
                    for index, sample in zip(part, samples, strict=True):
                        rows[index] = sample
        self.behavior = [lp.to(prompts[0].device) for _, lp in rows]
        return [row.to(prompts[0].device) for row, _ in rows]

    def _accum_batches(self, iterator):
        for batches, count in super()._accum_batches(iterator):
            self.samples = None
            for index in range(self.config.rl_updates_per_group):
                self.collection_update = index + 1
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
            weigh = first_success if self.config.rl_group_objective == "filtered" else advantages
            adv = weigh(rewards, self.config.rl_num_rollouts)
            for i in range(0, len(prompts), size):
                sl = slice(i, i + size)
                p, a = prompts[sl], answers[sl]
                if self.config.rl_group_objective == "filtered":
                    old = None
                elif self.behavior is None:
                    old = self._score(self.model, p, a)["token_log_probs"]
                else:
                    old = torch.nn.utils.rnn.pad_sequence(self.behavior[sl], batch_first=True)
                ref = None
                if self.reference_model is not None:
                    device = next(self.reference_model.parameters()).device
                    with torch.cuda.device(device) if device.type == "cuda" else torch.no_grad():
                        ref = self._score(self.reference_model, [x.to(device) for x in p], [x.to(device) for x in a])[
                            "token_log_probs"
                        ].to(p[0].device)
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
            filtered = self.config.rl_group_objective == "filtered"
            local = not torch.distributed.is_initialized()
            # All ranks still run backward, including ranks with only flat groups.
            has_signal = bool(self.config.rl_kl_coef or self.config.rl_sft_coef)
            if not local and not has_signal:
                signal = torch.cat([chunk[3] for chunk in self.samples]).ne(0).any().int()
                torch.distributed.all_reduce(signal, op=torch.distributed.ReduceOp.MAX)
                has_signal = bool(signal)
            if filtered:
                accepted = sum(chunk[3].sum().item() for chunk in self.samples)
                metrics["accepted_groups"] = accepted / len(groups)
            for prompts, answers, _, adv, old, ref in self.samples:
                if local and not self.config.rl_kl_coef and not adv.any():
                    continue
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    out = self._score(self.model, prompts, answers)
                    if filtered:
                        loss = filtered_loss(
                            out, adv, accepted, len(prompts) / len(rewards), ref, self.config.rl_kl_coef
                        )
                    else:
                        loss = clipped_loss(
                            out["token_log_probs"],
                            old,
                            out["padding_mask"],
                            adv,
                            self.config.rl_clip,
                            ref,
                            self.config.rl_kl_coef,
                        )
                portion = 1 if filtered else len(prompts) / len(rewards)
                if local:
                    has_signal = True
                self.optim.backward(loss * portion)
                metrics["grpo_loss"] += loss.item() * portion
            weights = {"flat_groups": len(groups)}
            if filtered:
                weights["accepted_groups"] = len(groups)
            if self.config.rl_sft_coef:
                metrics["gold_nll"], weights["gold_nll"] = self._backward_gold(batches)
            stats = Statistics(
                loss=(metrics["grpo_loss"] + self.config.rl_sft_coef * metrics.get("gold_nll", 0.0)) * len(rewards),
                n_sents=len(rewards),
                n_batchs=1,
                n_tokens=sum(len(a) for chunk in self.samples for a in chunk[1]),
                computed_metrics=metrics,
                loss_units=len(rewards),
                metric_weights=weights,
            )
        finally:
            self.model.train(training)
        self.gradient_synchronizer.synchronize()
        if not has_signal:
            # Keep the prompt budget fixed without applying Adam momentum or weight decay.
            self.optim.advance_step()
            applied = False
        else:
            applied = self.optim.step_and_check()
        if self.collection_update == 1:
            self.counters["collected_groups"] += len(groups)
            self.counters["generated_responses"] += len(rewards)
        self.counters["schedule_steps"] += 1
        self.counters["applied_updates" if applied else "skipped_updates"] += 1
        # Cumulative gauges are copied after weighting the per-response means.
        stats.computed_metrics.update(self.counters)
        total_stats.update(stats)
        report_stats.update(stats)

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
        return total, count
