"""
RL trainer for on-policy RL fine-tuning methods (currently REINFORCE).

This subclasses :class:`eole.training.trainer.Trainer` and only overrides
``_train_step()`` (the extension point added by the RL-readiness
refactoring), reusing the outer loop for scheduling, validation,
checkpointing and reporting.

The per-step logic is:
  1. sample a rollout (generation) from the current policy for each prompt
     in the batch (:func:`eole.utils.generate_utils.generate_from_batch`);
  2. score the rollout with the configured reward scorer(s);
  3. recompute the log-probs of the sampled tokens under the current policy
     (:meth:`eole.models.model.BaseModel.compute_log_probs`) — this is what
     is differentiated through, as opposed to the (non-differentiable)
     generation step itself;
  4. optionally recompute the same log-probs under a frozen reference model
     for a KL penalty;
  5. turn (log-probs, reward) into a policy-gradient loss
     (:class:`eole.utils.rl_loss.REINFORCELossCompute`) and backward it.

Only REINFORCE is implemented. GRPO/PPO would subclass :class:`RLTrainer`
(e.g. to add a group-relative baseline or a clipped surrogate objective) and
reuse the same rollout/scoring plumbing; DPO would not use this trainer at
all since it trains on offline preference pairs rather than on-policy
rollouts.
"""

from typing import Any, Dict

import torch

import eole.utils
from eole.training.trainer import Trainer
from eole.training.completion import score_completions
from eole.training.rollout import generate, split_examples
from eole.utils.misc import get_autocast
from eole.utils.generate_utils import GenerationConfig, build_predictor_from_model, generate_from_batch


class RLTrainer(Trainer):
    """Trainer for on-policy RL fine-tuning (REINFORCE)."""

    def __init__(
        self,
        model,
        train_loss,
        valid_loss,
        scoring_preparator,
        valid_scorers,
        optim,
        config,
        n_gpu: int,
        gpu_rank: int,
        with_align: bool,
        rl_loss_compute,
        reward_scorers: Dict[str, Any],
        rl_reward_metric: str,
        vocabs,
        model_config,
        device_id: int = -1,
        rl_gen_config: GenerationConfig = None,
        reference_model=None,
        report_manager=None,
        model_saver=None,
        earlystopper=None,
        tokenizer=None,
    ):
        if model.is_decoder_only and tokenizer is None:
            raise ValueError("Decoder-only REINFORCE requires sft_tokenize with loss_on completion")
        self.tokenizer = tokenizer
        super().__init__(
            model=model,
            train_loss=train_loss,
            valid_loss=valid_loss,
            scoring_preparator=scoring_preparator,
            valid_scorers=valid_scorers,
            optim=optim,
            config=config,
            n_gpu=n_gpu,
            gpu_rank=gpu_rank,
            with_align=with_align,
            report_manager=report_manager,
            model_saver=model_saver,
            earlystopper=earlystopper,
        )
        self.rl_loss_compute = rl_loss_compute
        self.reward_scorers = reward_scorers
        self.rl_reward_metric = rl_reward_metric
        self.vocabs = vocabs
        self.model_config = model_config
        self.device_id = device_id
        self.rl_gen_config = rl_gen_config or GenerationConfig()
        self.reference_model = reference_model
        if self.reference_model is not None:
            self.reference_model.eval()
        self._predictor = None

    def _get_predictor(self):
        """Lazily build (and cache) the in-memory predictor used for rollouts.

        Built lazily so the model is fully initialized/placed on its device
        before the predictor wraps it.
        """
        if self._predictor is None:
            self._predictor = build_predictor_from_model(
                self.model,
                self.vocabs,
                self.model_config,
                device_id=self.device_id,
                gen_config=self.rl_gen_config,
            )
        return self._predictor

    def _train_step(self, batches, normalization, total_stats, report_stats, step=0):
        """Generate first so every microbatch uses the same update-wide baseline."""
        self.optim.zero_grad(set_to_none=True)
        training = self.model.training
        self.model.eval()
        try:
            with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                samples = [self._rollout(b) for b in batches]
                rewards = torch.cat([s[2] for s in samples]).float()
                if not rewards.isfinite().all():
                    raise ValueError("Nonfinite reward")
                baseline = rewards.mean() if len(rewards) > 1 and self.rl_loss_compute.baseline == "batch_mean" else 0
                aggregate = {"reward": rewards.mean().item(), "reward_std": rewards.std(unbiased=False).item()}
                for batch, (prompts, answers, reward) in zip(batches, samples):

                    def score(model):
                        if model.is_decoder_only:
                            return score_completions(
                                model, prompts, answers, self.rl_loss_compute.padding_idx, exclude_pad=True
                            )
                        return model.compute_log_probs(
                            batch["src"],
                            answers,
                            batch["srclen"],
                            images=batch.get("images"),
                            prefix_len=batch.get("prefix_len"),
                        )

                    ref = None
                    if self.reference_model is not None:
                        with torch.no_grad():
                            ref = score(self.reference_model)["token_log_probs"].float()
                    out = score(self.model)
                    loss, metrics = self.rl_loss_compute.compute_policy_loss(
                        out["token_log_probs"].float(), out["padding_mask"], reward, ref, baseline=baseline
                    )
                    self.optim.backward(loss * (len(reward) / len(rewards)))
                    for key in ("pg_loss", "kl"):
                        aggregate[key] = aggregate.get(key, 0) + metrics.get(key, 0) * len(reward) / len(rewards)
                    stats = eole.utils.Statistics(
                        loss=loss.item() * len(reward),
                        n_batchs=1,
                        n_sents=len(reward),
                        n_tokens=int(out["padding_mask"].sum()),
                        computed_metrics=aggregate,
                    )
                    total_stats.update(stats)
                    report_stats.update(stats)
        finally:
            self.model.train(training)
        self.gradient_synchronizer.synchronize()
        self.optim.step()

    def _rollout(self, batch):
        device = batch["src"].device
        pad = self.rl_loss_compute.padding_idx
        if self.model.is_decoder_only:
            prompts, refs = split_examples(batch, pad)
            if self.config.rl_algorithm == "grpo":
                prompts = [p for p in prompts for _ in range(self.config.rl_num_rollouts)]
                refs = [r for r in refs for _ in range(self.config.rl_num_rollouts)]
            eos = self.tokenizer.token_to_id(self.vocabs["specials"]["eos_token"])
            answers = [generate(self.model, p, pad, eos, self.config.rl_gen_max_length) for p in prompts]

            def decode(rows):
                return [self.tokenizer.decode(row.tolist(), skip_special_tokens=True) for row in rows]

            preds, refs, sources = map(decode, (answers, refs, prompts))
        else:
            result = generate_from_batch(self._get_predictor(), batch, return_token_ids=True)
            bos = self.vocabs["specials"]["bos_token"]
            answers, _ = self._build_sampled_tgt(result["token_ids"], device, pad, self.vocabs["tgt"].lookup_token(bos))
            prompts = None
            preds = [p[0] for p in result["predictions"]]
            refs = result["references"]
            sources = [None] * len(preds)
        scorer = self.reward_scorers[self.rl_reward_metric]
        if isinstance(scorer, dict):
            scorer = scorer["scorer"]
        values = []
        for pred, ref, src in zip(preds, refs, sources, strict=True):
            value = scorer.compute_score([pred], [ref], [src] if src is not None else None)
            values.append(torch.as_tensor(value).item())
        return prompts, answers, torch.tensor(values, device=device, dtype=torch.float32)

    @staticmethod
    def _build_sampled_tgt(token_ids, device, pad_idx=1, bos_id=None):
        """Pad the (best) sampled token-id sequences into a ``(batch, tgt_len)``
        LongTensor plus their lengths, suitable for ``compute_log_probs``.

        Args:
            token_ids: list (batch) of list (n_best) of 1D LongTensors, as
                returned by ``generate_from_batch(..., return_token_ids=True)``.
            device: target device for the returned tensors.
            pad_idx (int): vocabulary index of the padding token (defaults to 1).
                Must match the model's pad index so ``compute_log_probs`` builds
                the correct padding mask.
            bos_id (int or None): if not None, prepend this token to every
                sequence (required for encoder-decoder models where
                ``tgt_shift=1`` drops the first token before computing
                log-probabilities, so the BOS must be present to keep the
                sampled tokens aligned).

        Returns:
            Tuple ``(tgt, tgt_len)`` where ``tgt`` is ``(batch, max_len)``
            and ``tgt_len`` is ``(batch,)``.
        """
        sequences = [ids[0].to(device) for ids in token_ids]
        if bos_id is not None:
            bos = torch.tensor([bos_id], dtype=torch.long, device=device)
            sequences = [torch.cat([bos, seq]) for seq in sequences]
        lengths = torch.tensor([seq.size(0) for seq in sequences], device=device)
        max_len = int(lengths.max().item())
        padded = torch.full((len(sequences), max_len), pad_idx, dtype=torch.long, device=device)
        for i, seq in enumerate(sequences):
            padded[i, : seq.size(0)] = seq
        return padded, lengths
