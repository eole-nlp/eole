"""
trainer library.
"""

import time
import torch
from typing import List, Optional, Tuple, Dict, Any

import eole.utils
from eole.config.training import TrainingConfig
from eole.training.earlystopping import EarlyStopping, scorers_from_config
from eole.training.events import TrainingProgress
from eole.training.parallel import broadcast_stop, mean_batch_count
from eole.utils.distributed import all_reduce_and_rescale_tensors
from eole.training.loss import LossCompute
from eole.utils.logging import logger
from eole.utils.misc import clear_gpu_cache, get_autocast
from eole.training.validation import ScoringPreparator
from eole.scorers import get_scorers_cls, build_scorers, load_scorer_modules
from eole.models.model_saver import TP_COL_PARALLEL_LAYERS, TP_ROW_PARALLEL_LAYERS


class ScheduledParameter:
    """Manages parameters that change on a schedule."""

    def __init__(self, values: List[float], steps: List[int], name: str):
        self.values = values
        self.steps = steps
        self.name = name
        self.current_value = values[0]

    def update(self, step: int) -> bool:
        """Update parameter if step matches schedule. Returns True if updated."""
        for i, threshold in enumerate(self.steps):
            if step > 1 and step == threshold + 1:
                self.current_value = self.values[i]
                logger.info(f"Updated {self.name} to {self.current_value} at step {step}")
                return True
        return False


class BatchProcessor:
    """Handles batch processing and gradient accumulation."""

    def __init__(
        self,
        model,
        train_loss,
        optim,
        n_gpu: int,
        parallel_mode: str,
        with_align: bool,
        zero_out_prompt_loss: bool,
        estim_loss_lambda: float,
        accum_count: int,
        batch_objective=None,
    ):
        self.model = model
        self.train_loss = train_loss
        self.optim = optim
        self.n_gpu = n_gpu
        self.parallel_mode = parallel_mode
        self.with_align = with_align
        self.zero_out_prompt_loss = zero_out_prompt_loss
        self.estim_loss_lambda = estim_loss_lambda
        self.accum_count = accum_count
        self.batch_objective = batch_objective

    def process_batch(
        self,
        batch: Dict[str, Any],
        normalization: int,
        accum_count: int,
        total_stats: eole.utils.Statistics,
        report_stats: eole.utils.Statistics,
    ) -> bool:
        """Process a single batch. Returns False if batch should be skipped."""
        try:
            if self.batch_objective is None:
                src, tgt, src_len = batch["src"], batch["tgt"], batch["srclen"]
                n_tokens = src_len.sum().item()
                report_stats.n_src_tokens += n_tokens
                total_stats.n_src_tokens += n_tokens
                kwargs = {"images": batch["images"], "prefix_len": batch["prefix_len"]}
                loss, batch_stats = self._compute_loss(src, tgt, src_len, batch, normalization, accum_count, kwargs)
            else:
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    loss, batch_stats = self.batch_objective.loss(self.model, batch)
                    loss = loss / normalization

            if loss is not None:
                self.optim.backward(loss)

            total_stats.update(batch_stats)
            report_stats.update(batch_stats)
            return True

        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError) or (
                isinstance(exc, RuntimeError) and "cuda out of memory" in str(exc).lower()
            ):
                logger.warning(
                    "Step %d, CUDA OOM - batch removed (src shape: %s, tgt shape: %s)",
                    self.optim.training_step,
                    getattr(batch.get("src"), "shape", "unknown"),
                    getattr(batch.get("tgt"), "shape", "unknown"),
                )
                clear_gpu_cache()

                if self.n_gpu > 1 and self.parallel_mode == "tensor_parallel":
                    logger.error("OOM in tensor parallel mode - terminating all processes")
                    raise

                return False  # OOM occurred
            logger.exception("Training error at step %d", self.optim.training_step)
            raise

    def _compute_loss(
        self, src, tgt, src_len, batch: Dict[str, Any], normalization: int, accum_count: int, kwargs: Dict[str, Any]
    ) -> Tuple[Optional[torch.Tensor], eole.utils.Statistics]:
        """Compute loss for a batch."""
        with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
            model_output = self.model(src, tgt, src_len, with_align=self.with_align, **kwargs)
            model_out, attns, estim = model_output
            # MTP auxiliary head outputs (None when MTP is disabled)
            mtp_outputs = getattr(model_output, "mtp_outputs", None)

            if self.zero_out_prompt_loss:
                batch = self.train_loss.ignore_prompt(batch)

            loss, batch_stats, auxloss = self.train_loss(batch, model_out, attns, estim=estim, mtp_outputs=mtp_outputs)

        if loss is not None:
            loss = loss / normalization
            auxloss = auxloss / (accum_count * src_len.size(0))
            loss = loss + auxloss * self.estim_loss_lambda

        return loss, batch_stats


class GradientSynchronizer:
    """Handles gradient synchronization for distributed training."""

    def __init__(self, model, n_gpu: int, parallel_mode: str):
        self.model = model
        self.n_gpu = n_gpu
        self.parallel_mode = parallel_mode

    @torch.no_grad()
    def synchronize(self):
        """Reduce the same parameters on every rank, even with uneven expert routing."""
        if self.n_gpu <= 1:
            return

        if self.parallel_mode == "data_parallel":
            params = [p for p in self.model.parameters() if p.requires_grad]
            denominator = float(self.n_gpu)
        elif self.parallel_mode == "tensor_parallel":
            # Only replicated LoRA factors need the sum of the partial gradients.
            params = []
            for name, param in self.model.named_parameters():
                parts = name.split(".")
                if not param.requires_grad or len(parts) < 2:
                    continue
                layer, factor = parts[-2:]
                if (layer in TP_COL_PARALLEL_LAYERS and factor == "lora_A") or (
                    layer in TP_ROW_PARALLEL_LAYERS and factor == "lora_B"
                ):
                    params.append(param)
            denominator = 1.0
        else:
            return

        if not params:
            return

        # MAX gives the union of active parameters. Signal an unsupported
        # layout to all peers before any of them enter gradient collectives.
        missing, dense, unsupported = 0, 1, 2
        local = [
            missing if p.grad is None else dense if p.grad.layout == torch.strided else unsupported for p in params
        ]
        status = torch.tensor(local, device=params[0].device, dtype=torch.int32)
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
        global_status = status.tolist()
        if unsupported in global_status:
            raise ValueError("Distributed gradient reduction requires dense strided tensors")

        grads = []
        for param, state in zip(params, global_status):
            if state == missing:
                # Globally unused parameters must not acquire momentum or weight decay.
                continue
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            grads.append(param.grad)
        all_reduce_and_rescale_tensors(grads, denominator)


class Trainer:
    """Refactored trainer with improved separation of concerns."""

    def __init__(
        self,
        model,
        train_loss,
        valid_loss,
        scoring_preparator,
        valid_scorers,
        optim,
        config: TrainingConfig,
        n_gpu: int,
        gpu_rank: int,
        with_align: bool = False,
        report_manager=None,
        model_saver=None,
        earlystopper=None,
        batch_objective=None,
    ):
        self.model = model
        self.train_loss = train_loss
        self.valid_loss = valid_loss
        self.scoring_preparator = scoring_preparator
        self.valid_scorers = valid_scorers
        self.optim = optim
        self.config = config
        self.n_gpu = n_gpu
        self.gpu_rank = gpu_rank
        self.with_align = with_align
        self.report_manager = report_manager
        self.model_saver = model_saver
        self.earlystopper = earlystopper
        self.batch_objective = batch_objective
        self.moving_average = None

        # Initialize scheduled parameters
        self.dropout_scheduler = ScheduledParameter(config.dropout, config.dropout_steps, "dropout/attention_dropout")
        self.estim_lambda_scheduler = ScheduledParameter(
            config.estim_loss_lambda, config.estim_loss_lambda_steps, "estimator lambda"
        )
        self.accum_count_scheduler = ScheduledParameter(config.accum_count, config.accum_steps, "accumulation count")

        # Initialize helper classes
        self.batch_processor = BatchProcessor(
            model=model,
            train_loss=train_loss,
            optim=optim,
            n_gpu=n_gpu,
            parallel_mode=config.parallel_mode,
            with_align=with_align,
            zero_out_prompt_loss=config.zero_out_prompt_loss,
            estim_loss_lambda=self.estim_lambda_scheduler.current_value,
            accum_count=int(self.accum_count_scheduler.current_value),
            batch_objective=batch_objective,
        )

        self.gradient_synchronizer = GradientSynchronizer(model=model, n_gpu=n_gpu, parallel_mode=config.parallel_mode)

        self.model.train()

    def train(
        self,
        train_iter,
        train_steps: int,
        save_checkpoint_steps: int = 5000,
        valid_iter=None,
        valid_steps: int | list[int] | set[int] = 10000,
        on_progress=None,
    ):
        """Main training loop.

        Subclasses can override ``_train_step()`` to customize the per-step
        training logic (e.g. for RL training) without duplicating the loop.
        """
        if valid_iter is None:
            logger.info("Start training loop without validation...")
        else:
            logger.info("Start training loop with validation schedule %s", valid_steps)

        if self.scoring_preparator is not None:
            logger.info(f"Scoring with: {self.scoring_preparator.transforms}")

        total_stats = eole.utils.Statistics()
        report_stats = eole.utils.Statistics()
        self._start_report_manager(start_time=total_stats.start_time)
        clear_gpu_cache()

        self.stopped_early = False
        first_step = self.optim.training_step
        for i, (batches, normalization) in enumerate(self._accum_batches(train_iter)):
            step = self.optim.training_step

            # Update scheduled parameters
            self._update_scheduled_params(step)

            # Synchronize normalization across GPUs
            if self.n_gpu > 1 and self.config.parallel_mode == "data_parallel":
                # GradientSynchronizer averages gradients across ranks.
                # Divide by the mean count to normalize the global sum once.
                normalization = mean_batch_count(normalization, torch.cuda.current_device())

            if on_progress is not None:
                learning_rate = self.optim.learning_rate()

            # Core training step (overridable by subclasses)
            self._train_step(batches, normalization, total_stats, report_stats, step=step)
            if self.optim.training_step == step:
                continue
            if batches and isinstance(batches[-1], dict) and "_cursor" in batches[-1]:
                train_iter.commit(batches[-1])
            self._maybe_clear_device_cache(step)

            # Update moving average
            if self.config.average_decay > 0 and i % self.config.average_every == 0:
                self._update_average(step)

            # Capture before the reporting manager resets the interval.
            if on_progress is not None:
                training_metrics = report_stats.scalars()
            # Report training progress
            report_stats = self._maybe_report_training(
                step, train_steps, self.optim.learning_rate(step=step), report_stats
            )

            # Validation
            valid_stats = None
            validation_due = step % valid_steps == 0 if isinstance(valid_steps, int) else step in valid_steps
            if valid_iter is not None and validation_due:
                if self.config.parallel_mode == "tensor_parallel" or self.gpu_rank <= 0:
                    valid_stats = self.validate(valid_iter, moving_average=self.moving_average)

            # Report step
            stop = False
            if validation_due and self.gpu_rank <= 0:
                self._report_step(
                    self.optim.learning_rate(),
                    step,
                    valid_stats=valid_stats,
                    train_stats=total_stats,
                )

                # Check early stopping
                stop = self._should_stop_early(valid_stats, step)
                if (
                    self.earlystopper is not None
                    and self.config.rl_algorithm == "dpo"
                    and self.earlystopper.current_step_best == step
                    and self.model_saver is not None
                ):
                    self.model_saver.save_best(step, moving_average=self.moving_average)

            if on_progress is not None:
                ppl = (
                    valid_stats.ppl()
                    if valid_stats is not None and valid_stats.n_tokens and self.batch_objective is None
                    else None
                )
                on_progress(
                    TrainingProgress(
                        step,
                        train_steps or None,
                        learning_rate,
                        ppl,
                        training_metrics=training_metrics,
                        validation_metrics=valid_stats.scalars() if valid_stats is not None else {},
                    )
                )

            if validation_due and self.n_gpu > 1 and self.earlystopper is not None:
                stop = broadcast_stop(stop, torch.cuda.current_device())
            if stop:
                self.stopped_early = True
                break

            # Save checkpoint
            if self.model_saver is not None and save_checkpoint_steps != 0 and step % save_checkpoint_steps == 0:
                self.model_saver.save(step, moving_average=self.moving_average)

            # Check if training is complete
            if train_steps > 0 and step >= train_steps:
                break

        # A skipped update must never publish an uncompleted step.
        if self.model_saver is not None and self.optim.training_step > first_step:
            self.model_saver.save(self.optim.training_step - 1, moving_average=self.moving_average)

        return total_stats

    def _train_step(
        self,
        batches: List[Dict[str, Any]],
        normalization: int,
        total_stats: eole.utils.Statistics,
        report_stats: eole.utils.Statistics,
        step: int = 0,
    ):
        """Execute one training step on accumulated batches.

        This is the main extension point for subclasses (e.g. RLTrainer).
        Override this method to implement custom training logic while
        reusing the outer training loop (validation, checkpointing, etc.).

        Args:
            batches: List of batch dicts for this accumulated step.
            normalization: Normalization factor for loss.
            total_stats: Running total statistics.
            report_stats: Statistics for current reporting period.
            step: Current training step number.
        """
        self._process_accumulated_batches(batches, normalization, total_stats, report_stats)

    def _maybe_clear_device_cache(self, step: int):
        if self.config.empty_cache_steps <= 0 or step % self.config.empty_cache_steps != 0:
            return
        clear_gpu_cache()

    def _update_scheduled_params(self, step: int):
        """Update all scheduled parameters."""
        if self.dropout_scheduler.update(step):
            self.model.update_dropout(
                self.dropout_scheduler.current_value,
                self.config.attention_dropout[self.config.dropout_steps.index(step - 1)],
            )

        if self.estim_lambda_scheduler.update(step):
            self.batch_processor.estim_loss_lambda = self.estim_lambda_scheduler.current_value

        if self.accum_count_scheduler.update(step):
            self.batch_processor.accum_count = int(self.accum_count_scheduler.current_value)

    def _process_accumulated_batches(
        self,
        batches: List[Dict[str, Any]],
        normalization: int,
        total_stats: eole.utils.Statistics,
        report_stats: eole.utils.Statistics,
    ):
        """Process accumulated batches and update gradients."""
        self.optim.zero_grad(set_to_none=True)

        accum_count = int(self.accum_count_scheduler.current_value)

        oom_occurred = False

        for k, batch in enumerate(batches):
            success = self.batch_processor.process_batch(batch, normalization, accum_count, total_stats, report_stats)
            if not success:
                oom_occurred = True

        # In multi-GPU data parallel, synchronize OOM status across ranks
        if self.n_gpu > 1 and self.config.parallel_mode == "data_parallel":
            import torch.distributed as dist

            oom_tensor = torch.tensor([1 if oom_occurred else 0], dtype=torch.int32, device=torch.cuda.current_device())
            dist.all_reduce(oom_tensor, op=dist.ReduceOp.MAX)
            any_rank_oom = oom_tensor.item() > 0

            if any_rank_oom:
                logger.warning("OOM detected on at least one rank - skipping gradient update for this step")
                self.optim.zero_grad(set_to_none=True)
                return
        elif oom_occurred:
            logger.warning("OOM occurred - skipping gradient update")
            return

        # CRITICAL: Always synchronize and step if no OOM
        self.gradient_synchronizer.synchronize()
        self.optim.step()

    def _should_stop_early(self, valid_stats: Optional[eole.utils.Statistics], step: int) -> bool:
        """Check if training should stop early."""
        if self.earlystopper is None:
            return False

        self.earlystopper(valid_stats, step)
        if self.earlystopper.has_stopped():
            logger.info("earlystopper has_stopped!")
            return True
        return False

    def _accum_batches(self, iterator):
        """Accumulate batches for gradient accumulation."""
        batches = []
        normalization = 0
        accum_count = int(self.accum_count_scheduler.current_value)

        for batch, bucket_idx in iterator:
            batches.append(batch)

            if self.batch_objective is not None:
                normalization += self.batch_objective.batch_size(batch)
            elif self.config.normalization == "tokens":
                if self.train_loss.tgt_shift_index == 0 and not self.config.zero_out_prompt_loss:
                    # LM targets are already shifted. Both the first prediction
                    # and the final EOS contribute to cross-entropy.
                    normalization += batch["tgt"].ne(self.train_loss.padding_idx).sum().item()
                else:
                    num_tokens = batch["tgt"][:, 1:].ne(self.train_loss.padding_idx).sum()
                    normalization += num_tokens.item()
                    normalization -= len(batch["tgt"])
            else:
                normalization += len(batch["tgt"])

            if len(batches) == accum_count:
                yield batches, normalization
                accum_count = int(self.accum_count_scheduler.current_value)
                batches = []
                normalization = 0

        if batches:
            yield batches, normalization

    def _update_average(self, step: int):
        """Update exponential moving average of parameters."""
        if self.moving_average is None:
            self.moving_average = [params.detach() for params in self.model.parameters()]
        else:
            average_decay = max(self.config.average_decay, 1 - (step + 1) / (step + 10))
            for i, (avg, param) in enumerate(zip(self.moving_average, self.model.parameters())):
                self.moving_average[i] = (1 - average_decay) * avg + param.detach() * average_decay

    def validate(self, valid_iter, moving_average=None):
        """For named iterators, the first set drives progress and early stopping."""
        if self.batch_objective is None and isinstance(valid_iter, dict):
            if not valid_iter:
                raise ValueError("Expected at least one validation set")
            primary = None
            for name, batches in valid_iter.items():
                result = self.validate(batches, moving_average=moving_average)
                if not result.n_tokens:
                    raise ValueError(f"No validation targets for {name}")
                if primary is None:
                    primary = result
                primary.computed_metrics[f"{name}/ppl"] = result.ppl()
                primary.computed_metrics[f"{name}/xent"] = result.xent()
                logger.info(
                    "Validation %s: %d targets, xent %.5f, ppl %.4f", name, result.n_tokens, result.xent(), result.ppl()
                )
            return primary

        valid_model = self.model
        if moving_average:
            # swap model params w/ moving average
            # (and keep the original parameters)
            model_params_data = []
            for avg, param in zip(self.moving_average, valid_model.parameters()):
                model_params_data.append(param.data)
                param.data = avg.data.half() if param.dtype == torch.float16 else avg.data

        # Set model in validating mode.
        valid_model.eval()

        with torch.no_grad():
            stats = eole.utils.Statistics()
            start = time.time()
            if self.batch_objective is not None:
                stats = self.batch_objective.validate(valid_model, valid_iter, self.optim.training_step - 1)
                valid_iter = ()
            for batch, bucket_idx in valid_iter:
                src = batch["src"]
                src_len = batch["srclen"]
                tgt = batch["tgt"]

                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    # F-prop through the model.
                    model_out, attns, estim = valid_model(src, tgt, src_len, with_align=self.with_align)

                    # Compute loss.
                    if self.config.zero_out_prompt_loss:
                        batch = self.valid_loss.ignore_prompt(batch)
                    _, batch_stats, _ = self.valid_loss(batch, model_out, attns, estim=estim)

                    stats.update(batch_stats)
            logger.info("""valid stats calculation
                           took: {} s.""".format(time.time() - start))

            # Compute validation metrics (at batch.dataset level)
            if len(self.valid_scorers) > 0:
                computed_metrics = {}
                start = time.time()
                with get_autocast(enabled=self.optim.amp, dtype=self.optim.compute_dtype):
                    preds, texts_ref, texts_src = self.scoring_preparator.translate(
                        model=self.model,
                        gpu_rank=self.gpu_rank,
                        step=self.optim.training_step,
                    )
                logger.info("""The translation of the valid dataset for dynamic scoring
                               took : {} s.""".format(time.time() - start))
                for i, metric in enumerate(self.valid_scorers):
                    logger.info("UPDATING VALIDATION {}".format(metric))
                    self.valid_scorers[metric]["value"] = self._eval_handler(
                        scorer=self.valid_scorers[metric]["scorer"],
                        preds=preds,
                        texts_ref=texts_ref,
                        texts_src=texts_src,
                    )
                    computed_metrics[metric] = self.valid_scorers[metric]["value"]
                    logger.info("validation {}: {}".format(metric, self.valid_scorers[metric]["value"]))
                    # Compute stats
                    metric_stats = eole.utils.Statistics(0, 0, 0, 0, 0, 0, computed_metrics)

                # Update statistics.
                stats.update(metric_stats)
                valid_model.decoder._disable_cache()

        if moving_average:
            for param_data, param in zip(model_params_data, self.model.parameters()):
                param.data = param_data

        # Set model back to training mode.
        valid_model.train()

        return stats

    def _eval_handler(self, scorer, preds, texts_ref, texts_src=None):
        """Trigger metrics calculations

        Args:
            scorer (:obj:``eole.scorer.Scorer``): scorer.
            preds, texts_ref, texts_src: outputs of the scorer's `translate` method.

        Returns:
            The metric calculated by the scorer."""

        if getattr(scorer, "uses_gpu", False):
            # Offload the training model to CPU so the scorer can use the GPU.
            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                # Model has no parameters (e.g. a stub/wrapper): default to CPU.
                device = torch.device("cpu")
            if device.type != "cpu":
                logger.info("Offloading training model to CPU for GPU-based metric scoring.")
                self.model.to("cpu")
                clear_gpu_cache()
                try:
                    score = scorer.compute_score(preds, texts_ref, texts_src)
                finally:
                    logger.info("Restoring training model to %s.", device)
                    self.model.to(device)
                return score
        return scorer.compute_score(preds, texts_ref, texts_src)

    def _start_report_manager(self, start_time=None):
        """Start report manager."""
        if self.report_manager is not None:
            if start_time is None:
                self.report_manager.start()
            else:
                self.report_manager.start_time = start_time

    def _maybe_report_training(self, step, num_steps, learning_rate, report_stats):
        """Report training stats if manager is set."""
        if self.report_manager is not None:
            return self.report_manager.report_training(
                step,
                num_steps,
                learning_rate,
                (None if self.earlystopper is None else self.earlystopper.current_tolerance),
                report_stats,
                multigpu=(self.n_gpu > 1 and self.config.parallel_mode == "data_parallel"),
            )
        return report_stats  # Return unchanged if no manager

    def _report_step(self, learning_rate, step, valid_stats=None, train_stats=None):
        """Report step stats."""
        if self.report_manager is not None:
            return self.report_manager.report_step(
                learning_rate,
                (None if self.earlystopper is None else self.earlystopper.current_tolerance),
                step,
                valid_stats=valid_stats,
                train_stats=train_stats,
            )


def build_trainer(config, device_id, model, vocabs, optim, model_saver=None, batch_objective=None):
    """Build trainer from configuration."""
    train_loss = valid_loss = scoring_preparator = None
    valid_scorers = {}
    if batch_objective is None:
        load_scorer_modules(config.scorer_modules)

        train_loss = LossCompute.from_config(config, model, vocabs)
        valid_loss = LossCompute.from_config(config, model, vocabs, train=False)

        scoring_preparator = ScoringPreparator(vocabs, config)
        validset_transforms = getattr(config.data.get("valid", None), "transforms", None)
        if validset_transforms:
            scoring_preparator.warm_up(validset_transforms)

        scorers_cls = get_scorers_cls(config.valid_metrics)
        valid_scorers = build_scorers(config, scorers_cls)

    running_config = config.training

    if device_id >= 0:
        gpu_rank = running_config.gpu_ranks[device_id]
        n_gpu = running_config.world_size
    else:
        gpu_rank = -1
        n_gpu = 0

    earlystopper = (
        EarlyStopping(
            running_config.early_stopping,
            scorers=scorers_from_config(config),
            consecutive=running_config.rl_algorithm == "dpo",
        )
        if running_config.early_stopping > 0
        else None
    )

    report_manager = eole.utils.build_report_manager(config, gpu_rank)
    with_align = bool(getattr(getattr(config.model, "decoder", None), "lambda_align", 0.0) > 0)

    if running_config.rl_algorithm is not None:
        return _build_rl_trainer(
            config,
            device_id,
            model,
            vocabs,
            optim,
            n_gpu,
            gpu_rank,
            with_align,
            train_loss,
            valid_loss,
            scoring_preparator,
            valid_scorers,
            report_manager,
            model_saver,
            earlystopper,
        )

    return Trainer(
        model=model,
        train_loss=train_loss,
        valid_loss=valid_loss,
        scoring_preparator=scoring_preparator,
        valid_scorers=valid_scorers,
        optim=optim,
        config=running_config,
        n_gpu=n_gpu,
        gpu_rank=gpu_rank,
        with_align=with_align,
        report_manager=report_manager,
        model_saver=model_saver,
        earlystopper=earlystopper,
        batch_objective=batch_objective,
    )


def _build_rl_trainer(
    config,
    device_id,
    model,
    vocabs,
    optim,
    n_gpu,
    gpu_rank,
    with_align,
    train_loss,
    valid_loss,
    scoring_preparator,
    valid_scorers,
    report_manager,
    model_saver,
    earlystopper,
):
    """Build an :class:`eole.training.trainer_rl.RLTrainer` for on-policy RL fine-tuning
    (e.g. REINFORCE). Split out from :func:`build_trainer` to keep RL-specific
    imports/wiring (rl_loss, generate_utils, reference model loading) local to
    the RL path, and to avoid a circular import at module load time.
    """
    from eole.training.trainer_rl import RLTrainer
    from eole.utils.rl_loss import build_rl_loss_compute
    from eole.predict.generate_utils import GenerationConfig
    from eole.models.model import get_metadata
    from eole.models.registry import get_model_class

    running_config = config.training

    dpo = running_config.rl_algorithm == "dpo"
    if dpo and not model.is_decoder_only:
        raise ValueError("DPO expects a decoder-only model")
    tokenizer = None
    if model.is_decoder_only:
        from tokenizers import Tokenizer

        spec = config.transforms_configs.sft_tokenize
        if "sft_tokenize" not in config.transforms or spec.loss_on != "completion":
            raise ValueError("Use sft_tokenize with loss_on completion for decoder RL")
        if not dpo and (
            running_config.rl_gen_temperature != 1 or running_config.rl_gen_top_k or running_config.rl_gen_top_p
        ):
            raise ValueError("Decoder REINFORCE requires unfiltered unit-temperature sampling")
        from eole.inputters.decoder_text import prepare_tokenizer

        tokenizer = Tokenizer.from_file(spec.path)
        special_ids = prepare_tokenizer(tokenizer, vocabs["specials"], vocabs)
    if n_gpu > 1:
        raise ValueError("Use one device for post-training")
    reference_model = None
    if dpo or running_config.rl_kl_coef != 0.0:
        _ref_meta = get_metadata(running_config.rl_reference_model)
        _ref_model_class = get_model_class(_ref_meta["config"].model)
        from eole.inputters.inputter import dict_to_vocabs

        ref_vocab = dict_to_vocabs(_ref_meta["vocab"])
        if any(ref_vocab[k].tokens_to_ids != vocabs[k].tokens_to_ids for k in ("src", "tgt")):
            raise ValueError("Reference vocabulary mismatch")
        if model.is_decoder_only and prepare_tokenizer(tokenizer, ref_vocab["specials"], ref_vocab) != special_ids:
            raise ValueError("Reference padding or EOS mismatch")
        settings = running_config.model_copy(update=dict(train_from=running_config.rl_reference_model))
        reference_model = _ref_model_class.for_training(
            _ref_meta["config"].model,
            ref_vocab,
            settings,
            metadata=_ref_meta,
            device_id=device_id if running_config.rl_reference_device is None else running_config.rl_reference_device,
        )
        reference_model.requires_grad_(False).eval()

    if dpo:
        from eole.training.preference import DPO

        return Trainer(
            model=model,
            train_loss=None,
            valid_loss=None,
            scoring_preparator=None,
            valid_scorers={},
            optim=optim,
            config=running_config,
            n_gpu=n_gpu,
            gpu_rank=gpu_rank,
            report_manager=report_manager,
            model_saver=model_saver,
            earlystopper=earlystopper,
            batch_objective=DPO(config, model, reference_model, tokenizer, vocabs),
        )

    rl_loss_compute = build_rl_loss_compute(config, vocabs)

    reward_scorers_cls = get_scorers_cls([running_config.rl_reward_metric])
    reward_scorers = build_scorers(config, reward_scorers_cls)

    rl_gen_config = GenerationConfig(
        max_length=running_config.rl_gen_max_length,
        temperature=running_config.rl_gen_temperature,
        top_k=running_config.rl_gen_top_k,
        top_p=running_config.rl_gen_top_p,
    )

    trainer_class = RLTrainer
    if running_config.rl_algorithm == "grpo":
        from eole.training.grpo import GRPOTrainer

        if not model.is_decoder_only:
            raise ValueError("GRPO expects a decoder-only model")
        trainer_class = GRPOTrainer
    trainer = trainer_class(
        tokenizer=tokenizer,
        model=model,
        train_loss=train_loss,
        valid_loss=valid_loss,
        scoring_preparator=scoring_preparator,
        valid_scorers=valid_scorers,
        optim=optim,
        config=running_config,
        n_gpu=n_gpu,
        gpu_rank=gpu_rank,
        with_align=with_align,
        rl_loss_compute=rl_loss_compute,
        reward_scorers=reward_scorers,
        rl_reward_metric=running_config.rl_reward_metric,
        vocabs=vocabs,
        model_config=config.model,
        device_id=device_id,
        rl_gen_config=rl_gen_config,
        reference_model=reference_model,
        report_manager=report_manager,
        model_saver=model_saver,
        earlystopper=earlystopper,
    )
    if running_config.rl_rollout_device is not None:
        with torch.cuda.device(running_config.rl_rollout_device):
            replica = get_model_class(config.model).for_training(
                config.model, vocabs, running_config, device_id=running_config.rl_rollout_device
            )
            trainer.replica = replica.requires_grad_(False).eval()
    return trainer
