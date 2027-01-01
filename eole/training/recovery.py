"""Single-worker recovery at completed optimizer schedule steps."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch


def capture_rng():
    algorithm, keys, index, cached, value = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=[algorithm, keys.tolist(), index, cached, value],
        torch=torch.get_rng_state().tolist(),
        cuda=torch.cuda.get_rng_state().tolist() if torch.cuda.is_initialized() else None,
    )


def restore_rng(state):
    version, keys, cached = state["python"]
    random.setstate((version, tuple(keys), cached))
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(torch.tensor(state["cuda"], dtype=torch.uint8))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _model_settings_075(model):
    # Only omit newly introduced fields when they preserve 0.7.5 semantics.
    encoder = model.get("encoder") or {}
    decoder = model.get("decoder") or {}
    for section in (model, encoder, decoder):
        if section.get("attention_softcap") is None:
            section.pop("attention_softcap", None)
    if encoder.get("layer_types") is None:
        encoder.pop("layer_types", None)
    if encoder.get("centered_window") is False:
        encoder.pop("centered_window")
    for key in ("cross_attention_hidden_size", "final_logit_softcap"):
        if decoder.get(key) is None:
            decoder.pop(key, None)
    if decoder.get("merged_attention") is False:
        decoder.pop("merged_attention")
    return model


def settings(config, indexed=False, *, legacy_075=False):
    # Output and launch choices may change across an otherwise identical run.
    excluded = {
        "train_from",
        "model_path",
        "reset_optim",
        "resume_mode",
        "train_steps",
        "save_checkpoint_steps",
        "keep_checkpoint",
    }
    # Preserve the signature of older non-indexed recovery files.
    if not indexed:
        excluded.add("indexed_dataset")
    if config.training.decay_method == "cosine":
        excluded.remove("train_steps")
    model = config.model.model_dump()
    return fingerprint(
        dict(
            training=config.training.model_dump(exclude=excluded),
            model=_model_settings_075(model) if legacy_075 else model,
            seed=config.seed,
            transforms=config.transforms_configs.model_dump(),
        )
    )


def stopping_state(stopper):
    if stopper is None:
        return None
    return dict(
        status=stopper.status.name,
        best_step=stopper.current_step_best,
        patience=stopper.current_tolerance,
        stalled=stopper.stalled_tolerance,
        scores={s.name: s.best_score for s in stopper.early_stopping_scorers},
    )


def restore_stopping(stopper, state):
    if stopper is None and state is None:
        return
    if stopper is None or state is None or set(state["scores"]) != {s.name for s in stopper.early_stopping_scorers}:
        raise ValueError("Early stopping criteria changed")
    stopper.status = type(stopper.status)[state["status"]]
    stopper.current_step_best = state["best_step"]
    stopper.current_tolerance = state["patience"]
    stopper.stalled_tolerance = state["stalled"]
    for scorer in stopper.early_stopping_scorers:
        scorer.best_score = state["scores"][scorer.name]


def configure_recovery(config, trainer, source):
    """Bind the snapshot to the saver and restore only after all construction."""
    running = config.training
    saver = trainer.model_saver
    optim = trainer.optim
    reason = None
    if running.world_size != 1:
        reason = "distributed recovery needs per-rank state"
    elif running.average_decay or running.lora_layers or running.lora_embedding:
        reason = "averaged or partial weights are not the live training weights"
    elif running.rl_rollout_device is not None:
        reason = "rollout replicas need independent device RNG state"
    elif source is None:
        reason = "the training iterator has no committed cursor"

    from eole.data.indexed import IndexedIterator

    indexed = isinstance(source, IndexedIterator)
    signature = settings(config, indexed) if reason is None else None

    def snapshot(step):
        unavailable = reason
        grpo = None
        if running.rl_algorithm == "grpo":
            grpo = dict(counters=trainer.counters.copy(), collection_update=trainer.collection_update)
            if trainer.collection_update != running.rl_updates_per_group:
                unavailable = "mid-collection checkpoint lacks frozen responses and behavior scores"
        return dict(
            grpo=grpo,
            version=1,
            step=step,
            decay_step=optim._decay_step,
            rng=capture_rng(),
            stopping=stopping_state(trainer.earlystopper),
            settings=signature,
            unavailable=unavailable,
            data=source.state_dict() if unavailable is None else None,
        )

    saver.recovery_state = snapshot
    auto = running.resume_mode == "auto"
    if auto:
        if not indexed or not running.train_from or running.reset_optim != "none":
            return
    elif running.resume_mode != "exact":
        return
    path = Path(running.train_from) / "recovery.json"
    if not path.is_file():
        if auto:
            return
        raise ValueError("Exact resume requires recovery.json. Use restart for older checkpoints.")
    state = json.loads(path.read_text())
    if state.get("version") != 1:
        raise ValueError("Unsupported recovery version")
    if auto and state["unavailable"]:
        from eole.utils.logging import logger

        logger.info("Starting data iteration from the beginning: %s", state["unavailable"])
        return
    if reason or state["unavailable"]:
        raise ValueError(f"Exact resume unavailable: {reason or state['unavailable']}")
    if state["step"] != optim.training_step - 1 or state["decay_step"] != optim._decay_step:
        raise ValueError("Recovery and optimizer steps disagree")
    if state["settings"] != signature and state["settings"] != settings(config, indexed, legacy_075=True):
        raise ValueError("Exact resume requires unchanged training, model and tokenizer settings")
    if running.rl_algorithm == "grpo":
        trainer.counters = state["grpo"]["counters"]
    source.load_state_dict(state["data"])
    restore_stopping(trainer.earlystopper, state["stopping"])
    # Replay only schedule transitions, before the first accumulation window.
    for step in sorted(set(running.accum_steps + running.dropout_steps + running.estim_loss_lambda_steps)):
        if step < state["step"]:
            trainer._update_scheduled_params(step + 1)
    restore_rng(state["rng"])
