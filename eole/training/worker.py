"""Build the training state and run the loop once per process."""

import torch
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from eole.utils.logging import init_logger, logger
from eole.config.run import TrainConfig
from eole.constants import CorpusTask
from eole.transforms import (
    make_transforms,
    get_specials,
    get_transforms_cls,
)
from eole.inputters.inputter import build_vocab
from eole.inputters.vocab_io import dict_to_vocabs, vocabs_to_dict
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter
from eole.inputters.text_corpus import save_transformed_sample
from eole.models.model_saver import get_metadata
from eole.training.optimizers import Optimizer
from eole.utils.misc import set_random_seed, configure_cuda_backends
from eole.training.events import TrainingResult
from eole.training.parallel import data_partition
from eole.training.trainer import build_trainer
from eole.models.model_saver import build_model_saver
from eole.models.registry import get_model_class
from eole.modules.mlp.embeddings import prepare_pretrained_embeddings
from eole.config import (
    recursive_model_fields_set,
    recursive_update_dict,
)


@dataclass
class TrainingContext:
    """Container for training initialization results."""

    metadata: Optional[Dict[str, Any]]
    vocabs: Dict[str, Any]
    transforms: Any
    config: TrainConfig


class TrainingInitializer:
    """Handles training initialization logic."""

    def __init__(self, config: TrainConfig):
        self.config = config

    def initialize(self) -> TrainingContext:
        """Initialize training components."""
        metadata = self._load_metadata()
        config = self._update_config_with_metadata(metadata)
        config._validate_data_config()

        transforms_cls = get_transforms_cls(config._all_transform)
        vocabs, transforms = self._prepare_vocabs_and_transforms(config, transforms_cls, metadata)

        self._log_vocab_info(vocabs, config)

        return TrainingContext(metadata=metadata, vocabs=vocabs, transforms=transforms, config=config)

    def _load_metadata(self) -> Optional[Dict[str, Any]]:
        """Load metadata from checkpoint if resuming training."""
        if not self.config.training.train_from:
            return None

        metadata = get_metadata(self.config.training.train_from)
        return metadata

    def _prepare_vocabs_and_transforms(
        self, config: TrainConfig, transforms_cls: Any, metadata: Optional[Dict[str, Any]]
    ) -> Tuple[Dict, Any]:
        """Prepare vocabularies and transforms."""
        # Use metadata vocabs if not updating
        if config.training.train_from and not config.training.update_vocab:
            logger.info("Keeping metadata vocabulary")
            vocabs = dict_to_vocabs(metadata["vocab"])
        else:
            specials = get_specials(config, transforms_cls)
            vocabs = build_vocab(config, specials)

        prepare_pretrained_embeddings(config, vocabs)
        transforms = make_transforms(config, transforms_cls, vocabs)

        # Handle sample saving
        if config.n_sample != 0:
            self._save_sample_and_exit(config, transforms)

        return vocabs, transforms

    def _save_sample_and_exit(self, config: TrainConfig, transforms: Any):
        """Save transformed samples and exit."""
        logger.warning(
            f"`-n_sample` != 0: Training will not be started. " f"Stop after saving {config.n_sample} samples/corpus."
        )
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            save_transformed_sample(config, transforms, n_sample=config.n_sample)
        logger.info("Sample saved, please check it before restart training.")
        sys.exit()

    def _update_config_with_metadata(self, metadata: Optional[Dict[str, Any]]) -> TrainConfig:
        """Update configuration with metadata from checkpoint."""
        if metadata is None:
            return self.config

        checkpoint = metadata["config"]
        if checkpoint.model.architecture == "cohere_asr_v2":
            # The architecture alone cannot supply the required audio processor and decoder prompt.
            defaults = checkpoint.model_dump(exclude={"data", "inference"}, exclude_none=True)
        else:
            defaults = TrainConfig.get_defaults(architecture=checkpoint.model.architecture)
        metadata_non_defaults = recursive_model_fields_set(checkpoint)
        new_config = recursive_model_fields_set(self.config)

        # Override data explicitly
        metadata_non_defaults["data"] = new_config["data"]

        # Handle tensorboard log directory
        if new_config.get("tensorboard_log_dir") == metadata_non_defaults.get("tensorboard_log_dir") and hasattr(
            metadata_non_defaults, "tensorboard_log_dir_dated"
        ):
            new_config.tensorboard_log_dir_dated = metadata_non_defaults["tensorboard_log_dir_dated"]

        updated_config = recursive_update_dict(metadata_non_defaults, new_config, defaults)
        # A checkpoint describes the previous launch. The current process
        # group has already been created using this job's topology.
        for key in (
            "resume_mode",
            "indexed_dataset",
            "reset_optim",
            "world_size",
            "gpu_ranks",
            "parallel_mode",
            "master_ip",
            "master_port",
            "gpu_backend",
            "timeout",
        ):
            updated_config["training"][key] = getattr(self.config.training, key)
        config = TrainConfig(**updated_config)
        config._config_file = self.config._config_file
        return config

    def _log_vocab_info(self, vocabs: Dict, config: TrainConfig):
        """Log vocabulary information."""
        vocab_dict = vocabs_to_dict(vocabs)
        logger.info(f"The first 10 tokens of the vocabs are: {vocab_dict['src'][0:10]}")
        logger.info(f"The decoder start token is: {config.decoder_start_token}")

        special_tokens = {
            "bos_token": config.bos_token,
            "eos_token": config.eos_token,
            "pad_token": config.pad_token,
            "unk_token": config.unk_token,
        }

        for token_name, token_value in special_tokens.items():
            token_id = vocabs["src"]([token_value])
            logger.info(f"{token_name} token is: {token_value} id: {token_id}")


class ValidationConfigurer:
    """Handles validation-specific configuration."""

    @staticmethod
    def configure_validation_transforms(config: TrainConfig):
        """Copy validation transforms to main config if needed."""
        validset_transforms = getattr(config.data.get("valid", None), "transforms", None)
        if not validset_transforms:
            return

        config.transforms = validset_transforms
        valid_data = config.data.get("valid", {})

        # Configure prefix transforms
        if valid_data.tgt_prefix:
            config.transforms_configs.prefix.tgt_prefix = valid_data.tgt_prefix
        if valid_data.src_prefix:
            config.transforms_configs.prefix.src_prefix = valid_data.src_prefix

        # Configure suffix transforms
        if valid_data.tgt_suffix:
            config.transforms_configs.suffix.tgt_suffix = valid_data.tgt_suffix
        if valid_data.src_suffix:
            config.transforms_configs.suffix.src_suffix = valid_data.src_suffix


def configure_process(config: TrainConfig, device_id: int):
    """Configure the training process for the given device."""
    if device_id >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(device_id)
    set_random_seed(config.seed, device_id >= 0)


def train_worker(
    config: TrainConfig, device_id: int, on_progress=None, train_iter=None, valid_iter=None, recovery_source=None
):
    """Start training on `device_id`."""
    configure_process(config, device_id)
    if device_id == -1 or config.training.gpu_ranks[device_id] == 0:
        init_logger(config.log_file)
    else:
        import logging

        init_logger(config.log_file, log_level=logging.WARNING)

    if config.training.comet_data is not None:
        from eole.training.comet import prepare_comet_training

        device = torch.device("cpu" if device_id < 0 else f"cuda:{device_id}")
        model, vocabs, objective, train_iter, valid_iter, saver = prepare_comet_training(config, device)
        torch.manual_seed(config.seed)
        optim = Optimizer.from_config(model, config, use_optimi=False)
        trainer = build_trainer(config, device_id, model, vocabs, optim, model_saver=saver, batch_objective=objective)
        steps = config.training.train_steps
        schedule = config.training.valid_steps
        validation = set(range(schedule, steps, schedule) if isinstance(schedule, int) else schedule)
        validation.add(steps)
        return _run_training(
            config, trainer, train_iter, valid_iter, validation, save_checkpoint_steps=0, on_progress=on_progress
        )

    context, trainer = prepare_trainer(config, device_id)

    preferences = getattr(context.config.training, "rl_algorithm", None) == "dpo"
    ordered = context.config.training.rl_ordered_stream
    if preferences:
        train_iter, valid_iter = trainer.batch_objective.datasets(context.config)
    elif ordered:
        if train_iter is not None or valid_iter is not None:
            raise ValueError("Ordered conversations cannot use custom iterators")

        from eole.training.ordered_prompts import ordered_prompts

        train_iter, valid_iter = ordered_prompts(context, trainer.model)
    if preferences or ordered:
        from eole.training.ordered import input_identity

        train_iter.identity = input_identity(context.config)
        recovery_source = train_iter
    # Build data iterators
    if train_iter is None:
        offset, stride = data_partition(context.config.training, device_id)

        train_iter = build_dynamic_dataset_iter(
            context.config,
            context.transforms,
            context.vocabs,
            task=CorpusTask.TRAIN,
            stride=stride,
            offset=offset,
            device_id=device_id,
        )

        from eole.inputters.indexed import IndexedIterator

        if isinstance(train_iter, IndexedIterator):
            recovery_source = train_iter

    if valid_iter is None and not (preferences or ordered):
        valid_iter = build_dynamic_dataset_iter(
            context.config,
            context.transforms,
            context.vocabs,
            task=CorpusTask.VALID,
            device_id=device_id,
        )

    from eole.training.recovery import configure_recovery

    configure_recovery(context.config, trainer, recovery_source)
    return _run_training(
        context.config,
        trainer,
        train_iter,
        valid_iter,
        context.config.training.valid_steps,
        context.config.training.save_checkpoint_steps,
        on_progress=on_progress,
    )


def prepare_trainer(config: TrainConfig, device_id: int):
    """Build the standard training state for training or checkpoint validation."""
    # Initialize training components
    initializer = TrainingInitializer(config)
    context = initializer.initialize()

    # CUDA backend flags also affect CPU attention in subsequent calls.
    if device_id >= 0 and torch.cuda.is_available():
        configure_cuda_backends()

    # Configure validation transforms
    ValidationConfigurer.configure_validation_transforms(context.config)

    # Build model
    model = get_model_class(context.config.model).for_training(
        context.config.model,
        context.vocabs,
        context.config.training,
        metadata=context.metadata,
        device_id=device_id,
    )

    model.count_parameters(log=logger.info)

    logger.info(f" * src vocab size = {len(context.vocabs['src'])}")
    logger.info(f" * tgt vocab size = {len(context.vocabs['tgt'])}")

    trainer = _build_model_trainer(context, device_id, model)
    return context, trainer


def _build_model_trainer(context: TrainingContext, device_id: int, model):
    # Keep original parameter names for optimizer groups and checkpoints.
    optim = Optimizer.from_config(model, context.config, metadata=context.metadata)
    model_saver = build_model_saver(context.config, model, context.vocabs, optim, device_id, context.transforms)

    if context.config.training.torch_compile:
        torch._dynamo.config.cache_size_limit = 16
        model = torch.compile(model, dynamic=True)

    return build_trainer(context.config, device_id, model, context.vocabs, optim, model_saver=model_saver)


def _run_training(config, trainer, train_iter, valid_iter, valid_steps, save_checkpoint_steps, on_progress=None):
    _log_training_start(config.training)
    train_steps = _calculate_train_steps(config.training.train_steps, config.training.single_pass)
    try:
        if train_steps > 0 and trainer.optim.training_step > train_steps:
            raise ValueError(f"train_steps must exceed the completed step {trainer.optim.training_step - 1}")
        trainer.train(
            train_iter,
            train_steps,
            save_checkpoint_steps=save_checkpoint_steps,
            valid_iter=valid_iter,
            valid_steps=valid_steps,
            on_progress=on_progress,
        )
        step = trainer.optim.training_step - 1
        output = Path(config.training.model_path)
        checkpoint = None
        if config.training.comet_data is None and trainer.model_saver.last_saved_step == step:
            checkpoint = output / f"step_{step}"
        best_step = best_checkpoint = None
        if config.training.rl_algorithm == "dpo" and trainer.earlystopper is not None:
            best_step = trainer.earlystopper.current_step_best or None
            if trainer.model_saver.best_step is None and best_step and config.training.resume_mode == "exact":
                previous = Path(config.training.train_from).resolve()
                candidate = previous.parent / f"step_{best_step}"
                if candidate.is_dir():
                    best_checkpoint = candidate
            if trainer.model_saver.best_step is not None:
                best_checkpoint = output / f"step_{trainer.model_saver.best_step}"
        return TrainingResult(
            step,
            output,
            checkpoint,
            trainer.stopped_early,
            config.training.world_size,
            best_step=best_step,
            best_checkpoint=best_checkpoint,
        )
    finally:
        trainer.report_manager.close()


def _log_training_start(training_config: Any):
    """Log training initialization message."""
    if len(training_config.gpu_ranks):
        logger.info(f"Starting training on GPU: {training_config.gpu_ranks}")
    else:
        logger.info("Starting training on CPU, could be very slow")


def _calculate_train_steps(train_steps: int, single_pass: bool) -> int:
    """Calculate effective training steps."""
    if single_pass and train_steps > 0:
        logger.warning("Option single_pass is enabled, ignoring train_steps.")
        return 0
    return train_steps
