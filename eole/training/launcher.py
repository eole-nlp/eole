"""Validate a training job and launch one worker per local device."""

import torch

from eole import EOLE_TORCH_COMPILE
from eole.config.run import TrainConfig
from eole.training.parallel import launch_distributed
from eole.utils.logging import init_logger, logger
from eole.utils.misc import set_random_seed


def validate_training(config: TrainConfig):
    if EOLE_TORCH_COMPILE:
        raise ValueError(
            "EOLE_TORCH_COMPILE=1 is for inference only. Restart with EOLE_TORCH_COMPILE=0 "
            "and use training.torch_compile to enable compilation during training."
        )
    running = config.training
    if running.resume_mode == "exact" and (
        not running.train_from or running.reset_optim != "none" or running.world_size != 1 or running.comet_data
    ):
        raise ValueError("Exact resume requires one native worker, train_from and reset_optim=none")
    if running.comet_data is not None:
        if running.world_size != 1 or len(running.gpu_ranks) > 1:
            raise ValueError("COMET feature extraction and export require one process")
        if running.rl_ordered_stream:
            raise ValueError("COMET training does not support rl_ordered_stream")
        if not running.train_from or not running.model_path:
            raise ValueError("COMET training requires training.train_from and training.model_path")
        if running.compute_dtype != torch.float16 or running.save_format != "safetensors":
            raise ValueError("COMET training requires an FP16 safetensors export")
        if running.batch_type != "sents" or running.single_pass or running.rl_algorithm or running.early_stopping:
            raise ValueError("COMET training uses sampled sentence pairs and fixed-step WMT25 selection")
        if min(running.train_steps, running.batch_size, running.valid_batch_size) < 1:
            raise ValueError("COMET training steps and batch sizes must be positive")
    ranks = running.gpu_ranks
    if running.world_size < 1 or (running.world_size > 1 and not ranks):
        raise ValueError("Distributed training requires a positive world_size and local gpu_ranks")
    if len(set(ranks)) != len(ranks) or any(rank < 0 or rank >= running.world_size for rank in ranks):
        raise ValueError("Training gpu_ranks must be distinct global ranks in [0, world_size)")
    if ranks and len(ranks) > torch.cuda.device_count():
        raise ValueError("Training requires one visible CUDA device per local rank")
    config._validate_vocab_config()


def train(config: TrainConfig, *, on_progress=None):
    """Run one training job on CPU, one GPU or the configured distributed ranks."""
    validate_training(config)
    init_logger(config.log_file)
    set_random_seed(config.seed, False)
    _log_training_summary(config)
    if config.training.world_size > 1:
        return launch_distributed(config, on_progress=on_progress)

    from eole.training.worker import train_worker

    return train_worker(config, device_id=0 if config.training.gpu_ranks else -1, on_progress=on_progress)


def _log_training_summary(config: TrainConfig):
    """Log a summary of the training configuration."""
    running_config = config.training

    logger.info("=" * 60)
    logger.info("Training Configuration Summary")
    logger.info("=" * 60)
    logger.info(f"World size: {running_config.world_size}")
    logger.info(f"GPU ranks: {running_config.gpu_ranks}")
    logger.info(f"Parallel mode: {running_config.parallel_mode}")
    logger.info(f"Train steps: {running_config.train_steps}")
    logger.info(f"Batch size: {running_config.batch_size}")
    logger.info(f"Accumulation count: {running_config.accum_count}")
    logger.info("=" * 60)
