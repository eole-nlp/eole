"""Pytorch Distributed utils"""

import torch
import torch.distributed
import logging
import traceback
from datetime import timedelta
from eole.predict import build_predictor
from eole.transforms import get_transforms_cls, make_transforms
from eole.constants import CorpusTask, InferenceConstants
from eole.utils.logging import init_logger, logger
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter


def is_master(config, device_id: int) -> bool:
    """Check if the current process is the master process."""
    return config.gpu_ranks[device_id] == 0


def multi_init(config, device_id: int) -> int:
    """Initialize distributed process group.

    Args:
        config: Running configuration
        device_id: Device ID for this process

    Returns:
        GPU rank of the initialized process
    """
    dist_init_method = "tcp://{master_ip}:{master_port}".format(
        master_ip=config.master_ip, master_port=config.master_port
    )
    dist_world_size = config.world_size

    torch.distributed.init_process_group(
        backend=config.gpu_backend,
        init_method=dist_init_method,
        world_size=dist_world_size,
        rank=config.gpu_ranks[device_id],
        timeout=timedelta(seconds=config.timeout),
        device_id=device_id,
    )

    gpu_rank = torch.distributed.get_rank()

    if not is_master(config, device_id):
        logger.setLevel(logging.WARNING)
        # logger.disabled = True

    return gpu_rank


def cleanup_distributed(*, barrier=True):
    """Cleanup distributed process group."""
    import torch.distributed as dist

    if dist.is_initialized():
        if barrier:
            dist.barrier()
        dist.destroy_process_group()


def spawned_train(process_fn, config, device_id: int, error_queue):
    """Run `process_fn` on `device_id` with distributed training setup.

    Args:
        process_fn: Training function to execute
        config: Full configuration object
        device_id: Device ID for this process
        error_queue: Queue for error reporting
    """
    try:
        gpu_rank = multi_init(config.training, device_id)
        if gpu_rank != config.training.gpu_ranks[device_id]:
            raise AssertionError("An error occurred in Distributed initialization")

        process_fn(config, device_id=device_id)

    except KeyboardInterrupt:
        pass  # killed by parent, do nothing
    except Exception:
        # propagate exception to parent process, keeping original traceback
        error_queue.put((config.training.gpu_ranks[device_id], traceback.format_exc()))
    finally:
        cleanup_distributed()


class InferenceWorker:
    """Worker class for distributed inference operations."""

    def __init__(self, config, device_id: int):
        """Initialize inference worker.

        Args:
            config: Configuration object
            device_id: Device ID for this worker
        """
        self.config = config
        self.device_id = device_id
        self.predictor = None
        self.transforms = None
        self.offset = 0
        self.stride = 1

    def initialize(self):
        """Initialize predictor and transforms."""
        torch.cuda.set_device(self.device_id)
        init_logger(self.config.log_file)

        self.predictor = build_predictor(self.config, self.device_id, logger=logger, report_score=True)

        if self.config.parallel_mode == "tensor_parallel":
            from eole.utils.tensor_parallel import prepare_inference_biases

            prepare_inference_biases(self.predictor.model, self.config.gpu_ranks[self.device_id])

        transforms_cls = get_transforms_cls(self.config._all_transform)
        self.transforms = make_transforms(self.config, transforms_cls, self.predictor.vocabs)

        if self.config.parallel_mode == "data_parallel":
            self.offset = self.device_id
            self.stride = self.config.world_size

    def run(self, command, source, settings):
        """Apply request settings and partition all four operations identically."""
        scoring = command in (InferenceConstants.SCORE_LIST, InferenceConstants.SCORE_FILE)
        if not scoring and command not in (InferenceConstants.INFER_LIST, InferenceConstants.INFER_FILE):
            raise RuntimeError(f"Unknown inference command: {command}")
        self.predictor.update_settings(**(settings or {}))
        if isinstance(source, list) and not source:
            return ([] if scoring else ([], [], [])), False
        infer_iter = build_dynamic_dataset_iter(
            self.config,
            self.transforms,
            self.predictor.vocabs,
            task=CorpusTask.INFER,
            device_id=self.device_id,
            src=source,
            tgt=source if scoring else None,
            offset=self.offset,
            stride=self.stride,
        )
        if scoring:
            self.predictor.with_scores = True
            self.predictor.return_gold_log_probs = True
            return self.predictor._score(infer_iter), False
        result = self.predictor._predict(
            infer_iter,
            infer_iter.transforms,
            self.config.attn_debug,
            self.config.align_debug,
        )
        return result, getattr(self.predictor, "output_limit_reached", False)


def spawned_infer(config, device_id: int, connection):
    """Report startup and each request atomically, including worker tracebacks."""
    completed = False
    try:
        gpu_rank = multi_init(config, device_id)
        if gpu_rank != config.gpu_ranks[device_id]:
            raise RuntimeError("Incorrect inference worker rank")
        worker = InferenceWorker(config, device_id)
        worker.initialize()
        connection.send((None, None))
        while True:
            command, source, settings = connection.recv()
            if command == InferenceConstants.STOP:
                completed = True
                break
            result = worker.run(command, source, settings)
            connection.send((None, result))
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception:
        connection.send((traceback.format_exc(), None))
    finally:
        connection.close()
        # A failed peer may have left a collective unfinished.
        cleanup_distributed(barrier=completed)
