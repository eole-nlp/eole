"""Distributed training worker entry point."""

import traceback

from eole.utils.distributed import cleanup_distributed, multi_init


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
