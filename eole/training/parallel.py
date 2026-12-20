"""Distributed training launch and global rank assignment."""

import torch
import torch.distributed as dist

from eole.utils.distributed import cleanup_distributed, multi_init


def data_partition(training, device_id):
    """Data replicas read disjoint global shards. Tensor ranks share inputs."""
    if training.world_size > 1 and training.parallel_mode == "data_parallel":
        return training.gpu_ranks[device_id], training.world_size
    return 0, 1


def mean_batch_count(count, device):
    """Match the gradient average with a global token or sentence count."""
    total = torch.tensor(count, device=device, dtype=torch.long)
    dist.all_reduce(total)
    return total.item() / dist.get_world_size()


def broadcast_stop(stop, device):
    """Every rank must leave the loop at the same checkpoint boundary."""
    decision = torch.tensor([stop], device=device, dtype=torch.bool)
    dist.broadcast(decision, src=0)
    return decision.item()


def spawned_train(device_id, config):
    """Initialize one local device and propagate failures to the parent."""
    from eole.training.worker import train_worker

    rank = config.training.gpu_ranks[device_id]
    completed = False
    try:
        torch.cuda.set_device(device_id)
        if multi_init(config.training, device_id) != rank:
            raise RuntimeError("Unexpected process group rank")
        # An unset seed still needs one common initialization across replicas.
        if config.seed <= 0:
            seed = torch.randint(1, 2**31, (1,), device=device_id)
            dist.broadcast(seed, src=0)
            config.seed = seed.item()
        train_worker(config, device_id=device_id)
        completed = True
    except Exception as exc:
        raise RuntimeError(f"Training rank {rank} on local device {device_id} failed") from exc
    finally:
        cleanup_distributed(barrier=completed)


def launch_distributed(config):
    """Let PyTorch supervise local ranks and propagate worker tracebacks."""
    context = torch.multiprocessing.spawn(
        spawned_train, args=(config,), nprocs=len(config.training.gpu_ranks), join=False
    )
    try:
        while not context.join():
            pass
    except BaseException:
        # spawn handles worker failures. A parent interrupt can also end join.
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
        raise
