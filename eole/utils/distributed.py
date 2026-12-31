"""Pytorch Distributed utils"""

import logging
import pickle
import torch.distributed
from datetime import timedelta
from typing import List, Any

from eole.utils.logging import logger

# Constants
DEFAULT_BUFFER_SIZE = 10485760  # 10MB in bytes
DEFAULT_MAX_GATHER_SIZE = 4096  # Max size for all_gather_list
ENCODING_BASE = 255  # Base for size encoding (supports up to 65k)
ENCODING_MODULO = 256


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

    return gpu_rank


def cleanup_distributed(*, barrier=True):
    """Cleanup distributed process group."""
    import torch.distributed as dist

    if dist.is_initialized():
        if barrier:
            dist.barrier()
        dist.destroy_process_group()


def all_reduce_and_rescale_tensors(tensors: List, rescale_denom: float, buffer_size: int = DEFAULT_BUFFER_SIZE):
    """All-reduce and rescale tensors in chunks of the specified size.

    Args:
        tensors: list of Tensors to all-reduce
        rescale_denom: denominator for rescaling summed Tensors
        buffer_size: all-reduce chunk size in bytes (default: 10MB)
    """
    # Keep the first occurrence order of each group across ranks. Local
    # device indices may differ, so sorting by device number is unsafe.
    groups = {}
    for tensor in tensors:
        if tensor.layout != torch.strided:
            raise ValueError("Distributed gradient reduction requires dense strided tensors")
        if tensor.numel():
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor)
    for group in groups.values():
        _reduce_group(group, rescale_denom, buffer_size)


def _reduce_group(tensors, rescale_denom, buffer_size):
    """Pack one dtype and device in logical order, regardless of local strides."""
    capacity = buffer_size // tensors[0].element_size()
    buffer = None
    pending = []
    filled = 0

    def flush():
        torch.distributed.all_reduce(buffer[:filled])
        buffer[:filled].div_(rescale_denom)
        for tensor, view in pending:
            tensor.copy_(view)
        pending.clear()

    for tensor in tensors:
        size = tensor.numel()
        if size > capacity:
            # Direct collectives also need identical storage order across ranks.
            contiguous = tensor.contiguous()
            torch.distributed.all_reduce(contiguous)
            contiguous.div_(rescale_denom)
            if contiguous is not tensor:
                tensor.copy_(contiguous)
            continue

        if buffer is None:
            buffer = tensor.new_empty(capacity)
        if filled + size > capacity:
            flush()
            filled = 0
        view = buffer[filled : filled + size].view_as(tensor)
        view.copy_(tensor)
        pending.append((tensor, view))
        filled += size

    if pending:
        flush()


def all_gather_list(data: Any, max_size: int = DEFAULT_MAX_GATHER_SIZE) -> List[Any]:
    """Gathers arbitrary data from all nodes into a list.

    Args:
        data: Data to gather from this node
        max_size: Maximum size in bytes for encoded data (default: 4096)

    Returns:
        List of data from all nodes in the world

    Raises:
        ValueError: If encoded data exceeds max_size
    """
    world_size = torch.distributed.get_world_size()

    # Initialize or reuse buffers
    if not hasattr(all_gather_list, "_in_buffer") or max_size != all_gather_list._in_buffer.size(0):
        all_gather_list._in_buffer = torch.empty(max_size, dtype=torch.uint8, device="cuda")
        all_gather_list._out_buffers = [
            torch.empty(max_size, dtype=torch.uint8, device="cuda") for _ in range(world_size)
        ]

    in_buffer = all_gather_list._in_buffer
    out_buffers = all_gather_list._out_buffers

    # Encode data
    enc = pickle.dumps(data)
    enc_size = len(enc)

    if enc_size + 2 > max_size:
        raise ValueError(f"encoded data exceeds max_size: {enc_size + 2}")

    assert max_size < ENCODING_BASE * ENCODING_MODULO, "max_size must be < ENCODING_BASE * ENCODING_MODULO"

    # Encode size using 2 bytes (supports up to ~65k)
    in_buffer[0] = enc_size // ENCODING_BASE
    in_buffer[1] = enc_size % ENCODING_BASE
    in_buffer[2 : enc_size + 2].copy_(torch.frombuffer(bytearray(enc), dtype=torch.uint8))

    # All-gather buffers
    torch.distributed.all_gather(out_buffers, in_buffer)

    # Decode results from all nodes
    results = []
    for i in range(world_size):
        out_buffer = out_buffers[i]
        size = (ENCODING_BASE * out_buffer[0].item()) + out_buffer[1].item()

        bytes_list = bytes(out_buffer[2 : size + 2].tolist())
        result = pickle.loads(bytes_list)
        results.append(result)

    return results


def broadcast_from_rank_zero(tensor, parallel_gpu):
    """Share selected tokens/scores, avoiding a full-vocabulary transfer."""
    if parallel_gpu > 1:
        torch.distributed.broadcast(tensor, src=0)
    return tensor
