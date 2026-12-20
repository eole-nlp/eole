"""Coordination for native, synchronous multi-GPU inference."""

from multiprocessing.connection import wait
from threading import Lock
from time import monotonic

import torch

from eole.constants import InferenceConstants as Command


def merge_rows(shards, expected=None):
    """Invert corpus.load's block assignment (index // world_size) % world_size."""
    size = len(shards)
    count = sum(map(len, shards))
    if expected is not None and count != expected:
        raise RuntimeError(f"Expected {expected} results, received {count}")
    rows = []
    for start in range(0, count, size):
        local_block, device = divmod(start // size, size)
        offset = local_block * size
        rows.extend(shards[device][offset : offset + min(size, count - start)])
    if len(rows) != count:
        raise RuntimeError("Inconsistent data-parallel shard lengths")
    return rows


class ParallelInference:
    """One synchronous request at a time, with a duplex pipe per worker."""

    def __init__(self, config):
        from eole.utils.distributed_workers import spawned_infer

        if sorted(config.gpu_ranks) != list(range(config.world_size)):
            raise ValueError("Parallel inference requires one local GPU rank per process, numbered from 0")
        self.data_parallel = config.parallel_mode == "data_parallel"
        if self.data_parallel and getattr(config.model, "architecture", None) in (
            "transformer_encoder_scorer",
            "transformer_encoder_decoder_scorer",
        ):
            # These predictors read the entire file directly, bypassing the iterator.
            raise ValueError("File-based quality estimation does not support data parallelism")
        self.ranks = tuple(config.gpu_ranks)
        self.processes = []
        self.connections = []
        self.lock = Lock()
        self.output_limit_reached = False
        mp = torch.multiprocessing.get_context("spawn")
        try:
            for device in range(config.world_size):
                parent, child = mp.Pipe()
                self.connections.append(parent)
                proc = mp.Process(target=spawned_infer, args=(config, device, child))
                try:
                    proc.start()
                finally:
                    child.close()
                self.processes.append(proc)
            self._receive()  # All workers loaded before sending potentially large requests.
        except BaseException:
            self._shutdown(abort=True)
            raise

    def _receive(self):
        pending = {conn: i for i, conn in enumerate(self.connections)}
        results = [None] * len(pending)
        while pending:
            for conn in wait(pending):
                device = pending.pop(conn)
                rank = self.ranks[device]
                try:
                    error, result = conn.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError(f"Inference worker rank {rank} disconnected") from exc
                if error:
                    raise RuntimeError(f"Inference worker rank {rank} failed\n{error}")
                results[device] = result
        return results

    def run(self, command, source, settings):
        with self.lock:
            if not self.connections:
                raise RuntimeError("Parallel inference workers are closed")
            try:
                for rank, conn in zip(self.ranks, self.connections):
                    try:
                        conn.send((command, source, settings))
                    except OSError as exc:
                        raise RuntimeError(f"Inference worker rank {rank} disconnected") from exc
                replies = self._receive()
                return self._combine(command, source, replies)
            except BaseException:
                # A peer may still be in a collective or have an unread response.
                self._shutdown(abort=True)
                raise

    def _combine(self, command, source, replies):
        predicting = command in (Command.INFER_LIST, Command.INFER_FILE)
        if predicting:
            self.output_limit_reached = any(limit for _, limit in replies)
        if not self.data_parallel:
            return replies[self.ranks.index(0)][0]

        expected = len(source) if isinstance(source, list) else None
        values = [value for value, _ in replies]
        if not predicting:
            return merge_rows(values, expected)
        for scores, estims, preds in values:
            if len(scores) != len(preds) or (estims is not None and len(estims) != len(preds)):
                raise RuntimeError("Misaligned worker predictions and scores")
        scores, estims, preds = zip(*values)
        if all(x is None for x in estims):
            estimates = None
        else:
            estimates = merge_rows([x if x is not None else [] for x in estims], sum(map(len, preds)))
        return merge_rows(scores, expected), estimates, merge_rows(preds, expected)

    def close(self):
        with self.lock:
            self._shutdown(abort=False)

    def _shutdown(self, abort):
        for conn in self.connections:
            if not abort:
                try:
                    conn.send((Command.STOP, None, None))
                except OSError:
                    pass
            conn.close()
        self.connections.clear()
        deadline = monotonic() + (0 if abort else 10)
        for proc in self.processes:
            proc.join(max(0, deadline - monotonic()))
            if proc.is_alive():
                proc.terminate()
        for proc in self.processes:
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
        self.processes.clear()
