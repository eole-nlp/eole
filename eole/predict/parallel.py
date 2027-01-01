"""Coordination for native, synchronous multi-GPU inference."""

import traceback
from multiprocessing.connection import wait
from threading import Lock
from time import monotonic

import torch

from eole.constants import CorpusTask, InferenceConstants as Command
from eole.data.batching import build_dynamic_dataset_iter
from eole.predict import build_predictor
from eole.predict.inference import request_settings
from eole.transforms import get_transforms_cls, make_transforms
from eole.utils.distributed import cleanup_distributed, multi_init
from eole.utils.logging import init_logger, logger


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


def _validate_tensor_split(model, size):
    """Reject unsupported text projections before allocating worker models."""
    decoder = getattr(model, "decoder", None)
    if getattr(decoder, "decoder_type", None) in ("rnn", "cnn"):
        raise ValueError("tensor_parallel requires a Transformer decoder. Use data_parallel for RNN or CNN models.")
    for stack in (getattr(model, "encoder", None), decoder):
        for name in ("heads", "heads_kv", "cross_attn_heads_kv", "transformer_ff"):
            width = getattr(stack, name, None)
            if width and width % size:
                raise ValueError(f"tensor_parallel requires {name}={width} to be divisible by world_size={size}")


class ParallelInference:
    """One synchronous request at a time, with a duplex pipe per worker."""

    def __init__(self, config):
        if sorted(config.gpu_ranks) != list(range(config.world_size)):
            raise ValueError("Parallel inference requires one local GPU rank per process, numbered from 0")
        self.data_parallel = config.parallel_mode == "data_parallel"
        if self.data_parallel and getattr(config.model, "architecture", None) in (
            "transformer_encoder_scorer",
            "transformer_encoder_decoder_scorer",
        ):
            # These predictors read the entire file directly, bypassing the iterator.
            raise ValueError("File-based quality estimation does not support data parallelism")
        if not self.data_parallel and config.data_type == "text":
            _validate_tensor_split(config.model, config.world_size)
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
                if command == Command.INFER_LIST and settings and settings.get("collect_usage"):
                    replies, usage = zip(*replies)
                    self.generation_usage = (
                        merge_rows(usage, len(source)) if self.data_parallel else usage[self.ranks.index(0)]
                    )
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


def prepare_inference_biases(model, rank):
    """Count replicated row-parallel biases once when summing partial outputs."""
    if rank == 0:
        return
    from eole.models.model_saver import TP_ROW_PARALLEL_LAYERS

    with torch.no_grad():
        for module in model.modules():
            if getattr(module, "parallel_gpu", 1) > 1:
                for name in TP_ROW_PARALLEL_LAYERS:
                    bias = getattr(getattr(module, name, None), "bias", None)
                    if bias is not None:
                        bias.zero_()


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
            prepare_inference_biases(self.predictor.model, self.config.gpu_ranks[self.device_id])

        transforms_cls = get_transforms_cls(self.config._all_transform)
        self.transforms = make_transforms(self.config, transforms_cls, self.predictor.vocabs)

        if self.config.parallel_mode == "data_parallel":
            self.offset = self.device_id
            self.stride = self.config.world_size

    def run(self, command, source, settings):
        """Apply request settings and partition all four operations identically."""
        scoring = command in (Command.SCORE_LIST, Command.SCORE_FILE)
        if not scoring and command not in (Command.INFER_LIST, Command.INFER_FILE):
            raise RuntimeError(f"Unknown inference command: {command}")
        if isinstance(source, list) and not source:
            reply = ([] if scoring else ([], [], [])), False
            if command == Command.INFER_LIST and settings and settings.get("collect_usage"):
                return reply, []
            return reply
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
        with request_settings(self.predictor, settings, scoring=scoring):
            if scoring:
                return self.predictor._score(infer_iter), False
            result = self.predictor._predict(
                infer_iter,
                infer_iter.transforms,
                self.config.attn_debug,
                self.config.align_debug,
            )
            reply = result, getattr(self.predictor, "output_limit_reached", False)
            if command == Command.INFER_LIST and settings and settings.get("collect_usage"):
                return reply, self.predictor.generation_usage
            return reply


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
            if command == Command.STOP:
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
