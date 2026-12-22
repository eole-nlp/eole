"""Distributed inference contracts, including the actual corpus partition rule."""

import socket
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from eole.constants import InferenceConstants as Command
from eole.constants import CorpusTask, ModelType
from eole.inference_engine import InferenceEnginePY
from eole.inputters.dynamic_iterator import DynamicDatasetIter
from eole.inputters.text_corpus import ParallelCorpus
from eole.predict.parallel import InferenceWorker, ParallelInference, merge_rows, prepare_inference_biases


@pytest.mark.parametrize("size", [2, 3, 4])
def test_restore_corpus_order(size):
    for count in range(2 * size * size + 2):
        rows = [str(i) for i in range(count)]
        corpus = ParallelCorpus("infer", rows, None)
        shards = [[ex["src"] for ex in corpus.load(rank, size)] for rank in range(size)]
        assert merge_rows(shards, count) == rows
    with pytest.raises(RuntimeError, match="shard"):
        merge_rows([[], [1]])
    with pytest.raises(RuntimeError, match="Expected"):
        merge_rows([[1], []], 2)


def test_dataset_partition(monkeypatch):
    corpus = ParallelCorpus("infer", "hf://dataset/src", None)
    rows = [{"src": str(i)} for i in range(7)]
    monkeypatch.setattr(corpus, "_load_hf_dataset", lambda _: rows)
    shards = [[ex["src"] for ex in corpus.load(rank, 2)] for rank in range(2)]
    assert merge_rows(shards) == [row["src"] for row in rows]


def test_right_padded_generation_keeps_whole_prompts():
    dataset = DynamicDatasetIter.__new__(DynamicDatasetIter)
    dataset.task = CorpusTask.INFER
    dataset.model_type = ModelType.DECODER
    dataset.batch_type = "sents"
    dataset.left_pad = False
    rows = [({"src": {"src_ids": [1] * length, "src": ["x"]}}, i) for i, length in enumerate([1, 2, 2, 3])]
    assert [len(batch) for batch in dataset.batch_iter(rows, 4)] == [1, 2, 1]
    dataset.left_pad = True
    assert [len(batch) for batch in dataset.batch_iter(rows, 4)] == [4]


def test_prediction_metadata_and_nbest():
    engine = InferenceEnginePY.__new__(InferenceEnginePY)
    engine.config = SimpleNamespace(world_size=2)
    pool = engine._parallel = ParallelInference.__new__(ParallelInference)
    pool.data_parallel = True
    pool.ranks = [0, 1]

    def result(rows, limit):
        return ([[i, -i] for i in rows], [[i] for i in rows], [[str(i)] for i in rows]), limit

    replies = [result([0, 1, 4], False), result([2, 3], True)]
    assert pool._combine(Command.INFER_LIST, ["repeat"] * 5, replies) == result(range(5), True)[0]
    assert engine.output_limit_reached
    pool._combine(Command.INFER_FILE, "src", [result([0], False), result([], False)])
    assert not engine.output_limit_reached
    pool.data_parallel = False
    pool.ranks = [1, 0]
    assert pool._combine(Command.INFER_FILE, "src", replies) == replies[1][0]


@pytest.mark.parametrize("command", [Command.SCORE_LIST, Command.SCORE_FILE, Command.INFER_LIST, Command.INFER_FILE])
def test_worker_partition_and_settings(command, monkeypatch):
    build = Mock()
    monkeypatch.setattr("eole.predict.parallel.build_dynamic_dataset_iter", build)
    worker = InferenceWorker(SimpleNamespace(attn_debug=False, align_debug=False), 1)
    worker.predictor = Mock(max_length=50, return_gold_log_probs=False)
    worker.predictor.update_settings.side_effect = vars(worker.predictor).update

    def score(iterator):
        assert worker.predictor.return_gold_log_probs and worker.predictor.with_scores
        assert worker.predictor.max_length == 11
        return []

    worker.predictor._score.side_effect = score
    worker.offset, worker.stride = 1, 2
    source = ["a", "b", "c"] if command in (Command.SCORE_LIST, Command.INFER_LIST) else "file"
    worker.run(command, source, {"max_length": 11})
    worker.predictor.update_settings.assert_called_once_with(max_length=11)
    assert worker.predictor.max_length == 50
    kwargs = build.call_args.kwargs
    assert (kwargs["src"], kwargs["offset"], kwargs["stride"]) == (source, 1, 2)
    if command in (Command.SCORE_LIST, Command.SCORE_FILE):
        assert kwargs["tgt"] == source
        assert worker.predictor.return_gold_log_probs is False
    else:
        assert kwargs["tgt"] is None


def test_replicated_bias_counted_once():
    layer = torch.nn.Module()
    layer.parallel_gpu = 2
    for name in ("down_proj", "final_linear", "up_proj"):
        setattr(layer, name, torch.nn.Linear(2, 2))
        getattr(layer, name).bias.data.fill_(1)
    prepare_inference_biases(layer, 0)
    assert layer.down_proj.bias.tolist() == [1, 1]
    prepare_inference_biases(layer, 1)
    assert layer.down_proj.bias.tolist() == layer.final_linear.bias.tolist() == [0, 0]
    assert layer.up_proj.bias.tolist() == [1, 1]


@pytest.mark.parametrize("crash", [True, False])
def test_failure_on_later_rank_aborts_pending_request(crash):
    # Rank zero never replies. A rank-ordered blocking read would hang here.
    pool = ParallelInference.__new__(ParallelInference)
    pool.lock = Lock()
    pool.ranks = (0, 1)
    pool.processes = [Mock(), Mock()]
    workers = list(pool.processes)
    first, peer = torch.multiprocessing.Pipe()
    second, failing = torch.multiprocessing.Pipe()
    pool.connections = [first, second]
    try:
        if crash:
            failing.close()
        else:
            failing.send(("injected failure", None))
        message = "rank 1 disconnected" if crash else "rank 1 failed.*"
        with pytest.raises(RuntimeError, match=message) as error:
            pool.run(Command.INFER_LIST, ["one"], None)
        if not crash:
            assert "injected failure" in str(error.value)
        assert first.closed and second.closed
        for proc in workers:
            proc.terminate.assert_called_once()
        with pytest.raises(RuntimeError, match="closed"):
            pool.run(Command.INFER_LIST, [], None)
        pool.close()
    finally:
        peer.close()
        failing.close()


@pytest.mark.distributed
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not torch.distributed.is_available() or not torch.distributed.is_nccl_available(),
    reason="requires two GPUs and NCCL",
)
@pytest.mark.parametrize("mode", ["data_parallel", "tensor_parallel"])
def test_two_gpu_inference(mode, tmp_path):
    from eole.config.run import PredictConfig
    from tests.journey_utils import ROOT

    rows = ["this is the", "I have", "the", "of this", "this is the"]
    path = tmp_path / "input"
    path.write_text("\n".join(rows) + "\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def run(size):
        config = PredictConfig(
            model_path=str(ROOT / "tests/test_model_lm"),
            src=str(path),
            output=str(tmp_path / "pred"),
            gpu_ranks=list(range(size)),
            world_size=size,
            parallel_mode=mode,
            master_port=port,
            compute_dtype="fp32",
            self_attn_backend="pytorch",
            batch_size=2,
            batch_type="sents",
            beam_size=2,
            n_best=2,
            top_k=0,
            top_p=0.0,
            self_speculative_decoding=False,
            max_length=4,
            max_length_ratio=0,
            min_length=0,
        )
        engine = InferenceEnginePY(config)
        try:
            predictions = engine.infer_list(rows)[2]
            assert predictions == engine.infer_file()[2]
            assert engine.infer_list(rows[:1])[2] == predictions[:1] == predictions[-1:]
            scores = engine.score_list(rows)
            assert scores == engine.score_file()
            if size > 1:
                engine.infer_list(rows, settings={"max_length": 1})
                assert engine.output_limit_reached
                assert engine.infer_list([]) == ([], [], [])
                assert not engine.output_limit_reached
                assert engine.score_list([]) == []
                assert engine.infer_list(rows)[2] == predictions
                processes = list(engine._parallel.processes)
                processes[1].kill()
                processes[1].join(5)
                with pytest.raises(RuntimeError, match="rank 1 disconnected"):
                    engine.infer_list(rows)
                assert not any(proc.is_alive() for proc in processes)
            return predictions, scores
        finally:
            engine.terminate()

    expected, baseline = run(1)
    predictions, scores = run(2)
    assert predictions == expected
    for actual, ref in zip(scores, baseline, strict=True):
        assert actual[0] == pytest.approx(ref[0], rel=1e-4)
        assert actual[2] == ref[2]
        length = actual[2]
        assert actual[1][:length] == pytest.approx(ref[1][:length], abs=1e-4)
