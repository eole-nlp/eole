"""Contracts for the training entry point and rank supervision."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from eole.training import launcher, parallel


def job(world_size, ranks, mode="data_parallel"):
    return SimpleNamespace(
        training=SimpleNamespace(
            resume_mode="restart", world_size=world_size, gpu_ranks=ranks, parallel_mode=mode, comet_data=None
        ),
        seed=42,
        log_file=None,
        _validate_vocab_config=Mock(),
    )


def test_decoder_only_reinforce_requires_prompt_boundary():
    from eole.training.trainer_rl import RLTrainer

    with pytest.raises(ValueError, match="Decoder-only REINFORCE"):
        RLTrainer(
            model=SimpleNamespace(is_decoder_only=True),
            train_loss=None,
            valid_loss=None,
            scoring_preparator=None,
            valid_scorers={},
            optim=None,
            config=None,
            n_gpu=0,
            gpu_rank=0,
            with_align=False,
            rl_loss_compute=None,
            reward_scorers={},
            rl_reward_metric="BLEU",
            vocabs={},
            model_config=None,
        )


def test_trainer_compatibility():
    from eole.trainer import Trainer
    from eole.training.trainer import Trainer as Implementation
    from eole.training.trainer_rl import RLTrainer

    assert Trainer is Implementation
    assert issubclass(RLTrainer, Trainer)


@pytest.mark.parametrize("size,ranks", [(2, []), (0, []), (2, [0, 0]), (2, [-1]), (2, [2])])
def test_invalid_topology(size, ranks):
    with pytest.raises(ValueError, match="world_size|gpu_ranks"):
        launcher.validate_training(job(size, ranks))


def test_device_count_and_comet_checks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    config = job(2, [0, 1])
    with pytest.raises(ValueError, match="visible CUDA"):
        launcher.validate_training(config)
    config.training.comet_data = "features"
    with pytest.raises(ValueError, match="COMET.*one process"):
        launcher.validate_training(config)


def test_comet_rejects_ordered_stream():
    config = job(1, [])
    config.training.comet_data = "features"
    config.training.rl_ordered_stream = True
    with pytest.raises(ValueError, match="COMET.*rl_ordered_stream"):
        launcher.validate_training(config)


@pytest.mark.parametrize("ranks,device", [([], -1), ([0], 0)])
def test_single_worker_launcher(ranks, device, monkeypatch):
    config = job(1, ranks)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(launcher, "_log_training_summary", Mock())
    monkeypatch.setattr(launcher, "init_logger", Mock())
    monkeypatch.setattr(launcher, "set_random_seed", Mock())
    with patch("eole.training.worker.train_worker") as worker:
        launcher.train(config)
        worker.assert_called_once_with(config, device_id=device, on_progress=None)
    config._validate_vocab_config.assert_called_once()


def test_global_partitions_on_two_hosts():
    for ranks in ([0, 1], [2, 3]):
        config = job(4, ranks)
        for device, rank in enumerate(ranks):
            assert parallel.data_partition(config.training, device) == (rank, 4)
        config.training.parallel_mode = "tensor_parallel"
        assert parallel.data_partition(config.training, 1) == (0, 1)
    assert parallel.data_partition(job(1, []).training, -1) == (0, 1)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_uses_local_device_and_global_rank(fail):
    config = job(4, [2, 3])
    with (
        patch("torch.cuda.set_device") as select,
        patch.object(parallel, "multi_init", return_value=3),
        patch.object(parallel, "cleanup_distributed") as cleanup,
        patch("eole.training.worker.train_worker") as worker,
    ):
        if fail:
            worker.side_effect = ValueError("injected failure")
            with pytest.raises(RuntimeError, match="rank 3 on local device 1") as error:
                parallel.spawned_train(1, config)
            assert error.value.__cause__ is worker.side_effect
        else:
            parallel.spawned_train(1, config)
        select.assert_called_once_with(1)
        worker.assert_called_once_with(config, device_id=1, on_progress=None)
        cleanup.assert_called_once_with(barrier=not fail)


def test_parent_interrupt_reaps_workers():
    process = Mock()
    process.is_alive.side_effect = [True, False]
    context = Mock(processes=[process])
    context.join.side_effect = KeyboardInterrupt
    config = job(4, [2])
    with patch("torch.multiprocessing.spawn", return_value=context) as spawn, pytest.raises(KeyboardInterrupt):
        parallel.launch_distributed(config)
    assert spawn.call_args.kwargs["nprocs"] == 1
    process.terminate.assert_called_once()
    process.join.assert_called_once()


def _check_mixed_gradients(rank):
    from eole.utils.distributed import all_reduce_and_rescale_tensors

    # Opposite layouts across ranks exercise both packing and direct reductions.
    values = torch.tensor([[1.0001, 2.0002], [3.0003, 4.0004]])
    for buffer_size in (64, 16, 8):
        bf16 = torch.tensor([rank + 1], dtype=torch.bfloat16)
        fp32 = values.clone() if rank == 0 else values.t().contiguous().t()
        other = torch.full((2, 2), 2.0 * rank)
        all_reduce_and_rescale_tensors([bf16, fp32, other], 2.0, buffer_size=buffer_size)
        assert bf16.item() == 1.5
        torch.testing.assert_close(fp32, values, rtol=0, atol=0)
        torch.testing.assert_close(other, torch.ones_like(other))


def _check_unused_experts(rank):
    from eole.training.trainer import GradientSynchronizer

    model = torch.nn.ModuleList([torch.nn.Linear(2, 1, bias=False) for _ in range(3)])
    synchronizer = GradientSynchronizer(model, 2, "data_parallel")
    # Same number of gradients on each rank, but for different experts.
    model[rank](torch.full((1, 2), 2.0 * (rank + 1))).sum().backward()
    synchronizer.synchronize()
    for i in range(2):
        torch.testing.assert_close(model[i].weight.grad, torch.full((1, 2), float(i + 1)))
    assert model[2].weight.grad is None

    # A rank with no local gradients must still participate.
    model.zero_grad(set_to_none=True)
    if rank == 0:
        model[2](torch.full((1, 2), 6.0)).sum().backward()
    synchronizer.synchronize()
    assert model[0].weight.grad is None and model[1].weight.grad is None
    torch.testing.assert_close(model[2].weight.grad, torch.full((1, 2), 3.0))

    # Unsupported layouts must fail on both ranks without hanging a peer.
    model.zero_grad(set_to_none=True)
    if rank == 0:
        model[0].weight.grad = torch.ones(1, 2).to_sparse()
    with pytest.raises(ValueError, match="dense strided"):
        synchronizer.synchronize()


def _check_replicated_lora(rank):
    from eole.training.trainer import GradientSynchronizer

    model = torch.nn.Module()
    for name in ("linear_query", "down_proj"):
        layer = torch.nn.Module()
        setattr(model, name, layer)
        layer.lora_A = torch.nn.Parameter(torch.zeros(1))
        layer.lora_B = torch.nn.Parameter(torch.zeros(1))
    model.linear_query.lora_A.grad = torch.tensor([rank + 1.0])
    model.linear_query.lora_B.grad = torch.tensor([rank + 4.0])
    if rank == 1:
        model.down_proj.lora_B.grad = torch.tensor([7.0])
    GradientSynchronizer(model, 2, "tensor_parallel").synchronize()
    assert model.linear_query.lora_A.grad.item() == 3.0
    assert model.linear_query.lora_B.grad.item() == rank + 4.0
    assert model.down_proj.lora_A.grad is None
    assert model.down_proj.lora_B.grad.item() == 7.0


def _check_collectives(rank, rendezvous):
    from datetime import timedelta
    from eole.training.trainer import GradientSynchronizer

    torch.distributed.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=20)
    )
    try:
        # Two uneven batches have three examples with gradients 2, 3 and 4.
        model = torch.nn.Linear(1, 1, bias=False)
        denominator = parallel.mean_batch_count(rank + 1, "cpu")
        model.weight.grad = torch.tensor([[2.0 if rank == 0 else 7.0]]) / denominator
        GradientSynchronizer(model, 2, "data_parallel").synchronize()
        assert model.weight.grad.item() == pytest.approx(3.0)
        assert not parallel.broadcast_stop(rank == 1, "cpu")
        assert parallel.broadcast_stop(rank == 0, "cpu")
        _check_mixed_gradients(rank)
        _check_unused_experts(rank)
        _check_replicated_lora(rank)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="requires Gloo"
)
def test_gradient_normalization_and_stop_on_cpu(tmp_path):
    torch.multiprocessing.spawn(_check_collectives, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_tensor_checkpoint_uses_global_offset():
    from eole.models.model import BaseModel

    config = job(4, [2, 3], "tensor_parallel")
    with patch("eole.models.model.get_device", return_value="local") as device:
        assert BaseModel._setup_device_and_offset(None, config.training, 1) == ("local", 3)
        device.assert_called_once_with(device_id=1)


@pytest.fixture
def distributed_recipe(tmp_path):
    import socket

    import yaml
    from tests.journey_utils import ROOT

    recipe = yaml.safe_load((ROOT / "recipes/wmt17/smoke.yaml").read_text())
    for corpus in recipe["data"].values():
        for key in ("path_src", "path_tgt"):
            corpus[key] = str(ROOT / corpus[key])
    # Use a small prebuilt vocabulary so no tokenizer training is needed.
    recipe.pop("transforms_configs")
    recipe.update(
        transforms=[],
        src_vocab=str(ROOT / "tests/data/vocab-train.src"),
        tgt_vocab=str(ROOT / "tests/data/vocab-train.src"),
        save_data=str(tmp_path / "data"),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    recipe["training"].update(
        model_path=str(tmp_path / "model"),
        train_steps=4,
        save_checkpoint_steps=2,
        valid_steps=2,
        master_port=port,
        timeout=30,
    )
    return recipe


requires_two_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not torch.distributed.is_available() or not torch.distributed.is_nccl_available(),
    reason="requires two GPUs and NCCL",
)


@pytest.mark.distributed
@requires_two_gpus
def test_distributed_training_failure(distributed_recipe, tmp_path):
    from eole import TrainingPipeline

    distributed_recipe["data"]["train"]["path_src"] = str(tmp_path / "missing-file")
    pipeline = TrainingPipeline(distributed_recipe, devices=[0, 1])
    before = set(torch.multiprocessing.active_children())
    with pytest.raises(
        torch.multiprocessing.ProcessRaisedException, match=r"Training rank [01] on local device"
    ) as exc:
        pipeline.train()
    assert "missing-file" in str(exc.value)
    assert set(torch.multiprocessing.active_children()) <= before


@pytest.mark.distributed
@requires_two_gpus
@pytest.mark.parametrize("mode", ["data_parallel", "tensor_parallel"])
def test_distributed_training_resume(tmp_path, mode, distributed_recipe):
    from pathlib import Path

    from safetensors.torch import load_file
    from eole import TrainingPipeline

    recipe = distributed_recipe
    # Resume restarts the corpus iterator. Keep the samples identical so
    # the comparison isolates model and optimizer restoration.
    for key in ("path_src", "path_tgt"):
        path = tmp_path / key
        path.write_text(Path(recipe["data"]["train"][key]).read_text().splitlines(keepends=True)[0] * 64)
        recipe["data"]["train"][key] = str(path)
    recipe["training"].update(dropout=[0.0], attention_dropout=[0.0])
    model = tmp_path / "model"
    progress = []
    for step in (2, 4):
        recipe["training"]["train_steps"] = step
        pipeline = TrainingPipeline(recipe, devices=[0, 1], parallel_mode=mode)

        def callback(event):
            progress.append(event.step)

        if step == 2:
            result = pipeline.train(on_progress=callback)
        else:
            result = pipeline.resume(model / "step_2", on_progress=callback)
        assert result.step == step and result.world_size == 2
        assert progress == list(range(1, step + 1))
        checkpoint = model / f"step_{step}"
        assert result.checkpoint == checkpoint
        assert (checkpoint / "model.00.safetensors").is_file()
        state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        assert state["training_step"] == step + 1
        assert (model / "optimizer.pt").read_bytes() == (checkpoint / "optimizer.pt").read_bytes()

    recipe["training"]["model_path"] = str(tmp_path / "uninterrupted")
    reference = TrainingPipeline(recipe, devices=[0, 1], parallel_mode=mode).train()
    torch.testing.assert_close(
        load_file(checkpoint / "model.00.safetensors"),
        load_file(reference.checkpoint / "model.00.safetensors"),
    )


def test_unseeded_workers_share_the_initial_seed():
    config = job(2, [0, 1])
    config.seed = -1
    seed = torch.tensor([123])
    with (
        patch("torch.cuda.set_device"),
        patch.object(parallel, "multi_init", return_value=1),
        patch.object(parallel, "cleanup_distributed"),
        patch("torch.randint", return_value=seed),
        patch("torch.distributed.broadcast") as broadcast,
        patch("eole.training.worker.train_worker"),
    ):
        parallel.spawned_train(1, config)
    broadcast.assert_called_once_with(seed, src=0)
    assert config.seed == 123


def test_training_dataset_uses_global_partition(monkeypatch):
    from eole.inputters.text_corpus import ParallelCorpus

    corpus = ParallelCorpus("train", "hf://dataset/src", "hf://dataset/tgt")
    rows = [{"src": str(i), "tgt": str(i)} for i in range(19)]
    monkeypatch.setattr(corpus, "_load_hf_dataset", lambda _: rows)
    partitions = []
    for ranks in ([0, 1], [2, 3]):
        config = job(4, ranks)
        for device in range(2):
            offset, stride = parallel.data_partition(config.training, device)
            partitions.extend(int(row["src"]) for row in corpus.load(offset, stride))
    assert sorted(partitions) == list(range(len(rows)))


@pytest.mark.parametrize("device", [0, 1])
def test_local_leader_reports_progress_and_result(device):
    config = job(4, [2, 3])
    sender = Mock()
    with (
        patch("torch.cuda.set_device"),
        patch.object(parallel, "multi_init", return_value=2 + device),
        patch.object(parallel, "cleanup_distributed"),
        patch("eole.training.worker.train_worker") as worker,
    ):
        parallel.spawned_train(device, config, sender, report_progress=True)
    callback = worker.call_args.kwargs["on_progress"]
    if device == 0:
        assert callback == sender.send
        sender.send.assert_called_once_with(worker.return_value)
    else:
        assert callback is None
        sender.send.assert_not_called()
    sender.close.assert_called_once()
