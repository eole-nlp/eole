"""Offline training and generation using the same tiny decoder across objectives."""

import copy
import json

import pytest
import torch

from eole import TrainingPipeline
from eole.models.model_saver import TrainingModelSaver
from eole.constants import CorpusTask
from eole.inputters.dynamic_iterator import build_dynamic_dataset_iter
from eole.training.completion import score_completions
from eole.training.rollout import cached_group, generate, split_examples
from eole.training.worker import prepare_trainer
from tests.recovery_utils import base_model, recipe, tokenizer


def reload_checkpoint(cfg, checkpoint, device=-1):
    config = TrainingPipeline(cfg, devices=[] if device < 0 else [device]).config
    config.training.train_from = str(checkpoint)
    config.training.reset_optim = "none"
    return prepare_trainer(config, device)


@pytest.mark.parametrize("objective", ["sft", "dpo", "reinforce", "grpo"])
def test_train_reload_validate_predict(tmp_path, objective, monkeypatch):
    check_training(tmp_path, objective, monkeypatch, -1)


@pytest.mark.parametrize("torch_compile", [False, True])
def test_training_rejects_inference_compile(tmp_path, monkeypatch, torch_compile):
    monkeypatch.setattr("eole.training.launcher.EOLE_TORCH_COMPILE", True)
    tokenizer(tmp_path)
    cfg = recipe(tmp_path, "sft", "trained")
    cfg["training"]["torch_compile"] = torch_compile
    with pytest.raises(ValueError, match=r"EOLE_TORCH_COMPILE=1.*training\.torch_compile"):
        TrainingPipeline(cfg, devices=[]).train(train_steps=2)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("torch_compile", [False, True], ids=["eager", "compiled"])
def test_cuda_train_reload_validate_predict(tmp_path, monkeypatch, torch_compile):
    check_training(tmp_path, "sft", monkeypatch, 0, torch_compile)


def check_training(tmp_path, objective, monkeypatch, device, torch_compile=False):
    name = "decoder" if objective == "reinforce" else objective
    if objective == "sft":
        tokenizer(tmp_path)
    else:
        base_model(tmp_path)
    row = dict(messages=[dict(role="user", content="q"), dict(role="assistant", content="yes")])
    if objective == "dpo":
        row = dict(prompt="q", chosen="yes", rejected="no")
    (tmp_path / f"{name}.jsonl").write_text((json.dumps(row) + "\n") * 2)
    cfg = recipe(tmp_path, name, "trained")
    if objective in ("reinforce", "grpo"):
        cfg["training"].update(rl_reward_metric="CHRF", rl_gen_max_length=4)
    cfg["training"]["torch_compile"] = torch_compile
    cfg["training"]["gpu_ranks"] = [] if device < 0 else [device]
    live = []
    expected_prompt = torch.tensor([4, 6, 7, 5, 6], device="cpu" if device < 0 else "cuda:0")
    weights = []
    predictions = []
    save = TrainingModelSaver._save_optimizer

    def capture(saver):
        live.append(copy.deepcopy(saver.optim.state_dict()["optimizer"]["state"]))
        model = saver.model
        weights.append(copy.deepcopy(model.state_dict()))
        training = model.training
        try:
            predictions.append(generate(model.eval(), expected_prompt, 0, 2, 4, greedy=True))
        finally:
            model.train(training)
        save(saver)

    monkeypatch.setattr(TrainingModelSaver, "_save_optimizer", capture)
    events = []
    result = TrainingPipeline(cfg).train(train_steps=2, on_progress=events.append)
    context, trainer = reload_checkpoint(cfg, result.checkpoint, device)
    try:
        assert trainer.optim.training_step == 3
        state = trainer.optim.state_dict()["optimizer"]["state"]
        assert state and len(live) == 2
        assert any(not torch.equal(v["exp_avg"], live[0][i]["exp_avg"]) for i, v in live[1].items())
        torch.testing.assert_close(state, live[1], rtol=0, atol=0)
        if objective == "dpo":
            _, valid = trainer.batch_objective.datasets(context.config)
            prompt, answer, _ = next(iter(valid))[0]["pairs"][0]
            key = "dpo_loss"
        else:
            valid = build_dynamic_dataset_iter(
                context.config, context.transforms, context.vocabs, task=CorpusTask.VALID, device_id=device
            )
            valid = list(valid)
            prompts, answers = split_examples(valid[0][0], 0)
            prompt, answer = prompts[0], answers[0]
            key = "xent"
        # Independent literal IDs guard the two rendering calls and shifted EOS label.
        assert torch.equal(prompt, expected_prompt)
        assert answer.tolist() == [8, 2]
        stats = trainer.validate(valid).scalars()
        assert stats[key] == pytest.approx(events[-1].validation_metrics[key])
        model = trainer.model.eval()
        original = model._orig_mod if torch_compile else model
        torch.testing.assert_close(original.state_dict(), weights[-1], rtol=0, atol=0)
        predicted = generate(model, prompt, 0, 2, 4, greedy=True)
        assert torch.equal(predicted, predictions[-1])
        assert 0 not in predicted and (len(predicted) == 4 or predicted[-1] == 2)
        assert 2 not in predicted[:-1]
    finally:
        trainer.report_manager.close()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cached_response_logprobs(tmp_path, monkeypatch):
    base_model(tmp_path)
    _, trainer = reload_checkpoint(recipe(tmp_path, "sft", "check"), tmp_path / "base/step_1", 0)
    try:
        model = trainer.model.eval()
        ids = torch.tensor([[0, 0, 4, 6, 7, 5, 6], [4, 6, 7, 10, 11, 5, 6]], device="cuda")
        prompts = [ids[0, 2:], ids[1]]
        fixed = torch.tensor([[2, 2, 2], [8, 9, 2]], device="cuda")
        responses = [fixed[0, :1], fixed[1]]
        # Fix only the draws. The decoder, KV cache and log probabilities are real.
        draws = iter(fixed.T)
        monkeypatch.setattr(torch, "multinomial", lambda probs, n: next(draws)[:, None])
        cached = cached_group(model, ids, 2, 0, 2, 3)
        assert model.decoder.cache_seqlens is None
        with torch.no_grad():
            full = score_completions(model, prompts, responses, 0, exclude_pad=True)
        for i, (tokens, lp) in enumerate(cached):
            torch.testing.assert_close(tokens, responses[i])
            torch.testing.assert_close(lp, full["token_log_probs"][i, : len(tokens)], atol=2e-5, rtol=2e-5)
    finally:
        trainer.report_manager.close()
