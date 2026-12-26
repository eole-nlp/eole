"""Loss selection must follow target positions, including each supervised EOS."""

import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from eole.constants import CorpusTask, ModelType
from eole.inputters.text_utils import Numericalizer, clean_example, tensorify
from eole.training.trainer import Trainer
from eole.transforms.sft import SFTConfig, SFTTokenizer


class Vocab(dict):
    @property
    def tokens_to_ids(self):
        return self


VOCAB = Vocab(unk=0, user=1, assistant=2, question=3, answer=4, eos=5, other=6, pad=7)
VOCABS = dict(src=VOCAB, tgt=VOCAB, specials=dict(pad_token="pad", eos_token="eos"), decoder_start_token="")
CHAT = [
    {"role": role, "content": text}
    for role, text in [("user", "question"), ("assistant", "answer"), ("user", "question"), ("assistant", "other")]
]


def make_transform(tmp_path, **options):
    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="unk"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = str(tmp_path / "tokenizer.json")
    tokenizer.save(path)
    config = SFTConfig(path=path, **options)
    obj = SFTTokenizer(
        SimpleNamespace(transforms_configs=SimpleNamespace(sft_tokenize=config), pad_token="pad", eos_token="eos")
    )
    obj.warm_up(VOCABS)
    return obj


def example(transform, task=CorpusTask.TRAIN, messages=CHAT):
    ex = transform.apply(dict(src=json.dumps({"messages": messages}), cid="sample", cid_line_number=0))
    return Numericalizer(VOCABS, ModelType.DECODER, task)(clean_example(ex))


@pytest.mark.parametrize("task", [CorpusTask.TRAIN, CorpusTask.VALID])
@pytest.mark.parametrize("mode,expected", [("assistant", [4, 5, 6, 5]), ("completion", [6, 5]), ("full", None)])
def test_roles_and_normalization(tmp_path, mode, expected, task):
    transform = make_transform(tmp_path, loss_on=mode)
    a = example(transform, task)
    b = example(transform, task, CHAT[:2])
    batch = tensorify(VOCABS, [(a, 0), (b, 1)], "cpu")
    targets = batch["tgt"][0]
    assert batch["src"][0].tolist() == [1, 0, 3, 2, 0, 4, 5, 1, 0, 3, 2, 0, 6]
    assert targets[targets != 7].tolist() == (expected or batch["src"][0, 1:].tolist() + [5])
    trainer = object.__new__(Trainer)
    trainer.batch_objective = None
    trainer.config = SimpleNamespace(normalization="tokens", zero_out_prompt_loss=False)
    trainer.accum_count_scheduler = SimpleNamespace(current_value=2)
    trainer.train_loss = SimpleNamespace(tgt_shift_index=0, padding_idx=7)
    count = next(trainer._accum_batches([(batch, 0), (batch, 1)]))[1]
    assert count == 2 * ({"full": 19, "completion": 4, "assistant": 6}[mode])
    logits = torch.zeros((*batch["tgt"].shape, 8), requires_grad=True)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), batch["tgt"].flatten(), ignore_index=7).backward()
    assert torch.equal(logits.grad.abs().sum(-1) > 0, batch["tgt"] != 7)


def test_paired_and_inference_match(tmp_path):
    transform = make_transform(tmp_path)
    prompt = transform.apply(dict(src=CHAT[:1], cid="infer"))
    pair = transform.apply(dict(src="question", tgt="answer"))
    assert pair["src_ids"] == prompt["src_ids"] + [4, 5]
    assert pair["loss_mask"] == [False] * len(prompt["src_ids"]) + [True, True]
    with pytest.raises(ValueError, match="final assistant"):
        transform.apply(dict(src=CHAT[:1]))


@pytest.mark.parametrize("algorithm", ["reinforce", "grpo"])
@pytest.mark.parametrize("limit", ["max_length", "max_completion_length"])
def test_reward_references_must_be_complete(tmp_path, algorithm, limit):
    transform = make_transform(tmp_path, loss_on="completion", **{limit: 6 if limit == "max_length" else 2})
    transform.full_config.training = SimpleNamespace(rl_algorithm=algorithm, rl_gen_max_length=2)
    assert transform.apply(dict(src="question", tgt="answer"))["src_ids"][-1] == VOCAB["eos"]
    # Dropping just EOS or cutting the answer itself both invalidate a reward reference.
    for answer in ("answer other", "answer other answer"):
        with pytest.raises(ValueError, match="Truncated reward reference|exceeds the context"):
            transform.apply(dict(src="question", tgt=answer), is_train=True)


def test_truncation_preserves_first_answer_and_no_false_eos(tmp_path):
    transform = make_transform(tmp_path, max_length=3, max_completion_length=2)
    ex = example(transform, messages=CHAT[:3] + [dict(role="assistant", content="answer answer other")])
    assert ex["src"]["src_ids"] == [2, 0, 4]
    assert ex["tgt"]["tgt_ids"] == [7, 4, 4]


def test_sft_rejects_mismatched_vocab_and_legacy_mask(tmp_path):
    transform = make_transform(tmp_path)
    with pytest.raises(ValueError, match="vocabulary"):
        transform.warm_up(dict(VOCABS, tgt=Vocab(VOCAB, pad=99)))
    transform.full_config.training = SimpleNamespace(zero_out_prompt_loss=True)
    with pytest.raises(ValueError, match="zero_out_prompt_loss"):
        transform.warm_up(VOCABS)


def test_sft_inherits_unlimited_context_unless_configured(tmp_path):
    transform = make_transform(tmp_path, max_completion_length=1)
    assert transform.config.max_length is None
    messages = [dict(role="user", content="question " * 4100), dict(role="assistant", content="answer other")]
    item = example(transform, messages=messages)
    assert len(item["src"]["src_ids"]) > 4096
    assert item["tgt"]["tgt_ids"][-1] == VOCAB["answer"]
    with pytest.raises(ValueError, match="at least 2"):
        SFTConfig(max_length=1)


def test_shared_prompt_across_training_rollout_and_eval(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path
    from eole.training.preference import Pairs
    from eole.training.rollout import split_examples

    transform = make_transform(tmp_path, loss_on="completion", max_completion_length=2)
    question = "question 你好 🌱"
    messages = [dict(role="user", content=question), CHAT[1]]
    item = example(transform, messages=messages)
    batch = tensorify(VOCABS, [(item, 0)], "cpu")
    prompts, refs = split_examples(batch, transform.pad)
    expected = [1, 0, 3, 0, 0, 2, 0]
    assert item["src"]["src_ids"] == expected + [4]
    assert prompts[0].tolist() == expected
    assert refs[0].tolist() == [4, 5]
    pairs = Pairs(tmp_path, 1, transform.tokenizer, "cpu", 5, transform.config, False, pad=7)
    prompt, chosen, _ = pairs.encode(dict(prompt=question, chosen="answer", rejected="other"))
    assert prompt.tolist() == expected
    assert chosen.tolist() == [4, 5]

    evaluate = runpy.run_path(str(Path(__file__).parents[1] / "recipes/rl/evaluate.py"))["evaluate"]

    def generate(model, prompt, pad, eos, limit, greedy):
        assert prompt.tolist() == expected
        assert (pad, eos) == (7, 5)
        return torch.tensor([4])

    def score(*args, **kwargs):
        return dict(entropy=torch.zeros(1), sequence_log_probs=torch.zeros(1))

    monkeypatch.setitem(evaluate.__wrapped__.__globals__, "generate", generate)
    monkeypatch.setitem(evaluate.__wrapped__.__globals__, "score_completions", score)
    checkpoint = (torch.nn.Linear(1, 1), 7, 5, len(expected))
    report = evaluate(
        checkpoint, checkpoint, transform.tokenizer, [dict(prompt=question, answer="answer")], 42, 1, True
    )
    assert report["summary"]["accuracy"] == 1


@pytest.mark.parametrize("algorithm", ["reinforce", "grpo"])
def test_rollout_context_and_line_number(tmp_path, algorithm):
    transform = make_transform(tmp_path, loss_on="completion", max_length=10)
    cfg = transform.full_config
    cfg.training = SimpleNamespace(rl_algorithm=algorithm, rl_gen_max_length=3)
    cfg.model = SimpleNamespace(decoder=SimpleNamespace(max_position_embeddings=7))
    row = dict(src="question", tgt="answer", cid="train", cid_line_number=3)
    assert transform.apply(row.copy())["src_ids"] == [1, 0, 3, 2, 0, 4, 5]
    cfg.training.rl_gen_max_length += 1
    with pytest.raises(ValueError, match="train:4: .*8 positions.*limit of 7"):
        transform.apply(row.copy())
    with pytest.raises(ValueError, match="train:4: .*padding or EOS"):
        transform.apply(dict(row, tgt="eos"))


def test_resume_checks_loaded_vocab(tmp_path, monkeypatch):
    from eole.training import worker

    cfg = make_transform(tmp_path).full_config
    cfg.training = SimpleNamespace(train_from="checkpoint", update_vocab=False)
    cfg.n_sample = 0
    monkeypatch.setattr(worker, "prepare_pretrained_embeddings", lambda *args: None)
    tokens = list(VOCAB)
    tokens[3], tokens[4] = tokens[4], tokens[3]
    metadata = dict(vocab=dict(VOCABS, src=tokens, tgt=tokens))
    initializer = object.__new__(worker.TrainingInitializer)
    with pytest.raises(ValueError, match="src vocabulary"):
        initializer._prepare_vocabs_and_transforms(cfg, {"sft_tokenize": SFTTokenizer}, metadata)


@pytest.mark.parametrize("invalid", ["pad", "eos", "answer other"])
def test_streaming_pair_error_location(tmp_path, invalid):
    from eole.training.preference import Pairs

    transform = make_transform(tmp_path, max_completion_length=2)
    path = tmp_path / "pairs.jsonl"
    row = dict(prompt="question", chosen="answer", rejected="other")
    path.write_text(json.dumps(row) + "\n\n" + json.dumps(dict(row, chosen=invalid)))
    pairs = Pairs(path, 1, transform.tokenizer, "cpu", 5, transform.config, False, pad=7, context=6)
    stream = iter(pairs)
    assert next(stream)[0]["pairs"][0][1].tolist() == [4, 5]
    with pytest.raises(ValueError, match="pairs.jsonl:3: .*([Ee][Oo][Ss]|completion limit)"):
        next(stream)
    pairs.context = 5
    with pytest.raises(ValueError, match="pairs.jsonl:1: .*exceeds"):
        next(iter(pairs))


def test_served_conversation_matches_training_prefix(tmp_path):
    from eole.server.model import Model

    model = Model()
    model.config = SimpleNamespace(transforms=["sft_tokenize"], chat_template="unused")
    transform = make_transform(tmp_path)
    served = model.apply_chat_template(CHAT[:-1])
    prompt = transform.apply(dict(src=served, cid="infer"))
    training = transform.apply(dict(src=CHAT))
    assert training["src_ids"] == prompt["src_ids"] + [6, 5]
    model.loaded = True
    model.engine = SimpleNamespace(transform_pipe=SimpleNamespace(transforms=[transform]))
    assert model.count_tokens(served, is_chat_prompt=True) == len(prompt["src_ids"])
    for output in ('{"messages": []}', '{"messages": ["hi"]}', served):
        assert model.count_tokens(output) == len(transform.tokenize_string(output)[0])
