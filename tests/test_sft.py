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
    transform = make_transform(tmp_path, loss_on="completion", **{limit: 2})
    transform.full_config.training = SimpleNamespace(rl_algorithm=algorithm)
    assert transform.apply(dict(src="question", tgt="answer"))["src_ids"][-1] == VOCAB["eos"]
    # Dropping just EOS or cutting the answer itself both invalidate a reward reference.
    for answer in ("answer other", "answer other answer"):
        with pytest.raises(ValueError, match="Truncated reward reference"):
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
