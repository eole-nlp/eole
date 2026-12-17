"""The decoding options pick the strategy, once, for every predictor.

Three copies of this choice used to live in `translator`, `generator` and `encoder`,
and they disagreed: the encoder ignored the presence penalty, and it passed
`sampling_temp=` to a constructor that only knows `temperature`, so asking an
encoder for sampling raised `TypeError`.
"""

import inspect
from types import SimpleNamespace

import pytest
import torch

from eole.predict.beam_search import BeamSearch, BeamSearchLM
from eole.predict.decode_strategy import (
    build_decode_strategy,
    decoding_kwargs,
    sampling_requested,
)
from eole.predict.greedy_search import GreedySearch, GreedySearchLM

DEFAULTS = dict(
    _tgt_pad_idx=0,
    _tgt_bos_idx=1,
    _tgt_eos_idx=2,
    _tgt_unk_idx=3,
    _tgt_start_with=1,
    _exclusion_idxs=set(),
    n_best=1,
    # beam search reads the coverage-penalty flag from the scorer at build time
    global_scorer=SimpleNamespace(has_cov_pen=False),
    min_length=0,
    block_ngram_repeat=0,
    replace_unk=False,
    ban_unk_token=False,
    add_estimator=False,
    temperature=1.0,
    top_k=0,
    top_p=0.0,
    beam_size=5,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    stepwise_penalty=False,
    ratio=0.0,
    dump_beam="",
)


def predictor(**overrides):
    return SimpleNamespace(**{**DEFAULTS, **overrides})


def build(**overrides):
    return build_decode_strategy(predictor(**overrides), batch_size=2, max_length=12, attn_debug=False)


def test_no_sampling_option_selects_beam_search():
    strategy = build()

    assert isinstance(strategy, BeamSearch)
    assert strategy.beam_size == 5
    assert strategy.max_length == 12
    assert strategy.batch_size == 2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_forced_tokens_keep_their_score_and_skip_pad_and_eos_rows(dtype):
    strategy = build(beam_size=1, _tgt_eos_idx=[2, 3], _tgt_pad_idx=-1)
    prefix = torch.tensor([[1, 4, 5, 6], [1, 2, 3, -1]])
    strategy.initialize(torch.zeros(2, 4, 8), torch.tensor([4, 3]), target_prefix=prefix)
    logits = torch.arange(14, dtype=dtype).reshape(2, 7) / 7
    for token in [4, 5, 6]:
        actual = strategy.target_prefixing(logits.clone())
        expected = logits.clone()
        expected[0] -= 10000
        expected[0, token] = logits[0, token]
        torch.testing.assert_close(actual, expected)
        strategy.alive_seq = torch.cat((strategy.alive_seq, prefix[:, :1]), dim=1)
    torch.testing.assert_close(strategy.target_prefixing(logits.clone()), logits)


def test_top_k_selects_the_sampling_strategy():
    """This is the call that used to raise `TypeError: sampling_temp` on an encoder."""

    strategy = build(top_k=3)

    assert isinstance(strategy, GreedySearch)
    assert strategy.top_k == 3


def test_top_p_selects_the_sampling_strategy():
    assert isinstance(build(top_p=0.9), GreedySearch)


def test_a_presence_penalty_selects_the_sampling_strategy():
    """The encoder used to ignore it and beam-search anyway."""

    assert isinstance(build(presence_penalty=0.5), GreedySearch)
    assert isinstance(build(frequency_penalty=0.5), GreedySearch)


def test_speculative_decoding_selects_sampling_for_a_language_model_only():
    """A translator has no speculative path: the flag must leave it in beam search."""

    assert isinstance(build(self_speculative_decoding=True), BeamSearch)
    assert isinstance(
        build_decode_strategy(predictor(self_speculative_decoding=True), 2, 12, False, language_model=True),
        GreedySearchLM,
    )


def test_language_model_variants_are_built_on_request():
    assert isinstance(
        build_decode_strategy(predictor(), 2, 12, False, language_model=True),
        BeamSearchLM,
    )
    assert isinstance(
        build_decode_strategy(predictor(top_k=3), 2, 12, False, language_model=True),
        GreedySearchLM,
    )


def test_beam_search_refuses_to_dump_beams():
    with pytest.raises(ValueError, match="dump_beam"):
        build(dump_beam="/tmp/beam")


@pytest.mark.parametrize(
    "strategy_cls,extra",
    [
        (
            GreedySearch,
            (
                "temperature",
                "top_k",
                "top_p",
                "beam_size",
                "presence_penalty",
                "frequency_penalty",
            ),
        ),
        (
            GreedySearchLM,
            (
                "temperature",
                "top_k",
                "top_p",
                "beam_size",
                "presence_penalty",
                "frequency_penalty",
            ),
        ),
        (BeamSearch, ("beam_size", "stepwise_penalty", "ratio")),
        (BeamSearchLM, ("beam_size", "stepwise_penalty", "ratio")),
    ],
)
def test_the_builder_only_passes_options_the_strategy_accepts(strategy_cls, extra):
    """`sampling_temp=` reached `GreedySearch` and raised `TypeError`; nothing checks a dict."""

    passed = set(decoding_kwargs(predictor(), batch_size=1, max_length=4, attn_debug=False)) | set(extra)
    accepted = set(inspect.signature(strategy_cls.__init__).parameters)

    assert passed <= accepted, f"{strategy_cls.__name__} does not accept {sorted(passed - accepted)}"


def test_the_predicate_stays_false_without_sampling_options():
    translator = predictor()
    language_model = predictor(self_speculative_decoding=True)

    assert not sampling_requested(translator)
    assert not sampling_requested(translator, language_model=True)
    # speculative decoding only means sampling for the predictor that implements it
    assert not sampling_requested(language_model)
    assert sampling_requested(language_model, language_model=True)
    assert sampling_requested(predictor(presence_penalty=0.5))
