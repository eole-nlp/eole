"""Reporting must be independent of how examples are batched."""

import sys
from unittest.mock import Mock, patch

import pytest

from eole.training.reporting import StdoutReportMgr
from eole.training.statistics import Statistics


def pairs(n, accuracy):
    loss = 1 - accuracy
    return Statistics(
        n_batchs=1,
        n_sents=n,
        loss=loss * n,
        loss_units=n,
        computed_metrics={"preference_accuracy": accuracy, "dpo_loss": loss},
    )


@pytest.mark.parametrize("partition", [[3, 1], [1, 1, 1, 1]])
def test_pair_reporting_and_reset(partition):
    manager = StdoutReportMgr(report_every=len(partition), start_time=0)
    interval = Statistics()
    total = Statistics()
    with patch("eole.training.statistics.logger.info") as log:
        for step, size in enumerate(partition, 1):
            batch = pairs(size, float(step != len(partition)))
            interval.update(batch)
            total.update(batch)
            interval = manager.report_training(step, 10, 0.1, None, interval)
        log.assert_called_once()
        assert "preference_accuracy: 0.75" in str(log.call_args)
    assert total.scalars() == {"preference_accuracy": 0.75, "dpo_loss": 0.25, "loss": 0.25}
    assert interval.scalars() == {}
    interval.update(pairs(1, 0))
    assert interval.computed_metrics["preference_accuracy"] == 0


def test_policy_reports_pool_rewards_and_preserve_throughput(monkeypatch):
    stats = Statistics()
    for n, reward in [(3, 1.0), (1, 0.0)]:
        partial = Statistics()
        partial.update(
            Statistics(
                n_tokens=2 * n,
                n_batchs=1,
                n_sents=n,
                loss_units=n,
                loss=-n,
                computed_metrics={"reward": reward, "reward_std": 0.0},
                std_metrics={"reward_std": "reward"},
            )
        )
        stats.update(partial)
    assert stats.computed_metrics["reward"] == 0.75
    assert stats.computed_metrics["reward_std"] == pytest.approx((3 / 16) ** 0.5)
    assert stats.scalars()["loss"] == -1
    writer = Mock()
    trackio = Mock()
    monkeypatch.setitem(sys.modules, "trackio", trackio)
    stats.log_tensorboard("train", writer, 0.01, None, 4)
    stats.log_trackio("train", 0.01, None, 4)
    tb = {name: value for (name, value, _), _ in writer.add_scalar.call_args_list}
    for values in (tb, trackio.log.call_args.args[0]):
        assert values["train/reward"] == 0.75 and values["train/tgtper"] > 0
        assert values["train/lr"] == 0.01
        assert not {"train/ppl", "train/xent", "train/accuracy"} & values.keys()
    with patch("eole.training.reporting.logger.info") as log:
        StdoutReportMgr(1)._report_step(0.01, None, 4, train_stats=stats)
        assert "perplexity" not in str(log.call_args_list)


def test_different_denominators_and_corpus_metrics():
    stats = Statistics()
    for groups, responses, tokens, value in [(1, 4, 6, 1.0), (2, 12, 2, 0.0)]:
        stats.update(
            Statistics(
                loss_units=responses,
                computed_metrics={"flat_groups": value, "gold_nll": value, "reward": value},
                metric_weights={"flat_groups": groups, "gold_nll": tokens},
            )
        )
    assert stats.computed_metrics == {"flat_groups": 1 / 3, "gold_nll": 0.75, "reward": 0.25}
    valid = Statistics(loss=4, n_tokens=2)
    valid.update(Statistics(computed_metrics={"bleu": 7}))
    valid.update(Statistics(computed_metrics={"comet": 0.8}))
    assert valid.scalars()["bleu"] == 7 and valid.scalars()["comet"] == 0.8
    assert valid.scalars()["ppl"] == pytest.approx(7.389056)
