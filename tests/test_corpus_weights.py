from collections import Counter
from itertools import islice
from types import SimpleNamespace

import pytest

from eole.config.training import TrainingConfig
from eole.constants import CorpusTask, ModelType
from eole.inputters.dynamic_iterator import DynamicDatasetIter, SequentialMixer
from eole.inputters.text_corpus import ParallelCorpus
from eole.transforms.misc import FilterTooLongConfig, FilterTooLongTransform


def dataset(adjust=True, task=CorpusTask.TRAIN, weights=(1, 1), scores=(1, 0), bucket_size=120):
    # A always survives. B loses half its examples to length, then half the rest to score.
    corpora = {
        "a": ParallelCorpus("a", [["a"]] * 40, None, [scores[0]] * 40),
        "b": ParallelCorpus("b", [["b"], ["b", "b"]] * 20, None, [scores[0], 1, scores[1], 1] * 10),
    }
    config = SimpleNamespace(transforms_configs=SimpleNamespace(filtertoolong=FilterTooLongConfig(src_seq_length=1)))
    data = DynamicDatasetIter(
        corpora=corpora,
        corpora_info={
            name: SimpleNamespace(weight=w, transforms=["filtertoolong"]) for name, w in zip(corpora, weights)
        },
        transforms={"filtertoolong": FilterTooLongTransform(config)},
        vocabs={"specials": {}, "decoder_start_token": ""},
        model_type=ModelType.ENCODER_DECODER,
        task=task,
        batch_type="sents",
        batch_size=4,
        batch_size_multiple=1,
        score_threshold=0.5,
        bucket_size=bucket_size,
        adjust_corpus_weights=adjust,
    )
    data.numericalizer = lambda ex: ex
    data.num_workers = 0
    data._init_datasets(None)
    return data


def counts(data, n):
    return [Counter(ex["cid"] for ex in bucket) for bucket, _ in islice(data._bucketing(), n)]


def test_default_mixes_before_filtering():
    assert not TrainingConfig().adjust_corpus_weights
    assert counts(dataset(False), 2) == [{"a": 60, "b": 15}] * 2


def test_adjustment_targets_surviving_examples():
    assert counts(dataset(), 3) == [{"a": 60, "b": 15}, {"a": 24, "b": 24}, {"a": 24, "b": 24}]
    assert counts(dataset(weights=(2, 1)), 2)[1] == {"a": 40, "b": 20}


def test_empty_buckets_and_disabled_corpus():
    assert counts(dataset(weights=(1, 0)), 1) == [{"a": 120}]
    with pytest.raises(ValueError, match="No training examples"):
        counts(dataset(scores=(0, 0)), 5)


def test_validation_remains_sequential():
    data = dataset(task=CorpusTask.VALID)
    assert isinstance(data.mixer, SequentialMixer)
    assert counts(data, 2) == [{"a": 40, "b": 10}]


def test_rejected_corpus_returns_to_base_weight_and_can_recover():
    data = dataset()
    buckets = data._bucketing()
    next(buckets)
    data.corpora["b"].sco[:] = [0] * 40
    for _ in range(3):
        bucket, _ = next(buckets)
        assert {ex["cid"] for ex in bucket} == {"a"}
    assert data.mixer.adjusted == {"a": 1, "b": 1}
    data.corpora["b"].sco[:] = [1] * 40
    next(buckets)
    assert data.mixer.adjusted["b"] == pytest.approx(2)


@pytest.mark.parametrize("adjust", [False, True])
def test_transient_empty_bucket_does_not_stop_training(adjust):
    data = dataset(adjust, bucket_size=4)
    data.corpora["a"].sco[:2] = [0, 0]
    data.corpora["b"].sco[:2] = [0, 0]
    assert counts(data, 2) == [{}, {"a": 2}]
