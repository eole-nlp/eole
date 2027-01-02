"""Score source-aligned hypotheses independently of translation."""

from dataclasses import dataclass
import math
import os
from types import SimpleNamespace

from eole.api.execution import inference_ranks
from eole.scorers import get_scorers_cls


@dataclass(frozen=True)
class ScoringResult:
    score: float
    metric: str
    higher_is_better: bool


class ScoringPipeline:
    """Keep one native COMET or MetricX scorer resident until close."""

    def __init__(self, model, *, metric="EOLE-COMET", device=None, devices=None, compute_dtype=None, batch_size=8):
        if metric not in ("EOLE-COMET", "EOLE-COMET-KIWI", "EOLE-XCOMET", "EOLE-METRICX", "EOLE-METRICX-QE"):
            raise ValueError("Expected a native COMET or MetricX metric")
        ranks = inference_ranks(device, devices)
        if len(ranks) > 1:
            raise ValueError("Scoring requires one device")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not os.fspath(model).strip():
            raise ValueError("Expected a scoring checkpoint")
        prefix = "metricx" if metric.startswith("EOLE-METRICX") else "comet"
        config = SimpleNamespace(
            **{
                f"{prefix}_model": os.fspath(model),
                f"{prefix}_device": "cuda" if ranks else "cpu",
                f"{prefix}_compute_dtype": compute_dtype or ("fp16" if ranks else "fp32"),
                f"{prefix}_batch_size": batch_size,
            }
        )
        self.metric = metric
        self._scorer = get_scorers_cls([metric])[metric](config)
        self._scorer.keep_model = True

    def __enter__(self):
        if self._scorer is None:
            raise RuntimeError("ScoringPipeline is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._scorer = None

    def score(self, source: str, hypothesis: str, reference: str | None = None) -> ScoringResult:
        return self.score_batch([source], [hypothesis], None if reference is None else [reference])[0]

    def score_batch(self, sources, hypotheses, references=None) -> list[ScoringResult]:
        if self._scorer is None:
            raise RuntimeError("ScoringPipeline is closed")
        if references is None and self.metric in ("EOLE-COMET", "EOLE-METRICX"):
            raise ValueError(f"{self.metric} requires references")
        if references is not None and self.metric in ("EOLE-COMET-KIWI", "EOLE-METRICX-QE"):
            raise ValueError(f"{self.metric} requires reference-free scoring")
        for rows in [sources, hypotheses] + ([] if references is None else [references]):
            if (
                not isinstance(rows, (list, tuple))
                or len(rows) != len(sources)
                or any(not isinstance(x, str) for x in rows)
            ):
                raise ValueError("Expected equal-length sequences of strings")
        if not sources:
            return []
        values = self._scorer.score_segments(
            list(hypotheses), None if references is None else list(references), list(sources)
        )
        if len(values) != len(sources) or not all(math.isfinite(x) for x in values):
            raise ValueError("Expected one finite score per hypothesis")
        return [ScoringResult(float(x), self.metric, self._scorer.higher_is_better) for x in values]
