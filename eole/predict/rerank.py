"""Rescore detokenized n-best lists in source order."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

from eole.scorers import get_scorers_cls


def build_qe(options):
    cls = get_scorers_cls([options.scorer])[options.scorer]
    prefix = "metricx" if options.scorer == "EOLE-METRICX-QE" else "comet"
    settings = {
        f"{prefix}_model": options.model_path,
        f"{prefix}_device": options.device,
        f"{prefix}_compute_dtype": options.compute_dtype,
        f"{prefix}_batch_size": options.batch_size,
    }
    return cls(SimpleNamespace(**settings))


def rerank_file(config, scores, estims, preds):
    options = config.reranking
    source_path = Path(options.source_path or config.src)
    audit = Path(options.output_jsonl) if options.output_jsonl else None
    if audit and audit.resolve() in {Path(p).resolve() for p in (config.src, source_path, config.output)}:
        raise ValueError("Use a separate reranking output_jsonl path")
    with source_path.open(encoding="utf-8") as stream:
        sources = [line.rstrip("\r\n") for line in stream]
    if len(sources) != len(preds) or len(scores) != len(preds) or (estims is not None and len(estims) != len(preds)):
        raise ValueError("Expected one candidate group per source line")

    texts, repeated = [], []
    for i, group in enumerate(preds):
        if len(group) < options.return_n_best or len(group) != len(scores[i]):
            raise ValueError(f"Invalid candidate or score count on line {i + 1}")
        texts.extend(group)
        repeated.extend([sources[i]] * len(group))
    scorer = build_qe(options)
    quality = scorer.score_segments(texts, None, repeated)
    if len(quality) != len(texts):
        raise ValueError("Expected one quality score per candidate")

    selected_scores, selected_preds = [], []
    selected_estims = [] if estims is not None else None
    offset = 0
    reports = []
    for i, group in enumerate(preds):
        candidates = []
        for j, text in enumerate(group):
            generation, qe = float(scores[i][j]), float(quality[offset + j])
            if not math.isfinite(generation) or not math.isfinite(qe):
                raise ValueError(f"Nonfinite candidate score on line {i + 1}")
            utility = qe if scorer.higher_is_better else -qe
            combined = (1 - options.weight) * generation + options.weight * utility
            candidates.append(
                dict(original_rank=j + 1, text=text, generation_score=generation, quality_score=qe, score=combined)
            )
        offset += len(group)
        candidates.sort(key=lambda c: c["score"], reverse=True)
        indices = [c["original_rank"] - 1 for c in candidates[: options.return_n_best]]
        selected_scores.append([scores[i][j] for j in indices])
        selected_preds.append([group[j] for j in indices])
        if estims is not None:
            selected_estims.append([estims[i][j] for j in indices])
        if audit:
            reports.append(dict(line=i + 1, source=sources[i], candidates=candidates))
    if audit:
        with audit.open("w", encoding="utf-8") as stream:
            for report in reports:
                stream.write(json.dumps(report, ensure_ascii=False) + "\n")
    return selected_scores, selected_estims, selected_preds
