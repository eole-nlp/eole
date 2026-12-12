"""Closed-batch generation timing. Engine adapters consume and return unpadded token IDs."""

import hashlib
import json
import math
from statistics import median
from time import perf_counter

from sacrebleu.metrics import BLEU, CHRF


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def quality(predictions, references, tokenize):
    result = {}
    for key, metric in (("bleu", BLEU(tokenize=tokenize)), ("chrf", CHRF())):
        result[key] = metric.corpus_score(predictions, [references]).score
        result[key + "_signature"] = str(metric.get_signature())
    return result


def percentile(values, fraction):
    """Nearest rank. Each sample represents the latency of one complete batch."""
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def timed(generate, batch, synchronize):
    synchronize()
    start = perf_counter()
    outputs = generate(batch)
    synchronize()
    elapsed = perf_counter() - start
    if len(outputs) != len(batch):
        raise ValueError("Generator changed the number of examples")
    return elapsed, outputs


def measure(generate, prompts, decode, corpus, *, batch_size, limit, warmups, repeats, tokenize, synchronize):
    """Time one profile. Return the raw measurements and all distinct sets of translations."""
    rows = corpus["examples"]
    if not rows or len(rows) != len(prompts) or not all(prompts):
        raise ValueError("Expected one nonempty prompt per example")
    if min(batch_size, limit, repeats) < 1 or warmups < 0 or batch_size > len(rows):
        raise ValueError("Invalid batch size, repetition count, warmup count or generation cap")
    batches = [prompts[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    warm = [timed(generate, batches[i % len(batches)], synchronize)[0] for i in range(warmups)]
    runs = []
    translations = {}
    for _ in range(repeats):
        latencies, outputs = [], []
        for batch in batches:
            seconds, ids = timed(generate, batch, synchronize)
            if any(len(row) > limit for row in ids):
                raise ValueError("Engine exceeded the common output cap")
            latencies.append(seconds)
            outputs.extend(ids)
        seconds = sum(latencies)
        key = digest(outputs)
        if key not in translations:
            texts = [decode(ids).strip() for ids in outputs]
            translations[key] = dict(
                texts=texts,
                empty=sum(not text for text in texts),
                at_cap=sum(len(ids) == limit for ids in outputs),
                **quality(texts, [row["reference"] for row in rows], tokenize),
            )
        count = sum(map(len, outputs))
        runs.append(
            dict(
                batch_seconds=latencies,
                seconds=seconds,
                output_sha256=key,
                output_tokens=count,
                sentences_s=len(rows) / seconds,
                target_tokens_s=count / seconds,
                source_chars_s=sum(len(row["source"]) for row in rows) / seconds,
            )
        )
    combined = [duration for run in runs for duration in run["batch_seconds"]]
    return dict(
        warmup_seconds=warm,
        runs=runs,
        translations=translations,
        median_sentences_s=median(run["sentences_s"] for run in runs),
        median_target_tokens_s=median(run["target_tokens_s"] for run in runs),
        batch_p50_ms=1000 * percentile(combined, 0.50),
        batch_p95_ms=1000 * percentile(combined, 0.95),
    )
