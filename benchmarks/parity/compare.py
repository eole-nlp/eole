"""Compare paired reports. Stop numerical comparison when their prefixes stop matching."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def require_same(left, right, fields):
    for key in fields:
        if left[key] != right[key]:
            raise ValueError(f"Incompatible {key}")


def finite(values):
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected nonempty finite measurements")
    return values


def compare_trace(reference, candidate):
    require_same(reference, candidate, ["inputs", "model", "limit", "torch", "gpu"])
    if reference["mode"] != "greedy" or candidate["mode"] not in ("greedy", "mtp", "dflash2", "int8"):
        raise ValueError("Expected a greedy reference and a supported candidate")
    if candidate["mode"] == "dflash2" and not candidate.get("drafter"):
        raise ValueError("Missing DFlash2 checkpoint identity")
    if candidate["mode"] == "int8" and candidate["dense_int8"] < 1:
        raise ValueError("No INT8 projections")
    if not reference["results"]:
        raise ValueError("Empty trace")
    differences = []
    errors = []
    matches = drafted = accepted = prefix_ties = 0
    for i, (left, right) in enumerate(zip(reference["results"], candidate["results"], strict=True)):
        if candidate["mode"] in ("mtp", "dflash2"):
            if right["drafted"] < 1 or not 0 <= right["accepted"] <= right["drafted"]:
                raise ValueError("Missing or invalid speculation counters")
            drafted += right["drafted"]
            accepted += right["accepted"]
        matches += left["text"] == right["text"]
        a, b = left["steps"], right["steps"]
        for steps in (a, b):
            if not 0 < len(steps) <= reference["limit"]:
                raise ValueError("Invalid trace length")
            for row in steps:
                finite([row["score"], row["margin"]])
                if row["margin"] < 0:
                    raise ValueError("Non-greedy selection")
        for index, (x, y) in enumerate(zip(a, b)):
            if x["token"] != y["token"]:
                differences.append(dict(prompt=i, index=index, reference=x, candidate=y))
                break
            prefix_ties += min(x["margin"], y["margin"]) == 0
            errors.append(abs(x["score"] - y["score"]))
        else:
            if len(a) != len(b):
                differences.append(dict(prompt=i, index=min(len(a), len(b)), lengths=[len(a), len(b)]))
    result = dict(
        prompts=len(reference["results"]),
        text_matches=matches,
        token_matches=len(reference["results"]) - len(differences),
        first_differences=differences,
        tied_first_differences=sum(
            min(d["reference"]["margin"], d["candidate"]["margin"]) == 0 for d in differences if "reference" in d
        ),
        reference_at_limit=sum(len(r["steps"]) == reference["limit"] for r in reference["results"]),
        candidate_at_limit=sum(len(r["steps"]) == candidate["limit"] for r in candidate["results"]),
        matched_prefix_tokens=len(errors),
        matched_prefix_ties=prefix_ties,
        max_selected_score_delta=max(errors, default=None),
        mean_selected_score_delta=mean(errors) if errors else None,
    )
    if candidate["mode"] == "int8":
        result["dense_int8"] = candidate["dense_int8"]
    if drafted:
        result.update(
            draft_length=candidate["draft"], drafted=drafted, accepted=accepted, acceptance=accepted / drafted
        )
    if "code" in reference or "code" in candidate:
        ref, trial = reference["code"], candidate["code"]
        if not ref or ref.keys() != trial.keys():
            raise ValueError("Incompatible coding tasks")
        result.update(
            reference_passed=sum(ref.values()),
            candidate_passed=sum(trial.values()),
            regressions=[task for task in ref if ref[task] and not trial[task]],
        )
    if "tokens_s" in reference and "tokens_s" in candidate:
        a, b = finite([reference["tokens_s"], candidate["tokens_s"]])
        if min(a, b) <= 0:
            raise ValueError("Expected positive throughput")
        result.update(speedup=b / a, reference_tokens_s=a, candidate_tokens_s=b)
    for key in ("stream", "peak_bytes"):
        if reference.get(key) and candidate.get(key):
            result["reference_" + key] = reference[key]
            result["candidate_" + key] = candidate[key]
    if "chrf" in reference or "chrf" in candidate:
        a, b = finite([reference["chrf"], candidate["chrf"]])
        result.update(reference_chrf=a, candidate_chrf=b, delta_chrf=b - a)
    return result


def compare_scoring(reference, candidate):
    require_same(
        reference, candidate, ["metric", "checkpoint", "data_sha256", "batch_size", "max_length", "device", "gpu"]
    )
    a, b = finite(reference["scores"]), finite(candidate["scores"])
    errors = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return dict(
        segments=len(a),
        reference_mean=mean(a),
        candidate_mean=mean(b),
        mean_absolute_error=mean(errors),
        max_absolute_error=max(errors),
        mean_shift=mean(b) - mean(a),
    )


def compare_audio(reference, candidate):
    left, right = reference["comparison"], candidate["comparison"]
    require_same(
        left,
        right,
        [
            "model",
            "revision",
            "data_sha256",
            "prompt_sha256",
            "examples",
            "normalize",
            "precision",
            "language",
            "task",
            "beam_size",
            "limit",
            "device",
        ],
    )
    outputs = []
    for run in (reference, candidate):
        groups = run["measurements"]["transcripts"]
        if len(groups) != 1:
            raise ValueError("Unstable transcripts across repeats")
        out = next(iter(groups.values()))
        if out["empty"] or out["capped"] or len(out["texts"]) != left["examples"] or not out["texts"]:
            raise ValueError("Incomplete audio outputs")
        outputs.append(out)
    a, b = outputs
    finite([a["wer"], b["wer"]])
    return dict(
        clips=len(a["texts"]),
        text_matches=sum(x == y for x, y in zip(a["texts"], b["texts"])),
        reference_wer=a["wer"],
        candidate_wer=b["wer"],
        delta_wer=b["wer"] - a["wer"],
    )


if __name__ == "__main__":
    functions = {"trace": compare_trace, "audio": compare_audio, "scoring": compare_scoring}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=functions)
    parser.add_argument("reports", type=Path, nargs=2, metavar="REPORT")
    args = parser.parse_args()
    print(
        json.dumps(functions[args.task](*(json.loads(p.read_text()) for p in args.reports)), indent=2, allow_nan=False)
    )
