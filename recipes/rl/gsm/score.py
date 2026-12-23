"""Filter sampled solutions or compare fixed panels."""

import json
import sys
from pathlib import Path
from statistics import mean

from eole.scorers.math_answer import answer


def read(d, name):
    return [json.loads(row) for row in (d / f"{name}.jsonl").read_text().splitlines()]


def predictions(path):
    return [
        row.replace("｟newline｠", "\n").split("\nuser:", 1)[0].strip()
        for row in path.read_bytes().decode().removesuffix("\n").split("\n")
    ]


def correct(row, text):
    gold = answer(row["messages"][-1]["content"])
    if gold is None:
        raise ValueError(row)
    return answer(text) == gold


def select(d):
    samples = predictions(d / "warm-candidates.txt")
    rows = read(d, "extra")[:64]
    assert len(samples) == len(rows) * 4
    accepted = []
    for i, row in enumerate(rows):
        for text in samples[4 * i : 4 * i + 4]:
            if correct(row, text):
                row["messages"][-1]["content"] = text
                accepted.append(json.dumps(row))
                break
    if not accepted:
        raise ValueError("No correct samples")
    (d / "filtered.jsonl").write_text("\n".join(accepted) + "\n")
    print(len(accepted), "accepted")


def earlier_match(row, text):
    """Diagnostic only. Did a wrong response contain the gold value after an equals sign?"""
    if correct(row, text):
        return False
    equations = text.partition("####")[0].replace("\n", ";").split(";")
    return any(correct(row, eq.rsplit("=", 1)[1].strip()) for eq in equations if "=" in eq)


def report(d):
    panel = read(d, "panel")
    results = {}
    baseline = None
    for name in ["base", "warm", "sft", "filtered", "grpo", "mixed"]:
        path = d / f"{name}-greedy.txt"
        if not path.exists():
            continue
        pred = predictions(path)
        hits = [correct(row, text) for row, text in zip(panel, pred, strict=True)]
        stats = dict(
            gsm=sum(hits[:128]),
            svamp_earlier_match=sum(earlier_match(row, text) for row, text in zip(panel[128:], pred[128:])),
            svamp=sum(hits[128:]),
            chars=round(mean(map(len, pred)), 1),
            valid=sum(answer(text) is not None for text in pred),
        )
        if name == "sft":
            baseline = hits
        elif baseline is not None:
            for label, sl in [("gsm", slice(128)), ("svamp", slice(128, None))]:
                pairs = list(zip(hits[sl], baseline[sl]))
                stats[label + "_wins_vs_sft"] = sum(a and not b for a, b in pairs)
                stats[label + "_losses_vs_sft"] = sum(b and not a for a, b in pairs)
        sampled = d / f"{name}-sample.txt"
        if sampled.exists():
            samples = predictions(sampled)
            assert len(samples) == 256
            ok = [correct(panel[i // 8], text) for i, text in enumerate(samples)]
            stats.update(pass1=sum(ok), pass8=sum(any(ok[i : i + 8]) for i in range(0, 256, 8)))
        results[name] = stats
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    (select if sys.argv[2:] == ["filter"] else report)(Path(sys.argv[1]))
