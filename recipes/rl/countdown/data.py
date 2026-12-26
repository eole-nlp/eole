"""Solvable puzzles split by unordered operand set. Never save a solution for a scored puzzle."""

import json
from itertools import product
import random
import sys
from pathlib import Path

HEADER = """Use each number once with + - * / and parentheses to make the target. Write only the expression.
Numbers: 3 6 8 Target: 42
Expression: (8+6)*3
Numbers: 4 9 2 Target: 34
Expression: 9*4-2
"""


def draw(rng, n, seen):
    while True:
        numbers = rng.sample(range(1, 51), n)
        key = tuple(sorted(numbers))
        if key in seen:
            continue
        values = numbers[:]
        while len(values) > 1:
            rng.shuffle(values)
            x, y = values.pop(), values.pop()
            options = [x + y, x * y, abs(x - y)]
            if min(x, y) and max(x, y) % min(x, y) == 0:
                options.append(max(x, y) // min(x, y))
            z = rng.choice(options)
            if not z:
                break
            values.append(z)
        else:
            target = values[0]
            if 1 <= target <= 500 and target not in numbers:
                seen.add(key)
                return dict(numbers=numbers, target=target)


def additive(row):
    """For positive targets, a signed sum can always start with a positive term."""
    nums = row["numbers"]
    return any(sum(x * s for x, s in zip(nums, signs)) == row["target"] for signs in product((-1, 1), repeat=len(nums)))


def prompt(row):
    return {
        "role": "user",
        "content": HEADER
        + "Numbers: "
        + " ".join(map(str, row["numbers"]))
        + " Target: "
        + str(row["target"])
        + "\nExpression:",
    }


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def generate(d):
    rng = random.Random(684)
    seen = {(3, 6, 8), (2, 4, 9)}
    for name, n, count, reps in [
        ("probe", 3, 500, 16),
        ("train", 3, 4000, 1),
        ("dev", 3, 512, 1),
        ("three", 3, 2000, 1),
        ("four", 4, 1000, 1),
    ]:
        rows = [draw(rng, n, seen) for _ in range(count)]
        write(d / f"{name}.jsonl", rows)
        write(d / f"{name}-input.jsonl", ({"messages": [prompt(r)]} for r in rows for _ in range(reps)))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
