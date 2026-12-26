"""Exact arithmetic for short Countdown answers. Only binary operators and parentheses."""

from collections import Counter
from fractions import Fraction
import json
import re

from eole.scorers import Scorer, register_scorer


def expression(text, numbers):
    if not isinstance(text, str) or len(text) > 128 or not re.fullmatch(r"[0-9+*/() \t-]+", text.strip()):
        return None
    tokens = re.findall(r"[0-9]+|[^ \t]", text.strip())
    literals = [x for x in tokens if x.isdigit()]
    if Counter(literals) != Counter(map(str, numbers)):
        return None
    pos = 0

    def parse(minimum=0):
        nonlocal pos
        token = tokens[pos]
        pos += 1
        if token == "(":
            v = parse()
            if tokens[pos] != ")":
                raise ValueError
            pos += 1
        elif token.isdigit():
            v = Fraction(int(token))
        else:
            raise ValueError
        while pos < len(tokens) and tokens[pos] in "+-*/":
            op = tokens[pos]
            precedence = 1 if op in "+-" else 2
            if precedence < minimum:
                break
            pos += 1
            right = parse(precedence + 1)
            if op == "+":
                v += right
            elif op == "-":
                v -= right
            elif op == "*":
                v *= right
            else:
                v /= right
        return v

    try:
        result = parse()
        return result if pos == len(tokens) else None
    except (ValueError, IndexError, ZeroDivisionError):
        return None


@register_scorer(metric="COUNTDOWN")
class Countdown(Scorer):
    higher_is_better = True

    def compute_score(self, preds, texts_refs, texts_srcs=None):
        hits = []
        for pred, ref in zip(preds, texts_refs, strict=True):
            task = json.loads(ref)
            hits.append(expression(pred, task["numbers"]) == task["target"])
        return sum(hits) / len(hits)
