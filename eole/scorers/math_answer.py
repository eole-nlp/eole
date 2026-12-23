"""Exact rational rewards for GSM8K-style answers. Never execute model output."""

import re
from fractions import Fraction

from eole.scorers import Scorer, register_scorer

NUMBER = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:/[0-9]+)?%?")


def answer(text):
    """Accept a bare answer or one terminal #### line after reasoning."""
    if not isinstance(text, str) or len(text) > 65536 or text.count("####") > 1:
        return None
    line = text.strip().split("\n")[-1]
    if "####" not in text and "\n" in text.strip():
        return None
    if "####" in text:
        if not line.startswith("####"):
            return None
        line = line[4:].strip()
    if len(line) > 128 or not NUMBER.fullmatch(line):
        return None
    numerator, _, denominator = line.rstrip("%").replace(",", "").partition("/")
    if denominator and (not int(denominator) or "." in numerator):
        return None
    return Fraction(numerator) / int(denominator or 1) / (100 if line.endswith("%") else 1)


@register_scorer(metric="MATH")
class MathAnswer(Scorer):
    higher_is_better = True

    def compute_score(self, preds, texts_refs, texts_srcs=None):
        weight = self.config.training.rl_format_weight
        scores = []
        for pred, ref in zip(preds, texts_refs, strict=True):
            gold = answer(ref)
            if gold is None:
                raise ValueError("Invalid numeric reward reference")
            value = answer(pred)
            formatted = value is not None and "####" in pred
            scores.append((1 - weight) * int(value == gold) + weight * int(formatted))
        return sum(scores) / len(scores)
