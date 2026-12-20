"""Custom RLVR reward scorer: exact match on final math answers.

Registers the ``MATH-EXACT`` scorer, used as ``training.rl_reward_metric`` in
``rl_math.yaml``. For each rollout it extracts the final answer (last
``\\boxed{...}``, else the text after ``####``, else the last number) from both
the generated completion and the reference, normalizes them, and returns 1.0 on
match / 0.0 otherwise — a verifiable reward (RLVR) without a trained reward
model. Decimal answers are compared with a small relative tolerance.
Symbolic fractions require an exact string match after normalization.

The scorer is dependency-free. To use a stricter equivalence checker (e.g. the
``math-verify`` or ``sympy`` packages), replace ``answers_match`` below.

Loading: listed in the top-level ``scorer_modules`` of ``rl_math.yaml``. Run
from this directory with the recipe dir on ``PYTHONPATH`` so the module
imports::

    PYTHONPATH=. eole train -c rl_math.yaml
"""

import re

from eole.scorers import register_scorer
from eole.scorers.scorer import Scorer

NUMBER_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def _last_boxed(text):
    """Return the content of the last \\boxed{...} (balanced braces), or None."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out) if depth == 0 else None


def extract_pred_answer(text):
    """Extract the final answer from a model completion."""
    if text is None:
        return None
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed
    if "####" in text:
        return text.rsplit("####", 1)[1].strip()
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return numbers[-1]
    return text.strip()


def extract_ref_answer(text):
    """Extract the final answer from a reference field.

    Reference fields (e.g. OpenR1-Math ``answer``) already contain just the
    answer, so unlike completions they are kept whole unless they embed
    reasoning (GSM8K ``####`` style) or a ``\\boxed{}``.
    """
    if text is None:
        return None
    if "####" in text:
        return text.rsplit("####", 1)[1].strip()
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed
    return text.strip()


def normalize(answer):
    """Normalize an extracted answer for comparison."""
    if answer is None:
        return ""
    ans = str(answer).strip()
    ans = ans.replace("\\left", "").replace("\\right", "")
    ans = ans.replace("$", "").replace(" ", "")
    ans = ans.replace(",", "")  # 1,000 -> 1000
    ans = ans.rstrip(".").rstrip()
    ans = re.sub(r"\^?\\?circ", "", ans)  # degree markers
    ans = ans.replace("\\%", "").replace("%", "")
    ans = re.sub(r"\\text\{([^{}]*)\}", r"\1", ans)
    ans = ans.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    return ans.strip().lower()


def _as_float(ans):
    try:
        return float(ans)
    except (TypeError, ValueError):
        return None


def answers_match(pred, ref):
    """True when the predicted final answer matches the reference answer."""
    pred_n = normalize(extract_pred_answer(pred))
    ref_n = normalize(extract_ref_answer(ref))
    if not pred_n or not ref_n:
        return False
    if pred_n == ref_n:
        return True
    # numeric equivalence (handles 0.5 vs 1/2 only when both parse as floats;
    # fraction strings like 'frac{1}{2}' need a symbolic checker — swap in
    # math-verify/sympy here if you need that)
    pred_f, ref_f = _as_float(pred_n), _as_float(ref_n)
    if pred_f is not None and ref_f is not None:
        return abs(pred_f - ref_f) <= 1e-6 * max(1.0, abs(ref_f))
    return False


@register_scorer(metric="MATH-EXACT")
class MathExactScorer(Scorer):
    """Per-example 0/1 reward: final-answer exact match (verifiable reward)."""

    higher_is_better = True

    def __init__(self, config):
        super().__init__(config)

    def compute_score(self, preds, texts_refs, texts_srcs=None):
        """Return one reward per prediction (list of floats), as the RL
        trainer expects a per-example reward vector."""
        if texts_refs is None:
            return [0.0] * len(preds)
        return [1.0 if answers_match(p, r) else 0.0 for p, r in zip(preds, texts_refs)]
