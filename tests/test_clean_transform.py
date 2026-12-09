"""Cleaning rules of the `clean` transform, exercised without downloading fasttext."""

import unittest

from eole.transforms.clean import CleanTransform

CORPUS = "train"

SETTINGS = dict(
    src_eq_tgt=False,
    same_char=False,
    same_word=False,
    scripts_ok=[],
    scripts_nok=[],
    src_tgt_ratio=2.0,
    avg_tok_min=0,
    avg_tok_max=1000,
    langid=[],
)


class FakeLid:
    """Stand-in for the fasttext model: one label per text, `unknown` otherwise."""

    def __init__(self, labels=None):
        self.labels = labels or {}

    def predict(self, text, k=1):
        return [[f"__label__{self.labels.get(text, 'unknown')}"]]


def make_transform(labels=None, **rules):
    """Build a warmed-up transform without loading fasttext or a config."""
    transform = object.__new__(CleanTransform)
    settings = dict(SETTINGS)
    settings.update(rules)
    for name, value in settings.items():
        setattr(transform, f"{name}_dict", {CORPUS: value})
    transform.id_func = FakeLid(labels)
    return transform


def apply(transform, examples):
    batch = [(ex, None, CORPUS) for ex in examples]
    return [ex for ex, _, _ in transform.batch_apply(batch)]


class CleanTransformTests(unittest.TestCase):
    def test_keeps_examples_that_pass_every_rule(self):
        examples = [{"src": "hello there", "tgt": "bonjour"}]
        self.assertEqual(apply(make_transform(), examples), examples)

    def test_keeps_corpus_id_and_transform(self):
        transform = make_transform()
        cleaned = transform.batch_apply([({"src": "hello", "tgt": None}, None, CORPUS)])
        self.assertIs(cleaned[0][1], transform)
        self.assertEqual(cleaned[0][2], CORPUS)

    def test_drops_empty_source_and_empty_target(self):
        examples = [{"src": "", "tgt": "bonjour"}, {"src": "hello", "tgt": ""}]
        self.assertEqual(apply(make_transform(), examples), [])

    def test_accepts_missing_target(self):
        examples = [{"src": "hello there", "tgt": None}]
        self.assertEqual(apply(make_transform(), examples), examples)

    def test_rejects_tokenized_source(self):
        with self.assertRaises(AssertionError):
            apply(make_transform(), [{"src": ["hello"], "tgt": None}])

    def test_drops_identical_sides_only_when_enabled(self):
        examples = [{"src": "same text", "tgt": "same text"}]
        self.assertEqual(apply(make_transform(), examples), examples)
        self.assertEqual(apply(make_transform(src_eq_tgt=True), examples), [])

    def test_drops_source_and_target_with_repeated_chars(self):
        examples = [
            {"src": "helloooo there", "tgt": "bonjour"},
            {"src": "hello there", "tgt": "bonjoooour"},
            {"src": "hello there", "tgt": "bonjour"},
        ]
        self.assertEqual(apply(make_transform(same_char=True), examples), examples[2:])

    def test_drops_source_and_target_with_repeated_words(self):
        examples = [
            {"src": "x y x y x y x y", "tgt": "bonjour"},
            {"src": "hello there", "tgt": "x y x y x y x y"},
            {"src": "hello there", "tgt": "bonjour"},
        ]
        self.assertEqual(apply(make_transform(same_word=True), examples), examples[2:])

    def test_drops_texts_outside_the_average_token_length_range(self):
        examples = [{"src": "a b c", "tgt": None}, {"src": "hello there", "tgt": None}]
        self.assertEqual(apply(make_transform(avg_tok_min=3), examples), examples[1:])
        examples = [{"src": "supercalifragilisticexpialidocious word", "tgt": None}]
        self.assertEqual(apply(make_transform(avg_tok_max=10), examples), [])

    def test_drops_texts_outside_the_allowed_scripts(self):
        examples = [{"src": "privet mir", "tgt": None}, {"src": "hello there", "tgt": None}]
        cyrillic = [{"src": "privet мир", "tgt": None}, {"src": "hello there", "tgt": None}]
        self.assertEqual(apply(make_transform(scripts_ok=["Latin", "Common"]), cyrillic), cyrillic[1:])
        self.assertEqual(apply(make_transform(scripts_nok=["Cyrillic"]), cyrillic), cyrillic[1:])
        self.assertEqual(apply(make_transform(scripts_ok=["Latin", "Common"]), examples), examples)

    def test_drops_texts_whose_language_is_not_allowed(self):
        examples = [{"src": "hello there", "tgt": None}]
        transform = make_transform(labels={"hello there": "fr"}, langid=["en"])
        self.assertEqual(apply(transform, examples), [])
        transform = make_transform(labels={"hello there": "en"}, langid=["en"])
        self.assertEqual(apply(transform, examples), examples)

    def test_drops_pairs_outside_the_length_ratio(self):
        examples = [{"src": "a b c d e f", "tgt": "a"}, {"src": "a", "tgt": "a b c d e f"}]
        self.assertEqual(apply(make_transform(src_tgt_ratio=2.0), examples), [])
        examples = [{"src": "a b", "tgt": "a b c"}]
        self.assertEqual(apply(make_transform(src_tgt_ratio=2.0), examples), examples)

    def test_keeps_the_ratio_predicate_short_circuit(self):
        examples = [{"src": "a b c d e f", "tgt": "a"}, {"src": "a b", "tgt": "a b c"}]
        # The config accepts 0: the first comparison decides before the
        # reciprocal is computed, so every pair is dropped instead of raising.
        self.assertEqual(apply(make_transform(src_tgt_ratio=0.0), examples), [])
        # NaN compares false on both sides, which keeps every pair.
        self.assertEqual(apply(make_transform(src_tgt_ratio=float("nan")), examples), examples)


if __name__ == "__main__":
    unittest.main()
