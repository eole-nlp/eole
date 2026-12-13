import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.scoring.report import compare, ranks
from benchmarks.scoring.run import measure, read_data


class TestScoringBenchmark(unittest.TestCase):
    def test_alignment(self):
        with TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            a.write_text("a\nb\n")
            b.write_text("c\n")
            with self.assertRaises(ValueError):
                read_data("kiwi", a, b, None)
            with self.assertRaises(ValueError):
                read_data("comet", a, a, None)
            self.assertEqual(read_data("metricx", a, a, a)[1], dict(src="b", mt="b", ref="b"))

    def test_batches(self):
        calls = []

        def predict(batch):
            calls.append(len(batch))
            return batch

        result = measure(predict, [1, 2, 3], 2, 2, "cpu")
        self.assertEqual(calls, [2, 2, 1, 2, 1])
        self.assertEqual(result["scores"], [1, 2, 3])
        self.assertIsNone(result["peak_allocated_bytes"])
        with self.assertRaises(ValueError):
            measure(lambda batch: [], [1], 1, 1, "cpu")

    def test_parity(self):
        a = dict(metric="comet", checkpoint="v1", data_sha256="hash", scores=[1, 1, 2], engine="native")
        b = dict(a, engine="upstream", scores=[3, 3, 1])
        result = compare(a, b)
        self.assertAlmostEqual(result["sentence_mae"], 5 / 3)
        self.assertAlmostEqual(result["spearman"], -1)
        self.assertAlmostEqual(result["pearson"], -1)
        self.assertEqual(ranks([4, 1, 1]), [2, 0.5, 0.5])
        self.assertIsNone(compare(a, dict(b, scores=[1] * 3))["pearson"])
        for override in (
            dict(data_sha256="other"),
            dict(checkpoint="other"),
            dict(scores=[1]),
            dict(scores=[1, 2, float("nan")]),
        ):
            with self.assertRaises(ValueError):
                compare(a, dict(b, **override))
