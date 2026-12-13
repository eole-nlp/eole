import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from eole.config.run import RerankingConfig
from eole.inference_engine import InferenceEngine
from eole.predict.rerank import build_qe, rerank_file


class TestReranking(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src = root / "src"
        self.src.write_text("un\ndeux\n")
        self.audit = root / "out.jsonl"
        self.options = RerankingConfig(
            scorer="EOLE-COMET-KIWI", model_path="dummy", batch_size=2, output_jsonl=str(self.audit)
        )
        self.config = SimpleNamespace(
            reranking=self.options, src=str(self.src), output=str(root / "out"), world_size=1, with_score=False
        )
        self.results = ([[-1, -2], [-3, -4]], [[1, 2], [3, 4]], [["a", "b"], ["c", "d"]])

    @patch("eole.scorers.eole_comet.EoleCometKiwiScorer.score_segments", return_value=[0, 1, 1, 1])
    def test_file_predictions_and_stable_ties(self, score):
        engine = InferenceEngine(self.config)
        with patch.object(engine, "_build_inference_iterator"), patch.object(
            engine, "_predict", return_value=self.results
        ):
            result = engine.infer_file()
        score.assert_called_once_with(["a", "b", "c", "d"], None, ["un", "un", "deux", "deux"])
        self.assertEqual(result, ([[-2], [-3]], [[2], [3]], [["b"], ["c"]]))
        self.assertEqual(Path(self.config.output).read_text(), "b\nc\n")
        rows = [json.loads(line) for line in self.audit.read_text().splitlines()]
        self.assertEqual([x["original_rank"] for x in rows[0]["candidates"]], [2, 1])
        self.assertEqual(rows[0]["candidates"][0]["generation_score"], -2)

    @patch("eole.scorers.eole_metricx.EoleMetricXQEScorer.score_segments", return_value=[3, 1, 1, 5])
    def test_metricx_and_interpolation(self, score):
        self.options.scorer = "EOLE-METRICX-QE"
        self.options.return_n_best = 2
        self.assertEqual(build_qe(self.options).config.metricx_batch_size, 2)
        scores, _, preds = self.results
        self.assertEqual(
            rerank_file(self.config, scores, None, preds), ([[-2, -1], [-3, -4]], None, [["b", "a"], ["c", "d"]])
        )
        self.options.weight = 0.1
        self.assertEqual(rerank_file(self.config, *self.results), self.results)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.options.weight = 2
        for bad in ([1], [1, 2, 3, float("nan")]):
            with patch("eole.scorers.eole_comet.EoleCometKiwiScorer.score_segments", return_value=bad):
                with self.assertRaises(ValueError):
                    rerank_file(self.config, *self.results)
        self.src.write_text("one\n")
        with self.assertRaisesRegex(ValueError, "source line"):
            rerank_file(self.config, *self.results)
        self.assertFalse(self.audit.exists())
