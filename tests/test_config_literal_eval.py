import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from eole.config.models import build_model_config
from eole.config.run import PredictConfig, TrainConfig
from eole.models.hf_resolver import _load_eole_model_config
from eole.transforms.tokenize import ONMTTokenizerConfig


class TestConfigLiteralEval(unittest.TestCase):
    def _payload(self, marker: Path) -> str:
        return f"open({str(marker)!r}, 'w').write('executed') and {{}}"

    def test_predict_config_rejects_code_in_model_config_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            marker = tmp_path / "executed.txt"
            model_dir = tmp_path / "model"
            model_dir.mkdir()
            cfg = {
                "model": {
                    "architecture": "transformer",
                    "hidden_size": 16,
                    "layers": 1,
                    "heads": 2,
                    "embeddings": self._payload(marker),
                },
                "training": {},
                "transforms": [],
            }
            (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            src_path = tmp_path / "src.txt"
            src_path.write_text("hello\n", encoding="utf-8")

            with self.assertRaises(ValidationError):
                PredictConfig(
                    model_path=str(model_dir),
                    src=str(src_path),
                    output=str(tmp_path / "out.txt"),
                )
            self.assertFalse(marker.exists())

    def test_hf_resolver_config_check_does_not_execute_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            marker = tmp_path / "executed.txt"
            config_path = tmp_path / "config.json"
            cfg = {
                "model": {
                    "architecture": "transformer",
                    "embeddings": self._payload(marker),
                },
                "training": {},
            }
            config_path.write_text(json.dumps(cfg), encoding="utf-8")

            with self.assertRaises(ValueError):
                _load_eole_model_config(config_path)
            self.assertFalse(marker.exists())

    def test_model_config_str_to_dict_allows_literals_and_rejects_code(self):
        cfg = build_model_config(
            {
                "architecture": "custom",
                "hidden_size": 16,
                "encoder": "None",
                "decoder": "{'decoder_type': 'transformer', 'layers': 1, 'heads': 2}",
                "embeddings": "{'word_vec_size': 16, 'position_encoding_type': None}",
            }
        )
        self.assertIsNone(cfg.encoder)
        self.assertEqual(cfg.decoder.heads, 2)
        self.assertEqual(cfg.embeddings.word_vec_size, 16)

        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed.txt"
            for field in ("encoder", "decoder", "embeddings"):
                with self.assertRaises(ValidationError):
                    build_model_config(
                        {
                            "architecture": "custom",
                            field: self._payload(marker),
                        }
                    )
                self.assertFalse(marker.exists())

    def test_train_config_rejects_code_and_syntax_errors_in_string_fields(self):
        cfg = TrainConfig(
            src_vocab="dummy",
            tgt_vocab="dummy",
            data={},
            model="{'architecture': 'rnn', 'hidden_size': 10}",
            training="{'batch_size': 10, 'num_workers': 0}",
            transforms_configs="{}",
        )
        self.assertEqual(cfg.model.hidden_size, 10)
        self.assertEqual(cfg.training.batch_size, 10)

        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed.txt"
            for field in ("model", "training", "transforms_configs"):
                kwargs = {
                    "src_vocab": "dummy",
                    "tgt_vocab": "dummy",
                    "data": {},
                    "model": {"architecture": "transformer"},
                }
                kwargs[field] = self._payload(marker)
                with self.assertRaises(ValidationError):
                    TrainConfig(**kwargs)
                self.assertFalse(marker.exists())

                kwargs[field] = "{invalid"
                with self.assertRaises(ValidationError):
                    TrainConfig(**kwargs)

    def test_onmt_tokenizer_config_check_values_rejects_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed.txt"
            for field in ("src_onmttok_kwargs", "tgt_onmttok_kwargs"):
                cfg = ONMTTokenizerConfig.model_construct(**{field: self._payload(marker)})
                with self.assertRaises(ValueError):
                    cfg.check_values()
                self.assertFalse(marker.exists())

            cfg = ONMTTokenizerConfig.model_construct(
                src_onmttok_kwargs="{'mode': 'conservative'}",
                tgt_onmttok_kwargs="{'mode': 'none'}",
            )
            cfg.check_values()
            self.assertEqual(cfg.src_onmttok_kwargs, {"mode": "conservative"})
            self.assertEqual(cfg.tgt_onmttok_kwargs, {"mode": "none"})
