"""Tests for the argparse bridge over the Pydantic config classes."""

import argparse
import contextlib
import io
import os
import tempfile
import unittest
from typing import List, Union
from unittest import mock

from eole.config.cli import (
    add_config_args,
    config_from_args,
    is_bool,
    list_item_type,
    read_config_file,
    scalar_type,
)
from eole.config.config import Config
from eole.config.inference import DecodingConfig
from eole.config.run import PredictConfig


class ExampleConfig(Config):
    """Small config covering every flag shape the bridge has to handle."""

    count: int = 5
    ratio: float = 0.5
    label: str = "default"
    enabled: bool = True
    names: list[str] = []
    weights: list[int] = []
    choice: str = "a"
    optional_count: int | None = None


class ListOrScalarConfig(Config):
    """Field that accepts one value or several, like ``model_path`` for ensembles."""

    paths: Union[str, List[str]] = "default"


def make_parser(model=ExampleConfig):
    parser = argparse.ArgumentParser()
    add_config_args(parser, model)
    return parser


def action_for(parser, dest):
    return next(action for action in parser._actions if action.dest == dest)


class ConfigArgsTests(unittest.TestCase):
    """The bridge must keep field types and only report explicit flags."""

    def test_scalar_flags_use_the_field_type(self):
        parser = make_parser()
        self.assertIs(action_for(parser, "count").type, int)
        self.assertIs(action_for(parser, "ratio").type, float)
        self.assertIs(action_for(parser, "label").type, str)
        self.assertIs(action_for(parser, "optional_count").type, int)

    def test_list_flags_use_nargs_and_item_type(self):
        parser = make_parser()
        names = action_for(parser, "names")
        self.assertEqual(names.nargs, "+")
        self.assertIs(names.type, str)
        weights = action_for(parser, "weights")
        self.assertEqual(weights.nargs, "+")
        self.assertIs(weights.type, int)

    def test_field_accepting_a_scalar_or_a_list_takes_several_values(self):
        parser = make_parser(ListOrScalarConfig)
        self.assertEqual(action_for(parser, "paths").nargs, "+")
        self.assertEqual(parser.parse_args(["-paths", "a", "b"]).paths, ["a", "b"])

    def test_model_path_accepts_an_ensemble(self):
        # `eole predict -model_path model_a model_b` runs ensemble decoding.
        parser = make_parser(PredictConfig)
        self.assertEqual(action_for(parser, "model_path").nargs, "+")
        args = parser.parse_args(["-model_path", "model_a", "model_b"])
        self.assertEqual(args.model_path, ["model_a", "model_b"])

    def test_bool_flags_accept_negation(self):
        parser = make_parser()
        self.assertTrue(parser.parse_args(["-enabled"]).enabled)
        self.assertTrue(parser.parse_args(["--enabled"]).enabled)
        self.assertFalse(parser.parse_args(["--no-enabled"]).enabled)

    def test_unset_flags_are_absent_from_the_namespace(self):
        self.assertEqual(vars(make_parser().parse_args([])), {})
        self.assertEqual(config_from_args(make_parser().parse_args([])), {})

    def test_explicit_value_equal_to_the_default_is_kept(self):
        # count defaults to 5: asking for 5 explicitly must not be dropped.
        args = make_parser().parse_args(["-count", "5"])
        self.assertEqual(config_from_args(args), {"count": 5})

    def test_values_are_converted_before_reaching_the_config(self):
        args = make_parser().parse_args(["-count", "3", "-ratio", "0.25", "-names", "a", "b"])
        self.assertEqual(args.count, 3)
        self.assertIsInstance(args.count, int)
        self.assertEqual(args.ratio, 0.25)
        self.assertEqual(args.names, ["a", "b"])

    def test_invalid_value_fails_at_parse_time(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as exit_:
                make_parser().parse_args(["-count", "not-an-int"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("invalid int value", stderr.getvalue())

    def test_every_real_scalar_field_is_typed(self):
        for model in (DecodingConfig, PredictConfig):
            parser = make_parser(model)
            for name, field in model.model_fields.items():
                expected = scalar_type(field.annotation)
                if expected is None or is_bool(field.annotation):
                    continue
                with self.subTest(model=model.__name__, field=name):
                    self.assertIs(action_for(parser, name).type, expected)

    def test_every_real_list_field_uses_nargs(self):
        parser = make_parser(PredictConfig)
        for name, field in PredictConfig.model_fields.items():
            if list_item_type(field.annotation) is None:
                continue
            with self.subTest(field=name):
                self.assertEqual(action_for(parser, name).nargs, "+")


class ConfigFileTests(unittest.TestCase):
    """The YAML file provides defaults; explicit flags win over it."""

    def test_missing_file_is_an_empty_mapping(self):
        self.assertEqual(read_config_file(None), {})

    def test_empty_file_is_an_empty_mapping(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write("")
        try:
            self.assertEqual(read_config_file(handle.name), {})
        finally:
            os.unlink(handle.name)

    def test_environment_variables_are_expanded(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write("label: ${EOLE_TEST_LABEL}\n")
        try:
            with mock.patch.dict(os.environ, {"EOLE_TEST_LABEL": "expanded"}):
                self.assertEqual(read_config_file(handle.name), {"label": "expanded"})
        finally:
            os.unlink(handle.name)

    def test_explicit_flag_wins_over_the_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
            handle.write("enabled: true\ncount: 5\n")
        try:
            config_dict = read_config_file(handle.name)
            config_dict.update(config_from_args(make_parser().parse_args(["--no-enabled"])))
            self.assertFalse(config_dict["enabled"])
            self.assertEqual(config_dict["count"], 5)
        finally:
            os.unlink(handle.name)


if __name__ == "__main__":
    unittest.main()
