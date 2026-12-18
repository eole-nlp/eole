"""Bridge between the Pydantic config classes and ``argparse``.

Every field of a config class becomes one flag. Three properties matter:

* the flag keeps the field type, so ``--batch_size 30`` reaches the config as an
  ``int`` and a bad value fails at parse time with argparse's own message instead
  of deep inside validation;
* boolean fields accept ``--no-<field>``, so a flag set to true in a YAML file can
  be turned off from the command line;
* flags default to ``argparse.SUPPRESS``, so the namespace only carries what was
  actually typed. The config classes stay the single source of defaults, and
  passing a value equal to its default is not silently dropped.
"""

import argparse
import os
import types
from typing import Union, get_args, get_origin

import yaml

# Types argparse converts from a command-line string on its own. Anything else
# (nested configs, literals, dicts, enums) stays a string and Pydantic parses it,
# which is how nested sections such as ``-model '{...}'`` keep working.
SCALAR_TYPES = (int, float, str)

# Namespace keys argparse adds for command dispatch; they are not config fields.
NON_CONFIG_KEYS = ("bin", "sub_bin", "config", "check_config")


def _unwrap_optional(annotation):
    """Return the inner type of ``X | None`` or ``Optional[X]``, else ``annotation``."""
    if get_origin(annotation) is Union or isinstance(annotation, types.UnionType):
        inner = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(inner) == 1:
            return inner[0]
    return annotation


def is_bool(annotation):
    """Return whether a field annotation is a boolean."""
    return _unwrap_optional(annotation) is bool


def list_item_type(annotation):
    """Return the item type when a field accepts a list, else ``None``.

    A field may also accept a single value or a list, as ``model_path`` does to
    allow ensembles (``Union[str, List[str]]``); on the command line it then has to
    accept several values.
    """
    if get_origin(annotation) is Union or isinstance(annotation, types.UnionType):
        for argument in get_args(annotation):
            item_type = list_item_type(argument)
            if item_type is not None:
                return item_type
        return None
    if get_origin(annotation) is list:
        items = get_args(annotation)
        return items[0] if items else str
    return None


def scalar_type(annotation):
    """Return the argparse ``type`` to use for a scalar annotation, else ``None``."""
    inner = _unwrap_optional(annotation)
    return inner if inner in SCALAR_TYPES else None


def add_config_args(parser, model):
    """Add one flag per field of a Pydantic config model.

    Args:
        parser (ArgumentParser): the parser to extend.
        model (type): a config class such as ``PredictConfig``.
    """
    for name, field in model.model_fields.items():
        options = {"dest": name, "default": argparse.SUPPRESS, "help": field.description}
        annotation = field.annotation
        if is_bool(annotation):
            options["action"] = argparse.BooleanOptionalAction
        elif (item_type := list_item_type(annotation)) is not None:
            options["nargs"] = "+"
            item_scalar = scalar_type(item_type)
            if item_scalar is not None:
                options["type"] = item_scalar
        else:
            scalar = scalar_type(annotation)
            if scalar is not None:
                options["type"] = scalar
        parser.add_argument(f"--{name}", f"-{name}", **options)


def config_from_args(args):
    """Return the config fields given explicitly on the command line.

    Unset fields are absent, so the caller can let YAML, the checkpoint or the
    config class supply them.
    """
    return {key: value for key, value in vars(args).items() if key not in NON_CONFIG_KEYS}


def read_config_file(path):
    """Return the YAML mapping at ``path``, or an empty dict when ``path`` is ``None``."""
    if path is None:
        return {}
    with open(path) as config_file:
        config = yaml.safe_load(os.path.expandvars(config_file.read()))
    return config or {}
