"""Registry of the ``eole`` command line.

Each command family declares its commands in its own package manifest, next to
the modules they describe::

    # eole/bin/convert/__init__.py
    from eole.bin.base import build_commands

    COMMANDS = build_commands(
        __name__,
        ("HF", "convert_HF", "LlamaHFConverter", "Convert a Hugging Face checkpoint to the Eole format"),
    )

Adding a command is therefore a new module plus one line in the manifest of its
family. This module only concatenates the manifests into ``COMMANDS``.

Names and help text are declared here rather than read from the command classes
because importing a command module costs seconds (torch, huggingface_hub, ...):
the manifests are what let ``eole --help`` describe every command without
importing any. Group packages must import their command modules lazily for the
same reason; ``eole/tests/test_bin_registry.py`` enforces both properties.
"""

import os
from dataclasses import replace

from eole.bin.base import BaseBin, Command
from eole.bin.convert import COMMANDS as _CONVERT
from eole.bin.model import COMMANDS as _MODEL
from eole.bin.run import COMMANDS as _RUN
from eole.bin.tools import COMMANDS as _TOOLS

__all__ = [
    "BaseBin",
    "Command",
    "COMMANDS",
    "COMMAND_INDEX",
    "GROUPS",
    "GROUP_HELP",
    "get_command",
    "iter_commands",
]

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# (group name, description, manifest); group None is listed at the top level.
_MANIFESTS = (
    (None, None, _RUN),
    ("convert", "Convert checkpoints from other formats to the Eole format", _CONVERT),
    ("model", "Checkpoint utilities: average, LoRA, embeddings, release", _MODEL),
    ("tools", "Standalone evaluation, scoring and reranking scripts", _TOOLS),
)

GROUP_HELP = {group: description for group, description, _ in _MANIFESTS if group}

GROUPS = tuple(GROUP_HELP)

COMMANDS = tuple(replace(command, group=group) for group, _, manifest in _MANIFESTS for command in manifest)


def _index(commands):
    """Index commands by ``(group, name)``, rejecting duplicate names."""
    index = {}
    for command in commands:
        key = (command.group, command.name)
        if key in index:
            raise ValueError(f"Duplicate command {command.name!r} in group {command.group!r}")
        index[key] = command
    return index


COMMAND_INDEX = _index(COMMANDS)


def get_command(group, name):
    """Return the command registered as ``group name``, or ``None``."""
    return COMMAND_INDEX.get((group, name))


def iter_commands(group):
    """Yield the commands of ``group`` in declaration order."""
    return tuple(command for command in COMMANDS if command.group == group)
