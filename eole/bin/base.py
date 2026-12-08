"""Shared declarations for ``eole`` commands.

This module is a leaf: it imports nothing from ``eole.bin``, so the per-group
manifests can use it without creating an import cycle.

Help text for a command lives in its group manifest rather than on the command
class, because importing a command module costs several seconds (it pulls in
torch): keeping the descriptions separate is what lets ``eole --help`` print them
without importing anything.
"""

import importlib
from dataclasses import dataclass
from typing import Optional


class BaseBin(object):
    """
    Abstract base class for tools.
    """

    @classmethod
    def add_args(cls, parser):
        raise NotImplementedError

    @classmethod
    def run(cls, args):
        raise NotImplementedError


@dataclass(frozen=True)
class Command(object):
    """One ``eole`` subcommand.

    Attributes:
        name (str): the token typed on the command line, e.g. ``train`` or ``HF``.
        module (str): dotted path of the module implementing the command.
        cls (str): name of the command class inside that module.
        help (str): one-line description shown by ``eole --help``.
        group (str, optional): command family the command is listed under
            (``convert``, ``model``, ``tools``). ``None`` lists it at the top
            level. Manifests leave it unset; ``eole.bin`` fills it in.
    """

    name: str
    module: str
    cls: str
    help: str
    group: Optional[str] = None

    def load(self):
        """Import the command module and return its command class."""
        return getattr(importlib.import_module(self.module), self.cls)

    def __repr__(self):
        path = f"{self.group} {self.name}" if self.group else self.name
        return f"Command({path} -> {self.module}.{self.cls})"


def build_commands(package, *entries):
    """Build the commands of one package from ``(name, module, cls, help)`` entries.

    Args:
        package (str): the package holding the modules, usually ``__name__``.
        entries (tuple): one ``(name, module, cls, help)`` tuple per command, where
            ``module`` is the module name inside ``package``.

    Returns:
        tuple: the ``Command`` declarations of that package.
    """
    return tuple(Command(name, f"{package}.{module}", cls, help) for name, module, cls, help in entries)
