"""Guards for the ``eole`` command registry."""

import ast
import contextlib
import importlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

import eole
from eole.bin import COMMANDS, GROUP_HELP, GROUPS, get_command, iter_commands
from eole.bin.main import build_parser

BIN_DIR = Path(eole.__file__).resolve().parent / "bin"

# Modules under eole/bin/*/ that hold shared code instead of a command.
LIBRARY_MODULES = {"base", "HF_mappings", "compressed_tensors"}


def command_module_path(command):
    """Return the source file implementing a registered command."""
    return BIN_DIR.joinpath(*command.module.split(".")[2:]).with_suffix(".py")


class CommandRegistryTest(unittest.TestCase):
    """The registry must stay in sync with the modules on disk."""

    def test_every_command_module_is_registered(self):
        registered = {command.module.rsplit(".", 1)[-1] for command in COMMANDS}
        unregistered = []
        for path in sorted(BIN_DIR.glob("*/*.py")):
            if path.name.startswith("_") or path.stem in LIBRARY_MODULES:
                continue
            if path.stem not in registered:
                unregistered.append(str(path.relative_to(BIN_DIR.parent)))
        self.assertEqual(unregistered, [], "register these commands in eole.bin.COMMANDS")

    def test_registered_classes_exist(self):
        for command in COMMANDS:
            with self.subTest(command=command.name):
                source = command_module_path(command).read_text(encoding="utf-8")
                classes = {node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)}
                self.assertIn(command.cls, classes, f"{command.module} does not define {command.cls}")

    def test_groups_are_declared_both_ways(self):
        self.assertEqual(GROUPS, tuple(GROUP_HELP))
        for group in GROUPS:
            with self.subTest(group=group):
                self.assertTrue(iter_commands(group), f"{group} declares no command")
        for command in COMMANDS:
            if command.group is not None:
                self.assertIn(command.group, GROUP_HELP)

    def test_group_packages_declare_their_manifest(self):
        for group in GROUPS:
            with self.subTest(group=group):
                package = importlib.import_module(f"eole.bin.{group}")
                manifest = getattr(package, "COMMANDS", None)
                self.assertIsInstance(manifest, tuple, f"eole.bin.{group} must declare COMMANDS")
                self.assertTrue(manifest, f"eole.bin.{group} declares no command")

    def test_command_names_are_unique(self):
        keys = [(command.group, command.name) for command in COMMANDS]
        self.assertEqual(len(keys), len(set(keys)))

    def test_top_level_help_documents_commands_and_groups(self):
        text = " ".join(self._help(group=None, name=None).split())
        for command in iter_commands(None):
            self.assertIn(command.help, text, f"{command.name} is undocumented")
        for description in GROUP_HELP.values():
            self.assertIn(description, text, "group is undocumented")

    def test_group_help_documents_its_commands(self):
        for group in GROUPS:
            with self.subTest(group=group):
                text = " ".join(self._help(group=group).split())
                for command in iter_commands(group):
                    self.assertIn(command.help, text, f"{group} {command.name} is undocumented")

    def test_flags_are_registered_only_for_the_selected_command(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as unselected:
                build_parser().parse_args(["train", "--config", "train.yaml"])
        self.assertEqual(unselected.exception.code, 2)

        args = build_parser(get_command(None, "train")).parse_args(["train", "--config", "train.yaml"])
        self.assertEqual(args.config, "train.yaml")

    def test_help_does_not_import_heavy_dependencies(self):
        script = (
            "import runpy, sys\n"
            "sys.argv = ['eole', '--help']\n"
            "try:\n"
            "    runpy.run_module('eole.bin.main', run_name='__main__')\n"
            "except SystemExit as exit_:\n"
            "    assert exit_.code == 0, exit_.code\n"
            "heavy = sorted(\n"
            "    name for name in sys.modules\n"
            "    if name.split('.')[0] in {'torch', 'transformers', 'huggingface_hub', 'tokenizers', 'ctranslate2'}\n"
            ")\n"
            "assert not heavy, heavy\n"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    @staticmethod
    def _help(group=None, name=None):
        """Capture the help text printed for ``eole [group] [name] --help``."""
        argv = [token for token in (group, name) if token] + ["--help"]
        parser = build_parser(get_command(group, name))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with contextlib.suppress(SystemExit):
                parser.parse_args(argv)
        return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
