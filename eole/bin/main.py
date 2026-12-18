"""Command line entry point for ``eole``."""

import sys
from argparse import ArgumentParser

from eole.bin import GROUP_HELP, GROUPS, get_command, iter_commands


def _selected(argv):
    """Return the ``(group, name)`` of the command named in ``argv``.

    The command token is located before parsing, so that only the selected
    command module is imported when flags are registered. ``eole --help`` and
    ``eole convert --help`` therefore print the command list without importing
    the commands themselves.

    Args:
        argv (list): command line arguments, without the program name.

    Returns:
        (str, str): the group and command names, both ``None`` when ``argv``
        does not name a command.
    """
    tokens = [token for token in argv if not token.startswith("-")]
    if not tokens:
        return None, None
    head, remaining = tokens[0], tokens[1:]
    if get_command(None, head) is not None:
        return None, head
    if head in GROUP_HELP:
        for token in remaining:
            if get_command(head, token) is not None:
                return head, token
    return None, None


def _add_command(container, command, selected):
    """Declare ``command`` under ``container``, with its flags if it is selected."""
    subparser = container.add_parser(command.name, help=command.help, description=command.help)
    if command is selected:
        command.load().add_args(subparser)


def build_parser(selected=None):
    """Build the command tree.

    Args:
        selected (Command, optional): the command chosen on this invocation. It is
        the only one whose module is imported and whose flags are registered.
    """
    parser = ArgumentParser(prog="eole", description="Open language modeling toolkit")
    subparsers = parser.add_subparsers(dest="bin", metavar="command")

    for command in iter_commands(None):
        _add_command(subparsers, command, selected)

    for group in GROUPS:
        group_parser = subparsers.add_parser(group, help=GROUP_HELP[group], description=GROUP_HELP[group])
        group_subparsers = group_parser.add_subparsers(dest="sub_bin", metavar="command")
        for command in iter_commands(group):
            _add_command(group_subparsers, command, selected)

    return parser


def main():
    group, name = _selected(sys.argv[1:])
    selected = get_command(group, name)
    parser = build_parser(selected)
    args = parser.parse_args()

    if selected is None:
        parser.print_help()
        sys.exit(1)

    selected.load().run(args)


if __name__ == "__main__":
    main()
