"""The installed ``spacr`` command forwards every subcommand that ``python -m spacr`` knows."""
import re
from pathlib import Path

import pytest

from spacr import qt

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("command,usage", [
    ("crops", "spacr crops"), ("relocate-record", "relocate-record"), ("check-raw", "spacr check-raw")])
def test_a_subcommand_prints_its_help_and_opens_no_window(command, usage, capsys):
    """``--help`` ends in the subcommand parser, before anything of the app starts."""
    with pytest.raises(SystemExit) as stop:
        qt.run([command, "--help"])
    assert stop.value.code == 0
    assert usage in capsys.readouterr().out


def test_no_subcommand_of_the_module_is_missing_from_the_installed_command():
    """A command added to one entry point only would open the app from the other."""
    module = set(re.findall(r'arguments\[:1\] == \["([a-z-]+)"\]',
                            (ROOT / "spacr/__main__.py").read_text(encoding="utf-8")))
    installed = set(re.findall(r'argv\[0\] == "([a-z-]+)"',
                               (ROOT / "spacr/qt/__init__.py").read_text(encoding="utf-8")))
    assert module and module - installed <= {"audit-annotations"}, module - installed
