"""Fresh installs compile bytecode, so the first module open does not pay for it.

Measured on a Mac after a fresh install (1.5.1.5): the first Regression open took about 5 s, compiling the
modules it imports. Every installer package step now passes --compile-bytecode to uv; the macOS first-run
check runs the shell installer, so it is covered by the same step.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ONLINE = ROOT / "packaging" / "online"


def _uv_installs(text, start):
    """Each uv pip install command in ``text``, joined across line continuations."""
    joined = re.sub(r"\\\n\s*|`\n\s*", " ", text)
    return [line for line in joined.splitlines() if start in line and "pip install" in line]


@pytest.mark.parametrize("script, start", [
    pytest.param("install_spacr_unix.sh", '"$UV_BIN" pip install', id="shell"),
    pytest.param("install_spacr_windows.ps1", "$UvExe pip install", id="windows"),
])
def test_the_installer_compiles_bytecode_in_every_install(script, start):
    commands = _uv_installs((ONLINE / script).read_text(encoding="utf-8"), start)
    assert len(commands) == 2
    assert all("--compile-bytecode" in command for command in commands)


def test_the_macos_first_run_check_installs_through_the_shell_installer():
    wrapper = (ONLINE / "install_for_macos_user.sh").read_text(encoding="utf-8")
    assert 'INSTALLER="$SUPPORT_DIR/install-online.sh"' in wrapper and '"$INSTALLER" --platform macos' in wrapper
    assert "pip install" not in wrapper
