"""Autouse fixtures that several Qt test files share.

A test file switches one on by importing it by name, for example
``from tests.qt._shared_fixtures import _no_modal_dialogs``; a fixture
imported into a test module is collected for that module only.
"""
import pytest


@pytest.fixture(autouse=True)
def _no_modal_dialogs(monkeypatch):
    """Blow up loudly if any code path under test opens a modal dialog.

    ``MakeMasksScreen._load_current`` once hung the whole headless suite
    on a QMessageBox; this fixture makes that failure mode impossible to
    reintroduce here without a red test.
    """
    from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

    def _boom(*_a, **_k):
        raise AssertionError(
            "a modal dialog was opened — errors must be reported inline")

    for name in ("about", "critical", "information", "question", "warning"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(_boom))
    for name in ("exec", "exec_", "open", "show"):
        monkeypatch.setattr(QMessageBox, name, _boom, raising=False)
    monkeypatch.setattr(QDialog, "exec", _boom, raising=False)
    for name in ("getOpenFileName", "getSaveFileName", "getExistingDirectory"):
        monkeypatch.setattr(QFileDialog, name, staticmethod(_boom))
    yield


@pytest.fixture(autouse=True)
def _isolated_run_journal(monkeypatch, tmp_path):
    """Keep this screen's manifests out of the user's real run history.

    ``_run_job`` goes through :func:`spacr.qt.bridge.make_thread`, which
    journals by default, so every load and every comparison writes a
    reproducibility record into ``~/.spacr/runs``. Left alone the suite
    buries the records of actual analyses under its own debris (measured:
    1100 of 1173 folders in the developer's history). Same isolation as
    ``test_threading_cancellation_audit``.
    """
    from spacr import run_journal

    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(run_journal, "runs_root", lambda: root)
    return root
