"""Run dashboard (1118) step 10: the two alpha switches in Preferences, and the GUI attach."""
from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialogButtonBox, QWidget

from spacr.run_dashboard import config
from spacr.settings import ALPHA_FEATURES
from tests.qt.test_job_queue_1116 import _spacr_home  # noqa: F401


@pytest.fixture
def prefs(tmp_path, monkeypatch, qt_theme_applied):
    from spacr.qt import preferences

    path = tmp_path / "dash.ini"
    monkeypatch.setattr(preferences, "_settings",
                        lambda: QSettings(str(path), QSettings.IniFormat))
    return preferences


def test_both_switches_are_registered_alpha_widgets_and_default_off(qtbot, prefs):
    assert ALPHA_FEATURES[1118]["widgets"] == ("DashboardEnabled", "DashboardRemote")
    assert config.load_settings().enabled is False and config.load_settings().remote is False
    prefs._set_show_alpha_features(False)
    dlg = prefs.PreferencesDialog()
    qtbot.addWidget(dlg)
    for name in ALPHA_FEATURES[1118]["widgets"]:
        assert dlg.findChild(QWidget, name) is None


def test_switching_on_in_preferences_is_stored_and_read_back(qtbot, prefs):
    prefs._set_show_alpha_features(True)
    dlg = prefs.PreferencesDialog()
    qtbot.addWidget(dlg)
    enabled = dlg.findChild(QWidget, "DashboardEnabled")
    remote = dlg.findChild(QWidget, "DashboardRemote")
    assert enabled is not None and remote is not None
    assert not enabled.isChecked() and not remote.isChecked()
    enabled.setChecked(True)
    dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.Save).click()
    stored = config.load_settings()
    assert stored.enabled is True and stored.remote is False


def test_window_attaches_a_manager_only_when_switched_on(qtbot, tmp_path, monkeypatch, prefs):
    from spacr.qt.job_queue import JobQueueController

    monkeypatch.setenv("SPACR_DASHBOARD_HOME", str(tmp_path / "dash"))
    store = prefs._settings()
    store.setValue("dashboard/enabled", False)
    from spacr import run_dashboard

    ctl = JobQueueController(threaded=False)
    assert run_dashboard.attach(ctl) is None
    store.setValue("dashboard/enabled", True)
    mgr = run_dashboard.attach(ctl)
    assert mgr is not None
    mgr.stop()
    ctl.shutdown()
