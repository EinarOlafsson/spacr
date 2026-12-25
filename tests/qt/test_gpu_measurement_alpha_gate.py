"""GPU measurement on Measure is an alpha feature.

Everything built from the future-features list is hidden until Preferences ->
Show alpha features is turned on. For GPU measurement that is its one
setting on the Measure form, under its own "GPU Measurement α"
heading; a value saved while hidden still reaches the run.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


KEY = "measure_gpu"


def test_the_setting_is_registered_under_its_item():
    from spacr.settings import ALPHA_FEATURES, _is_alpha, categories

    assert ALPHA_FEATURES[566] == {"settings": (KEY,)}
    # Item 934's CPU-vs-GPU check sits under the same heading; its two
    # settings left alpha with item 934 and are only read with measure_gpu on.
    checks = ("measure_gpu_check", "measure_gpu_check_rtol")
    assert tuple(categories["GPU Measurement α"]) == (KEY,)
    assert set(checks) <= set(categories["Measurements"])
    assert 934 not in ALPHA_FEATURES
    assert _is_alpha("settings", KEY)
    assert not any(_is_alpha("settings", key) for key in checks)


def test_the_measure_row_follows_the_switch(qtbot, prefs):
    from spacr.qt.screens.app_screen import AppScreen
    from spacr.qt.widget_cleanup import retire_pyqtgraph_menus

    screen = AppScreen("measure")
    try:
        screen._open_the_heading_of(KEY)
        screen._refresh_alpha_visibility()
        assert not screen.setting_row_is_visible(KEY)
        assert screen._settings_model.set_value_for_key(KEY, True)
        assert screen._settings_model.collect()[KEY] is True

        prefs._set_show_alpha_features(True)
        screen._refresh_alpha_visibility()
        assert screen.setting_row_is_visible(KEY)

        prefs._set_show_alpha_features(False)
        screen._refresh_alpha_visibility()
        assert not screen.setting_row_is_visible(KEY)
        assert screen._settings_model.collect()[KEY] is True
    finally:
        retire_pyqtgraph_menus(screen)
        screen.close()
        screen.deleteLater()
