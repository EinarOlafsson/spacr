"""Running a CellProfiler pipeline from Measure is an alpha feature.

Everything built from the future-features list is hidden until Preferences ->
Show alpha features is turned on. For CellProfiler that is its one setting
on the Measure form, under its own "CellProfiler α" heading, and its
Model Zoo row; a value saved while hidden still reaches the run.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


KEY = "cellprofiler_pipeline"


def test_the_setting_is_registered_under_its_item():
    from spacr.settings import ALPHA_FEATURES, _is_alpha, categories

    assert ALPHA_FEATURES[546] == {"settings": (KEY,),
                                   "models": ("cellprofiler_v1",)}
    assert tuple(categories["CellProfiler α"]) == (KEY,)
    assert _is_alpha("settings", KEY)
    assert _is_alpha("models", "cellprofiler_v1")


def test_the_measure_row_follows_the_switch(qtbot, prefs):
    from spacr.qt.screens.app_screen import AppScreen
    from spacr.qt.widget_cleanup import retire_pyqtgraph_menus

    screen = AppScreen("measure")
    try:
        screen._open_the_heading_of(KEY)
        screen._refresh_alpha_visibility()
        assert not screen.setting_row_is_visible(KEY)
        assert screen._settings_model.set_value_for_key(KEY, "/lab/pipelines/nuclei.cppipe")
        assert screen._settings_model.collect()[KEY] == "/lab/pipelines/nuclei.cppipe"

        prefs._set_show_alpha_features(True)
        screen._refresh_alpha_visibility()
        assert screen.setting_row_is_visible(KEY)

        prefs._set_show_alpha_features(False)
        screen._refresh_alpha_visibility()
        assert not screen.setting_row_is_visible(KEY)
        assert screen._settings_model.collect()[KEY] == "/lab/pipelines/nuclei.cppipe"
    finally:
        retire_pyqtgraph_menus(screen)
        screen.close()
        screen.deleteLater()
