"""Item 569: one alpha gate, off by default, for everything built from features/future.

The maintainer's rule of 2026-09-26: "there should be a preference called
show alpha features, that is off by default ... This goes for all implemented
items on the future features list from now on."

So three things are pinned here:

* the switch is off on a fresh install, persists, and applies live -- a
  screen already open changes when Preferences closes, no restart;
* every element in ``spacr.settings.ALPHA_FEATURES`` is walked and asserted
  hidden with the switch off and shown with it on, and a hidden setting still
  reaches the run;
* a feature file in ``features/future`` whose Status says it is built,
  implemented or done in its headline registers something with the gate,
  unless it is on the exemption list below.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings                              # noqa: E402

from spacr import settings as spacr_settings                      # noqa: E402
from spacr.settings import (ALPHA_FEATURES, ALPHA_KINDS,          # noqa: E402
                            _alpha_choices, _alpha_names)

ROOT = Path(__file__).resolve().parents[2]
FEATURE_LIST = ROOT / "features" / "feature_list"


def _future_items():
    for path in sorted(FEATURE_LIST.glob("*.txt")):
        if _item_number(path) is None:
            continue
        source = path.read_text(encoding="utf-8")
        metadata = re.findall(r"^Lifecycle:.*$", source, re.M)
        assert len(metadata) == 1 and re.fullmatch(r"Lifecycle:\s*(new|future)\s*", metadata[0]), path
        if metadata[0].split(":", 1)[1].strip() == "future":
            yield path

# Future items that were built and released as ordinary features before the
# alpha rule existed. Each is exempt from the guard below; the reason is the
# same for all of them.
RELEASED_BEFORE_THE_ALPHA_RULE = {
    59: "released before the alpha rule of 2026-09-26",
    370: "public scorecard tooltips and API shipped before 2026-09-26; later work reconciled the cards",
    407: "released before the alpha rule of 2026-09-26",
    423: "released before the alpha rule of 2026-09-26",
    424: "released before the alpha rule of 2026-09-26",
    425: "released before the alpha rule of 2026-09-26",
    474: "released before the alpha rule of 2026-09-26",
    476: "released before the alpha rule of 2026-09-26",
    489: "released before the alpha rule of 2026-09-26",
    490: "released before the alpha rule of 2026-09-26",
    491: "released before the alpha rule of 2026-09-26",
    # 405, 475 and 501 left this list on 2026-09-28 (item 591): SAMCell, SpotNet
    # and the plaque growth estimate are validated only on synthetic data or
    # miss their real-data target, so they register with the gate instead.
    # 404 left it on 2026-10-04: its live_cell scorecard concluded DINOCell
    # stays an alpha backend, so its choice and zoo row register too.
    586: "packaging only (Apptainer definition and recipes): nothing in the app to hide",
    587: "packaging only (offline installer bundle): nothing in the app to hide",
    411: "API documentation only (nested-helper pages and translations): nothing in the app to hide",
    796: "bug fix only, no setting (done as 838)",
    797: "bug fix only, no setting (done as 837)",
    798: "bug fix only, no setting (done as 840)",
    851: "bug fix in the alpha OPS phenotype path; its settings are hidden with item 752's page",
    858: "bug fix (out of memory) in the alpha OPS phenotype path; its settings are hidden with item 752's page",
    859: "bug check in the alpha OPS phenotype path; ops_feature_qc is hidden with item 752's page",
    852: "alpha OPS phenotype path: ops_ownership is registered in ALPHA_FEATURES[752] and hidden with its page",
    853: "alpha OPS phenotype path: ops_flatfield and its maps, fields and field list are registered in ALPHA_FEATURES[752] and hidden with its page",
    857: "alpha OPS phenotype path: ops_ph_funk_features is registered in ALPHA_FEATURES[752] and hidden with its page",
    860: "alpha OPS phenotype path: ops_drop_failed_fields is registered in ALPHA_FEATURES[752] and hidden with its page",
    861: "alpha OPS phenotype path: ops_drop_nonfinite_rows is registered in ALPHA_FEATURES[752] and hidden with its page",
    862: "alpha OPS phenotype path: ops_ph_zernike is registered in ALPHA_FEATURES[752] and hidden with its page",
    854: "alpha OPS phenotype path: ops_profile_normalisation and the ops_tvn_* settings are registered in ALPHA_FEATURES[752] and hidden with its page",
    855: "alpha OPS phenotype path: ops_cluster_benchmark and its benchmark, cluster and consensus settings are registered in ALPHA_FEATURES[752] and hidden with its page",
    856: "alpha OPS phenotype path: ops_mitotic_model is registered in ALPHA_FEATURES[752] and hidden with its page",
    863: "alpha Measure profiling: the tvn choice of profiling_normalization is hidden with the profiling settings of ALPHA_FEATURES[547]",
    870: "alpha Measure profiling: the ljosa_percentile choice of profiling_normalization is hidden with the profiling settings of ALPHA_FEATURES[547]",
    892: "library entry only (spacr.sp_stats.cross_screen_similarity, settings in CROSS_SCREEN_DEFAULTS): no setting or screen in the app to hide",
    895: "library entry only (spacr.sp_stats.profile_retrieval, settings in PROFILE_RETRIEVAL_DEFAULTS): no setting or screen in the app to hide",
    794: "bug fix only (xgboost fits on machines without a GPU): no setting, nothing in the app to hide",
    792: "bug fix only (GLCM homogeneity finite for objects narrower than the offset): no setting, nothing in the app to hide",
    793: "bug fix only (Measure divides by the flat field in float32, no clipping): no setting, nothing in the app to hide",
    799: "bug fix only (no +inf distance columns without a pathogen mask): no setting, nothing in the app to hide",
    928: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): guide-bootstrap consensus clustering",
    929: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): calibrated cluster test",
    934: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): shared per-object measurements for Measure and OPS",
    948: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): pairs consensus",
    949: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): prefix decoy FDR calibration",
    953: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): published comparator control rows",
    955: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): prefix FDR sweep",
    995: "promoted out of alpha 2026-12-08 (maintainer Einar 12-08): field-centred DNA fit for the cell cycle",
    873: "promoted out of alpha by item 946 (maintainer, 2026-11-14: make rule_a_s2 the default): the rule (a) + S2 decode is the OPS decode default",
    939: "promoted out of alpha by item 946: per-well automatic decode thresholds are the OPS decode default",
}

BUILT = re.compile(r"\b(built|implemented|done)\b", re.IGNORECASE)

# Settings-only screens that are not in the module registry but render a form.
# anndata_export (581's table export settings) is the page folded into Measure.
# ops carries 554's Spotiflow entry of ops_spot_detector.
# activation carries 564's counterfactual settings (Activation Maps).
EXTRA_SETTINGS_HOSTS = ("timelapse", "anndata_export", "ops", "activation")

# N707 moved this switch out of module forms and into Preferences -> Plugins.
PREFERENCE_SETTINGS = {"export_vvvv": "PreferencesExportVvvv"}

# Item 969 moved the OPS e-test power curve out of the OPS form and into the
# Power module's alpha section ``PowerOpsCurve``, which hides as one widget;
# tests/qt/test_ops_settings_layout_969.py checks that gate.
SECTION_SETTINGS = {key: "PowerOpsCurve" for key in (
    "ops_power_cells", "ops_power_seeds", "ops_power_retrieval",
    "ops_power_gene_list", "ops_power_reference_rows")}


@pytest.fixture(autouse=True)
def _no_screen_outlives_its_test(qtbot):
    """Close every screen this file's tests built, and flush their idle work and deletes.

    A screen builds lazily and schedules idle-time work and deferred deletes.
    Left to run, they land in whichever test runs next in the same process and
    show up as extra work in a test that counts it (item 979).
    """
    yield
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    from spacr.qt.screens.app_screen import AppScreen

    for widget in QApplication.allWidgets():
        if isinstance(widget, AppScreen) and isValid(widget):
            widget.close()
            widget.deleteLater()
    for _ in range(5):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        QCoreApplication.processEvents()


@pytest.fixture
def prefs(tmp_path, monkeypatch):
    """Preferences read and written through a throwaway INI file."""
    from spacr.qt import preferences

    path = tmp_path / "alpha.ini"
    monkeypatch.setattr(preferences, "_settings",
                        lambda: QSettings(str(path), QSettings.IniFormat))
    preferences.set_show_alpha(True)
    return preferences


def _status_line(text: str) -> str:
    """The headline of a feature file's Status: its first line.

    The headline is where an item says what state it is in. The lines under
    it narrate, and a narration mentions "done" or "implemented" about parts
    of work that is still open (370: "what done looks like"; 411: "CI wiring
    implemented" under IN PROGRESS), which is not the item being built.
    """
    for line in text.splitlines():
        if line.strip().lower().startswith("status:"):
            return line.strip()
    return ""


def _item_number(path: Path):
    match = re.match(r"^(\d+)_", path.name)
    return int(match.group(1)) if match else None


def test_the_switch_is_off_by_default_and_round_trips(prefs):
    assert prefs._get_show_alpha_features() is False
    assert prefs._is_alpha_visible() is False
    prefs._set_show_alpha_features(True)
    assert prefs._get_show_alpha_features() is True
    assert prefs._is_alpha_visible() is True
    prefs._set_show_alpha_features(False)
    assert prefs._is_alpha_visible() is False
    assert prefs._is_alpha_visible("settings", "src") is True
    assert prefs.get_show_alpha() is True


def test_the_gate_hides_every_registered_name_until_alpha_features_are_on(
        prefs):
    """Every registered setting, widget, module and model, hidden then shown.

    One walk of the registry in place of a copy of the same two asserts in
    each feature's own test file; those files still pin what their item
    registers. Settings that are not alpha stay visible with the gate shut.
    """
    from spacr.settings import _alpha_species_names

    kinds = ("settings", "widgets", "apps", "models")
    names = {kind: sorted(_alpha_names(kind) - _alpha_species_names(kind))
             for kind in kinds}
    assert names["settings"] and names["models"]
    never_alpha = ("src", "anndata_out", "illumination_model")

    shown = {(kind, name) for kind in kinds for name in names[kind]
             if prefs._is_alpha_visible(kind, name)}
    assert not shown, sorted(shown)
    assert all(prefs._is_alpha_visible("settings", key) for key in never_alpha)
    prefs._set_show_alpha_features(True)
    hidden = {(kind, name) for kind in kinds for name in names[kind]
              if not prefs._is_alpha_visible(kind, name)}
    assert not hidden, sorted(hidden)


def test_the_preferences_dialog_loads_and_saves_the_switch(qtbot, prefs,
                                                           monkeypatch):
    from PySide6.QtWidgets import QDialogButtonBox, QWidget

    monkeypatch.setattr(prefs, "apply_preferences_to_app",
                        lambda *args: None)
    dialog = prefs.PreferencesDialog()
    qtbot.addWidget(dialog)
    switch = dialog.findChild(QWidget, "ShowAlphaFutureFeatures")
    assert switch is not None and switch.isChecked() is False
    switch.setChecked(True)
    dialog.findChild(QDialogButtonBox).accepted.emit()
    assert prefs._get_show_alpha_features() is True


def test_every_registration_names_a_known_kind_and_a_real_thing():
    """A registration that names nothing would hide nothing and pass."""
    from spacr.qt.app import APPS
    from spacr.qt.screens.map_barcodes import page_fold_host
    from spacr.qt.screens.settings_model import resolve_default_settings
    from spacr.validate import APP_FUNCTIONS

    for host in EXTRA_SETTINGS_HOSTS:
        resolve_default_settings(host)
    source = "\n".join(path.read_text(encoding="utf-8", errors="ignore")
                       for path in (ROOT / "spacr").rglob("*.py")
                       if "i18n_catalogs" not in path.parts)
    for item, entry in ALPHA_FEATURES.items():
        assert entry, f"item {item} registers nothing"
        assert set(entry) <= set(ALPHA_KINDS), (item, set(entry))
        for key in entry.get("settings", ()):
            assert key in spacr_settings.expected_types, (item, key)
        for key, values in (entry.get("choices") or {}).items():
            assert key in spacr_settings.expected_types, (item, key)
            assert values, (item, key)
        for name in entry.get("widgets", ()):
            assert any(f"setObjectName({quote}{name}{quote})" in source
                       for quote in ('"', "'")), (item, name)
        for key in entry.get("apps", ()):
            # A page fold (OPS-style: a host switch opening a module page)
            # has no APPS row but is a module the gate hides all the same;
            # so is an API-only module (item 921's ops_large_sites), which
            # the workflow map and user guides leave out while it is alpha.
            assert (key in {row[0] for row in APPS}
                    or page_fold_host(key) is not None
                    or key in APP_FUNCTIONS), (item, key)


def _hosts_for(keys):
    """``app -> keys`` for the first settings screen that has each key."""
    from spacr.qt.app import APPS
    from spacr.qt.screens.settings_model import resolve_default_settings

    candidates = [row[0] for row in APPS] + list(EXTRA_SETTINGS_HOSTS)
    hosts = {}
    for key in sorted(keys):
        for app_key in candidates:
            try:
                defaults = resolve_default_settings(app_key)
            except Exception:
                continue
            if key in defaults:
                hosts.setdefault(app_key, set()).add(key)
                break
        else:
            pytest.fail(f"alpha setting {key!r} is on no settings screen; "
                        "add its screen to EXTRA_SETTINGS_HOSTS")
    return hosts


def _alpha_rows(screen, keys):
    return {key: screen.setting_row_is_visible(key) for key in keys}


def _alpha_choice_rows(screen):
    out = {}
    model = screen._settings_model
    for key in _alpha_names("choices"):
        combo = model._built_control(key)
        if combo is None:
            continue
        for index in range(combo.count()):
            names = {combo.itemText(index), str(combo.itemData(index))}
            for name in names & _alpha_choices(key):
                out[(key, name)] = not combo.view().isRowHidden(index)
    return out


def test_every_registered_setting_and_choice_follows_the_switch_live(
        qtbot, prefs):
    """The registry walk: hidden off, shown on, hidden again, value kept."""
    from spacr.qt.screens.app_screen import AppScreen
    from spacr.qt.settings_search import ALL, install
    from spacr.qt.widget_cleanup import retire_pyqtgraph_menus

    wanted = set(_alpha_names("settings")) | set(_alpha_names("choices"))
    seen_choices = set()
    for app_key, keys in _hosts_for(wanted - PREFERENCE_SETTINGS.keys()
                                    - SECTION_SETTINGS.keys()).items():
        screen = AppScreen(app_key)
        try:
            for dimension in ("z", "t"):
                screen.set_dimension(dimension, True)
            bar = install(screen) or getattr(screen, "_settings_search", None)
            if bar is not None:
                bar.set_level(ALL)
            settings_keys = keys & _alpha_names("settings")
            for key in keys:
                screen._open_the_heading_of(key)
            screen._refresh_alpha_visibility()

            assert not any(_alpha_rows(screen, settings_keys).values()), (
                app_key, _alpha_rows(screen, settings_keys))
            assert not any(_alpha_choice_rows(screen).values()), app_key
            if bar is not None:
                assert not settings_keys & set(bar.indexed_keys())
                for key in settings_keys:
                    bar.set_query(key)
                    assert key not in bar.visible_keys()
                bar.set_query("")
            collected = screen._settings_model.collect()
            for key in settings_keys:
                assert key in collected, (app_key, key)

            prefs._set_show_alpha_features(True)
            screen._refresh_alpha_visibility()
            assert all(_alpha_rows(screen, settings_keys).values()), (
                app_key, _alpha_rows(screen, settings_keys))
            choices = _alpha_choice_rows(screen)
            assert all(choices.values()), (app_key, choices)
            seen_choices.update(choices)
            if bar is not None:
                assert settings_keys <= set(bar.indexed_keys())

            prefs._set_show_alpha_features(False)
            screen._refresh_alpha_visibility()
            assert not any(_alpha_rows(screen, settings_keys).values())
            assert not any(_alpha_choice_rows(screen).values())
        finally:
            retire_pyqtgraph_menus(screen)
            screen.close()
            screen.deleteLater()
    expected = {(key, value) for key in _alpha_names("choices")
                for value in _alpha_choices(key)}
    assert expected <= seen_choices, expected - seen_choices


def test_registered_preference_settings_follow_the_gate(qtbot, prefs, monkeypatch):
    """A relocated switch stays gated and retains its saved value while hidden."""
    from PySide6.QtWidgets import QCheckBox

    from spacr.qt.widgets import ambient

    monkeypatch.setattr(ambient.AmbientWidget, "_start_producer", lambda self: None)
    assert PREFERENCE_SETTINGS == {"export_vvvv": "PreferencesExportVvvv"}
    assert set(PREFERENCE_SETTINGS) <= _alpha_names("settings")
    assert set(PREFERENCE_SETTINGS.values()) <= _alpha_names("widgets")
    prefs._set_export_vvvv(True)
    for visible in (False, True, False):
        prefs._set_show_alpha_features(visible)
        dialog = prefs.PreferencesDialog()
        qtbot.addWidget(dialog)
        try:
            switch = dialog.findChild(QCheckBox, PREFERENCE_SETTINGS["export_vvvv"])
            if visible:
                assert switch is not None and switch.isChecked()
                assert not switch.isHidden()
            else:
                assert switch is None
            assert prefs._get_export_vvvv() is True
            assert prefs._vvvv_export_enabled() is visible
        finally:
            dialog.close()
            dialog.deleteLater()


def test_a_saved_alpha_entry_still_loads_and_runs_while_hidden(qtbot, prefs):
    """Hidden is not refused: a settings file that chose timeflows keeps it."""
    from spacr.qt.screens.app_screen import AppScreen

    for key in _alpha_names("choices"):
        for app_key in _hosts_for({key}):
            screen = AppScreen(app_key)
            try:
                screen._open_the_heading_of(key)
                screen._refresh_alpha_visibility()
                value = sorted(_alpha_choices(key))[0]
                assert screen._settings_model.set_value_for_key(key, value)
                assert screen._settings_model.collect()[key] == value
            finally:
                screen.close()
                screen.deleteLater()


def test_every_registered_widget_follows_the_switch(qtbot, prefs):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QLabel, QWidget

    root = QWidget()
    qtbot.addWidget(root)
    things = {}
    for name in sorted(_alpha_names("widgets")):
        label = QLabel(name, root)
        label.setObjectName(name)
        action = QAction(name, root)
        action.setObjectName(name)
        things[name] = (label, action)
    idle = QLabel("never shown", root)
    idle.setObjectName(next(iter(sorted(_alpha_names("widgets"))), "x"))
    idle.setVisible(False)

    prefs._apply_alpha_widgets(root)
    for name, (label, action) in things.items():
        assert label.isHidden() and not action.isVisible(), name
    prefs._set_show_alpha_features(True)
    prefs._set_show_alpha_species(True)
    prefs._apply_alpha_widgets(root)
    for name, (label, action) in things.items():
        assert not label.isHidden() and action.isVisible(), name
    assert idle.isHidden()


def test_the_cluster_gpu_checkbox_is_hidden_on_the_real_screen(
        qtbot, qt_theme_applied, tmp_path, prefs):
    from tests.qt.test_distributed_jobs_screen import Runner, _manager
    from spacr.qt.screens.distributed_jobs import DistributedJobsScreen
    from spacr.remote_execution import CommandResult

    manager = _manager(tmp_path, Runner(CommandResult(0, "c-1\n")))
    screen = DistributedJobsScreen(manager=manager, threaded=False,
                                   auto_poll=False)
    qtbot.addWidget(screen)
    assert prefs._apply_alpha_widgets(screen) >= 1
    assert screen._allocated_gpus.isHidden()
    prefs._set_show_alpha_features(True)
    prefs._apply_alpha_widgets(screen)
    assert not screen._allocated_gpus.isHidden()


def test_the_gpu_progress_line_stays_hidden_while_the_gate_is_shut(qtbot,
                                                                  prefs):
    from PySide6.QtWidgets import QLabel

    from spacr import _mask_workers as mw
    from spacr.qt.screens.app_screen import AppScreen

    class Host:
        _gpu_progress = QLabel()

    host = Host()
    host._gpu_progress.setObjectName("MaskGpuProgress")
    qtbot.addWidget(host._gpu_progress)
    state = {"total_batches": 2, "completed_batches": ["a"], "workers": {
        0: {"state": "running", "completed": 1, "total": 2}}}
    line = mw._progress_line("cell", state) + "\n"
    AppScreen._show_mask_gpu_progress(host, line)
    assert host._gpu_progress.isHidden()
    prefs._set_show_alpha_features(True)
    AppScreen._show_mask_gpu_progress(host, line)
    assert not host._gpu_progress.isHidden()


def test_apps_and_model_rows_go_through_the_same_gate(qtbot, prefs,
                                                     monkeypatch):
    """Whole screens and zoo rows, with a stand-in registration of each."""
    from spacr import model_zoo as mz
    from spacr.qt.app import app_is_visible
    from spacr.qt.screens.model_zoo import _model_is_alpha_hidden

    registry = dict(ALPHA_FEATURES)
    registry[99999] = {"apps": ("power",), "models": ("alpha_standin",)}
    monkeypatch.setattr(spacr_settings, "ALPHA_FEATURES", registry)
    for entry in ALPHA_FEATURES.values():
        for key in entry.get("apps", ()):
            assert app_is_visible(key) is False, key
    assert app_is_visible("power") is False
    assert app_is_visible("mask") is True
    standin = mz.ModelEntry(key="alpha_standin_v2", name="alpha_standin",
                            kind="cellpose", source="remote")
    assert _model_is_alpha_hidden(standin) is True
    prefs._set_show_alpha_features(True)
    assert app_is_visible("power") is True
    assert _model_is_alpha_hidden(standin) is False


def test_headless_runs_never_consult_the_gate():
    """The run defaults keep every alpha setting, whatever the GUI shows."""
    from spacr.settings import set_default_settings_preprocess_generate_masks

    defaults = set_default_settings_preprocess_generate_masks({})
    assert {"mask_parallel", "mask_gpu_indices", "timeflows_model"} <= set(
        defaults)
    kept = set_default_settings_preprocess_generate_masks(
        {"timelapse_mode": "timeflows", "timeflows_model": "/m.pt",
         "mask_parallel": True})
    assert kept["timelapse_mode"] == "timeflows"
    assert kept["timeflows_model"] == "/m.pt"
    assert kept["mask_parallel"] is True


def test_a_built_future_item_registers_with_the_gate():
    """The standing rule: built from features/future means alpha until promoted."""
    offenders = []
    for path in _future_items():
        item = _item_number(path)
        if item is None:
            continue
        status = _status_line(path.read_text(encoding="utf-8",
                                             errors="ignore"))
        if not BUILT.search(status):
            continue
        # 634: the organism pages register in ALPHA_SPECIES, the same shape.
        if (item in ALPHA_FEATURES or item in spacr_settings.ALPHA_SPECIES
                or item in RELEASED_BEFORE_THE_ALPHA_RULE):
            continue
        offenders.append(f"{path.name}: {status}")
    assert not offenders, (
        "future items marked built with nothing registered in "
        "spacr.settings.ALPHA_FEATURES:\n  " + "\n  ".join(offenders))


def test_the_exemption_list_names_only_future_items():
    names = {_item_number(path) for path in _future_items()}
    assert set(RELEASED_BEFORE_THE_ALPHA_RULE) <= names
    assert not set(RELEASED_BEFORE_THE_ALPHA_RULE) & set(ALPHA_FEATURES)


def test_consolidated_lifecycle_keeps_only_future_items_behind_the_alpha_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__, fromlist=['FEATURE_LIST']), 'FEATURE_LIST', tmp_path)
    future = tmp_path / '540_assay.txt'
    future.write_text('Assay\nLifecycle: future\nStatus: DONE\n', encoding='utf-8')
    (tmp_path / '709_issues.txt').write_text('Issues\nLifecycle: new\nStatus: DONE\n', encoding='utf-8')
    assert list(_future_items()) == [future]


@pytest.mark.parametrize('metadata', ['', 'Lifecycle: retired\n',
                                      'Lifecycle: future\nLifecycle: new\n'])
def test_consolidated_alpha_scan_refuses_ambiguous_or_missing_lifecycle(tmp_path, monkeypatch, metadata):
    monkeypatch.setattr(__import__(__name__, fromlist=['FEATURE_LIST']), 'FEATURE_LIST', tmp_path)
    item = tmp_path / '540_assay.txt'
    item.write_text('Assay\n' + metadata, encoding='utf-8')
    with pytest.raises(AssertionError):
        list(_future_items())
