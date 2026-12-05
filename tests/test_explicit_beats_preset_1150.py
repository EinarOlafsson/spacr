"""Item 1150: a setting the user gave beats a preset whatever its value.

Every preset filled by :func:`spacr.settings.fill_preset` is checked row by
row: the row set explicitly to its default survives the preset through the
Python API (a plain dict and a dict filled by ``ops_defaults``), a settings
file, the ``spacr-run`` command line and the GUI form.
"""
import csv

import pytest

from spacr import ops_decode, ops_tvn
from spacr.ops_settings import OPS_DEFAULTS, ops_defaults
from spacr.settings import (EXPLICIT_KEYS_KEY, LEGACY_EXPLICIT,
                            _PRESET_SELECTOR_KEYS, SETTINGS_SCHEMA_VERSION,
                            SETTINGS_VERSION_KEY, record_explicit_keys)


def _decode(settings):
    return ops_decode.resolve_settings(settings)


def _profile(settings):
    return ops_tvn.resolve_profile_settings(settings)[1]


PRESETS = []
for _name, _rows in ops_decode.DECODE_PRESETS.items():
    PRESETS.append(("ops_decode_preset", _name, _rows, _decode))
for _name, _rows in ops_tvn.PROFILE_PRESETS.items():
    PRESETS.append(("ops_profile_recipe", _name, _rows, _profile))

CASES = [pytest.param(selector, name, row, resolve,
                      id=f"{name}-{row}")
         for selector, name, rows, resolve in PRESETS
         for row in sorted(rows)
         if OPS_DEFAULTS.get(row) is not None]


def _default(row):
    return OPS_DEFAULTS[row]


def _text(value):
    return str(value)


def test_every_preset_is_covered():
    assert {selector for selector, _, _, _ in PRESETS} <= set(_PRESET_SELECTOR_KEYS)
    assert "brieflow_aggregate" in ops_tvn.PROFILE_PRESETS
    assert "rule_a_s2" in ops_decode.DECODE_PRESETS
    assert len(CASES) == sum(len(rows) for _, _, rows, _ in PRESETS)


def test_the_reported_case():
    given = {"ops_profile_recipe": "brieflow_aggregate", "ops_profile_impute": "median"}
    assert _profile(given)["ops_profile_impute"] == "median"
    assert _profile(ops_defaults(dict(given)))["ops_profile_impute"] == "median"


@pytest.mark.parametrize("selector,name,row,resolve", CASES)
def test_an_api_dict(selector, name, row, resolve):
    given = {selector: name, row: _default(row)}
    assert resolve(ops_defaults(dict(given)))[row] == _default(row)
    assert resolve(record_explicit_keys(dict(given)))[row] == _default(row)
    if selector == "ops_profile_recipe":
        assert resolve(dict(given))[row] == _default(row)


def test_the_decode_run_functions_record_what_they_were_given(monkeypatch):
    seen = []

    def stop(settings, defaults=None):
        seen.append(settings)
        raise RuntimeError("stop")

    monkeypatch.setattr(ops_decode, "resolve_settings", stop)
    given = {"ops_decode_preset": "rule_a_s2", "ops_pixel_quality": 0.2}
    for run in (ops_decode.run_decode_qc, ops_decode.run_compare_calls):
        with pytest.raises(RuntimeError, match="stop"):
            run("db", "plate", ["A1"], dict(given), ["AAAA"])
    assert all(sorted(s[EXPLICIT_KEYS_KEY]) == sorted(given) for s in seen)
    assert len(seen) == 2


@pytest.mark.parametrize("selector,name,row,resolve", CASES)
def test_an_unset_row_takes_the_preset(selector, name, row, resolve):
    rows = dict(PRESETS[[p[1] for p in PRESETS].index(name)][2])
    assert resolve({selector: name})[row] == rows[row]
    assert resolve(ops_defaults({selector: name}))[row] == rows[row]


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Key", "Value"])
        writer.writerows(rows)


@pytest.mark.parametrize("selector,name,row,resolve", CASES)
def test_a_settings_file(tmp_path, selector, name, row, resolve):
    from spacr.cli import resolve_module, resolve_settings

    path = tmp_path / "settings.csv"
    _write(path, [(SETTINGS_VERSION_KEY, str(SETTINGS_SCHEMA_VERSION)),
                  (selector, name), (row, _text(_default(row)))])
    loaded = resolve_settings(resolve_module("ops"), str(path))
    assert resolve(loaded)[row] == _default(row)
    assert resolve(ops_defaults(loaded))[row] == _default(row)


@pytest.mark.parametrize("selector,name,row,resolve", CASES)
def test_the_command_line(selector, name, row, resolve):
    from spacr.cli import build_parser, resolve_module, resolve_settings

    args = build_parser().parse_args(
        ["ops", "--set", f"{selector}={name}",
         "--set", f"{row}={_text(_default(row))}"])
    loaded = resolve_settings(resolve_module(args.module), args.settings, args.set)
    assert resolve(loaded)[row] == _default(row)
    assert resolve(ops_defaults(loaded))[row] == _default(row)


def test_a_file_without_a_row_lets_the_preset_fill_it(tmp_path):
    from spacr.cli import resolve_module, resolve_settings

    path = tmp_path / "settings.csv"
    _write(path, [(SETTINGS_VERSION_KEY, str(SETTINGS_SCHEMA_VERSION)),
                  ("ops_profile_recipe", "brieflow_aggregate")])
    loaded = resolve_settings(resolve_module("ops"), str(path))
    assert _profile(loaded)["ops_profile_impute"] == "knn"


def test_a_file_stamped_before_985_replays_the_old_rule():
    given = {EXPLICIT_KEYS_KEY: LEGACY_EXPLICIT,
             "ops_profile_recipe": "brieflow_aggregate",
             "ops_profile_impute": "median"}
    assert _profile(given)["ops_profile_impute"] == "knn"


def test_ops_defaults_of_nothing_still_takes_every_preset_row():
    resolved = ops_decode.resolve_settings(ops_defaults({}))
    for key, value in ops_decode.RULE_A_S2.items():
        assert resolved[key] == value, key


@pytest.mark.parametrize("selector,name,row,resolve", CASES)
def test_the_gui_form(qtbot, selector, name, row, resolve):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QWidget

    from spacr.qt.screens.settings_model import SettingsWidgets

    holder = QWidget()
    qtbot.addWidget(holder)
    form = SettingsWidgets("ops", holder)
    form.build_sections()
    form._enable_commit_observation(lambda key: None)
    if row not in form._widgets or selector not in form._widgets:
        pytest.skip(f"{row} or {selector} has no control in the ops form")
    assert form.set_value_for_key(selector, name)
    form._setting_committed(selector)
    assert form.set_value_for_key(row, _default(row))
    form._setting_committed(row)
    settings = form.with_explicit_record(form.collect())
    assert row in settings[EXPLICIT_KEYS_KEY]
    assert resolve(settings)[row] == _default(row)
    assert resolve(ops_defaults(settings))[row] == _default(row)
