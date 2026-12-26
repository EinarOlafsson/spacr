"""Item 1273: one setting for each thing in the analysis modules.

One test per merge. Each holds the old name alone, both names in agreement,
both names in conflict and the new name alone, and checks that an older file
gives the behaviour its run had.
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path

import pytest

from spacr import cli
from spacr import settings as S
from spacr import validate

ROOT = Path(__file__).resolve().parents[1]


def _file(tmp_path, values):
    """A settings CSV holding ``values``."""
    path = tmp_path / "settings.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Key", "Value"])
        writer.writerows(values.items())
    return str(path)


def _resolve(tmp_path, module, values, overrides=()):
    """What ``spacr-run <module> --settings <file>`` gives the pipeline."""
    return dict(cli.resolve_settings(cli.MODULES[module], _file(tmp_path, values), overrides))


def _form(values):
    """What a loaded file gives the settings form."""
    from spacr.qt.screens.app_screen import _translate_legacy_setting_keys

    return _translate_legacy_setting_keys(values)


def _gone(*names):
    """The names are offered nowhere, and an old file that has one is told."""
    from spacr.qt.screens import settings_model

    source = Path(settings_model.__file__).read_text(encoding="utf-8")
    for name in names:
        assert name not in S.expected_types
        assert name not in S.tooltips
        assert not any(name in keys for keys in S.categories.values())
        assert f'"{name}"' not in source
        assert name in validate.RETIRED_SETTINGS
        assert validate._check_retired_keys({name: 1})


SWITCHES = {
    "outlier_points": (("recruitment", "replication"), "outlier_points_method", "none", "mad", "iqr"),
    "representative_crops": (("recruitment", "replication"), "representative_crops_n", 0, 5, 3),
    "counterfactuals": (("activation",), "counterfactual_crops", 0, 256, 40),
}


@pytest.mark.parametrize("switch", sorted(SWITCHES))
def test_a_switch_is_folded_into_the_value_beside_it(switch, tmp_path, caplog):
    modules, name, off, default, other = SWITCHES[switch]
    _gone(switch)
    for module in modules:
        with caplog.at_level(logging.INFO, logger=S.LOG.name):
            assert _resolve(tmp_path, module, {switch: False})[name] == off
        assert switch in caplog.text and name in caplog.text
        assert _resolve(tmp_path, module, {switch: True})[name] == default
        assert _resolve(tmp_path, module, {switch: True, name: other})[name] == other
        assert _resolve(tmp_path, module, {switch: False, name: off})[name] == off
        # Off with a value beside it is an untouched default: the run was off.
        assert _resolve(tmp_path, module, {switch: False, name: other})[name] == off
        assert _resolve(tmp_path, module, {name: other})[name] == other
        assert switch not in _resolve(tmp_path, module, {switch: False})
        assert _resolve(tmp_path, module, {}, [f"{switch}=False"])[name] == off
        assert _resolve(tmp_path, module, {}, [f"{switch}=True"])[name] == default
    assert _form({switch: "False", name: other}) == {name: off}


def test_the_panels_read_the_outlier_method_alone():
    from spacr.submodules import _outlier_points_method

    assert _outlier_points_method({"outlier_points_method": "none"}) is None
    assert _outlier_points_method({}) is None
    assert _outlier_points_method({"outlier_points_method": None}) == "mad"
    assert _outlier_points_method({"outlier_points_method": "iqr:2"}) == "iqr:2"
    for defaults in (S.get_analyze_recruitment_default_settings, S.set_analyze_replication_defaults):
        assert defaults({"outlier_points": False})["outlier_points_method"] == "none"


UNREAD = {"ig_steps": (50, 80), "ig_baseline": ("zero", "blur"),
          "occlusion_window": (8, 16), "occlusion_stride": (4, 8)}


def test_the_method_settings_of_the_activation_maps_reach_the_run(tmp_path, caplog):
    """They were stored, shown and read by nothing; an older file runs as it ran."""
    from spacr.deep_spacr import _attribution_method_options

    chosen = {key: other for key, (_used, other) in UNREAD.items()}
    assert _attribution_method_options("integrated_gradients", chosen) == {
        "n_steps": 80, "baseline": "blur"}
    assert _attribution_method_options("occlusion", chosen) == {"window": 16, "stride": 8}
    assert _attribution_method_options("gradcam", chosen) == {}

    stamped = {S.SETTINGS_VERSION_KEY: S.SETTINGS_SCHEMA_VERSION, **chosen}
    now = _resolve(tmp_path, "activation", stamped)
    assert {key: now[key] for key in chosen} == chosen
    old = {S.SETTINGS_VERSION_KEY: 1184, S.REPLAY_OLD_SETTINGS_KEY: True, **chosen}
    with caplog.at_level(logging.WARNING, logger=S.LOG.name):
        then = _resolve(tmp_path, "activation", old)
    assert {key: then[key] for key in chosen} == {key: used for key, (used, _) in UNREAD.items()}
    assert all(key in caplog.text for key in chosen)
    # A pipeline that has no such setting is left alone.
    assert "ig_steps" not in _resolve(tmp_path, "regression", {})


def test_integrated_gradients_uses_the_steps_and_baseline_it_is_given():
    torch = pytest.importorskip("torch")
    pytest.importorskip("captum")
    from spacr.attribution import AttributionMapGenerator
    from spacr.deep_spacr import _attribution_method_options

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.Tanh(),
                                torch.nn.Flatten(), torch.nn.Linear(2 * 64, 2)).eval()
    crops = torch.rand(1, 1, 8, 8)

    def maps(method, **settings):
        options = _attribution_method_options(method, settings)
        return AttributionMapGenerator(model, method=method, **options).compute_maps_and_predictions(crops)[0]

    for method, defaults, other in (
            ("integrated_gradients", {"ig_steps": 50, "ig_baseline": "zero"}, {"ig_baseline": "blur"}),
            ("occlusion", {"occlusion_window": 8, "occlusion_stride": 4}, {"occlusion_window": 2, "occlusion_stride": 1})):
        assert torch.equal(maps(method), maps(method, **defaults)), "the defaults give the map of older runs"
        assert not torch.equal(maps(method), maps(method, **{**defaults, **other}))
