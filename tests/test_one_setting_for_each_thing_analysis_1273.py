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


def test_a_pinned_intercept_is_the_number_itself(tmp_path, caplog):
    _gone("intercept_value")
    from spacr.ml import _intercept_arguments

    def resolved(values, overrides=()):
        return _resolve(tmp_path, "regression", values, overrides)["intercept"]

    assert resolved({"intercept": "value", "intercept_value": 2.5}) == 2.5
    assert resolved({"intercept": "value"}) == 0.0
    assert resolved({"intercept_value": 2.5}) == "fitted"
    with caplog.at_level(logging.INFO, logger=S.LOG.name):
        assert resolved({"intercept": "zero", "intercept_value": 2.5}) == "zero"
    assert "intercept_value=2.5 is dropped" in caplog.text
    assert resolved({"intercept": -0.5}) == -0.5
    assert resolved({"intercept": "control"}) == "control"
    assert resolved({}, ["intercept=1.5"]) == 1.5
    assert resolved({"intercept": "value"}, ["intercept_value=3"]) == 3.0
    assert _form({"intercept": "value", "intercept_value": "2.5"}) == {"intercept": 2.5}

    assert _intercept_arguments(2.5) == _intercept_arguments("2.5") == {
        "intercept": "value", "intercept_value": 2.5}
    assert _intercept_arguments(0) == {"intercept": "value", "intercept_value": 0.0}
    assert _intercept_arguments(None) == {"intercept": "fitted", "intercept_value": 0.0}
    assert _intercept_arguments("zero") == {"intercept": "zero", "intercept_value": 0.0}


def test_the_form_takes_a_word_or_a_value_in_one_control(qtbot):
    from spacr.qt.screens.settings_model import SettingsWidgets

    build = SettingsWidgets._build_plain
    read = lambda widget: SettingsWidgets._read_widget(None, widget)
    items = [("fitted", "fitted"), ("none", "none")]
    plan = {"control": "combo", "items": items, "value": "fitted", "editable": True}
    widget = build(plan)
    qtbot.addWidget(widget)
    assert read(widget) == "fitted"
    for text, value in (("0.5", 0.5), ("none", "none"), ("mad:3", "mad:3"), ("", None), ("fitted", "fitted")):
        widget.setEditText(text)
        assert read(widget) == value
    held = build(dict(plan, value=2.5))
    qtbot.addWidget(held)
    assert read(held) == 2.5


def test_the_calibration_is_a_value_of_the_threshold(tmp_path, caplog):
    _gone("calibrate_fraction_threshold")
    from spacr.ml import _fraction_threshold_choice

    old, new = "calibrate_fraction_threshold", "fraction_threshold"

    def resolved(values, overrides=()):
        return _resolve(tmp_path, "regression", values, overrides)[new]

    with caplog.at_level(logging.INFO, logger=S.LOG.name):
        assert resolved({old: True}) == "calibrate"
    assert "is applied as fraction_threshold='calibrate'" in caplog.text
    assert resolved({old: True, new: 0.02}) == "calibrate"
    assert resolved({old: True, new: 0.005}) == "calibrate:0.005"
    assert resolved({old: True, new: ""}) == "calibrate:none"
    assert resolved({old: False, new: 0.005}) == 0.005
    assert resolved({old: False}) == 0.02
    assert resolved({new: "calibrate"}) == "calibrate"
    assert resolved({new: ""}) is None
    assert resolved({}, ["fraction_threshold=calibrate"]) == "calibrate"
    assert resolved({}, ["calibrate_fraction_threshold=True"]) == "calibrate"
    assert _form({old: "True", new: "0.005"}) == {new: "calibrate:0.005"}

    assert _fraction_threshold_choice("calibrate") == (True, 0.02)
    assert _fraction_threshold_choice("calibrate:0.005") == (True, 0.005)
    assert _fraction_threshold_choice("calibrate:none") == (True, None)
    assert _fraction_threshold_choice(None) == _fraction_threshold_choice("") == (False, None)
    assert _fraction_threshold_choice("0.01") == (False, 0.01)
    with pytest.raises(ValueError, match="fraction_threshold='often'"):
        _fraction_threshold_choice("often")


def test_the_cellpose_test_and_apply_steps_use_the_shared_names(caplog):
    _gone("FT", "CP_probability")
    for defaults in (S.get_default_test_cellpose_model_settings,
                     S.get_default_apply_cellpose_model_settings):
        plain = defaults({})
        assert (plain["flow_threshold"], plain["CP_prob"]) == (0.4, 0)
        with caplog.at_level(logging.INFO, logger=S.LOG.name):
            old = defaults({"FT": 0.7, "CP_probability": -1})
        assert "FT=0.7 is applied as flow_threshold" in caplog.text
        assert (old["flow_threshold"], old["CP_prob"]) == (0.7, -1)
        assert not {"FT", "CP_probability"} & set(old)
        assert defaults({"FT": 0.7, "flow_threshold": 0.7})["flow_threshold"] == 0.7
        assert defaults({"flow_threshold": 0.7})["flow_threshold"] == 0.7
        for old_name, new_name in (("FT", "flow_threshold"), ("CP_probability", "CP_prob")):
            with pytest.raises(ValueError, match=f"keep {new_name} and remove {old_name}"):
                defaults({old_name: 0.7, new_name: 0.2})


@pytest.mark.parametrize("module", ["invasion", "replication"])
def test_the_compartment_names_the_parasite_table(module, tmp_path, caplog):
    from spacr.qt.screens.settings_model import _APP_HIDDEN_KEYS

    assert "parasite_table" in _APP_HIDDEN_KEYS[module]

    def resolved(values):
        out = _resolve(tmp_path, module, values)
        return out["parasite_table"], out["compartment"]

    assert resolved({}) == (None, "pathogen")
    with caplog.at_level(logging.INFO, logger=S.LOG.name):
        assert resolved({"parasite_table": "pathogen", "compartment": "pathogen"}) == (None, "pathogen")
    assert "compartment decides it now" in caplog.text
    assert resolved({"parasite_table": "pathogen"}) == (None, "pathogen")
    assert resolved({"compartment": "vacuole"}) == (None, "vacuole")
    # Two names are kept: the run stops, as it did, unless the table has the columns.
    assert resolved({"parasite_table": "toxo", "compartment": "pathogen"}) == ("toxo", "pathogen")
    assert _form({"parasite_table": "vacuole", "compartment": "vacuole"})["parasite_table"] is None


def test_replication_has_one_largest_area(tmp_path, caplog, monkeypatch):
    from spacr import submodules

    old, new, proxy = "max_area", "max_parasite_area", {"replication_method": "size_proxy"}

    def resolved(values):
        out = S.set_analyze_replication_defaults(_resolve(tmp_path, "replication", values))
        assert old not in out
        return out[new]

    direct = {"replication_method": "direct_count"}
    assert resolved({}) is None
    assert resolved({**proxy, old: 5000}) == 5000
    assert resolved({**proxy, old: 10 ** 9}) is None
    assert resolved({**proxy, old: 5000, new: 5000}) == 5000
    with caplog.at_level(logging.INFO, logger=S.LOG.name):
        assert resolved({**proxy, old: 5000, new: 70}) == 5000
        assert resolved({**direct, old: 5000, new: 70}) == 70
    assert "max_area=5000 is applied as max_parasite_area=5000.0" in caplog.text
    assert "max_area=5000 is dropped" in caplog.text
    assert resolved({**direct, old: 5000}) is None
    assert resolved({**proxy, new: 70}) == resolved({**direct, new: 70}) == 70
    assert _form({**proxy, old: "5000"}) == {**proxy, new: 5000.0}
    # Endodyogeny keeps its own setting.
    assert _resolve(tmp_path, "endodyogeny", {old: 5000})[old] == 5000

    ran = []

    def stop(settings):
        ran.append(settings)
        raise RuntimeError("read enough")

    monkeypatch.setattr(submodules, "analyze_endodyogeny", stop)
    for given, limit in (({}, 10 ** 9), ({old: 5000}, 5000), ({new: 70}, 70)):
        with pytest.raises(RuntimeError, match="read enough"):
            submodules.analyze_replication({"src": str(tmp_path), **proxy, **given})
        assert ran[-1][old] == limit


DROPPED = {"max_failure_rate": ("mask", "measure", "classify", "regression"),
           "shap_approximate": ("explain_cv",),
           "grayscale": ("cellpose_masks", "analyze_plaques")}


@pytest.mark.parametrize("name", sorted(DROPPED))
def test_a_setting_nothing_read_is_dropped_and_named(name, tmp_path, caplog):
    assert name in S.DROPPED_SETTINGS
    _gone(name)
    for module in DROPPED[name]:
        with caplog.at_level(logging.INFO, logger=S.LOG.name):
            run = _resolve(tmp_path, module, {name: True})
        assert name not in run and f"{name}=True is dropped" in caplog.text
        assert run == _resolve(tmp_path, module, {})
        caplog.clear()
    assert _form({name: True}) == {}


def test_resnet_features_is_dropped_when_off_and_refused_when_on(tmp_path):
    _gone("resnet_features")
    plain = _resolve(tmp_path, "umap", {})
    assert _resolve(tmp_path, "umap", {"resnet_features": False}) == plain
    with pytest.raises(cli.SettingsError, match="does not have"):
        _resolve(tmp_path, "umap", {"resnet_features": True})
    controls = {"embedding_by_controls": True}
    assert (_resolve(tmp_path, "umap", {"resnet_features": True, **controls})
            == _resolve(tmp_path, "umap", controls)), "it was not read on that path"


def test_the_sweep_leaves_out_the_wells_the_fit_leaves_out(tmp_path, caplog):
    from spacr.well_spec import _threshold_sweep_wells

    old, new = "analysis_excluded_wells", "filter_value"

    def resolved(values, overrides=()):
        run = S.get_perform_regression_default_settings(
            _resolve(tmp_path, "regression", values, overrides))
        return run[old], _threshold_sweep_wells(run)

    assert resolved({}) == (None, ["c1", "c2", "c3"])
    assert resolved({new: "['c9']"}) == (None, ["c9"])
    assert resolved({}, ["filter_value=['c9']"]) == (None, ["c9"])
    assert resolved({new: "['c9']", old: "['c9']"}) == (None, ["c9"])
    blocks = {"negative_control_wells": "['r1']"}
    assert resolved({new: "['c9']", old: "['c9', 'r1']", **blocks}) == (None, ["c9", "r1"])
    # The older run read its own list, so the replay does too, and says so.
    with caplog.at_level(logging.INFO, logger=S.LOG.name):
        assert resolved({new: "['c9']", old: "['c1']"}) == (["c1"], ["c1"])
    assert "leaves out its own wells" in caplog.text
    assert resolved({old: "['c1']"})[1] == ["c1"]
    # Loaded into the form, the copy is blank, so a later change of the filter moves both.
    assert _form({new: ["c9"], old: ["c9"]})[old] is None


def test_the_hit_cut_the_permutation_test_does_not_read_is_named(capsys):
    """fdr_alpha and p_threshold_alpha stay two settings: a raw P cut has its own number."""
    from spacr.ml import _note_the_unread_hit_cut

    _note_the_unread_hit_cut({"fdr_alpha": 0.05, "p_threshold_alpha": 0.05})
    assert capsys.readouterr().out == ""
    for other in ({"p_threshold_alpha": 0.01}, {"p_threshold_kind": "raw"}):
        _note_the_unread_hit_cut({"fdr_alpha": 0.05, "p_threshold_alpha": 0.05, **other})
        assert "not read here" in capsys.readouterr().out
    rules = S.get_setting_dependencies()
    for key in ("p_threshold_alpha", "p_threshold_kind"):
        assert not rules[key]["predicate"]({"inference": "nonparametric"}, {})
        assert rules[key]["predicate"]({"inference": "parametric"}, {})


def test_classify_names_the_crop_settings_it_does_not_read(caplog):
    """Six settings of the streamed source reach no crop of a Classify run."""
    from spacr.io import CROP_SHAPE_KEYS

    unread = S._CROP_SETTINGS_CLASSIFY_DOES_NOT_READ
    assert not set(unread) & set(CROP_SHAPE_KEYS), "one of them is read now: take it off the list"
    with caplog.at_level(logging.WARNING, logger=S.LOG.name):
        S.deep_spacr_defaults({})
        S.deep_spacr_defaults(dict(unread))
        assert "Classify does not read" not in caplog.text
        S.deep_spacr_defaults({"stream_method": "array", "crop_shape": "object"})
    assert "Classify does not read stream_method='array', crop_shape='object'" in caplog.text


#: What each analysis file of the repository ran with at 1.6.0.2, in today's settings.
REPOSITORY_FILES = {
    "5_saliency_channel_settings": ("activation", {
        "counterfactual_crops": 0, "ig_steps": 50, "ig_baseline": "zero",
        "occlusion_window": 8, "occlusion_stride": 4}),
    "6_Regression_settings": ("regression", {
        "analysis_excluded_wells": None, "filter_value": ["c1", "c2", "c3"],
        "fraction_threshold": None, "intercept": "fitted",
        "fdr_alpha": 0.05, "p_threshold_alpha": 0.05}),
}


@pytest.mark.parametrize("name", sorted(REPOSITORY_FILES))
def test_the_repository_files_run_as_they_ran(name):
    module, ran = REPOSITORY_FILES[name]
    run = dict(cli.resolve_settings(cli.MODULES[module], str(ROOT / "spaCR_settings" / f"{name}.csv")))
    assert {key: run[key] for key in ran} == ran
    assert not (set(S.MERGED_SWITCHES) | set(S.DROPPED_SETTINGS)) & set(run)
    if module == "regression":
        from spacr.well_spec import _threshold_sweep_wells

        assert _threshold_sweep_wells(run) == ["c1", "c2", "c3"]


def test_plaque_carries_no_setting_it_does_not_read(tmp_path, caplog):
    unread = S._UNREAD_PLAQUE_SETTINGS
    plain = S.get_analyze_plaque_settings({})
    assert not set(unread) & set(plain)
    with caplog.at_level(logging.WARNING, logger=S.LOG.name):
        assert S.get_analyze_plaque_settings(dict(unread)) == plain
        assert "Plaque does not read" not in caplog.text, "an old file holds the defaults"
        run = S.get_analyze_plaque_settings(
            _resolve(tmp_path, "analyze_plaques", {**unread, "normalize": False, "flow_threshold": 0.7}))
    assert "Plaque does not read normalize=False, so they are dropped" in caplog.text
    assert not set(unread) & set(run) and run["flow_threshold"] == 0.7

    # What segments a plaque image reads none of them.
    import inspect

    from spacr import plaque

    source = inspect.getsource(plaque.segment_plaque_image)
    assert not [key for key in unread if f'"{key}"' in source or f"'{key}'" in source]
