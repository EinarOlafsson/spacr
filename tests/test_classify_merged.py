"""The merged Classify module, and the two it does NOT replace.

Classify (CV) trains a Torch model on object crops; Classify (ML) fits a
gradient-boosted model on measured features. They answer the same question
and shared six setting names out of 78 and 37, two of which disagreed on
their default.

The merged module is a front end over both: one settings dict, one
``classifier_family`` switch, one call. Both originals stay, deliberately --
a merged screen that replaced them would strand every saved settings CSV and
every notebook importing their entry points.

The load-bearing property is that the merged module REIMPLEMENTS NOTHING. It
calls ``deep_spacr`` or ``generate_ml_scores`` unchanged, so a run through it
and a run through the module it dispatches to are the same run rather than
two implementations that have to be kept in step.
"""
from __future__ import annotations

import pytest

from spacr import classify


# ---------------------------------------------------------------------------
# The family switch
# ---------------------------------------------------------------------------

def test_the_default_family_is_cv():
    """The merged module's own defaults are the CV ones, so a dict with no
    family is most likely a Classify (CV) CSV opened in the merged screen."""
    assert classify.resolve_family({}) == "cv"
    assert classify.resolve_family({"classifier_family": None}) == "cv"
    assert classify.resolve_family({"classifier_family": ""}) == "cv"


@pytest.mark.parametrize("family", classify.CLASSIFIER_FAMILIES)
def test_every_family_resolves_to_itself(family):
    assert classify.resolve_family({"classifier_family": family}) == family
    assert classify.resolve_family(
        {"classifier_family": family.upper()}) == family


def test_an_unknown_family_is_refused_not_guessed():
    """Guessing would train a different kind of model than was asked for and
    report success."""
    with pytest.raises(classify.ClassifierFamilyError, match="not one of"):
        classify.resolve_family({"classifier_family": "torch"})


def test_the_families_do_not_claim_each_others_settings():
    cv = set(classify.FAMILY_SETTINGS["cv"])
    ml = set(classify.FAMILY_SETTINGS["ml"])
    assert cv.isdisjoint(ml), sorted(cv & ml)
    assert "custom_model" not in cv
    assert "custom_model_path" in cv


@pytest.mark.parametrize("family", classify.CLASSIFIER_FAMILIES)
def test_inapplicable_is_exactly_the_other_family(family):
    mine = set(classify.FAMILY_SETTINGS[family])
    theirs = set(classify.inapplicable_settings(family))
    assert mine.isdisjoint(theirs)
    everything = set().union(*classify.FAMILY_SETTINGS.values())
    assert mine | theirs == everything


# ---------------------------------------------------------------------------
# Dispatch -- it must call the real pipelines, not copies of them
# ---------------------------------------------------------------------------

def test_cv_dispatches_to_deep_spacr(monkeypatch):
    seen = {}
    import spacr.deep_spacr as ds
    def _fake(settings):
        seen["settings"] = settings
        return "cv-ran"
    monkeypatch.setattr(ds, "deep_spacr", _fake)
    assert classify.classify({"classifier_family": "cv"}) == "cv-ran"
    assert seen["settings"]["dataset_mode"] == "metadata"


def test_ml_dispatches_to_generate_ml_scores(monkeypatch):
    seen = {}
    import spacr.ml as ml
    def _fake(settings):
        seen["settings"] = settings
        return "ml-ran"
    monkeypatch.setattr(ml, "generate_ml_scores", _fake)
    assert classify.classify({"classifier_family": "ml"}) == "ml-ran"
    assert seen["settings"]["dataset_mode"] == "metadata"


def test_the_ml_pipeline_still_gets_the_names_it_reads(monkeypatch):
    """normalize_settings renames model_type_ml -> model_type for the shared
    vocabulary. generate_ml_scores reads the OLD name, so the merged entry
    point hands it back rather than editing a working pipeline to suit a
    settings panel."""
    seen = {}
    import spacr.ml as ml
    monkeypatch.setattr(ml, "generate_ml_scores",
                        lambda s: seen.setdefault("settings", s))
    classify.classify({
        "classifier_family": "ml", "model_type_ml": "xgboost",
        "test_size": 0.25, "cross_validation": False,
    })
    s = seen["settings"]
    assert s["model_type_ml"] == "xgboost"
    assert s["test_size"] == 0.25
    assert s["cross_validation_enabled"] is False
    assert "cross_validation" not in s
    # ...and the shared names are present too, so either can be read.
    assert s["model_type"] == "xgboost"
    assert s["test_split"] == 0.25


def test_merged_ml_payload_uses_ml_model_not_cv_backbone(monkeypatch):
    """Regression for GitHub #98's exact conflicting model keys."""
    seen = {}
    import spacr.ml as ml
    monkeypatch.setattr(ml, "generate_ml_scores",
                        lambda settings: seen.setdefault("settings", settings))

    classify.classify({
        "classifier_family": "ml",
        "model_type_ml": "xgboost",
        "model_type": "maxvit_t",
    })

    assert seen["settings"]["model_type_ml"] == "xgboost"
    # The inactive CV selection remains intact for a later family switch.
    assert seen["settings"]["model_type"] == "maxvit_t"


def test_legacy_ml_payload_migrates_model_type(monkeypatch):
    """Shared-vocabulary ML files used model_type before the controls split."""
    seen = {}
    import spacr.ml as ml
    monkeypatch.setattr(ml, "generate_ml_scores",
                        lambda settings: seen.setdefault("settings", settings))

    classify.classify({
        "classifier_family": "ml",
        "model_type": "random_forest",
    })

    assert seen["settings"]["model_type_ml"] == "random_forest"


def test_unknown_ml_model_is_rejected_before_pipeline_dispatch(monkeypatch):
    called = False
    import spacr.ml as ml

    def _must_not_run(_settings):
        nonlocal called
        called = True

    monkeypatch.setattr(ml, "generate_ml_scores", _must_not_run)
    with pytest.raises(ValueError, match="Unsupported model_type_ml.*not-a-model"):
        classify.classify({
            "classifier_family": "ml",
            "model_type_ml": "not-a-model",
            "model_type": "maxvit_t",
        })
    assert not called


def test_cv_dispatch_keeps_its_model_when_ml_choice_is_also_present(
        monkeypatch):
    seen = {}
    import spacr.deep_spacr as ds
    monkeypatch.setattr(ds, "deep_spacr",
                        lambda settings: seen.setdefault("settings", settings))

    classify.classify({
        "classifier_family": "cv",
        "model_type_ml": "xgboost",
        "model_type": "maxvit_t",
    })

    assert seen["settings"]["model_type"] == "maxvit_t"


def test_the_training_basis_survives_dispatch(monkeypatch):
    seen = {}
    import spacr.deep_spacr as ds
    monkeypatch.setattr(ds, "deep_spacr", lambda s: seen.setdefault("s", s))
    classify.classify({"annotation_column": "test"})
    # The implicit old rule still resolves, through the merged entry point.
    assert seen["s"]["dataset_mode"] == "annotation"


# ---------------------------------------------------------------------------
# Registration -- five seams, each a place a module ends up unreachable
# ---------------------------------------------------------------------------

def test_the_merged_module_is_registered_everywhere_it_has_to_be():
    """Four features have spent weeks built, tested and unreachable because
    one of these was missed."""
    from spacr.qt.app import APPS
    from spacr.qt import iconset
    from spacr.qt.screens import app_screen

    keys = {row[0] for row in APPS}
    assert "classify_merged" in keys, "the merged module must be registered"
    # ONE Classify screen. The two originals were kept beside the merged one
    # while a saved settings CSV still needed a screen of its own; they are
    # gone from the registry now, because three entries for one job is three
    # places to look and two of them are the same run with half the choices.
    # The ENTRY POINTS are untouched -- `classify.classify` dispatches to
    # `deep_spacr` and `generate_ml_scores` by `classifier_family` -- and
    # that is asserted by the dispatch tests above, not by a registry row.
    assert not ({"classify", "ml_analyze"} & keys), (
        "an old Classify key is back in the registry; there is one screen")

    row = next(r for r in APPS if r[0] == "classify_merged")
    assert row[1] == "Classify"
    assert row[3], "no Home section, so it falls into the fallback band"
    glyph = iconset._NAME_TO_GLYPH.get("classify_merged")
    assert glyph, "no icon"
    # Not the same glyph as another module: two identical icons in the
    # sidebar is a worse affordance than a missing one.
    others = [k for k, v in iconset._NAME_TO_GLYPH.items()
              if v == glyph and k != "classify_merged"]
    assert not others, f"icon collides with {others}"
    assert app_screen.APP_TITLES.get("classify_merged") == "Classify"
    assert app_screen.APP_INTROS.get("classify_merged")


def test_an_old_ml_settings_file_keeps_the_wells_it_named(qtbot):
    """The control-well trio has no widget on the merged screen, so loading
    an old Classify (ML) settings file used to drop all three.

    ``location_column``/``positive_control``/``negative_control`` said which
    wells the two classes are. The merged module says it once, in the Classes
    editor -- and with nothing translating the old keys on the way in, the
    editor stayed EMPTY and the run fell back to the module's own default
    wells (columnID c1/c2) instead of the ones the file named. Silently, and
    reporting success: exactly the INVARIANTS 6 trap, with the wrong labels.
    """
    from spacr.io import _class_column
    from spacr.qt.screens.app_screen import AppScreen
    from spacr.settings import (set_default_analyze_screen,
                                set_generate_training_dataset_defaults)

    old = set_default_analyze_screen(settings={})
    old.update({"src": "/data/exp", "dataset_mode": "metadata",
                "location_column": "rowID",
                "positive_control_id": "r5", "negative_control_id": "r6"})

    screen = AppScreen("classify_merged")
    qtbot.addWidget(screen)
    screen.apply_settings_dict(dict(old))

    loaded = screen._settings_model.collect()
    assert loaded["classes"] == {
        "negative control": {"column": "rowID", "value": "r6"},
        "positive control": {"column": "rowID", "value": "r5"},
    }, loaded["classes"]

    # ...and the run that settings dict describes selects the same wells the
    # old module selected, rather than the defaults.
    run = set_generate_training_dataset_defaults(dict(loaded))
    assert _class_column(run) == "rowID"
    assert sorted(v for pair in run["class_metadata"] for v in pair) == \
        ["r5", "r6"]


def test_a_saved_run_under_an_old_classify_key_still_finds_a_screen():
    """Dropping the two tiles must not orphan a settings CSV saved under
    either old key: navigating to a key with no tile builds a page with no
    sidebar row and no way back to it."""
    from spacr.qt import chaining

    assert chaining.screen_for_module("classify") == "classify_merged"
    assert chaining.screen_for_module("ml_analyze") == "classify_merged"
    assert chaining.screen_for_module("classify_merged") == "classify_merged"


def test_the_merged_defaults_are_the_union_of_both():
    from spacr.settings import (
        deep_spacr_defaults, set_default_analyze_screen, set_default_classify,
    )

    merged = set_default_classify(settings={})
    cv = set(deep_spacr_defaults(settings={}))
    ml = set(set_default_analyze_screen(settings={}))

    # The union MINUS the three settings the Classes dict replaced. A control
    # well is a class defined by a metadata column, which is exactly a row of
    # that dict; keeping location_column and the two control values alongside
    # it would be one thing said twice, with nothing to say which won.
    replaced_by_classes = {"location_column", "positive_control_id",
                           "negative_control_id"}
    assert cv - replaced_by_classes <= set(merged), sorted(cv - set(merged))
    assert ml - replaced_by_classes <= set(merged), sorted(ml - set(merged))
    assert not (replaced_by_classes & set(merged)), (
        "the merged module still offers a setting the Classes dict replaced")
    assert merged["classifier_family"] == "cv"


def test_the_retired_keys_are_gone_from_every_classify_module():
    """Dead controls do not survive in either classifier settings family."""
    from spacr.settings import (
        deep_spacr_defaults, set_default_analyze_screen, set_default_classify,
    )

    for factory in (deep_spacr_defaults, set_default_analyze_screen,
                    set_default_classify):
        keys = set(factory(settings={}))
        assert "annotated_classes" not in keys, factory.__name__
        assert "custom_measurement" not in keys, factory.__name__
        assert "custom_model" not in keys, factory.__name__


def test_the_retired_custom_model_boolean_is_removed_from_legacy_inputs():
    from spacr.settings import (
        deep_spacr_defaults,
        get_train_test_model_settings,
        set_default_classify,
        set_default_train_test_model,
    )

    for factory in (deep_spacr_defaults, get_train_test_model_settings,
                    set_default_classify, set_default_train_test_model):
        resolved = factory({"custom_model": False})
        assert "custom_model" not in resolved, factory.__name__
        assert "custom_model_path" in resolved, factory.__name__


# ---------------------------------------------------------------------------
# The panel has to say WHICH job you are doing
# ---------------------------------------------------------------------------

def _sections(app_key):
    from PySide6.QtWidgets import QWidget

    from spacr.qt.screens.settings_model import SettingsWidgets

    host = QWidget()
    widgets = SettingsWidgets(app_key, parent=host)
    return [name for name, _rows in widgets.build_sections()], host


def test_the_merged_panel_names_the_two_families(qtbot):
    """Greying tells the user a control is inactive. It does not tell them
    what they are DOING, and that is what the merged module has to make
    obvious -- otherwise merging two modules just moves "which one do I
    use?" inside one screen."""
    names, host = _sections("classify_merged")
    qtbot.addWidget(host)

    assert any(n.startswith("Computer Vision") for n in names), names
    assert any(n.startswith("Machine Learning") for n in names), names


def test_the_family_switch_comes_first(qtbot):
    """It is the top-level choice, not one setting among ninety."""
    names, host = _sections("classify_merged")
    qtbot.addWidget(host)
    assert names[0] == "Classifier", names[:3]


def test_the_shared_groups_are_not_prefixed(qtbot):
    """"Labels & Classes" applies to both families. Prefixing it would imply
    it belonged to one, which is the opposite of the point."""
    names, host = _sections("classify_merged")
    qtbot.addWidget(host)
    for shared in ("Plate Sources & Workflow", "Labels & Classes"):
        assert shared in names, names


def test_nothing_is_prefixed_twice(qtbot):
    """"Machine Learning — ML Classifier & Validation" reads as a stutter."""
    names, host = _sections("classify_merged")
    qtbot.addWidget(host)
    for name in names:
        assert "— ML " not in name, name
        assert name.count("—") <= 1, name


def test_the_merged_panel_still_has_no_leftovers(qtbot):
    """Reordering the groups must not drop a key into "Additional Settings",
    the bucket these layouts exist to keep empty."""
    names, host = _sections("classify_merged")
    qtbot.addWidget(host)
    assert "Additional Settings" not in names, names


def test_the_cv_panel_still_has_no_leftovers(qtbot):
    """Canonical crop-source controls are categorized in Classify (CV)."""
    names, host = _sections("classify")
    qtbot.addWidget(host)
    assert "Additional Settings" not in names, names


@pytest.mark.parametrize("app_key", ["classify", "ml_analyze"])
def test_the_original_modules_keep_their_headings(qtbot, app_key):
    """Each is one family, so a prefix there is noise."""
    names, host = _sections(app_key)
    qtbot.addWidget(host)
    assert not any(n.startswith(("Computer Vision", "Machine Learning"))
                   for n in names), names
