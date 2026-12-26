"""Four settings that gave another result than they named, without a message (train 1669)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from tests.test_coverage_fill_cellpose_gpu_funcs import (  # noqa: F401
    _make_img_dir, _mock_cellpose, _settings)

MODE_FILE = "Key,Value\nanalysis_mode,regression\n"
CHOOSES = "analysis_mode='regression' is set without inference"


def _evaluated(tmp_path, **over):
    from spacr import ml
    from tests.test_cov_ml_ml_scores import N_OBJ, _make_src, _ml_settings

    src = _make_src(tmp_path, "plate", np.random.default_rng(0),
                    annotation=[float(i % 2) for i in range(N_OBJ)])
    settings = _ml_settings(src, annotation_column="test", positive_control=None,
                            negative_control=None, ml_eval_report=True,
                            ml_eval_split="random", ml_eval_random_folds=2,
                            ml_eval_shuffle_repeats=1, **over)
    ml.generate_ml_scores(settings)
    table = pd.read_csv(next((tmp_path / "plate").glob("*/ml_eval/metrics.csv")))
    return table[table["fold"] == "pooled"]


def test_the_held_out_report_scores_the_trained_model(tmp_path):
    pooled = _evaluated(tmp_path, model_type_ml="logistic_regression")
    names = pooled.loc[pooled["role"] == "model", "model"].tolist()
    assert names == ["logistic_regression (trained model), random",
                     "hist_gbm (ml_model_type, not the trained model), random"]
    controls = pooled.loc[pooled["role"] == "control", "model"].tolist()
    assert [name.rpartition(", ")[2] for name in controls[1:]] == ["logistic_regression", "hist_gbm"]


def test_one_model_is_scored_when_both_settings_name_it(tmp_path):
    pooled = _evaluated(tmp_path, model_type_ml="random_forest", ml_model_type="random_forest")
    assert pooled.loc[pooled["role"] == "model", "model"].tolist() == [
        "random_forest (trained model), random"]


@pytest.mark.parametrize("model_type", ["logistic_regression", "shrinkage_lda", "xgboost", "svm",
                                        "random_forest"])
def test_the_scored_copy_has_the_parameters_of_the_trained_model(model_type):
    from spacr import ml
    from spacr.hyperparam import build_sklearn_model

    rng = np.random.default_rng(1)
    label = np.repeat([1, 2, 4], 20)
    df = pd.DataFrame({"f": label + rng.normal(0, 0.2, 60), "g": rng.normal(size=60), "label": label})
    trained = build_sklearn_model(model_type, {"n_estimators": 7}, n_jobs=1)
    copy = ml._RefitTrained(trained)
    assert type(copy._model) is type(trained)
    table = ml.evaluate_classifier(df, ["f", "g"], {
        "ml_eval_split": "random", "ml_eval_controls": "", "model_type_ml": model_type,
        "n_estimators": 5, "_trained_model": trained})
    assert table.loc[0, "accuracy"] > 0.8


def test_a_training_fold_with_one_class_predicts_that_class():
    from sklearn.linear_model import LogisticRegression

    from spacr.ml import _RefitTrained

    rows = np.zeros((3, 1))
    fitted = _RefitTrained(LogisticRegression()).fit(rows, np.array([2, 2, 2]))
    assert fitted.predict(rows).tolist() == [2, 2, 2]
    assert fitted.predict_proba(rows).tolist() == [[1.0]] * 3


def test_classify_says_which_test_fraction_it_uses(monkeypatch, capsys):
    from spacr import ml
    from spacr.classify import classify
    from spacr.settings import set_default_classify, tooltips

    seen = {}
    monkeypatch.setattr(ml, "generate_ml_scores", seen.update)
    classify(set_default_classify({"classifier_family": "ml", "test_size": 0.3,
                                   "cross_validation": True}))
    assert seen["test_size"] == 0.1
    assert seen["cross_validation_enabled"] is True
    assert "test_split=0.1" in (out := capsys.readouterr().out) and "test_size=0.3" in out
    assert "test_split (0.1 unless changed)" in tooltips["test_size"]


def test_a_call_naming_only_the_regression_runs_it(caplog):
    from spacr.settings import get_perform_regression_default_settings as defaults

    with caplog.at_level(logging.WARNING):
        resolved = defaults({"analysis_mode": "regression"})
        again = defaults(dict(resolved))
    assert (resolved["inference"], resolved["analysis_mode"]) == ("parametric", "regression")
    assert again["analysis_mode"] == "regression"
    assert caplog.text.count(CHOOSES) == 1 and "before 1.6.0.2" in caplog.text


def test_files_that_name_both_keys_or_none_keep_their_test(caplog):
    from spacr.settings import get_perform_regression_default_settings as defaults

    with caplog.at_level(logging.WARNING):
        for given in ({}, {"analysis_mode": "regression", "inference": "nonparametric"},
                      {"analysis_mode": "guide_permutation"}):
            assert defaults(dict(given))["analysis_mode"] == "guide_permutation"
    assert CHOOSES not in caplog.text


@pytest.mark.parametrize("text, overrides, expected", [
    (MODE_FILE, [], "regression"),
    (MODE_FILE + "inference,nonparametric\n", [], "guide_permutation"),
    (MODE_FILE + "inference,nonparametric\n", ["analysis_mode=regression"], "regression"),
    (MODE_FILE, ["analysis_mode=guide_permutation"], "guide_permutation"),
    (MODE_FILE, ["inference=nonparametric"], "guide_permutation"),
    ("Key,Value\nfdr_alpha,0.05\n", [], "guide_permutation"),
])
def test_the_command_line_runs_the_named_mode(tmp_path, text, overrides, expected):
    from spacr.cli import resolve_module, resolve_settings
    from spacr.settings import get_perform_regression_default_settings as defaults

    path = tmp_path / "regression.csv"
    path.write_text(text)
    resolved = resolve_settings(resolve_module("regression"), str(path), overrides)
    assert defaults(resolved)["analysis_mode"] == expected


def test_an_imported_file_shows_the_named_mode_in_the_form():
    from types import SimpleNamespace

    from spacr.qt.screens.app_screen import AppScreen

    def screen(keys):
        return SimpleNamespace(_settings_model=SimpleNamespace(collect=lambda: keys))

    form = screen({"inference": "nonparametric", "analysis_mode": "regression"})
    assert AppScreen._in_its_own_era(form, {"analysis_mode": "regression"})["inference"] == "parametric"
    assert "inference" not in AppScreen._in_its_own_era(screen({}), {"analysis_mode": "regression"})


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("resize", [True, False])
def test_masks_have_the_size_of_the_image(tmp_path, _mock_cellpose, normalize, resize):  # noqa: F811
    from tifffile import imread

    import spacr.spacr_cellpose as SC

    src = _make_img_dir(tmp_path / "images", n=2, size=24)
    SC.identify_masks_finetune(_settings(src, normalize=normalize, resize=resize, save=True,
                                         target_height=16, target_width=12))
    masks = [path for path in src.rglob("*.tif") if path.parent != src]
    assert len(masks) == 2 and {imread(path).shape for path in masks} == {(24, 24)}


def test_the_model_comparison_writes_masks_of_the_image_size(tmp_path, _mock_cellpose):  # noqa: F811
    from tifffile import imread

    import spacr.spacr_cellpose as SC

    src = _make_img_dir(tmp_path / "images", n=1, size=24)
    SC.check_cellpose_models(_settings(src, save=True, target_height=16, target_width=12))
    assert imread(src / "cpsam" / "img_0.tif").shape == (24, 24)
