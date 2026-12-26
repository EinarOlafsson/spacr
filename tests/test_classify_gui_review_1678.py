"""Findings of the review of Classify, the settings reader and paired tests for 1.6.0.2."""
from __future__ import annotations

import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg", force=True)

from tests.test_cov_ml_ml_scores import (COLS, N_OBJ, _grid, _make_src,  # noqa: E402
                                         _ml_settings)


@pytest.mark.parametrize("force", [None, "Kruskal-Wallis"])
def test_three_groups_marked_paired_keep_every_value(force):
    """20, 20 and 5 values are not cut to the five rows every group has."""
    from spacr.figures.stats import compare

    rng = np.random.default_rng(0)
    groups = {"a": rng.normal(0, 1, 20), "b": rng.normal(1.5, 1, 20),
              "c": np.r_[rng.normal(0, 1, 5), np.full(15, np.nan)]}
    paired = compare(groups, paired=True, force=force)
    plain = compare(groups, force=force)
    assert paired.n == plain.n == [20, 20, 5]
    assert paired.p_value == plain.p_value and paired.test == plain.test
    assert "not paired" in paired.reason and "not paired" not in plain.reason


@pytest.mark.parametrize("key, text, value", [
    ("holdout_plate", "None", None), ("holdout_plate", "NA", None),
    ("holdout_plate", "nan", None), ("holdout_plate", "plate1", "plate1"),
    ("annotation_column", "None", None), ("annotation_column", "N/A", None),
    ("nuclei_limit", "None", None), ("min_cells_per_well", "NA", None),
    ("custom_regex", "null", None), ("a_setting_of_no_module", "None", None),
    ("class_balance", "none", "none"), ("class_balance", "None", "none"),
    ("z_projection", "None", None), ("positive_control_id", "NAA10", "NAA10"),
    ("ome_zarr_ngff_version", "0.6", "0.6"), ("hit_guide_agreement", "-inf", float("-inf")),
])
def test_none_in_a_settings_csv_means_not_set(tmp_path, key, text, value):
    """``None`` and ``NA`` clear a setting on every route, unless the setting lists the word."""
    from spacr.cli import load_settings_file
    from spacr.utils import load_settings

    path = tmp_path / "settings.csv"
    path.write_text(f"Key,Value\n{key},{text}\n", encoding="utf-8")
    assert load_settings(str(path), setting_key="Key", setting_value="Value") == {key: value}
    assert load_settings_file(str(path)) == {key: value}


@pytest.fixture
def same_plate(tmp_path):
    """Two folders that both hold ``plate1``; the bright column of the second is c1, not c2."""
    rng = np.random.default_rng(4)
    columns = [cell[2] for cell in _grid("plate1")]
    first = _make_src(tmp_path, "one", rng, annotation=[
        {"c1": 1.0, "c2": 2.0}.get(c) for c in columns])
    second = _make_src(tmp_path, "two", rng, annotation=[
        {"c1": 2.0, "c2": 1.0}.get(c) for c in columns])
    with sqlite3.connect(os.path.join(second, "measurements", "measurements.db")) as db:
        for table in ("cell", "cytoplasm", "nucleus", "pathogen"):
            for (name,) in db.execute(
                    "SELECT name FROM pragma_table_info(?) WHERE name LIKE '%channel_1_mean%' "
                    "OR name LIKE '%channel_1_percentile%'", (table,)).fetchall():
                db.execute(f'UPDATE {table} SET "{name}" = 2900 - "{name}"')
    return [first, second]


def _scores(src):
    """The class and score written back to one project, by ``prcfo``."""
    from spacr import store
    from spacr.io import _read_db

    folder = os.path.join(src, "measurements")
    if os.path.isfile(os.path.join(folder, store.CATALOG)):
        with store.open(folder) as held:
            frame = held.query(table="png_list_labeled")
    else:
        frame = _read_db(os.path.join(folder, "measurements.db"), ["png_list"])[0]
    return frame.set_index("prcfo").sort_index()


@pytest.mark.parametrize("store", [False, True], ids=["sqlite", "store"])
@pytest.mark.parametrize("basis", ["metadata", "annotation"])
def test_scores_of_two_plates_of_one_name_reach_their_own_project(same_plate, basis, store):
    """Each project gets the scores of its own cells, under its own object names."""
    from spacr.measurement_store import retire_legacy_database
    from spacr.ml import generate_ml_scores

    if store:
        for src in same_plate:
            retire_legacy_database(os.path.join(src, "measurements", "measurements.db"))
    given = dict(positive_control_id="c2", negative_control_id="c1")
    if basis == "annotation":
        given = dict(dataset_mode="annotation", annotation_column="test",
                     positive_control_id="2", negative_control_id="1")
    output, _heatmap = generate_ml_scores(_ml_settings(same_plate, n_estimators=25, **given))
    scored = output[0]
    names = scored["prcfo"] if "prcfo" in scored.columns else scored.index.to_series()
    assert len(scored) == 2 * N_OBJ and names.is_unique
    assert set(scored["plateID"]) == {"plate1", "plate1-2"}

    by_name = scored.set_index(names.astype(str).to_numpy())
    for src, plate in zip(same_plate, ("plate1", "plate1-2")):
        written = _scores(src)
        own = by_name[by_name["plateID"] == plate]
        own.index = own.index.str.replace(f"{plate}_", "plate1_", n=1, regex=False)
        assert len(written) == N_OBJ
        assert written["predictions"].astype(int).tolist() == (
            own["predictions"].reindex(written.index).astype(int).tolist())
        assert written["ml_pred"].astype(float).tolist() == pytest.approx(
            own["prediction_probability_class_1"].reindex(written.index).tolist())
    assert not np.array_equal(_scores(same_plate[0])["ml_pred"].astype(float),
                              _scores(same_plate[1])["ml_pred"].astype(float))
    if basis == "annotation":
        for src, bright in zip(same_plate, ("c2", "c1")):
            written = _scores(src)
            column = written.index.str.split("_").str[2]
            assert written.loc[column == bright, "predictions"].astype(int).mean() > 0.8
            dark = ({"c1", "c2"} - {bright}).pop()
            assert written.loc[column == dark, "predictions"].astype(int).mean() < 0.2


def test_the_projects_keep_their_plate_names_when_plates_are_renamed(same_plate):
    """The rename is for the run only: no stored key changes."""
    from spacr.ml import generate_ml_scores

    before = [_scores(src).index.tolist() for src in same_plate]
    generate_ml_scores(_ml_settings(same_plate, positive_control_id="c2",
                                    negative_control_id="c1"))
    assert [_scores(src).index.tolist() for src in same_plate] == before
    assert set(COLS) == {name.split("_")[2] for name in before[0]}


@pytest.mark.parametrize("representation, key", [("plate", "plateID"), ("well", "prc")])
def test_a_paired_test_without_a_shared_plate_or_well_is_refused(representation, key):
    """Row position is no pairing: the P value would change with the names of the plates."""
    from spacr.plot import spacrGraph

    rng = np.random.default_rng(2)
    frame = pd.DataFrame({
        "g": np.repeat(["a", "b"], 8), "v": np.r_[rng.normal(0, 1, 8), rng.normal(3, 1, 8)],
        "plateID": [f"p{i}" for i in range(16)]})
    frame["prc"] = frame["plateID"] + "_r1_c1"
    graph = spacrGraph(frame, "g", "v", representation=representation, paired=True)
    graph.create_plot()
    row = graph.results_df[graph.results_df["Comparison"].str.endswith(" (v)")].iloc[0]
    assert row["Test Name"] == "not testable" and np.isnan(row["p-value"])
    assert key in row["Why This Test"] and "both groups" in row["Why This Test"]


@pytest.mark.parametrize("regression_type", ["lasso", "elasticnet", "group_lasso"])
def test_only_guides_and_genes_are_hits_of_a_penalised_fit(monkeypatch, regression_type):
    """Plate, screen and intercept terms are covariates, whatever their selection frequency."""
    from spacr import ml as ML

    features = ["Intercept", "plateID[T.plate2]", "screenID[T.s2]", "rowID[T.r2]",
                "columnID[T.c3]", "fraction:grna[239740_1]", "fraction:grna[233460_2]"]
    table = pd.DataFrame({"feature": features, "coefficient": np.linspace(1, 2, 7)})
    chosen = pd.DataFrame({"feature": features, "selection_frequency": 1.0})
    monkeypatch.setattr(ML, "prepare_formula", lambda *a, **k: "y ~ x")
    monkeypatch.setattr(ML, "check_and_clean_data", lambda frame, name: frame)
    settings = {"nontargeting_control_grnas": None, "l1_ratio": 0.5}
    coefficients, hits, _cut, _rule = ML._call_level_hits(
        table, "grna", settings, regression_type, pd.DataFrame({"y": [0.0], "plateID": ["p"]}),
        "y", bootstrap=lambda **kwargs: chosen)
    assert hits["feature"].tolist() == ["fraction:grna[233460_2]", "fraction:grna[239740_1]"]
    assert coefficients["feature"].tolist() == features
