"""Item 1248: plots and tests keep the groups, pairs and families they name."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest


def _three_groups(seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "g": np.repeat(list("abc"), 8),
        "v": np.r_[rng.normal(0, 1, 16), rng.normal(9, 1, 8)]})


def test_the_omnibus_p_value_is_not_drawn_as_a_pair():
    from spacr.plot import spacrGraph

    graph = spacrGraph(_three_groups(), "g", "v")
    graph.create_plot()
    pairs = [pair[:2] for pair in graph._comparison_pairs()]
    assert sorted(pairs) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_an_order_naming_some_groups_tests_those_groups():
    from spacr.plot import create_grouped_plot, spacrGraph

    frame = _three_groups()
    graph = spacrGraph(frame, "g", "v", order=["a", "c"])
    graph.create_plot()
    assert "not testable" not in set(graph.results_df["Test Name"])
    assert not graph.results_df["Comparison"].str.contains("nan").any()
    _figure, results = create_grouped_plot(frame.copy(), "g", "v",
                                           order=["a", "c"])
    assert not results["Comparison"].str.contains("nan").any()


def test_an_order_naming_no_group_draws_an_empty_labelled_axis():
    from spacr.plot import spacrGraph

    graph = spacrGraph(_three_groups(), "g", "v", order=["other"],
                       graph_type="bar")
    graph.create_plot()
    axis = graph.fig.axes[0]
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["other"]


def test_a_bar_keeps_its_own_error_bar_when_a_group_is_empty():
    from spacr.plot import spacrGraph

    frame = _three_groups()
    frame = frame[frame["g"] != "a"]
    graph = spacrGraph(frame, "g", "v", order=["a", "b", "c"],
                       graph_type="bar")
    graph.create_plot()
    drawn = {}
    for container in graph.fig.axes[0].containers:
        for bars in getattr(container, "lines", (0, 0, ()))[2]:
            for segment in bars.get_segments():
                if len(segment) == 2 and np.isfinite(segment).all():
                    drawn[round(segment[0][0])] = np.ptp(segment[:, 1]) / 2
    expected = frame.groupby("g")["v"].std()
    assert set(drawn) == {1, 2}
    assert drawn[1] == pytest.approx(expected["b"])
    assert drawn[2] == pytest.approx(expected["c"])


def test_paired_plates_are_matched_by_plate():
    from scipy.stats import ttest_rel, wilcoxon

    from spacr.plot import spacrGraph

    rng = np.random.default_rng(3)
    base = rng.normal(0, 10, 12)
    plates = [f"p{index:02d}" for index in range(12)]
    left = pd.DataFrame({"plateID": plates, "g": "a", "v": base})
    right = pd.DataFrame({"plateID": plates, "g": "b",
                          "v": base + 1 + rng.normal(0, .1, 12)})
    graph = spacrGraph(pd.concat([left.iloc[1:], right.iloc[:-1]]), "g", "v",
                       representation="plate", paired=True)
    graph.create_plot()
    row = graph.results_df[
        graph.results_df["Comparison"].str.endswith(" (v)")]
    a, b = left["v"].to_numpy()[1:-1], right["v"].to_numpy()[1:-1]
    assert min(abs(row["p-value"].iloc[0] - ttest_rel(a, b).pvalue),
               abs(row["p-value"].iloc[0] - wilcoxon(a, b).pvalue)) < 1e-9


def test_hiding_an_outlier_hides_only_that_row():
    from spacr.plot import spacrGraph

    frame = pd.DataFrame({"g": "a", "v": np.linspace(0, 1, 20)})
    frame = pd.concat([frame, frame])
    frame.iloc[0, 1] = 500.0
    graph = spacrGraph(frame, "g", "v", remove_outliers=True)
    assert len(graph.remove_outliers_from_plot()) == len(frame) - 1


def test_one_missing_value_does_not_blank_the_tukey_rows():
    from spacr.plot import create_grouped_plot
    from spacr.sp_stats import perform_posthoc_tests

    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"g": np.repeat(list("abc"), 20),
                          "v": rng.normal(0, 1, 60)})
    frame.loc[3, "v"] = np.nan
    rows = perform_posthoc_tests(frame, "g", "v", True)
    assert np.isfinite([row["Adjusted p-value"] for row in rows]).all()
    _figure, results = create_grouped_plot(frame.copy(), "g", "v")
    tukey = results[results["Test Name"] == "Tukey HSD Post-hoc"]
    assert len(tukey) == 3 and np.isfinite(tukey["p-value"].astype(float)).all()


def test_rows_without_a_group_are_not_a_group():
    from spacr.figures.stats import _auto_statistics

    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"g": ["a"] * 20 + ["b"] * 20 + [np.nan] * 20,
                          "v": rng.normal(0, 1, 60),
                          "k": rng.choice(["x", "y"], 60)})
    for column in ("v", "k"):
        table = _auto_statistics(frame, "g", column)
        assert not table["groups"].str.contains("nan").any()


def test_missing_values_do_not_shift_the_pairs():
    from scipy.stats import ttest_rel, wilcoxon

    from spacr.figures.stats import _auto_statistics, compare

    rng = np.random.default_rng(5)
    a = rng.normal(0, 10, 14)
    b = a + 1 + rng.normal(0, .1, 14)
    a[0], b[-1] = np.nan, np.nan
    expected = (ttest_rel(a[1:-1], b[1:-1]).pvalue,
                wilcoxon(a[1:-1], b[1:-1]).pvalue)
    result = compare({"a": a, "b": b}, paired=True)
    assert min(abs(result.p_value - value) for value in expected) < 1e-9
    assert list(result.n) == [12, 12]
    frame = pd.DataFrame({"g": ["a"] * 14 + ["b"] * 14, "v": np.r_[a, b]})
    row = _auto_statistics(frame, "g", "v", paired=True).iloc[-1]
    assert min(abs(row["p_value"] - value) for value in expected) < 1e-9


def test_tied_scores_do_not_rank_genes_by_file_order():
    from spacr.rra import rank_aggregate

    genes = np.repeat([f"g{index}" for index in range(10)], 4)
    table = rank_aggregate(np.zeros(40), genes, n_permutations=500)
    assert (table[["p_neg", "p_pos"]] == 1.0).all().all()


def test_objects_without_a_condition_do_not_enter_the_clustered_model():
    from spacr.plot import proportion_mixed_model

    rng = np.random.default_rng(2)
    group = np.repeat(["a", "b"], 500)
    frame = pd.DataFrame({
        "g": group, "prc": np.repeat([f"w{i}" for i in range(20)], 50),
        "bin": np.where(rng.random(1000) < np.where(group == "a", .3, .5),
                        "s", "l")})
    extra = pd.DataFrame({"g": [None] * 300,
                          "prc": np.repeat(["z1", "z2", "z3"], 100),
                          "bin": "s"})
    clean = proportion_mixed_model(frame, "g", "bin", "prc")
    mixed = proportion_mixed_model(pd.concat([frame, extra]), "g", "bin",
                                   "prc")
    pd.testing.assert_frame_equal(clean, mixed)


def test_a_raw_p_value_cut_does_not_call_the_intercept():
    from spacr.ml import _call_level_hits

    table = pd.DataFrame({
        "feature": ["Intercept", "fraction:grna[1_1]", "fraction:grna[2_1]"],
        "coefficient": [5.0, .1, 2.0], "p_value": [1e-30, .5, 1e-3]})
    settings = {"nontargeting_control_grnas": None, "fdr_alpha": .05,
                "p_threshold_kind": "raw"}
    hits = _call_level_hits(table, "grna", settings, "ols", None, "y")[1]
    assert hits["feature"].tolist() == ["fraction:grna[2_1]"]


def _screen():
    rng = np.random.default_rng(2)
    rows = []
    for plate in ("p1", "p2"):
        for well in range(24):
            row, column = f"r{well % 4 + 1}", f"c{well // 4 + 1}"
            response = rng.normal()
            for guide in rng.choice(8, 3, replace=False):
                rows.append({"prc": f"{plate}_{row}_{column}",
                             "plateID": plate, "batch": plate + "x",
                             "rowID": row, "columnID": column,
                             "grna": f"{guide // 2}_{guide % 2}",
                             "gene": str(guide // 2),
                             "fraction": rng.random(), "y": response})
    frame = pd.DataFrame(rows)
    effect = frame[frame["gene"] == "1"].groupby("prc")["fraction"].sum()
    frame["y"] += frame["prc"].map(effect).fillna(0) * 8
    return frame


def _permute(tmp_path, **settings):
    from spacr.ml import _run_guide_permutation_analysis

    return _run_guide_permutation_analysis(_screen(), "y", tmp_path, {
        "guide_min_wells": [1], "guide_permutations": 300,
        "guide_permutation_plot": False, "agg_type": "mean",
        "threshold_method": "none", **settings})


@pytest.mark.parametrize("column", ["batch", "absent"])
def test_the_gene_pass_uses_the_nuisance_columns_of_the_guide_pass(
        tmp_path, column):
    output = _permute(tmp_path, level="both", guide_nuisance_columns=[column])
    assert output["gene_results"] is not None
    assert len(output["gene_results"]) == 4


def test_a_histogram_counts_every_row_once():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from spacr.qt.widgets.graph_builder import GraphCanvas
    from spacr.qt.widgets.graph_spec import HISTOGRAM, GraphSpec

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(0)
    for levels in ([f"k{i:02d}" for i in range(12)], ["a", "b", None]):
        frame = pd.DataFrame({"v": rng.normal(size=len(levels) * 10),
                              "k": levels * 10})
        canvas = GraphCanvas()
        canvas.set_frame(frame)
        canvas.set_spec(GraphSpec(x="v", colour="k", kind=HISTOGRAM),
                        immediate=True)
        heights = sum(patch.get_height()
                      for patch in canvas.axes_at().patches)
        assert heights == len(frame)
        canvas.deleteLater()
    app.processEvents()


def test_a_gene_level_permutation_calls_genes(tmp_path):
    output = _permute(tmp_path, level="gene")
    called = output["significant"]["feature"].tolist()
    assert "gene_fraction:gene[1]" in called
    assert all(name.startswith("gene_fraction:gene[") for name in called)


def test_a_paired_interval_is_the_interval_of_the_differences():
    from scipy.stats import ttest_rel

    from spacr.figures.stats import compare

    rng = np.random.default_rng(6)
    a = rng.normal(0, 10, 30)
    b = a + 1 + rng.normal(0, .1, 30)
    result = compare({"a": a, "b": b}, paired=True)
    interval = ttest_rel(a, b).confidence_interval()
    assert result.ci == pytest.approx((interval.low, interval.high))
    assert "difference in means 95% CI [" in result.sentence()


def test_the_figure_dialog_corrects_across_the_pairs_it_shows(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QComboBox

    from spacr.figures.stats import compare, table
    from spacr.qt.widgets import figure_settings

    app = QApplication.instance() or QApplication([])
    rng = np.random.default_rng(7)
    groups = {name: rng.normal(shift, 1, 12)
              for name, shift in (("a", 0), ("b", 1), ("c", 2))}

    class Dialog:
        _figure = type("Figure", (), {"_spacr_groups": groups})()

    owner = next(cls for cls in vars(figure_settings).values()
                 if isinstance(cls, type) and hasattr(cls, "_statistics_tab"))
    dialog = Dialog()
    page = owner._statistics_tab(dialog)
    picker = next(box for box in page.findChildren(QComboBox)
                  if box.findData("holm") >= 0)
    picker.setCurrentIndex(picker.findData("holm"))
    results = [compare({x: groups[x], y: groups[y]}, unit="coefficient")
               for x, y in (("a", "b"), ("a", "c"), ("b", "c"))]
    table(results, correction="holm")
    shown = dialog._stats_verdict.text()
    for result in results:
        assert f"adjusted p = {result.p_adjusted:.3g} (holm)" in shown
    page.deleteLater()
    app.processEvents()


@pytest.mark.parametrize("chosen", ["b", ["b"]])
def test_keep_groups_takes_a_name_or_a_list(tmp_path, chosen):
    from spacr.plot import plot_data_from_csv
    from spacr.settings import get_plot_data_from_csv_default_settings

    path = tmp_path / "wells.csv"
    frame = _three_groups()
    frame["plateID"], frame["prc"] = "plate1", "plate1_r1_c1"
    frame.to_csv(path, index=False)
    _figure, results = plot_data_from_csv(
        get_plot_data_from_csv_default_settings({
            "src": str(path), "data_column": "v", "grouping_column": "g",
            "graph_name": "kept", "keep_groups": chosen,
            "representation": "object", "graph_type": "bar"}))
    assert not results["Comparison"].str.contains("for a|for c").any()


def _plate_database(folder, plates=("plate1",), field="f1"):
    import sqlite3

    cells = pd.DataFrame([
        {"plateID": plate, "rowID": "r1", "columnID": f"c{column}",
         "fieldID": field, "object_label": label,
         "prcf": f"{plate}_r1_c{column}_{field}",
         "prc": f"{plate}_r1_c{column}", "cell_area": 100.0 * column + label}
        for plate in plates for column in (1, 2, 3, 4)
        for label in range(1, 5)])
    crops = cells[["plateID", "rowID", "columnID", "fieldID", "prcf"]].assign(
        cell_id="o" + cells["object_label"].astype(str),
        prcfo=cells["prcf"] + "_o" + cells["object_label"].astype(str),
        png_path="x.png", score=cells["object_label"].astype(float))
    path = folder / "measurements" / "measurements.db"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as connection:
        cells.to_sql("cell", connection, index=False)
        crops.to_sql("png_list", connection, index=False)
        for child in ("nucleus", "pathogen"):
            cells.rename(columns={"cell_area": f"{child}_area"}).assign(
                cell_id=cells["object_label"]).to_sql(
                    child, connection, index=False)
    return str(path)


@pytest.mark.parametrize("change_plate", [True, False])
@pytest.mark.parametrize("plates", [("plate1",), ("plate1", "plate2")])
def test_equally_named_plates_of_two_folders_stay_apart(tmp_path, plates,
                                                        change_plate):
    from spacr.io import _read_and_merge_data

    paths = [_plate_database(tmp_path / name, plates) for name in ("a", "b")]
    merged, _frames = _read_and_merge_data(paths, ["cell", "png_list"],
                                           change_plate=change_plate)
    assert len(merged) == 32 * len(plates)
    assert merged.index.is_unique and merged["score"].notna().all()
    expected = (set(plates) | {f"{plate}-2" for plate in plates}
                if not change_plate else {"plate1", "plate2"}
                if len(plates) == 1 else
                {f"{new}-{old}" for new in ("plate1", "plate2")
                 for old in plates})
    assert set(merged["plateID"]) == expected


def test_one_plate_split_over_two_folders_stays_one_plate(tmp_path):
    from spacr.io import _read_and_merge_data

    paths = [_plate_database(tmp_path / name, field=name)
             for name in ("f1", "f2")]
    merged, _frames = _read_and_merge_data(paths, ["cell"])
    assert len(merged) == 32 and set(merged["plateID"]) == {"plate1"}


def test_plot_data_from_db_counts_the_wells_of_both_folders(tmp_path):
    from spacr.plot import plot_data_from_db

    for name in ("a", "b"):
        _plate_database(tmp_path / name)
    _figure, results, _frame = plot_data_from_db({
        "src": [str(tmp_path / "a"), str(tmp_path / "b")],
        "table_names": ["cell"], "data_column": "cell_area",
        "grouping_column": "treatment", "cell_types": ["host"],
        "treatments": ["t", "u"], "save": False, "representation": "well",
        "treatment_plate_metadata": [["c1", "c2"], ["c3", "c4"]]})
    row = results[results["Comparison"].str.endswith("(cell_area)")]
    assert row["n_well"].tolist() == [8] and row["n_object"].tolist() == [32]


@pytest.mark.parametrize("folders", [1, 2])
@pytest.mark.parametrize("change_plate", [True, False])
@pytest.mark.parametrize("limit", [None, True])
def test_a_renamed_plate_keeps_its_nuclei_and_pathogens(tmp_path, folders,
                                                        change_plate, limit):
    from spacr.io import _read_and_merge_data

    paths = [_plate_database(tmp_path / str(index), ("mine",))
             for index in range(folders)]
    merged, _frames = _read_and_merge_data(
        paths, ["cell", "nucleus", "pathogen"], change_plate=change_plate,
        nuclei_limit=limit, pathogen_limit=limit)
    assert len(merged) == 16 * folders
    assert (merged["pathogen_prcfo_count"] == 1).all()
    assert merged["nucleus_area"].notna().all()


@pytest.mark.parametrize("change_plate", [True, False])
def test_field_qc_finds_the_fields_of_a_renamed_plate(tmp_path, change_plate):
    from spacr.io import _read_and_merge_data
    from spacr.submodules import _replication_filters

    paths = [_plate_database(tmp_path / name) for name in ("a", "b")]
    merged, _frames = _read_and_merge_data(paths, ["cell"],
                                           change_plate=change_plate)
    tables = [(path, "cell", names or None) for path, names in
              zip(paths, merged.attrs["plate_names"])]
    kept, _log, flags = _replication_filters(
        merged, {"field_qc": True, "field_qc_min_objects": 5}, "cell_area",
        None, tables, unit="objects", first_step="all")
    assert len(flags) == 8 and not flags["field_qc_pass"].any()
    assert len(kept) == 0
