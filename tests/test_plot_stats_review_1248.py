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
    row = graph.results_df[graph.results_df["Comparison"] == "a vs b (v)"]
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


def test_a_plate_name_with_an_underscore_keeps_its_own_wells():
    from spacr.plot import generate_plate_heatmap

    frame = pd.DataFrame({"prc": ["exp_1_r1_c1", "exp_2_r1_c1"],
                          "v": [1.0, 11.0]})
    plate, _limits = generate_plate_heatmap(frame, "exp_1", "v", "mean",
                                            "all", 0)
    assert plate.to_numpy().tolist() == [[1.0]]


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
