"""Coverage for the calcium-oscillation analysis block of ``spacr.timelapse``.

Covers ``plot_data``, ``infected_vs_noninfected``, ``summarize_per_well``,
``summarize_per_well_inf_non_inf`` and ``analyze_calcium_oscillations``
(lines ~856-1257 of ``spacr/timelapse.py``).

Everything runs off a tiny synthetic sqlite measurements DB built in-process:
10 timepoints, one plate, two "wells", five host cells that between them
exercise every branch of the analysis loop:

    obj 1  photobleaching baseline + two calcium spikes, infected (2 parasites)
    obj 2  fast monotonic decay      -> zero peaks (the ``len(peaks) == 0`` arm)
    obj 3  one spike, uninfected, second well
    obj 4  wildly fluctuating area   -> dropped by the size filter
    obj 5  only 5 of 10 timepoints   -> dropped by the transience filter

Two genuine defects, now fixed, are regression-tested here:

  * ``summarize_per_well`` used to graft ``cells_per_well`` onto the summary
    frame by *position* rather than by ``well_ID``, so any well whose peaks all
    have a null amplitude shifted every subsequent well's cell count.
  * ``analyze_calcium_oscillations`` used to read ``parasite_count``
    unconditionally even though that column only exists when ``pathogen=`` was
    supplied, so the documented default call raised ``KeyError``.
"""
from __future__ import annotations

import inspect
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


N_TIMEPOINTS = 10
PLATE, COLUMN, FIELD = "plate1", "c1", "f1"
MEASUREMENT = "cell_channel_1_mean_intensity"


@pytest.fixture(autouse=True)
def _close_figures():
    """No figure may survive a test (Agg still accumulates them)."""
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Synthetic measurements DB
# ---------------------------------------------------------------------------

def _build_calcium_db(dirpath, with_pathogen=True, with_cytoplasm=True):
    """Write a `measurements.db` with cell/pathogen/cytoplasm tables.

    Returns the db path as a str.
    """
    t = np.arange(1, N_TIMEPOINTS + 1)
    # Global photobleaching envelope the module's exponential_decay must fit.
    base = 1000.0 * np.exp(-0.05 * t)

    rows = []

    def _add(row_id, obj_label, intensity, area, times=None):
        tt = t if times is None else times
        for i, ti in enumerate(tt):
            rows.append({
                "prcf": f"{PLATE}_{row_id}_{COLUMN}_{FIELD}_t{int(ti)}",
                "plateID": PLATE,
                "rowID": row_id,
                "columnID": COLUMN,
                "fieldID": FIELD,
                "timeID": f"t{int(ti)}",
                "object_label": obj_label,
                "cell_area": float(area[i]),
                MEASUREMENT: float(intensity[i]),
            })

    # obj 1 — two calcium spikes (t=4 and t=8), stable area, infected.
    i1 = base.copy()
    i1[3] *= 1.4
    i1[7] *= 1.4
    _add("r1", 1, i1, 500.0 + np.arange(N_TIMEPOINTS))

    # obj 2 — decays faster than the global fit, so every delta is negative
    #         and find_peaks returns nothing.
    _add("r1", 2, 900.0 * np.exp(-0.30 * t), np.full(N_TIMEPOINTS, 480.0))

    # obj 3 — one spike (t=6), different well, uninfected.
    i3 = 1100.0 * np.exp(-0.05 * t)
    i3[5] *= 1.5
    _add("r2", 3, i3, np.full(N_TIMEPOINTS, 520.0))

    # obj 4 — area swings by ~70% of the mean -> size filter drops it.
    area4 = np.array([100.0, 900.0, 150.0, 1200.0, 200.0,
                      1400.0, 90.0, 1000.0, 300.0, 1300.0])
    _add("r2", 4, base * 1.05, area4)

    # obj 5 — transient track, only 5 of the 10 timepoints.
    _add("r1", 5, base[:5] * 0.9, np.full(5, 510.0), times=t[:5])

    cell = pd.DataFrame(rows)

    db_path = os.path.join(str(dirpath), "measurements.db")
    con = sqlite3.connect(db_path)
    try:
        cell.to_sql("cell", con, index=False)

        if with_pathogen:
            prows = []
            for ti in t:
                for parasite in (1, 2):  # two parasites inside host cell 1
                    prows.append({
                        "plateID": PLATE, "rowID": "r1", "columnID": COLUMN,
                        "fieldID": FIELD, "timeID": f"t{int(ti)}",
                        "cell_id": 1,
                        "object_label": parasite,
                        "pathogen_area": 30.0 + parasite,
                    })
            pd.DataFrame(prows).to_sql("pathogen", con, index=False)

        if with_cytoplasm:
            cyto = cell[["plateID", "rowID", "columnID", "fieldID",
                         "timeID", "object_label"]].copy()
            cyto["cytoplasm_area"] = 200.0
            cyto.to_sql("cytoplasm", con, index=False)
    finally:
        con.close()
    return db_path


def _peak_details_frame():
    """Hand-built peak-details frame with one null-amplitude (peak-less) cell.

    Wells:
        A_01 -> cells 1 and 2; cell 1 has two peaks, cell 2 has none
        B_02 -> cell 3 with one peak
    """
    return pd.DataFrame({
        "ID": ["p1_A_01_f1_1", "p1_A_01_f1_1", "p1_A_01_f1_2", "p1_B_02_f1_3"],
        "time": [4.0, 8.0, np.nan, 6.0],
        "amplitude": [0.5, 0.7, np.nan, 0.3],
        "delta": [0.5, 0.7, np.nan, 0.3],
        "AUC": [1.0, 1.0, 2.0, 3.0],
        "AUC_positive": [1.5, 1.5, 2.5, 3.5],
        "AUC_peak": [0.25, 0.35, np.nan, 0.15],
        "infected": [2.0, 2.0, 0.0, 0.0],
    })


# ---------------------------------------------------------------------------
# plot_data
# ---------------------------------------------------------------------------

def _case_plot_data_draws_delta_column_against_time():
    from spacr.timelapse import plot_data

    group = pd.DataFrame({
        "time": [1, 2, 3, 4],
        "delta_" + MEASUREMENT: [0.0, 0.2, -0.1, 0.4],
    })
    fig, ax = plt.subplots()
    plot_data(MEASUREMENT, group, ax, "Infected", marker="x", linestyle="--")

    assert len(ax.lines) == 1
    line = ax.lines[0]
    np.testing.assert_allclose(line.get_xdata(), [1, 2, 3, 4])
    np.testing.assert_allclose(line.get_ydata(), [0.0, 0.2, -0.1, 0.4])
    assert line.get_label() == "Infected"
    assert line.get_marker() == "x"
    assert line.get_linestyle() == "--"
    return (line.get_xdata().tolist(), line.get_ydata().tolist(), line.get_label(), line.get_marker(), line.get_linestyle())


def _case_plot_data_defaults_are_circle_marker_solid_line():
    from spacr.timelapse import plot_data

    group = pd.DataFrame({"time": [0, 1], "delta_x": [1.0, 2.0]})
    fig, ax = plt.subplots()
    plot_data("x", group, ax, "Uninfected")

    assert ax.lines[0].get_marker() == "o"
    assert ax.lines[0].get_linestyle() == "-"
    return (ax.lines[0].get_marker(), ax.lines[0].get_linestyle())


def _case_plot_data_raises_when_delta_column_absent():
    from spacr.timelapse import plot_data

    fig, ax = plt.subplots()
    with pytest.raises(KeyError) as err:
        plot_data("missing", pd.DataFrame({"time": [0, 1]}), ax, "lbl")
    return (type(err.value).__name__, err.value.args[0])


# ---------------------------------------------------------------------------
# infected_vs_noninfected
# ---------------------------------------------------------------------------

def _result_frame_for_split():
    """Three tracks: two ever-infected, one never infected."""
    recs = []
    for obj, counts in (
        ("p1_A_01_f1_1", [0, 1, 2, 2]),   # infected at some point
        ("p1_A_01_f1_2", [3, 3, 3, 3]),   # infected throughout
        ("p1_B_02_f1_3", [0, 0, 0, 0]),   # never infected
    ):
        for i, (ti, cnt) in enumerate(zip([1, 2, 3, 4], counts)):
            recs.append({
                "plate_row_column_field_object": obj,
                "time": ti,
                "parasite_count": cnt,
                "delta_" + MEASUREMENT: 0.1 * i,
            })
    return pd.DataFrame(recs)


def _case_infected_vs_noninfected_splits_tracks_across_two_axes():
    from spacr.timelapse import infected_vs_noninfected

    df = _result_frame_for_split()
    infected_vs_noninfected(df, MEASUREMENT)

    fig = plt.gcf()
    axs = fig.axes
    assert len(axs) == 2
    # Two ever-infected tracks on the top axis, one never-infected below.
    assert len(axs[0].lines) == 2
    assert len(axs[1].lines) == 1
    assert axs[0].get_title() == "Cells Infected at Some Time"
    assert axs[1].get_title() == "Cells Never Infected"
    for ax in axs:
        assert ax.get_ylabel() == "Normalized Delta " + MEASUREMENT
        assert list(ax.get_xticks()) == [1, 2, 3, 4]
    # Infected series use the 'x' marker, uninfected the default 'o'.
    assert axs[0].lines[0].get_marker() == "x"
    assert axs[1].lines[0].get_marker() == "o"
    np.testing.assert_allclose(axs[1].lines[0].get_ydata(),
                               [0.0, 0.1, 0.2, 0.30000000000000004])
    return (len(axs), [len(a.lines) for a in axs], [a.get_title() for a in axs], [a.lines[0].get_marker() for a in axs])


def _case_infected_vs_noninfected_all_uninfected_leaves_top_axis_empty():
    from spacr.timelapse import infected_vs_noninfected

    df = _result_frame_for_split()
    df["parasite_count"] = 0
    infected_vs_noninfected(df, MEASUREMENT)

    axs = plt.gcf().axes
    assert len(axs[0].lines) == 0
    assert len(axs[1].lines) == 3
    return [len(a.lines) for a in axs]


# ---------------------------------------------------------------------------
# summarize_per_well
# ---------------------------------------------------------------------------

def _case_summarize_per_well_counts_peaks_and_averages_numeric_columns():
    from spacr.timelapse import summarize_per_well

    out = summarize_per_well(_peak_details_frame())

    assert list(out["well_ID"]) == ["A_01", "B_02"]
    # Only rows with a non-null amplitude count as peaks.
    assert list(out["peaks_per_well"]) == [2, 1]
    # Both peaks in A_01 belong to the same track.
    assert list(out["unique_IDs_with_amplitude"]) == [1, 1]
    # cells_per_well is computed over the UNFILTERED frame, so the peak-less
    # cell 2 still counts towards well A_01.
    assert list(out["cells_per_well"]) == [2, 1]
    np.testing.assert_allclose(out["peaks_per_cell"], [1.0, 1.0])
    # Means are taken over the amplitude-bearing rows only.
    np.testing.assert_allclose(out["amplitude"], [0.6, 0.3])
    np.testing.assert_allclose(out["AUC"], [1.0, 3.0])
    np.testing.assert_allclose(out["time"], [6.0, 6.0])
    return {"well_ID": list(out["well_ID"]), "peaks": list(out["peaks_per_well"]), "uniq": list(out["unique_IDs_with_amplitude"]), "cells": list(out["cells_per_well"]), "per_cell": out["peaks_per_cell"].tolist(), "amplitude": out["amplitude"].tolist(), "AUC": out["AUC"].tolist(), "time": out["time"].tolist()}


def _case_summarize_per_well_explodes_ID_into_identifier_columns():
    """The legacy ID spelling — no 'o' on the object — still parses.

    ``_peak_details_frame`` uses the key this module wrote before the object
    index gained its prefix. It is read right to left like every other key, and
    the object comes back in the canonical ``o<N>`` spelling: this column is
    the one every summary counts cells with, and it must not depend on which
    version of spacr wrote the frame.
    """
    from spacr.timelapse import summarize_per_well

    df = _peak_details_frame()
    summarize_per_well(df)  # mutates its argument in place

    assert list(df["plateID"].unique()) == ["p1"]
    assert list(df["rowID"]) == ["A", "A", "A", "B"]
    assert list(df["columnID"]) == ["01", "01", "01", "02"]
    assert list(df["fieldID"].unique()) == ["f1"]
    assert list(df["object_number"]) == ["o1", "o1", "o2", "o3"]
    assert list(df["well_ID"]) == ["A_01", "A_01", "A_01", "B_02"]
    return {c: list(df[c]) for c in ("rowID", "columnID", "object_number", "well_ID")}


def _case_summarize_per_well_all_null_amplitudes_gives_empty_summary():
    from spacr.timelapse import summarize_per_well

    df = _peak_details_frame()
    df["amplitude"] = np.nan
    out = summarize_per_well(df)

    assert {"peaks_per_well", "cells_per_well", "peaks_per_cell"} <= set(out.columns)
    assert len(out) == 0
    return len(out)


def _case_summarize_per_well_cells_per_well_is_keyed_by_well():
    from spacr.timelapse import summarize_per_well

    # Well A_01 contributes a single peak-less cell, so it drops out of the
    # amplitude-filtered summary but stays in the cells-per-well groupby.
    df = pd.DataFrame({
        "ID": ["p1_A_01_f1_1",
               "p1_B_02_f1_1", "p1_B_02_f1_2", "p1_B_02_f1_3"],
        "amplitude": [np.nan, 0.5, 0.6, 0.7],
        "AUC": [1.0, 2.0, 3.0, 4.0],
        "infected": [0.0, 0.0, 1.0, 1.0],
    })
    out = summarize_per_well(df)

    assert list(out["well_ID"]) == ["B_02"]
    # B_02 really has three distinct cells, each contributing one peak.
    assert list(out["cells_per_well"]) == [3]
    np.testing.assert_allclose(out["peaks_per_cell"], [1.0])
    return (list(out["well_ID"]), list(out["cells_per_well"]), out["peaks_per_cell"].tolist())


# ---------------------------------------------------------------------------
# summarize_per_well_inf_non_inf
# ---------------------------------------------------------------------------

def _case_summarize_per_well_inf_non_inf_splits_rows_by_infection_status():
    from spacr.timelapse import summarize_per_well_inf_non_inf

    out = summarize_per_well_inf_non_inf(_peak_details_frame())

    assert list(zip(out["well_ID"], out["infected_status"])) == [
        ("A_01", "infected"),
        ("A_01", "non_infected"),
        ("B_02", "non_infected"),
    ]
    assert list(out["peaks_per_well"]) == [2, 0, 1]
    assert list(out["cells_per_well"]) == [1, 1, 1]
    np.testing.assert_allclose(out["peaks_per_cell"], [2.0, 0.0, 1.0])
    np.testing.assert_allclose(out["amplitude"], [0.6, np.nan, 0.3])
    np.testing.assert_allclose(out["infected"], [2.0, 0.0, 0.0])
    return (list(zip(out["well_ID"], out["infected_status"])), list(out["peaks_per_well"]), list(out["cells_per_well"]), out["peaks_per_cell"].tolist())


def _case_summarize_per_well_inf_non_inf_treats_nan_infected_as_uninfected():
    from spacr.timelapse import summarize_per_well_inf_non_inf

    df = _peak_details_frame()
    df.loc[0, "infected"] = np.nan
    out = summarize_per_well_inf_non_inf(df)

    statuses = dict(zip(out["well_ID"] + "|" + out["infected_status"],
                        out["peaks_per_well"]))
    # Row 0 moved from 'infected' to 'non_infected'.
    assert statuses["A_01|infected"] == 1
    # The peak-less cell 2 is uninfected too and adds no peak.
    assert statuses["A_01|non_infected"] == 1
    return (statuses["A_01|infected"], statuses["A_01|non_infected"])


def _case_summarize_per_well_inf_non_inf_all_infected_yields_one_row_per_well():
    from spacr.timelapse import summarize_per_well_inf_non_inf

    df = _peak_details_frame()
    df["infected"] = 4.0
    out = summarize_per_well_inf_non_inf(df)

    assert set(out["infected_status"]) == {"infected"}
    assert list(out["well_ID"]) == ["A_01", "B_02"]
    assert list(out["cells_per_well"]) == [2, 1]
    np.testing.assert_allclose(out["peaks_per_cell"], [1.0, 1.0])
    return (set(out["infected_status"]), list(out["well_ID"]), list(out["cells_per_well"]), out["peaks_per_cell"].tolist())


# ---------------------------------------------------------------------------
# preprocess_pathogen_data
# ---------------------------------------------------------------------------

def _case_preprocess_pathogen_data_counts_parasites_and_renames_cell_id():
    from spacr.timelapse import preprocess_pathogen_data

    df = pd.DataFrame({
        "plateID": [PLATE] * 5,
        "rowID": ["r1"] * 5,
        "columnID": [COLUMN] * 5,
        "fieldID": [FIELD] * 5,
        "timeID": ["t1", "t1", "t1", "t1", "t2"],
        "cell_id": [7, 7, 7, 9, 7],
        "object_label": [1, 2, 3, 1, 1],   # parasite ids, must be dropped
        "pathogen_area": [10.0, 20.0, 30.0, 5.0, 40.0],
        "note": pd.Series(["a", "b", "c", "d", "e"], dtype="string"),
        "is_edge": pd.Series([True, False, False, True, True], dtype="boolean"),
    })
    out = preprocess_pathogen_data(df)

    # object_label now holds the HOST cell id, not the parasite id.
    assert sorted(out["object_label"]) == [7, 7, 9]
    assert "cell_id" not in out.columns
    t1_host7 = out[(out["timeID"] == "t1") & (out["object_label"] == 7)].iloc[0]
    assert t1_host7["parasite_count"] == 3
    # numeric columns are averaged, object columns take the first value
    assert t1_host7["pathogen_area"] == pytest.approx(20.0)
    assert t1_host7["note"] == "a"
    assert bool(t1_host7["is_edge"]) is True
    assert out[out["object_label"] == 9].iloc[0]["parasite_count"] == 1
    return (sorted(out["object_label"]), t1_host7["parasite_count"], t1_host7["pathogen_area"], t1_host7["note"], "cell_id" in out.columns)


# ---------------------------------------------------------------------------
# analyze_calcium_oscillations — happy path
# ---------------------------------------------------------------------------

def _case_analyze_calcium_oscillations_full_run(tmp_path, capsys):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    out = analyze_calcium_oscillations(
        db, pathogen="pathogen", cytoplasm="cytoplasm", verbose=True)

    assert out is not None
    result_df, peak_details_df, fig = out

    # --- tracks that survived the transience + size filters --------------
    kept = set(result_df["plate_row_column_field_object"].unique())
    assert kept == {f"{PLATE}_r1_{COLUMN}_{FIELD}_o1",
                    f"{PLATE}_r1_{COLUMN}_{FIELD}_o2",
                    f"{PLATE}_r2_{COLUMN}_{FIELD}_o3"}
    assert len(result_df) == 3 * N_TIMEPOINTS
    # delta is the first difference of the bleach-corrected trace
    assert "corrected_" + MEASUREMENT in result_df.columns
    assert "delta_" + MEASUREMENT in result_df.columns

    # --- peak table -------------------------------------------------------
    obj1 = peak_details_df[peak_details_df["ID"].str.endswith("_o1")]
    assert list(obj1["time"]) == [4, 8]          # the two injected spikes
    assert (obj1["amplitude"] > 0.2).all()
    assert (obj1["infected"] == 2).all()         # two parasites in host cell 1

    obj2 = peak_details_df[peak_details_df["ID"].str.endswith("_o2")]
    assert len(obj2) == 1                        # the no-peak placeholder row
    assert np.isnan(obj2["amplitude"].iloc[0])
    assert np.isnan(obj2["AUC_peak"].iloc[0])
    assert obj2["infected"].iloc[0] == 0
    assert np.isfinite(obj2["AUC"].iloc[0])
    # clipping negatives can only raise the AUC
    assert obj2["AUC_positive"].iloc[0] >= obj2["AUC"].iloc[0]

    obj3 = peak_details_df[peak_details_df["ID"].str.endswith("_o3")]
    assert list(obj3["time"]) == [6]
    assert obj3["infected"].iloc[0] == 0

    # identifier columns exploded from prcf
    assert set(peak_details_df["plateID"]) == {PLATE}
    assert set(peak_details_df["rowID"]) == {"r1", "r2"}

    # --- emitted files ----------------------------------------------------
    results = tmp_path / "results"
    for name in ("peak_details", "results", "well_results",
                 "well_results_inf_non_inf"):
        assert (results / f"{name}.csv").is_file()
    assert (results / "figure_1.pdf").is_file()
    assert (results / "figure_2.pdf").is_file()   # pathogen branch

    well = pd.read_csv(results / "well_results.csv")
    assert sorted(well["well_ID"]) == ["r1_c1", "r2_c1"]

    # --- the returned figure ---------------------------------------------
    assert len(fig.axes) == 1
    assert len(fig.axes[0].lines) == 3
    assert fig.axes[0].get_xlabel() == "Time"
    assert list(fig.axes[0].get_xticks()) == list(range(1, N_TIMEPOINTS + 1))

    printed = capsys.readouterr().out
    assert "After pathogen merge: 45 objects" in printed
    assert "After cytoplasm merge: 45 objects" in printed
    assert "Analyzing: 45 objects" in printed
    assert "removed group" in printed                # transience, verbose
    assert "Removed 1 objects due to size filter fluctuation" in printed
    assert "Removed 1 objects due to transience" in printed
    assert "Average number of peaks per infected cell: 2.00" in printed
    assert "Average number of peaks per non-infected cell: 0.50" in printed
    return {"kept": sorted(kept), "n_rows": len(result_df), "obj1_times": list(obj1["time"]), "obj3_times": list(obj3["time"]), "obj2_rows": len(obj2), "files": sorted(p.name for p in results.iterdir()), "wells": sorted(well["well_ID"]), "n_lines": len(fig.axes[0].lines), "printed_peaks": [ln for ln in printed.splitlines() if ln.startswith("Average number of peaks")]}


def _case_analyze_calcium_oscillations_without_optional_tables(tmp_path):
    """No cytoplasm table, no pathogen figure, quiet mode."""
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path, with_cytoplasm=False)
    result_df, peak_details_df, fig = analyze_calcium_oscillations(
        db, pathogen="pathogen", cytoplasm=None)

    assert "cytoplasm_area" not in result_df.columns
    assert (tmp_path / "results" / "figure_1.pdf").is_file()
    # figure_2 is only written on the pathogen-plot branch, which also ran
    assert (tmp_path / "results" / "figure_2.pdf").is_file()
    assert len(peak_details_df) == 4
    return ("cytoplasm_area" in result_df.columns, len(peak_details_df))


def _case_analyze_calcium_oscillations_num_lines_subsamples_the_plot(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    state = np.random.get_state()          # np.random.choice runs inside
    try:                                   # analyze -> seed it, then restore
        np.random.seed(0)
        result_df, _, fig = analyze_calcium_oscillations(
            db, pathogen="pathogen", num_lines=1)
    finally:
        np.random.set_state(state)

    # all three tracks are still analysed ...
    assert result_df["plate_row_column_field_object"].nunique() == 3
    # ... but only one is drawn on the summary axis
    assert len(fig.axes[0].lines) == 1
    return (result_df["plate_row_column_field_object"].nunique(), len(fig.axes[0].lines))


def _case_analyze_calcium_oscillations_num_lines_above_track_count_plots_all(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    _, _, fig = analyze_calcium_oscillations(db, pathogen="pathogen",
                                             num_lines=99)
    assert len(fig.axes[0].lines) == 3
    return len(fig.axes[0].lines)


def _case_analyze_calcium_oscillations_keeps_transient_tracks_when_disabled(tmp_path):
    """remove_transient=False lets the 5-timepoint track through."""
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    result_df, peak_details_df, _ = analyze_calcium_oscillations(
        db, pathogen="pathogen", remove_transient=False)

    kept = set(result_df["plate_row_column_field_object"].unique())
    assert f"{PLATE}_r1_{COLUMN}_{FIELD}_o5" in kept
    assert len(kept) == 4
    assert set(peak_details_df["ID"]) == kept
    return (len(kept), f"{PLATE}_r1_{COLUMN}_{FIELD}_o5" in kept)


def _case_analyze_calcium_oscillations_loose_size_filter_keeps_wobbly_cell(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    result_df, _, _ = analyze_calcium_oscillations(
        db, pathogen="pathogen", fluctuation_threshold=5.0)

    assert f"{PLATE}_r2_{COLUMN}_{FIELD}_o4" in set(
        result_df["plate_row_column_field_object"].unique())
    return f"{PLATE}_r2_{COLUMN}_{FIELD}_o4" in set(result_df["plate_row_column_field_object"].unique())


def _case_analyze_calcium_oscillations_high_peak_height_finds_no_peaks(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    _, peak_details_df, _ = analyze_calcium_oscillations(
        db, pathogen="pathogen", peak_height=10.0)

    # one placeholder row per surviving track, all amplitudes null
    assert len(peak_details_df) == 3
    assert peak_details_df["amplitude"].isna().all()
    assert peak_details_df["AUC_peak"].isna().all()
    assert list(peak_details_df["infected"]) == [1, 0, 0]
    return (len(peak_details_df), int(peak_details_df["amplitude"].isna().sum()), int(peak_details_df["AUC_peak"].isna().sum()), list(peak_details_df["infected"]))


# ---------------------------------------------------------------------------
# analyze_calcium_oscillations — failure branches
# ---------------------------------------------------------------------------

def _case_analyze_calcium_oscillations_curve_fit_failure_returns_none(tmp_path,
                                                                    monkeypatch,
                                                                    capsys):
    from spacr import timelapse as TL

    def _boom(*a, **k):
        raise RuntimeError("Optimal parameters not found")

    monkeypatch.setattr(TL, "curve_fit", _boom)
    db = _build_calcium_db(tmp_path)

    result = TL.analyze_calcium_oscillations(db, pathogen="pathogen")
    printed = capsys.readouterr().out
    assert result is None
    assert "Curve fitting failed for the entire dataset" in printed
    assert not (tmp_path / "results").exists()
    return (result, "Curve fitting failed for the entire dataset" in printed, (tmp_path / "results").exists())


def _case_analyze_calcium_oscillations_no_suitable_cells_returns_none(tmp_path,
                                                                     capsys):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    # A negative fluctuation threshold can never be satisfied by std/mean.
    result = analyze_calcium_oscillations(
        db, pathogen="pathogen", fluctuation_threshold=-1.0, verbose=True)
    assert result is None

    printed = capsys.readouterr().out
    assert "No suitable cells found for analysis" in printed
    assert "Removed 4 objects due to size filter fluctuation" in printed
    assert not (tmp_path / "results").exists()
    return (result, "No suitable cells found for analysis" in printed, "Removed 4 objects due to size filter fluctuation" in printed, (tmp_path / "results").exists())


def _case_analyze_calcium_oscillations_everything_transient_returns_none(tmp_path,
                                                                        capsys):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    # Cells 1-3 each miss one timepoint their field has, so none spans its
    # movie; cell 4 spans its own and falls to the size filter.
    with sqlite3.connect(db) as con:
        con.execute("DELETE FROM cell WHERE timeID = 't10' AND object_label IN (1, 3)")
        con.execute("DELETE FROM cell WHERE timeID = 't9' AND object_label = 2")
    result = analyze_calcium_oscillations(
        db, pathogen="pathogen", transience_threshold=1.0)
    printed = capsys.readouterr().out
    assert result is None
    assert "No suitable cells found for analysis" in printed
    return (result, "No suitable cells found for analysis" in printed)


def _case_analyze_calcium_oscillations_missing_measurement_column(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path)
    with pytest.raises(KeyError) as err:
        analyze_calcium_oscillations(db, measurement="not_a_column",
                                     pathogen="pathogen")
    return (type(err.value).__name__, err.value.args[0])


def _case_analyze_calcium_oscillations_missing_db_raises(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    # Since S4 (095c41ca06) the reader opens the database read-only, so a
    # missing file is refused when it is opened instead of being created
    # empty and failing on the cell table read; no file is left behind.
    with pytest.raises(sqlite3.OperationalError) as err:
        analyze_calcium_oscillations(str(tmp_path / "nope.db"))
    assert not (tmp_path / "nope.db").exists()
    return type(err.value).__name__


def _case_analyze_calcium_oscillations_without_pathogen_table(tmp_path):
    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path, with_pathogen=False, with_cytoplasm=False)
    out = analyze_calcium_oscillations(db)

    assert out is not None
    result_df, peak_details_df, _ = out
    assert result_df["plate_row_column_field_object"].nunique() == 3
    assert (peak_details_df["infected"] == 0).all()
    return (result_df["plate_row_column_field_object"].nunique(), bool((peak_details_df["infected"] == 0).all()))


def _case_a_cytoplasm_row_written_twice_is_caught_not_absorbed(tmp_path):
    """The cytoplasm join is many_to_one, and says so.

    The cytoplasm table carries one object per cell per frame. A second row
    for one of them duplicates that frame of that cell — the trace grows a
    repeated timepoint, ``find_peaks`` runs over it and the AUC is integrated
    across a zero-width step. Nothing in the output says the table was
    doubled, so the join declares the contract and pandas enforces it.
    """
    from pandas.errors import MergeError

    from spacr.timelapse import analyze_calcium_oscillations

    db = _build_calcium_db(tmp_path, with_pathogen=False, with_cytoplasm=True)
    con = sqlite3.connect(db)
    try:
        cyto = pd.read_sql("SELECT * FROM cytoplasm", con)
        # One frame of one cell, written twice.
        doubled = pd.concat([cyto, cyto.iloc[[0]]], ignore_index=True)
        doubled.to_sql("cytoplasm", con, index=False, if_exists="replace")
        cell = pd.read_sql("SELECT * FROM cell", con)
    finally:
        con.close()

    # What the join used to do with it: one extra cell row, silently.
    keys = ["plateID", "rowID", "columnID", "fieldID", "timeID",
            "object_label"]
    grown = cell.merge(doubled, on=keys, how="left", suffixes=("", "_cy"))
    assert len(grown) == len(cell) + 1

    with pytest.raises(MergeError) as err:
        analyze_calcium_oscillations(db, cytoplasm="cytoplasm")
    return (type(err.value).__name__, len(grown) - len(cell))


# ---------------------------------------------------------------------------
# parametrised entry points: one test per contract, one row per scenario
# ---------------------------------------------------------------------------

def _call_case(case, **fixtures):
    wanted = inspect.signature(case).parameters
    return case(**{k: v for k, v in fixtures.items() if k in wanted})


_plots_draw_delta_traces_split_by_infection_CASES = [
    pytest.param(_case_plot_data_draws_delta_column_against_time, ([1, 2, 3, 4], [0.0, 0.2, -0.1, 0.4], "Infected", "x", "--"), id="plot-data-draws-delta-column-against-time"),
    pytest.param(_case_plot_data_defaults_are_circle_marker_solid_line, ("o", "-"), id="plot-data-defaults-are-circle-marker-solid-line"),
    pytest.param(_case_plot_data_raises_when_delta_column_absent, ("KeyError", "delta_missing"), id="plot-data-raises-when-delta-column-absent"),
    pytest.param(_case_infected_vs_noninfected_splits_tracks_across_two_axes, (2, [2, 1], ["Cells Infected at Some Time", "Cells Never Infected"], ["x", "o"]), id="infected-vs-noninfected-splits-tracks-across-two-axes"),
    pytest.param(_case_infected_vs_noninfected_all_uninfected_leaves_top_axis_empty, [0, 3], id="infected-vs-noninfected-all-uninfected-leaves-top-axis-empty"),
]


@pytest.mark.parametrize("case, expected", _plots_draw_delta_traces_split_by_infection_CASES)
def test_plots_draw_delta_traces_split_by_infection(case, expected, tmp_path, monkeypatch, capsys):
    """plot_data draws delta against time; infected_vs_noninfected splits tracks across two axes."""
    observed = _call_case(case, tmp_path=tmp_path, monkeypatch=monkeypatch, capsys=capsys)
    assert observed == expected


_summaries_count_peaks_and_cells_per_well_CASES = [
    pytest.param(_case_summarize_per_well_counts_peaks_and_averages_numeric_columns, {"well_ID": ["A_01", "B_02"], "peaks": [2, 1], "uniq": [1, 1], "cells": [2, 1], "per_cell": [1.0, 1.0], "amplitude": [pytest.approx(0.6), 0.3], "AUC": [1.0, 3.0], "time": [6.0, 6.0]}, id="summarize-per-well-counts-peaks-and-averages-numeric-columns"),
    pytest.param(_case_summarize_per_well_explodes_ID_into_identifier_columns, {"rowID": ["A", "A", "A", "B"], "columnID": ["01", "01", "01", "02"], "object_number": ["o1", "o1", "o2", "o3"], "well_ID": ["A_01", "A_01", "A_01", "B_02"]}, id="summarize-per-well-explodes-ID-into-identifier-columns"),
    pytest.param(_case_summarize_per_well_all_null_amplitudes_gives_empty_summary, 0, id="summarize-per-well-all-null-amplitudes-gives-empty-summary"),
    pytest.param(_case_summarize_per_well_cells_per_well_is_keyed_by_well, (["B_02"], [3], [1.0]), id="summarize-per-well-cells-per-well-is-keyed-by-well"),
    pytest.param(_case_summarize_per_well_inf_non_inf_splits_rows_by_infection_status, ([("A_01", "infected"), ("A_01", "non_infected"), ("B_02", "non_infected")], [2, 0, 1], [1, 1, 1], [2.0, 0.0, 1.0]), id="summarize-per-well-inf-non-inf-splits-rows-by-infection-status"),
    pytest.param(_case_summarize_per_well_inf_non_inf_treats_nan_infected_as_uninfected, (1, 1), id="summarize-per-well-inf-non-inf-treats-nan-infected-as-uninfected"),
    pytest.param(_case_summarize_per_well_inf_non_inf_all_infected_yields_one_row_per_well, ({"infected"}, ["A_01", "B_02"], [2, 1], [1.0, 1.0]), id="summarize-per-well-inf-non-inf-all-infected-yields-one-row-per-well"),
    pytest.param(_case_preprocess_pathogen_data_counts_parasites_and_renames_cell_id, ([7, 7, 9], 3, pytest.approx(20.0), "a", False), id="preprocess-pathogen-data-counts-parasites-and-renames-cell-id"),
]


@pytest.mark.parametrize("case, expected", _summaries_count_peaks_and_cells_per_well_CASES)
def test_summaries_count_peaks_and_cells_per_well(case, expected, tmp_path, monkeypatch, capsys):
    """Per-well peak summaries, the infected split and the parasite-count preprocessing."""
    observed = _call_case(case, tmp_path=tmp_path, monkeypatch=monkeypatch, capsys=capsys)
    assert observed == expected


_analyze_calcium_oscillations_succeeds_and_writes_results_CASES = [
    pytest.param(_case_analyze_calcium_oscillations_full_run, {"kept": [f"{PLATE}_r1_{COLUMN}_{FIELD}_o1", f"{PLATE}_r1_{COLUMN}_{FIELD}_o2", f"{PLATE}_r2_{COLUMN}_{FIELD}_o3"], "n_rows": 30, "obj1_times": [4, 8], "obj3_times": [6], "obj2_rows": 1, "files": ["figure_1.pdf", "figure_2.pdf", "peak_details.csv", "results.csv", "well_results.csv", "well_results_inf_non_inf.csv"], "wells": ["r1_c1", "r2_c1"], "n_lines": 3, "printed_peaks": ["Average number of peaks per infected cell: 2.00", "Average number of peaks per non-infected cell: 0.50"]}, id="analyze-calcium-oscillations-full-run"),
    pytest.param(_case_analyze_calcium_oscillations_without_optional_tables, (False, 4), id="analyze-calcium-oscillations-without-optional-tables"),
    pytest.param(_case_analyze_calcium_oscillations_num_lines_subsamples_the_plot, (3, 1), id="analyze-calcium-oscillations-num-lines-subsamples-the-plot"),
    pytest.param(_case_analyze_calcium_oscillations_num_lines_above_track_count_plots_all, 3, id="analyze-calcium-oscillations-num-lines-above-track-count-plots-all"),
    pytest.param(_case_analyze_calcium_oscillations_keeps_transient_tracks_when_disabled, (4, True), id="analyze-calcium-oscillations-keeps-transient-tracks-when-disabled"),
    pytest.param(_case_analyze_calcium_oscillations_loose_size_filter_keeps_wobbly_cell, True, id="analyze-calcium-oscillations-loose-size-filter-keeps-wobbly-cell"),
    pytest.param(_case_analyze_calcium_oscillations_high_peak_height_finds_no_peaks, (3, 3, 3, [1, 0, 0]), id="analyze-calcium-oscillations-high-peak-height-finds-no-peaks"),
    pytest.param(_case_analyze_calcium_oscillations_without_pathogen_table, (3, True), id="analyze-calcium-oscillations-without-pathogen-table"),
]


@pytest.mark.parametrize("case, expected", _analyze_calcium_oscillations_succeeds_and_writes_results_CASES)
def test_analyze_calcium_oscillations_succeeds_and_writes_results(case, expected, tmp_path, monkeypatch, capsys):
    """Successful analysis runs: filters, peak table, figures and result files."""
    observed = _call_case(case, tmp_path=tmp_path, monkeypatch=monkeypatch, capsys=capsys)
    assert observed == expected


_analyze_calcium_oscillations_refuses_unusable_input_CASES = [
    pytest.param(_case_analyze_calcium_oscillations_curve_fit_failure_returns_none, (None, True, False), id="analyze-calcium-oscillations-curve-fit-failure-returns-none"),
    pytest.param(_case_analyze_calcium_oscillations_no_suitable_cells_returns_none, (None, True, True, False), id="analyze-calcium-oscillations-no-suitable-cells-returns-none"),
    pytest.param(_case_analyze_calcium_oscillations_everything_transient_returns_none, (None, True), id="analyze-calcium-oscillations-everything-transient-returns-none"),
    pytest.param(_case_analyze_calcium_oscillations_missing_measurement_column, ("KeyError", "not_a_column"), id="analyze-calcium-oscillations-missing-measurement-column"),
    pytest.param(_case_analyze_calcium_oscillations_missing_db_raises, "OperationalError", id="analyze-calcium-oscillations-missing-db-raises"),
    pytest.param(_case_a_cytoplasm_row_written_twice_is_caught_not_absorbed, ("MergeError", 1), id="a-cytoplasm-row-written-twice-is-caught-not-absorbed"),
]


@pytest.mark.parametrize("case, expected", _analyze_calcium_oscillations_refuses_unusable_input_CASES)
def test_analyze_calcium_oscillations_refuses_unusable_input(case, expected, tmp_path, monkeypatch, capsys):
    """Unusable input: returns None with a message, or raises."""
    observed = _call_case(case, tmp_path=tmp_path, monkeypatch=monkeypatch, capsys=capsys)
    assert observed == expected
