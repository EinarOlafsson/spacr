"""Item 1191: ``spacr.ops_cluster_search`` on the input and reporting edges its search tests skip.

Real tables and files in a temporary folder; nothing is mocked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spacr import ops_cluster_search as oc
from spacr.ops_settings import ops_defaults


def test_compartment_tables_are_read_from_a_frame_or_a_file(tmp_path):
    frame = pd.DataFrame({"gene": ["A", "B", "C", "D", None], "compartment": ["nucleus", "nucleus", "cytosol", None, "x"],
                          "unused": [1, 2, 3, 4, 5]})
    assert oc._compartment_groups(frame) == {"cytosol": ["C"], "nucleus": ["A", "B"]}
    path = tmp_path / "compartments.csv"
    frame[["gene", "compartment"]].to_csv(path, index=False)
    assert oc._compartment_groups(str(path)) == {"cytosol": ["C"], "nucleus": ["A", "B"]}


def test_a_compartment_table_needs_a_gene_column_and_a_class_column():
    with pytest.raises(ValueError, match="needs a table with a gene column"):
        oc._compartment_groups(pd.DataFrame({"symbol": ["A"], "compartment": ["x"]}))
    with pytest.raises(ValueError, match="needs a compartment column beside gene"):
        oc._compartment_groups(pd.DataFrame({"gene": ["A"]}))


def test_gene_symbols_map_to_their_row_positions():
    assert oc._rows_of(["A", "B", "A"]) == {"A": [0, 2], "B": [1]}


def test_known_biology_needs_a_reference_folder():
    settings = ops_defaults({})
    settings["ops_cluster_reference_dir"] = None
    settings["ops_reference_dir"] = None
    with pytest.raises(ValueError, match="needs ops_cluster_reference_dir"):
        oc.build_known_biology(["A", "B"], settings)


def test_known_biology_without_reference_files_names_what_is_missing(tmp_path):
    settings = ops_defaults({})
    settings["ops_cluster_reference_dir"] = str(tmp_path)
    settings["ops_cluster_search_compartments"] = pd.DataFrame(
        {"gene": ["A", "B", "C"], "compartment": ["nucleus", "nucleus", "lone"]})
    with pytest.raises(ValueError, match="needs known biology on the screened genes") as raised:
        oc.build_known_biology(["A", "B", "C"], settings)
    assert "0 development pairs" in str(raised.value)


def _sweep(folder, rows):
    """Write ``results/ops_clusters/sweep_summary.csv`` with ``rows`` of (control, graph, resolution, count)."""
    target = folder / "results" / "ops_clusters"
    target.mkdir(parents=True)
    pd.DataFrame(rows, columns=["control", "graph", "resolution", "clusters mean"]).to_csv(
        target / "sweep_summary.csv", index=False)


def test_the_sweep_resolution_is_read_from_the_summary_table(tmp_path):
    assert oc._sweep_resolution_record(str(tmp_path), 100) == (None, None)
    assert oc._closest_sweep_resolution(str(tmp_path), 100) is None
    _sweep(tmp_path, [("real", "phate", 1.0, 40.0), ("real", "phate", 2.0, 120.0),
                      ("shuffled", "phate", 1.5, 100.0), ("real", "knn", 1.5, 100.0)])
    best, record = oc._sweep_resolution_record(str(tmp_path), 100)
    assert best == 2.0 and record == {"resolution_bracketed": True, "target": 100,
                                      "reached_resolution": 2.0, "reached_count": 120.0}
    assert oc._closest_sweep_resolution(str(tmp_path), 100) == 2.0


def test_a_sweep_that_never_reaches_the_target_warns(tmp_path):
    _sweep(tmp_path, [("real", "phate", 1.0, 40.0), ("real", "phate", 2.0, 60.0)])
    with pytest.warns(RuntimeWarning, match="does not reach 500 clusters"):
        best, record = oc._sweep_resolution_record(str(tmp_path), 500)
    assert best == 2.0 and record["resolution_bracketed"] is False


def test_a_sweep_with_no_real_phate_row_gives_nothing(tmp_path):
    _sweep(tmp_path, [("shuffled", "phate", 1.0, 40.0)])
    assert oc._sweep_resolution_record(str(tmp_path), 100) == (None, None)


def test_the_search_needs_the_profile_tables_with_profile_columns(tmp_path):
    with pytest.raises(ValueError, match="needs the profile phase's gene and guide tables"):
        oc.cluster_search_phase({}, None, None, str(tmp_path))
    genes = pd.DataFrame({"gene": ["A"], "other": [1.0]})
    with pytest.raises(ValueError, match="found no profile columns"):
        oc.cluster_search_phase({}, genes, pd.DataFrame({"gene": ["A"]}), str(tmp_path))


def test_a_reference_file_that_is_absent_is_not_available(tmp_path):
    assert oc._has("corum", str(tmp_path)) is False
    assert oc._has("no-such-reference", str(tmp_path)) is False


def test_pair_tests_need_enough_pairs_among_the_genes():
    genes = np.ones(10, bool)
    assert oc._pair_test(np.array([[0, 1], [2, 3]]), genes, 0) is None
    assert oc._local_pairs(np.array([[0, 1]]), np.array([True, False] * 5)).shape == (0, 2)
