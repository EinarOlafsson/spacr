"""Item 1192b: every OPS run-folder root table is written through the column registry.

Item 1192 typed the declared columns of ``ops_cross_field_<well>.parquet``
(:func:`spacr.store_columns.conform_root`). The other tables a phase
writes into the run folder itself, beside the store and never registered
(the mask pass, the missing-field ledger, the nucleus fragments, the merge's
field check, ownership and link conflicts, the cross-field edges and field
placements, the per-copy and rescued cell tables, the aggregate TVN and
profile-option tables), now go through it too: an undeclared column is
refused, and a declared column holding only nulls (an empty well, a column
of None) is written in its type, never the Parquet null type.

RATCHET: :data:`spacr.store_columns.ROOT_WRITERS` names exactly the
functions of the OPS modules that conform a root table; every other
function of those modules that writes Parquet is in :data:`NOT_ROOT` with
the place it writes to, so a new root writer fails here until it is
routed and listed.
"""
from __future__ import annotations

import ast
import hashlib
import pathlib

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from spacr import ops_engine, store_columns
from spacr.store_columns import (ROOT_COLUMNS, ROOT_OPEN, ROOT_WRITERS,
                                 arrow_type, conform_root,
                                 conform_root_schema, root_type)
from spacr.tabular import write_table, write_table_from_parts

PACKAGE = pathlib.Path(store_columns.__file__).resolve().parent

#: Functions of the OPS modules that write Parquet OUTSIDE the run folder's
#: root (a per-field part, a phase's own subfolder, ``results/``, a
#: reference or evaluation folder) or write only CSV through a path the
#: scan cannot read, with where they write.
NOT_ROOT = {
    "spacr.ops_auto_genotype:write_report": "results/ops_auto_genotype",
    "spacr.ops_cell_cycle:_screen_pool": "the labels file's features sidecar",
    "spacr.ops_clusters:_aggregate_benchmark": "CSV only",
    "spacr.ops_clusters:run_mitocarta_benchmark": "<dst_root>/ops_eval/mitocarta",
    "spacr.ops_decode:_write": "results/ops_decode",
    "spacr.ops_decode:_merge_threshold_rows": "results/ops_decode, CSV",
    "spacr.ops_decode:_write_calibration_report": "results/ops_decode, CSV",
    "spacr.ops_decode:_write_cycle_report": "results/ops_decode, CSV",
    "spacr.ops_decode:_write_threshold_report": "results/ops_decode, CSV",
    "spacr.ops_decode:_write_well_reports": "results/ops_decode, CSV",
    "spacr.ops_decode:write_tuning_curve": "results/ops_decode, CSV",
    "spacr.ops_decode:write_well_reports": "results/ops_decode, CSV",
    "spacr.ops_decode_qc_panels:run_qc_panels": "results/ops_decode_qc",
    "spacr.ops_engine:_ph_flatfield_objects": "the flat-field maps folder",
    "spacr.ops_engine:_ph_mask_field": "<well>/phenotype_maskpass per-field part",
    "spacr.ops_engine:_ph_measure_field": "<well> per-field measurement part",
    "spacr.ops_engine:_ph_neighbour_effects": "results/ops_neighbours",
    "spacr.ops_engine:_ph_report": "results/ops_report, CSV",
    "spacr.ops_engine:_registration_report": "the diagnostics folder, CSV only",
    "spacr.ops_engine:_ph_write_cell_counts": "<well>/phenotype_masks per-field part",
    "spacr.ops_engine:_ph_write_fragments": "<well>/phenotype_masks per-field part",
    "spacr.ops_engine:_ph_write_shard": "the crop shard folder (shard index)",
    "spacr.ops_engine:_write_merge_report": "merge_strategy_report.csv",
    "spacr.ops_feature_info:_run_feature_screen": "CSV only",
    "spacr.ops_flatfield:run_flat_phases": "the flat-field validation folder",
    "spacr.ops_insitu:_run_combinatorial_decode": "results/ops_insitu",
    "spacr.ops_large_sites:run_large_site_segmentation": "its own dst/tables",
    "spacr.ops_live:_run_voyager3": "the live preview's voyager3 folder, CSV",
    "spacr.ops_maxproj:cluster_maxproj_phase": "its own output folder",
    "spacr.ops_modules:run_module_phase": "the consensus folder",
    "spacr.ops_prefix:_run_fdr_sweep_phase": "results/ops_prefix, CSV",
    "spacr.ops_prefix:_write_multiplicity": "results/ops_prefix, CSV",
    "spacr.ops_prefix:_write_well_summary": "results/ops_prefix and the stress report, CSV",
    "spacr.ops_prefix:run_prefix_decode": "results/ops_prefix",
    "spacr.ops_reference:_time_split_biogrid": "the reference folder",
    "spacr.ops_reference:_time_split_corum": "the reference folder",
    "spacr.ops_reference:_time_split_string": "the reference folder",
    "spacr.ops_reference:prepare_current_references": "the reference folder",
    "spacr.ops_scoring:score_ops_profiles.write": "<dst_root>/ops_eval",
    "spacr.ops_scoring:score_profile_benchmarks.write": "<dst_root>/ops_eval",
    "spacr.ops_tvn:_keep_cells": "the profile folder",
    "spacr.ops_tvn:_profile_state": "the profile folder",
}

_WRITES = {"to_parquet", "write_parquet_batches", "write_table_from_parts",
           "write_table"}
_CONFORMS = {"conform_root", "conform_root_schema", "_ph_write_root"}
_NOT_PARQUET = (".csv", ".tsv", ".json", ".xlsx", ".txt", ".npy", ".npz",
                ".csv.gz")


def _target(node, name):
    """The source text of a write call's destination argument."""
    index = 0 if name == "to_parquet" else 1
    return ast.unparse(node.args[index]) if len(node.args) > index else ""


def _scan():
    """``(writers, conformers)`` of the OPS modules.

    ``writers``: ``module:function`` of every call that may write Parquet
    (``to_parquet``, :func:`spacr.tabular.write_table` and its streaming
    forms, ``pq.write_table``), leaving out writes through the store
    (:mod:`spacr.ops_store`, ``store.write_table``) and destinations whose
    text ends in a non-Parquet suffix. ``conformers``: every function that
    calls :func:`conform_root`, :func:`conform_root_schema` or
    ``_ph_write_root``, or passes ``conform=`` to a writer.
    """
    writers, conformers = set(), set()
    for path in sorted(PACKAGE.glob("ops_*.py")):
        module = f"spacr.{path.stem}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        stack, stores = [], []

        class Visitor(ast.NodeVisitor):
            def visit_FunctionDef(self, node):
                stack.append(node.name)
                stores.append({alias.asname or alias.name
                               for sub in ast.walk(node)
                               if isinstance(sub, ast.ImportFrom)
                               and (sub.module or "").endswith("ops_store")
                               for alias in sub.names})
                self.generic_visit(node)
                stack.pop()
                stores.pop()

            visit_AsyncFunctionDef = visit_FunctionDef
            visit_ClassDef = visit_FunctionDef

            def visit_Call(self, node):
                func = node.func
                name = (func.attr if isinstance(func, ast.Attribute)
                        else getattr(func, "id", None))
                where = f"{module}:{'.'.join(stack)}"
                if name in _CONFORMS or any(k.arg == "conform"
                                            for k in node.keywords):
                    conformers.add(where)
                if name in _WRITES:
                    owner = (ast.unparse(func.value)
                             if isinstance(func, ast.Attribute) else "")
                    store = name == "write_table" and (
                        owner not in ("", "pq", "parquet")
                        or (not owner and stores and "write_table" in stores[-1]))
                    text = _target(node, name).rstrip("'\")")
                    if not store and not text.endswith(_NOT_PARQUET):
                        writers.add(where)
                self.generic_visit(node)

        Visitor().visit(tree)
    return writers, conformers


def test_every_root_writer_goes_through_conform_root():
    writers, conformers = _scan()
    loose = sorted(w for w in writers if w not in conformers
                   and w not in NOT_ROOT)
    assert not loose, (
        f"{loose} write Parquet without spacr.store_columns.conform_root. "
        f"A table written into the OPS run folder goes through "
        f"spacr.ops_engine._ph_write_root (or conform_root / "
        f"conform_root_schema) and is listed in ROOT_WRITERS; a write "
        f"elsewhere is listed in NOT_ROOT of this file with where it goes.")
    stale = sorted(set(NOT_ROOT) - writers)
    assert not stale, f"{stale} are in NOT_ROOT but write no Parquet"
    assert not set(NOT_ROOT) & conformers


def test_root_writers_lists_exactly_the_conforming_functions():
    _writers, conformers = _scan()
    missing = sorted(conformers - set(ROOT_WRITERS))
    stale = sorted(set(ROOT_WRITERS) - conformers)
    assert not missing, (f"{missing} conform root tables but are not in "
                         f"ROOT_WRITERS of spacr/store_columns.py")
    assert not stale, f"{stale} are in ROOT_WRITERS but conform nothing"
    for writer, tables in ROOT_WRITERS.items():
        for table in tables:
            assert table == "*" or table in ROOT_COLUMNS, (writer, table)


def test_every_root_table_has_a_writer_and_valid_types():
    written = {t for tables in ROOT_WRITERS.values() for t in tables}
    assert set(ROOT_COLUMNS) <= written
    assert set(ROOT_OPEN) <= set(ROOT_COLUMNS)
    for table, columns in ROOT_COLUMNS.items():
        for column, name in columns.items():
            arrow_type(name)
            assert root_type(table, column) == name


def test_a_channel_pattern_types_gain_columns():
    assert root_type("ops_maskpass", "cell_GFP_g") == "double"
    assert root_type("ops_maskpass", "nucleus_DAPI_g") == "double"
    assert root_type("ops_maskpass", "cell_GFP") is None


def test_an_undeclared_column_is_refused_except_in_an_open_table():
    frame = pd.DataFrame({"plate": ["p"], "well": ["A1"], "site": [1],
                          "label": [2], "stray": [0.5]})
    with pytest.raises(ValueError, match="ROOT_COLUMNS"):
        conform_root("ops_fieldcheck", frame, ("plate", "well", "site", "label"))
    assert conform_root("ops_phenotype_cells", frame, ()) is frame
    assert conform_root("ops_maskpass", frame, ("plate", "well", "site", "label")) is frame
    schema = pa.schema([("site", pa.int64()), ("stray", pa.float64())])
    with pytest.raises(ValueError, match="ROOT_COLUMNS"):
        conform_root_schema("ops_field_placements", schema, ("site",))
    assert conform_root_schema("ops_maskpass", schema, ("site",)) is schema


def test_only_the_feature_tables_and_the_mask_pass_are_open():
    assert set(ROOT_OPEN) == {"ops_phenotype_cells", "ops_phenotype_rescued",
                              "ops_maskpass", "ops_guides_tvn", "ops_genes_tvn",
                              "ops_profile"}


def test_an_older_mask_pass_with_an_undeclared_column_survives_a_rescue_rewrite(tmp_path):
    path = tmp_path / "ops_maskpass_A1.parquet"
    pd.DataFrame({
        "plate": ["P1", "P1"], "well": ["A1", "A1"], "site": [1, 2],
        "label": [3, 4], "cell_px": [10.0, 12.0], "nucleus_px": [4.0, 5.0],
        "touches_field_edge": [False, True],
        "nucleus_touches_field_edge": [False, False],
        "legacy_area_um2": [1.5, 2.5],
        "rescue_source_field": pd.Series([None, None], dtype=object)}
    ).to_parquet(path, index=False)
    assert pq.read_schema(path).field("rescue_source_field").type == pa.null()
    ops_engine._ph_append_rescued_maskpass(str(path), "P1", "A1", [
        {"site": 2, "label": 9, "cell_px": 20.0, "nucleus_px": 6.0,
         "source": 1, "source_label": 7}])
    table = pq.read_table(path)
    assert table.num_rows == 3
    assert table.schema.field("legacy_area_um2").type == pa.float64()
    assert table.schema.field("rescue_source_field").type == pa.float64()
    assert _null_columns(path) == []
    frame = table.to_pandas()
    assert frame["legacy_area_um2"].tolist()[:2] == [1.5, 2.5]
    assert frame.loc[2, "rescue_source_field"] == 1.0


def _md5(path):
    return hashlib.md5(pathlib.Path(path).read_bytes()).hexdigest()


def test_a_table_without_all_null_columns_is_written_byte_identical(tmp_path):
    frame = pd.DataFrame({
        "plate": ["p", "p"], "well": ["A1", "A1"], "site": [1, 2],
        "label": [3, 4], "cell_px": [10.0, 12.0], "cell_GFP_g": [1.0, 0.9],
        "touches_field_edge": [False, True],
        "nucleus_touches_field_edge": [False, False]})
    assert conform_root("ops_maskpass", frame,
                        ("plate", "well", "site", "label")) is frame
    plain = write_table(frame, tmp_path / "plain.parquet", canonicalise=False)
    routed = ops_engine._ph_write_root("ops_maskpass", frame,
                                       str(tmp_path / "ops_maskpass_A1.parquet"),
                                       ("plate", "well", "site", "label"))
    assert _md5(plain) == _md5(routed)
    schema = pq.read_schema(routed)
    assert conform_root_schema("ops_maskpass", schema,
                               ("plate", "well", "site", "label")) is schema


def _null_columns(path):
    return [f.name for f in pq.read_schema(path) if pa.types.is_null(f.type)]


def test_an_empty_well_writes_typed_fragments(tmp_path):
    path = ops_engine._ph_collect_fragments(str(tmp_path / "masks"),
                                            str(tmp_path), "A1", [1, 2])
    assert _null_columns(path) == []
    schema = pq.read_schema(path)
    for column, name in ROOT_COLUMNS["ops_nucleus_fragments"].items():
        assert schema.field(column).type == arrow_type(name), column


def test_a_missing_field_ledger_types_its_empty_file_columns(tmp_path):
    ops_engine._ph_record_missing("P1", "A1", str(tmp_path), {3: "unreadable"})
    path = ops_engine._ph_missing_path(str(tmp_path), "A1")
    assert _null_columns(path) == []
    schema = pq.read_schema(path)
    assert schema.field("channel").type == pa.string()
    assert schema.field("path").type == pa.string()
    assert ops_engine._ph_missing_fields(str(tmp_path), "A1") == {3: "unreadable"}
    assert ops_engine._missing_table(str(tmp_path), "A1")["channel"].iloc[0] is None
    assert ops_engine._missing_field_count(str(tmp_path), "A1") == {
        "missing_fields": 1, "missing_files": 0}
    ops_engine._record_missing_rows(str(tmp_path), "A1", [], resolved=[3])
    assert ops_engine._ph_missing_fields(str(tmp_path), "A1") == {}


def test_an_empty_owner_link_conflict_table_is_typed(tmp_path):
    frame = pd.DataFrame({"plate": pd.Series([], dtype=object),
                          "well": pd.Series([], dtype=object),
                          "site": np.empty(0, np.int64),
                          "label": np.empty(0, np.int64),
                          "object_id": np.empty(0, np.int64),
                          "distance": np.empty(0, float),
                          "refined": np.empty(0, np.int64),
                          "component": np.empty(0, np.int64),
                          "is_owner": np.empty(0, bool)})
    path = ops_engine._ph_write_root(
        "ops_owner_link_conflicts", frame,
        str(tmp_path / "ops_owner_link_conflicts_A1.parquet"),
        ops_engine._PH_LINK_CONFLICT_COLUMNS)
    assert _null_columns(path) == []


def test_a_streamed_null_column_takes_its_declared_type():
    schema = pa.schema([("site", pa.int64()), ("label", pa.int64()),
                        ("rescue_source_field", pa.null())])
    out = conform_root_schema("ops_maskpass", schema, ("site", "label"))
    assert out.field("rescue_source_field").type == pa.float64()
    assert out.field("site").type == pa.int64()


def test_the_cell_table_groups_go_through_the_conform_hook(tmp_path):
    parts = []
    for site in (1, 2):
        part = tmp_path / f"site-{site}.parquet"
        pd.DataFrame({"site": [site], "label": [1],
                      "rescue_source_field": pd.Series([None], dtype=object)}
                     ).to_parquet(part, index=False)
        parts.append(str(part))
    target = tmp_path / "ops_phenotype_cells_A1.parquet"
    write_table_from_parts(parts, target, leading={"plate": "P1", "well": "A1"},
                           conform=ops_engine._ph_conform_cells)
    assert pq.read_schema(target).field("rescue_source_field").type == pa.float64()
