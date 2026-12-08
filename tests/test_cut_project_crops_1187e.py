"""Item 1187e: ``spacr crops --fields`` reads only the rows of the fields asked for.

On the real two-field OPS run of item 1187, the per-copy cell table is
rewritten with one row group per field: a cut of field 1 then reads only the
row group of field 1 (the footer statistics of ``site`` rule the other out)
and only ``site`` and ``label``, and writes the same crops and rows as the
same cut from the one-row-group table.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("zarr")

from spacr import crops as crops_module  # noqa: E402
from spacr import ops_engine  # noqa: E402
from spacr.crop_store import class_dir, read_crops  # noqa: E402
from tests import test_cut_project_crops_1187 as base  # noqa: E402

models = base.models


def _split_by_site(path):
    """Rewrite a cell table with one row group per field, rows and schema unchanged."""
    table = pq.read_table(path)
    sites = table.column("site").to_numpy()
    assert np.all(np.diff(sites) >= 0)
    with pq.ParquetWriter(path, table.schema) as writer:
        for site in np.unique(sites):
            rows = np.flatnonzero(sites == site)
            writer.write_table(table.slice(int(rows[0]), len(rows)))
    assert pq.ParquetFile(path).num_row_groups == len(np.unique(sites))


def _cut(root):
    """Cut field 1 of A1 and return its crop files, rows and the done record."""
    crops_module.cut_project_crops(root / "run", fields=[1])
    done = json.loads((class_dir(root / "nas", base.fixture.PLATE, "A1", "cell")
                       / "CROPS_DONE.json").read_text())
    return base._crop_files(root), base._rows(root), done


def test_a_fields_cut_reads_only_the_row_groups_of_those_fields(tmp_path, models, monkeypatch):
    """Field 1 reads one of two row groups, two columns, and writes what the one-group table gave."""
    root = tmp_path / "p"
    _settings, report = base._build(root, False)
    phase_rows = base._rows(root)
    files, rows, done = _cut(root)
    assert {int(r["site"]) for r in rows} == {1} and done["crops"] == 4
    assert done["counts_scope"] == "cut" and done["fields"] == [1]

    cells = ops_engine._ph_cells_path(str(root / "run"), "A1")
    total = pq.ParquetFile(cells).metadata.num_rows
    _split_by_site(cells)
    base._forget(root)
    reads = []
    real = pq.ParquetFile.read_row_group

    def spy(self, group, *args, **kwargs):
        """Record each row group read, its columns and rows."""
        table = real(self, group, *args, **kwargs)
        reads.append((group, tuple(table.column_names), table.num_rows))
        return table

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    again_files, again_rows, again_done = _cut(root)
    monkeypatch.undo()
    of_cells = [r for r in reads if set(r[1]) <= {"site", "label"}]
    assert [(g, c) for g, c, _n in of_cells] == [(1, ("site", "label"))]
    assert of_cells[0][2] < total
    assert again_files == files and again_rows == rows and again_done == done
    phase = [r for r in phase_rows if int(r["site"]) == 1]
    assert base._identity(again_rows) == base._identity(phase)
    for (image, _m), (expected, _e) in zip(read_crops(str(root / "nas"), again_rows),
                                           read_crops(str(root / "nas"), rows)):
        assert np.array_equal(image, expected)
    assert report["ph_crops"]["wells"]["A1"]["crops"] == 8
    whole = report["ph_crops"]["wells"]["A1"]
    assert whole["counts_scope"] == "well" and whole["cut_fields"] is None
    full = crops_module.cut_project_crops(root / "run")["wells"]["A1"]
    assert full["counts_scope"] == "well" and full["cut_fields"] is None
    done_full = json.loads((class_dir(root / "nas", base.fixture.PLATE, "A1", "cell")
                            / "CROPS_DONE.json").read_text())
    assert done_full["counts_scope"] == "well" and done_full["fields"] is None
    assert done_full["owned_cells"] > again_done["owned_cells"]


def test_the_site_filter_gives_the_same_rows_as_reading_all_and_selecting(tmp_path):
    """The reader with sites equals the whole read narrowed to those sites, in order."""
    import pandas as pd
    import pyarrow as pa

    frame = pd.DataFrame({"site": np.repeat([3, 5, 9, 12], 50), "label": np.arange(200),
                          "cell_x": np.random.default_rng(0).normal(size=200)})
    path = tmp_path / "cells.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=50)
    whole = ops_engine._ph_read_cell_parts([str(path)], ["site", "label"])
    some = ops_engine._ph_read_cell_parts([str(path)], ["label"], sites=[5, 12])
    expected = whole[whole["site"].isin([5, 12])][["label"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(some.reset_index(drop=True), expected)
    reader = pq.ParquetFile(path)
    assert ops_engine._ph_site_row_groups(reader, [5, 12]) == [1, 3]
    assert ops_engine._ph_site_row_groups(reader, [4]) == []
    assert ops_engine._ph_site_row_groups(reader, None) == [0, 1, 2, 3]
    none = ops_engine._ph_read_cell_parts([str(path)], ["label"], sites=[4])
    assert len(none) == 0 and list(none.columns) == ["label"]
    with pytest.raises(ValueError, match="no site column"):
        bare = tmp_path / "bare.parquet"
        pq.write_table(pa.table({"label": [1]}), bare)
        ops_engine._ph_read_cell_parts([str(bare)], ["label"], sites=[1])
