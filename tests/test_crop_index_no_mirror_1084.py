"""Item 1084: the crop index is written once, as ``crop_index``; no ``ssCell_Crops`` mirror.

A store project answers the old ``ssCell_Crops`` name with a view of the
index, annotations go through the edit log, and a legacy SQLite project that
holds a real ``ssCell_Crops`` table is still read.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import store  # noqa: E402
from spacr.crop_store import (CROP_INDEX_TABLE, CropPoolWriter, _read_crop_index,  # noqa: E402
                              _write_crop_index, cut_crops)


def _rows(project):
    image = np.arange(2 * 50 * 50, dtype=np.uint16).reshape(2, 50, 50)
    labels = np.zeros((50, 50), np.int32)
    labels[4:20, 6:26] = 1
    labels[28:46, 30:48] = 2
    writer = CropPoolWriter(project, "plate1", "A01", "cell", 2)
    writer.add(cut_crops(image, labels, margin=2), field=1)
    return pd.DataFrame(writer.commit()["rows"])


@pytest.fixture
def store_project(tmp_path):
    rows = _rows(tmp_path)
    db = tmp_path / "measurements" / "measurements.db"
    db.parent.mkdir()
    _write_crop_index(db, rows, project=tmp_path)
    return tmp_path, rows


def test_a_store_project_has_crop_index_and_no_ssCell_Crops_table(store_project):
    project, rows = store_project
    with store.open(str(project / "measurements")) as opened:
        stored = {f["table_name"] for f in opened._files}
    assert CROP_INDEX_TABLE in stored and "ssCell_Crops" not in stored
    assert not (project / "measurements" / "measurements.db").exists()
    assert set(_read_crop_index(project)["crop_key"]) == set(rows["crop_key"])


def test_old_readers_see_the_index_under_the_old_name(store_project):
    from spacr.database_concurrency import connect

    project, rows = store_project
    with connect(str(project / "measurements" / "measurements.db"), readonly=True) as conn:
        found = pd.read_sql('SELECT * FROM "ssCell_Crops"', conn)
    # Item 1148: the legacy name keeps its legacy shape, object_id the text crop key.
    assert set(found["object_id"]) == set(rows["crop_key"])
    assert {"crop_store", "crop_index"} <= set(found.columns)


def test_annotate_lists_annotates_and_reads_back_from_the_index(store_project):
    from spacr.qt import annotate_engine as engine

    project, rows = store_project
    db = str(project / "measurements" / "measurements.db")
    engine.ensure_annotation_column(db, "annotation", table="ssCell_Crops")
    ids = sorted(rows["crop_key"])
    store.edit(db, [{"key": ids[0], "value": 1}, {"key": ids[1], "value": 2}],
               kind="annotation", source="annotator", table="ssCell_Crops",
               column="annotation")
    assert dict(engine.class_counts(db, "annotation", table="ssCell_Crops")) == {1: 1, 2: 1}
    with store.open(str(project / "measurements")) as opened:
        labeled = opened.query(table="ssCell_Crops_labeled")
        assert "ssCell_Crops" not in {f["table_name"] for f in opened._files}
    assert labeled.set_index("object_id")["annotation"].to_dict() == {ids[0]: 1, ids[1]: 2}


def test_a_legacy_sqlite_project_with_ssCell_Crops_still_opens(tmp_path):
    from spacr.tabular import read_database

    rows = _rows(tmp_path)
    (tmp_path / "measurements").mkdir()
    db = tmp_path / "measurements" / "measurements.db"
    with sqlite3.connect(db) as conn:
        rows.to_sql("ssCell_Crops", conn, index=False)
    frame = read_database(str(db), "ssCell_Crops", canonicalise=False, report=None,
                          migrate=False, read_only=True)[0]
    assert set(frame["crop_key"]) == set(rows["crop_key"])
    assert set(_read_crop_index(tmp_path)["crop_key"]) == set(rows["crop_key"])
