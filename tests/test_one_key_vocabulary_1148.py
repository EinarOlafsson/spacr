"""Item 1148: one name, one key, one type in every store table, OPS and Measure alike.

Before, ``object_id`` was an INTEGER in the cell and nucleus tables (the OPS
sequencing id) and a STRING in ``crop_index`` (the crop key, the integer
being ``ops_object_id``), and the field was ``fieldID`` ``'f0'`` in the
tables but ``field`` ``0`` in ``crop_index``, so a join of a table to the
crop index on ``object_id`` returned nothing.

Now (schema 1154, :data:`spacr.store.CANONICAL_KEYS`): ``object_key``
(BIGINT) names one object in every object table and in ``crop_index``;
``object_id`` is the BIGINT sequencing id wherever it occurs; ``crop_key``
(VARCHAR) is the crop key; ``field`` is INTEGER in every table. A small
store is built through the OPS writers and another through the Measure
writers, and every object table joins ``crop_index`` on
``(plate, field, object_key)`` with matches. A store written before
1154 reads under the same names through the store read alias.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import store  # noqa: E402

#: The DuckDB type every canonical key has wherever it occurs.
TYPES = {"object_key": "BIGINT", "object_id": "BIGINT", "crop_key": "VARCHAR",
         "field": "INTEGER"}


def _types(opened, table):
    """``{column: DuckDB type}`` of one view of an open store."""
    opened._build([table])  # item 1149: a view is made on first use
    return {r[0]: str(r[1]).upper() for r in opened._conn.execute(
        f'DESCRIBE SELECT * FROM "{table}"').fetchall()}


def _check_vocabulary(opened):
    """Every canonical key has one type in every table that holds it; ``crop_index`` holds them all."""
    seen = {}
    for table in opened.tables():
        if table == store.CROP_ALIAS or table.endswith("_labeled"):
            continue  # the legacy ssCell_Crops view keeps its legacy shape
        for column, kind in _types(opened, table).items():
            if column in TYPES:
                seen.setdefault(column, set()).add((table, kind))
                assert kind == TYPES[column], (table, column, kind)
    crop = _types(opened, "crop_index")
    assert {"object_key", "object_id", "crop_key", "field"} <= set(crop)
    assert "ops_object_id" not in crop
    return seen


def _joins(opened, tables):
    """``{table: rows joined to crop_index on plate, field and object_key}``.

    ``object_key`` holds the row and column, so the well is not joined on:
    Measure partitions its tables by ``r<row>c<col>`` and the crop index by
    the well name.
    """
    out = {}
    for table in tables:
        out[table] = opened.sql(
            f'SELECT count(*) AS n FROM "{table}" t JOIN crop_index c '
            "ON t.plate = c.plate AND t.field = c.field "
            "AND t.object_key = c.object_key AND c.object_type = ?",
            [table])["n"].iloc[0]
    return out


@pytest.fixture
def measure_store(tmp_path):
    """A Measure project: tables and crop index written by Measure (crops saved)."""
    from spacr.measure import measure_crop
    from tests.test_crop_store_or_stream_0aj import _project, _settings

    _project(tmp_path)
    measure_crop(_settings(tmp_path, save_png=True))
    return tmp_path / "measurements"


def _check_object_join(opened, cytoplasm):
    """The cell_nucleus view: non-empty, one row per cell, nucleus (and cytoplasm) features beside the cell ones."""
    joined = opened.cell_nucleus()
    assert store.OBJECT_JOIN not in opened.tables()  # a view, listed nowhere
    cells = opened.query(table="cell")
    assert len(joined) > 0
    keys = ["plate", "field", "object_key"]
    assert not joined.duplicated(keys).any()
    assert len(joined) <= len(cells)
    assert any(c.startswith("nucleus_") for c in joined.columns)
    assert any(c.startswith("cell_") for c in joined.columns)
    if cytoplasm:
        assert any(c.startswith("cytoplasm_") for c in joined.columns)
    nuclei = opened.query(table="nucleus")
    pairs = joined[keys].merge(nuclei[keys], on=keys)
    assert len(pairs) == len(joined)  # 1:1 with the nucleus table
    return joined


def test_measure_tables_join_the_crop_index_on_the_one_key(measure_store):
    with store.open(str(measure_store)) as opened:
        _check_vocabulary(opened)
        _check_object_join(opened, cytoplasm="cytoplasm" in opened.tables())
        joined = _joins(opened, [t for t in ("cell", "nucleus") if t in opened.tables()])
        index = opened.query(table="crop_index")
    assert joined and all(n > 0 for n in joined.values()), joined
    assert index["object_id"].isna().all()  # Measure objects have no sequencing id
    assert index["crop_key"].notna().all() and index["crop_key"].is_unique


@pytest.fixture
def ops_store(tmp_path, models):
    """An OPS run end to end (phenotype, merge, tables, crops) into one store.

    It asks for ``models`` itself: the CPU Cellpose stand-in must be in place
    before the run segments. As a second test argument it was set up after
    this fixture had already loaded the real cpsam_v2 weights, so a runner
    without them errored (cired8).
    """
    from spacr import ops_engine
    from spacr.tabular import read_table
    from tests import test_ops_phenotype_run_v2 as fixture

    root = tmp_path / "ops"
    root.mkdir()
    sites = (1, 2, 10)
    run = root / "run"
    settings = {**fixture.SETTINGS, "dst_root": str(run),
                "phenotype_source": str(root / "tiles"),
                "ops_design": str(root / "design.csv"), "ops_merged_root": str(run),
                "ops_crop_masks": False, "ops_crop_control_fraction": 0.0,
                "ops_ph_measure_gpu": False, "ops_ph_image_format": "ome-zarr",
                "ops_crop_image_format": "ome-zarr"}
    fixture._write_tiles(root / "tiles", sites=sites)
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=sites)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    cells = read_table(ops_engine._ph_cells_path(str(run), "A1"), canonicalise=False,
                       report=None)
    fixture._sequencing(db, root, cells)
    report = ops_engine.run_ops(settings, phases=fixture.FULL)
    return report["ph_tables"]["store"]


models = pytest.fixture(lambda: None)
try:  # the CPU Cellpose stand-in of the OPS phenotype fixtures
    from tests.test_ops_phenotype_run_v2 import models  # noqa: F811
except ImportError:  # pragma: no cover
    pass


def test_ops_tables_join_the_crop_index_on_the_one_key(ops_store):
    with store.open(str(ops_store)) as opened:
        seen = _check_vocabulary(opened)
        _check_object_join(opened, cytoplasm=True)
        joined = _joins(opened, ["cell"])
        linked = opened.sql(
            "SELECT count(*) AS n FROM cell t JOIN crop_index c "
            "ON t.plate = c.plate AND t.well = c.well AND t.object_id = c.object_id "
            "AND t.field = c.field")["n"].iloc[0]
    assert joined["cell"] > 0
    assert linked > 0  # the sequencing id is one integer key too
    assert {kind for _t, kind in seen["object_id"]} == {"BIGINT"}


def test_a_store_written_before_1008_reads_under_the_new_names(tmp_path):
    """The read alias: an old crop_index part (text object_id, ops_object_id) and a table without field."""
    from spacr.crop_store import crop_rows

    project = tmp_path / "measurements"
    old_index = pd.DataFrame({
        "object_id": ["P1_r1_c1_f2_o5", "P1_A01_2_cell_6"],
        "ops_object_id": pd.array([499355, None], dtype="Int64"),
        "object_type": ["cell", "cell"], "row": ["A", "A"], "column": [1, 1],
        "field": pd.array([2, 2], dtype="Int64"), "object_label": [5, 6],
        "offset": [0, 1]})
    cells = pd.DataFrame({"object_key": [0, 0], "fieldID": ["f2", "f2"],
                          "object_label": [5, 6], "object_id": [499355, -1]})
    from spacr.ops_run_infra import integer_cell_key

    cells["object_key"] = integer_cell_key(1, 1, 2, cells["object_label"].to_numpy())
    for table, frame in (("crop_index", old_index), ("cell", cells)):
        with store.writer(str(project), table, plate="P1", well="A01") as writer:
            frame = frame.copy()
            if table == "cell":
                writer.append(frame)
            else:
                writer.append(frame)
    store.register(str(project))
    # Rewrite the cell part without its field column, as written before 1154.
    import pyarrow.parquet as pq

    for here, _dirs, names in os.walk(project / "tables" / "cell"):
        for name in names:
            if name.endswith(".parquet"):
                path = os.path.join(here, name)
                table = pq.read_table(path)
                if "field" in table.column_names:
                    pq.write_table(table.drop_columns(["field"]), path)
    with store.open(str(project), verify="none") as opened:
        _check_vocabulary(opened)
        index = opened.query(table="crop_index").sort_values("object_label")
        assert index["crop_key"].tolist() == ["P1_r1_c1_f2_o5", "P1_A01_2_cell_6"]
        assert index["object_id"].tolist()[0] == 499355 and pd.isna(index["object_id"].tolist()[1])
        assert index["object_key"].tolist() == cells["object_key"].tolist()
        joined = _joins(opened, ["cell"])["cell"]
        legacy = opened.query(table="ssCell_Crops")
    assert joined == 2
    assert set(legacy["object_id"]) == {"P1_r1_c1_f2_o5", "P1_A01_2_cell_6"}
    assert "ops_object_id" in legacy.columns
    found = crop_rows(tmp_path, ["P1_A01_2_cell_6"])
    assert [r["object_label"] for r in found] == [6]
    assert np.isnan(float(found[0]["object_id"] if found[0]["object_id"] is not None else np.nan))


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
