"""``fill_key_column`` keeps a part written before item 1148 exactly as it was.

``spacr store backfill-mitotic`` on a plate written before item 1148 raised
"cell part: the columns or rows changed" and rolled back: the rewrite went
through :class:`spacr.store.WellWriter`, which derives ``field`` (from
``fieldID``) and ``object_key`` when a batch lacks them, so the rewritten
part gained a column the old part never held, and the column-by-column
check refused it. The check was right; the rewrite was wrong.

Checked: a part with ``fieldID`` and ``object_key`` but no ``field`` (the
real plate B layout), and a part with neither, are filled with their exact
column set, order and row count, only the filled column changes, and a read
through :func:`spacr.store.open` still gives ``field`` and ``object_key``
through the read aliases; a part written after item 1148 (``field`` derived
after ``plate`` and ``well``) is filled as before.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store                                            # noqa: E402
from spacr.ops_run_infra import integer_cell_key                  # noqa: E402

PLATE, WELL, ROWS = "P1", "B02", 30


def _frame(with_key: bool):
    """One well of cells; ``mitotic`` null in every row, as before item 1136."""
    label = np.arange(1, ROWS + 1, dtype=np.int64)
    site = np.repeat([1, 2, 3], ROWS // 3)
    frame = pd.DataFrame({"rowID": np.full(ROWS, 2, np.int64),
                          "columnID": np.full(ROWS, 2, np.int64),
                          "fieldID": [f"f{s}" for s in site],
                          "object_label": label})
    if with_key:
        frame["object_key"] = integer_cell_key(2, 2, site, label)
    frame["mitotic"] = np.full(ROWS, np.nan, np.float32)
    frame["nucleus_area"] = np.linspace(100, 400, ROWS).astype(np.float32)
    return frame


def _write(project, frame, monkeypatch, suppress):
    """Write and register one cell part; ``suppress`` names derivations an older writer lacked."""
    real = store._derived_column
    with monkeypatch.context() as patch:
        patch.setattr(store, "_derived_column", lambda name, data: (
            None if name in suppress else real(name, data)))
        keys = [c for c in ("object_key", "fieldID", "object_label",
                            "mitotic") if c in frame.columns]
        with store.writer(project, "cell", plate=PLATE, well=WELL,
                          key_columns=keys,
                          sort_by=["object_label"]) as out:
            out.append(frame)
    store.register(project)


def _part(project):
    """The registered ``cell`` part as an Arrow table."""
    with store.open(project, verify="none") as opened:
        paths = [f["path"] for f in opened._files
                 if f["table_name"] == "cell" and f["kind"] == "parquet"]
    assert len(paths) == 1
    return pq.read_table(os.path.join(project, paths[0]))


def _calls(_part_info, keys):
    """A mitotic call for every row: 1 for every fifth label, else 0."""
    return (keys["object_label"].to_numpy() % 5 == 0).astype(float)


CASES = {
    "object_key, no field (plate B)": (True, {"field"}, ["plate", "well"]),
    "neither field nor object_key": (False, {"field", "object_key"},
                                     ["plate", "well"]),
    "written after 1148": (True, set(), ["plate", "well", "field"]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_fill_keeps_the_part_column_set_and_order(tmp_path, monkeypatch, case):
    with_key, suppress, tail = CASES[case]
    project = str(tmp_path / "measurements")
    frame = _frame(with_key)
    _write(project, frame, monkeypatch, suppress)
    old = _part(project)
    assert old.column_names[-len(tail):] == tail
    assert ("field" in old.column_names) == ("field" not in suppress)
    assert ("object_key" in old.column_names) == with_key

    report = store.fill_key_column(project, "mitotic", _calls,
                                   tables=["cell"], dry_run=False)
    assert report["filled"] == ROWS and report["still_null"] == 0
    assert report["registered"] is not None

    new = _part(project)
    assert new.column_names == old.column_names
    assert new.num_rows == old.num_rows
    assert new.schema.field("mitotic").type == old.schema.field("mitotic").type
    for name in old.column_names:
        if name != "mitotic":
            assert new.column(name).type == old.column(name).type, name
            assert new.column(name).equals(old.column(name)), name
    expected = _calls(None, frame)
    assert new.column("mitotic").to_pandas().to_numpy(float).tolist() == \
        expected.tolist()

    with store.open(project, verify="full") as opened:
        got = opened.query(table="cell").sort_values("object_label")
    assert got["mitotic"].notna().all()
    assert got["field"].notna().all()
    assert got["field"].astype(int).tolist() == \
        [int(f[1:]) for f in frame["fieldID"]]
    assert got["object_key"].notna().all()
    assert got["object_key"].astype(np.int64).tolist() == integer_cell_key(
        2, 2, np.repeat([1, 2, 3], ROWS // 3),
        frame["object_label"].to_numpy()).tolist()


def test_a_writer_refuses_a_column_it_does_not_derive(tmp_path):
    with pytest.raises(store.StoreError, match="derives no column"):
        store.WellWriter(str(tmp_path), "cell", plate=PLATE, well=WELL,
                         derives_columns=["gene"])


def test_a_plain_writer_still_derives_field_and_object_key(tmp_path):
    project = str(tmp_path / "measurements")
    frame = _frame(with_key=False)
    with store.writer(project, "cell", plate=PLATE, well=WELL) as out:
        out.append(frame)
    store.register(project)
    names = _part(project).column_names
    assert names[-4:] == ["plate", "well", "field", "object_key"]
