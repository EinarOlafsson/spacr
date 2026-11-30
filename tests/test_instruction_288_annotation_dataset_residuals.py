"""Direct checks for the current :mod:`spacr.annotation_dataset` residuals."""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

import spacr.annotation_dataset as module


def test_empty_selections_and_path_lists_stay_empty():
    """An empty request returns the public empty shapes, not invented rows."""
    assert module.filter_selection(None, {}) is None
    assert list(module.png_list_frame(None, []).columns) == list(
        module.PNG_LIST_COLUMNS
    )


def test_an_explicit_well_column_is_the_filter_key():
    """A stream that already names wells need not carry row/column columns."""
    selection = pd.DataFrame({"well": ["A01", "A02"], "objectID": [1, 2]})

    kept = module.filter_selection(selection, {"wells": ["A02"]})

    assert kept.to_dict("records") == [{"well": "A02", "objectID": 2}]


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_a_failed_reservation_rolls_back_and_preserves_the_cause(
    monkeypatch, rollback_fails
):
    """Reservation failure closes the connection even if rollback also fails."""
    class Connection:
        closed = False

        def execute(self, statement):
            if statement.startswith("CREATE TABLE"):
                raise RuntimeError("create failed")
            if statement == "ROLLBACK" and rollback_fails:
                raise sqlite3.Error("rollback failed")
            return self

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(module, "connect_database", lambda _path: connection)
    monkeypatch.setattr(module, "next_png_table", lambda _connection: "png_list")

    with pytest.raises(RuntimeError, match="create failed"):
        module.reserve_png_table("measurements.db")

    assert connection.closed


def test_a_failed_write_preserves_its_cause_when_rollback_also_fails(monkeypatch):
    """A secondary SQLite rollback error must not replace the write failure."""
    class Connection:
        closed = False

        def execute(self, statement):
            if statement == "ROLLBACK":
                raise sqlite3.Error("rollback failed")
            return self

        def executemany(self, _statement, _rows):
            raise RuntimeError("insert failed")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(module, "connect_database", lambda _path: connection)

    with pytest.raises(RuntimeError, match="insert failed"):
        module.write_png_list(
            "measurements.db",
            pd.DataFrame(columns=module.PNG_LIST_COLUMNS),
            table="png_list",
        )

    assert connection.closed


def test_a_run_that_finds_no_object_writes_no_set_and_says_so(tmp_path):
    """Item 1076: nothing is reserved any more; a run whose objects are all missing leaves no set."""
    from spacr.crop_store import crop_set_names

    (tmp_path / "merged").mkdir()
    np.save(tmp_path / "merged" / "plate1_A01_1_1.npy", np.zeros((8, 8, 4), np.uint16))
    with pytest.raises(FileNotFoundError):
        module.generate_annotation_dataset({"src": str(tmp_path), "stream_source": "array"})
    assert crop_set_names(str(tmp_path)) == []


def test_database_object_reader_distinguishes_missing_files_and_other_errors(
    monkeypatch, tmp_path
):
    """An absent table is optional, but an unrelated reader error propagates."""
    assert module.read_objects_from_database(tmp_path / "absent.db", "cell") is None

    monkeypatch.setattr(module.os.path, "isfile", lambda _path: True)
    monkeypatch.setattr(
        module,
        "read_database",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad rows")),
    )

    with pytest.raises(ValueError, match="bad rows"):
        module.read_objects_from_database("present.db", "cell")
