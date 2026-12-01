"""Item 1099: a crop set carries a verdict column, so Suggest verdicts works on it as on a legacy set."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent / "data" / "crops_1076"))
import golden_cases as gc  # noqa: E402


@pytest.fixture()
def made(tmp_path):
    from spacr.annotation_dataset import generate_annotation_dataset

    project = gc.project_for("syn", tmp_path)
    report = generate_annotation_dataset({
        "src": str(project), "stream_source": "array", "object_array": "cell",
        "channel_arrays": [0, 1, 2], "mask_dims": {"cell": 3, "nucleus": 4}})
    db = str(project / "measurements" / "measurements.db")
    return project, report["set"], db, report["table"]


def test_suggest_verdicts_write_into_a_crop_set_and_read_back(made):
    from spacr.crop_store import read_crop_set
    from spacr.qt.screens.annotate import SaveWorker
    from spacr.suggest import (SUGGESTION_OFFSET, ensure_verdict_column, fetch_verdicts, judgement_counts,
                               rejected_suggestions, verdict_column)

    project, name, db, table = made
    ids = [r["object_id"] for r in read_crop_set(str(project), name)][:4]
    assert ensure_verdict_column(db, "annotate", png_table=table)
    column = verdict_column("annotate")
    worker = SaveWorker(db, "annotate", table=table)
    worker.start()
    worker.submit({ids[0]: 2 + SUGGESTION_OFFSET, ids[1]: 1, ids[2]: None, ids[3]: 3 + SUGGESTION_OFFSET})
    worker.submit({ids[0]: 2, ids[1]: -1, ids[2]: 1}, column=column)    # confirm / reject / confirm
    worker.stop(wait=True)
    got = fetch_verdicts(db, "annotate", ids, png_table=table)
    assert got == {ids[0]: 2, ids[1]: -1, ids[2]: 1}
    counts = judgement_counts(db, "annotate", png_table=table)
    assert counts == {"left": 2, "confirmed": 2, "rejected": 1}
    assert rejected_suggestions(db, "annotate", png_table=table) == {}      # ids[1] was labelled since
    # a withdrawn judgement is NULL again, and the other columns and rows are untouched
    worker = SaveWorker(db, "annotate", table=table)
    worker.start()
    worker.submit({ids[1]: None}, column=column)
    worker.stop(wait=True)
    assert ids[1] not in fetch_verdicts(db, "annotate", ids, png_table=table)
    rows = {r["object_id"]: r for r in read_crop_set(str(project), name)}
    assert rows[ids[1]]["annotate"] == 1 and rows[ids[0]][column] == 2
    assert len(rows) == 20


def test_a_set_without_judgements_reads_empty(made):
    from spacr.suggest import fetch_verdicts, judgement_counts

    _p, _n, db, table = made
    assert fetch_verdicts(db, "annotate", ["x"], png_table=table) == {}
    assert judgement_counts(db, "annotate", png_table=table) == {"left": 0, "confirmed": 0, "rejected": 0}


def test_the_screen_keeps_the_verdict_column_for_a_crop_set(made, qtbot=None):
    pytest.importorskip("PySide6")
    from spacr.qt.screens import annotate

    src = Path(annotate.__file__).read_text()
    assert "a crop set carries no verdict column" not in src


def test_a_legacy_set_is_unchanged(tmp_path):
    from spacr.suggest import (SUGGESTION_OFFSET, ensure_verdict_column, fetch_verdicts, judgement_counts,
                               verdict_column)

    db = tmp_path / "measurements.db"
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE png_list (png_path TEXT, annotate INTEGER)')
    con.executemany("INSERT INTO png_list VALUES (?, ?)", [("a", 2 + SUGGESTION_OFFSET), ("b", None)])
    con.commit()
    con.close()
    assert ensure_verdict_column(str(db), "annotate")
    con = sqlite3.connect(db)
    con.execute(f'UPDATE png_list SET "{verdict_column("annotate")}" = -2 WHERE png_path = "b"')
    con.commit()
    con.close()
    assert fetch_verdicts(str(db), "annotate", ["a", "b"]) == {"b": -2}
    assert judgement_counts(str(db), "annotate") == {"left": 1, "confirmed": 0, "rejected": 1}
