"""Item 1211: a crop set write may empty a column only where the rows it replaces or edits held the values.

``write_crop_set`` replaces a named set's rows; ``annotate_crop_set`` with
``None`` withdraws a label or verdict. Both may leave a column all-null in a
well. A write that empties a column whose values sit in rows it neither
replaces nor edits still raises :class:`spacr.store.NulledColumnError`.
"""
from __future__ import annotations

import os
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
    return str(project), report["set"]


def _one_per_well(project, name):
    from spacr.crop_store import read_crop_set

    seen = {}
    for row in read_crop_set(project, name):
        seen.setdefault((row["plate"], row["well"]), row["crop_key"])
    return seen


def test_withdrawing_the_last_label_and_verdict_of_a_well_is_stored(made):
    from spacr.crop_store import annotate_crop_set, crop_set_column

    project, name = made
    key = next(iter(_one_per_well(project, name).values()))
    assert annotate_crop_set(project, name, {key: 2}) == 1
    assert annotate_crop_set(project, name, {key: -1}, "annotate_verdict") == 1
    assert annotate_crop_set(project, name, {key: None}) == 1
    assert annotate_crop_set(project, name, {key: None}, "annotate_verdict") == 1
    assert key not in crop_set_column(project, name, "annotate")
    assert key not in crop_set_column(project, name, "annotate_verdict")


def test_rewriting_a_set_drops_its_own_labels_and_keeps_another_sets(made):
    from spacr.crop_store import (annotate_crop_set, crop_set_column, read_crop_set,
                                  write_crop_set)

    project, name = made
    rows = read_crop_set(project, name)
    write_crop_set(project, "copy", rows, rows[0]["geometry"])
    key = rows[0]["crop_key"]
    annotate_crop_set(project, name, {key: 4})
    annotate_crop_set(project, "copy", {key: 6})
    write_crop_set(project, name, [{**r, "annotate": None} for r in rows], rows[0]["geometry"])
    assert key not in crop_set_column(project, name, "annotate")
    assert crop_set_column(project, "copy", "annotate") == {key: 6}


def test_a_write_that_drops_a_label_it_does_not_edit_raises(made):
    from spacr import crop_store
    from spacr.store import NulledColumnError

    project, name = made
    key = next(iter(_one_per_well(project, name).values()))
    crop_store.annotate_crop_set(project, name, {key: 3})
    before = crop_store._set_rows(project)
    wells = {(str(r["plate"]), str(r["well"])) for r in before}
    lost = [{**r, "annotate": None} for r in before]
    other = {str(k) for k in _one_per_well(project, name).values()} - {key}
    edited = (lambda r: str(r["crop_key"]) in other)
    assert crop_store._cleared_columns(before, edited, wells) == ()
    with pytest.raises(NulledColumnError, match="annotate"):
        crop_store._store_set_rows(project, wells, lost,
                                   allow_nulled=crop_store._cleared_columns(before, edited, wells))
    assert crop_store.crop_set_column(project, name, "annotate") == {key: 3}
