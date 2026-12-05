"""Item 1095: crops are tied to their own object, and the mask plane is named.

Two bugs: the annotation table was lined up with the selection by position
(`head(len(written))`), so one failed crop moved every later row onto the
wrong cell; and `stream` cut by the LAST plane instead of the plane the screen
names in `mask_dims`.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3

import numpy as np
import pandas as pd

from spacr import stream_dataset as sd


def test_a_failed_crop_does_not_shift_later_rows_onto_other_cells(tmp_path, monkeypatch):
    """Object 2 of 5 fails to cut: the other four rows keep their own ids and their box cuts their own object."""
    from spacr import crop_store
    from spacr.annotation_dataset import generate_annotation_dataset
    from spacr.crop_store import read_crop_set, read_crops

    (tmp_path / "merged").mkdir()
    (tmp_path / "measurements").mkdir()
    stack = np.zeros((40, 40, 4), dtype=np.uint16)
    stack[..., 0] = 500
    for n in range(1, 6):
        stack[4 * n:4 * n + 3, 4 * n:4 * n + 3, 3] = n
        stack[4 * n:4 * n + 3, 4 * n:4 * n + 3, 0] = 1000 + n    # the pixels name their object
    np.save(tmp_path / "merged" / "plate1_A01_1_1.npy", stack)
    from spacr.crops import MERGED_LAYOUT_SIDECAR

    (tmp_path / "merged" / MERGED_LAYOUT_SIDECAR).write_text(json.dumps({
        "version": 1, "intensity_channels": [0, 1, 2], "mask_plane_order": ["cell"],
        "mask_dims": {"cell": 3}}))

    real = crop_store.cut_objects

    def flaky(*args, **kwargs):
        return (c for c in real(*args, **kwargs) if c["object_label"] != 2)   # object 2 fails

    monkeypatch.setattr(crop_store, "cut_objects", flaky)
    report = generate_annotation_dataset({
        "src": str(tmp_path), "stream_source": "array",
        "object_array": "cell", "channel_arrays": [0, 1, 2],
        "mask_dims": {"cell": 3}})

    rows = read_crop_set(str(tmp_path), report["set"])
    assert sorted(int(r["object_label"]) for r in rows) == [1, 3, 4, 5] and report["missing"] == 1
    for row in rows:
        n = int(row["object_label"])
        assert row["crop_key"].endswith(f"_cell_{n}"), row   # item 1148: the text key is crop_key
        pixels, mask = read_crops(str(tmp_path), [row])[0]
        assert int(pixels[0].max()) == 1000 + n and int(mask.sum()) == 9, row   # the box cuts that object


def test_an_unsorted_selection_with_an_early_missing_field_pairs_each_crop_with_its_row(
        tmp_path):
    """No failure needed: stream writes field by field in sorted order while the
    selection keeps its own order, and the first field's stack is missing."""
    folder = tmp_path / "merged"
    folder.mkdir()
    for field in (1, 2, 3):
        stack = np.zeros((30, 30, 2), dtype=np.int32)
        stack[..., 0] = 100 * field             # field marker in the channel plane
        for n in range(1, 4):
            stack[6 * n:6 * n + 4, 6 * n:6 * n + 4, 1] = n
        np.save(folder / f"plate1_A01_{field}_1.npy", stack)
    built = sd.selection_from_arrays(str(folder), mask_dims={"cell": 1})
    (folder / "plate1_A01_1_1.npy").unlink()    # the first field goes missing
    selection = built.sample(frac=1, random_state=7).reset_index(drop=True)
    stems = [sd._stem_of(row) for _, row in selection.iterrows()]
    assert stems != sorted(stems)                # really unsorted
    written = []
    report = sd.stream(selection, str(folder), str(tmp_path / "out"),
                       mask_dims={"cell": 1}, channel_arrays=[0],
                       write=lambda path, crop: written.append((path, np.asarray(crop))))
    pairs = list(zip(report["written_rows"], written))
    assert len(pairs) == 6 and report["missing"] >= 3
    for index, (path, crop) in pairs:
        stem = sd._stem_of(selection.loc[index])
        field = int(stem.split("_")[2])
        assert field in (2, 3), stem
        # the crop pixels carry the field marker of the row it is paired with
        assert int(crop.max()) == 100 * field, (index, stem, path)


def test_stream_cuts_by_the_mask_dims_plane_not_the_last(tmp_path):
    """The mask sits on plane 1; the last plane holds something else."""
    folder = tmp_path / "merged"
    folder.mkdir()
    stack = np.zeros((20, 20, 3), dtype=np.int32)
    stack[2:6, 2:6, 1] = 1
    stack[8:12, 8:12, 1] = 2
    stack[14:18, 14:18, 2] = 9            # decoy on the last plane
    np.save(folder / "plate1_A01_1_1.npy", stack)

    table = sd.selection_from_arrays(str(folder), mask_dims={"cell": 1})
    assert sorted(table["objectID"].astype(str)) == ["1", "2"]
    got = []
    report = sd.stream(table, str(folder), str(tmp_path / "out"),
                       mask_dims={"cell": 1}, channel_arrays=[0],
                       write=lambda path, crop: got.append(np.asarray(crop)))
    assert report["written"] == 2 and report["missing"] == 0
    assert len(got) == 2
