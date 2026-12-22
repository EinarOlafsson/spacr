"""Item 1077 S5: the objects-phase resume windows are plate-store ledger fields.

Test 3 (objects part) of the 1077 design: a run killed after window k resumes
from the ledger to the same tables, writes no ``.npz``, and a folder that an
older spaCR left with ``objects_windows`` npz files still resumes.
"""
import json
import os
import pathlib
import random
import shutil

import numpy as np
import pytest

pytest.importorskip("zarr")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine  # noqa: E402
from spacr.project_layout import Layout  # noqa: E402
from tests.test_ops_objects_resume_958 import (  # noqa: E402,F401
    _CountingModel, _Stop, _run, _tables, reference, stitched)


def _ledger(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _npz(folder):
    return [p for p in folder.rglob("*.npz")]


def test_a_killed_well_resumes_from_the_ledger_with_no_npz(
        stitched, reference, tmp_path, monkeypatch):
    """Kill after window k: k committed fields with a key; resume equals a full run."""
    tables, segmented = reference
    stop = random.Random(1077).randrange(1, segmented)
    with pytest.raises(_Stop):
        _run(stitched, tmp_path, monkeypatch, model=_CountingModel(stop),
             ops_store_raw_masks=False)  # item 1139: raw masks on by default
    store = tmp_path / "objects_windows" / "A1.ome.zarr"
    entries = _ledger(store / "spacr_commits.jsonl")
    assert len(entries) == stop
    assert all(e["window_key"] and "gain" in e and "area" in e and e["labels"] == ["nuclei_raw"]
               for e in entries)
    assert not _npz(tmp_path)
    result, model = _run(stitched, tmp_path, monkeypatch,
                         ops_store_raw_masks=False)
    assert model.calls == segmented - stop
    resumed = result["wells"]["A1"]["objects"]["windows_resumed"]
    assert (resumed["reused"], resumed["computed"]) == (stop, segmented - stop)
    assert _tables(tmp_path) == tables
    assert not (tmp_path / "objects_windows").exists()
    assert not _npz(tmp_path)


def test_a_full_default_run_writes_no_npz_and_equals_the_reference(
        stitched, reference, tmp_path, monkeypatch):
    tables, _ = reference
    _run(stitched, tmp_path, monkeypatch)
    assert _tables(tmp_path) == tables
    assert not _npz(tmp_path)


def test_the_raw_mask_store_carries_the_resume_key(
        stitched, reference, tmp_path, monkeypatch):
    """With ``ops_store_raw_masks`` the windows live in the SBS raw-mask stores
    (``sbs_masks`` in v1, ``images/labels/sbs_windows`` in v2) and resume from there."""
    tables, segmented = reference
    stop = max(1, segmented // 2)
    with pytest.raises(_Stop):
        _run(stitched, tmp_path, monkeypatch, model=_CountingModel(stop),
             ops_store_raw_masks=True)
    assert not (tmp_path / "objects_windows" / "A1.ome.zarr").exists()
    assert not _npz(tmp_path)
    result, model = _run(stitched, tmp_path, monkeypatch, ops_store_raw_masks=True)
    assert model.calls == segmented - stop
    assert _tables(tmp_path) == tables
    masks = pathlib.Path(Layout.of(tmp_path).sbs_raw_masks())
    ledger = next(masks.glob("*.ome.zarr/spacr_commits.jsonl"))
    entries = _ledger(ledger)
    assert len({e["field"] for e in entries}) == segmented
    assert all(e.get("window_key") for e in entries)


def test_old_npz_windows_still_resume(stitched, reference, tmp_path, monkeypatch):
    """Read-only fallback: npz windows from an older run are reused, not rewritten."""
    from spacr.image_store import field_key, read_labels

    tables, segmented = reference
    _run(stitched, tmp_path, monkeypatch, ops_objects_keep_windows=True,
         ops_store_raw_masks=False)  # item 1139: raw masks on by default
    folder = tmp_path / "objects_windows" / "A1"
    store = tmp_path / "objects_windows" / "A1.ome.zarr"
    entries = {e["field"]: e for e in _ledger(store / "spacr_commits.jsonl")}
    assert len(entries) == segmented
    for field, entry in entries.items():
        top, left = entry["window"][:2]
        labels = np.asarray(read_labels(store, "nuclei_raw",
                                        key=field_key("A1", field)), np.int32)
        stem = folder / f"w{top}_{left}"
        np.savez_compressed(str(stem) + ".npz", labels=labels,
                            gain=np.float64(entry["gain"]), area=np.int64(entry["area"]))
        (folder / f"w{top}_{left}.done.json").write_text(
            json.dumps({"key": entry["window_key"], "top": top, "left": left}))
    shutil.rmtree(store)
    result, model = _run(stitched, tmp_path, monkeypatch,
                         ops_store_raw_masks=False)
    assert model.calls == 0
    assert result["wells"]["A1"]["objects"]["windows_resumed"]["reused"] == segmented
    assert _tables(tmp_path) == tables
