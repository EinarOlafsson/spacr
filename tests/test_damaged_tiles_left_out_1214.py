"""Make Masks and Measure leave out a field whose file is damaged, as OPS does (item 1214).

The check before the run (:func:`spacr.raw_integrity.raw_exclusions`), the
checks at reading (:func:`spacr.raw_integrity.checked_raw_read`) and the read
guard (:func:`spacr.raw_integrity.guarded_read`, which is
``ops_engine._guarded_field_read``) are the OPS ones. The field is left out with
its reason in the run record (``manifest.json``) and the run report; the run
goes on.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import tifffile

from spacr import io, run_journal

PATTERN = (r"(?P<plateID>plate)_(?P<wellID>A01)_T(?P<timeID>\d+)"
           r"F(?P<fieldID>\d+)Z\d+C(?P<chanID>\d+)\.tif")


def _plate(folder, fields=4):
    """Fields 0..3 of two channels; field 1 is cut short, field 2 half downloaded, field 3 unreadable."""
    for field in range(fields):
        for channel in (1, 2):
            name = folder / f"plate_A01_T1F{field:03}Z1C{channel}.tif"
            image = np.full((64, 64), 100 * field + 10 * channel + 1, np.uint16)
            if field == 1 and channel == 2:
                image[24:] = 0
            tifffile.imwrite(name, image)
    (folder / "plate_A01_T1F002Z1C1.tif.part").write_bytes(b"")
    (folder / "plate_A01_T1F003Z1C2.tif").write_bytes(b"not a tiff at all " * 64)


def test_the_ops_guard_is_the_shared_one():
    from spacr import ops_engine, raw_integrity

    assert ops_engine._guarded_field_read is raw_integrity.guarded_read


def test_make_masks_leaves_damaged_fields_out_and_records_why(tmp_path, monkeypatch):
    from spacr.raw_integrity import leaving_out, raw_exclusions, raw_files_in

    monkeypatch.setattr(run_journal, "runs_root", lambda: tmp_path / "runs")
    plate = tmp_path / "plate"
    plate.mkdir()
    _plate(plate)
    found = raw_exclusions(raw_files_in(str(plate)))
    kinds = {hit["path"].rsplit("/", 1)[-1]: hit["kind"] for hit in found.values()}
    assert kinds["plate_A01_T1F002Z1C1.tif"] == "partial_marker"
    assert set(kinds) == {"plate_A01_T1F002Z1C1.tif", "plate_A01_T1F003Z1C2.tif"}
    with run_journal.open_run("mask", {"src": str(plate)}) as run:
        with leaving_out(found):
            io._rename_and_organize_image_files(str(plate), PATTERN, metadata_type="custom")
        run_dir = run.dir
    stems = sorted(path.stem for path in (plate / "stack").glob("*.npy"))
    assert stems == ["plate_A01_0_1"]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    reasons = {entry["site"]: entry["reason"] for entry in manifest["left_out_fields"]}
    assert set(reasons) == {"plate_A01_1_1", "plate_A01_2_1", "plate_A01_3_1"}
    assert reasons["plate_A01_1_1"].startswith("raw_read_error: ")
    assert "all zero" in reasons["plate_A01_1_1"]
    assert reasons["plate_A01_2_1"].startswith("raw_excluded: ")
    assert "partial_marker" in reasons["plate_A01_2_1"]
    assert reasons["plate_A01_3_1"].startswith("raw_excluded: ")


def test_make_masks_no_longer_refuses_the_run_before_it_starts(tmp_path, monkeypatch):
    from spacr import core
    from spacr import raw_integrity

    plate = tmp_path / "plate"
    plate.mkdir()
    _plate(plate)
    seen = {}

    class _Reached(Exception):
        pass

    def stop(settings):
        seen["left_out"] = dict(raw_integrity._LEFT_OUT_FILES.get() or {})
        raise _Reached

    monkeypatch.setattr(io, "preprocess_img_data", stop)
    settings = {"src": str(plate), "metadata_type": "custom", "custom_regex": PATTERN,
                "cell_channel": 0, "nucleus_channel": None, "pathogen_channel": None,
                "masks": False, "preprocess": True, "plot": False, "save": True}
    with pytest.raises(_Reached):
        core.preprocess_generate_masks(settings)
    assert len(seen["left_out"]) == 2


def _merged_field(rng):
    """A (48, 48, 7) merged field: 4 intensity channels and 3 masks."""
    cell = np.zeros((48, 48), np.uint16)
    nucleus = np.zeros_like(cell)
    pathogen = np.zeros_like(cell)
    for i, (r, c) in enumerate([(6, 6), (6, 26), (26, 6)], start=1):
        cell[r:r + 14, c:c + 14] = i
        nucleus[r + 3:r + 8, c + 3:c + 8] = i
        pathogen[r + 9:r + 12, c + 9:c + 12] = i
    channels = []
    for _ in range(4):
        base = rng.integers(50, 200, size=(48, 48)).astype(np.uint16)
        base[cell > 0] += 3000
        channels.append(base)
    return np.stack(channels + [cell, nucleus, pathogen], axis=-1).astype(np.uint16)


def test_measure_leaves_an_unreadable_field_out_and_the_run_completes(tmp_path, monkeypatch):
    from spacr.measurement_store import connect
    from spacr.errors import read_run_status
    from spacr.measure import measure_crop
    from spacr.report import collect_report, render_text
    from spacr.settings import get_measure_crop_settings

    monkeypatch.setattr(run_journal, "runs_root", lambda: tmp_path / "runs")
    merged = tmp_path / "merged"
    merged.mkdir()
    (tmp_path / "measurements").mkdir()
    rng = np.random.default_rng(0)
    for name in ("plate1_A01_F001.npy", "plate1_A02_F001.npy", "plate1_A03_F001.npy"):
        np.save(merged / name, _merged_field(rng))
    (merged / "plate1_A04_F001.npy").write_bytes(b"not a numpy file at all")
    settings = get_measure_crop_settings(settings={})
    settings.update({
        "src": str(merged), "channels": [0, 1, 2, 3],
        "cell_mask_dim": 4, "nucleus_mask_dim": 5, "pathogen_mask_dim": 6,
        "cell_min_size": 0, "nucleus_min_size": 0, "pathogen_min_size": 0,
        "png_dims": [0, 1, 2], "png_size": [32, 32],
        "save_measurements": True, "save_png": False, "save_arrays": False,
        "plot": False, "verbose": False, "timelapse": False,
        "crop_mode": ["cell"], "normalize": [1, 99], "normalize_by": "png",
        "experiment": "exp", "n_jobs": 1, "test_mode": False, "cytoplasm": True,
    })
    with run_journal.open_run("measure", dict(settings)) as run:
        measure_crop(dict(settings))
        run_dir = run.dir
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "success"
    [entry] = manifest["left_out_fields"]
    assert entry["phase"] == "measure" and entry["site"] == "plate1_A04_F001"
    assert entry["reason"].startswith("ValueError: ") or entry["reason"].startswith("raw_")
    db = tmp_path / "measurements" / "measurements.db"
    conn = connect(str(db), readonly=True)
    try:
        measured = {row[0] for row in conn.execute("SELECT DISTINCT file_name FROM cell")}
    finally:
        conn.close()
    assert len(measured) == 3
    assert read_run_status(db)[-1]["n_failed"] == 0
    text = render_text(collect_report(str(tmp_path), run_dirs=[run_dir]))
    assert "1 field(s) left out for damaged or unreadable files" in text
    assert "measure field plate1_A04_F001" in text
