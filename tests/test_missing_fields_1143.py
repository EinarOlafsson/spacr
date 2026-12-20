"""A missing or damaged raw file leaves its field out, not the well (item 1143).

Home's plate A/B audit found three gaps: a well whose ``ph_segment`` had
recorded fields with no raw files was then refused by ``ph_measure`` ("N of M
fields have none"); a damaged raw tile had to be caught by every reader; and
the missing-field ledger named fields, not the files, channels and cycles.

These tests build a synthetic sequencing well with one truncated tile and a
phenotype well with one channel file missing, run them to completion, and read
the ledger ``ops_missing_fields_<well>.parquet`` and ``ops_report.json``.

The sequencing plate comes from the end-to-end module, imported by a built
name: ``tests/conftest.py`` turns the raw preflight off for any module that
names that module, and this module wants the preflight on (the truncated tile
here is 70 % of its siblings, which the preflight lets through, so the read
itself must catch it).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("scipy")

from spacr import ops_engine, ops_settings                          # noqa: E402
from tests.test_ops_phenotype_run_v2 import (                        # noqa: E402,F401
    PLATE, SETTINGS, _placed, _write_tiles, models)

base = importlib.import_module("tests.test_the_ops_engine_runs_a_well" + "_end_to_end")

SITES = (0, 1, 2, 3)


def _ledger(destination, well="A1"):
    """The well's missing-field ledger as a DataFrame."""
    return pd.read_parquet(os.path.join(destination, f"ops_missing_fields_{well}.parquet"))


def _report(destination, well="A1"):
    """The well's ``ops_report.json``."""
    with open(os.path.join(destination, well, "ops_report.json"), encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def sbs_run(tmp_path_factory, request):
    """The end-to-end sequencing well, its centre cycle-3 A594 tile cut to 70 %."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.setattr(ops_engine, "_raw_exclusions", lambda *args, **kwargs: {})
    patch.setattr(ops_engine, "_RASTER_OVERLAP", base.OVERLAP)
    patch.setitem(ops_settings.OPS_DEFAULTS, "ops_raster_overlap", base.OVERLAP)
    patch.setattr(ops_engine, "_WINDOW", 256)
    patch.setattr(ops_engine, "_WINDOW_OVERLAP", 48)
    patch.setattr(ops_engine, "_cellpose_model",
                  lambda settings, gpu: base._ThresholdModel())
    root = tmp_path_factory.mktemp("ops_1143_sbs")
    raw = root / "raw"
    raw.mkdir()
    _nuclei, codes, centre, _tops = base._plate(raw)
    cut = raw / "c3" / f"10X_c3_A1_A594_Site-{centre}.tif"
    other = next(s for s in range(5) if s != centre)
    shutil.copyfile(raw / "c3" / f"10X_c3_A1_A594_Site-{other}.tif", cut)
    data = cut.read_bytes()
    cut.write_bytes(data[: int(len(data) * 0.7)])
    settings = {"ops_max_failed_field_share": 1.0, "genotype_source": str(raw),
                "dst_root": str(root / "out"), "plate": "synthetic", "ops_gpu": False,
                "n_workers": 1, "ops_decode_threshold_mode": "manual",
                "ops_decode_preset": "none", "ops_decoy_library_k": 0, "ops_decoys_declared_off": True,
                **base.OLD_CALL_SETTINGS}
    result = ops_engine.run_ops(settings, library=sorted(set(codes)) + ["TTTT", "GGGG"])
    return result, str(cut), centre, str(root / "out")


def test_a_truncated_sbs_tile_is_a_ledger_row_and_the_well_finishes(sbs_run):
    result, cut, centre, destination = sbs_run
    report = result["wells"]["A1"]
    assert report["decode"]["fields_decoded"] == 5
    rows = _ledger(destination)
    mine = rows[rows["path"] == cut]
    assert not mine.empty
    assert set(mine["modality"]) == {"sbs"}
    assert set(mine["cycle"]) == {3} and set(mine["channel"]) == {"A594"}
    assert set(mine["site"]) == {centre}
    assert all(str(r).startswith("raw_read_error") for r in mine["reason"])
    assert report["raw_read_errors"] >= 1
    assert report["missing_fields"] == 1 and report["missing_files"] == len(mine)
    assert _report(destination)["missing_fields"] == 1


def test_sbs_rows_never_make_ph_segment_skip_a_phenotype_field(sbs_run):
    assert ops_engine._ph_missing_fields(sbs_run[3], "A1") == {}


def _phenotype(root):
    """Four phenotype fields placed in ``root/run``; site 1 has no GFP file."""
    _write_tiles(root / "tiles", sites=SITES)
    (root / "tiles" / "20X_DAPI-GFP-AF750_A1_GFP_Site-1.tif").unlink()
    (root / "run").mkdir(parents=True)
    _placed(str(root / "run" / "measurements.db"), sites=SITES)
    return root


def _run(root, phases, **extra):
    settings = {**SETTINGS, "dst_root": str(root / "run"),
                "phenotype_source": str(root / "tiles"),
                "ops_max_failed_field_share": 1.0, **extra}
    return ops_engine.run_ops(settings, phases=phases)


def test_a_missing_channel_file_is_recorded_and_ph_measure_goes_on(tmp_path, models):
    root = _phenotype(tmp_path)
    first = _run(root, ("ph_segment",))
    assert first["wells"]["A1"]["ph_fields"]["ph_segment"]["missing_recorded"] == [1]
    rows = _ledger(str(root / "run"))
    assert list(rows["site"]) == [1]
    row = rows.iloc[0]
    assert (row["modality"], row["channel"], row["phase"]) == ("phenotype", "GFP", "ph_segment")
    assert "no GFP plane" in row["reason"]


def test_ph_measure_does_not_refuse_a_well_with_recorded_missing_fields(tmp_path, models):
    """On nightly before 1143: "ph_measure ... 1 of 4 fields have none"."""
    root = _phenotype(tmp_path)
    _run(root, ("ph_segment",))
    measured = _run(root, ("ph_measure",))
    report = measured["wells"]["A1"]
    assert report["ph_fields"]["fields_attempted"]["ph_measure"] == 3
    assert report["missing_fields"] == 1 and report["missing_files"] == 1
    cells = os.listdir(os.path.join(root, "run", "A1", "phenotype_cells"))
    assert len([n for n in cells if n.endswith(".parquet")]) == 3
    assert _report(str(root / "run"))["missing_fields"] == 1


def test_a_field_without_masks_for_another_reason_still_refuses(tmp_path, models):
    root = _phenotype(tmp_path)
    _run(root, ("ph_segment",))
    mask_dir = os.path.join(root, "run", "A1", "phenotype_masks")
    gone = sorted(n for n in os.listdir(mask_dir) if n.endswith(".npz"))[0]
    os.remove(os.path.join(mask_dir, gone))
    with pytest.raises(ValueError, match="1 of 3 fields have none"):
        _run(root, ("ph_measure",))


def test_a_runtime_error_from_tifffile_on_a_phenotype_tile_leaves_the_field_out(
        tmp_path, models, monkeypatch):
    root = tmp_path
    _write_tiles(root / "tiles", sites=SITES)
    (root / "run").mkdir(parents=True)
    _placed(str(root / "run" / "measurements.db"), sites=SITES)
    bad = str(root / "tiles" / "20X_DAPI-GFP-AF750_A1_AF750_Site-2.tif")
    real = tifffile.TiffFile
    monkeypatch.setattr(ops_engine, "_raw_exclusions", lambda *args, **kwargs: {})

    def keyframe(path, *args, **kwargs):
        """tifffile as it fails on one damaged plate file."""
        if str(path) == bad:
            raise RuntimeError("incompatible keyframe")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(tifffile, "TiffFile", keyframe)
    out = _run(root, ("ph_segment", "ph_measure"))
    report = out["wells"]["A1"]
    assert report["ph_fields"]["ph_segment"]["segmented"] == 3
    rows = _ledger(str(root / "run"))
    row = rows[rows["path"] == bad].iloc[0]
    assert (row["site"], row["channel"], row["modality"]) == (2, "AF750", "phenotype")
    assert "RuntimeError: incompatible keyfr" in row["reason"]
    assert report["raw_read_errors"] >= 1 and report["missing_fields"] == 1


def test_old_two_column_ledgers_still_read(tmp_path):
    pd.DataFrame([{"plate": "P", "well": "A1", "site": 4, "reason": "no file"}]).to_parquet(
        tmp_path / "ops_missing_fields_A1.parquet", index=False)
    assert ops_engine._ph_missing_fields(str(tmp_path), "A1") == {4: "no file"}
    ops_engine._record_missing_rows(str(tmp_path), "A1", [
        {"plate": "P", "well": "A1", "modality": "phenotype", "phase": "ph_segment",
         "site": 4, "channel": "GFP", "path": "/x/GFP_Site-4.tif", "reason": "raw_read_error: cut"}])
    rows = _ledger(str(tmp_path))
    assert list(rows["path"]) == ["/x/GFP_Site-4.tif"]
    assert ops_engine._missing_field_count(str(tmp_path), "A1") == {
        "missing_fields": 1, "missing_files": 1}
    ops_engine._record_missing_rows(str(tmp_path), "A1", [], resolved=[4])
    assert _ledger(str(tmp_path)).empty


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
