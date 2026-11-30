"""Item 1096: the read-only audit finds rows shifted by the pre-1095 code."""
from __future__ import annotations

import hashlib
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import annotation_audit as aa

MASKS = {"cell": 3}


def _project(tmp_path):
    (tmp_path / "merged").mkdir()
    (tmp_path / "measurements").mkdir()
    db = tmp_path / "measurements" / "measurements.db"
    sqlite3.connect(db).close()
    for field in (1, 2):
        stack = np.zeros((40, 40, 4), dtype=np.uint16)
        for n in range(1, 4):
            sl = (slice(4 * n, 4 * n + 3 + n), slice(4 * n, 4 * n + 3))
            stack[sl + (0,)] = 1000 * field + 100 * n
            stack[sl + (1,)] = 7000 + 50 * n + field
            stack[sl + (2,)] = 300 * n
            stack[sl + (3,)] = n
        np.save(tmp_path / "merged" / f"plate1_A01_{field}_1.npy", stack)
    return db


def _settings(tmp_path):
    return {"src": str(tmp_path), "stream_source": "array",
            "object_array": "cell", "channel_arrays": [0, 1, 2],
            "mask_dims": MASKS, "png_size": [32, 32]}


def _pre_1095(tmp_path, fail=None, field_order=None):
    """generate_annotation_dataset as it was before 1095 (positional head())."""
    from spacr import measure
    from spacr.annotation_dataset import (png_list_frame, reserve_png_table,
                                          write_png_list)
    from spacr.stream_dataset import build_selection, stream

    db = str(tmp_path / "measurements" / "measurements.db")
    table = reserve_png_table(db)
    dest = str(tmp_path / ("data" + table[len("png_list"):]))
    selection, _ = build_selection(dest, merged_folder=str(tmp_path / "merged"),
                                   mask_dims=MASKS)
    if field_order:
        selection = pd.concat([selection[selection.fieldID.astype(str) == str(f)]
                               for f in field_order]).reset_index(drop=True)
    written = []

    def _write(path, array):
        target = os.path.splitext(str(path))[0] + ".png"
        if fail and os.path.basename(target).endswith(fail):
            raise OSError("disk said no")
        written.append(measure._save_object_crop(array, [0, 1, 2], target,
                                                 [32, 32]))

    stream(selection, str(tmp_path / "merged"), dest, mask_dims=MASKS,
           write=lambda p, a: _write(p, a))
    write_png_list(db, png_list_frame(selection.head(len(written)), written),
                   table=table)
    return table


def _audit(tmp_path):
    return aa.audit_project(str(tmp_path), options={
        "mask_dims": MASKS, "png_size": [32, 32], "bounding_box": True})


def _hashes(tmp_path):
    out = {}
    for here, _d, files in os.walk(tmp_path):
        for f in files:
            p = os.path.join(here, f)
            out[p] = (os.path.getmtime(p), hashlib.md5(open(p, "rb").read()).hexdigest())
    return out


def test_failed_crop_shifts_are_reported_exactly(tmp_path):
    _project(tmp_path)
    # field 1 object 2 (the 2nd selected object) fails to write
    _pre_1095(tmp_path, fail="A01_1_1_2.png")
    before = _hashes(tmp_path)
    result = _audit(tmp_path)
    assert _hashes(tmp_path) == before          # read-only
    (s,) = result["sets"]
    assert s["rows"] == 5 and s["match"] == 1 and s["mismatch"] == 4
    detail = {r["row"]: r for r in s["row_detail"]}
    assert detail[1]["status"] == "match"
    # row 2 names f1 o2 but shows f1 o3, and so on one object later
    assert detail[2]["shifted_to"] == "plate1_A01_1_1_o3" and detail[2]["shift"] == 1
    assert detail[3]["shift"] == 1 and detail[4]["shift"] == 1
    assert detail[5]["shifted_to"] == "plate1_A01_2_1_o3"
    assert detail[5]["shift"] == "beyond the table"
    run = s["shift_runs"][0]
    assert (run["first"], run["last"], run["shift"]) == (2, 4, 1)
    assert run["named_object_has_a_crop"] is False
    assert detail[2]["file_name_confirmed"] and s["repair_plan"]["copy_name"] == "png_list_fixed_1095"
    mapping = {m["row"]: m["correct_object"] for m in s["repair_mapping"]}
    assert mapping == {2: "plate1_A01_1_1_o3", 3: "plate1_A01_2_1_o1",
                       4: "plate1_A01_2_1_o2", 5: "plate1_A01_2_1_o3"}


def test_selection_order_difference_is_reported(tmp_path):
    _project(tmp_path)
    _pre_1095(tmp_path, field_order=[2, 1])
    (s,) = _audit(tmp_path)["sets"]
    assert s["rows"] == 6 and s["mismatch"] == 6
    detail = {r["row"]: r for r in s["row_detail"]}
    assert [detail[r]["shift"] for r in range(1, 7)] == [3, 3, 3, -3, -3, -3]
    assert detail[1]["object"].endswith("_f2_o1")
    assert detail[1]["shifted_to"] == "plate1_A01_1_1_o1"


def test_a_set_made_with_the_fixed_code_all_matches(tmp_path, monkeypatch):
    from spacr import measure
    from spacr.annotation_dataset import generate_annotation_dataset

    _project(tmp_path)
    real = measure._save_object_crop

    def flaky(array, channels, target, size):
        if os.path.basename(target).endswith("A01_1_1_2.png"):
            raise OSError("disk said no")
        return real(array, channels, target, size)

    monkeypatch.setattr(measure, "_save_object_crop", flaky)
    report = generate_annotation_dataset(_settings(tmp_path))
    monkeypatch.setattr(measure, "_save_object_crop", real)
    assert report["table"]
    (s,) = _audit(tmp_path)["sets"]
    assert s["rows"] == 5 and s["match"] == 5 and s["mismatch"] == 0
    assert s["shift_runs"] == [] and s["repair_mapping"] == []


def test_missing_field_is_source_missing_not_a_guess(tmp_path):
    _project(tmp_path)
    _pre_1095(tmp_path)
    os.remove(tmp_path / "merged" / "plate1_A01_2_1.npy")
    (s,) = _audit(tmp_path)["sets"]
    assert s["match"] == 3 and s["source_missing"] == 3


def test_cli_json_and_calibration(tmp_path, capsys):
    import json
    from spacr.__main__ import main

    _project(tmp_path)
    _pre_1095(tmp_path)
    code = main(["audit-annotations", str(tmp_path), "--json",
                 "--mask-dims", "cell=3", "--png-size", "32", "32"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sets"][0]["match"] == 6
    assert "calibrated" in out["sets"][0]["notes"][0]
