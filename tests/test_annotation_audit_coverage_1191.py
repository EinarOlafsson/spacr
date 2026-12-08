"""Item 1191: the annotation audit names every kind of wrong, missing and unreadable row.

Tables are written by hand over small merged fields, so each row states exactly
what its stored crop shows: the object it names, another object, the last plane,
noise, nothing readable, or nothing at all.
"""
from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import annotation_audit as aa

MASKS = {"cell": 3}
OPTIONS = {"mask_dims": MASKS, "png_size": [32, 32], "bounding_box": True}


def _stack(field, planes=5):
    """A field with three objects; plane 3 is the cell mask, plane 4 another mask."""
    stack = np.zeros((40, 40, planes), dtype=np.uint16)
    for n in range(1, 4):
        sl = (slice(4 * n, 4 * n + 3 + n), slice(4 * n, 4 * n + 3))
        stack[sl + (0,)] = 1000 * field + 100 * n
        stack[sl + (1,)] = 7000 + 50 * n + field
        stack[sl + (2,)] = 300 * n
        stack[sl + (3,)] = n
        stack[4 * n, 4 * n, 3] = 0
        stack[(slice(4 * n, 4 * n + 6), slice(4 * n, 4 * n + 6)) + (4,)] = n
    return stack


def _project(tmp_path, fields=(1, 2)):
    (tmp_path / "merged").mkdir()
    (tmp_path / "measurements").mkdir()
    sqlite3.connect(tmp_path / "measurements" / "measurements.db").close()
    for field in fields:
        np.save(tmp_path / "merged" / f"plate1_A01_{field}_1.npy", _stack(field))
    return str(tmp_path / "measurements" / "measurements.db")


def _crop(tmp_path, name, field, label, plane=3, box=True, size=(32, 32)):
    """The picture a set would store for one object, written to ``data/<name>``."""
    from spacr.measure import _save_object_crop
    from spacr.stream_dataset import cut

    stack = np.load(tmp_path / "merged" / f"plate1_A01_{field}_1.npy")
    crop = cut(stack, stack[..., plane], label, bounding_box=box, channels=[0, 1, 2])
    folder = tmp_path / "data"
    folder.mkdir(exist_ok=True)
    return _save_object_crop(crop, [0, 1, 2], str(folder / name), list(size))


def _table(db, rows):
    """Write rows ``(png_path, field, cell_id)`` as the ``png_list`` table."""
    from spacr.annotation_dataset import PNG_LIST_COLUMNS, write_png_list

    frame = pd.DataFrame({
        "png_path": [r[0] for r in rows],
        "file_name": [os.path.basename(r[0]) for r in rows],
        "plateID": "plate1", "rowID": "r1", "columnID": "c1",
        "fieldID": [str(r[1]) for r in rows], "cell_id": [r[2] for r in rows]})
    frame["prcfo"] = [f"plate1_r1_c1_f{r[1]}_{r[2]}" for r in rows]
    frame["annotate"] = None
    for column in PNG_LIST_COLUMNS:
        if column not in frame:
            frame[column] = None
    return write_png_list(db, frame)


def _audit(tmp_path, **options):
    return aa.audit_project(str(tmp_path), options={**OPTIONS, **options})["sets"]


def test_every_kind_of_row_gets_its_own_verdict(tmp_path):
    db = _project(tmp_path, fields=(1, 2, 4))
    # field 4 cannot be opened
    (tmp_path / "merged" / "plate1_A01_4_1.npy").write_bytes(b"not an array")
    # field 2 holds two objects that look identical, so a crop of one has two owners
    twin = _stack(2)
    twin[30:34, 30:33, :] = twin[4:8, 4:7, :]
    twin[30:34, 30:33, 3] = np.where(twin[4:8, 4:7, 3] > 0, 4, 0)
    np.save(tmp_path / "merged" / "plate1_A01_2_1.npy", twin)
    right = _crop(tmp_path, "right.png", 1, 1)
    elsewhere = _crop(tmp_path, "plate1_A01_1_1_3.png", 1, 3)
    other_field = _crop(tmp_path, "from_two.png", 2, 2)
    last_plane = _crop(tmp_path, "last_plane.png", 1, 2, plane=4)
    duplicated = _crop(tmp_path, "twin.png", 2, 1)
    noise = tmp_path / "data" / "noise.png"
    from PIL import Image

    Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(noise)
    broken = tmp_path / "data" / "broken.png"
    broken.write_bytes(b"\x89PNG but not really")
    rows = [
        (right, 1, "o1"),                              # 1 match
        (elsewhere, 1, "o2"),                          # 2 shows o3; its file_name says so
        (other_field, 1, "o1"),                        # 3 shows field 2 o2, found by searching
        (last_plane, 1, "o2"),                         # 4 cut from the last plane
        (str(noise), 1, "o3"),                         # 5 shows nothing in the project
        (str(tmp_path / "data" / "gone.png"), 1, "o3"),  # 6 file absent
        (str(broken), 1, "o3"),                        # 7 file unreadable
        (right, 1, "object"),                          # 8 names no object
        (right, 9, "o1"),                              # 9 no merged stack for field 9
        (right, 4, "o1"),                              # 10 stack unreadable
        (right, 1, "o99"),                             # 11 object not in its mask
        (duplicated, 1, "o3"),                         # 12 two objects look like this crop
    ]
    _table(db, rows)
    (s,) = _audit(tmp_path)
    detail = {r["row"]: r for r in s["row_detail"]}
    assert detail[1]["status"] == "match"
    assert detail[2]["status"] == "mismatch" and detail[2]["shifted_to"] == "plate1_A01_1_1_o3"
    assert detail[2]["file_name_confirmed"] and isinstance(detail[2]["shift"], int)
    assert detail[3]["shifted_to"] == "plate1_A01_2_1_o2" and "file_name_confirmed" not in detail[3]
    assert detail[4]["wrong_plane"] and "last plane" in detail[4]["why"]
    assert detail[5]["why"] == "matches no object in the merged fields"
    assert detail[6]["status"] == "crop_missing" and "not found" in detail[6]["why"]
    assert detail[7]["status"] == "crop_missing" and "unreadable" in detail[7]["why"]
    assert detail[8]["status"] == "source_missing" and detail[8]["why"] == "row names no object"
    assert detail[9]["status"] == "source_missing" and "no merged stack" in detail[9]["why"]
    assert detail[10]["status"] == "source_missing" and detail[10]["why"].startswith("unreadable:")
    assert detail[11]["why"] == "object absent from its mask"
    assert detail[12]["shift"] == "ambiguous" and len(detail[12]["candidates"]) == 2
    assert set(detail[12]["candidates"]) == {"plate1_A01_2_1_o1", "plate1_A01_2_1_o4"}
    assert (s["match"], s["crop_missing"], s["source_missing"]) == (1, 2, 4)
    assert s["mismatch"] == 5 and s["rows"] == 12
    # only rows with exactly one owner get a proposed repair
    assert {m["row"] for m in s["repair_mapping"]} == {2, 3}
    assert s["repair_plan"]["rows_to_correct"] == 2 and s["repair_plan"]["rows_unresolved"] == 3


def test_a_report_in_words_lists_the_shift_and_the_proposed_repair(tmp_path):
    db = _project(tmp_path)
    paths = [_crop(tmp_path, f"c{n}.png", 1, o) for n, o in enumerate((1, 3, 3, 2), 1)]
    _table(db, [(paths[0], 1, "o1"), (paths[1], 1, "o2"), (paths[2], 1, "o3"), (paths[3], 1, "o1")])
    result = aa.audit_project(str(tmp_path), options=OPTIONS)
    text = aa.render_text(result, limit=1)
    assert "match 2, mismatch 2" in text
    assert "shifted by +1" in text and "proposed repair" in text and "... " in text
    assert aa.render_text({"root": "x", "sets": []}).endswith("no annotation or training sets found")
    (s,) = result["sets"]
    assert s["shift_runs"] and s["shift_runs"][0]["first"] == 2


def test_a_geometry_that_reproduces_nothing_says_so_instead_of_blaming_rows(tmp_path):
    db = _project(tmp_path)
    paths = [_crop(tmp_path, f"c{o}.png", 1, o) for o in (1, 2, 3)]
    _table(db, [(p, 1, f"o{o}") for p, o in zip(paths, (1, 2, 3))])
    (s,) = _audit(tmp_path, png_size=[16, 16])
    assert s["match"] == 0 and s["mismatch"] == 3
    assert any("NO crop could be reproduced" in n for n in s["notes"])


def test_masked_crops_are_recognised_when_the_geometry_is_calibrated(tmp_path):
    db = _project(tmp_path)
    paths = [_crop(tmp_path, f"c{o}.png", 1, o, box=False) for o in (1, 2, 3)]
    _table(db, [(p, 1, f"o{o}") for p, o in zip(paths, (1, 2, 3))])
    (s,) = _audit(tmp_path, bounding_box=None)
    assert s["match"] == 3 and s["geometry"]["bounding_box"] is False
    assert "masked" in s["notes"][0] and "calibrated on 3 rows" in s["notes"][0]


def test_sets_are_found_from_a_database_a_project_and_not_from_foreign_files(tmp_path):
    db = _project(tmp_path)
    assert aa.find_sets(db) == []                                   # no table yet
    path = _crop(tmp_path, "c.png", 1, 1)
    _table(db, [(path, 1, "o1")])
    _table(db, [(path, 1, "o1")])
    (a, b) = aa.find_sets(db)
    assert (a["name"], b["name"]) == ("png_list", "png_list_2")
    assert a["project"] == str(tmp_path) and a["kind"] == "annotation"
    assert [e["name"] for e in aa.find_sets(str(tmp_path))] == ["png_list", "png_list_2"]
    notdb = tmp_path / "other.db"
    notdb.write_bytes(b"this is text, not a database")
    assert aa.find_sets(str(notdb)) == []
    assert aa._tables_of(str(tmp_path / "missing_folder" / "x.db")) == []
    assert aa._read_stored(str(tmp_path / "nothing.png")) is None
    np.save(tmp_path / "crop.npy", np.arange(6).reshape(2, 3))
    assert aa._read_stored(str(tmp_path / "crop.npy")).shape == (2, 3)
    assert aa._merged_fields(str(tmp_path / "missing")) == []
    assert aa._parse_mask_dims(["cell=3", "nucleus = 4"]) == {"cell": 3, "nucleus": 4}
    assert aa._parse_mask_dims(None) is None


def _training_set(tmp_path):
    from spacr.stream_dataset import stream_dataset

    _project(tmp_path)
    settings = {"src": str(tmp_path), "object_array": "cell", "mask_dims": MASKS,
                "channel_arrays": [0, 1, 2], "test_split": 0.3, "random_seed": 1}
    report = stream_dataset(settings, str(tmp_path / "train_set"))
    assert report["written"] == 6
    return str(tmp_path / "train_set")


def test_a_streamed_training_folder_is_audited_and_a_swapped_pair_is_reported(tmp_path):
    folder = _training_set(tmp_path)
    (clean,) = _audit(tmp_path)
    assert clean["kind"] == "training" and clean["set"] == "train_set"
    assert clean["rows"] == 6 and clean["match"] == 6
    files = sorted(os.path.join(h, f) for h, _d, fs in os.walk(folder) for f in fs
                   if f.endswith(".npy"))
    assert len(files) == 6
    swap = tmp_path / "swap.npy"
    os.replace(files[0], swap)
    os.replace(files[1], files[0])
    os.replace(swap, files[1])
    os.remove(files[2])
    (s,) = _audit(tmp_path)
    assert s["match"] == 3 and s["mismatch"] == 2 and s["crop_missing"] == 1
    assert all(r.get("shifted_to") for r in s["row_detail"] if r["status"] == "mismatch")


def test_the_command_line_reports_in_text_and_exits_nonzero_for_a_wrong_set(tmp_path, capsys):
    from spacr.__main__ import main

    db = _project(tmp_path)
    paths = [_crop(tmp_path, f"c{o}.png", 1, o) for o in (1, 3)]
    _table(db, [(paths[0], 1, "o1"), (paths[1], 1, "o2")])
    settings = tmp_path / "audit_settings.json"
    settings.write_text(json.dumps({"mask_dims": MASKS, "png_size": [32, 32]}))
    code = main(["audit-annotations", str(tmp_path), "--settings", str(settings),
                 "--bounding-box", "--channels", "0", "1", "2", "--object", "cell"])
    out = capsys.readouterr().out
    assert code == 1 and "match 1, mismatch 1" in out
    code = main(["audit-annotations", str(tmp_path / "merged"), "--masked",
                 "--mask-dims", "cell=3"])
    assert code == 0 and "no annotation or training sets found" in capsys.readouterr().out
