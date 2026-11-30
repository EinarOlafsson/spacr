"""Item 1076 steps 3d/3e: Annotate sets are index-only crop sets; thumbnails read them by object id."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "data" / "crops_1076"))
import golden_cases as gc  # noqa: E402

PICTURES = (".png", ".npy.bak", ".tif", ".tiff", ".jpg")


@pytest.fixture()
def project(tmp_path):
    return gc.project_for("syn", tmp_path)


def _files(root: Path):
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


def _generate(project, **extra):
    from spacr.annotation_dataset import generate_annotation_dataset

    return generate_annotation_dataset({
        "src": str(project), "stream_source": "array", "object_array": "cell",
        "channel_arrays": [0, 1, 2], "mask_dims": {"cell": 3, "nucleus": 4}, **extra})


def test_generate_writes_crop_sets_rows_only_with_the_right_object_ids(project):
    from spacr.crop_store import read_crop_set

    before = _files(project)
    report = _generate(project)
    after = _files(project)
    assert report["set"] and report["table"] == "crop_sets:" + report["set"]
    assert report["folders"] == [] and not report["trouble"]
    new = after - before
    assert not [f for f in new if f.endswith((".png", ".npy")) or "png_list" in f or "data_" in f.split("/")[0]]
    rows = read_crop_set(project, report["set"])
    assert report["written"] == len(rows) == 4 * 5          # 5 present labels in each of 4 fields
    for row in rows:
        assert row["object_id"] == f"{row['plate']}_{row['well']}_{row['field']}_cell_{row['object_label']}"
    ids = {r["object_id"] for r in rows}
    assert "plate1_A01_1_cell_4" in ids and "plate1_A01_1_cell_5" not in ids
    assert len(ids) == len(rows)


def test_a_generated_set_is_cut_on_read_with_the_store_view(project):
    from spacr.annotation_dataset import CropSetSource, store_view
    from spacr.crop_store import CropGeometry, cut_objects, read_crops
    from spacr.crops import crop_view, open_merged_field

    report = _generate(project)
    source = CropSetSource(str(project), report["set"])
    row = [r for r in source.rows() if r["object_id"] == "plate1_A01_1_cell_4"][0]
    shown = source.get({"object_id": row["object_id"]})
    assert shown.dtype == np.uint8 and shown.shape[2] == 3
    field = open_merged_field(str(project / "merged" / "plate1_A01_1.npy"))
    rec = next(cut_objects(field, None, CropGeometry(channels=(0, 1, 2)), objects=[4]))
    assert np.array_equal(shown, crop_view(rec["pixels"], rec["mask"], store_view()))
    assert np.array_equal(shown, read_crops(str(project), [row], view=store_view())[0])


def test_the_model_lists_a_new_set_and_a_legacy_png_list_set_and_edits_both(project):
    """A store project holding a png_list_2 table: both sets are listed and both save annotations."""
    from spacr.annotation_dataset import AnnotationSetModel, annotation_sets

    legacy_png = project / "data_2" / "plate1_A01_1_o4.png"
    legacy_png.parent.mkdir()
    from PIL import Image
    import pandas as pd
    from spacr import store

    Image.fromarray(np.full((8, 9, 3), 77, np.uint8)).save(legacy_png)
    store.write_table(str(project / "measurements"), "png_list_2", pd.DataFrame({
        "png_path": [str(legacy_png)], "file_name": [legacy_png.name],
        "annotate": pd.array([None], dtype="Int64")}), plate="plate1", well="A01", sort_by=None)
    store.register(str(project / "measurements"))
    report = _generate(project)

    sets = {s.table: s for s in annotation_sets(str(project))}
    assert sets["crop_sets:" + report["set"]].kind == "crop_set"
    assert sets["crop_sets:" + report["set"]].count == report["written"]
    assert sets["png_list_2"].kind == "png_list" and sets["png_list_2"].count == 1
    assert not any(s.pixels_editable for s in sets.values())

    new = AnnotationSetModel(str(project), sets["crop_sets:" + report["set"]])
    old = AnnotationSetModel(str(project), sets["png_list_2"])
    first = new.page(0, 3)
    assert len(first) == 3 and all(a is None for _i, a in first)
    assert new.crops([first[0][0]])[0].dtype == np.uint8
    assert new.annotate({first[0][0]: 2}) == 1
    assert dict(new.page(0, 3))[first[0][0]] == 2 and new.class_counts() == [(2, 1)]
    legacy_before = legacy_png.read_bytes()
    assert old.crops([str(legacy_png)])[0].shape == (8, 9, 3)
    old.annotate({str(legacy_png): 1})
    assert old.page(0, 5)[0][1] == 1 and old.class_counts() == [(1, 1)]
    assert legacy_png.read_bytes() == legacy_before


def test_a_db_only_project_keeps_its_png_list_when_a_set_is_generated(project):
    """measurements.db alone with png_list_1: generating is refused, png_list_1 stays listed and editable."""
    import sqlite3

    from spacr.annotation_dataset import AnnotationSetModel, annotation_sets

    db = project / "measurements" / "measurements.db"
    db.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(db)
    con.execute('CREATE TABLE "png_list_1" (png_path TEXT, file_name TEXT, annotate INTEGER)')
    con.execute("INSERT INTO png_list_1 VALUES ('a.png', 'a.png', NULL)")
    con.commit()
    con.close()
    report = _generate(project)
    assert report["written"] == 0 and report["set"] == "" and "old measurements.db" in " ".join(report["trouble"])
    assert not (project / "measurements" / "spacr.duckdb").exists()
    listed = annotation_sets(str(project))
    assert [(s.kind, s.table) for s in listed] == [("png_list", "png_list_1")]
    model = AnnotationSetModel(str(project), listed[0])
    model.annotate({"a.png": 3})
    assert model.page(0, 5) == [("a.png", 3)]


def test_a_legacy_db_with_cell_tables_and_no_png_list_is_refused_and_stays_readable(project):
    """Measurement tables alone are enough to refuse: no catalog is created, the tables stay readable."""
    import sqlite3

    from spacr.crop_store import write_crop_set

    db = project / "measurements" / "measurements.db"
    db.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE cell (objectID INTEGER, cell_area REAL)")
    con.execute("INSERT INTO cell VALUES (1, 12.5)")
    con.commit()
    con.close()
    for stream_source in ("array", "database"):
        report = _generate(project, stream_source=stream_source)
        assert report["written"] == 0 and report["set"] == ""
        assert "old measurements.db" in " ".join(report["trouble"]) and "migrate" in report["trouble"][0]
    with pytest.raises(ValueError, match="old measurements.db"):
        write_crop_set(str(project), "x", [], {})
    assert not (project / "measurements" / "spacr.duckdb").exists()
    from spacr.measurement_store import connect

    with connect(str(db), readonly=True) as live:
        assert live.execute("select cell_area from cell").fetchall() == [(12.5,)]


def test_thumbnails_are_cut_by_object_id_and_equal_the_crop_view(project):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from spacr.annotation_dataset import CropSetSource, store_view
    from spacr.crop_store import CropGeometry, cut_objects
    from spacr.crops import crop_view, open_merged_field
    from spacr.qt.crop_thumbs import CropThumbnails

    QApplication.instance() or QApplication([])
    report = _generate(project)
    source = CropSetSource(str(project), report["set"])
    thumbs = CropThumbnails(str(project / "measurements" / "measurements.db"), size=256)
    thumbs.set_crop_rows(str(project), source.rows())
    oid = "plate1_A01_1_cell_4"
    assert thumbs.peek_object(oid) is None
    pix = thumbs.pixmap_object(oid)
    assert pix is not None and thumbs.peek_object(oid) is pix
    image = pix.toImage().convertToFormat(QImage.Format_RGB888)
    got = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())[
        :, :image.width() * 3].reshape(image.height(), image.width(), 3)
    field = open_merged_field(str(project / "merged" / "plate1_A01_1.npy"))
    rec = next(cut_objects(field, None, CropGeometry(channels=(0, 1, 2)), objects=[4]))
    assert np.array_equal(got, crop_view(rec["pixels"], rec["mask"], store_view()))
    assert thumbs.pixmap_object("no_such_object") is None
