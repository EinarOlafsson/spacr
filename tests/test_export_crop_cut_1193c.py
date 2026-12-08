"""Item 1193c: the 1193 export reads the crop index of the cut it delivers, and proves it.

``spacr crops --out DIR`` (item 1187c) writes the crops under ``DIR`` and
their index to ``DIR/measurements``; the project store may still hold the
index of an older cut. ``tools/export_1193_training_well.py --crop-out DIR``
reads the cut's own index, and every export checks the index it uses
against the ``index_sha256`` the cut wrote to the well's ``CROPS_DONE.json``,
refusing by name when they differ, so features are never paired with the
crops of another cut.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("zarr")

from spacr import crops as crops_module
from spacr.architecture_training import training_crop_index
from spacr.crop_store import _index_rows, class_dir, crop_index_digest
from tests.test_cut_project_crops_1187 import _build, models  # noqa: F401
from tests import test_ops_phenotype_run_v2 as fixture

ROOT = Path(__file__).resolve().parent.parent

#: The delivered files that must be byte-identical between two exports of one cut.
TRAINING_FILES = ("train/features.parquet", "train/crop_index.parquet",
                  "train/feature_columns.txt", "train/excluded_feature_columns.txt",
                  "train/clean_record.json", "eval_keys/keys.parquet")


def _tool():
    """The export tool, imported from tools/."""
    spec = importlib.util.spec_from_file_location(
        "export_1193_training_well", ROOT / "tools" / "export_1193_training_well.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export(run, out, scratch, *flags):
    """Run the export tool; returns its exit code."""
    return _tool().main([str(run), str(out), "--well", "A1", "--scratch", str(scratch),
                         "--memory-gb", "1", *flags])


@pytest.fixture
def run(tmp_path, models):
    """A finished run with saved crops; the project store holds the ph_crops index (96 px)."""
    root = tmp_path / "p"
    _build(root, True)
    return root / "run"


def test_a_cut_with_out_exports_the_same_files_as_a_registered_cut(run, tmp_path):
    first = tmp_path / "first"
    crops = first / "train" / "crops"
    report = crops_module.cut_project_crops(run, out=crops, register=True)
    assert report["wells"]["A1"]["index_sha256"] and report["wells"]["A1"]["cut_id"]
    assert not (crops / "measurements").exists()
    assert _export(run, first, tmp_path / "s1", "--crop-root", str(crops)) == 0
    one = json.loads((first / "manifest.json").read_text())
    assert one["crop_cut"] == {**{k: report["wells"]["A1"][k] for k in ("cut_id", "index_sha256")},
                               "counts_scope": "well", "fields": None}
    per_table = one["feature_candidates_per_table"]
    assert set(per_table) == {"cell", "nucleus", "cytoplasm"} and min(per_table.values()) > 0
    assert one["feature_candidates"] == sum(per_table.values())
    assert one["joined_tables"]["nucleus"]["cells_without_row"] == 0

    second = tmp_path / "second"
    shutil.copytree(first, second)
    for name in ("train/crop_index.parquet", "manifest.json", "MANIFEST.sha256"):
        (second / name).unlink()
    crops = second / "train" / "crops"
    shutil.rmtree(crops)
    again = crops_module.cut_project_crops(run, out=crops)
    assert (crops / "measurements").is_dir()
    assert _export(run, second, tmp_path / "s2", "--crop-out", str(crops)) == 0
    two = json.loads((second / "manifest.json").read_text())
    assert two["crop_cut"] == one["crop_cut"] == {
        **{k: again["wells"]["A1"][k] for k in ("cut_id", "index_sha256")},
        "counts_scope": "well", "fields": None}
    for name in TRAINING_FILES:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    assert two["crop_rows"] == one["crop_rows"] == 8


def test_a_stale_project_index_is_never_paired_with_a_fresh_cut(run, tmp_path, capsys):
    out = tmp_path / "deliver"
    crops = out / "train" / "crops"
    fresh = crops_module.cut_project_crops(run, out=crops, crop_size=48)
    stale = _index_rows(run / "measurements", fixture.PLATE, "A1", "cell")
    assert crop_index_digest(stale) != fresh["wells"]["A1"]["index_sha256"]

    assert _export(run, out, tmp_path / "s1", "--crop-root", str(crops)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["crop_cut"]["index_sha256"] == fresh["wells"]["A1"]["index_sha256"]
    rows, cut = training_crop_index(run, plate=fixture.PLATE, well="A1", crop_root=crops)
    assert cut["index_source"] == "cut" and crop_index_digest(rows) == cut["index_sha256"]

    shutil.rmtree(crops / "measurements")
    assert _export(run, out, tmp_path / "s2", "--crop-root", str(crops)) == 2
    err = capsys.readouterr().err
    assert "the project store" in err and "is not the index of the crops" in err
    assert _export(run, out, tmp_path / "s3", "--crop-out", str(crops)) == 2
    assert "holds no crop index" in capsys.readouterr().err


def test_a_crop_root_of_another_cut_refuses(run, tmp_path, capsys):
    out = tmp_path / "deliver"
    crops = out / "train" / "crops"
    other = tmp_path / "other"
    crops_module.cut_project_crops(run, out=crops, crop_size=48)
    crops_module.cut_project_crops(run, out=other, crop_size=64)
    shutil.rmtree(crops / "measurements")
    shutil.copytree(other / "measurements", crops / "measurements")
    assert _export(run, out, tmp_path / "s1", "--crop-out", str(crops)) == 2
    assert "is not the index of the crops under" in capsys.readouterr().err

    done = class_dir(crops, fixture.PLATE, "A1", "cell") / "CROPS_DONE.json"
    record = json.loads(done.read_text())
    record.pop("index_sha256")
    done.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="records no index_sha256"):
        training_crop_index(run, plate=fixture.PLATE, well="A1", crop_out=crops)
    done.unlink()
    with pytest.raises(ValueError, match="holds no spacr crops cut"):
        training_crop_index(run, plate=fixture.PLATE, well="A1", crop_root=crops)
    assert training_crop_index(run, plate=fixture.PLATE, well="A1") == (None, None)


def test_without_a_crop_root_only_features_and_keys_are_written(run, tmp_path, capsys):
    out = tmp_path / "deliver"
    assert _export(run, out, tmp_path / "s") == 0
    assert "writing features and keys only" in capsys.readouterr().err
    assert not (out / "train" / "crop_index.parquet").exists()
    assert json.loads((out / "manifest.json").read_text())["crop_cut"] is None
    assert _export(run, out, tmp_path / "s", "--crop-root", str(tmp_path / "outside")) == 2
    assert "must lie inside OUT" in capsys.readouterr().err


def test_no_index_anywhere_refuses(tmp_path):
    crops = tmp_path / "crops"
    done = class_dir(crops, "P", "A1", "cell") / "CROPS_DONE.json"
    done.parent.mkdir(parents=True)
    done.write_text(json.dumps({"crops": 0, "index_sha256": "x"}))
    (tmp_path / "project").mkdir()
    with pytest.raises(ValueError, match="no crop index of P A1"):
        training_crop_index(tmp_path / "project", plate="P", well="A1", crop_root=crops)


def test_the_digest_reads_missing_values_and_number_types_alike():
    import numpy as np
    import pandas as pd

    plain = [{"crop_key": "b", "site": 1, "offset": None, "pool_store": "p"},
             {"crop_key": "a", "site": 2, "offset": 3, "pool_store": "p"}]
    typed = pd.DataFrame({"crop_key": ["a", "b"], "site": [2.0, np.int64(1)],
                          "offset": pd.array([3, pd.NA], dtype="Int64"),
                          "crop_store": ["p", "p"], "other": [object(), [1]]})
    assert crop_index_digest(plain) == crop_index_digest(typed)
    assert crop_index_digest(plain) != crop_index_digest(plain[:1])
    assert crop_index_digest([{"crop_key": "a", "site": 1.5, "label": [1]}])


def test_the_store_export_carries_site_and_label_of_the_crop_index(run, tmp_path):
    """Item 1193g: site and label come from fieldID and object_label, agree with the crop index, and hold out fields."""
    import numpy as np
    import pandas as pd

    from spacr.architecture_training import held_out_fields, load_training_frame
    from spacr.ops_run_infra import integer_cell_key

    out = tmp_path / "deliver"
    crops = out / "train" / "crops"
    crops_module.cut_project_crops(run, out=crops)
    assert _export(run, out, tmp_path / "s", "--crop-out", str(crops)) == 0
    frame = load_training_frame(out / "train" / "features.parquet")
    assert list(frame.columns[:5]) == ["object_key", "plate", "well", "site", "label"]
    assert frame["site"].dtype == np.int64 and frame["label"].dtype == np.int64
    assert "fieldID" not in frame and "object_label" not in frame
    assert set(frame["site"]) == {0, 1}
    np.testing.assert_array_equal(frame["object_key"].to_numpy(np.int64),
                                  integer_cell_key(1, 1, frame["site"].to_numpy(), frame["label"].to_numpy()))
    index = load_training_frame(out / "train" / "crop_index.parquet")
    site_col = "site" if "site" in index else "field"
    label_col = "label" if "label" in index else "object_label"
    crop = index[["object_key", site_col, label_col]].rename(columns={site_col: "crop_site",
                                                                       label_col: "crop_label"})
    both = frame.merge(crop, on="object_key")
    assert len(both) == len(index) > 0
    assert (both["site"] == both["crop_site"].astype(np.int64)).all()
    assert (both["label"] == both["crop_label"].astype(np.int64)).all()
    held = held_out_fields(frame["plate"], frame["well"], frame["site"])
    assert held.shape == (len(frame),) and held.dtype == bool
    per_field = pd.Series(held).groupby(frame["site"].to_numpy()).nunique()
    assert (per_field == 1).all()
