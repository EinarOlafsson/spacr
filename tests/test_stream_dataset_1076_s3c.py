"""Item 1076 step 3c: stream_dataset cuts with the one cutter and writes crop sets."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "data" / "crops_1076"))
import golden_cases as gc  # noqa: E402

from spacr import stream_dataset as sd  # noqa: E402
from spacr.crop_store import CropGeometry, cut_array, read_crop_set, read_crops  # noqa: E402

DIMS = {"cell": 3, "nucleus": 4}


@pytest.fixture
def legacy(tmp_path):
    return gc.make_synthetic(tmp_path)


@pytest.fixture
def store_project(tmp_path):
    """The synthetic project in fov.ome.zarr only: its merged/*.npy are gone."""
    from spacr import image_store

    project = gc.make_synthetic(tmp_path)
    image_store.export_merged(project, "ome-zarr", channel_names=["a", "b", "c"])
    shutil.rmtree(project / "merged")
    return project


def _collect(sink):
    def write(path, array):
        sink[Path(path).name] = np.asarray(array)
    return write


@pytest.mark.parametrize("kind", ["legacy", "store"])
@pytest.mark.parametrize("bounding", [True, False])
def test_streamed_crops_equal_the_golden_bytes(kind, bounding, request):
    project = request.getfixturevalue("legacy" if kind == "legacy" else "store_project")
    golden = gc.load("syn")
    merged = str(project / "merged")
    selection = sd.selection_from_arrays(merged, mask_dims=DIMS)
    got = {}
    report = sd.stream(selection, merged, str(project / "out"), channel_arrays=[0, 1], mask_dims=DIMS,
                       bounding_box=bounding, crop_mode="cell", write=_collect(got))
    assert report["written"] == len(got) == len(report["written_rows"]) == len(report["crop_rows"])
    checked = 0
    for key, value in golden.items():
        caller, case, tag, label, what = key.split("/")
        if caller != "stream_cut" or case != f"b{int(bounding)}":
            continue
        name = sd.crop_name(tag, int(label), crop_mode="cell")
        crop = next(v for k, v in got.items() if k.startswith(name.rsplit(".", 1)[0]))
        assert crop.dtype == value.dtype and np.array_equal(crop, value), key
        checked += 1
    assert checked >= 4


def test_a_store_project_streams_with_no_npy_read_or_written(store_project, monkeypatch):
    loaded = []
    real = np.load
    monkeypatch.setattr(np, "load", lambda *a, **k: (loaded.append(a), real(*a, **k))[1])
    report = sd.stream_dataset({"src": str(store_project), "object_array": "cell",
                                "channel_arrays": [0, 1, 2], "mask_dims": DIMS,
                                "test_split": 0.25}, str(store_project / "sets" / "tr"))
    assert not [a for a in loaded if str(a[0]).startswith(str(store_project))]
    assert report["written"] > 0 and report["crop_set"] == "tr"
    rows = read_crop_set(store_project, "tr")
    assert len(rows) == report["written"] and all(r["pooled"] for r in rows)
    assert (store_project / "datasets" / "tr.ome.zarr").is_dir()
    assert not list((store_project / "sets").rglob("*.npy"))
    # the pooled pixels are the one cutter's crops
    data = {}
    for name in ("plate1_A01_1", "plate1_A01_2", "plate1_B02_1", "plate1_B02_2"):
        data[name] = None
    by_id = {r["crop_key"]: r for r in rows}   # item 1148: the text key is crop_key
    row = by_id["plate1_A01_1_cell_4"]
    (pixels, _mask), = read_crops(store_project, [row])
    from spacr import image_store

    stack = image_store._read_field(str(store_project / "fov.ome.zarr" / "plate1_A01_1.npy"))
    (rec,) = cut_array(stack, stack[..., 3], CropGeometry(channels=(0, 1, 2)), objects=[4], channels_last=True)
    assert np.array_equal(pixels, rec["pixels"])


def test_a_padded_window_off_the_field_is_cut_again_from_its_geometry(store_project):
    geometry = CropGeometry(box="window", size=(30, 30), edge="pad", keep="object", channels=(0, 1, 2))
    merged = str(store_project / "merged")
    selection = sd.selection_from_arrays(merged, mask_dims=DIMS)
    report = sd.stream(selection, merged, str(store_project / "o"), mask_dims=DIMS, crop_mode="cell",
                       write=lambda *a: None, geometry=geometry)
    from spacr import image_store
    from spacr.crop_store import write_crop_set

    rows = [r for r in report["crop_rows"] if r["plate"] == "plate1" and r["well"] == "A01" and r["field"] == 1]
    assert any(r["bbox_y0"] < 0 or r["bbox_x0"] < 0 or r["bbox_y1"] > 96 or r["bbox_x1"] > 112 for r in rows)
    stack = image_store._read_field(str(store_project / "fov.ome.zarr" / "plate1_A01_1.npy"))
    expected = {rec["object_label"]: rec for rec in cut_array(
        stack, stack[..., 3], geometry, channels_last=True)}
    cuts = read_crops(store_project, rows)
    for row, (pixels, mask) in zip(rows, cuts):
        rec = expected[row["object_label"]]
        assert pixels.shape == rec["pixels"].shape == (3, 30, 30)
        assert np.array_equal(pixels, rec["pixels"]) and np.array_equal(mask, rec["mask"])
    stored = write_crop_set(store_project, "win", rows, geometry, pooled=True)
    again = read_crops(store_project, stored)
    for (p1, _), (p2, _) in zip(cuts, again):
        assert np.array_equal(p1, p2)


def test_the_selection_of_a_store_project_names_its_objects(store_project):
    table = sd.selection_from_arrays(str(store_project / "merged"), mask_dims=DIMS)
    assert len(table) == 4 * 5 and set(table["objectID"]) == {"1", "2", "3", "4", "6"}
