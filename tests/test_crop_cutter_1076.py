"""Item 1076: one crop cutter, one crop reader. Byte equality against the golden crops of nightly."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "data" / "crops_1076"))
import golden_cases as gc  # noqa: E402

from spacr import crop_source  # noqa: E402
from spacr.crop_store import CropGeometry, cut_array, cut_objects  # noqa: E402
from spacr.crops import extract_crop, open_merged_field  # noqa: E402

#: Pillow 13.0 changed its bicubic resampling. The golden crops were recorded with it, and
#: Pillow 10.2 to 12.3 give the same different bytes (measured against the golden crops):
#: up to 12 grey levels on the 30x26 Measure previews of the synthetic field, 8 on the example
#: field's, and 1 on the PNGs Annotate writes. From Pillow 13 the equality stays exact.
PILLOW_BICUBIC_TOLERANCE = 12


def _pillow_resamples_like_the_golden_crops():
    import PIL
    return int(PIL.__version__.split(".")[0]) >= 13


def _resampled_equal(got, want):
    """Exact on Pillow >= 13; within :data:`PILLOW_BICUBIC_TOLERANCE` grey levels below it."""
    if got.shape != want.shape or got.dtype != want.dtype:
        return False
    if _pillow_resamples_like_the_golden_crops():
        return bool(np.array_equal(got, want))
    return int(np.abs(got.astype(np.int32) - want.astype(np.int32)).max(initial=0)) <= PILLOW_BICUBIC_TOLERANCE


def _is_pillow_resampled(key):
    return key.startswith("crop_objects_from_array/sized/") or (
        key.startswith("save_object_crop/") and key.endswith("/png"))


DATASETS = ["syn", pytest.param("ex", marks=pytest.mark.skipif(
    not gc.EXAMPLE.is_dir(), reason="the tutorial example_measure data is not downloaded"))]


@pytest.fixture(scope="module")
def syn_project(tmp_path_factory):
    return gc.project_for("syn", tmp_path_factory.mktemp("crops1076"))


def _project(dataset, syn_project):
    return syn_project if dataset == "syn" else gc.EXAMPLE


def _field(dataset, project, index=0):
    fields, n_int, dims, size, png = gc.DATASETS[dataset]
    name = fields[index]
    data = np.load(Path(project) / "merged" / name)
    return name, data, n_int, dims, size, gc.pick_labels(data[:, :, dims["cell"]], 5 if dataset == "syn" else 3)


def _key(caller, case, tag, label, what):
    return f"{caller}/{case}/{tag}/{label}/{what}"


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_current_caller_still_returns_its_golden_crops(dataset, syn_project):
    """The callers the cutter replaces keep their bytes: the golden files are from nightly."""
    got = gc.compute(dataset, _project(dataset, syn_project))
    golden = gc.load(dataset)
    assert set(got) >= set(golden)
    for key, value in golden.items():
        if _is_pillow_resampled(key):
            assert _resampled_equal(got[key], value), key
        else:
            assert got[key].dtype == value.dtype and np.array_equal(got[key], value), key


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("margin,zero", [(0, False), (3, False), (2, True)])
def test_cut_objects_equals_cut_crops_and_the_streamed_cut(dataset, margin, zero, syn_project):
    """bbox + margin + clip (Measure, OPS, the streamer) is the golden cut_crops, byte for byte."""
    golden = gc.load(dataset)
    for index in (0, 1):
        name, data, n_int, dims, _size, labels = _field(dataset, _project(dataset, syn_project), index)
        tag = name[:-4]
        geometry = CropGeometry(box="bbox", margin=margin, edge="clip",
                                keep="object" if zero else "all", mask="labels")
        image = np.moveaxis(data[:, :, :n_int], -1, 0)
        planes = {"cell": data[:, :, dims["cell"]], "nucleus": data[:, :, dims["nucleus"]]}
        records = list(cut_objects(image, planes["cell"], geometry, objects=labels, all_labels=planes))
        assert [r["object_label"] for r in records] == labels
        for rec in records:
            case, lab = f"m{margin}z{int(zero)}", rec["object_label"]
            for what, value in (("pixels", rec["pixels"]), ("mask", rec["mask"]),
                                ("labels_cell", rec["labels"]["cell"]),
                                ("labels_nucleus", rec["labels"]["nucleus"])):
                expected = golden[_key("cut_crops", case, tag, lab, what)]
                assert value.dtype == expected.dtype and np.array_equal(value, expected), (case, lab, what)
            box = [rec[k] for k in ("bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "clipped_at_edge")]
            assert np.array_equal(box, golden[_key("cut_crops", case, tag, lab, "box")])
            assert json.loads(rec["geometry"])["margin"] == margin


@pytest.mark.parametrize("dataset", DATASETS)
def test_cut_objects_on_a_merged_field_equals_the_array_cut(dataset, syn_project):
    """The windowed MergedField source cuts the same bytes as the in-memory array."""
    project = _project(dataset, syn_project)
    name, data, n_int, dims, _size, labels = _field(dataset, project)
    geometry = CropGeometry(box="bbox", margin=3, edge="clip", channels=tuple(range(n_int)))
    field = open_merged_field(str(Path(project) / "merged" / name))
    by_field = list(cut_objects(field, None, geometry, objects=labels))
    by_array = list(cut_array(data, data[:, :, dims["cell"]], geometry, objects=labels, channels_last=True))
    assert len(by_field) == len(by_array) == len(labels)
    for a, b in zip(by_field, by_array):
        assert a["pixels"].dtype == b["pixels"].dtype and np.array_equal(a["pixels"], b["pixels"])
        assert np.array_equal(a["mask"], b["mask"])


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("case", ["raw", "bboxbuf", "dilate", "given", "tworaw"])
def test_window_geometry_equals_extract_crop(dataset, case, syn_project):
    """window + pad + keep + dilate (MergedCropSource, extract_crop) cuts the golden C2 pixels."""
    golden = gc.load(dataset)
    project = _project(dataset, syn_project)
    for index in (0, 1):
        name, data, n_int, dims, (width, height), labels = _field(dataset, project, index)
        tag = name[:-4]
        two = case == "tworaw"
        geometry = CropGeometry(
            box="window", size=(height, width), centre="centroid", edge="pad",
            keep="object_bbox" if case in ("bboxbuf", "given") else "object",
            buffer=4 if case == "bboxbuf" else 10,
            dilate_ratio=0.3 if case == "dilate" else 0.0,
            channels=(0, 1) if two else tuple(range(min(3, n_int))))
        field = open_merged_field(str(Path(project) / "merged" / name))
        boxes = None
        if case == "given":
            boxes = {lab: gc._box(data[:, :, dims["cell"]], lab) for lab in labels}
            geometry = CropGeometry(**{**geometry.__dict__, "buffer": 10})
        for rec in cut_objects(field, None, geometry, objects=labels, bboxes=boxes):
            lab = rec["object_label"]
            crop = np.moveaxis(rec["pixels"], 0, -1)
            if crop.shape[2] == 2:                      # extract_crop pads two channels (a view)
                crop = np.dstack((crop, np.zeros_like(crop[:, :, 0])))
            expected = golden[_key("extract_crop", case, tag, lab, "crop")]
            assert crop.dtype == expected.dtype and np.array_equal(crop, expected), (case, tag, lab)


@pytest.mark.parametrize("dataset", DATASETS)
def test_bbox_geometry_equals_crop_object_and_crop_at(dataset, syn_project):
    """C3: bbox + clip + float32 view is crop_object; the coordinate window is crop_at."""
    golden = gc.load(dataset)
    project = _project(dataset, syn_project)
    name, data, n_int, dims, _size, labels = _field(dataset, project)
    tag = name[:-4]
    cell = data[:, :, dims["cell"]]
    channels = tuple(range(n_int))
    for shape, keep in (("bounding_box", "all"), ("object", "object")):
        for padding in (0, 3):
            geometry = CropGeometry(box="bbox", margin=padding, keep=keep, channels=channels)
            for rec in cut_array(data, cell, geometry, objects=labels, channels_last=True):
                lab = rec["object_label"]
                crop = np.moveaxis(rec["pixels"], 0, -1).astype(np.float32)
                expected = golden.get(_key("crop_object", f"{shape}p{padding}sNone", tag, lab, "crop"))
                if expected is not None:
                    assert expected.dtype == crop.dtype and np.array_equal(crop, expected)
                resized = crop_source._resize(crop, 24)
                assert np.array_equal(resized, golden[_key("crop_object", f"{shape}p{padding}s24", tag, lab, "crop")])
    h, w = data.shape[:2]
    for case, (r, c) in {"mid": (h / 2, w / 2), "corner": (1.5, 2.5), "tie": (10.5, 11.5),
                         "edge": (h - 2, w - 1), "off": (-500, -500)}.items():
        geometry = CropGeometry(box="window", size=(17, 17), centre="coordinates", edge="pad",
                                channels=channels[:3])
        (rec,) = list(cut_array(data, cell, geometry, centres=[(r, c)], channels_last=True))
        expected = golden[_key("crop_at", case, tag, 0, "crop")]
        if expected.size == 0:
            assert rec["off_field"]
        else:
            assert not rec["off_field"]
            assert np.array_equal(np.moveaxis(rec["pixels"], 0, -1).astype(np.float32), expected)


def test_flags_mask_marks_own_other_and_off_field(syn_project):
    """mask='flags': 1 own object, 2 any nucleus (also the own cell's), 4 another cell, 8 outside the field."""
    name, data, n_int, dims, _size, _labels = _field("syn", syn_project)
    geometry = CropGeometry(box="window", size=(40, 40), edge="pad", mask="flags", channels=(0, 1, 2))
    field = open_merged_field(str(Path(syn_project) / "merged" / name))
    recs = {r["object_label"]: r for r in cut_objects(field, None, geometry, objects=[1, 4])}
    assert recs[1]["mask"].dtype == np.uint8
    assert recs[1]["mask"].shape == (40, 40)
    assert (recs[1]["mask"] & 8).any() and (recs[1]["mask"] & 1).any()
    own = recs[4]["mask"] & 1
    assert own.sum() == (data[:, :, 3] == 4).sum()
    nucleus = data[:, :, dims["nucleus"]]
    assert ((recs[4]["mask"] & 2) != 0).sum() > 0       # the object's own nucleus is flagged, as write_crop_shard always did
    assert np.array_equal((recs[4]["mask"] & 2) != 0, np.pad(nucleus, 40)[recs[4]["bbox_y0"] + 40:recs[4]["bbox_y1"] + 40, recs[4]["bbox_x0"] + 40:recs[4]["bbox_x1"] + 40] > 0)


def test_geometry_round_trips_and_refuses_bad_recipes():
    g = CropGeometry(box="window", size=(10, 12), edge="pad", keep="object", channels=(2, 0))
    assert CropGeometry.from_json(g.to_json()) == g
    with pytest.raises(ValueError):
        CropGeometry(box="window")
    with pytest.raises(ValueError):
        CropGeometry(edge="wrap")
    with pytest.raises(ValueError):
        CropGeometry(channels=(-1,))


def test_open_merged_field_windows_a_store_field(tmp_path):
    """fov.ome.zarr fields read by window: equal to the whole-field slice, and never read whole."""
    from spacr import image_store
    from spacr.crop_store import _StoreArray

    project = gc.make_synthetic(tmp_path)
    image_store.export_merged(project, "ome-zarr", channel_names=["a", "b", "c"])
    name = "plate1_A01_1.npy"
    path = str(project / "fov.ome.zarr" / name)
    whole = image_store._read_field(path)
    npy = np.load(project / "merged" / name)
    assert np.array_equal(whole, npy)
    field = open_merged_field(path, use_cache=False)
    assert isinstance(field.array, _StoreArray)
    assert field.shape == whole.shape and field.dtype == whole.dtype
    assert np.array_equal(field.array[10:30, 5:40, 1], whole[10:30, 5:40, 1])
    assert np.array_equal(field.array[..., 3], whole[..., 3])
    assert np.array_equal(field.array[:, :, 4], whole[:, :, 4])
    assert np.array_equal(field.read_window(-5, 20, 100, 130, [2, 0]), open_merged_field(
        str(project / "merged" / name), use_cache=False).read_window(-5, 20, 100, 130, [2, 0]))
    assert np.array_equal(field.mask_plane("cell"), npy[:, :, 3])
    geometry = CropGeometry(box="window", size=(30, 30), edge="pad", keep="object", channels=(0, 1, 2))
    stored = list(cut_objects(field, None, geometry))
    original = list(cut_objects(open_merged_field(str(project / "merged" / name), use_cache=False), None, geometry))
    assert len(stored) == len(original) > 0
    for a, b in zip(stored, original):
        assert np.array_equal(a["pixels"], b["pixels"]) and np.array_equal(a["mask"], b["mask"])


def test_a_window_cut_reads_boxes_not_the_field(tmp_path, monkeypatch):
    """No whole-field read: a crop of a store field touches only its box of the image planes."""
    from spacr import image_store
    from spacr.crop_store import _StoreArray

    project = gc.make_synthetic(tmp_path)
    image_store.export_merged(project, "ome-zarr", channel_names=["a", "b", "c"])
    path = str(project / "fov.ome.zarr" / "plate1_A01_1.npy")
    reads = []
    original = _StoreArray._plane

    def spy(self, plane, y0, y1, x0, x1):
        reads.append((plane, y1 - y0, x1 - x0))
        return original(self, plane, y0, y1, x0, x1)

    monkeypatch.setattr(_StoreArray, "_plane", spy)
    monkeypatch.setattr(image_store, "_read_field", lambda *a, **k: pytest.fail("whole field read"))
    field = open_merged_field(path, use_cache=False)
    reads.clear()
    geometry = CropGeometry(box="bbox", margin=2, channels=(0, 1, 2))
    list(cut_objects(field, None, geometry, objects=[4], bboxes={4: (20, 40, 30, 50)}))
    pixel_reads = [r for r in reads if r[0] < 3]
    assert pixel_reads and all(h * w < 96 * 112 // 4 for _p, h, w in pixel_reads)


# ---------------------------------------------------------------- step 2: views, read_crops(view=), crop sets

from spacr.crops import CropView, crop_view, field_percentiles  # noqa: E402


def _window_geometry(dataset, case, size, n_int):
    (width, height) = size
    two = case == "tworaw"
    return CropGeometry(box="window", size=(height, width), edge="pad", keep="object",
                        channels=(0, 1) if two else tuple(range(min(3, n_int))))


@pytest.mark.parametrize("dataset", DATASETS)
def test_display_view_equals_the_store_crop_reader_rgb(dataset, syn_project):
    """CropView(display) is OmeZarrCropSource._rgb for every channel choice."""
    from spacr.crop_store import OmeZarrCropSource

    name, data, n_int, dims, _size, labels = _field(dataset, _project(dataset, syn_project))
    (rec,) = list(cut_array(data, data[:, :, dims["cell"]], CropGeometry(margin=2, channels=tuple(range(n_int))),
                            objects=labels[:1], channels_last=True))
    for channels in ([0, 1, 2], [2, 0], [1], None):
        source = OmeZarrCropSource(channels=channels)
        expected = source._rgb(rec["pixels"])
        rgb = (tuple(channels) + (None,) * 3)[:3] if channels is not None else None
        got = crop_view(rec["pixels"], rec["mask"], CropView(stretch="display", to="rgb_uint8", rgb=rgb))
        assert got.dtype == np.uint8 and np.array_equal(got, expected), channels


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("case", ["raw", "stretch", "p199", "p199fov", "two", "tworaw"])
def test_measure_png_view_equals_extract_crop(dataset, case, syn_project):
    """The stretched PNG-path crop is the raw cut plus CropView(measure_png), for crop or field percentiles."""
    golden = gc.load(dataset)
    project = _project(dataset, syn_project)
    name, data, n_int, dims, size, labels = _field(dataset, project)
    tag = name[:-4]
    geometry = _window_geometry(dataset, case, size, n_int)
    field = open_merged_field(str(Path(project) / "merged" / name))
    view = {"raw": CropView(rgb=(0, 1, 2)),
            "stretch": CropView(stretch="measure_png"),
            "p199": CropView(stretch="measure_png", percentiles=(1, 99)),
            "p199fov": CropView(stretch="measure_png", stretch_by="field", percentiles=(1, 99)),
            "two": CropView(stretch="measure_png"),
            "tworaw": CropView(rgb=(0, 1, None))}[case]
    if case in ("two",):
        geometry = CropGeometry(**{**geometry.__dict__, "channels": (0, 1)})
    listed = field_percentiles(field, geometry.channels, (1, 99)) if case == "p199fov" else None
    for rec in cut_objects(field, None, geometry, objects=labels):
        out = crop_view(rec["pixels"], rec["mask"], view, percentile_list=listed)
        expected = golden[_key("extract_crop", case, tag, rec["object_label"], "crop")]
        assert out.dtype == expected.dtype and np.array_equal(out, expected), (case, rec["object_label"])


@pytest.mark.parametrize("dataset", DATASETS)
def test_float32_nearest_view_equals_crop_object_resize(dataset, syn_project):
    name, data, n_int, dims, _size, labels = _field(dataset, _project(dataset, syn_project))
    golden = gc.load(dataset)
    view = CropView(to="float32", resize="nearest_square", out_size=(24, 24))
    for rec in cut_array(data, data[:, :, dims["cell"]], CropGeometry(channels=tuple(range(n_int))),
                         objects=labels, channels_last=True):
        out = crop_view(rec["pixels"], rec["mask"], view)
        expected = golden[_key("crop_object", "bounding_boxp0s24", name[:-4], rec["object_label"], "crop")]
        assert out.dtype == expected.dtype and np.array_equal(out, expected)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_annotate_png_view_equals_the_written_png(dataset, n, syn_project):
    """max_joint + rgb_uint8 + PIL bicubic is the PNG Annotate writes; the native view is its .npy."""
    name, data, n_int, dims, _size, labels = _field(dataset, _project(dataset, syn_project))
    if n > n_int:
        pytest.skip("the field has fewer channels")
    png_size = gc.DATASETS[dataset][4]
    golden = gc.load(dataset)
    label = labels[-1]
    (rec,) = list(cut_array(data, data[:, :, dims["cell"]], CropGeometry(channels=tuple(range(n))),
                            objects=[label], channels_last=True))
    out = crop_view(rec["pixels"], rec["mask"], CropView(
        stretch="max_joint", to="rgb_uint8", resize="pil_bicubic", out_size=png_size))
    expected = golden[_key("save_object_crop", f"n{n}", name[:-4], label, "png")]
    assert out.shape[:2] == expected.shape[:2]
    if expected.ndim == 2:
        for c in range(3):
            assert _resampled_equal(out[..., c], expected)
    else:
        assert _resampled_equal(out, expected)
    if n > 3:
        native = crop_view(rec["pixels"], rec["mask"], CropView(to="float32"))
        assert np.array_equal(native, golden[_key("save_object_crop", f"n{n}", name[:-4], label, "npy")])


def test_window_view_is_the_legacy_png_window(syn_project):
    """The object pixels alone in a window on the mask centroid equal the golden raw extract_crop."""
    golden = gc.load("syn")
    name, data, n_int, dims, (width, height), labels = _field("syn", syn_project)
    for rec in cut_array(data, data[:, :, dims["cell"]], CropGeometry(channels=(0, 1, 2)),
                         objects=labels, channels_last=True):
        view = CropView(resize="window", out_size=(width, height))
        out = crop_view(rec["pixels"], rec["mask"], view, origin=(rec["bbox_y0"], rec["bbox_x0"]))
        expected = golden[_key("extract_crop", "raw", name[:-4], rec["object_label"], "crop")]
        assert np.array_equal(out, expected), rec["object_label"]


def test_views_refuse_what_no_consumer_defines():
    with pytest.raises(ValueError):
        CropView(stretch="gamma")
    with pytest.raises(ValueError):
        CropView(resize="pil_bicubic")
    with pytest.raises(ValueError):
        CropView(stretch="max_joint", to="float32")
    with pytest.raises(ValueError):
        crop_view(np.zeros((3, 4, 4), np.uint16), None, CropView(stretch="measure_png", stretch_by="field"))


@pytest.fixture
def pooled_project(tmp_path):
    """Two wells of committed pool crops with their index rows."""
    from spacr.crop_store import CropPoolWriter, cut_crops

    rows = []
    for index, well in enumerate(("A01", "A02")):
        image = (np.arange(4 * 20 * 20).reshape(4, 20, 20) * (index + 3) % 60000 + 100).astype(np.uint16)
        labels = np.zeros((20, 20), np.uint16)
        labels[1:6, 1:7] = 1
        labels[9:17, 8:15] = 2
        writer = CropPoolWriter(tmp_path, "plate1", well, "cell", 4)
        writer.add(cut_crops(image, labels, margin=1), field=1)
        rows += writer.commit()["rows"]
    return tmp_path, rows


def test_read_crops_with_a_view_returns_the_viewed_crops(pooled_project):
    from spacr.crop_store import read_crops

    project, rows = pooled_project
    view = CropView(stretch="display", to="rgb_uint8", rgb=(0, 1, 2))
    raw = read_crops(project, rows)
    viewed = read_crops(project, rows, view=view)
    assert len(viewed) == len(rows)
    for (pixels, mask), shown in zip(raw, viewed):
        assert np.array_equal(shown, crop_view(pixels, mask, view))
        assert shown.dtype == np.uint8 and shown.shape[2] == 3


def test_a_crop_set_round_trips_through_the_store_and_writes_no_pictures(pooled_project):
    """write_crop_set + crop_sets: index-only and pooled sets read back, replace, annotate, coexist."""
    from spacr.crop_store import (CROP_SETS_TABLE, annotate_crop_set, crop_set_names, read_crop_set,
                                  read_crops, write_crop_set)

    project, rows = pooled_project
    before = {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}
    geometry = CropGeometry(box="bbox", margin=1)
    sample = [{**r, "annotate": None, "split": "train"} for r in rows]
    stored = write_crop_set(project, "set_a", sample, geometry, pooled=False)
    assert [r["object_id"] for r in stored] == [r["object_id"] for r in rows]
    back = read_crop_set(project, "set_a")
    assert sorted(r["object_id"] for r in back) == sorted(r["object_id"] for r in rows)
    by_id = {r["object_id"]: r for r in back}
    for row in rows:
        got = by_id[row["object_id"]]
        assert got["set_name"] == "set_a" and got["pooled"] is False and got["split"] == "train"
        assert CropGeometry.from_json(got["geometry"]) == geometry
        for column in ("crop_store", "crop_array", "offset", "height", "width", "bbox_y0"):
            assert got[column] == row[column], column
    raw = read_crops(project, rows)
    again = read_crops(project, [by_id[r["object_id"]] for r in rows])
    for (p1, m1), (p2, m2) in zip(raw, again):
        assert np.array_equal(p1, p2) and np.array_equal(m1, m2)
    names_files = {p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}
    new = {f for f in names_files - before if not f.startswith("measurements/")}
    assert not new, new
    assert not any(f.endswith((".png", ".npy")) or "png_list" in f for f in names_files)

    first = rows[0]["object_id"]
    assert annotate_crop_set(project, "set_a", {first: 7}) == 1
    assert {r["object_id"]: r["annotate"] for r in read_crop_set(project, "set_a")}[first] == 7

    pooled = write_crop_set(project, "train_b", sample, geometry, pooled=True)
    assert all(str(r["crop_store"]).startswith("datasets/") for r in pooled)
    assert (project / "datasets" / "train_b.ome.zarr").is_dir()
    assert crop_set_names(project) == ["set_a", "train_b"]
    stored_rows = {r["object_id"]: r for r in read_crop_set(project, "train_b")}
    for (p1, _m1), (p2, _m2) in zip(raw, read_crops(project, [stored_rows[r["object_id"]] for r in rows])):
        assert np.array_equal(p1, p2)
    assert {r["object_id"]: r["annotate"] for r in read_crop_set(project, "set_a")}[first] == 7

    write_crop_set(project, "set_a", sample[:1], geometry, pooled=False)       # replaces, keeps train_b
    assert len(read_crop_set(project, "set_a")) == 1 and len(read_crop_set(project, "train_b")) == len(rows)
    assert CROP_SETS_TABLE == "crop_sets"


def test_a_streamed_row_lives_in_a_crop_set_and_reads_back(syn_project):
    """Rows without pixels (a source field and a box) are cut on read: the set holds only the index."""
    from spacr.crop_store import read_crop_set, read_crops, write_crop_set

    name, data, n_int, dims, _size, labels = _field("syn", syn_project)
    geometry = CropGeometry(margin=3, channels=(0, 1, 2))
    rows = []
    for rec in cut_array(data, data[:, :, dims["cell"]], geometry, objects=labels, channels_last=True):
        rows.append({"object_id": f"x_{rec['object_label']}", "object_type": "cell", "plate": "plate1",
                     "well": "A01", "field": 1, "object_label": rec["object_label"],
                     "source_field": name, "source_channels": "0,1,2", "crop_dtype": "uint16",
                     "zero_outside": False, "label_classes": "cell",
                     **{k: rec[k] for k in ("bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1", "margin_px",
                                            "clipped_at_edge")}})
    project = syn_project
    write_crop_set(project, "streamed", rows, geometry, pooled=False)
    back = read_crop_set(project, "streamed")
    assert len(back) == len(rows) and all(r["source_field"] == name for r in back)
    cuts = read_crops(project, back)
    for (pixels, mask), rec in zip(cuts, cut_array(data, data[:, :, dims["cell"]], geometry,
                                                    objects=labels, channels_last=True)):
        assert np.array_equal(pixels, rec["pixels"]) and np.array_equal(mask, rec["mask"])


def test_rewriting_a_set_drops_the_wells_it_no_longer_has(pooled_project):
    """A well left with no rows of any set keeps nothing of the earlier write."""
    from spacr.crop_store import read_crop_set, write_crop_set

    project, rows = pooled_project
    geometry = CropGeometry()
    write_crop_set(project, "moving", rows, geometry)
    a02 = [r for r in rows if r["well"] == "A02"]
    write_crop_set(project, "moving", a02, geometry)
    back = read_crop_set(project, "moving")
    assert sorted(r["object_id"] for r in back) == sorted(r["object_id"] for r in a02)
    assert {r["well"] for r in back} == {"A02"}


def test_write_crop_shard_cuts_through_the_one_cutter_byte_equal(tmp_path):
    """Step 3f: the embedding crop shard (window, edge='pad', mask='flags') equals its nightly golden."""
    import shard_cases as sc

    got = sc.compute(tmp_path)
    want = sc.load()
    assert sorted(got) == sorted(want)
    for key in want:
        assert got[key].dtype == want[key].dtype and got[key].shape == want[key].shape, key
        np.testing.assert_array_equal(got[key], want[key], err_msg=key)


def test_embedding_profiles_has_no_cutting_of_its_own():
    import inspect

    from spacr import embedding_profiles as ep

    text = inspect.getsource(ep.write_crop_shard)
    assert "cut_objects" in text and "read_window" not in text and "read_mask_window" not in text
