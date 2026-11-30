"""Item 1076 steps 3a/3b: extract_crop, crop_object, crop_at and crops_from_merged are callers of the one cutter."""
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent / "data" / "crops_1076"))
import golden_cases as gc  # noqa: E402

from spacr import crop_source, crops, object_classifier  # noqa: E402

DATASETS = ["syn", pytest.param("ex", marks=pytest.mark.skipif(
    not gc.EXAMPLE.is_dir(), reason="the tutorial example_measure data is not downloaded"))]


@pytest.fixture(scope="module")
def syn_project(tmp_path_factory):
    return gc.project_for("syn", tmp_path_factory.mktemp("crops1076ab"))


def _got_and_golden(dataset, syn_project):
    project = syn_project if dataset == "syn" else gc.EXAMPLE
    return gc.compute(dataset, project), gc.load(dataset)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("caller", ["extract_crop", "crop_object", "crops_from_merged", "crop_at"])
def test_each_switched_function_equals_its_golden_bytes(dataset, caller, syn_project):
    got, golden = _got_and_golden(dataset, syn_project)
    keys = [k for k in golden if k.startswith(caller + "/")]
    assert keys
    for key in keys:
        assert got[key].dtype == golden[key].dtype and np.array_equal(got[key], golden[key]), key


@pytest.mark.parametrize("dataset", DATASETS)
def test_merged_crop_source_rows_equal_extract_crop(dataset, syn_project):
    """MergedCropSource.get_array / get_many cut through the same cutter, one row or a batch."""
    project = syn_project if dataset == "syn" else gc.EXAMPLE
    fields, n_int, dims, size, _png = gc.DATASETS[dataset]
    path = str(Path(project) / "merged" / fields[0])
    data = np.load(path)
    labels = gc.pick_labels(data[:, :, dims["cell"]], 3)
    spec = crops.CropSpec(merged_path=path, object_type="cell", size=size, raw=True,
                          channels=tuple(range(min(3, n_int))), mask_dims=dims)
    source = crops.MergedCropSource(spec)
    rows = [{"merged_path": path, "object_label": lab} for lab in labels]
    for row, many in zip(rows, source.get_many(rows)):
        assert np.array_equal(many, crops.png_view(source.get_array(row)))


def test_crop_objects_keeps_the_given_order_and_none_for_absent_labels(syn_project):
    data = np.load(Path(syn_project) / "merged" / gc.DATASETS["syn"][0][0])
    mask = data[:, :, 3]
    one = [crop_source.crop_object(data, mask, v, channels=[0, 1, 2]) for v in (6, 5, 4)]
    many = crop_source.crop_objects(data, mask, [6, 5, 4], channels=[0, 1, 2])
    assert many[1] is None and one[1] is None
    for a, b in zip(one, many):
        assert (a is None) == (b is None) and (a is None or (a.dtype == b.dtype and np.array_equal(a, b)))
    assert [v for v, _ in crop_source.crops_from_merged(
        data, {"object_array": "cell", "cell_mask_dim": 3, "extract_channels": [0]}, labels=[6, 4])] == [6, 4]


def test_the_object_classifier_cuts_through_the_shared_helper(syn_project):
    data = np.load(Path(syn_project) / "merged" / gc.DATASETS["syn"][0][0])
    crops_ = object_classifier._crops_for(data[:, :, :3], data[:, :, 3], [4, 5, 6], channels=[0, 1, 2],
                                          size=None, shape="object", padding=2)
    assert crops_[1] is None
    expected = crop_source.crop_object(data, data[:, :, 3], 4, channels=[0, 1, 2], shape="object", padding=2)
    assert np.array_equal(crops_[0], expected)


def test_the_duplicated_cutting_code_is_gone():
    """One implementation: no bbox scans, window arithmetic or dilation left in the switched files."""
    assert not hasattr(crops, "_region_for") or "_binary_dilate" not in inspect.getsource(crops._crop_from_field)
    source = inspect.getsource(crop_source)
    assert "np.pad(" not in source and "astype(np.float32)\n    if shape" not in source
    assert "cut_array" in inspect.getsource(crop_source.crop_objects)
    assert "cut_objects" in inspect.getsource(crops._crop_from_field)
