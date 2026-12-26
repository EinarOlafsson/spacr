"""Measure gives the same tables and PNG crops in v1, a reorganized v1 and native v2.

Layout v2 puts the stack and masks Mask leaves under images/ and Measure's
PNG crop tree (data/) under measurements/. Same rows in the same order, same
bytes in every PNG.
"""
import os

import numpy as np
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from tests.layout_equivalence import (assert_tables_identical, assert_trees_identical,
                                      three_copies)
from tests.test_omezarr_native_0aj import _merge

NAMES = ("plate1_A01_1_1", "plate1_A01_2_1", "plate1_B03_1_1")


def _build(project, layout):
    """A Mask run before the merge, written where the layout keeps it."""
    from spacr import project_layout as pl

    project.mkdir(parents=True, exist_ok=True)
    if layout == "v2":
        pl.start(str(project), {"output_layout": "v2"})
    stack = pl.classic_dir(project, "stack")
    masks = pl.classic_dir(project, "masks")
    os.makedirs(stack)
    for role in ("cell", "nucleus"):
        os.makedirs(os.path.join(masks, f"{role}_mask_stack"))
    for i, name in enumerate(NAMES):
        rng = np.random.default_rng(i)
        cell = np.zeros((300, 270), np.int32)
        cell[10:120, 20:150] = 1
        cell[150:290, 100:260] = 2
        nucleus = np.zeros((300, 270), np.uint16)
        nucleus[30:60, 40:80] = 1
        nucleus[200:240, 150:200] = 2
        np.save(os.path.join(stack, f"{name}.npy"),
                rng.integers(0, 60000, (300, 270, 3)).astype(np.uint16))
        np.save(os.path.join(masks, "cell_mask_stack", f"{name}.npy"), cell)
        np.save(os.path.join(masks, "nucleus_mask_stack", f"{name}.npy"), nucleus)


def _measure(project, **over):
    from spacr.measure import measure_crop
    from spacr.project_layout import Layout
    from spacr.settings import get_measure_crop_settings

    settings = get_measure_crop_settings({})
    settings.update({
        "src": str(Layout.of(project).image_store("fov")),
        "channels": [0, 1, 2], "cell_mask_dim": 3, "nucleus_mask_dim": 4,
        "pathogen_mask_dim": None, "cell_min_size": 0, "nucleus_min_size": 0,
        "pathogen_min_size": 0, "cytoplasm_min_size": 0, "cytoplasm": False,
        "save_png": True, "crop_image_format": "png",
        "crop_mode": ["cell", "nucleus"], "save_arrays": False, "plot": False,
        "verbose": False, "n_jobs": 1, "crop_margin_px": 3,
    })
    settings.update(over)
    measure_crop(settings)


@pytest.mark.usefixtures("project_moves_on")
def test_v1_reorganized_and_native_v2_measure_are_identical(tmp_path):
    from spacr import project_layout as pl
    from spacr.project_layout import classic_dir

    one, two, three = (tmp_path / n for n in ("v1", "re", "v2"))
    _build(one, "v1")
    _build(two, "v1")
    _build(three, "v2")
    for project in (one, two, three):
        _merge(project, "ome-zarr")
    pl.reorganize(two, dry_run=False)
    assert not (two / "stack").exists() and (two / "images" / "stack").is_dir()
    for project in (one, two, three):
        _measure(project)

    assert (one / "data").is_dir() and not (three / "data").exists()
    assert (three / "measurements" / "data").is_dir()
    assert not (three / "images" / "measurements").exists()
    for other in (two, three):
        assert_trees_identical(classic_dir(one, "data"), classic_dir(other, "data"))
        assert_trees_identical(pl.Layout.of(one).image_store("fov"),
                               pl.Layout.of(other).image_store("fov"))
        assert_tables_identical(one, other)
    assert os.listdir(classic_dir(one, "data"))


@pytest.mark.usefixtures("project_moves_on")
def test_v1_reorganized_and_native_v2_stored_crops_are_identical(tmp_path):
    """The crops Measure saves to its crop store: same index rows, same pixels and masks."""
    from spacr import project_layout as pl
    from spacr.crop_store import _read_crop_index, read_crop

    one, two, three = (tmp_path / n for n in ("v1", "re", "v2"))
    _build(one, "v1")
    _build(two, "v1")
    _build(three, "v2")
    for project in (one, two, three):
        _merge(project, "ome-zarr")
        if project is not two:
            _measure(project, crop_image_format="ome-zarr")
    _measure(two, crop_image_format="ome-zarr")
    pl.reorganize(two, dry_run=False)
    assert not (two / "crop.ome.zarr").exists()
    assert (three / "images" / "crops.ome.zarr").is_dir()
    assert (two / "images" / "crops.ome.zarr").is_dir()

    def rows(project):
        frame = _read_crop_index(project)
        keep = [c for c in frame.columns if c not in ("crop_store", "crop_array")
                and not frame[c].map(lambda v: isinstance(v, str) and str(project) in v).any()]
        return frame, keep

    base, keep = rows(one)
    assert len(base) >= 4
    for other in (two, three):
        frame, _ = rows(other)
        assert list(frame["crop_key"]) == list(base["crop_key"])
        assert frame[keep].astype(str).equals(base[keep].astype(str))
        for a, b in zip(base.to_dict("records"), frame.to_dict("records")):
            (p1, m1), (p2, m2) = read_crop(one, a), read_crop(other, b)
            assert p1.dtype == p2.dtype and np.array_equal(p1, p2)
            assert np.array_equal(m1, m2)
