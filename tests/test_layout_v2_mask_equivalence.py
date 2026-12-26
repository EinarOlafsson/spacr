"""Mask gives the same fields, masks and tables in v1, a reorganized v1 and native v2.

Layout v2 moves the classic working folders (masks/, stack/, orig/) under
images/ and the Mask engine's measurement store under measurements/. The
values must not change: a v1 run, the same v1 run after
``spacr store reorganize``, and a native v2 run hold identical arrays.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from tests.layout_equivalence import (assert_tables_identical, assert_trees_identical,
                                      three_copies)
from tests.test_a_rerun_trusts_nothing_a_killed_run_left import (  # noqa: F401
    _RUN, _settings, fake_cellpose, plate)


def _mask_run(src, layout):
    from spacr.core import preprocess_generate_masks
    preprocess_generate_masks(_settings(
        src, preprocess=True, output_layout=layout, **_RUN))


def _fov(project):
    from spacr.project_layout import Layout
    return Layout.of(project).image_store("fov")


def _orig(project):
    from spacr.project_layout import classic_dir
    return classic_dir(project, "orig")


@pytest.mark.usefixtures("project_moves_on")
def test_v1_reorganized_and_native_v2_masks_are_identical(plate, fake_cellpose, tmp_path):
    from spacr import project_layout as pl

    one, two, three = three_copies(plate, tmp_path)
    _mask_run(one, "v1")
    _mask_run(two, "v1")
    _mask_run(three, "v2")

    # native v2: the working folders sit under images/, nothing in the root
    assert (three / "images" / "orig").is_dir() and not (three / "orig").exists()
    assert (three / "measurements").is_dir()
    assert not (three / "images" / "labels" / "measurements").exists()
    assert (one / "orig").is_dir() and (one / "fov.ome.zarr").is_dir()

    # a native v2 project holds only the six folders; the run records sit in them
    six = {"images", "measurements", "settings", "logs", "reports", "cache"}
    assert set(os.listdir(three)) <= six, sorted(os.listdir(three))
    assert (three / "logs" / "segmentation_batches.jsonl").is_file()
    assert (three / "measurements" / "artifacts.db").is_file()
    assert (one / "segmentation_batches.jsonl").is_file() and (one / "artifacts.db").is_file()
    pl.reorganize(two, dry_run=False)
    assert not (two / "orig").exists() and (two / "images" / "orig").is_dir()
    assert not (two / "segmentation_batches.jsonl").exists()
    assert not (two / "artifacts.db").exists()
    assert (two / "logs" / "segmentation_batches.jsonl").read_text() == \
        (one / "segmentation_batches.jsonl").read_text()
    for other in (two, three):
        assert_trees_identical(_orig(one), _orig(other))
        assert_trees_identical(_fov(one), _fov(other))
        assert_tables_identical(one, other)
    assert any(Path(_orig(one)).iterdir())
    assert any(p.is_file() for p in Path(_fov(one)).rglob("*") if "labels" in p.parts)


def test_the_classic_helpers_read_the_v2_folders(tmp_path):
    """masks/ and stack/ of a v2 project sit under images/ and are found there."""
    from spacr import project_layout as pl
    from spacr.utils import check_mask_folder

    project = tmp_path / "p"
    pl.start(str(project), {"output_layout": "v2"})
    masks = project / "images" / "labels" / "masks" / "cell_mask_stack"
    stack = project / "images" / "stack"
    masks.mkdir(parents=True)
    stack.mkdir(parents=True)
    for field in ("f1", "f2"):
        np.save(stack / f"{field}.npy", np.zeros((8, 8, 2), np.uint16))
        np.save(masks / f"{field}.npy", np.ones((8, 8), np.uint16))
    assert pl.classic_dir(project, "masks") == str(project / "images" / "labels" / "masks")
    assert pl.classic_project(stack) == str(project)
    assert pl.classic_project(masks.parent) == str(project)
    assert pl.classic_sibling(stack, "masks") == str(project / "images" / "labels" / "masks")
    assert not check_mask_folder(str(project), "cell_mask_stack")
    assert not (project / "masks").exists() and not (project / "stack").exists()
    v1 = tmp_path / "old"
    assert pl.classic_dir(v1, "masks") == str(v1 / "masks")
