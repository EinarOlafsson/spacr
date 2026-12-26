"""A v2 project keeps the classic Make Masks and Measure fields in images/fov.ome.zarr only.

Make Masks in a v2 project writes its channels, masks and merged fields to
``images/fov.ome.zarr`` and no ``.npy`` file at all: not with
``keep_intermediate`` on, not with ``mask_image_format`` 'npy' or 'tiff', not
in Measure's test mode. Measure then gives the same tables as a v1 run of the
same plate. Older layouts still read: a v1 project moved by
``spacr store reorganize`` keeps its ``images/merged/*.npy`` readable.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from tests.layout_equivalence import assert_tables_identical
from tests.test_a_rerun_trusts_nothing_a_killed_run_left import (  # noqa: F401
    _RUN, _settings, fake_cellpose, plate)


def _arrays(project):
    """Every ``.npy`` or ``.npz`` file below ``project``, relative."""
    return sorted(str(p.relative_to(project)) for p in Path(project).rglob("*")
                  if p.suffix in (".npy", ".npz"))


def _mask(project, layout, **over):
    from spacr.core import preprocess_generate_masks

    run = dict(_RUN, keep_intermediate=True, keep_original_images=False)
    run.update(over)
    preprocess_generate_masks(_settings(project, preprocess=True, output_layout=layout, **run))


def _measure(project, **over):
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings

    settings = get_measure_crop_settings({})
    settings.update({"src": str(project), "channels": [0, 1], "cell_mask_dim": 2,
                     "nucleus_mask_dim": 3, "pathogen_mask_dim": None, "plot": False,
                     "n_jobs": 1, "verbose": False})
    settings.update(over)
    measure_crop(settings)


@pytest.mark.parametrize("image_format", ["ome-zarr", "npy", "tiff"])
def test_v2_mask_and_measure_write_no_npy_and_match_v1(plate, fake_cellpose, tmp_path,
                                                        image_format):
    reference, project = tmp_path / "v1", tmp_path / "v2"
    shutil.copytree(plate, reference)
    shutil.copytree(plate, project)
    _mask(reference, "v1")
    _mask(project, "v2", mask_image_format=image_format)
    assert _arrays(project) == []
    assert not (project / "merged").exists()
    assert not (project / "images" / "merged").exists()
    assert not (project / "images" / "labels" / "masks").exists() or not any(
        (project / "images" / "labels" / "masks").rglob("*.*"))
    if image_format == "tiff":
        assert any(project.rglob("*.tif"))

    _measure(reference)
    _measure(project)
    assert _arrays(project) == []
    assert_tables_identical(reference, project)


def test_v2_measure_test_mode_samples_into_a_store(plate, fake_cellpose, tmp_path):
    from spacr.image_store import _list_fields

    project = tmp_path / "v2"
    shutil.copytree(plate, project)
    _mask(project, "v2")
    _measure(project, test_mode=True, test_images=2)
    assert _arrays(project) == []
    assert not (project / "test").exists()
    store = project / "cache" / "measure_test" / "fov.ome.zarr"
    assert len(_list_fields(store)) == 2


def test_v2_mask_folders_belong_to_the_project_store(tmp_path):
    from spacr import project_layout as pl
    from spacr.image_store import _mask_project_store

    project = tmp_path / "p"
    pl.start(str(project), {"output_layout": "v2"})
    folder = Path(pl.classic_dir(project, "masks")) / "cell_mask_stack"
    assert _mask_project_store(folder) == Path(pl.Layout.of(project).image_store("fov"))
    old = tmp_path / "old"
    old.mkdir()
    assert _mask_project_store(old / "masks" / "cell_mask_stack") == old / "fov.ome.zarr"


@pytest.mark.usefixtures("project_moves_on")
def test_a_reorganized_v1_project_reads_images_merged(tmp_path):
    """merged/*.npy moved to images/merged by reorganize is still where readers look."""
    from spacr import project_layout as pl
    from spacr.crop_store import _source_field_path
    from spacr.image_store import _read_field, merged_field_path, merged_source

    project = tmp_path / "p"
    (project / "merged").mkdir(parents=True)
    field = np.arange(4 * 5 * 3, dtype=np.uint16).reshape(4, 5, 3)
    np.save(project / "merged" / "plate1_A01_1_1.npy", field)
    (project / "orig").mkdir()
    pl.reorganize(project, dry_run=False)
    merged = project / "images" / "merged"
    assert (merged / "plate1_A01_1_1.npy").is_file() and not (project / "merged").exists()
    assert merged_source(project) == os.fspath(merged)
    path = merged_field_path(merged_source(project), "plate1_A01_1_1")
    assert np.array_equal(_read_field(path), field)
    assert _source_field_path(project, {"source_field": "plate1_A01_1_1.npy"}) == \
        os.fspath(merged / "plate1_A01_1_1.npy")
