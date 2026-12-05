"""Item 1075: cpg_cropped writes its sites through PlateWriter and its index to the store.

By default (item 1138 retired ``ops_ph_store_layout``; it was opt-in here) the
sites land in ``fov.ome.zarr`` and the index and missing-file list in the
spaCR store of the run (no npz, no csv); ``ops_ph_image_format='npz'`` still
writes the old files.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from spacr import cpg_cropped as C
from spacr.ops_store import _read_rows
from tests.test_cpg_cropped_reader_919 import PHENO, make_tree, plane_value, settings_for

SITES = (1, 2)


def run(tmp_path, **extra):
    root = make_tree(tmp_path / "t", wells=("CP1_Well1", "CP1_Well2"), sites=SITES)
    dst = tmp_path / "run"
    out = C.run_cpg_phases(settings_for(root, dst, **extra))
    return dst, out


def test_sites_land_in_the_plate_store_and_the_index_in_the_spacr_store(tmp_path):
    from spacr.image_store import PlateWriter

    dst, out = run(tmp_path)
    assert not (dst / "merged").exists() and not (dst / "cpg_index.csv").exists()
    assert out["merged"]["written"] == 4
    writer = PlateWriter(dst, "CP1", store_path=dst / "fov.ome.zarr")
    for well in ("W1", "W2"):
        for site in SITES:
            assert writer.committed(well, site)
    from spacr.image_store import field_key
    import zarr

    group = zarr.open_group(str(dst / "fov.ome.zarr"), mode="r")
    image = np.asarray(group[field_key("W1", 2)]["0"])
    expected = np.stack([plane_value("CP1_Well1", 2, c) for c in PHENO])
    assert np.array_equal(image, expected)
    index = _read_rows(str(dst / "measurements.db"), "ops_cpg_index")
    assert len(index) == 2 * 2 * (len(PHENO) + 3 * 4 + 1)
    assert set(index["well"]) == {"Well1", "Well2"} and index["site"].dtype.kind == "i"


def test_a_rerun_resumes_committed_fields(tmp_path):
    dst, _ = run(tmp_path)
    root = tmp_path / "t"
    again = C.run_cpg_phases(settings_for(root, dst))
    assert again["merged"]["written"] == 0 and again["merged"]["resumed"] == 4


def test_the_npz_format_still_writes_the_old_files(tmp_path):
    root = make_tree(tmp_path / "t", wells=("CP1_Well1",), sites=(1,))
    dst = tmp_path / "run"
    out = C.run_cpg_phases(settings_for(root, dst, ops_ph_image_format="npz"))
    assert (dst / "cpg_index.csv").is_file()
    assert os.path.isfile(C.merged_path(str(dst), "CP1", "W1", 1))
    assert not (dst / "fov.ome.zarr").exists() and out["index"].endswith("cpg_index.csv")
