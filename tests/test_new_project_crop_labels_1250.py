"""Analyses that read crop labels run on a newly measured project, which has no png_list (item 1250)."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyarrow")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from spacr import measurement_store, store  # noqa: E402

COLUMNS = [["c1", "c2", "c3"], ["c4", "c5", "c6"]]


@pytest.fixture(autouse=True)
def _fresh():
    """No open store or figure outlives a test."""
    import matplotlib.pyplot as plt

    yield
    plt.close("all")
    store.release_shared()
    measurement_store.forget_sessions()


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """A plate imported with drawn masks and measured with the default settings."""
    from tests.test_golden_pipeline import CELLS_PER_WELL, WELLS, _import

    root = tmp_path_factory.mktemp("analyses1250")
    project = str(root / "plate1")
    _import(str(root / "in"), project, wells=WELLS, cells_per_well=CELLS_PER_WELL, extra={})
    names = measurement_store.tables(project)
    assert "png_list" not in names and "ssCell_Crops" in names
    return project


def _conditions(project):
    return dict(src=project, pathogen_types=["wt", "ko"], pathogen_plate_metadata=COLUMNS,
                treatments=None, treatment_plate_metadata=None)


def test_the_replication_size_proxy_runs_without_png_list(measured):
    from spacr.submodules import analyze_replication

    out = analyze_replication(dict(_conditions(measured), replication_method="size_proxy",
                                   um_per_px=None, min_area_bin=1, well_qc=False, object_qc=False))
    assert len(out["data"]) == len(measurement_store.read(measured, "cell"))


def test_class_proportions_read_the_scores_of_a_new_project(measured):
    from spacr.submodules import analyze_class_proportion

    crops = measurement_store.read(measured, "ssCell_Crops")
    crops = crops[crops["object_type"] == "cell"]
    scores = crops[["object_id", "plate", "well"]].reset_index(drop=True)
    scores["called"] = np.arange(len(scores)) % 2
    store.write_scores(store.locate(measured), scores, model="called", run_id="t",
                       target="ssCell_Crops")
    out = analyze_class_proportion(dict(_conditions(measured), tables=["cell"],
                                        class_column="called"))
    assert sorted(out["data"]["called"].astype(int)) == sorted(scores["called"])


def test_a_renamed_plate_keeps_its_crop_rows(measured):
    """With ``change_plate`` every cell of a new project still meets its own crop row."""
    import os

    from spacr.io import _crop_label_rows, _read_and_merge_data

    path = os.path.join(measured, "measurements", "measurements.db")
    merged, _ = _read_and_merge_data([path], ["cell", "png_list"], change_plate=True)
    assert len(merged) == len(measurement_store.read(measured, "cell"))
    assert set(merged.index) == set(_crop_label_rows(path)["prcfo"])
