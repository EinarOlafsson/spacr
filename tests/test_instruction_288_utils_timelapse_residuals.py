"""Direct drivers for the last small utils/timelapse coverage branches."""
from __future__ import annotations

import importlib
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import spacr.timelapse as timelapse
import spacr.utils as utils


class _RecordingCellposeModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_lazy_module_reset_repr_and_dir_reload_the_dependency(monkeypatch):
    first = SimpleNamespace(marker="first", public_name=1)
    second = SimpleNamespace(marker="second", public_name=2)
    imports = iter((first, second))
    imported_names = []

    def fake_import(name):
        imported_names.append(name)
        return next(imports)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    proxy = utils._LazyModule("instruction_288_fake_dependency")

    assert "not yet imported" in repr(proxy)
    assert proxy.marker == "first"
    assert "loaded" in repr(proxy)
    proxy.reset()
    assert "not yet imported" in repr(proxy)
    assert proxy.marker == "second"
    assert "public_name" in dir(proxy)
    assert imported_names == [
        "instruction_288_fake_dependency",
        "instruction_288_fake_dependency",
    ]


def test_null_measurement_stamp_is_legacy_and_refuses_3d_append(tmp_path):
    database = tmp_path / "measurements.db"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE cell (measurement_ndim INTEGER, "
            "measurement_units TEXT)"
        )
        connection.execute("INSERT INTO cell VALUES (NULL, 'unknown')")

    assert utils._existing_measurement_identity(database, "cell") == {
        (2, "px")
    }
    with pytest.raises(
        utils.MeasurementUnitsMismatch,
        match=r"3-D/um.*already holds 2-D/px",
    ):
        utils._assert_measurement_units_compatible(
            database,
            "cell",
            {"measurement_ndim": 3, "measurement_units": "um"},
        )


def test_choose_model_none_device_keeps_the_resolved_accelerator(monkeypatch):
    original_models = utils.cp_models
    with monkeypatch.context() as patch:
        patch.setattr(utils, "cp_models", SimpleNamespace(CellposeModel=_RecordingCellposeModel))
        patch.setattr(
            "spacr.accelerator.cellpose_kwargs",
            lambda: {"gpu": True, "device": "mps"},
        )

        model = utils._choose_model("cpsam", device=None)

        assert model.kwargs == {
            "pretrained_model": "cpsam",
            "gpu": True,
            "device": "mps",
        }
    assert utils.cp_models is original_models


def test_reduction_rejects_gpu_for_isomap_before_backend_imports():
    with pytest.raises(
        ValueError,
        match=r"GPU acceleration is not available for isomap",
    ):
        utils.reduction_and_clustering(
            np.zeros((3, 2)),
            n_neighbors=2,
            min_dist=0.1,
            metric="euclidean",
            eps=0.5,
            min_samples=2,
            clustering="dbscan",
            reduction_method="isomap",
            prefer_gpu=True,
        )


def test_verified_delete_returns_the_matched_count():
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute('CREATE TABLE cell ("fieldID" TEXT)')
        conn.executemany(
            "INSERT INTO cell VALUES (?)",
            [("f1",), ("f1",), ("f2",)],
        )

        removed = utils._verified_delete(
            conn,
            "cell",
            "s",
            's."fieldID" = ?',
            ["f1"],
            "release test rows",
        )

        assert removed == 2
        assert conn.execute(
            'SELECT COUNT(*) FROM cell WHERE "fieldID" = "f1"',
        ).fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM cell").fetchone() == (1,)
    finally:
        conn.close()


def test_object_group_keys_names_the_missing_object_id():
    frame = pd.DataFrame(
        columns=["plateID", "rowID", "columnID", "fieldID"],
    )

    with pytest.raises(KeyError, match=r"cell_id"):
        timelapse._object_group_keys(frame, "cell_id")


def test_ultrack_set_assigns_a_field_and_names_a_missing_one():
    section = SimpleNamespace(max_distance=10.0)
    timelapse._ultrack_set(
        section, "max_distance", 25.0, "timelapse_displacement",
    )
    assert section.max_distance == 25.0

    with pytest.raises(RuntimeError, match=r"timelapse_displacement"):
        timelapse._ultrack_set(
            SimpleNamespace(),
            "max_distance",
            25.0,
            "timelapse_displacement",
        )


def test_ultrack_converter_uses_the_legacy_name_and_rejects_no_name():
    def labels_to_edges(labels, sigma=None):
        return labels, sigma

    legacy = SimpleNamespace(labels_to_edges=labels_to_edges)
    assert timelapse._ultrack_labels_to_contours(legacy) is labels_to_edges

    with pytest.raises(
        RuntimeError,
        match=r"labels_to_contours.*labels_to_edges",
    ):
        timelapse._ultrack_labels_to_contours(SimpleNamespace())


def test_ultrack_track_kwargs_use_legacy_names_and_reject_unknown_signature():
    def legacy(config, detection=None, edges=None, images=()):
        pass

    assert timelapse._ultrack_track_kwargs(legacy) == (
        "detection",
        "edges",
        True,
    )

    def unknown(config, blobs=None, rims=None):
        pass

    with pytest.raises(RuntimeError, match=r"foreground/contours"):
        timelapse._ultrack_track_kwargs(unknown)
