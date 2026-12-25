"""The previews read fields kept in fov.ome.zarr; a v2 project root holds only its six folders.

A v2 project keeps its merged fields only in ``images/fov.ome.zarr``. The
measure, motility, home and host-pathogen previews find and read them there
through ``image_store.merged_source``, ``_list_fields`` and ``_read_field``;
a v1 project's ``merged/*.npy`` still reads. The TIFF export of
``mask_image_format='tiff'`` goes to ``reports/merged_tiff`` and the Measure
run lock to ``measurements/``, so nothing sits beside the six folders;
``spacr store reorganize`` moves both for a v1 project. Measure test mode in
v2 keeps every sampled time-lapse frame of a ``.npy`` input.
"""
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from tests.test_a_rerun_trusts_nothing_a_killed_run_left import (  # noqa: F401
    _RUN, _settings, fake_cellpose, plate)
from tests.test_v2_classic_mask_measure_writes_no_npy import _mask, _measure

LAYOUT = {"version": 1, "intensity_channels": [0, 1],
          "mask_plane_order": ["cell", "nucleus"], "mask_dims": {"cell": 2, "nucleus": 3}}


def _frame(seed):
    """One merged frame ``(40, 50, 4)``: two channels, a cell and a nucleus plane."""
    rng = np.random.default_rng(seed)
    stack = np.zeros((40, 50, 4), np.uint16)
    stack[..., :2] = rng.integers(0, 1000, (40, 50, 2))
    stack[5:15, 5:20, 2] = 1
    stack[20:35, 25:45, 2] = 2
    stack[7:12, 7:12, 3] = 1
    stack[22:30, 30:38, 3] = 2
    return stack


def _frames():
    """``{name: frame}`` of two time-lapse fields, three frames each."""
    return {f"plate1_A01_{field}_{t}.npy": _frame(10 * field + t)
            for field in (1, 2) for t in (1, 2, 3)}


def _v2_store_project(tmp_path):
    """A v2 project whose time-lapse fields are kept only in images/fov.ome.zarr."""
    from spacr import project_layout as pl
    from spacr.image_store import write_merged_fields

    project = tmp_path / "v2"
    pl.start(str(project), {"output_layout": "v2"})
    frames = _frames()
    series = [([n for n in frames if n.startswith(f"plate1_A01_{f}_")],
               [frames[n] for n in frames if n.startswith(f"plate1_A01_{f}_")]) for f in (1, 2)]
    write_merged_fields(project, "plate1", LAYOUT, series)
    store = Path(pl.Layout.of(project).image_store("fov"))
    return project, store, frames


def _v1_npy_project(tmp_path):
    """A v1 project with merged/*.npy and its plane layout."""
    from spacr.crops import MERGED_LAYOUT_SIDECAR

    project = tmp_path / "v1"
    merged = project / "merged"
    merged.mkdir(parents=True)
    (merged / MERGED_LAYOUT_SIDECAR).write_text(json.dumps(LAYOUT))
    frames = _frames()
    for name, frame in frames.items():
        np.save(merged / name, frame)
    return project, merged, frames


def test_measure_preview_reads_a_v2_store_field_and_lists_its_neighbours(tmp_path):
    from spacr.qt.widgets.measure_preview import load_merged_array, resolve_merged_source

    project, store, frames = _v2_store_project(tmp_path)
    path = resolve_merged_source(str(project), rng=random.Random(0))
    assert path is not None and path.parent == store and path.name in frames
    assert resolve_merged_source(str(path)) == path
    payload = load_merged_array(str(path))
    assert payload["error"] == ""
    assert np.array_equal(payload["data"], frames[path.name])
    assert payload["directory"] == str(store)
    assert len(payload["sets"]) == len(frames)


def test_measure_preview_still_reads_v1_npy(tmp_path):
    from spacr.qt.widgets.measure_preview import load_merged_array, resolve_merged_source

    project, merged, frames = _v1_npy_project(tmp_path)
    path = resolve_merged_source(str(project), rng=random.Random(0))
    assert path.parent == merged and path.is_file()
    assert np.array_equal(load_merged_array(str(path))["data"], frames[path.name])


@pytest.mark.parametrize("kind", ["v2", "v1"])
def test_motility_preview_reads_store_frames_and_v1_npy(tmp_path, kind):
    from spacr.qt.widgets.motility_preview import (
        build_point_table, group_merged_files, read_plane_count, resolve_merged_dir)

    if kind == "v2":
        project, source, frames = _v2_store_project(tmp_path)
    else:
        project, source, frames = _v1_npy_project(tmp_path)
    merged = resolve_merged_dir(str(project))
    assert merged == str(source)
    groups = group_merged_files(merged)
    assert len(groups) == 2
    metas = next(iter(groups.values()))
    assert [m["filename"] for m in metas] == sorted(m["filename"] for m in metas)
    assert len(metas) == 3
    assert read_plane_count(merged, metas[0]["filename"]) == 4
    points = build_point_table(merged, metas, n_channels=2, tracked_plane=2, pathogen_plane=None)
    assert sorted(points["frame"].unique().tolist()) == [0, 1, 2]
    assert len(points) == 2 * 3


def test_home_sees_merged_fields_kept_in_the_v2_store(tmp_path):
    from spacr.qt.widgets.home import _easy_merged_evidence

    project, _store, _frames_ = _v2_store_project(tmp_path)
    assert _easy_merged_evidence(project)
    v1, _merged, _ = _v1_npy_project(tmp_path)
    assert _easy_merged_evidence(v1)
    assert not _easy_merged_evidence(tmp_path / "empty")


def test_host_pathogen_preview_reads_a_reorganized_project_store(tmp_path):
    from spacr import project_layout as pl
    from spacr import schema
    from spacr.crops import MERGED_LAYOUT_SIDECAR
    from spacr.host_pathogen import default_settings
    from spacr.host_pathogen_example import build_example
    from spacr.host_pathogen_preview import preview_field, preview_fields
    from spacr.image_store import write_merged_fields
    from spacr.qt.settings_pack import settings_from_pack

    folder = build_example(tmp_path / "sample")
    config, _ = settings_from_pack("host_pathogen", folder / "settings", defaults=default_settings())
    fields, _ = preview_fields(config)
    expected = preview_field(config, fields[0])
    merged = folder / "merged"
    layout = json.loads((merged / MERGED_LAYOUT_SIDECAR).read_text(encoding="utf-8"))
    plate = schema.escape_filename_component("synthetic_hp")
    write_merged_fields(folder, "synthetic_hp", layout, (
        (path.name.replace("synthetic_hp", plate, 1), np.load(path))
        for path in sorted(merged.glob("*.npy"))))
    shutil.rmtree(merged)
    pl.reorganize(folder, dry_run=False)
    assert pl.Layout.of(folder).is_v2 and not list(folder.rglob("*.npy"))
    fields, _ = preview_fields(config)
    result = preview_field(config, fields[0])
    assert result["image"] is not None, result["image_note"]
    assert ".ome.zarr" in result["path"]
    assert np.array_equal(result["image"], expected["image"])
    assert result["planes"] == expected["planes"]
    for role, mask in expected["masks"].items():
        assert np.array_equal(result["masks"][role], mask)


def test_v2_tiff_export_and_measure_lock_stay_inside_the_six_folders(plate, fake_cellpose, tmp_path):
    from spacr import project_layout as pl

    project = tmp_path / "v2"
    shutil.copytree(plate, project)
    _mask(project, "v2", mask_image_format="tiff")
    _measure(project)
    assert sorted(os.listdir(project)) == sorted(n for n in pl.V2_TOP_LEVEL
                                                 if (project / n).exists())
    tiffs = list((project / "reports" / "merged_tiff").glob("*.tif"))
    assert tiffs and not (project / "merged_tiff").exists()
    assert (project / "measurements" / ".spacr-measure-run.lock").is_file()


def test_v2_measure_lock_excludes_a_second_run_and_takes_a_legacy_root_lock(tmp_path):
    from spacr import measure
    from spacr import project_layout as pl
    from spacr.errors import ConfigurationError

    project, _store, _ = _v2_store_project(tmp_path)
    assert measure._measure_run_lock_paths(str(project)) == [
        str(project / "measurements" / ".spacr-measure-run.lock")]
    with measure._measurement_run_locks([str(project)]):
        with pytest.raises(ConfigurationError, match="Another Measure run"):
            with measure._measurement_run_locks([str(project)]):
                pytest.fail("two Measure runs held one v2 project")
    assert not (project / ".spacr-measure-run.lock").exists()
    (project / ".spacr-measure-run.lock").write_bytes(b"")
    assert measure._measure_run_lock_paths(str(project))[1] == str(project / ".spacr-measure-run.lock")
    v1, _merged, _ = _v1_npy_project(tmp_path)
    assert measure._measure_run_lock_paths(str(v1)) == [str(v1 / ".spacr-measure-run.lock")]
    assert not pl.Layout.of(v1).is_v2


def test_reorganize_moves_merged_tiff_and_the_measure_lock_of_a_v1_project(tmp_path):
    from spacr import project_layout as pl

    project, _merged, _ = _v1_npy_project(tmp_path)
    (project / "merged_tiff").mkdir()
    (project / "merged_tiff" / "plate1_A01_1_1.tif").write_bytes(b"tif")
    (project / ".spacr-measure-run.lock").write_bytes(b"0")
    assert pl.classic_dir(project, "merged_tiff") == str(project / "merged_tiff")
    pl.reorganize(project, dry_run=False)
    assert not (project / "merged_tiff").exists()
    assert not (project / ".spacr-measure-run.lock").exists()
    assert (project / "reports" / "merged_tiff" / "plate1_A01_1_1.tif").read_bytes() == b"tif"
    assert (project / "measurements" / ".spacr-measure-run.lock").read_bytes() == b"0"
    assert pl.classic_dir(project, "merged_tiff") == str(project / "reports" / "merged_tiff")


def _v2_npy_timelapse_project(root, name):
    """A v2 project whose time-lapse frames are older ``images/merged/*.npy`` input."""
    from spacr import project_layout as pl
    from spacr.crops import MERGED_LAYOUT_SIDECAR

    project = root / name
    pl.start(str(project), {"output_layout": "v2"})
    merged = Path(pl.merged_dir(project))
    merged.mkdir(parents=True)
    (merged / MERGED_LAYOUT_SIDECAR).write_text(json.dumps(LAYOUT))
    frames = _frames()
    for field, frame in frames.items():
        np.save(merged / field, frame)
    return project, merged, frames


def test_v2_test_mode_keeps_every_sampled_timelapse_frame_of_npy_input(tmp_path):
    from spacr.image_store import _list_fields, _read_field, merged_field_path
    from spacr.utils import measure_test_mode

    project, merged, frames = _v2_npy_timelapse_project(tmp_path, "v2")
    random.seed(0)
    settings = measure_test_mode({"src": str(merged), "test_mode": True, "test_nr": 6,
                                  "timelapse": True})
    store = project / "cache" / "measure_test" / "fov.ome.zarr"
    assert settings["src"] == str(store)
    assert sorted(_list_fields(store)) == sorted(frames)
    for field, frame in frames.items():
        assert np.array_equal(_read_field(merged_field_path(store, field)), frame)
    random.seed(1)
    measure_test_mode({"src": str(merged), "test_mode": True, "test_nr": 3, "timelapse": True})
    assert len(_list_fields(store)) == 3
    assert sorted(str(p.relative_to(project)) for p in project.rglob("*.npy")) == sorted(
        f"images/merged/{field}" for field in frames)


def test_v2_measure_test_mode_on_npy_timelapse_frames_measures_every_frame(tmp_path):
    from spacr import store

    full, _m, frames = _v2_npy_timelapse_project(tmp_path, "full")
    sample, _s, _ = _v2_npy_timelapse_project(tmp_path, "sample")
    sizes = {"cell_min_size": 0, "nucleus_min_size": 0, "timelapse": True}
    _measure(full, **sizes)
    _measure(sample, test_mode=True, test_nr=len(frames), **sizes)

    def objects(folder):
        with store.open(folder) as opened:
            names = sorted(n for n in opened.tables()
                           if n in ("cell", "nucleus"))
        out = {}
        for name in names:
            frame = store.read_frame(folder, table=name)
            numeric = frame.select_dtypes("number")
            keys = [c for c in ("plateID", "rowID", "columnID", "fieldID", "timeid", "time")
                    if c in frame.columns]
            out[name] = numeric.assign(**{k: frame[k].astype(str) for k in keys}).sort_values(
                keys + [c for c in ("object_label", "label") if c in numeric.columns]
            ).reset_index(drop=True)
        return out

    reference = objects(str(full / "measurements"))
    measured = objects(str(sample / "cache" / "measure_test" / "measurements"))
    assert sorted(reference) == ["cell", "nucleus"] and sorted(measured) == sorted(reference)
    for name in reference:
        assert len(reference[name]) == 2 * len(frames)
        common = [c for c in reference[name].columns if c in measured[name].columns]
        for column in common:
            got, want = measured[name][column].to_numpy(), reference[name][column].to_numpy()
            if want.dtype.kind == "f":
                np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9,
                                           err_msg=f"{name}.{column}")
            else:
                np.testing.assert_array_equal(got, want, err_msg=f"{name}.{column}")
    assert sorted(str(p.relative_to(sample)) for p in sample.rglob("*.npy")) == sorted(
        f"images/merged/{field}" for field in frames)
