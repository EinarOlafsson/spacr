"""Item 1243: reruns, resumes and interrupted Measure runs keep one set of rows per field."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import measurement_store as ms
from tests.test_crop_store_or_stream_0aj import _index, _project, _settings
from tests.test_measure_store_s4 import _spool, project  # noqa: F401


def _db(root):
    return str(root / "measurements" / "measurements.db")


def _cells(root):
    ms.forget_sessions()
    return ms.read(_db(root), "cell")


def test_a_resume_reads_the_fields_of_the_fov_store(tmp_path):
    """A resume listed only ``.npy`` files, so fov.ome.zarr gave no field to run."""
    from spacr.measure import measure_crop

    _project(tmp_path)
    measure_crop(_settings(tmp_path, save_png=False, resume=True))
    assert _cells(tmp_path)["file_name"].nunique() == 3


def test_a_compaction_killed_between_tables_does_not_double_rows(project, monkeypatch):  # noqa: F811
    """The next settings write registers the finished parts; the spool then came in twice."""
    _spool(project, [(1, "c1", False), (2, "c1", False)])
    real = ms.rewrite_table

    def killed(folder, table, *args, **kwargs):
        if table == "image":
            raise KeyboardInterrupt
        return real(folder, table, *args, **kwargs)

    monkeypatch.setattr(ms, "rewrite_table", killed)
    with pytest.raises(KeyboardInterrupt):
        ms.compact(project, run_id="run")
    monkeypatch.setattr(ms, "rewrite_table", real)
    ms.write_rows(os.path.dirname(project), "settings",
                  pd.DataFrame({"setting_key": ["a"], "setting_value": ["1"]}))
    ms.compact(project, run_id="run2")
    assert len(ms.read(project, "cell")) == 6
    assert len(ms.read(project, ms.FIELDS_TABLE)) == 2


def test_a_spool_left_after_its_compaction_does_not_double_rows(project, monkeypatch):  # noqa: F811
    _spool(project, [(1, "c1", False), (2, "c1", False)])
    real = ms.discard_spool
    monkeypatch.setattr(ms, "discard_spool", lambda _db: None)
    ms.compact(project, run_id="run")
    monkeypatch.setattr(ms, "discard_spool", real)
    ms.compact(project, run_id="run2")
    assert len(ms.read(project, "cell")) == 6


def test_a_field_measured_again_replaces_its_rows_and_keeps_the_other_fields(project):  # noqa: F811
    _spool(project, [(1, "c1", False), (10, "c1", False)])
    ms.compact(project, run_id="run")
    _spool(project, [(1, "c1", False)])
    ms.compact(project, run_id="run2")
    assert ms.read(project, "cell").groupby("fieldID").size().to_dict() == {"f1": 3, "f10": 3}


def test_a_resume_keeps_the_crops_of_fields_measured_before_a_kill(tmp_path, monkeypatch):
    """Crops are committed after the tables; a field marked done without them lost its crops."""
    from spacr import measure

    _project(tmp_path)
    real = measure._compact_measure_store

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(measure, "_compact_measure_store", killed)
    with pytest.raises(KeyboardInterrupt):
        measure.measure_crop(_settings(tmp_path, save_png=True))
    monkeypatch.setattr(measure, "_compact_measure_store", real)
    measure.measure_crop(_settings(tmp_path, save_png=True, resume=True))
    cells = _cells(tmp_path)
    crops = [r for r in _index(tmp_path).values() if r["object_type"] == "cell"]
    assert len(cells) == 6
    assert len(crops) == 6


def _npy_project(root, names=("plate1_A01_1", "plate1_A01_2"), top=60000):
    """An older project: ``merged/*.npy`` with two channels, cells and pathogens."""
    merged = root / "merged"
    merged.mkdir(parents=True)
    for i, name in enumerate(names):
        data = np.zeros((120, 120, 4), np.int32)
        data[..., :2] = np.random.default_rng(i).integers(1, top, (120, 120, 2))
        data[10:50, 10:50, 2], data[60:110, 60:110, 2] = 5, 9
        data[20:30, 20:30, 3], data[70:80, 70:80, 3] = 3, 4
        np.save(merged / f"{name}.npy", data)
    return merged


def _npy_settings(root, **over):
    return _settings(root, **{**dict(
        src=str(root), channels=[0, 1], cell_mask_dim=2, nucleus_mask_dim=None,
        pathogen_mask_dim=3, crop_mode=["cell"], save_png=False), **over})


def test_a_rerun_measures_vacuoles_once(tmp_path):
    from spacr.measure import measure_crop

    _npy_project(tmp_path)
    over = dict(vacuole_from_parasites=True, vacuole_min_size=1)
    measure_crop(_npy_settings(tmp_path, **over))
    ms.forget_sessions()
    first = len(ms.read(_db(tmp_path), "vacuole"))
    assert first
    measure_crop(_npy_settings(tmp_path, **over))
    ms.forget_sessions()
    assert len(ms.read(_db(tmp_path), "vacuole")) == first


def _tracked(root):
    from spacr.measure import measure_crop

    names = ("plate1_A01_1_1", "plate1_A01_1_2")
    merged = _npy_project(root, names, top=200000)
    before = {n: np.load(merged / f"{n}.npy") for n in names}
    measure_crop(_npy_settings(root, timelapse=True, timelapse_objects="nucleus",
                               nucleus_mask_dim=3, pathogen_mask_dim=None))
    return before, {n: np.load(merged / f"{n}.npy") for n in names}


def test_tracking_relabels_the_masks_and_leaves_the_merged_intensities(tmp_path, monkeypatch):
    """The relabelled field was saved with its intensities already rescaled to uint16."""
    from spacr import timelapse

    monkeypatch.setattr(timelapse, "_timelapse_masks_to_gif", lambda *a, **k: None)
    before, after = _tracked(tmp_path)
    for name, field in after.items():
        assert np.array_equal(field[..., :2], before[name][..., :2])
        assert sorted(np.unique(field[..., 2])) == [0, 3, 4]


def test_tracking_without_a_pathogen_mask_draws_its_movies(tmp_path):
    _tracked(tmp_path)
    assert list((tmp_path / "movies" / "gif").glob("*.gif"))


def test_a_new_missing_image_value_replaces_the_old_one(project):  # noqa: F811
    """SQLite's upsert wrote the new NULL; the store kept the earlier run's number."""
    from spacr.measure import _write_image_rows

    name = "plate1_r1c1_1"
    _write_image_rows(project, [{"file_name": name, "channel_0_background_median": 7.0,
                                 "mask_cell_count": 4}])
    _write_image_rows(project, [{"file_name": name, "channel_0_background_median": None}])
    ms.forget_sessions()
    image = ms.read(project, "image")
    assert image["channel_0_background_median"].isna().all()
    assert image["mask_cell_count"].tolist() == [4]


def test_a_rerun_leaves_no_step_table_of_the_earlier_population(tmp_path):
    """Per-well results of the archived cells stayed beside the new cells."""
    from spacr.measure import measure_crop

    _project(tmp_path)
    measure_crop(_settings(tmp_path, save_png=False, confluency=True))
    ms.forget_sessions()
    assert {"confluency", "confluency_well"} <= set(ms.tables(_db(tmp_path)))
    measure_crop(_settings(tmp_path, save_png=False, confluency=False))
    ms.forget_sessions()
    assert not {"confluency", "confluency_well"} & set(ms.tables(_db(tmp_path)))


@pytest.mark.parametrize("save_png", [False, True])
def test_a_rerun_that_finds_no_object_empties_the_crop_index(tmp_path, save_png):
    from spacr.measure import measure_crop

    _project(tmp_path)
    measure_crop(_settings(tmp_path, save_png=save_png, crop_mode=["nucleus"]))
    assert len(_index(tmp_path)) == 6
    measure_crop(_settings(tmp_path, save_png=save_png, crop_mode=["nucleus"],
                           nucleus_min_size=5000))
    from spacr.crop_store import _read_crop_index
    frame = _read_crop_index(tmp_path)
    assert frame is None or len(frame) == 0


def test_a_resume_measures_a_field_again_when_its_masks_changed(tmp_path):
    from spacr.measure import measure_crop

    root = tmp_path
    fields = _project(root)
    measure_crop(_settings(root, save_png=False))
    before = _cells(root)
    name = sorted(fields)[0]
    path = root / "masks" / "cell_mask_stack" / f"{name}.npy"
    from spacr.image_store import _read_field
    store_path = root / "fov.ome.zarr" / f"{name}.npy"
    data = _read_field(store_path)
    assert (data[..., 3] == 2).any() and path is not None
    _rewrite_cells(root, name)
    assert not (_read_field(store_path)[..., 3] == 2).any()
    measure_crop(_settings(root, save_png=False, resume=True))
    after = _cells(root)
    assert len(before) == 6 and len(after) == 5
    assert (after["file_name"] == name).sum() == 1


def _rewrite_cells(root, name):
    """Merge the project again with one cell removed from one field."""
    from tests.test_omezarr_native_0aj import _run_folder, _merge
    import shutil

    shutil.rmtree(root / "stack", ignore_errors=True)
    shutil.rmtree(root / "masks", ignore_errors=True)
    shutil.rmtree(root / "fov.ome.zarr")
    _run_folder(root)
    path = root / "masks" / "cell_mask_stack" / f"{name}.npy"
    mask = np.load(path)
    mask[mask == 2] = 0
    np.save(path, mask)
    _merge(root, "ome-zarr")


def test_a_resume_refuses_an_excluded_field_that_the_store_still_holds(tmp_path):
    """The guard looked for a measurements.db file, which a store project does not have."""
    from spacr.image_quality import ensure_no_retained_measurements
    from spacr.measure import measure_crop

    _project(tmp_path)
    measure_crop(_settings(tmp_path, save_png=False))
    ms.forget_sessions()
    with pytest.raises(ValueError, match="overlap existing measurements"):
        ensure_no_retained_measurements(tmp_path, {"plate1_A01_1_1.npy"})
    ensure_no_retained_measurements(tmp_path, {"plate1_H12_1_1.npy"})


def test_the_steps_after_measure_list_the_fields_of_the_fov_store(tmp_path):
    """Viability, wound closure and CellProfiler listed ``.npy`` files and found none."""
    from spacr import measure

    _project(tmp_path)
    settings = _settings(tmp_path, wound_source="intensity", wound_channel=0)
    fields = measure._measured_fields(settings)
    assert sorted(fields["rowID"] + fields["columnID"]) == ["r1c1", "r1c1", "r2c3"]
    out = tmp_path / "tiffs"
    out.mkdir()
    assert len(measure._cellprofiler_export(settings["src"], settings, str(out))) == 15
    assert measure._wound_closure_tables(settings["src"], settings)["file_name"].nunique() == 3


def test_a_cancelled_run_commits_the_crops_of_its_finished_fields(tmp_path, monkeypatch):
    from spacr import measure

    _project(tmp_path)

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(measure, "_compact_measure_store", stopped)
    with pytest.raises(KeyboardInterrupt):
        measure.measure_crop(_settings(tmp_path, save_png=True, crop_mode=["cell"]))
    assert len(_index(tmp_path)) == 6


def test_a_resume_measures_again_only_the_fields_without_crops(tmp_path, monkeypatch):
    """A killed run commits no crops at all; a finished run is skipped whole."""
    from spacr import crop_store, measure

    _project(tmp_path)
    settings = _settings(tmp_path, save_png=True, resume=True)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(crop_store, "_close_interrupted_sink", lambda *a: None, raising=False)
        patch.setattr(measure, "_compact_measure_store", killed)
        with pytest.raises(KeyboardInterrupt):
            measure.measure_crop(settings)
    measure.measure_crop(settings)
    assert len(_cells(tmp_path)) == 6
    assert len([r for r in _index(tmp_path).values() if r["object_type"] == "cell"]) == 6
    marks = ms._field_marks(_db(tmp_path))
    assert len(marks) == 3 and all(m["source_stamp"] for m in marks.values())
    from spacr.resume import _fields_without_crops
    assert not _fields_without_crops(settings["src"], _db(tmp_path), settings, marks)


def test_keep_all_nuclei_measures_the_field(tmp_path):
    """The cell table refused its own ``nucleus_count`` column, so every field failed."""
    from spacr.measure import measure_crop

    _npy_project(tmp_path)
    measure_crop(_npy_settings(tmp_path, nucleus_mask_dim=3, pathogen_mask_dim=None,
                               extra_nuclei="keep_all"))
    cells = _cells(tmp_path)
    assert len(cells) == 4 and cells["nucleus_count"].tolist() == [1] * 4


def test_a_run_names_failed_empty_and_left_out_fields_apart(tmp_path, capsys, monkeypatch):
    """A run with an unreadable field still said "Successfully completed run"."""
    from spacr import image_quality
    from spacr.measure import measure_crop

    merged = _npy_project(tmp_path, [f"plate1_A01_{n}" for n in range(1, 7)])
    (merged / "plate1_A01_3.npy").write_bytes(
        (merged / "plate1_A01_3.npy").read_bytes()[:5000])
    np.save(merged / "plate1_A01_4.npy", np.zeros((120, 120, 3), np.int32))
    bare = np.load(merged / "plate1_A01_5.npy")
    bare[..., 2:] = 0
    np.save(merged / "plate1_A01_5.npy", bare)
    monkeypatch.setattr(image_quality, "excluded_fields", lambda _root: {"plate1_A01_6.npy"})
    measure_crop(_npy_settings(tmp_path))
    lines = capsys.readouterr().out.splitlines()

    def named(title):
        at = lines.index(title)
        return lines[at + 1].strip()

    assert named("Fields failed: 1").startswith("plate1_A01_4.npy (IndexError: index 3 is out")
    assert named("Fields left out, damaged or unreadable file: 1").startswith("plate1_A01_3.npy (")
    assert named("Fields left out by the image-quality policy: 1") == "plate1_A01_6.npy"
    assert named("Fields measured, no cell in the mask: 1") == "plate1_A01_5.npy"
    assert "Successfully completed run" not in lines
    assert "Measure finished with missing fields: 2 of 5 field(s) could not be measured." in lines
    assert _cells(tmp_path)["file_name"].nunique() == 2


def test_a_run_with_an_empty_field_names_it_and_succeeds(tmp_path, capsys):
    from spacr.measure import measure_crop

    merged = _npy_project(tmp_path)
    bare = np.load(merged / "plate1_A01_2.npy")
    bare[..., 2:] = 0
    np.save(merged / "plate1_A01_2.npy", bare)
    measure_crop(_npy_settings(tmp_path))
    out = capsys.readouterr().out
    assert "Fields measured, no cell in the mask: 1\n  plate1_A01_2.npy" in out
    assert "Successfully completed run" in out


def test_a_resume_keeps_one_rescaling_factor_per_plate(tmp_path):
    """A brighter field added before the resume changed the factor of the new field only."""
    from spacr.measure import measure_crop

    _npy_project(tmp_path, ("plate1_A01_1",), top=100000)
    measure_crop(_npy_settings(tmp_path))
    data = np.load(tmp_path / "merged" / "plate1_A01_1.npy")
    data[..., :2] *= 3
    np.save(tmp_path / "merged" / "plate1_A01_2.npy", data)
    measure_crop(_npy_settings(tmp_path, resume=True))
    ms.forget_sessions()
    record = ms.read(_db(tmp_path), "intensity_rescale")
    assert len(record) == 2 and record["rescale_factor"].nunique() == 1
    assert _cells(tmp_path).groupby("file_name").size().to_dict() == {
        "plate1_A01_1": 2, "plate1_A01_2": 2}


@pytest.mark.parametrize("table", [
    "vacuole", "vacuole_host", "confluency", "confluency_well", "cell_cycle",
    "cell_cycle_well", "cell_cycle_fit", "cell_cycle_agreement", "wound", "wound_well",
    "wound_closure", "wound_condition", "viability", "viability_well", "viability_qc",
    "viability_dose_response", "viability_selectivity", "time_to_event",
    "time_to_event_curves", "time_to_event_summary", "time_to_event_tests",
    "time_to_event_cox", "bleach_correction", "cell_bleach_corrected",
    "cellprofiler_nuclei"])
def test_a_fresh_run_archives_every_step_table(project, table):  # noqa: F811
    from spacr import measure

    folder = os.path.dirname(project)
    rows = pd.DataFrame({"plateID": ["plate1"], "rowID": ["r1"], "columnID": ["c1"],
                         "value": [1.0]})
    for name in ("cell", table, "object_counts", "my_annotations"):
        ms.write_rows(folder, name, rows.assign(file_name="plate1_r1c1_1", count_type=name))
    src = os.path.join(os.path.dirname(folder), "merged")
    archived = measure._archive_measure_store({"src": src, "save_measurements": True})
    assert {"cell", table} <= set(archived)
    assert set(ms.tables(project)) == {"object_counts", "my_annotations"}


@pytest.mark.parametrize("mode, column", [("keep_all", "nucleus_count"), ("drop_exclude", "n_nuclei")])
def test_cells_merged_by_a_pathogen_keep_the_nuclei_of_both(tmp_path, mode, column):
    """The nuclei were counted per cell before a pathogen over two cells merged them."""
    from spacr.measure import measure_crop

    merged = tmp_path / "merged"
    merged.mkdir()
    data = np.zeros((120, 120, 5), np.uint16)
    data[..., :2] = np.random.default_rng(0).integers(1, 5000, (120, 120, 2))
    data[10:60, 10:50, 2], data[10:60, 50:90, 2], data[80:110, 10:60, 2] = 1, 2, 3
    data[15:25, 15:25, 3], data[15:25, 70:80, 3], data[85:95, 20:30, 3] = 1, 2, 3
    data[40:50, 40:60, 4] = 1
    np.save(merged / "plate1_A01_1.npy", data)
    measure_crop(_npy_settings(tmp_path, nucleus_mask_dim=3, pathogen_mask_dim=4,
                               extra_nuclei=mode, merge_edge_pathogen_cells=True))
    cells = _cells(tmp_path).set_index("object_label")
    assert cells[column].to_dict() == {1: 2, 3: 1}


@pytest.mark.parametrize("mode, area", [("drop_exclude", 144), ("merge", 260)])
@pytest.mark.parametrize("nucleus_min", [0, 20])
def test_a_cell_joined_by_a_pathogen_has_one_nucleus_row(tmp_path, mode, area, nucleus_min):
    """The further nuclei were set apart before two cells over one pathogen became one cell."""
    from spacr.measure import measure_crop

    merged = tmp_path / "merged"
    merged.mkdir()
    data = np.zeros((120, 120, 5), np.uint16)
    data[..., :2] = np.random.default_rng(0).integers(1, 5000, (120, 120, 2))
    data[10:60, 10:50, 2], data[10:60, 50:90, 2], data[80:110, 10:60, 2] = 1, 2, 3
    data[15:25, 15:25, 3], data[15:27, 70:82, 3], data[85:95, 20:30, 3] = 1, 2, 3
    data[30:34, 15:19, 3], data[85:93, 40:48, 3] = 4, 5
    data[40:50, 40:60, 4] = 1
    np.save(merged / "plate1_A01_1.npy", data)
    measure_crop(_npy_settings(tmp_path, nucleus_mask_dim=3, pathogen_mask_dim=4,
                               nucleus_min_size=nucleus_min, extra_nuclei=mode,
                               merge_edge_pathogen_cells=True))
    cells = _cells(tmp_path).set_index("object_label")
    assert cells["n_nuclei"].to_dict() == {1: 3, 3: 2}
    nuclei = ms.read(_db(tmp_path), "nucleus")
    assert sorted(nuclei["cell_id"].astype(int)) == [1, 3]
    areas = nuclei.set_index(nuclei["cell_id"].astype(int))["nucleus_area"]
    assert areas[1] == area
    assert areas[3] == {"drop_exclude": 100, "merge": 164}[mode]
