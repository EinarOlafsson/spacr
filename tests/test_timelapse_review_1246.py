"""Timelapse results that were wrong, lost or stale (item 1246)."""
import os
import sys
import types

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

import spacr.timelapse as T


def _squares(frames=3, size=40):
    masks = np.zeros((frames, size, size), np.uint16)
    masks[:, 5:13, 5:13] = 1
    masks[:, 22:30, 22:30] = 2
    return masks


def test_trackastra_takes_the_channel_stack_make_masks_hands_over(tmp_path, monkeypatch):
    masks = _squares()
    images = np.stack([masks * 10.0, masks * 0.0], axis=-1)
    seen = {}

    class Model:
        @classmethod
        def from_pretrained(cls, name, device=None):
            return cls()

        def track(self, imgs, labels, mode=None):
            seen["images"] = np.asarray(imgs)

    package = types.ModuleType("trackastra")
    model = types.ModuleType("trackastra.model")
    tracking = types.ModuleType("trackastra.tracking")
    model.Trackastra = Model
    tracking.graph_to_ctc = lambda graph, labels, outdir=None: (pd.DataFrame(), labels)
    for name, module in (("trackastra", package), ("trackastra.model", model),
                         ("trackastra.tracking", tracking)):
        monkeypatch.setitem(sys.modules, name, module)
    out = T._trackastra_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3,
                                    "cell", list(masks), images=images)
    np.testing.assert_array_equal(seen["images"], images[..., 0])
    assert len(out) == 3


def test_ultrack_takes_the_channel_stack_make_masks_hands_over(tmp_path, monkeypatch):
    masks = _squares()
    images = np.stack([masks * 10.0, masks * 0.0], axis=-1)
    seen = {}
    package = types.ModuleType("ultrack")
    utils = types.ModuleType("ultrack.utils")
    utils.labels_to_contours = lambda labels, sigma=None: (labels[0], labels[0])
    package.utils = utils
    package.MainConfig = lambda: types.SimpleNamespace(
        data_config=types.SimpleNamespace(working_dir=None, n_workers=1),
        linking_config=types.SimpleNamespace(max_distance=1, n_workers=1),
        segmentation_config=types.SimpleNamespace(n_workers=1),
        tracking_config=types.SimpleNamespace(division_weight=0))

    def track(config, foreground=None, contours=None, images=None):
        seen["images"] = np.asarray(images[0])

    package.track = track
    package.to_tracks_layer = lambda config: (None, {})
    package.tracks_to_zarr = lambda config, table: masks
    monkeypatch.setitem(sys.modules, "ultrack", package)
    monkeypatch.setitem(sys.modules, "ultrack.utils", utils)
    T._ultrack_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3,
                           "cell", list(masks), images=images)
    np.testing.assert_array_equal(seen["images"], images[..., 0])


@pytest.mark.parametrize("objects, tracked", [(["cell"], 3), (["nucleus"], None)])
def test_a_partly_masked_series_is_tracked_whole(tmp_path, monkeypatch, capsys, objects, tracked):
    from tests.test_object_sam_masks import _names, _run_generator, _tl

    obs = _run_generator(tmp_path, "partial series", monkeypatch, capsys, {
        "npz": {"n": 3}, "existing": _names(1),
        "settings": _tl(timelapse_mode="trackpy", timelapse_objects=objects, batch_size=3)})
    calls = obs["rec"]["trackpy"]
    assert [len(call["masks"]) for call in calls] == ([tracked] if tracked else [])
    first = np.unique(obs["masks"][_names(1)[0]]).tolist()
    assert first == ([0, 1, 2] if tracked else [7])


@pytest.mark.parametrize("by_iou", [False, True])
def test_a_field_without_objects_does_not_stop_the_run(tmp_path, by_iou):
    masks = np.zeros((3, 20, 20), np.uint16)
    out = T._trackpy_track_cells(
        str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3, "cell", masks, 20, 3, False,
        False, False, "trackpy", by_iou)
    assert len(out) == 3 and not np.any(out)
    table = pd.read_csv(tmp_path / "tracks" / "trackpy_tracks_cell_plate1_A01_1.csv")
    assert table.empty and {"frame", "track_id", "x", "y", "original_label"} <= set(table)


def _track(times, x, **over):
    return pd.DataFrame({"plateID": "plate1", "wellID": "A01", "fieldID": "1", "cellID": 1,
                         "frame": range(len(times)), "timeID": times,
                         "cell_centroid-0": 0.0, "cell_centroid-1": x, "infected": False,
                         "x": x, "y": 0.0, **over})


@pytest.mark.parametrize("frames, times, x, speed", [
    ([0, 1, 4, 5], [0, 1, 4, 5], [0.0, 2.0, 8.0, 10.0], 2.0),
    ([0, 1, 2, 3], [0, 1, 4, 5], [0.0, 2.0, 8.0, 10.0], 2.0),
    ([0, 1, 2, 3], [0, 10, 20, 30], [0.0, 2.0, 4.0, 6.0], 2.0),
    ([0, 1, 2, 3], [0, 0, 0, 0], [0.0, 2.0, 4.0, 6.0], 2.0),
])
def test_velocity_is_per_frame_across_a_gap(frames, times, x, speed):
    """A missed detection, a missing file, a coarse clock and no clock."""
    from spacr.qt.widgets.motility_preview import Calibration, track_metrics

    rows = _track(times, x, frame=frames)
    tracks = T._compute_velocities_and_well_summary(rows, {}, "infected", None, None)[0]
    assert tracks["v_px_per_frame"].tolist() == pytest.approx([speed])
    preview = track_metrics(rows, Calibration())
    assert preview["v_px_per_frame"].tolist() == pytest.approx([speed])


def test_an_organelle_mask_is_not_read_as_the_pathogen(tmp_path):
    merged = tmp_path / "merged"
    merged.mkdir()
    array = np.zeros((30, 30, 5), np.uint16)
    for plane, label in ((2, 1), (3, 5), (4, 9)):
        array[5:10, 5:10, plane] = label
    np.save(merged / "plate1_A01_1_1.npy", array)
    cell, nucleus, pathogen = T._load_masks_from_merged(
        str(tmp_path), ["plate1_A01_1_1.npy"], 2, 30, 30, nucleus_chan=None, pathogen_chan=1)
    assert (cell.max(), nucleus.max(), pathogen.max()) == (1, 0, 5)


def _peaks():
    return pd.DataFrame({
        "ID": ["p1_r1_c1_f1_o1", "p1_r1_c1_f1_o2", "p2_r1_c1_f1_o1"],
        "amplitude": [1.0, np.nan, 3.0], "infected": [0, 0, 0]})


def test_the_same_well_of_two_plates_stays_two_wells():
    both = T.summarize_per_well(_peaks())
    assert both["plateID"].tolist() == ["p1", "p2"]
    assert both["amplitude"].tolist() == [1.0, 3.0]
    assert both["cells_per_well"].tolist() == [2, 1]
    split = T.summarize_per_well_inf_non_inf(_peaks())
    assert split["plateID"].tolist() == ["p1", "p2"]


def test_a_cell_without_a_peak_is_not_counted_as_a_peak():
    split = T.summarize_per_well_inf_non_inf(_peaks()[:2].copy())
    assert split["peaks_per_well"].tolist() == [1]
    assert split["peaks_per_cell"].tolist() == [0.5]


def _calcium_database(path, short_field=False):
    from spacr.measurement_store import ensure_store
    from spacr.tabular import write_database

    rows = [{"plateID": "plate1", "rowID": "r1", "columnID": "c1", "fieldID": "f1",
             "timeID": f"t{t}", "object_label": label, "prcf": f"plate1_r1_c1_f1_t{t}",
             "cell_area": 100.0,
             "cell_channel_1_mean_intensity": 100 * np.exp(-0.05 * t) + 20 * (t == 4 + label)}
            for label in (1, 2) for t in range(1, 11)]
    if short_field:
        rows += [dict(row, fieldID="f2", prcf=row["prcf"].replace("_f1_", "_f2_"))
                 for row in rows if int(row["timeID"][1:]) <= 6]
    os.makedirs(path.parent)
    ensure_store(str(path))
    write_database(pd.DataFrame(rows), str(path), "cell", if_exists="replace",
                   canonicalise=False)
    parasites = pd.DataFrame([dict(row, cell_id=1, object_label=1)
                              for row in rows if row["object_label"] == 1])
    write_database(parasites, str(path), "pathogen", if_exists="replace", canonicalise=False)


def test_tracks_in_every_frame_pass_a_transience_threshold_of_one(tmp_path):
    path = tmp_path / "measurements" / "measurements.db"
    _calcium_database(path)
    result = T.analyze_calcium_oscillations(str(path), transience_threshold=1.0)
    assert result is not None
    assert result[0]["object_label"].nunique() == 2


def test_the_infection_figure_is_saved_as_figure_two(tmp_path, monkeypatch):
    path = tmp_path / "measurements" / "measurements.db"
    _calcium_database(path)
    saved = {}
    monkeypatch.setattr(T, "save_figure", lambda fig, src, figure_number:
                        saved.update({figure_number: len(fig.axes)}))
    T.analyze_calcium_oscillations(str(path), pathogen="pathogen")
    assert saved == {1: 1, 2: 2}


@pytest.mark.parametrize("suffix", ["", "_norm_timelapse"])
def test_event_timing_groups_fields_by_their_well(suffix):
    fields = [f"plate1_A01_1{suffix}", f"plate1_A01_2{suffix}", f"plate1_B02_1{suffix}"]
    table = pd.DataFrame({"track_id": [1, 1], "frame": [0, 5]})
    events = pd.DataFrame({"field": fields, "track_id": 1, "frame": 3,
                           "event": "death", "probability": 0.9})
    objects, order = T._event_timing(dict.fromkeys(fields, table), events)["death"]
    assert len(order) == 2 and objects["columnID"].tolist() == ["c1", "c1", "c2"]
    named = T._event_timing(dict.fromkeys(fields, table), events, ["drug=A01", "dmso=B02"])
    assert named["death"][1] == ["drug", "dmso"]


def test_btrack_tables_name_the_well_of_a_make_masks_batch(tmp_path, monkeypatch):
    pytest.importorskip("btrack")
    from btrack import datasets
    from tests.test_cov_timelapse_btrack import _install_fake_tracker, _tracks_from_masks

    masks = _squares()
    monkeypatch.setattr(datasets, "cell_config", lambda: "config")
    _install_fake_tracker(monkeypatch, _tracks_from_masks(masks))
    T._btrack_track_cells(str(tmp_path / "masks"), "plate1_A01_1_norm_timelapse", ["a"] * 3,
                          "cell", False, False, masks, "btrack", False)
    table = pd.read_csv(next((tmp_path / "tracks").glob("btrack_tracks_cell_*.csv")))
    assert set(table["wellID"]) == {"A01"} and set(table["plateID"]) == {"plate1"}


def test_a_btrack_track_with_a_filled_gap_is_transient(tmp_path, monkeypatch):
    pytest.importorskip("btrack")
    from btrack import datasets
    from tests.test_cov_timelapse_btrack import (_FakeTrack, _install_fake_tracker,
                                                 _tracks_from_masks)

    masks = _squares()
    masks[1][masks[1] == 2] = 0
    whole, broken = _tracks_from_masks(masks)
    filled = _FakeTrack(broken.ID, [0, 1, 2], [broken.x[0], 27.1, broken.x[1]],
                        [broken.y[0], 27.1, broken.y[1]], [0.0] * 3)
    monkeypatch.setattr(datasets, "cell_config", lambda: "config")
    _install_fake_tracker(monkeypatch, [whole, filled])
    out = T._btrack_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3,
                                "cell", False, False, masks, "btrack", True)
    assert np.unique(out).tolist() == [0, whole.ID]


def test_one_bad_series_does_not_lose_the_next_field(tmp_path):
    from spacr.io import concatenate_and_normalize
    from tests.test_io_normalize import _settings

    stack = tmp_path / "stack"
    stack.mkdir()
    rng = np.random.default_rng(0)
    for field, sizes in ((1, (16, 20)), (2, (16, 16))):
        for t, size in enumerate(sizes, 1):
            np.save(stack / f"plate1_A01_{field}_{t}.npy",
                    rng.integers(0, 900, (size, 16, 1)).astype(np.uint16))
    concatenate_and_normalize(str(stack), [0], settings=_settings(
        timelapse=True, nucleus_channel=None, cell_channel=0))
    made = [p.name for p in (tmp_path / "masks").glob("*.npz")]
    assert made == ["plate1_A01_2_norm_timelapse.npz"]


def _merged_field(folder, shift):
    folder.mkdir(exist_ok=True)
    for t in range(3):
        array = np.zeros((60, 60, 2), np.uint16)
        array[..., 0] = 50
        array[10:20, 10 + shift * t:20 + shift * t, 1] = 1
        np.save(folder / f"plate1_A01_1_{t + 1}.npy", array)


def test_cached_motility_measurements_follow_the_merged_fields(tmp_path):
    settings = {"src": str(tmp_path), "channels": [0], "cell_channel": 0,
                "nucleus_channel": None, "pathogen_channel": None, "n_jobs": 1,
                "infection_intensity_qc": False, "make_mask_panel": False,
                "make_adjusted_panel": False, "reuse_existing_measurements": True}
    merged = tmp_path / "merged"
    _merged_field(merged, 2)
    T.automated_motility_assay(dict(settings))
    _merged_field(merged, 6)
    for path in merged.iterdir():
        os.utime(path, ns=(2_000_000_000_000_000_000,) * 2)
    rows = T.automated_motility_assay(dict(settings)).sort_values("frame")
    assert np.diff(rows["cell_centroid-1"]).tolist() == [6.0, 6.0]


def test_unchanged_motility_measurements_are_still_reused(tmp_path, monkeypatch):
    settings = {"src": str(tmp_path), "channels": [0], "cell_channel": 0,
                "nucleus_channel": None, "pathogen_channel": None, "n_jobs": 1,
                "infection_intensity_qc": False, "make_mask_panel": False,
                "make_adjusted_panel": False, "reuse_existing_measurements": True}
    _merged_field(tmp_path / "merged", 2)
    T.automated_motility_assay(dict(settings))
    monkeypatch.setattr(T, "_process_merged_group", None)
    assert len(T.automated_motility_assay(dict(settings))) == 3


@pytest.mark.parametrize("prefix", ["", "t", "T00"])
def test_series_frames_are_ordered_by_number(prefix):
    from spacr.image_store import _time_key
    from spacr.io import _generate_time_lists, _time_order

    names = [f"plate1_A01_1_{prefix}{t}.npy" for t in (10, 9, 1, 2)]
    ordered = [f"plate1_A01_1_{prefix}{t}.npy" for t in (1, 2, 9, 10)]
    assert _generate_time_lists(names) == [ordered]
    assert sorted(names, key=_time_key) == ordered
    assert sorted([f"{prefix}{t}" for t in (10, 9)], key=_time_order)[0].endswith("9")


def test_the_displacement_limit_is_per_frame_across_a_gap():
    from spacr.qt.widgets.motility_preview import smooth_and_filter_tracks

    rows = _track([0, 1, 5, 6], [0.0, 20.0, 100.0, 120.0], frame=[0, 1, 5, 6])
    assert len(T._smooth_tracks_and_features(rows, max_displacement=50.0)) == 4
    assert smooth_and_filter_tracks(rows, 50.0)[2] == 0
    jump = _track([0, 1, 2, 3], [0.0, 20.0, 100.0, 120.0], frame=[0, 1, 2, 3])
    assert len(T._smooth_tracks_and_features(jump, max_displacement=50.0)) == 0
    assert smooth_and_filter_tracks(jump, 50.0)[2] == 1


def test_every_well_keeps_its_own_embedding_figure(tmp_path):
    rng = np.random.default_rng(1)
    rows = [{"plateID": "plate1", "wellID": well, "fieldID": "1", "cellID": cell, "frame": 0,
             "infected": cell % 2 == 0,
             "cell_area": rng.normal(100 + 60 * (cell % 2 == 0), 5),
             "cell_p95_intensity_ch0": rng.normal(100 + 500 * (cell % 2 == 0), 10)}
            for well in ("A01", "A02") for cell in range(1, 61)]
    T._apply_infection_intensity_qc(
        pd.DataFrame(rows), {"infection_intensity_qc": True, "infection_intensity_strategy": "pca",
                             "infection_intensity_qc_scope": "well"},
        "infected", 0, str(tmp_path))
    names = [path.name for path in tmp_path.iterdir() if "qc_embedding" in path.name]
    assert len(names) == 2 and all(any(w in n for n in names) for w in ("A01", "A02"))


def test_a_trackastra_release_that_returns_the_masks_too_is_read():
    graph, masks = object(), _squares()
    assert T._trackastra_graph((graph, masks)) is graph
    assert T._trackastra_graph(graph) is graph


def test_ultrack_contours_stay_on_the_cpu_when_cucim_is_missing(monkeypatch):
    import importlib.util

    from scipy import ndimage

    gpu = types.SimpleNamespace(name="cupy")
    module = types.ModuleType("ultrack.utils.edge")
    module.xp, module.import_module = gpu, None

    def convert(labels, sigma=None):
        """Read the array module the way Ultrack does."""
        assert module.import_module("scipy", "ndimage") is ndimage
        return module.xp.asarray(labels[0]) > 0, sigma

    monkeypatch.setitem(sys.modules, "ultrack.utils.edge", module)
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "cucim" else find(name, *a))
    found = T._ultrack_labels_to_contours(types.SimpleNamespace(labels_to_contours=convert))
    foreground, sigma = found([_squares()], sigma=2.0)
    assert type(foreground) is np.ndarray and sigma == 2.0
    assert module.xp is gpu and module.import_module is None


def test_resume_merges_again_when_a_mask_is_newer(tmp_path):
    from spacr.io import _load_and_concatenate_arrays

    stack, masks = tmp_path / "stack", tmp_path / "masks" / "cell_mask_stack"
    stack.mkdir()
    masks.mkdir(parents=True)
    names = [f"plate1_A01_1_{t}.npy" for t in (1, 2)]
    for name in names:
        np.save(stack / name, np.zeros((16, 16, 1), np.uint16))
        np.save(masks / name, np.full((16, 16), 1, np.uint16))

    def merge(resume):
        """Merge the two frames and return the label of each."""
        _load_and_concatenate_arrays(str(tmp_path), [0], 0, None, None, None, resume=resume)
        return [int(np.load(tmp_path / "merged" / name)[..., 1].max()) for name in names]

    assert merge(False) == [1, 1]
    np.save(masks / names[0], np.full((16, 16), 5, np.uint16))
    later = os.path.getmtime(tmp_path / "merged" / names[0]) + 10
    os.utime(masks / names[0], (later, later))
    kept = os.stat(tmp_path / "merged" / names[1]).st_mtime_ns
    assert merge(True) == [5, 1]
    assert os.stat(tmp_path / "merged" / names[1]).st_mtime_ns == kept


def test_btrack_says_which_objects_it_left_out(tmp_path, monkeypatch, capsys):
    pytest.importorskip("btrack")
    from btrack import datasets
    from tests.test_cov_timelapse_btrack import _install_fake_tracker, _tracks_from_masks

    masks = _squares()
    monkeypatch.setattr(datasets, "cell_config", lambda: "config")
    _install_fake_tracker(monkeypatch, _tracks_from_masks(masks)[:1])
    T._btrack_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3,
                          "cell", False, False, masks, "btrack", False)
    assert "3 of 6 cell objects of plate1_A01_1 in no track" in capsys.readouterr().out


def test_frames_left_out_by_image_quality_are_said(tmp_path, monkeypatch, capsys):
    from tests.test_object_sam_masks import _names, _run_generator, _tl

    obs = _run_generator(tmp_path, "excluded frame", monkeypatch, capsys, {
        "npz": {"n": 3}, "settings": _tl(timelapse_mode="trackpy", batch_size=3,
                                         image_qc_excluded_fields=[_names(2)[0]])})
    assert obs["rec"]["trackpy"][0]["batch_filenames"] == _names(1, 3)
    assert "left out 1 of 3 frames" in obs["out"]


def test_a_shorter_movie_keeps_its_calcium_tracks(tmp_path):
    path = tmp_path / "measurements" / "measurements.db"
    _calcium_database(path, short_field=True)
    result = T.analyze_calcium_oscillations(str(path))
    assert result is not None
    assert result[0].groupby("fieldID")["object_label"].nunique().to_dict() == {"f1": 2, "f2": 2}


def test_trackastra_keeps_objects_it_linked_to_nothing(tmp_path, monkeypatch):
    masks = _squares()
    linked = np.where(masks == 1, 1, 0)
    package = types.ModuleType("trackastra")
    model = types.ModuleType("trackastra.model")
    tracking = types.ModuleType("trackastra.tracking")
    model.Trackastra = types.SimpleNamespace(from_pretrained=lambda name, device=None:
                                             types.SimpleNamespace(track=lambda *a, **k: None))
    tracking.graph_to_ctc = lambda graph, labels, outdir=None: (
        pd.DataFrame({"label": [1], "t1": [0], "t2": [2], "parent": [0]}), linked)
    for name, module in (("trackastra", package), ("trackastra.model", model),
                         ("trackastra.tracking", tracking)):
        monkeypatch.setitem(sys.modules, name, module)
    out = T._trackastra_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3,
                                    "cell", masks)
    assert [np.unique(frame).tolist() for frame in out] == [[0, 1, 2], [0, 1, 3], [0, 1, 4]]
    table = pd.read_csv(tmp_path / "tracks" / "trackastra_tracks_cell_plate1_A01_1.csv")
    assert set(table["parent_track_id_source"]) == {"trackastra"} and len(table) == 6
