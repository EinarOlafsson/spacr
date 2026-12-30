"""Item 1180: a sample of fields corrects the segmentation, the masks of the plate give the final maps.

The synthetic plate of item 1216 with two wells of four fields, two of them
placed. The engine is the shipped one; Cellpose is a threshold model that
records every plane it is given, so a field that is segmented twice shows.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

import pandas as pd

from spacr import batch, cli, ops_engine, ops_flatfield
from spacr.ops_settings import OPS_DEFAULTS
from spacr.ops_store import read_table
from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION
from tests import test_run_builds_its_flat_maps_1216 as base
from tests.test_run_builds_its_flat_maps_1216 import CHANNELS, PLACED, PLATE, _maps, _measured

ROUTE = {"ops_flatfield_fields_per_well": 1, "ops_flatfield_final_map": "all_masks",
         "ops_flatfield_seed": 3, "ops_flatfield_sigma_px": 80.0}
SEGMENT_AND_MEASURE = ("ph_segment", "ph_measure")


class _Stopped(BaseException):
    """Stands for a killed run: no handler of the engine catches it."""


def _run(run, tiles, wells, phases=SEGMENT_AND_MEASURE, **extra):
    """One run on the route."""
    return base._run(run, tiles, wells, phases, **{**ROUTE, **extra})


def _info(folder):
    """``flat_info.json`` of a maps folder."""
    return json.loads((folder / "flat_info.json").read_text())


def _nuclei_calls(fed):
    """How many fields the nucleus model was given."""
    return sum(1 for role, _plane in fed if role == "nucleus")


@pytest.fixture(scope="module")
def tiles(tmp_path_factory):
    """Two wells of four fields each."""
    return base._write_plate(tmp_path_factory.mktemp("small") / "tiles", sites=4, wells=("A1", "A2"))


@pytest.fixture(scope="module")
def whole(tiles, tmp_path_factory):
    """Both wells in one undisturbed call: ``(folder, result, planes fed)``."""
    run = tmp_path_factory.mktemp("whole") / "run"
    return (run, *_run(run, tiles, ["A1", "A2"]))


def test_one_call_segments_the_plate_once_and_measures_with_the_final_map(whole):
    """Sample, segmentation maps, one segmentation, final maps from every mask, measurement."""
    run, out, fed = whole
    assert "status" not in out
    assert _nuclei_calls(fed) == 2 + 2 * len(PLACED)
    segmentation, first = _maps(run / "flatfield" / "segmentation")
    final, last = _maps(run / "flatfield")
    for channel in CHANNELS:
        assert first["md5"][channel] != last["md5"][channel], channel
    drawn = {w: ops_flatfield.choose_flat_fields([(w, s) for s in range(4)], 1, 3)[0][1]
             for w in ("A1", "A2")}
    assert first["built_from"]["purpose"] == "segmentation"
    assert first["built_from"]["seed"] == 3 and first["built_from"]["fields_per_well"] == 1
    assert first["built_from"]["fields_by_well"] == {w: [s] for w, s in drawn.items()}
    source = last["built_from"]
    assert source["purpose"] == "final" and source["masks"] == "phenotype_masks"
    assert source["fields_by_well"] == {"A1": [0, 1], "A2": [0, 1]}
    assert source["wells_skipped"] == {}
    assert source["segmentation_map"]["md5"] == first["md5"]
    assert source["segmentation_map"]["seed"] == 3
    assert source["segmentation_map"]["fields_by_well"] == first["built_from"]["fields_by_well"]

    nuclei = 0
    for well in ("A1", "A2"):
        report = json.loads((run / well / "ops_report.json").read_text())
        maps = report["flatfield_maps"]
        assert maps["md5"] == last["md5"] and maps["segmentation"]["md5"] == first["md5"]
        assert maps["well_in_fit"] is True
        assert report["provenance"]["segment_flatfield_md5"]["DAPI"] == first["md5"]["DAPI"]
        assert report["ph_fields"]["ph_measure"]["flatfield"]["md5"] == last["md5"]
        cells = _measured(run, well)
        assert set(cells["flatfield_map"]) == {"final:" + maps["set_md5"]}
        marker = json.loads((run / well / "phenotype_cells" / "part_options.json").read_text())
        assert last["md5"]["A594"] in json.dumps(marker)
        assert first["md5"]["A594"] not in json.dumps(marker)
        nuclei += len(cells)
    assert source["tables"]["DAPI"]["rows"] == nuclei
    runs = ops_engine.read_run_record(str(run))["runs"]
    assert [r["phases"] for r in runs] == [list(SEGMENT_AND_MEASURE)]


def test_the_masks_of_the_sample_are_never_masks_of_the_run(whole):
    """The sample lies in ``flatfield/build`` with its own store; the run segmented its fields itself."""
    run, _out, fed = whole
    build = run / "flatfield" / "build"
    sampled = {p.parent.parent.name: p for p in build.rglob(f"phenotype_masks_raw/{PLATE}.ome.zarr")}
    assert set(sampled) == {"A1", "A2"}
    assert not list(run.glob("A*/phenotype_masks_raw/*"))
    assert not list(run.rglob("*.npz"))
    assert not list(build.rglob("phenotype_masks/site-*"))
    settings = {"plate": PLATE}
    for well in ("A1", "A2"):
        paths = ops_engine._ph_mask_paths(str(run), PLATE, well, settings)
        assert sorted(paths) == list(PLACED)
        assert not any(str(build) in path for path in paths.values())


def test_wells_run_one_by_one_end_segmented_and_then_give_the_same_maps(whole, tiles, tmp_path, capsys):
    """The first well stops after its segmentation, names the other and how to go on; nothing is redone."""
    run = tmp_path / "run"
    out, fed = _run(run, tiles, ["A1"])
    assert _nuclei_calls(fed) == 2 + len(PLACED)
    assert out["status"] == ops_engine.WAITING_FOR_WELLS
    assert list(out["waiting_for"]) == ["A2"]
    assert out["continue"] == {"phases": ["ph_measure"], "wells": ["A1"]}
    said = capsys.readouterr().out
    for words in ("this is not an error", "A2 (no field of it is placed and segmented)",
                  "--set ops_phases=ph_measure", "--set ops_flatfield_skip_wells=A2"):
        assert words in said, words
    assert not (run / "A1" / "phenotype_cells").exists() or not list(
        (run / "A1" / "phenotype_cells").glob("site-*"))
    assert _info(run / "flatfield")["pending"]
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    assert report["flatfield_maps"]["pending"] is True
    with pytest.raises(ValueError, match="pending"):
        ops_flatfield.load_flat_maps(str(run / "flatfield"), ["DAPI"])

    out, fed = _run(run, tiles, ["A2"])
    assert "status" not in out and _nuclei_calls(fed) == len(PLACED)
    out, fed = _run(run, tiles, ["A1"], phases=("ph_measure",))
    assert "status" not in out and not fed
    for name in ("", "segmentation"):
        expected, _ = _maps(whole[0] / "flatfield" / name)
        found, _ = _maps(run / "flatfield" / name)
        for channel in CHANNELS:
            assert found[channel].tobytes() == expected[channel].tobytes(), (name, channel)
    for well in ("A1", "A2"):
        pd.testing.assert_frame_equal(_measured(run, well), _measured(whole[0], well))


WHERE = ("in the sample", "before the segmentation maps are started",
         "between two segmentation maps", "in the second well", "before a well is recorded",
         "between two final maps", "before the first measurement")


@pytest.mark.parametrize("where", WHERE)
def test_a_run_stopped_between_two_steps_goes_on_and_repeats_nothing(
        whole, tiles, tmp_path, monkeypatch, where):
    """Same maps and tables as an undisturbed run, every field segmented once, and no early measurement."""
    run = tmp_path / "run"
    seen = []
    kept_eval = base._Model.eval

    def seeing(self, image, *rest, **named):
        seen.append(self.role)
        return kept_eval(self, image, *rest, **named)

    monkeypatch.setattr(base._Model, "eval", seeing)

    def stop_at(patch, owner, name, at, matches=lambda *rest, **named: True):
        kept, calls = getattr(owner, name), []

        def stopping(*rest, **named):
            if matches(*rest, **named):
                calls.append(1)
                if len(calls) == at:
                    raise _Stopped
            return kept(*rest, **named)

        patch.setattr(owner, name, stopping)

    with monkeypatch.context() as patch:
        if where == "in the sample":
            stop_at(patch, ops_engine, "_ph_segment_sample", 2)
        elif where == "before the segmentation maps are started":
            stop_at(patch, ops_engine.os, "rename", 1, lambda a, b: str(b).endswith("segmentation"))
        elif where == "between two segmentation maps":
            stop_at(patch, ops_flatfield, "save_flat_map", 2,
                    lambda folder, *rest, **named: str(folder).endswith("segmentation"))
        elif where == "in the second well":
            stop_at(patch, ops_engine, "_ph_fields", 1,
                    lambda db, plate, well, *rest, **named: well == "A2"
                    and named.get("mask_folder") is None)
        elif where == "before a well is recorded":
            stop_at(patch, ops_engine, "_ph_record_segmented", 2)
        elif where == "between two final maps":
            stop_at(patch, ops_flatfield, "save_flat_map", 3,
                    lambda folder, plate, channel, flat, record, **named:
                    (record.get("built_from") or {}).get("purpose") == "final")
        else:
            stop_at(patch, ops_engine, "_ph_measure_field", 1)
        with pytest.raises(_Stopped):
            _run(run, tiles, ["A1", "A2"])
    if where != "before the first measurement":
        with pytest.raises((ValueError, FileNotFoundError)):
            ops_flatfield.load_flat_maps(str(run / "flatfield"), list(CHANNELS))
        assert not list(run.glob("A*/phenotype_cells/site-*"))
    for well in ("A1", "A2"):
        assert not ops_engine._ph_well_held(str(run / "flatfield"), well)
    out, _fed = _run(run, tiles, ["A1", "A2"])
    assert "status" not in out
    assert seen.count("nucleus") == _nuclei_calls(whole[2])
    for name in ("", "segmentation"):
        expected, _ = _maps(whole[0] / "flatfield" / name)
        found, _ = _maps(run / "flatfield" / name)
        for channel in CHANNELS:
            assert found[channel].tobytes() == expected[channel].tobytes(), (name, channel)
    for well in ("A1", "A2"):
        pd.testing.assert_frame_equal(_measured(run, well), _measured(whole[0], well))


_CHILD = """
import json, os, sys, time
from pathlib import Path
from spacr import _mask_batches
from tests import test_final_flat_map_from_all_masks_1180 as t
_mask_batches._wait_for_ram = lambda *args, **kwargs: 0.0
run, tiles, well, gate = sys.argv[1:]
Path(gate, well).write_text("ready")
while len(os.listdir(gate)) < 2:
    time.sleep(0.02)
out, fed = t._run(Path(run), Path(tiles), [well])
Path(run, well + ".out").write_text(json.dumps([out.get("status"), t._nuclei_calls(fed)]))
"""


def test_two_wells_run_at_the_same_time_wait_and_share_one_final_map(whole, tiles, tmp_path):
    """Each process segments its well, waits for the other and measures with the one final map."""
    run, gate = tmp_path / "run", tmp_path / "gate"
    run.mkdir(), gate.mkdir()
    base._place(str(run / "measurements.db"), ["A1", "A2"])
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    started = [subprocess.Popen([sys.executable, "-c", _CHILD, str(run), str(tiles), well, str(gate)],
                                env={**os.environ, "PYTHONPATH": here}, cwd=str(tmp_path),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
               for well in ("A1", "A2")]
    said = [p.communicate(timeout=600)[0] for p in started]
    assert [p.returncode for p in started] == [0, 0], said
    ended = [json.loads((run / f"{well}.out").read_text()) for well in ("A1", "A2")]
    assert [status for status, _n in ended] == [None, None], said
    assert sum(n for _status, n in ended) == _nuclei_calls(whole[2])
    found, info = _maps(run / "flatfield")
    expected, _ = _maps(whole[0] / "flatfield")
    for channel in CHANNELS:
        assert found[channel].tobytes() == expected[channel].tobytes(), channel
    assert sum("fitting the final flat-field maps" in text for text in said) == 1
    for well in ("A1", "A2"):
        pd.testing.assert_frame_equal(_measured(run, well), _measured(whole[0], well))


def test_the_map_record_is_never_seen_half_written(tmp_path, monkeypatch):
    """Two wells of one plate record their maps; one read the file while the other wrote it, and stopped."""
    from pathlib import Path

    from spacr import ops_flatfield as ff

    info = {"md5_record": True, "md5": {"DAPI": "a"}, "folder": "maps"}
    ff.record_flat_md5(str(tmp_path), info)
    path = Path(ff._run_file(str(tmp_path), "illumination_md5.json"))
    before = path.read_bytes()
    assert before == json.dumps({"md5": {"DAPI": "a"}, "folder": "maps"}, indent=1).encode()
    seen, replace = [], os.replace

    def watched(source, target, *args, **kwargs):
        seen.append(path.read_bytes())  # what the other well reads while this one writes
        return replace(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "replace", watched)
    ff.record_flat_md5(str(tmp_path), {**info, "md5": {"DAPI": "a", "GFP": "b"}})
    assert seen == [before]
    assert json.loads(path.read_text())["md5"] == {"DAPI": "a", "GFP": "b"}


def test_a_run_waits_for_a_well_that_another_run_holds(tiles, tmp_path, capsys):
    """The lock of a live run is waited for; once it is released without masks the well is named."""
    import fcntl
    import threading

    run = tmp_path / "run"
    _run(run, tiles, ["A1"], phases=("ph_segment",))
    lock = ops_engine._ph_well_file(str(run / "flatfield"), "A2", "lock")
    ended = []
    with open(lock, "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        thread = threading.Thread(target=lambda: ended.append(
            _run(run, tiles, ["A1"], phases=("ph_measure",))[0]))
        thread.start()
        for _ in range(300):
            if "which another run is segmenting; this run waits" in capsys.readouterr().out:
                break
            time.sleep(0.1)
        else:
            pytest.fail("the run did not say that it waits")
        assert not ended
        fcntl.flock(held, fcntl.LOCK_UN)
        thread.join(60)
    assert list(ended[0]["waiting_for"]) == ["A2"]


def _break(folder, well, site):
    """Cut the AF750 file of one field."""
    path = next(folder.glob(f"*_{well}_AF750_Site-{site}.tif"))
    path.write_bytes(path.read_bytes()[:200])


def test_a_failed_well_is_named_and_can_be_left_out_explicitly(tiles, tmp_path, capsys):
    """A well over the limit of failed fields blocks the plate until the user leaves it out."""
    plate, run = tmp_path / "tiles", tmp_path / "run"
    shutil.copytree(tiles, plate)
    _break(plate, "A2", 1)
    with pytest.raises(ValueError, match="ops_max_failed_field_share|were left out"):
        _run(run, plate, ["A2"])
    assert not ops_engine._ph_well_held(str(run / "flatfield"), "A2")
    out, _fed = _run(run, plate, ["A1"])
    assert out["waiting_for"] == {"A2": "its segmentation did not run to the end"}

    for wrong, message in (("B7", "without phenotype tiles"), (["A1", "A2"], "leaves no well")):
        with pytest.raises(ValueError, match=message):
            _run(run, plate, ["A1"], phases=("ph_measure",), ops_flatfield_skip_wells=wrong)
    out, _fed = _run(run, plate, ["A1"], phases=("ph_measure",),
                     ops_flatfield_skip_wells="a2")
    assert "status" not in out
    source = _info(run / "flatfield")["built_from"]
    assert source["wells"] == ["A1"]
    assert source["wells_skipped"] == {
        "A2": "ops_flatfield_skip_wells; its segmentation did not run to the end"}
    assert "leaves wells ['A2'] out of the flat-field maps" in capsys.readouterr().out

    before = _info(run / "flatfield")["md5"]
    out, _fed = _run(run, plate, ["A2"], ops_max_failed_field_share=1.0)
    maps = json.loads((run / "A2" / "ops_report.json").read_text())["flatfield_maps"]
    assert maps["well_in_fit"] is False and maps["md5"] == before
    assert set(_measured(run, "A2")["flatfield_map"]) == {"final:" + maps["set_md5"]}
    assert _info(run / "flatfield")["md5"] == before


def test_a_skipped_well_gives_no_field_to_either_fit(tiles, tmp_path):
    """Named from the start, the well is in no sample; a run of every placed well leaves it unmeasured."""
    run = tmp_path / "run"
    run.mkdir()
    base._place(str(run / "measurements.db"), ["A1", "A2"])
    _run(run, tiles, ["A1"], phases=("ph_segment",), ops_flatfield_skip_wells=["A2"])
    assert _info(run / "flatfield" / "segmentation")["built_from"]["wells"] == ["A1"]
    assert list(_info(run / "flatfield")["fields_by_well"]) == ["A1"]
    settings = {"plate": PLATE, "dst_root": str(run), "phenotype_source": str(tiles),
                "ops_ph_channels": ",".join(CHANNELS), "ops_ph_downsample": 1,
                "ops_ph_cell_model": "cyto3", "ops_ph_texture": False, "n_workers": 1,
                "ops_gpu": False, "ops_flatfield_fields": 40, **ROUTE,
                "ops_flatfield_skip_wells": ["A2"]}
    out = ops_engine.run_ops(settings, phases=("ph_measure",))
    assert list(out["wells"]) == ["A1"]
    assert list(out["wells_not_run"]) == ["A2"]


def test_a_run_of_some_fields_does_not_count_as_a_finished_well(tiles, tmp_path):
    """``ops_ph_sites`` leaves the well open, and the message counts the fields without masks."""
    run = tmp_path / "run"
    _run(run, tiles, ["A1"], phases=("ph_segment",), ops_ph_sites="0")
    _run(run, tiles, ["A2"], phases=("ph_segment",))
    out, fed = _run(run, tiles, ["A2"], phases=("ph_measure",))
    assert out["waiting_for"] == {"A1": "1 of its 2 placed fields have no mask"}
    out, fed = _run(run, tiles, ["A1"])
    assert "status" not in out and _nuclei_calls(fed) == 1


def test_a_folder_of_the_other_route_is_refused(whole, tiles, tmp_path):
    """Both ways, also while the maps are pending, and the maps stay as they are."""
    run = tmp_path / "route"
    shutil.copytree(whole[0], run)
    before = _info(run / "flatfield")
    with pytest.raises(ValueError, match="started with ops_flatfield_final_map 'all_masks'"):
        _run(run, tiles, ["A1"], ops_flatfield_final_map="sample")
    assert _info(run / "flatfield") == before
    other = tmp_path / "sample"
    _run(other, tiles, ["A1"], ops_flatfield_final_map="sample")
    with pytest.raises(ValueError, match="started with ops_flatfield_final_map 'sample'"):
        _run(other, tiles, ["A1"])


def test_the_segmentation_maps_are_never_replaced_by_the_final_ones(whole, tiles, tmp_path):
    """With its maps gone, segmenting stops: not raw, not with the final maps."""
    run = tmp_path / "run"
    shutil.copytree(whole[0], run)
    shutil.rmtree(run / "flatfield" / "segmentation")
    with pytest.raises(ValueError, match="must not take their place"):
        _run(run, tiles, ["A1"])
    settings = {"dst_root": str(run), "ops_ph_segment_flatfield": True}
    with pytest.raises(FileNotFoundError):
        ops_engine._ph_segment_flat(settings, str(run), CHANNELS)


def test_settings_that_cannot_run_the_route_are_refused(tiles, tmp_path):
    """Every field, a list of object fields, raw segmentation and unknown words."""
    for extra, message in (({"ops_flatfield_fields_per_well": "all"}, "needs a number"),
                           ({"ops_flatfield_object_fields": 3}, "needs a number"),
                           ({"ops_ph_segment_flatfield": False}, "needs ops_ph_segment_flatfield on"),
                           ({"ops_flatfield_final_map": "masks"}, "must be one of")):
        with pytest.raises(ValueError, match=message):
            _run(tmp_path / "run", tiles, ["A1"], **extra)


def test_the_default_route_has_one_set_and_no_new_column(tiles, tmp_path):
    """Nothing of the route is written by a run without it."""
    assert OPS_DEFAULTS["ops_flatfield_final_map"] == "sample"
    assert OPS_DEFAULTS["ops_flatfield_skip_wells"] is None
    assert DEFAULT_CHANGES[1182] == {"ops_flatfield_final_map": "sample"}
    assert SETTINGS_SCHEMA_VERSION >= 1182
    run = tmp_path / "run"
    out, _fed = _run(run, tiles, ["A1"], ops_flatfield_final_map="sample")
    assert "ph_flatfield_segmentation" not in out
    info = _info(run / "flatfield")
    assert "final_map" not in info and "purpose" not in info["built_from"]
    assert not {"segmentation", "wells"} & set(os.listdir(run / "flatfield"))
    assert "flatfield_map" not in _measured(run, "A1")


def test_placement_and_the_tables_run_in_the_same_call(whole, tiles, tmp_path, monkeypatch):
    """Stitch, placement, both map fits, merge and tables in one call; the store names the maps.

    The first merge runs with both wells placed and the default alignment, ``'tile_affine'``.
    """
    run = tmp_path / "run"
    sequencing = tmp_path / "sbs"
    sequencing.mkdir()
    run.mkdir()
    for well in ("A1", "A2"):
        tifffile.imwrite(sequencing / f"10X_c1_{well}_DAPI-CY3-A594-CY5-CY7_Site-0.tif",
                         np.random.default_rng(0).integers(1, 900, (5, 64, 64)).astype(np.uint16))
    order = []

    def noted(name, kept):
        def noting(*rest, **named):
            order.append(name)
            return kept(*rest, **named)
        return noting

    def placing(db, plate, well, *rest):
        order.append(f"place {well}")
        frame = pd.DataFrame([{"plate": PLATE, "well": well, "site": site, "sbs_site": 0,
                               "centre_y": 1000.0 + 100 * site, "centre_x": 1000.0,
                               "is_anchor": int(site == 0)} for site in PLACED])
        ops_engine._replace_well_rows(db, "ops_phenotype", ops_engine._ph_transform_columns(
            frame, 0.25, 0.0, (base.SIZE, base.SIZE)), plate, well)
        rows, calls = [], []
        placed = read_table(db, "ops_phenotype")
        cells = _measured(whole[0], well)
        for record in placed[placed["well"] == well].itertuples():
            seed = (record.scale, np.eye(2), np.array([record.offset_y, record.offset_x]))
            from spacr.ops_merge import field_to_well

            mine = cells[cells["site"] == record.site]
            for y, x in field_to_well(mine[["nucleus_centroid_y", "nucleus_centroid_x"]]
                                      .to_numpy(float), seed):
                rows.append({"plate": PLATE, "well": well, "object_id": len(rows) + 1,
                             "centroid_y": y, "centroid_x": x})
                calls.append({"plate": PLATE, "well": well, "object_id": len(rows),
                              "barcode": "x", "mapped_guide": ("AAAA", "CCCC")[len(rows) % 2]})
        for table, frame in (("ops_objects", rows), ("ops_barcodes", calls)):
            ops_engine._replace_well_rows(db, table, pd.DataFrame(frame), plate, well)
        return {"fields": 2, "fields_mapped": 2}

    def stitching(db, plate, well, *rest):
        order.append("stitch")
        ops_engine._replace_well_rows(db, "ops_geometry", pd.DataFrame([{
            "plate": plate, "well": well, "cycle": 1, "site": 0, "y": 850.0, "x": 850.0,
            "tile_height": 400, "tile_width": 400}]), plate, well)
        return {"placed": 1}

    monkeypatch.setattr(ops_engine, "_stitch", stitching)
    monkeypatch.setattr(ops_engine, "_phenotype", placing)
    monkeypatch.setattr(ops_engine, "_ph_flatfield_objects",
                        noted("fit", ops_engine._ph_flatfield_objects))
    monkeypatch.setattr(ops_engine, "_ph_merge", noted("merge", ops_engine._ph_merge))
    pd.DataFrame({"sgRNA": ["AAAATTTT", "CCCCTTTT"], "gene_symbol": ["nontargeting", "GENE1"]}
                 ).to_csv(tmp_path / "design.csv", index=False)
    settings = {"plate": PLATE, "dst_root": str(run), "genotype_source": str(sequencing),
                "phenotype_source": str(tiles), "ops_design": str(tmp_path / "design.csv"),
                "ops_ph_channels": ",".join(CHANNELS), "ops_ph_downsample": 1,
                "ops_ph_cell_model": "cyto3", "ops_ph_texture": False, "n_workers": 1,
                "ops_gpu": False, "ops_flatfield_fields": 40, "ops_align_tile_min_nuclei": 20,
                # The placement above places 2 of the 4 fields, which item 1265 counts.
                "ops_max_failed_field_share": 1.0,
                **ROUTE}
    assert OPS_DEFAULTS["ops_align_model"] == "tile_affine"
    with base._threshold_models() as fed:
        out = ops_engine.run_ops(settings, phases=(
            "stitch", "phenotype", "ph_segment", "ph_measure", "ph_masks", "merge", "aggregate",
            "ph_tables"))
    assert order == ["stitch", "place A1", "stitch", "place A2", "fit", "fit", "merge", "merge"] or \
        order == ["fit", "stitch", "place A1", "stitch", "place A2", "fit", "fit", "merge", "merge"]
    assert _nuclei_calls(fed) == 2 + 2 * len(PLACED)
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    assert {"stitch", "phenotype", "ph_fields", "merge"} <= set(report)
    assert set(out["wells"]) == {"A1", "A2"}
    placed = read_table(str(run / "measurements.db"), "ops_phenotype")
    assert len(placed) == 4 and set(placed["align_model"]) == {"tile_affine"}
    assert (placed["align_tile_groups"] > 0).all() and placed["refined"].eq(1).all()
    from spacr import store

    with store.open(out["ph_tables"]["store"]) as opened:
        cell = opened.query(table="cell", features=["flatfield_map", "cell_area"])
    assert len(cell)
    assert set(cell["flatfield_map"]) == {"final:" + report["flatfield_maps"]["set_md5"]}


def test_the_command_line_and_the_queue_tell_waiting_from_failing(tmp_path, monkeypatch):
    """Exit code 3, and a queue job that is not run rather than failed."""
    assert cli.EXIT_WAITING == 3
    settings = tmp_path / "ops.json"
    settings.write_text(json.dumps({"genotype_source": str(tmp_path), "dst_root": str(tmp_path)}))
    for result, code in (({"status": ops_engine.WAITING_FOR_WELLS}, 3), ({"wells": {}}, 0), (None, 0)):
        monkeypatch.setattr(ops_engine, "run_ops", lambda _settings, result=result: result)
        assert cli.main(["ops", "--settings", str(settings), "--no-preflight"]) == code

    for code, status in ((3, batch.STATUS_NOT_RUN), (1, batch.STATUS_FAILED)):
        queue = batch.Queue(name="q")
        queue.jobs.append(batch.Job(id="one", module="ops", settings={"dst_root": str(tmp_path)}))
        batch.run_queue(queue, runner=lambda *_rest, code=code: code, force=True,
                        log_dir=str(tmp_path / "logs"))
        assert queue.jobs[0].status == status
        assert ("nothing failed" in queue.jobs[0].error) is (code == 3)


def _objects(keep, site, n=5000, size=320):
    """An object table of one channel over a field, where ``keep(cy, cx)`` holds."""
    rng = np.random.default_rng(site)
    cy, cx = rng.uniform(0, size, (2, n))
    here = keep(cy, cx)
    return cy[here], cx[here], np.exp(rng.normal(6, 0.05, here.sum())) + 100.0


@pytest.mark.parametrize("empty,share", [("corner", (0.1, 5.0)), ("a fifth", None)])
def test_an_empty_corner_passes_and_a_field_with_an_empty_fifth_is_refused(
        whole, tiles, tmp_path, monkeypatch, empty, share):
    """The check counts the blocks that keep their own value, and limits how many are replaced."""
    def keep(cy, cx):
        return ~((cy < 64) & (cx < 64)) if empty == "corner" else cx > 64

    def means(task):
        cy, cx, value = _objects(keep, task["site"])
        return {"well": task["well"], "site": task["site"], "unreadable": [], "shape": (320, 320),
                "tables": {channel: pd.DataFrame({
                    "well": task["well"], "site": task["site"],
                    f"{kind}_{channel.lower()}_mean_intensity": value,
                    f"{at}_cy": cy, f"{at}_cx": cx})
                    for channel, (kind, at) in base.TABLE.items()}}

    monkeypatch.setattr(ops_engine, "_ph_object_means", means)
    settings = dict(phases=("ph_segment",), ops_flatfield_final_map="sample",
                    ops_flatfield_min_objects=600, ops_flatfield_sigma_px=24.0)
    run = tmp_path / "run"
    if empty == "corner":
        _run(run, tiles, ["A1"], **settings)
        for record in _info(run / "flatfield")["method"].values():
            assert share[0] < record["replaced_blocks"]["share_pct"] < share[1]
            assert [0, 0] in record["replaced_blocks"]["cells"]
    else:
        with pytest.raises(ValueError, match=r"of the field has too few objects .* limit is 5 %"):
            _run(run, tiles, ["A1"], **settings)
    with pytest.raises(ValueError, match="within reach of the fit, which needs 6"):
        _run(tmp_path / "old", tiles, ["A1"], **{**settings, "ops_flatfield_min_objects": 0})


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
