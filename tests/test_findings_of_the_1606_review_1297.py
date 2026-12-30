"""Item 1297: the findings 3 to 9 of the independent review of 1.6.0.6, one part per finding."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

import pandas as pd

from spacr import ops_engine
from spacr.ops_store import read_table, write_table
from tests import test_seam_relink_1139c as relink
from tests import test_seam_rescue_1139b as seam
from tests import test_run_builds_its_flat_maps_1216 as maps

TWO = {"ops_ph_acquisitions": {"first": "DAPI,GFP,A594", "second": "AF750", "register_on": "A594"}}


# Finding 9: a flat-field sample of a plate with two acquisitions goes on after a stop.

class _Stopped(BaseException):
    """Stands for a killed run: no handler of the engine catches it."""


def _sample_rows(run):
    """The ``ops_phenotype`` and registration rows of the sample of ``run``."""
    from spacr.ports import run_db_path

    store = run_db_path(str(run / "flatfield" / "build"))
    return [read_table(store, name).sort_values(["well", "site"]).reset_index(drop=True)
            for name in ("ops_phenotype", "ops_phenotype_registration")]


@pytest.fixture(scope="module")
def two_acquisitions(tmp_path_factory):
    """The tiles of two wells of six fields in two acquisitions, and an undisturbed run of them."""
    root = tmp_path_factory.mktemp("two")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(maps, "WELLS", ("A1", "A2"))
        patch.setattr(maps, "SITES", 6)
        tiles = maps._write_two_acquisitions(root / "tiles")
        maps._run(root / "whole", tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    return tiles, root / "whole"


@pytest.mark.parametrize("name, call", [("_ph_fields", 1), ("_ph_digest_check", 2),
                                        ("_ph_segment_sample", 2)])
def test_a_stopped_sample_of_two_acquisitions_goes_on(two_acquisitions, tmp_path, monkeypatch,
                                                      name, call):
    """Stopped after its registration, before a well is recorded and in the second well."""
    tiles, whole = two_acquisitions
    kept, calls = getattr(ops_engine, name), []

    def stopping(*rest, **named):
        calls.append(1)
        if len(calls) == call:
            raise _Stopped
        return kept(*rest, **named)

    run = tmp_path / "run"
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, name, stopping)
        with pytest.raises(_Stopped):
            maps._run(run, tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    maps._run(run, tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    for expected, found in zip(_sample_rows(whole), _sample_rows(run)):
        pd.testing.assert_frame_equal(found[expected.columns], expected)
    for channel, plane in maps._maps(whole / "flatfield")[0].items():
        assert maps._maps(run / "flatfield")[0][channel].tobytes() == plane.tobytes(), channel
    pd.testing.assert_frame_equal(maps._measured(run, "A2"), maps._measured(whole, "A2"))


# Finding 3: the channels of the later acquisition are known without a tile of the run.

def test_the_ownership_alone_reads_a_shared_channel_unmoved(tmp_path, monkeypatch):
    """Stacks DAPI-GFP-A594 and A594-AF750: A594 is measured in the first and gets no shift.

    ``ops_ph_secondary_channels`` is empty and no phase of the call reads tiles.
    """
    db = str(tmp_path / "measurements.db")
    maps._place(db, ["A1"])
    write_table(db, "ops_phenotype_registration", pd.DataFrame([{
        "plate": maps.PLATE, "well": "A1", "site": site, "token": "A594-AF750", "dy": 4.0,
        "dx": -6.0, "m11": 1.0, "m12": 0.0, "m21": 0.0, "m22": 1.0, "route": "direct",
        "method": "pc", "fallback": 0} for site in maps.PLACED]))
    asked = []

    def ownership(db, plate, well, settings, destination, **_named):
        """What the rescue of the phase reads its target fields with."""
        files = {site: {"DAPI-GFP-A594": "a.tif", "A594-AF750": "b.tif"} for site in maps.PLACED}
        asked.append(ops_engine._ph_rescue_reads(settings, destination, plate, well, files))
        return {}

    monkeypatch.setattr(ops_engine, "_ph_cross_field_ownership", ownership)
    ops_engine.run_ops({"plate": maps.PLATE, "dst_root": str(tmp_path), "ops_gpu": False,
                        "ops_ph_channels": ",".join(maps.CHANNELS), **TWO}, wells=["A1"],
                       phases=("ph_ownership",))
    for read in asked[0].values():
        assert set(ops_engine._ph_channel_map(read)) == {"AF750"}
    assert sorted(asked[0]) == list(maps.PLACED)


# Finding 4: a field that is segmented again passes through ph_masks again.

def test_a_field_segmented_again_gets_a_new_mask_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "WELLS", ("A1",))
    tiles = maps._write_plate(tmp_path / "tiles", sites=2, wells=("A1",))
    run, plain = tmp_path / "run", {"ops_flatfield": "none", "ops_ph_segment_flatfield": False}

    def labels():
        """``{site: labels}`` of the masks and of the mask pass."""
        passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(run), "A1"))
        paths = ops_engine._ph_mask_paths(str(run), maps.PLATE, "A1", {"plate": maps.PLATE})
        return [{site: set(np.unique(ops_engine._ph_read_masks(path)["cells"]).tolist()) - {0}
                 for site, path in paths.items()},
                {site: set(passed.loc[passed["site"] == site, "label"]) for site in paths}]

    maps._run(run, tiles, ["A1"], ("ph_segment", "ph_masks"), **plain)
    masks, passed = labels()
    assert masks == passed
    stored, kept = ops_engine._ph_mask_paths, maps._Model.eval

    def fewer(self, image, *rest, **named):
        """The same objects without those of the upper half."""
        found = kept(self, image, *rest, **named)
        found[0][:maps.SIZE // 2] = 0
        return found

    untouched = ops_engine._well_dir(str(run), "A1") + "/phenotype_maskpass/site-1.parquet"
    before = maps.os.stat(untouched).st_mtime_ns
    with monkeypatch.context() as patch:
        patch.setattr(maps._Model, "eval", fewer)
        patch.setattr(ops_engine, "_ph_mask_paths", lambda *rest, **named: {
            site: path for site, path in stored(*rest, **named).items() if int(site) != 0})
        maps._run(run, tiles, ["A1"], ("ph_segment",), **plain)
    maps._run(run, tiles, ["A1"], ("ph_masks",), **plain)
    again, passed = labels()
    assert len(again[0]) < len(masks[0]) and again[1] == masks[1]
    assert again == passed
    assert maps.os.stat(untouched).st_mtime_ns == before, "the other field is not passed again"


# Finding 6: two merged copies of the same two cells own nothing.

def _copies(*rows):
    """An owner table of ``(component, site, label, distance, owner site, owner label)``."""
    frame = pd.DataFrame(rows, columns=["component", "site", "label", "centre_distance_px",
                                        "owner_field", "owner_label"])
    frame = frame.astype({"owner_field": float, "owner_label": float})
    return frame.assign(whole=True, owner_status="owned", owner_fallback=False, area=100.0,
                        n_copies=frame.groupby("component")["site"].transform("size"))


def test_two_linked_merged_copies_own_nothing():
    """Cells 0/1 and 0/2; fields 1 and 2 each hold both of them as one cell, linked to each other."""
    cells = _copies((0, 0, 1, 9.0, 0, 1), (1, 0, 2, 9.0, 0, 2), (2, 1, 1, 5.0, 1, 1), (2, 2, 1, 6.0, 1, 1))
    cells, counts = ops_engine._ph_split_merged(cells, [(0, 1, 1), (1, 2, 1)])
    owners = cells[cells["is_owner"]]
    assert owners[["site", "label"]].values.tolist() == [[0, 1], [0, 2]]
    assert set(owners["owner_status"]) == {"split_in_source"}
    merged = cells[cells["site"] > 0]
    assert set(merged["owner_status"]) == {"merged"} and merged["owner_field"].isna().all()
    assert merged["component"].nunique() == 2 and set(merged["n_copies"]) == {1}
    assert counts == {"split_in_source": 2, "merged_excluded": 2, "merged_kept": 0}


FIELDS = {**relink.ORIGINS, 2: (60.0, 105.0)}


def _seam_run(root, monkeypatch, objects, cut):
    """The well of ``objects`` in three fields after its ownership; the copy ``cut`` touches its edge."""
    root.mkdir()
    real, stop = ops_engine._ph_cross_field_ownership, RuntimeError("stored")

    def stored(*_args):
        """The well is stored; its ownership runs below."""
        raise stop

    with monkeypatch.context() as patch:
        patch.setattr(relink, "ORIGINS", FIELDS)
        patch.setattr(ops_engine, "_ph_cross_field_ownership", stored)
        with pytest.raises(RuntimeError, match="stored"):
            relink._run(root, relink.NORMAL + objects)
    path = ops_engine._ph_maskpass_path(str(root), "A1")
    passed = pd.read_parquet(path)
    passed.loc[(passed["site"] == cut[0]) & (passed["label"] == cut[1]), "touches_field_edge"] = True
    passed.to_parquet(path)
    seam._images(monkeypatch, FIELDS)
    report = real(str(root / "measurements.db"), relink.PLATE, "A1",
                  seam._settings(ops_ph_measure_workers=1), str(root))
    return report, pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))


FIRST, SECOND = (100.0, 163.0), (125.0, 165.0)
BLOB = [(*FIRST, 10), (*SECOND, 10), (112.5, 164.0, 8)]


def _ends_owned_once(table):
    """The two cells of field 0 are owned once each, in their nearest field, and nothing else there is."""
    ours = table[(table["site"] == 0) & table["label"].isin((3, 4))].sort_values("label")
    assert ours["owner_status"].tolist() == ["rescued", "rescued"]
    assert ours["owner_field"].astype(int).tolist() == [1, 2]
    owners = table[table["is_owner"].astype(bool)]
    return owners[~owners["component"].isin(ours["component"]) & owners["well_y"].between(60, 150)]


def test_the_plan_of_a_merged_copy_is_withdrawn(tmp_path, monkeypatch):
    """The merged copies are linked, and one of them was to be moved into the field of the other."""
    blob = [relink._obj((site,), BLOB, [(112.5, 164.0, 4)], shift={site: (-40.0, 0.0)}) for site in (1, 2)]
    _report, table = _seam_run(tmp_path / "run", monkeypatch, [
        relink._obj((0,), [(*FIRST, 10)], [(*FIRST, 4)]),
        relink._obj((0,), [(*SECOND, 10)], [(*SECOND, 4)]), *blob], cut=(1, 3))
    assert _ends_owned_once(table).empty
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path / "run"), "A1"))
    moved = rescued[["rescue_source_field", "rescue_source_label"]].astype(int).values.tolist()
    assert sorted(m for m in moved if m[1] > 2) == [[0, 3], [0, 4]]


def test_a_merged_copy_that_keeps_owning_is_not_moved(tmp_path, monkeypatch):
    """The only merged copy lies in field 1 and field 2 is its nearest; it stays, and says why."""
    _report, table = _seam_run(tmp_path / "run", monkeypatch, [
        relink._obj((0,), [(*FIRST, 10)], [(*FIRST, 4)]),
        relink._obj((0,), [(*SECOND, 10)], [(*SECOND, 4)]),
        relink._obj((1,), BLOB, [(112.5, 164.0, 4)], shift={1: (40.0, 0.0)}),
        relink._obj((2,), [(235.0, 250.0, 12)], [(235.0, 250.0, 5)])], cut=(9, 9))
    blob, = table[(table["site"] == 1) & (table["label"] == 3)].to_dict("records")
    assert (blob["owner_status"], blob["owner_field"], blob["rescue_failed"]) == ("merged", 1, "merged")
    assert blob["is_owner"] and blob["nearest_field"] == 2 and blob["n_copies"] == 1


# Finding 7: a well that needs no rescue any more loses the labels of the earlier one.

def test_labels_of_an_earlier_rescue_are_removed(tmp_path, monkeypatch):
    from spacr.image_store import _stack_writer, _write_stack_field, field_key
    from spacr.ops_field_store import plate_store_path

    writer = _stack_writer(str(tmp_path), seam.PLATE)
    for site in (0, 1):
        _write_stack_field(writer, ops_engine._ph_field_name(seam.PLATE, "A1", site), np.full(
            (seam.SIDE, seam.SIDE, 2), site + 1, np.uint16), ["DAPI", "GFP"])
    seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False, monkeypatch=monkeypatch)
    labels = maps.os.path.join(plate_store_path(str(tmp_path)), field_key("A1", 1), "labels")
    assert "cell_rescued" in maps.os.listdir(labels)
    cells = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path), "A1"))
    cells = cells[~cells["owner_status"].eq("rescued") | cells["site"].eq(0)].copy()
    cells["owner_status"] = "owned"
    call = dict(cells=cells, destination=str(tmp_path), plate=seam.PLATE, well="A1", settings={},
                transforms={}, radius=10)
    ops_engine._ph_rescue_nearest(**call, dry_run=True)
    assert "cell_rescued" in maps.os.listdir(labels)
    ops_engine._ph_rescue_nearest(**call)
    assert not maps.os.path.isfile(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert not [name for name in maps.os.listdir(labels) if name.endswith("_rescued")]


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
