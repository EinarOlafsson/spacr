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


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
