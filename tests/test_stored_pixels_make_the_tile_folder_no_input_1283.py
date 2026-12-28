"""Item 1283: once the pixels are in the project, the state of the tile folder changes no shift.

The folder of a finished run is complete, missing, empty, full of links to
deleted files, or holds some files of a field and not others. The seam rescue
and ``repair-inf`` apply the recorded shifts in all of these.
"""
from __future__ import annotations

import types

import pytest

from spacr import ops_engine, store_inf_repair

TOKENS = ("DAPI-GFP", "A594", "AF750")
STATES = {"complete": TOKENS, "missing": (), "one-gone": ("DAPI-GFP", "AF750"),
          "reference-gone": ("A594", "AF750"), "reference-only": ("DAPI-GFP",)}


@pytest.mark.parametrize("state", STATES)
def test_the_seam_rescue_applies_every_recorded_shift(tmp_path, monkeypatch, state):
    moves = {token: ops_engine._ph_transform_record(dy, 0.0, channels=[token], stamp="table")
             for token, dy in (("A594", 2.5), ("AF750", -3.25))}
    monkeypatch.setattr(ops_engine, "_ph_field_transforms", lambda *_a: {7: moves})
    files = {7: {token: f"/tiles/{token}.tif" for token in STATES[state]}} if STATES[state] else {}
    reads = ops_engine._ph_rescue_reads({}, str(tmp_path), "P1", "A1", files)
    assert {channel: move["dy"] for channel, move in ops_engine._ph_channel_map(reads[7]).items()
            } == {"A594": 2.5, "AF750": -3.25}


def _engine(stored):
    """An engine of an earlier commit: masks of every field, pixels of ``stored`` in the project."""
    return types.SimpleNamespace(
        _ph_mask_paths=lambda run, plate, well, settings: {s: f"{run}/{s}" for s in (1, 2, 3)},
        _ph_store_source=lambda store, plate, well, site, path: (
            {"store_field": {"store": store, "name": str(site)}} if site in stored else {}))


@pytest.mark.parametrize("stored, kept", [((1, 2, 3), []), ((1, 3), [2]), ((), [1, 2, 3])])
def test_repair_inf_gives_an_earlier_commit_no_tile_of_a_stored_field(stored, kept):
    files = {site: {"A594": f"/tiles/{site}.tif"} for site in (1, 2, 3)}
    found = store_inf_repair._files_not_stored(
        _engine(stored), {}, "/run", "P1", "A1", "/run/fov.ome.zarr",
        {"_ph_store_source", "_ph_mask_paths"}, files)
    assert found == {site: files[site] for site in kept}


def test_a_commit_that_reads_tiles_only_keeps_them_all():
    files = {1: {"A594": "/tiles/1.tif"}}
    assert store_inf_repair._files_not_stored(
        _engine((1,)), {}, "/run", "P1", "A1", "/run/fov.ome.zarr", set(), files) == files
