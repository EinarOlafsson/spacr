"""Item 1201h S1: the order of the phenotype acquisitions is explicit, never read from sorted keys.

The store catalog records the run settings as JSON with sorted keys, so
Funk plate B, whose acquisition folders are named ``DAPI-GFP-A594`` and
``A594-AF750``, came back with ``A594-AF750`` first. ``_ph_acquisitions``
took the key order as the acquisition order, and
``_ph_acquisition_index`` skipped the ``register_on`` file of acquisition
number 0 (``elif number and ...``), so a re-registration from the catalog
settings paired DAPI with AF750.

RATCHET: an ``order`` list states the order and survives any key order;
``run_ops`` writes it into the settings it records; a setting without it
is checked against ``register_on`` and ``ops_ph_secondary_channels`` and
recovered for two acquisitions, refused for more; the ``register_on``
file of the first acquisition is kept as ``A594@0`` when the channel is
not listed for it; ``repair-inf`` hands the measuring commit the setting
in acquisition order.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, store_inf_repair                       # noqa: E402

SHIFT = (3, -2)
PLATE_B = {"DAPI-GFP-A594": "DAPI,GFP,A594", "A594-AF750": "AF750",
           "register_on": "A594"}


def _sorted(value):
    """``value`` after a JSON round trip with sorted keys, as the catalog stores it."""
    return json.loads(json.dumps(value, sort_keys=True))


def _disc_field(seed=0, size=64):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    plane = rng.normal(10, 1, (size, size))
    for cy, cx in ((14, 18), (20, 46), (44, 22), (46, 44), (32, 32)):
        plane[np.hypot(yy - cy, xx - cx) < 5] += 300
    return plane.astype(np.uint16)


def _plate_b(root, sites=(0,)):
    """Plate B folders: DAPI-GFP-A594, and A594-AF750 moved by ``SHIFT``."""
    first, second = root / "DAPI-GFP-A594", root / "A594-AF750"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    for site in sites:
        base = _disc_field(site)
        moved = ops_engine._ph_shift_plane(base, *SHIFT)
        for name in ("DAPI", "GFP", "A594"):
            tifffile.imwrite(first / f"20X_DAPI-GFP-A594_A1_{name}_Site-{site}.tif",
                             base)
        for name in ("A594", "AF750"):
            tifffile.imwrite(second / f"20X_A594-AF750_A1_{name}_Site-{site}.tif",
                             moved)


def test_sorted_catalog_keys_put_plate_b_out_of_order():
    stored = _sorted(PLATE_B)
    assert list(stored)[0] == "A594-AF750"


def test_the_primary_is_recovered_from_register_on(tmp_path):
    _plate_b(tmp_path)
    stored = _sorted(PLATE_B)
    acquisitions = ops_engine._ph_acquisitions({"ops_ph_acquisitions": stored})
    assert acquisitions["folders"] == [("DAPI-GFP-A594", ["DAPI", "GFP", "A594"]),
                                       ("A594-AF750", ["AF750"])]
    index, _ignored = ops_engine._ph_acquisition_index(str(tmp_path), acquisitions)
    files = index["A1"][1][0]
    assert sorted(files) == ["A594", "A594@1", "AF750", "DAPI", "GFP"]
    assert ops_engine._ph_secondary_pair(files, ["AF750"]) == ("A594", "A594@1")
    shift = ops_engine._ph_register_secondary(files, ["AF750"], 48, [])
    assert (shift["dy"], shift["dx"]) == (-SHIFT[0], -SHIFT[1])


def test_the_primary_is_recovered_from_the_secondary_channels():
    stored = _sorted({"DAPI-GFP-A594": "DAPI,GFP,A594", "A594-AF750": "AF750"})
    acquisitions = ops_engine._ph_acquisitions(
        {"ops_ph_acquisitions": stored, "ops_ph_secondary_channels": "AF750"})
    assert [f for f, _c in acquisitions["folders"]] == ["DAPI-GFP-A594", "A594-AF750"]


def test_an_explicit_order_survives_sorted_keys():
    value = ops_engine._ph_acquisitions_setting(
        ops_engine._ph_acquisitions({"ops_ph_acquisitions": PLATE_B}))
    assert value["order"] == ["DAPI-GFP-A594", "A594-AF750"]
    again = ops_engine._ph_acquisitions({"ops_ph_acquisitions": _sorted(value)})
    assert [f for f, _c in again["folders"]] == ["DAPI-GFP-A594", "A594-AF750"]
    assert again["register_on"] == "A594"
    text = json.dumps(_sorted(value))
    assert ops_engine._ph_acquisitions({"ops_ph_acquisitions": text}) == again


def test_the_first_acquisition_keeps_its_register_on_file(tmp_path):
    _plate_b(tmp_path)
    acquisitions = ops_engine._ph_acquisitions({"ops_ph_acquisitions": {
        "order": ["A594-AF750", "DAPI-GFP-A594"], **PLATE_B}})
    assert [f for f, _c in acquisitions["folders"]] == ["A594-AF750", "DAPI-GFP-A594"]
    index, ignored = ops_engine._ph_acquisition_index(str(tmp_path), acquisitions)
    files = index["A1"][1][0]
    assert "A594@0" in files and "/A594-AF750/" in files["A594@0"]
    assert "/DAPI-GFP-A594/" in files["A594"]
    assert ignored["A594-AF750"] == 0
    assert ops_engine._ph_secondary_pair(files, ["AF750"]) == ("A594", "A594@0")


@pytest.mark.parametrize("value, extra, message", [
    ({"order": ["a"], "a": "DAPI", "b": "AF750"}, {},
     "must name each acquisition folder once"),
    ({"order": ["a", "a", "b"], "a": "DAPI", "b": "AF750"}, {},
     "must name each acquisition folder once"),
    ({"a": "AF750", "b": "GFP", "c": "DAPI,A594", "register_on": "A594"}, {},
     "the order of the other 2 acquisitions cannot be recovered"),
    ({"a": "DAPI,A594", "b": "GFP"}, {"ops_ph_secondary_channels": "A594"},
     None),
    ({"a": "DAPI,A594", "b": "AF750", "register_on": "A594"},
     {"ops_ph_secondary_channels": "A594"}, "names two primary acquisitions"),
])
def test_an_order_is_recovered_only_when_the_setting_fixes_it(value, extra, message):
    settings = {"ops_ph_acquisitions": value, **extra}
    if message is None:
        assert [f for f, _c in ops_engine._ph_acquisitions(settings)["folders"]] == [
            "b", "a"]
        return
    with pytest.raises(ValueError, match=message):
        ops_engine._ph_acquisitions(settings)


def test_old_settings_in_order_still_read():
    acquisitions = ops_engine._ph_acquisitions({"ops_ph_acquisitions": {
        "phenotype": "DAPI,GFP,A594", "phenotype_af750": "AF750",
        "phenotype_regfp": "TOM20", "register_on": "A594"}})
    assert [f for f, _c in acquisitions["folders"]] == [
        "phenotype", "phenotype_af750", "phenotype_regfp"]


def test_run_ops_records_the_explicit_order(tmp_path, monkeypatch):
    _plate_b(tmp_path)
    seen = {}

    def secondary(db, plate, well, files, settings):
        seen["settings"] = dict(settings)
        seen["files"] = sorted(files[1][0])
        return {"registered": 0}

    monkeypatch.setattr(ops_engine, "_ph_secondary_shifts", secondary)
    monkeypatch.setattr(ops_engine, "_ph_fields", lambda *a, **k: {"fields": 0})
    run = tmp_path / "run"
    run.mkdir()
    from tests.test_ops_phenotype_run_v2 import _placed

    _placed(str(run / "measurements.db"))
    out = ops_engine.run_ops({"ops_flatfield_build": "phases",
        "plate": "P_1", "dst_root": str(run), "phenotype_source": str(tmp_path),
        "ops_ph_acquisitions": _sorted(PLATE_B),
        "ops_ph_secondary_registration": "phase_correlation",
        "ops_ph_register_files": "none"},
        phases=("ph_segment",))
    recorded = seen["settings"]["ops_ph_acquisitions"]
    assert recorded["order"] == ["DAPI-GFP-A594", "A594-AF750"]
    assert seen["settings"]["ops_ph_secondary_channels"] == "AF750"
    assert seen["files"] == ["A594", "A594@1", "AF750", "DAPI", "GFP"]
    assert [f for f, _c in out["ph_acquisitions"]["folders"]] == [
        "DAPI-GFP-A594", "A594-AF750"]


def test_repair_inf_gives_the_commit_the_setting_in_order():
    settings = {"ops_ph_acquisitions": _sorted(PLATE_B), "plate": "P"}
    ordered = store_inf_repair._acquisitions_in_order(settings)
    assert list(ordered["ops_ph_acquisitions"]) == [
        "DAPI-GFP-A594", "A594-AF750", "register_on"]
    assert "order" not in ordered["ops_ph_acquisitions"]
    assert store_inf_repair._acquisitions_in_order({"plate": "P"}) == {"plate": "P"}
    from spacr.store import StoreError

    with pytest.raises(StoreError, match="cannot be recovered"):
        store_inf_repair._acquisitions_in_order({"ops_ph_acquisitions": {
            "a": "AF750", "b": "GFP", "c": "DAPI,A594", "register_on": "A594"}})
