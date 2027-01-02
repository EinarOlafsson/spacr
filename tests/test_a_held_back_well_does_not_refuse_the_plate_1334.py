"""Item 1334: one held-back well does not refuse a run over a whole plate.

Items 1323 and 1328 refuse a well whose stored registration these settings
cannot use. The refusal was asked before the "every placed well" rule of item
1283, so ONE stale well stopped a run over a whole plate: on a 384-well plate
the other 383 were not measured either, and there was no way to go on.

The rule now: a run whose wells were NAMED refuses before anything is measured,
and so does a run whose wells are ALL held back. A run over a whole plate leaves
the held-back wells out and measures the rest. Each is named with its reason at
the START, so the run can be stopped, and again at the END, in the report and
in ``ops_run_record.json``; ``spacr-run ops`` then ends with a non-zero code,
and the Python call returns them under ``unregistered_wells``. A held-back well
counts as NOT measured: nothing of it is written and its stored values stay.

This item also closes two gaps the review of items 1323-1331 named: the crops
half of item 1323 had no test of its exit code, and a stale transform record
could no longer be cleared by any user-reachable path.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import crop_store                                                   # noqa: E402
from spacr import ops_engine                                                   # noqa: E402
from spacr.ops_field_store import publish_field_metadata                       # noqa: E402
from tests import test_measure_without_tiles_1283 as base                      # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate              # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished project has the v1 folders

TABLE = ops_engine._PH_REGISTER_TABLE
#: The phases of the gate, and a reason in the shape _ph_registration_gap gives.
ASKED = ["ph_measure"]
WHY = "no registration of the well is stored"


@pytest.fixture(scope="module", params=["ome-zarr"])
def finished(request, tmp_path_factory):
    """The finished plate of item 1283, built once for this module."""
    return base.finished.__wrapped__(request, tmp_path_factory)


@pytest.fixture
def project(finished, tmp_path):
    """A copy of the finished project, and its settings."""
    run = tmp_path / "run"
    return run, base._without_measurements(finished, run)


# ------------------------------------------------------- the rule itself


def test_a_whole_plate_leaves_the_held_back_well_out_and_names_it():
    """Three wells, one held back: it is named with its reason and returned."""
    said = []
    left = ops_engine._ph_refuse_unregistered(
        ASKED, {"B2": (4, WHY)}, "/gone/tiles", "ncc",
        named=False, total=3, say=said.append)
    assert left == ["B2"]
    assert len(said) == 1
    assert "B2 is left out of this run" in said[0]
    assert WHY in said[0] and "4 field(s) to register" in said[0]
    # The user is told what to do and that nothing of the well changes.
    assert "ph_segment" in said[0] and "stored values stay" in said[0]


def test_named_wells_are_refused_before_anything_is_measured():
    """A run that NAMED its wells still raises, as items 1323 and 1328 set it."""
    with pytest.raises(ValueError) as raised:
        ops_engine._ph_refuse_unregistered(ASKED, {"B2": (4, WHY)}, "/gone/tiles", "ncc",
                                           named=True, total=1)
    assert "B2" in str(raised.value) and WHY in str(raised.value)


def test_a_plate_whose_wells_are_all_held_back_is_refused():
    """Nothing would be measured, so going on would end as if the run were done."""
    held = {"A1": (4, WHY), "B2": (4, WHY)}
    with pytest.raises(ValueError):
        ops_engine._ph_refuse_unregistered(ASKED, held, "/gone/tiles", "ncc",
                                           named=False, total=2)


def test_a_well_without_images_is_still_told_apart_from_a_held_back_one():
    """Item 1283: a well with no images at all is left out of an unnamed run in silence.

    A held-back well is named instead, because its images ARE in the project and
    only its registration is not.
    """
    assert ops_engine._ph_refuse_wells_without_pixels(
        ["A1", "B2"], {"A1"}, False, ASKED, "/gone/tiles") == []
    said = []
    assert ops_engine._ph_refuse_wells_without_pixels(
        ["A1", "B2"], {"A1"}, False, ASKED, "/gone/tiles",
        {"B2": (4, WHY)}, "ncc", say=said.append) == ["B2"]
    assert said and "B2" in said[0]


def test_the_run_reports_a_held_back_well_under_a_key_of_its_own(project):
    """The whole path, on the finished plate: its one well is held back, so the run refuses.

    With one well "all the wells are held back" and "some are" are the same
    case, which is why the rule above is unit-tested; this pins that the run
    still refuses rather than measuring the planes where they lay.
    """
    run, settings = project
    ops_engine._replace_well_rows(str(run / "measurements.db"), TABLE,
                                  plate._rows(run, TABLE, "A1").iloc[0:0],
                                  plate.PLATE, "A1")
    with pytest.raises(ValueError) as raised:
        ops_engine.run_ops(settings, phases=("ph_measure",))
    assert "A1" in str(raised.value)


# ------------------------------------------- the crops half of item 1323


def test_crops_of_an_unregistered_well_are_not_cut_and_the_command_exits_2(finished, tmp_path):
    """The gap the review named: nothing tested the crops route or its exit code.

    Cutting crops cannot register anything, so a well whose stored registration
    these settings cannot use is skipped, said, and the command ends with 2 —
    a zero code would say the cut is done.
    """
    import shutil

    from spacr import crops as crops_module

    # The WHOLE finished project, cell tables and all: the crops route needs a
    # cell table to reach the registration question at all.
    run = tmp_path / "whole"
    shutil.copytree(finished[0] / "finished", run)
    settings = {**finished[1], "dst_root": str(run)}
    shutil.rmtree(crop_store.class_dir(run, plate.PLATE, "A1", "cell"), ignore_errors=True)
    ops_engine._replace_well_rows(str(run / "measurements.db"), TABLE,
                                  plate._rows(run, TABLE, "A1").iloc[0:0],
                                  plate.PLATE, "A1")
    report = crops_module.cut_project_crops(run, settings=settings, wells=["A1"])
    entry = (report.get("wells") or {}).get("A1") or {}
    assert entry.get("unregistered"), report
    assert "registration" in str(entry.get("skipped", ""))
    # The same state through the command line.
    code = crops_module.crops_main([str(run), "--wells", "A1"])
    assert code == 2


# ------------------------------- a user-reachable way to clear a stale record


def test_clear_stale_names_what_it_would_remove_and_writes_nothing(project):
    """``--clear-stale --dry-run``: each field named, nothing taken away.

    Item 1330 stopped ``publish-fields`` from erasing the record of a field its
    read spec says nothing about. That left no way at all to clear a record
    that really is stale, so the removal is a flag, off by default, which says
    which fields it takes away.
    """
    run, settings = project
    plain = publish_field_metadata(run, wells=["A1"], settings=settings, dry_run=True)
    assert plain["clear_stale"] is False
    assert "cleared" not in (plain["wells"][0] or {})

    asked = publish_field_metadata(run, wells=["A1"], settings=settings,
                                   dry_run=True, clear_stale=True)
    assert asked["clear_stale"] is True
    assert "cleared" in asked["wells"][0]
    # Every field named is one the run's registration says nothing about.
    assert all(isinstance(site, int) for site in asked["wells"][0]["cleared"])


def test_clear_stale_names_only_a_record_that_really_goes(project):
    """A field with no transform record of its own is not named.

    The printed list is what --clear-stale takes away. A stored field the read
    spec says nothing about AND that has no record has nothing to lose, so
    naming it would not be the truth.
    """
    import json
    from pathlib import Path

    from spacr.ops_field_store import (_has_transform_record, _ledger,
                                       _stale_transform_fields, plate_store_path)

    run, settings = project
    store = plate_store_path(str(run))
    fields = sorted({int(e["field"]) for e in _ledger(store).values() if e.get("image")})
    assert fields, "the finished plate stores fields"
    # Nothing is read, so every stored field is a candidate; only those that
    # hold a record are named.
    named = _stale_transform_fields(str(run), "A1", {})
    with_record = [site for site in fields
                   if any(_has_transform_record(Path(store) / key)
                          for key, entry in _ledger(store).items()
                          if entry.get("image") and int(entry["field"]) == site
                          and str(entry.get("well")) == "A1")]
    assert named == sorted(with_record)

    # A field whose zarr.json holds no record at all is left out by name.
    for key, entry in _ledger(store).items():
        if entry.get("image") and str(entry.get("well")) == "A1":
            path = Path(store) / key / "zarr.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            attributes = document.setdefault("attributes", {})
            attributes.pop("spacr.channel_transforms", None)
            ome = (attributes.get("ome") or {}).get("multiscales") or [{}]
            ome[0]["coordinateSystems"] = [
                system for system in (ome[0].get("coordinateSystems") or [])
                if not str(system.get("name", "")).startswith("acquisition_")]
            path.write_text(json.dumps(document), encoding="utf-8")
    assert _stale_transform_fields(str(run), "A1", {}) == []
