"""Item 1330: publish-fields does not erase a record it cannot reproduce.

``spacr store publish-fields`` reads no planes, but it derives what it WRITES
from the same reader, ``_ph_field_reads``. ``_record_channel_transforms``
leaves identity transforms out and REMOVES an earlier record for an empty
mapping, so publishing a well whose ``ops_phenotype_registration`` rows are
absent or short erased the recorded ``spacr.channel_transforms`` and the NGFF
coordinate systems of its fields, and the run reported it as written. Only
``--dry-run`` previewed it.

Two guards, tested here: the well is refused, and a field the read spec says
nothing about is left alone rather than cleared.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from spacr.ops_field_store import (_publish_registration_gap,                  # noqa: E402
                                   _store_channel_transforms,
                                   publish_field_metadata)
from tests import test_measure_without_tiles_1283 as base                      # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate              # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished project has the v1 folders

TABLE = ops_engine._PH_REGISTER_TABLE


@pytest.fixture(scope="module", params=["ome-zarr"])
def finished(request, tmp_path_factory):
    """The finished plate of item 1283, built once for this module."""
    return base.finished.__wrapped__(request, tmp_path_factory)


@pytest.fixture
def project(finished, tmp_path):
    """A copy of the finished project, and its settings."""
    run = tmp_path / "run"
    return run, base._without_measurements(finished, run)


def _rows(run):
    """The well's stored registration rows."""
    return plate._rows(run, TABLE, "A1")


def _store(run, frame):
    """Put ``frame`` in place of the well's stored registration rows."""
    ops_engine._replace_well_rows(str(run / "measurements.db"), TABLE, frame,
                                  plate.PLATE, "A1")


def _gap(run, settings):
    """Ask the publish gate about the well."""
    return _publish_registration_gap(str(run / "measurements.db"), plate.PLATE, "A1", settings)


def test_a_registered_well_may_be_published(project):
    """The project as it was measured."""
    run, settings = project
    assert _gap(run, settings) == ""


def test_a_well_with_no_rows_is_refused(project):
    """The fault: publishing would have removed the record of every field."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    why = _gap(run, settings)
    assert "no registration of the well is stored" in why
    assert "would be published as identity and the record that is there would be removed" in why
    assert "run ph_segment for the well" in why


def test_a_well_registered_in_part_is_refused(project):
    """Rows for three of five fields: the other two would be cleared."""
    run, settings = project
    rows = _rows(run)
    sites = sorted({int(site) for site in rows["site"]})
    _store(run, rows[rows["site"].astype(int).isin(sites[:3])].reset_index(drop=True))
    assert "no stored registration of every file" in _gap(run, settings)


def test_a_rule_that_only_differs_is_published(project):
    """The same hold-versus-say split as item 1323: those transforms are real."""
    run, settings = project
    rows = _rows(run).copy()
    rows["rule"] = "ncc>=0.99"
    _store(run, rows)
    assert _gap(run, settings) == ""


def test_a_shift_rule_is_not_asked_for_rows_it_never_writes(project):
    """Under shift_* the whole-pixel columns are published, as before."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    for rule in ("shift_ncc", "shift_running_median", "none"):
        assert _gap(run, {**settings, "ops_ph_register_files": rule}) == ""


def test_the_run_refuses_the_well_and_publishes_nothing_of_it(project):
    """End to end: the well is listed as refused and nothing is written."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    out = publish_field_metadata(str(run), wells=["A1"], settings=settings,
                                 db=str(run / "measurements.db"))
    assert out["refused"] == ["A1"]
    entry = out["wells"][0]
    assert "no registration of the well is stored" in entry["refused"]
    assert "channels" not in entry and "rescued" not in entry


def test_a_registered_well_still_publishes(project):
    """The guard does not stop the ordinary case."""
    run, settings = project
    out = publish_field_metadata(str(run), wells=["A1"], settings=settings,
                                 db=str(run / "measurements.db"), dry_run=True)
    assert out["refused"] == []
    assert out["wells"][0]["channels"]["fields"] == 5


def test_a_field_the_read_spec_says_nothing_about_is_left_alone(project):
    """The second guard, which holds for every caller.

    An empty mapping removes an earlier record, so a field absent from the
    read spec is counted and not touched. Asking for it to be cleared is still
    possible, and is then the caller's own decision.
    """
    run, settings = project
    reads = ops_engine._ph_field_reads(str(run / "measurements.db"), plate.PLATE, "A1", settings)
    assert len(reads) == 5
    short = {site: spec for site, spec in reads.items() if int(site) != 2}
    out = _store_channel_transforms(str(run), plate.PLATE, "A1", short, dry_run=True)
    assert out["fields"] == 5 and out["skipped"] == 1
    cleared = _store_channel_transforms(str(run), plate.PLATE, "A1", short, dry_run=True,
                                        clear_missing=True)
    assert cleared["skipped"] == 0 and cleared["fields"] == 5
