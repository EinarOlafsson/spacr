"""Item 1323: ph_measure does not measure stored planes that were never registered.

The planes in ``fov.ome.zarr`` are stored unregistered; the shift of each file
is applied when they are read, from the well's ``ops_phenotype_registration``
rows. A well served from the project therefore needs those rows, and until this
item :func:`spacr.ops_engine._ph_project_fields` read them only to find the
fields the registration had excluded. With images and masks stored and no
registration, ``ph_measure`` alone measured the planes where they lay.

The plate is the one of item 1283: two phenotype acquisitions with the second
moved by a fraction of a pixel, registration on (``register_on`` A594), five
fields, and the tiles deleted after the first run. Each test damages the stored
registration of that finished project and asks what ``ph_measure`` does. The
answer has to be registered or refused, never measured.
"""
from __future__ import annotations

import os
import shutil

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from tests import test_measure_without_tiles_1283 as base                      # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate              # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished project has the v1 folders

TABLE = ops_engine._PH_REGISTER_TABLE


@pytest.fixture(scope="module", params=["ome-zarr"])
def finished(request, tmp_path_factory):
    """The finished plate of item 1283, built once for this module.

    Its own fixture is parametrised over the image format; the npz variant is
    the older mask layout and item 1283 covers it. Nothing here depends on the
    format, so this file builds the plate once.
    """
    return base.finished.__wrapped__(request, tmp_path_factory)


def _rows(run):
    """The well's stored registration rows."""
    return plate._rows(run, TABLE, "A1")


def _store(run, frame):
    """Put ``frame`` in place of the well's stored registration rows."""
    ops_engine._replace_well_rows(str(run / "measurements.db"), TABLE, frame,
                                  plate.PLATE, "A1")


def _measure(settings, **rest):
    """``ph_measure`` of the one well."""
    return ops_engine.run_ops(settings, wells=["A1"], phases=("ph_measure",), **rest)


def _measured(out):
    """How many fields the run measured."""
    return out["wells"]["A1"]["ph_fields"]["ph_measure"]["measured"]


def test_a_well_whose_registration_is_not_stored_is_refused(finished, tmp_path):
    """No rows at all: the fault of the item, on the project that showed it.

    On 1.6.0.7 this measures five fields from planes that were never aligned.
    """
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    rows = _rows(run)
    assert len(rows) > 0
    _store(run, rows.iloc[0:0])
    assert ops_engine._ph_registration_rows(str(run / "measurements.db"),
                                            plate.PLATE, "A1") is None
    with pytest.raises(ValueError) as refused:
        _measure(settings)
    assert "5 field(s) to register" in str(refused.value)
    assert "no registration of the well is stored" in str(refused.value)
    assert "ops_ph_register_files" in str(refused.value)


def test_a_well_with_no_rows_and_no_digest_is_refused_and_not_measured(finished, tmp_path):
    """The silent case, and the one that matters.

    The guard that keeps masks and transforms in step (``_ph_digest_check``,
    item 1212) measures a field whose masks have no recorded digest - masks
    segmented before that item, or a record since lost - and only says so in the
    log. A well in that state with no registration rows is exactly the fault of
    this item with nothing else to catch it: on 1.6.0.7 it MEASURES five fields
    from planes that were never aligned, and says nothing about it.
    """
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    _store(run, _rows(run).iloc[0:0])
    records = sorted(run.rglob(ops_engine._PH_DIGEST_FILE))
    assert records, "the project records the digest of the transforms its masks were segmented with"
    for record in records:
        os.remove(record)
    with pytest.raises(ValueError) as refused:
        _measure(settings)
    assert "5 field(s) to register" in str(refused.value)
    assert "no registration of the well is stored" in str(refused.value)


def test_a_well_registered_in_part_is_refused_for_the_fields_that_are_short(finished, tmp_path):
    """Rows for some fields only. A well is whole or it is not served."""
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    rows = _rows(run)
    sites = sorted({int(site) for site in rows["site"]})
    assert len(sites) == 5
    _store(run, rows[rows["site"].astype(int).isin(sites[:3])].reset_index(drop=True))
    with pytest.raises(ValueError) as refused:
        _measure(settings)
    assert "2 field(s) to register" in str(refused.value)
    assert "no stored registration" in str(refused.value)


def test_rows_of_another_rule_are_said_and_still_applied(finished, tmp_path, capsys):
    """A rule that differs changes what was accepted, not what is applied.

    The stored transforms are a real registration whichever threshold accepted
    them, so the well is measured and the difference is said. Holding it back
    would refuse a finished project whose tiles are gone, which is the case item
    1283 exists to measure. Only a registration that is ABSENT, INCOMPLETE or of
    another linear kind holds the well back.
    """
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    rows = _rows(run).copy()
    rows["rule"] = "ncc>=0.99"
    _store(run, rows)
    assert _measured(_measure(settings)) == 5
    said = capsys.readouterr().out
    assert "another ops_ph_register_files rule (ncc>=0.99)" in said
    assert "the stored transforms are applied as they are" in said


def test_rows_with_another_linear_part_are_held_back(finished, tmp_path):
    """The linear part changes what is applied to the pixels, so it is not soft."""
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    rows = _rows(run).copy()
    assert "linear_source" in rows.columns
    rows["linear_source"] = ""
    _store(run, rows)
    with pytest.raises(ValueError) as refused:
        _measure(settings)
    assert "5 field(s) to register" in str(refused.value)
    assert "linear part" in str(refused.value)


def test_a_well_is_served_when_only_a_field_was_excluded(finished, tmp_path):
    """An excluded field is left out and the well is still measured from the project.

    The gap is asked about the fields this run measures, which are not the
    fields the registration rejected, so the behaviour of item 1212c is
    unchanged.
    """
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    rows = _rows(run).copy()
    site = sorted({int(s) for s in rows["site"]})[-1]
    excluded = rows["site"].astype(int).eq(site)
    rows.loc[excluded, "method"] = ops_engine._PH_REGISTER_EXCLUDED
    rows.loc[excluded, "route"] = "pair"
    _store(run, rows)
    assert _measured(_measure(settings)) == 4


def test_registration_off_does_not_ask_for_a_registration(finished, tmp_path):
    """With no registration asked for there is nothing to be short of.

    This project was segmented WITH registration, so switching it off is refused
    anyway - by the guard that keeps the masks and the transforms in step, which
    is a different thing and is right to refuse. What matters here is which
    refusal it is: not the one of this item, so the check is skipped when the
    run does not register, and a project that never registered is not held to
    rows it was never going to have.
    """
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    _store(run, _rows(run).iloc[0:0])
    settings = {**settings, "ops_ph_register_files": "none", "ops_ph_acquisitions": {
        **settings["ops_ph_acquisitions"], "register_on": ""}}
    assert not ops_engine._ph_registration_wanted(settings)
    with pytest.raises(ValueError) as refused:
        _measure(settings)
    assert "run ph_segment for the well again so the masks match the registration" in str(
        refused.value)
    assert "to register" not in str(refused.value)


def test_the_tiles_register_the_well_again_when_they_are_there(finished, tmp_path):
    """With the tiles back the well is read and registered as before, not refused."""
    root = finished[0]
    run = tmp_path / "run"
    settings = base._without_measurements(finished, run)
    _store(run, _rows(run).iloc[0:0])
    shutil.copytree(root / "deleted", root / "ph")
    try:
        out = _measure(settings)
    finally:
        shutil.rmtree(root / "ph", ignore_errors=True)
    assert _measured(out) == 5
    again = _rows(run)
    assert sorted({int(site) for site in again["site"]}) == [0, 1, 2, 3, 4]
