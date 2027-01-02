"""Item 1329: a recompute does not measure stored planes it cannot register.

``_field_task`` is the one place ``remeasure_fields`` and
``recompute_families`` build a field's inputs, and it took its read spec from
``_ph_field_reads`` with no check that the registration those planes need is
stored. The guards that existed fail open in the cases that matter: the
comparison with the stored values agrees when the stored values were THEMSELVES
made unregistered (the state of item 1323), the mask digest check does not fire
when the masks carry no digest, and a newly added family has nothing to compare
against.

The maintainer set the rule (2027-01-01): rows absent or short REFUSE the well;
where nothing can prove the registration either way, say so per well and go on,
since ``spacr store check-registration`` already names those wells.
"""
from __future__ import annotations

import os

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from spacr.store_inf_repair import _recompute_registration                     # noqa: E402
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


def _masks(run):
    """The well's mask folder."""
    return os.path.join(ops_engine._well_dir(str(run), "A1"), "phenotype_masks")


def _ask(run, settings, site=0):
    """Ask the recompute gate about one field."""
    return _recompute_registration(ops_engine, str(run / "measurements.db"), str(run),
                                   plate.PLATE, "A1", site, settings, _masks(run))


def test_a_registered_and_recorded_field_is_let_through(project):
    """The project as it was measured: no refusal and nothing to say."""
    run, settings = project
    assert _ask(run, settings) == ("", "")


def test_a_well_with_no_rows_refuses_the_field(project):
    """Rows absent: the maintainer's rule is to refuse."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    why, note = _ask(run, settings)
    assert "no registration of the well is stored" in why
    assert "cannot be measured again from the project" in why
    assert "run ph_segment for the well" in why
    assert note == ""


def test_a_field_whose_rows_are_short_refuses(project):
    """Rows short of this field: also a refusal.

    Item 1333 moved the wording: the recompute no longer decides the coverage
    itself but asks _ph_registration_gap about the whole well and refuses the
    field when the gap names it, so the reason is the gap's own.
    """
    run, settings = project
    rows = _rows(run)
    sites = sorted({int(site) for site in rows["site"]})
    _store(run, rows[rows["site"].astype(int).isin(sites[:3])].reset_index(drop=True))
    assert _ask(run, settings, sites[0]) == ("", "")
    why, _note = _ask(run, settings, sites[4])
    assert f"field {sites[4]}" in why
    assert "no stored registration of every file" in why
    assert "run ph_segment for the well" in why


def test_a_field_short_of_one_file_refuses(project):
    """A field with a row for one of its files and not the other (the fault of item 1326).

    Asked about one field, the coverage baseline cannot come from that field
    alone. Item 1333 reads it from the field's OWN files where they are
    reachable; the tiles of this project are deleted, so the most complete
    field of the well is the model, as before.
    """
    run, settings = project
    rows = _rows(run)
    token = sorted(set(rows["token"].astype(str)))[0]
    site = sorted({int(s) for s in rows["site"]})[1]
    kept = rows[~(rows["site"].astype(int).eq(site)
                  & rows["token"].astype(str).eq(token))].reset_index(drop=True)
    assert len(kept) == len(rows) - 1
    _store(run, kept)
    why, _note = _ask(run, settings, site)
    # The one rule says it now (item 1333); the tiles of this project are gone,
    # so the field's own files cannot answer and the fullest field is the model.
    assert f"field {site} is short of {token}" in why


def test_a_field_with_no_digest_is_said_and_not_refused(project):
    """Nothing proves what it was segmented with, so it is named and goes on."""
    run, settings = project
    os.remove(os.path.join(_masks(run), ops_engine._PH_DIGEST_FILE))
    why, note = _ask(run, settings)
    assert why == ""
    assert "has no registration digest beside its masks" in note
    assert "item 1324" in note


def test_a_rule_that_only_differs_is_said_and_not_refused(project):
    """The same hold-versus-say split as item 1323."""
    run, settings = project
    rows = _rows(run).copy()
    rows["rule"] = "ncc>=0.99"
    _store(run, rows)
    why, note = _ask(run, settings)
    assert why == ""
    assert "another ops_ph_register_files rule (ncc>=0.99)" in note


def test_a_shift_rule_is_not_asked_for_rows_it_never_writes(project):
    """Under shift_* the table is not read, so no field of such a project is refused."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    for rule in ("shift_ncc", "shift_running_median", "none"):
        assert _ask(run, {**settings, "ops_ph_register_files": rule}) == ("", "")


def test_an_excluded_field_is_not_asked_about(project):
    """A field the registration left out keeps the behaviour of item 1212c."""
    run, settings = project
    rows = _rows(run).copy()
    site = sorted({int(s) for s in rows["site"]})[2]
    rows.loc[rows["site"].astype(int).eq(site), "method"] = "excluded"
    rows.loc[rows["site"].astype(int).eq(site), ["dy", "dx"]] = float("nan")
    _store(run, rows)
    assert int(site) in ops_engine._ph_excluded_sites(_rows(run))
    assert _ask(run, settings, site) == ("", "")


def test_an_engine_from_before_item_1323_is_not_asked(project):
    """A recompute runs an OLD checkout of spacr; it cannot be asked a new question."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])

    class Old:
        """An engine without the item 1323 helpers."""

    assert _recompute_registration(Old(), str(run / "measurements.db"), str(run),
                                   plate.PLATE, "A1", 0, settings, _masks(run)) == ("", "")
