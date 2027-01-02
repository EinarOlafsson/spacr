"""Item 1328: a seam rescue does not measure stored planes it cannot register.

A rescued cell is measured from the STORED planes of its target field wherever
the plate store holds them, and those planes are stored unregistered (item
1212): the shift of each file is applied on the way out, from the well's
``ops_phenotype_registration`` rows. The gate of item 1323 is asked in
``_ph_project_fields``, which returns nothing for ``merge`` and ``ph_ownership``
because they are outside ``_PH_TILE_PHASES``. So a standalone ``merge``,
``ph_ownership`` or ``reown_cross_field`` on a finished project reached those
planes with no check at all and measured the rescued cells where they lay.

Two things are tested: the rule itself, on the finished project of item 1283,
and that the rescue asks it for the fields it reads from the store.
"""
from __future__ import annotations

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
FIELDS = [0, 1, 2, 3, 4]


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


def _ask(run, settings, fields=FIELDS):
    """Ask the rescue gate about those target fields; it returns None or raises."""
    return ops_engine._ph_refuse_rescue_unregistered(
        str(run), plate.PLATE, "A1", fields, settings)


def _reads_counted(monkeypatch):
    """Count the reads of the registration table, which the gate does at most once."""
    reads = []
    real = ops_engine._ph_registration_rows

    def counted(*arguments, **keywords):
        reads.append(arguments[1:3])
        return real(*arguments, **keywords)

    monkeypatch.setattr(ops_engine, "_ph_registration_rows", counted)
    return reads


def test_a_registered_well_is_let_through(project, capsys):
    """The project as it was measured: the rescue reads its planes.

    The gate returns nothing and says nothing: a well whose rows serve the run
    is not to be held and not to be remarked on either.
    """
    run, settings = project
    assert _ask(run, settings) is None
    assert capsys.readouterr().out == ""


def test_a_well_with_no_rows_is_refused(project):
    """The fault: a standalone merge would have measured these fields unaligned."""
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    with pytest.raises(ValueError) as refused:
        _ask(run, settings)
    said = str(refused.value)
    assert "5 of 5 rescue target field(s)" in said
    assert "no registration of the well is stored" in said
    assert "would be measured unaligned" in said
    assert "ops_ph_register_files is 'ncc'" in said


def test_only_the_fields_read_from_the_store_are_asked_about(project):
    """Rows for three of five fields, and a rescue that targets only those three."""
    run, settings = project
    rows = _rows(run)
    sites = sorted({int(site) for site in rows["site"]})
    _store(run, rows[rows["site"].astype(int).isin(sites[:3])].reset_index(drop=True))
    _ask(run, settings, sites[:3])
    with pytest.raises(ValueError):
        _ask(run, settings, sites)


def test_a_rule_that_only_differs_is_said_and_let_through(project, capsys):
    """The same hold-versus-say split as the run itself (item 1323)."""
    run, settings = project
    rows = _rows(run).copy()
    rows["rule"] = "ncc>=0.99"
    _store(run, rows)
    _ask(run, settings)
    said = capsys.readouterr().out
    assert "another ops_ph_register_files rule (ncc>=0.99)" in said
    assert "the rescue applies the stored transforms as they are" in said


def test_a_shift_rule_is_not_asked_for_rows_it_never_writes(project, monkeypatch, capsys):
    """Under shift_* the table is not read, so no rescue of such a project is held.

    The table is emptied first, so reading it at all would hold the rescue. The
    count of reads is the evidence: the gate leaves before it would read.
    """
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    reads = _reads_counted(monkeypatch)
    for rule in ("shift_ncc", "shift_running_median", "none"):
        assert _ask(run, {**settings, "ops_ph_register_files": rule}) is None
    assert reads == []
    assert capsys.readouterr().out == ""


def test_no_target_means_nothing_to_ask(project, monkeypatch, capsys):
    """A rescue that reads every target from the tiles is not asked about rows.

    The emptied table would hold any rescue that asked, so the count of reads
    shows that no field to ask about means no question.
    """
    run, settings = project
    _store(run, _rows(run).iloc[0:0])
    reads = _reads_counted(monkeypatch)
    assert _ask(run, settings, []) is None
    assert reads == []
    assert capsys.readouterr().out == ""


def test_the_rescue_asks_the_gate_for_its_store_backed_targets(tmp_path, monkeypatch):
    """The wiring: the fields the rescue reads from the store reach the gate.

    The seam harness of item 1139b reads its fields from tiles, so the gate is
    asked nothing there; with the store standing in for one field it is asked
    about exactly that field.
    """
    import tests.test_seam_rescue_1139b as seam

    asked = []

    class Reached(Exception):
        """Raised by the stand-in gate, so no plane is read past it."""

    def gate(destination, plate_name, well, fields, settings):
        """Record the fields and stop the run there."""
        asked.append(sorted(int(f) for f in fields))
        raise Reached

    monkeypatch.setattr(ops_engine, "_ph_refuse_rescue_unregistered", gate)
    monkeypatch.setattr(ops_engine, "_ph_store_source",
                        lambda store, plate_name, well, target, path, channels:
                        {"site": target} if int(target) == 1 else None)
    folder = tmp_path / "well"
    folder.mkdir()
    with pytest.raises(Reached):
        seam._run(folder, seam.NORMAL + [seam.SEAM], raw=False, monkeypatch=monkeypatch)
    # Field 1 is the one the store stands in for, and the gate is reached before
    # any plane of it is read.
    assert asked == [[1]], asked


def test_a_rescue_that_reads_only_tiles_is_not_gated(tmp_path, monkeypatch):
    """Nothing changes for a rescue with no stored planes to read."""
    import tests.test_seam_rescue_1139b as seam

    asked = []
    monkeypatch.setattr(ops_engine, "_ph_refuse_rescue_unregistered",
                        lambda *args, **rest: asked.append(args))
    folder = tmp_path / "well"
    folder.mkdir()
    _db, report = seam._run(folder, seam.NORMAL + [seam.SEAM], raw=False,
                            monkeypatch=monkeypatch)
    assert asked == []
    assert report["rescued"] == 1
