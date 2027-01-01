"""Item 1324: spacr store check-registration names the wells of item 1323.

Item 1323 stops a run from measuring stored planes that were never registered.
A project measured BEFORE that fix can already hold such measurements, and
nothing in it says so: the values look ordinary. This check reads the settings
the store recorded for each part, the well's ``ops_phenotype_registration``
rows and the registration digest beside its masks, and reports the three states
the maintainer asked for: no rows, rows that do not cover every measured field,
and no digest to prove what the fields were read with.

The project is the finished plate of item 1283 (two phenotype acquisitions,
registration on, five fields), measured once the normal way. Each test then
damages the stored registration and asks what the check says - the check reads
only, so the project is not changed by it.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from spacr.store_inf_repair import registration_check                          # noqa: E402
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
    """A copy of the finished project, with its measurements in place."""
    run = tmp_path / "run"
    base._without_measurements(finished, run)
    return run


def _rows(run):
    """The well's stored registration rows."""
    return plate._rows(run, TABLE, "A1")


def _store(run, frame):
    """Put ``frame`` in place of the well's stored registration rows."""
    ops_engine._replace_well_rows(str(run / "measurements.db"), TABLE, frame,
                                  plate.PLATE, "A1")


def _one(result):
    """The entry of the one well."""
    assert len(result["wells"]) == 1, result["wells"]
    return result["wells"][0]


def test_a_registered_project_is_reported_ok(project):
    """The plate as it was measured: rows for every field, and a digest beside the masks."""
    result = registration_check(project, say=lambda text: None)
    entry = _one(result)
    assert entry["state"] == "ok", entry
    assert entry["measured"] == 5
    assert result["affected"] == []
    assert result["counts"] == {"ok": 1}


def test_a_well_with_no_rows_is_named(project):
    """The fault of item 1323 in a project that already holds it."""
    _store(project, _rows(project).iloc[0:0])
    result = registration_check(project, say=lambda text: None)
    entry = _one(result)
    assert entry["state"] == "no_rows"
    assert "no registration of the well is stored" in entry["why"]
    assert len(entry["fields"]) == 5
    assert result["affected"] == [f"{plate.PLATE}/A1"]


def test_a_well_registered_in_part_is_named_with_its_fields(project):
    """Rows for three of five fields: the two that are short are named."""
    rows = _rows(project)
    sites = sorted({int(site) for site in rows["site"]})
    _store(project, rows[rows["site"].astype(int).isin(sites[:3])].reset_index(drop=True))
    result = registration_check(project, say=lambda text: None)
    entry = _one(result)
    assert entry["state"] == "short_rows"
    assert entry["fields"] == sites[3:]
    assert result["affected"] == [f"{plate.PLATE}/A1"]


def test_a_well_whose_rule_merely_differs_is_not_called_affected(project):
    """The same split as the run itself: a different threshold is not a missing registration."""
    rows = _rows(project).copy()
    rows["rule"] = "ncc>=0.99"
    _store(project, rows)
    result = registration_check(project, say=lambda text: None)
    assert _one(result)["state"] == "ok"
    assert result["affected"] == []


def test_a_well_with_no_digest_is_reported_but_not_affected(project):
    """The third state: the rows serve the run and nothing proves what was read.

    Those wells are not a fault by themselves, so they are reported for an
    owner to look at and left out of ``affected``.
    """
    import os

    folder = os.path.join(ops_engine._well_dir(str(project), "A1"), "phenotype_masks")
    os.remove(os.path.join(folder, ops_engine._PH_DIGEST_FILE))
    result = registration_check(project, say=lambda text: None)
    entry = _one(result)
    assert entry["state"] == "no_digest"
    assert entry["digest"]["missing"] == [0, 1, 2, 3, 4]
    assert "no registration digest" in entry["why"]
    assert result["affected"] == []


def test_the_check_writes_nothing(project):
    """It is a check: running it twice gives the same answer and changes no file."""
    import hashlib
    import os

    def fingerprint():
        """The names, sizes and times of every file of the project."""
        out = []
        for root, _dirs, files in os.walk(str(project)):
            for name in sorted(files):
                path = os.path.join(root, name)
                stat = os.stat(path)
                out.append(f"{os.path.relpath(path, str(project))}:{stat.st_size}:{stat.st_mtime_ns}")
        return hashlib.sha256("\n".join(sorted(out)).encode()).hexdigest()

    before = fingerprint()
    first = registration_check(project, say=lambda text: None)
    second = registration_check(project, say=lambda text: None)
    assert first["counts"] == second["counts"]
    assert fingerprint() == before


def test_a_named_well_is_the_only_one_looked_at(project):
    """--well narrows the check."""
    assert registration_check(project, wells=["A1"], say=lambda text: None)["wells"]
    assert registration_check(project, wells=["Z9"], say=lambda text: None)["wells"] == []


def test_the_lines_name_the_repair(project):
    """The printed report says what to run, not only what is wrong."""
    from spacr.cli_store import _registration_lines

    _store(project, _rows(project).iloc[0:0])
    lines = _registration_lines(registration_check(project, say=lambda text: None))
    text = "\n".join(lines)
    assert "no_rows: 1 well(s)" in text
    assert "phenotype_source pointed at their tiles" in text
    assert f"{plate.PLATE}/A1" in text


def test_an_older_store_is_answered_from_the_run_record(project, monkeypatch):
    """A store whose catalog records no settings still gets an answer.

    The catalog carries a run's settings only from the schema that added them.
    Without the fall-back a real PERISCOPE project answered "nothing can be
    said" about every well.
    """
    from spacr import store_inf_repair

    monkeypatch.setattr(store_inf_repair, "_check_settings",
                        lambda parts, runs: (None, ["older-run"]))
    result = registration_check(project, say=lambda text: None)
    entry = _one(result)
    assert entry["state"] == "ok", entry
    assert entry["runs"] == ["older-run"]


def test_a_project_with_neither_source_says_so(project, monkeypatch):
    """With no settings anywhere the check does not guess."""
    from spacr import store_inf_repair

    monkeypatch.setattr(store_inf_repair, "_check_settings",
                        lambda parts, runs: (None, []))
    monkeypatch.setattr(store_inf_repair, "_check_record_settings", lambda run_folder: None)
    result = registration_check(project, say=lambda text: None)
    assert _one(result)["state"] == "no_settings"
    assert result["affected"] == []
