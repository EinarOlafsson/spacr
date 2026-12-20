"""Item 1201h: ``spacr-store repair-inf`` measures a second acquisition at its stored shift.

Funk plate B was imaged in two acquisitions (DAPI, GFP and A594; then
A594 again and AF750), and the run stores the whole-pixel shift of each field
of the second acquisition (``secondary_dy``, ``secondary_dx`` and
``secondary_fallback``) in its ``ops_phenotype`` table. Item 1201g read
that shift only when ``<run>/measurements.db`` existed as a file; in a
store-backed run that path is a pointer that does not exist, so every
field was measured with AF750 unshifted (and with the measure options of
a plate of one acquisition), and 207 of 900 cytoplasm columns of plate B
failed to reproduce.

A synthetic two-acquisition well (AF750 shifted by ``SHIFT``) is run end
to end with no ``measurements.db`` left in the run folder, one DAPI mean
of a cell and of its cytoplasm is set to inf, and the run is stamped with
the current commit.

RATCHET: the dry run reproduces every non-inf value of the field, which
needs AF750 read at the stored shift; the measuring process records the
measure options and they equal the ones the run recorded; the repair puts
back exactly the measured values. A field whose stored shift is not a
finite number is left with "no stored secondary shift", never measured at
(0, 0). The store-backed shift reader returns what
``ops_engine._ph_secondary_by_site`` returns for every finite shift.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine, store, store_inf_repair
from spacr.cli_store import main as store_main
from spacr.ports import run_db_path
from tests import test_ops_phenotype_run_v2 as run_v2
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import _catalog, _head, _rewrite

SHIFT = (5, -4)
ONE_INF = {"cell": "cell_dapi_mean_intensity",
           "cytoplasm": "cytoplasm_dapi_mean_intensity"}
ACQUISITIONS = {"phenotype": "DAPI,GFP,A594", "phenotype_af750": "AF750",
                "register_on": "A594"}
EXTRA = {"ops_ph_channels": "DAPI,GFP,A594,AF750",
         "ops_ph_acquisitions": ACQUISITIONS,
         "ops_ph_secondary_registration": "phase_correlation",
         "ops_ph_secondary_window": 48,
         "ops_ph_secondary_fallback": "well_median"}


def _planes(site):
    """DAPI discs, a GFP and A594 cell stain, and AF750 rings off centre."""
    rng = np.random.default_rng(site)
    size = run_v2.SIZE
    yy, xx = np.mgrid[:size, :size]
    planes = {name: rng.normal(10, 1, (size, size))
              for name in ("DAPI", "GFP", "A594", "AF750")}
    for index, (cy, cx) in enumerate(run_v2.CENTRES):
        distance = np.hypot(yy - cy, xx - cx)
        planes["DAPI"][distance < 4] += 200
        planes["GFP"][distance < 9] += 30 * (index + 1)
        planes["A594"][distance < 9] += 150
        planes["AF750"][(distance >= 4) & (distance < 7)] += 400 + 50 * index
    return {k: v.astype(np.uint16) for k, v in planes.items()}


def _write_tiles(root, sites=(0, 1)):
    """The first acquisition as acquired, the second moved by ``SHIFT``."""
    first, second = root / "phenotype", root / "phenotype_af750"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    for site in sites:
        planes = _planes(site)
        for name in ("DAPI", "GFP", "A594"):
            tifffile.imwrite(first / f"20X_DAPI-GFP-A594_A1_{name}_Site-{site}.tif",
                             planes[name])
        for name in ("A594", "AF750"):
            moved = ops_engine._ph_shift_plane(planes[name], -SHIFT[0], -SHIFT[1])
            tifffile.imwrite(second / f"20X_A594-AF750_A1_{name}_Site-{site}.tif",
                             np.asarray(moved).astype(np.uint16))


def _run(tmp_path, phases):
    return run_v2._run(tmp_path, phases, **EXTRA)


def _phenotype(run):
    """The stored ``ops_phenotype`` rows of well A1 of the run, through the store."""
    from spacr.ops_store import _read_rows

    return _read_rows(run_db_path(run), "ops_phenotype", run_v2.PLATE, ["A1"])


@pytest.fixture
def two_acquisitions(tmp_path, models):
    """A store-backed two-acquisition run with one DAPI mean of a cell made inf."""
    _write_tiles(tmp_path / "tiles")
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    run_v2._placed(db)
    _run(tmp_path, ("ph_segment", "ph_measure"))
    run_v2._sequencing(db, tmp_path, pd.read_parquet(
        ops_engine._ph_cells_path(str(run), "A1")))
    _run(tmp_path, run_v2.FULL)
    assert not os.path.exists(db)
    project = str(run / "measurements")
    rows = _phenotype(str(run))
    assert {"secondary_dy", "secondary_dx", "secondary_fallback"} <= set(rows.columns)
    assert rows[["secondary_dy", "secondary_dx"]].astype(int).values.tolist() == [
        list(SHIFT)] * len(rows)
    measured, planted = {}, {}
    for rel, (table, _plate, _well) in sorted(store._part_index(project).items()):
        if table not in ONE_INF:
            continue
        data = pq.read_table(os.path.join(project, rel))
        measured[table] = (rel, data)
        name = ONE_INF[table]
        values = data.column(name).to_numpy().copy()
        values[0] = np.inf
        data = data.set_column(data.schema.get_field_index(name), name,
                               pa.array(values, data.schema.field(name).type))
        _rewrite(project, rel, data)
        planted[table] = (rel, data)
    assert set(planted) == set(ONE_INF)
    _catalog(project, "UPDATE spacr_runs SET code_sha = ?", [_head()])
    return str(run), project, measured, planted


def _part_options(run):
    with open(os.path.join(run, "A1", "phenotype_cells", "part_options.json"),
              encoding="utf-8") as handle:
        return json.load(handle)


def test_the_dry_run_reproduces_every_value_at_the_stored_shift(
        two_acquisitions, tmp_path, capsys):
    run, project, _measured, planted = two_acquisitions
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    check = report["measure_check"]
    assert check["ok"], check
    assert check["reproduced"] == check["cells"] >= 1 and not check["left"]
    with open(os.path.join(work, "dry_run", "options.json"),
              encoding="utf-8") as handle:
        used = json.load(handle)
    original = _part_options(run)
    assert original["secondary"]["channels"] == ["AF750"]
    for key, options in used.items():
        assert options["secondary"] == original["secondary"], key
        for name in ("funk_features", "zernike", "profile_features",
                     "cytoskeleton_channels", "granularity_subsample"):
            assert options.get(name) == original.get(name), (key, name)
    with open(os.path.join(work, "dry_run", "secondary.json"),
              encoding="utf-8") as handle:
        shifts = json.load(handle)
    assert shifts and all(v == {"channels": ["AF750"], "dy": SHIFT[0],
                                "dx": SHIFT[1]} for v in shifts.values())
    for table, (rel, data) in planted.items():
        assert pq.read_table(os.path.join(project, rel)).equals(data), table
    assert store_main(["repair-inf", project, "--dry-run"]) == 0
    assert "LEFT" not in capsys.readouterr().out


def test_the_repair_puts_back_the_values_the_run_measured(two_acquisitions,
                                                          tmp_path):
    _run_folder, project, measured, _planted = two_acquisitions
    report = store_inf_repair.repair_inf(project, work=str(tmp_path / "work"))
    assert report["inf_after"] == {}, report["unreproduced"]
    assert not report["unreproduced"] and not report["refused_fields"]
    for table, (rel, data) in measured.items():
        assert pq.read_table(os.path.join(project, rel)).equals(data), table


def test_a_field_without_a_stored_shift_is_left_not_measured(two_acquisitions,
                                                             tmp_path):
    run, project, _measured, planted = two_acquisitions
    fields, _cells, _refused = store_inf_repair._targets(
        store.find_inf(project), project, {})
    sites = sorted({int(site) for _p, _w, site, _r in fields})
    assert sites and len(sites) < 2
    rows = _phenotype(run)
    rows["secondary_dy"] = rows["secondary_dy"].astype(float)
    rows.loc[rows["site"].isin(sites), "secondary_dy"] = np.nan
    ops_engine._replace_well_rows(run_db_path(run), "ops_phenotype", rows,
                                  run_v2.PLATE, "A1")
    assert not os.path.exists(run_db_path(run))
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, work=work)
    assert report["unreproduced"] and not report["patched"]
    for cell in report["unreproduced"]:
        assert (f"site {sites[0]} of {run_v2.PLATE}/A1 has no stored "
                "secondary shift") in cell["why"], cell["why"]
    left = os.path.join(work, "remeasured", run_v2.PLATE, "A1",
                        f"site-{sites[0]}.parquet")
    assert os.path.isfile(left + ".left.json") and not os.path.isfile(left)
    for table, (rel, data) in planted.items():
        assert pq.read_table(os.path.join(project, rel)).equals(data), table


def test_the_store_reader_matches_the_engine(two_acquisitions):
    run, _project, _measured, _planted = two_acquisitions
    settings = {**run_v2.SETTINGS, **EXTRA, "ops_ph_secondary_channels": "AF750"}
    engine = ops_engine._ph_secondary_by_site(run_db_path(run), run_v2.PLATE,
                                              "A1", settings)
    shifts = store_inf_repair._stored_secondary_shifts(run, run_v2.PLATE, ["A1"])
    mine = store_inf_repair._secondary_by_site(
        ops_engine._ph_secondary(settings), shifts.get("A1", {}))
    assert mine == engine and len(engine) == 2
    rows = _phenotype(run)
    rows["secondary_dx"] = rows["secondary_dx"].astype(float)
    rows.loc[rows["site"] == 1, "secondary_dx"] = np.nan
    ops_engine._replace_well_rows(run_db_path(run), "ops_phenotype", rows,
                                  run_v2.PLATE, "A1")
    shifts = store_inf_repair._stored_secondary_shifts(run, run_v2.PLATE, ["A1"])
    assert shifts["A1"][1] is None
    mine = store_inf_repair._secondary_by_site(
        ops_engine._ph_secondary(settings), shifts["A1"])
    engine = ops_engine._ph_secondary_by_site(run_db_path(run), run_v2.PLATE,
                                              "A1", settings)
    assert mine == {0: engine[0]} and engine[1]["dx"] == 0
    assert store_inf_repair._secondary_by_site(None, shifts["A1"]) == {}


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
