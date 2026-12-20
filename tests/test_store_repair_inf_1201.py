"""Item 1201 (c): ``spacr-store repair-inf`` measures again the cells a store holds as inf.

A synthetic OPS well is run end to end with DAPI discs at 65,520, above the
float16 maximum of 65,504. The overflow is then planted as the old writer
left it: ``cell_dapi_max_intensity`` rewritten as float16 for the whole
part (65,520 becomes +inf) and two ``cell_dapi_mean_intensity`` values
set to inf. The store's run stamp is the current commit.

RATCHET: a dry run counts and writes nothing; a store recording no commit
is refused naming ``--code-sha``; the repair measures the cells again with
the stamped commit (a detached worktree, a separate process), widens the
float16 column to float32 for the whole table, puts back exactly the values
the run measured, shows in a store-diff that nothing else changed,
reports no inf left, removes its worktree, and changes nothing when run
again.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

import spacr
from spacr import ops_engine, store, store_inf_repair
from spacr.__main__ import main
from spacr.cli_store import main as store_main
from tests import test_ops_phenotype_run_v2 as run_v2
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)

MAX = "cell_dapi_max_intensity"
MEAN = "cell_dapi_mean_intensity"
OTHER = "cell_gfp_mean_intensity"
BRIGHT = 65520
REPO = os.path.dirname(os.path.dirname(os.path.abspath(spacr.__file__)))


def _head():
    done = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    if done.returncode:
        pytest.skip("spaCR is not a git checkout here")
    return done.stdout.strip()


def _catalog(project, sql, params=()):
    conn = store._connect(os.path.join(project, store.CATALOG))
    try:
        return conn.execute(sql, list(params)).fetchall()
    finally:
        conn.close()


def _rewrite(project, rel, table):
    """Write ``table`` over a registered part and record its new bytes."""
    full = os.path.join(project, rel)
    pq.write_table(table, full, **store._writer_options(table.schema))
    found = store._fingerprint(full)
    _catalog(project, "UPDATE spacr_files SET sha256 = ?, bytes = ?, "
             "mtime_ns = ?, content_digest = ? WHERE path = ?",
             [found["sha256"], found["bytes"], found["mtime_ns"],
              found["sha256"], rel])


@pytest.fixture
def planted(tmp_path, monkeypatch, models):
    """A run whose store holds the overflow the old writer wrote."""
    plain = run_v2._field

    def bright(site):
        planes = plain(site)
        planes["DAPI"][planes["DAPI"] > 150] = BRIGHT
        return planes

    monkeypatch.setattr(run_v2, "_field", bright)
    run_v2._write_tiles(tmp_path / "tiles")
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    run_v2._placed(db)
    run_v2._run(tmp_path, ("ph_segment", "ph_measure"))
    run_v2._sequencing(db, tmp_path, pd.read_parquet(
        ops_engine._ph_cells_path(str(run), "A1")))
    run_v2._run(tmp_path, run_v2.FULL)
    project = str(run / "measurements")
    rel = next(p for p, (t, _pl, _w) in store._part_index(project).items()
               if t == "cell")
    original = pq.read_table(os.path.join(project, rel))
    assert original.column(MAX).to_numpy().max() == BRIGHT
    table = original.set_column(
        original.schema.get_field_index(MAX),
        pa.field(MAX, pa.float16()), original.column(MAX).cast(pa.float16()))
    mean = table.column(MEAN).to_numpy().copy()
    mean[0] = np.inf
    mean[1] = np.inf
    table = table.set_column(table.schema.get_field_index(MEAN), MEAN,
                             pa.array(mean, table.schema.field(MEAN).type))
    assert np.isinf(table.column(MAX).to_numpy().astype("float64")).sum() > 2
    _rewrite(project, rel, table)
    _catalog(project, "UPDATE spacr_columns SET stored_type = 'halffloat' "
             "WHERE table_name = 'cell' AND column_name = ?", [MAX])
    _catalog(project, "UPDATE spacr_runs SET code_sha = ?", [_head()])
    return project, rel, original, table


def test_a_dry_run_counts_and_writes_nothing(planted, tmp_path):
    project, rel, _original, table = planted
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    infinite = int(np.isinf(table.column(MAX).to_numpy().astype(float)).sum())
    assert report["inf_before"]["cell"][MAX] == infinite
    assert report["inf_before"]["cell"][MEAN] == 2
    assert report["code_sha"] == _head() and report["fields"] >= 1
    check = report["measure_check"]
    assert check["ok"] and not check["missing"] and not check["left"]
    assert check["reproduced"] == check["cells"] >= 1
    assert sorted(os.listdir(work)) == ["dry_run", "job-dry_run.json"]
    assert pq.read_table(os.path.join(project, rel)).equals(table)


def test_a_store_without_a_commit_is_refused(planted, tmp_path):
    project = planted[0]
    _catalog(project, "UPDATE spacr_runs SET code_sha = NULL")
    with pytest.raises(store.StoreError, match="--code-sha"):
        store_inf_repair.repair_inf(project, work=str(tmp_path / "w"))
    assert store_main(["repair-inf", project, "--dry-run",
                       "--code-sha", _head()]) == 0


def test_the_repair_puts_back_the_measured_values(planted, tmp_path, capsys):
    project, rel, original, _table = planted
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, work=work)
    assert report["widened"] == {"cell": {MAX: "float32"}}
    assert report["inf_after"] == {}
    assert not report["unreproduced"] and not report["refused_fields"]
    assert report["diff"]["ok"], report["diff"]["violations"]
    assert not report["code_differs"]
    now = pq.read_table(os.path.join(project, rel))
    assert now.schema.field(MAX).type == pa.float32()
    assert np.array_equal(now.column(MAX).to_numpy(),
                          original.column(MAX).to_numpy())
    assert np.array_equal(now.column(MEAN).to_numpy()[:2],
                          original.column(MEAN).to_numpy()[:2])
    for part, (table, _p, _w) in store._part_index(project).items():
        if table == "cell":
            assert pq.read_schema(os.path.join(project, part)).field(
                MAX).type == pa.float32()
    assert _catalog(project, "SELECT stored_type FROM spacr_columns WHERE "
                    "table_name = 'cell' AND column_name = ?",
                    [MAX])[0][0] == "float"
    with store.open(project) as opened:
        values = opened.query(table="cell")[MAX].to_numpy()
    assert values[np.isfinite(values)].max() == BRIGHT
    worktrees = subprocess.run(["git", "-C", REPO, "worktree", "list"],
                               capture_output=True, text=True).stdout
    assert work not in worktrees
    assert main(["store-diff", os.path.join(work, "before"), project,
                 "--patched", os.path.join(work, "patched.json")]) == 0
    assert "patched" in capsys.readouterr().out
    assert main(["store-diff", os.path.join(work, "before"), project]) == 1
    again = store_inf_repair.repair_inf(project, work=work)
    assert again["inf_before"] == {}
    assert not again["patched"] and again["diff"] is None
    assert pq.read_table(os.path.join(project, rel)).equals(now)


def test_the_command_prints_the_counts(planted, tmp_path, capsys):
    project = planted[0]
    assert store_main(["repair-inf", project, "--work",
                       str(tmp_path / "work"), "--keep-code"]) == 0
    out = capsys.readouterr().out
    assert f"INF cell {MAX}:" in out and "before, 0 after" in out
    assert f"WIDEN cell {MAX} -> float32" in out
    assert "LEFT" not in out and "REFUSED" not in out
    assert "store-diff: only the patched" in out
    code = glob.glob(str(tmp_path / "work" / "code-*"))
    assert code
    subprocess.run(["git", "-C", REPO, "worktree", "remove", "--force",
                    code[0]], capture_output=True)
    capsys.readouterr()
    assert store_main(["repair-inf", project, "--dry-run"]) == 0
    assert "MEASURE CHECK" not in capsys.readouterr().out


def _small_store(tmp_path, values, kind="float32"):
    project = str(tmp_path / "s")
    store.write_table(project, "cell", pa.table({
        "object_key": pa.array([1, 2], pa.int64()),
        "field": pa.array([0, 0], pa.int32()),
        "object_label": pa.array([1, 2], pa.int64()),
        "x": pa.array(np.asarray(values, dtype=kind)),
        "y": pa.array(np.asarray([5.0, 6.0], dtype="float32"))}),
        plate="P", well="A1", sort_by=())
    store.register(project)
    return project


def test_the_plan_leaves_cells_the_images_do_not_fix(tmp_path):
    project = _small_store(tmp_path, [np.inf, -np.inf])
    found = store.find_inf(project)
    assert store_inf_repair.inf_counts(found) == {"cell": {"x": 2}}
    fields, cells, refused = store_inf_repair._targets(found, project)
    assert list(fields) == [("P", "A1", 0, False)] and not refused
    measured = {("P", "A1", 0, False): pd.DataFrame(
        {"label": [1], "x": [np.inf], "y": [5.0]})}
    refused = []
    patches, widen, patched, unreproduced, still = \
        store_inf_repair._check_and_plan(cells, measured, project, 0.0,
                                         refused_fields=refused)
    assert not patches and not widen and not patched and not still
    assert [(c["label"], c.get("field_refused", False))
            for c in unreproduced] == [(1, True), (2, False)]
    assert [(f["site"], f["label"], f["reproduced"], f["cells"])
            for f in refused] == [(0, 2, 1, 2)]
    measured[("P", "A1", 0, False)] = pd.DataFrame(
        {"label": [1, 2], "x": [np.inf, np.inf], "y": [5.0, 6.0]})
    _p, _w, patched, unreproduced, still = store_inf_repair._check_and_plan(
        cells, measured, project)
    assert not patched and not unreproduced
    assert [c["label"] for c in still] == [1, 2]


def test_a_value_beyond_float32_widens_to_float64(tmp_path):
    project = _small_store(tmp_path, [np.inf, 1.0])
    found = store.find_inf(project)
    _fields, cells, _refused = store_inf_repair._targets(found, project)
    measured = {("P", "A1", 0, False): pd.DataFrame(
        {"label": [1], "x": [1e40], "y": [5.0]})}
    patches, widen, patched, _u, _s = store_inf_repair._check_and_plan(
        cells, measured, project, 1e-4)
    assert widen == {"cell": {"x": "float64"}} and len(patched) == 1
    result = store.patch_values(project, patches, widen=widen)
    assert len(result["patched"]) == 1
    assert store.find_inf(project) == []
    with store.open(project) as opened:
        assert opened.query(table="cell")["x"].max() == 1e40


def test_rows_without_keys_and_unknown_parts_are_refused(tmp_path):
    project = str(tmp_path / "s")
    store.write_table(project, "cell", pa.table({
        "object_key": pa.array([1], pa.int64()),
        "x": pa.array([np.inf], pa.float32())}), plate="P", well="A1",
        sort_by=())
    store.register(project)
    _fields, cells, refused = store_inf_repair._targets(
        store.find_inf(project), project)
    assert not cells and refused[0]["why"].startswith("no field")
    with pytest.raises(store.StoreError, match="not a registered part"):
        store.patch_values(project, {"tables/cell/nothing.parquet": {}})
    with pytest.raises(store.StoreError, match="not in"):
        store_inf_repair._checkout(REPO, "0" * 40, str(tmp_path / "w"))


def test_the_measuring_step_runs_in_this_process_too(planted, tmp_path):
    """:func:`remeasure_fields` with this checkout's spaCR, as the worktree runs it."""
    project = planted[0]
    found = store.find_inf(project)
    fields, cells, _refused = store_inf_repair._targets(found, project)
    runs = store_inf_repair._runs(project)
    settings = next(r["settings"] for r in runs.values() if r["settings"])
    out = str(tmp_path / "out")
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "run_folder": os.path.dirname(project), "settings": settings,
        "db": os.path.join(os.path.dirname(project), "measurements.db"),
        "plate_store": os.path.join(os.path.dirname(project), "fov.ome.zarr"),
        "out": out, "fields": [
            {"plate": p, "well": w, "site": s, "rescued": r,
             "labels": sorted(labels)} for (p, w, s, r), labels in fields.items()]},
        default=str))
    store_inf_repair.remeasure_fields(str(job))
    written = sorted(glob.glob(os.path.join(out, "*", "*", "*.parquet")))
    assert len(written) == len(fields)
    stamp = os.path.getmtime(written[0])
    store_inf_repair.remeasure_fields(str(job))
    assert os.path.getmtime(written[0]) == stamp
    table = pd.read_parquet(written[0])
    assert table[MAX].max() == BRIGHT
    assert set(table["label"]) <= {c["label"] for c in cells}


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
