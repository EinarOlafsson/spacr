"""Item 1201d: ``spacr-store repair-inf`` measures with the engine of the commit it is given.

Plate A of the paper failed its repair: the commit that wrote the store
(f914cb63a6) has no ``ops_engine._ph_rescue_files``, and the measuring
process called it. The measuring process now builds a field's inputs the
way that commit's ``ph_measure`` phase built them, from the helpers it
has, and that commit's ``_ph_measure_table`` measures; and a dry run
measures one field, so a commit that cannot measure is found before a
repair is applied.

RATCHET: a real nightly commit from before item 1139 (cab0c7676b, the
parent of the commit that added ``_ph_rescue_files``,
``_ph_measure_options``, ``_ph_measure_task`` and ``_ph_rescue_path``)
repairs the synthetic store of ``test_store_repair_inf_1201``, naming the
helpers it lacks; its dry run measures one field into the work folder,
reproduces it and writes nothing to the store. An engine double without
any helper newer than ``_ph_channels`` and ``_ph_measure_table`` measures
a field through the old task layout, and leaves a rescued field with why.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import store, store_inf_repair
from spacr.cli_store import main as store_main
from tests import test_ops_phenotype_run_v2 as run_v2
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import MAX, MEAN, REPO
from tests.test_store_repair_inf_1201 import planted  # noqa: F401  (fixture)

#: The nightly commit before item 1139 stage B (46b45d9521, 2026-12-03).
OLD = "cab0c7676be1bd9d208572be7ada01a6ff6d38b0"

#: The helpers item 1139 stage B added, which the old commit lacks.
ADDED_BY_1139 = ["_ph_rescue_files", "_ph_measure_options",
                 "_ph_measure_task", "_ph_rescue_path"]
ADDED_BY_1212 = ["_ph_field_transforms", "_ph_field_reads", "_ph_apply_transform",
                 "_ph_reads_warp"]
ADDED_BY_1214 = ["_ph_lists_fragments"]


@pytest.fixture(autouse=True)
def _settings_the_old_commit_had(monkeypatch):
    """Record the settings OLD measured with.

    ``ops_ph_extra_nuclei`` 'drop_exclude' (item 1214) and the second feature
    definitions (item 1252) are newer than OLD.
    """
    monkeypatch.setitem(run_v2.SETTINGS, "ops_ph_extra_nuclei", "drop")
    monkeypatch.setitem(run_v2.SETTINGS, "ops_ph_feature_definitions", 1)


def _old_commit():
    found = subprocess.run(["git", "-C", REPO, "cat-file", "-e",
                            f"{OLD}^{{commit}}"], capture_output=True)
    if found.returncode:
        pytest.skip(f"this checkout does not hold commit {OLD[:10]}")
    return OLD


def _bytes(project):
    return {rel: open(os.path.join(project, rel), "rb").read()
            for rel in store._part_index(project)}


def test_the_old_commit_lacks_the_helpers_the_repair_used():
    old = _old_commit()
    source = subprocess.run(["git", "-C", REPO, "show",
                             f"{old}:spacr/ops_engine.py"],
                            capture_output=True, text=True).stdout
    for name in ADDED_BY_1139:
        assert f"def {name}(" not in source
    for name in ("_ph_channels", "_ph_measure_table", "_ph_store_source",
                 "_ph_mask_paths", "_cached_tile_index"):
        assert f"def {name}(" in source


def test_the_dry_run_measures_one_field_and_writes_nothing(planted, tmp_path,
                                                          capsys):
    project = planted[0]
    old = _old_commit()
    before = _bytes(project)
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work,
                                         code_sha=old)
    check = report["measure_check"]
    assert check["ok"], check
    assert check["field"]["rescued"] is False and check["cells"] >= 1
    assert check["reproduced"] == check["cells"] and not check["left"]
    assert sorted(check["missing"]) == sorted(
        ADDED_BY_1139 + ADDED_BY_1212 + ADDED_BY_1214)
    assert any("predates ops_engine._ph_rescue_files" in n
               for n in report["notes"])
    assert _bytes(project) == before
    measured = os.listdir(os.path.join(work, "dry_run", "P_1", "A1"))
    assert measured == [f"site-{check['field']['site']}.parquet"]
    assert sorted(os.listdir(work)) == ["dry_run", "job-dry_run.json"]
    worktrees = subprocess.run(["git", "-C", REPO, "worktree", "list"],
                               capture_output=True, text=True).stdout
    assert work not in worktrees
    assert store_main(["repair-inf", project, "--dry-run", "--code-sha",
                       old, "--work", work]) == 0
    out = capsys.readouterr().out
    assert "MEASURE CHECK P_1/A1 field" in out and "reproduce" in out
    assert _bytes(project) == before


def test_the_repair_applies_through_the_old_engine(planted, tmp_path):
    project, rel, original, _table = planted
    old = _old_commit()
    report = store_inf_repair.repair_inf(project, work=str(tmp_path / "w"),
                                         code_sha=old)
    assert any("predates ops_engine._ph_rescue_files" in n
               for n in report["notes"])
    assert report["widened"] == {"cell": {MAX: "float32"}}
    assert report["inf_after"] == {}
    assert not report["unreproduced"] and not report["refused_fields"]
    assert report["diff"]["ok"], report["diff"]["violations"]
    now = pq.read_table(os.path.join(project, rel))
    assert np.array_equal(now.column(MAX).to_numpy(),
                          original.column(MAX).to_numpy())
    assert np.array_equal(now.column(MEAN).to_numpy()[:2],
                          original.column(MEAN).to_numpy()[:2])


def _engine_double(seen):
    """An ``ops_engine`` holding only the two helpers every commit since 2026-11-09 has."""
    double = types.ModuleType("spacr.ops_engine")

    def _ph_channels(settings):
        return ("DAPI", "GFP")

    def _ph_measure_table(task):
        seen.append(dict(task))
        return (pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2.0, 3.0]}), [],
                (8, 8))

    double._ph_channels = _ph_channels
    double._ph_measure_table = _ph_measure_table
    return double


def test_an_engine_without_the_newer_helpers_measures_by_its_old_task(
        tmp_path, monkeypatch):
    import spacr

    seen = []
    monkeypatch.setattr(spacr, "ops_engine", _engine_double(seen))
    run = tmp_path / "run"
    masks = run / "A1" / "phenotype_masks"
    masks.mkdir(parents=True)
    np.savez(masks / "site-3.npz", cells=np.zeros((8, 8), np.uint32))
    out = tmp_path / "out"
    job = tmp_path / "job.json"
    job.write_text(json.dumps({
        "run_folder": str(run), "out": str(out),
        "db": str(run / "measurements.db"),
        "plate_store": str(run / "fov.ome.zarr"),
        "settings": {"ops_ph_texture": False, "ops_ph_zernike": True},
        "fields": [{"plate": "P", "well": "A1", "site": 3, "rescued": False,
                    "labels": [2]},
                   {"plate": "P", "well": "A1", "site": 4, "rescued": True,
                    "labels": [5]}]}))
    store_inf_repair.remeasure_fields(str(job))
    code = json.loads((out / "code.json").read_text())
    assert sorted(code["missing"]) == sorted(
        set(store_inf_repair.ENGINE_HELPERS) - {"_ph_channels",
                                                "_ph_measure_table"})
    assert len(seen) == 1
    task = seen[0]
    assert task["site"] == 3 and task["files"] is None
    assert task["mask_path"] == str(masks / "site-3.npz")
    assert task["channels"] == ("DAPI", "GFP")
    assert task["texture"] is False and task["zernike"] is True
    assert task["measure_gpu"] is False and task["flat_folder"] is None
    assert task["secondary"] is None and task["objects"] is None
    assert "fragments_path" not in task and "one_row_per_cell" not in task
    table = pd.read_parquet(out / "P" / "A1" / "site-3.parquet")
    assert table["label"].tolist() == [2]
    assert not (out / "P" / "A1" / "rescue-4.parquet").exists()
    left = json.loads((out / "P" / "A1" / "rescue-4.parquet.left.json"
                       ).read_text())
    assert "no seam rescue" in left["why"] and "_ph_rescue_path" in left["why"]
    store_inf_repair.remeasure_fields(str(job))
    assert len(seen) == 1


def test_an_engine_without_the_measuring_helper_is_refused(tmp_path,
                                                          monkeypatch):
    import spacr

    double = _engine_double([])
    del double._ph_measure_table
    monkeypatch.setattr(spacr, "ops_engine", double)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"run_folder": str(tmp_path), "settings": {},
                               "db": "", "plate_store": "",
                               "out": str(tmp_path / "out"), "fields": []}))
    with pytest.raises(SystemExit, match="_ph_measure_table"):
        store_inf_repair.remeasure_fields(str(job))


def test_a_field_left_unmeasured_leaves_its_cells_with_why(tmp_path):
    from tests.test_store_repair_inf_1201 import _small_store

    project = _small_store(tmp_path, [np.inf, 1.0])
    fields, cells, _refused = store_inf_repair._targets(
        store.find_inf(project), project)
    why = "the commit has no seam rescue (ops_engine._ph_rescue_path, item 1139)"
    plan = store_inf_repair._check_and_plan(cells, {key: why for key in fields},
                                            project, 1e-4)
    patches, _widen, patched, unreproduced, _still = plan
    assert not patches and not patched
    assert [c["why"] for c in unreproduced] == [f"not measured again: {why}"]


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
