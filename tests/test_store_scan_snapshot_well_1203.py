"""Item 1203: ``repair-inf`` and ``check-store`` on a store that is still being written.

An OPS plate store can hold finished wells and wells still being written.
A scan takes one snapshot of the part list (size and modification time of
each registered part) and refuses with ``store changed during scan: <part>``
when a part is rewritten or removed before it is read or patched; a repeatable
``--well`` limits the scan and the repair to the named wells.

RATCHET: a part rewritten between the snapshot and its read, and one removed
there, stop ``find_inf``, ``repair_inf`` and the command line with that
message and a non-zero exit, never a traceback; a patch never touches a part
that changed after the snapshot; ``--well`` limits the inf counts, the
widening and the null-type scan to the named wells.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import store, store_inf_repair
from spacr.cli_store import main as store_main

WELLS = ("A1", "B3")


def _wells_store(tmp_path, wells=WELLS):
    project = str(tmp_path / "s")
    for well in wells:
        store.write_table(project, "cell", pa.table({
            "object_key": pa.array([1, 2], pa.int64()),
            "field": pa.array([0, 0], pa.int32()),
            "object_label": pa.array([1, 2], pa.int64()),
            "x": pa.array(np.asarray([np.inf, 1.0], dtype="float32")),
            "y": pa.array(np.asarray([5.0, 6.0], dtype="float32"))}),
            plate="P", well=well, sort_by=())
    store.register(project)
    return project


def _part(project, well):
    return next(rel for rel, (table, _p, w) in store._part_index(project).items()
                if w == well and table == "cell")


def _hook(monkeypatch, project, well, action):
    """Run ``action(full path)`` once, just before ``well``'s part is read."""
    target = _part(project, well)
    done = []

    def before_read(project: str, rel: str) -> None:
        if rel == target and not done:
            done.append(rel)
            action(os.path.join(project, rel))

    monkeypatch.setattr(store, "_before_read", before_read)
    return target


def _rewrite(full):
    table = pq.read_table(full)
    pq.write_table(pa.concat_tables([table, table]), full)


def test_a_part_rewritten_mid_scan_is_refused(tmp_path, monkeypatch):
    project = _wells_store(tmp_path)
    snapshot = store.snapshot_parts(project)
    target = _hook(monkeypatch, project, "B3", _rewrite)
    with pytest.raises(store.StoreError,
                       match=f"store changed during scan: {target}"):
        store.find_inf(project, snapshot=snapshot)


def test_a_part_removed_mid_scan_is_refused(tmp_path, monkeypatch):
    project = _wells_store(tmp_path)
    target = _hook(monkeypatch, project, "B3", os.remove)
    with pytest.raises(store.StoreError,
                       match=f"store changed during scan: {target}"):
        store_inf_repair.repair_inf(project, dry_run=True)


def test_the_command_refuses_without_a_traceback(tmp_path, monkeypatch,
                                                 capsys):
    project = _wells_store(tmp_path)
    target = _hook(monkeypatch, project, "B3", os.remove)
    assert store_main(["repair-inf", project, "--dry-run"]) != 0
    err = capsys.readouterr().err
    assert f"store changed during scan: {target}" in err
    assert "Traceback" not in err


def test_a_changed_part_is_never_patched(tmp_path):
    project = _wells_store(tmp_path)
    snapshot = store.snapshot_parts(project)
    target = _part(project, "B3")
    _rewrite(os.path.join(project, target))
    before = {rel: open(os.path.join(project, rel), "rb").read()
              for rel in snapshot}
    with pytest.raises(store.StoreError,
                       match=f"store changed during scan: {target}"):
        store.patch_values(project, {target: {"x": ([0], [3.0])}},
                           snapshot=snapshot)
    after = {rel: open(os.path.join(project, rel), "rb").read()
             for rel in snapshot}
    assert after == before


def test_well_limits_the_inf_counts(tmp_path):
    project = _wells_store(tmp_path)
    both = store.find_inf(project)
    assert sorted(f["well"] for f in both) == ["A1", "B3"]
    only = store.find_inf(project, wells=["b3"])
    assert [f["well"] for f in only] == ["B3"]
    report = store_inf_repair.repair_inf(
        project, dry_run=True, wells=["A1"],
        code_sha=store_inf_repair._git(
            os.path.dirname(os.path.dirname(os.path.abspath(
                store_inf_repair.__file__))), "rev-parse", "HEAD").strip())
    assert report["inf_before"] == {"cell": {"x": 1}}
    assert report["cells"] == 1


def test_a_changed_well_outside_well_does_not_stop_the_scan(tmp_path,
                                                            monkeypatch):
    project = _wells_store(tmp_path)
    _hook(monkeypatch, project, "B3", os.remove)
    assert [f["well"] for f in store.find_inf(project, wells=["A1"])] == ["A1"]


def test_well_limits_the_patch_and_the_widening(tmp_path):
    project = _wells_store(tmp_path)
    snapshot = store.snapshot_parts(project, wells=["A1"])
    assert _part(project, "A1") in snapshot
    assert not [rel for rel in snapshot if "well=B3" in rel]
    done = store.patch_values(
        project, {_part(project, "A1"): {"x": ([0], [1e40])}},
        widen={"cell": {"x": "float64"}}, snapshot=snapshot, wells=["A1"])
    assert done["widened"] == [] and done["patched"] == [_part(project, "A1")]
    kinds = {w: pq.read_schema(os.path.join(project, _part(project, w))
                               ).field("x").type for w in WELLS}
    assert kinds == {"A1": pa.float64(), "B3": pa.float32()}
    assert [f["well"] for f in store.find_inf(project)] == ["B3"]


def _null_store(tmp_path):
    project = _wells_store(tmp_path)
    for well in WELLS:
        rel = _part(project, well)
        full = os.path.join(project, rel)
        table = pq.read_table(full).append_column(
            "junk", pa.nulls(2))
        pq.write_table(table, full)
        found = store._fingerprint(full)
        conn = store._connect(os.path.join(project, store.CATALOG))
        conn.execute("UPDATE spacr_files SET sha256 = ?, bytes = ?, "
                     "mtime_ns = ?, content_digest = ? WHERE path = ?",
                     [found["sha256"], found["bytes"], found["mtime_ns"],
                      found["sha256"], rel])
        conn.close()
    return project


def test_check_store_well_limits_the_null_type_scan(tmp_path, capsys):
    project = _null_store(tmp_path)
    assert store.check_store_main([project, "--null-types", "--well",
                                   "B3"]) == 1
    out = capsys.readouterr().out
    assert _part(project, "B3") in out and _part(project, "A1") not in out
    assert "1 null-typed column(s)" in out


def test_check_store_refuses_a_part_changed_mid_scan(tmp_path, monkeypatch,
                                                     capsys):
    project = _null_store(tmp_path)
    target = _hook(monkeypatch, project, "B3", os.remove)
    assert store.check_store_main([project, "--null-types"]) != 0
    err = capsys.readouterr().err
    assert f"store changed during scan: {target}" in err
    assert "Traceback" not in err
