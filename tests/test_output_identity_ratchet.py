"""The output-identity ratchet: ``tools/output_identity.py``.

The comparator is tested on small synthetic tables. The last test runs the
OPS pipeline on the real-data fixture and compares with the recorded
reference. It skips when either folder is absent, as on CI. The folders are
``SPACR_OUTPUT_IDENTITY_FIXTURE`` and ``SPACR_OUTPUT_IDENTITY_REF``, by
default ``A1_v1`` and ``ref_current`` in the folder named by
``DEFAULT_ROOT``. See ``docs/notes/output_identity_ratchet.md``.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path("/media/carruthers/mnt2/spacr/fixtures/output_identity")

_spec = importlib.util.spec_from_file_location(
    "spacr_output_identity", ROOT / "tools" / "output_identity.py")
identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(identity)

KEYS = ["plate", "object_id"]


def _table():
    return pd.DataFrame({
        "plate": ["p"] * 6,
        "object_id": np.arange(6, dtype=np.int64),
        "guide": ["a", "b", None, "a", "c", "b"],
        "quality": [0.1, np.nan, 0.3, 1e-300, -0.5, 7.0],
        "area": np.array([1, 2, 3, 4, 5, np.nan], np.float32),
    })


def _folder(path, table=None, mask=None):
    (path / "tables").mkdir(parents=True)
    (path / "arrays").mkdir()
    (table if table is not None else _table()).to_parquet(
        path / "tables" / "ops_objects.parquet", index=False)
    np.save(path / "arrays" / "field.npy",
            mask if mask is not None else np.arange(16, dtype=np.int32).reshape(4, 4))
    return path


def _kinds(differences):
    return [(d["column"], d["kind"], d["count"]) for d in differences]


def test_identical_outputs_pass(tmp_path):
    a, b = _folder(tmp_path / "a"), _folder(tmp_path / "b")
    assert identity.compare_folders(a, b) == []
    assert identity.report([]).startswith("identical")


@pytest.mark.parametrize("column", ["quality", "area"])
def test_one_changed_float_bit_fails(column):
    found = _table()
    values = found[column].to_numpy().copy()
    values[2] = np.nextafter(values[2], np.inf, dtype=values.dtype)
    found[column] = values
    differences = identity.compare_frames("t", _table(), found, KEYS)
    assert _kinds(differences) == [(column, "value", 1)]
    assert "object_id=2" in differences[0]["rows"][0]
    assert differences[0]["largest_difference"] > 0
    assert f"t.{column}: value, 1 of 6" in identity.report(differences)


def test_reordered_rows_pass():
    found = _table().iloc[[3, 0, 5, 1, 4, 2]].reset_index(drop=True)
    assert identity.compare_frames("t", _table(), found, KEYS) == []
    assert identity.compare_frames("t", _table(), found, []) == []


def test_a_missing_column_fails_and_an_extra_one_is_an_addition():
    short = _table().drop(columns="quality")
    missing = identity.compare_frames("t", _table(), short, KEYS)
    assert _kinds(missing) == [("quality", "column only in the reference", 6)]
    assert identity.failures(missing) == missing
    extra = identity.compare_frames("t", short, _table(), KEYS)
    assert _kinds(extra) == [("quality", "column only in the new run", 6)]
    assert identity.failures(extra) == []
    assert identity.report(extra).startswith("identical, 1 additions")
    assert "t.quality" in identity.report(extra)


def test_an_addition_does_not_hide_a_changed_value_or_a_new_row():
    short = _table().drop(columns="quality")
    changed = _table()
    changed.loc[1, "guide"] = "z"
    assert _kinds(identity.failures(identity.compare_frames("t", short, changed, KEYS))) == [
        ("guide", "value", 1)]
    assert identity.failures(identity.compare_frames("t", short.drop(index=2), _table(), KEYS))


def _with_zarr_rows(folder, rows):
    pd.DataFrame(rows, columns=["array", "shape", "dtype", "md5"]).to_parquet(
        folder / "tables" / "zarr_arrays.parquet", index=False)
    return folder


def test_new_tables_and_arrays_are_additions_and_missing_ones_fail(tmp_path):
    small, large = _folder(tmp_path / "a"), _folder(tmp_path / "b")
    row = ["a.zarr/0", "(4, 4)", "uint16", "m"]
    _with_zarr_rows(small, [row])
    _with_zarr_rows(large, [row, ["b.zarr/0", *row[1:]]])
    _table().to_parquet(large / "tables" / "extra.parquet")
    np.save(large / "arrays" / "new.npy", np.zeros(3))
    added = identity.compare_folders(small, large)
    assert sorted(d["table"] for d in added) == ["array b.zarr/0", "array new", "extra"]
    assert identity.failures(added) == []
    missing = identity.failures(identity.compare_folders(large, small))
    assert {d["table"] for d in missing} == {"array new", "extra", "zarr_arrays"}
    _with_zarr_rows(large, [[*row[:3], "other"], ["b.zarr/0", *row[1:]]])
    assert _kinds(identity.failures(identity.compare_folders(small, large))) == [
        ("md5", "value", 1)]


def test_nan_equals_nan_only_in_the_same_place():
    found = _table()
    found["quality"] = [np.nan, 0.1, 0.3, 1e-300, -0.5, 7.0]
    assert _kinds(identity.compare_frames("t", _table(), found, KEYS)) == [
        ("quality", "value", 2)]


def test_integers_strings_and_types_are_exact():
    found = _table()
    found.loc[4, "guide"] = "d"
    assert _kinds(identity.compare_frames("t", _table(), found, KEYS)) == [
        ("guide", "value", 1)]
    narrow = _table().astype({"object_id": np.int32})
    assert ("object_id", "type", 6) in _kinds(
        identity.compare_frames("t", _table(), narrow, KEYS))


def test_a_missing_row_is_named_and_the_others_still_compare():
    found = _table().drop(index=3)
    found.loc[5, "quality"] = 8.0
    differences = identity.compare_frames("t", _table(), found, KEYS)
    assert _kinds(differences) == [
        ("(rows)", "row count", 1),
        ("plate, object_id", "rows only in the reference", 1),
        ("quality", "value", 1)]
    assert "3" in differences[1]["rows"][0]


def test_masks_and_tables_of_one_run_only_are_named(tmp_path):
    mask = np.arange(16, dtype=np.int32).reshape(4, 4)
    mask[1, 2] = 99
    a, b = _folder(tmp_path / "a"), _folder(tmp_path / "b", mask=mask)
    _table().to_parquet(b / "tables" / "extra.parquet")
    np.save(a / "arrays" / "gone.npy", mask)
    found = {(d["table"], d["kind"], d["count"]) for d in identity.compare_folders(a, b)}
    assert found == {("extra", "only in the new run", 1),
                     ("array gone", "only in the reference", 1),
                     ("array field", "value", 1)}


def test_the_exit_codes(tmp_path, monkeypatch, capsys):
    """0 for an identical run, 1 for a difference, 2 for an unusable fixture."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "tile.tif").write_bytes(b"pixels")
    (fixture / "settings.json").write_text("{}")
    (fixture / "manifest.json").write_text(json.dumps({
        "name": "f", "plate": "p", "settings": "settings.json",
        "files": [{"path": "tile.tif", "md5": identity._md5(fixture / "tile.tif")}]}))
    table = _table()

    def collect(_out, dest):
        _folder(Path(dest), table)
        return {"tables": {"ops_objects": {}}, "arrays": {}}

    monkeypatch.setattr(identity, "run_pipeline", lambda *a, **k: {
        "run_seconds": {"all_phases": 1.0}, "segmentation": {}})
    monkeypatch.setattr(identity, "collect", collect)
    git = identity._git
    monkeypatch.setattr(identity, "_git", lambda *a: "" if a[0] == "status" else git(*a))
    ref = str(tmp_path / "ref")
    assert identity.main(["record", "--fixture", str(fixture), "--out", ref]) == 0
    check = ["check", "--fixture", str(fixture), "--ref", ref]
    assert identity.main(check) == 0
    table["new"] = 1
    assert identity.main(check) == 0
    assert "identical, 1 additions" in capsys.readouterr().out
    table.loc[0, "quality"] = 0.2
    assert identity.main(check) == 1
    assert "ops_objects.quality: value, 1 of 6" in capsys.readouterr().out
    (fixture / "tile.tif").write_bytes(b"other")
    assert identity.main(check) == 2


def _governed(monkeypatch, tmp_path, *, index, gib_free):
    """Run one mask call under the real governor with a fake card; its summary."""
    from spacr import _gpu_governor as governor

    path, log = tmp_path / "calls.jsonl", tmp_path / "run.log"
    monkeypatch.setattr(governor._BatchController, "run", governor._BatchController.run)
    identity._record_calls(path)
    monkeypatch.setattr(governor, "_device_index", lambda device=None: index)
    for name in ("_apply_fraction", "_keep_headroom", "_release", "_sleep"):
        monkeypatch.setattr(governor, name, lambda *a, **k: None)
    monkeypatch.setattr(governor, "_allocated", lambda i: (0, 0))
    monkeypatch.setattr(governor, "_reserved", lambda i: (0, 0))
    monkeypatch.setattr(governor, "_held", lambda i: 0)
    controller = governor._BatchController("mask_ops_stitched")
    monkeypatch.setattr(controller, "_post", lambda *a, **k: {})
    monkeypatch.setattr(controller, "_budget", lambda i, config: gib_free * 2.0 ** 30)
    controller.per_unit = 2.0 ** 30
    sizes = []
    controller.run(sizes.append, 8)
    log.write_text("")
    return sizes, identity._call_summary(path, log, 8)


def test_full_batches_on_the_gpu_and_the_cpu_are_valid(monkeypatch, tmp_path):
    for index, device in ((0, "gpu"), (None, "cpu")):
        folder = tmp_path / device
        folder.mkdir()
        with monkeypatch.context() as patch:
            sizes, summary = _governed(patch, folder, index=index, gib_free=16)
        assert sizes == [8]
        assert summary == {"calls": 1, "set_batch": 8, "batches": {"8": 1},
                           "devices": {device: 1}, "provenance": {}, "reduced": []}
        identity._refuse_reduced({"segment": summary})


def test_a_batch_the_governor_lowered_makes_the_run_invalid(monkeypatch, tmp_path):
    sizes, summary = _governed(monkeypatch, tmp_path, index=0, gib_free=2)
    assert sizes == [2]
    assert "mask_ops_stitched: batch 2 of 8 on the gpu" in summary["reduced"]
    with pytest.raises(identity.InvalidRun, match="GPU was short of memory"):
        identity._refuse_reduced({"segment": summary})


def test_a_governor_message_of_another_process_makes_the_run_invalid(tmp_path):
    log = tmp_path / "run.log"
    log.write_text("OPS: A1\n[gpu] mask_ops_stitched: out of GPU memory; retrying the same "
                   "item at batch size 2\n[gpu] site=measure items=5 shrinks=1\n")
    assert len(identity._call_summary(tmp_path / "none", log, 8)["reduced"]) == 1
    log.write_text("[gpu] mask_ops_stitched: mask_eval_batch_size 8 needs 6.0 GB of GPU "
                   "memory; 5.0 GB is free after gpu_memory_margin_gb. The batch is kept; "
                   "waiting up to 30 min for memory (0 min so far)\n")
    assert identity._call_summary(tmp_path / "none", log, 8)["reduced"] == []


def test_the_batch_in_the_provenance_is_read(tmp_path):
    (tmp_path / "A1").mkdir()
    report = {"provenance": {"tile_batch": {
        "nuclei": {"batches": {"8": 2}}, "cells": {"batches": {"8": 1, "4": 1}}}}}
    (tmp_path / "A1" / "ops_report.json").write_text(json.dumps(report))
    recorded, wrong = identity._provenance_batches(tmp_path, 8)
    assert recorded == {"A1 nuclei": {"8": 2}, "A1 cells": {"8": 1, "4": 1}}
    assert wrong == ["A1 cells: 1 fields at batch 4 of 8"]


@pytest.mark.parametrize("message, error", [
    ("_GpuBatchError: mask_eval_batch_size 8 did not fit", identity.InvalidRun),
    ("ValueError: no tiles", identity.IdentityError)])
def test_a_run_stopped_for_memory_is_invalid_and_any_other_stop_is_an_error(
        monkeypatch, tmp_path, message, error):
    def stopped(_command, *, stdout, **_kwargs):
        stdout.write(message)
        return type("Done", (), {"returncode": 1})

    monkeypatch.setattr(identity.subprocess, "run", stopped)
    with pytest.raises(error):
        identity._call_spacr({"mask_eval_batch_size": 8, "dst_root": str(tmp_path)},
                             tmp_path, "segment", 1)


@pytest.mark.parametrize("older", [1, 0, None])
def test_settings_of_an_older_schema_are_replayed(capsys, older):
    from spacr.settings import (
        REPLAY_OLD_SETTINGS_KEY,
        SETTINGS_SCHEMA_VERSION,
        SETTINGS_VERSION_KEY,
        check_settings_stamp,
    )

    settings = {} if older is None else {SETTINGS_VERSION_KEY: SETTINGS_SCHEMA_VERSION - older}
    replayed = identity._replay_older_settings(settings)
    said = capsys.readouterr().out
    if older:
        assert replayed == SETTINGS_SCHEMA_VERSION - 1
        assert settings[REPLAY_OLD_SETTINGS_KEY] is True
        assert f"schema {replayed}" in said
    else:
        assert replayed is None and REPLAY_OLD_SETTINGS_KEY not in settings and not said
    check_settings_stamp(settings)


def test_the_log_of_a_failed_run_in_a_temporary_folder_is_kept(tmp_path, capsys):
    def failing(run):
        (run / "pipeline_segment.log").write_text("the cause")
        raise identity.IdentityError(f"exited with code 2; see {run / 'pipeline_segment.log'}")

    args = type("Args", (), {"run_dir": None, "tmp": str(tmp_path)})
    with pytest.raises(identity.IdentityError) as error:
        identity._in_run_dir(args, failing)
    kept, = tmp_path.iterdir()
    assert (kept / "pipeline_segment.log").read_text() == "the cause"
    assert str(kept / "pipeline_segment.log") in str(error.value)
    assert str(kept) in capsys.readouterr().err


def test_an_invalid_run_exits_with_3(monkeypatch, capsys):
    def invalid(_args):
        raise identity.InvalidRun("invalid, GPU was short of memory")

    for command, target in (("record", "--out"), ("check", "--ref")):
        monkeypatch.setattr(identity, f"command_{command}", invalid)
        assert identity.main([command, "--fixture", "f", target, "r"]) == 3
    assert "GPU was short of memory" in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.heavy
@pytest.mark.slow
def test_the_pipeline_reproduces_the_recorded_outputs(tmp_path):
    """``check`` on the real-data fixture; a difference blocks the landing.

    It takes about ten minutes on a GPU. An invalid run (exit code 3) skips.
    """
    fixture = Path(os.environ.get("SPACR_OUTPUT_IDENTITY_FIXTURE", DEFAULT_ROOT / "A1_v2"))
    ref = Path(os.environ.get("SPACR_OUTPUT_IDENTITY_REF", DEFAULT_ROOT / "ref_current"))
    for needed in (fixture / "manifest.json", ref / "reference.json"):
        if not needed.is_file():
            pytest.skip(f"no output-identity fixture or reference: {needed}")
    code = identity.main(["check", "--fixture", str(fixture), "--ref", str(ref),
                          "--run-dir", str(tmp_path / "run")])
    if code == 3:
        pytest.skip("invalid, GPU was short of memory: neither a pass nor a failure")
    assert code == 0


def _zarr_folder(path, mask=None, table=None):
    from spacr.image_store import open_zarr_group

    (path / "tables").mkdir(parents=True)
    (table if table is not None else _table()).to_parquet(
        path / "tables" / "ops_objects.parquet", index=False)
    group = open_zarr_group(path / identity.ARRAYS_STORE, "w", zarr_format=3)
    array = mask if mask is not None else np.arange(16, dtype=np.int32).reshape(4, 4)
    group.create_array("field", shape=array.shape, dtype=array.dtype,
                       chunks=array.shape)[...] = array
    return path


def test_zarr_arrays_equal_the_older_npy_arrays_of_a_reference(tmp_path):
    old, new = _folder(tmp_path / "old"), _zarr_folder(tmp_path / "new")
    assert identity.compare_folders(old, new) == []
    assert identity.compare_folders(new, new) == []


def test_one_changed_value_in_a_zarr_array_fails(tmp_path):
    changed = np.arange(16, dtype=np.int32).reshape(4, 4)
    changed[1, 2] += 1
    differences = identity.compare_folders(
        _zarr_folder(tmp_path / "a"), _zarr_folder(tmp_path / "b", mask=changed))
    assert [(d["table"], d["kind"]) for d in differences] == [("array field", "value")]


def test_recording_writes_arrays_to_zarr_and_no_npy(tmp_path, monkeypatch):
    import contextlib

    from spacr import store
    from spacr.image_store import open_zarr_group

    class _Empty:
        def tables(self):
            return []

    monkeypatch.setattr(store, "open", lambda *a, **k: contextlib.nullcontext(_Empty()))

    run = tmp_path / "run"
    (run / "measurements").mkdir(parents=True)
    group = open_zarr_group(run / "decode_cache.zarr", "w", zarr_format=3)
    peaks = np.array([[1.5, 2.5], [3.5, np.nan]], np.float32)
    group.create_array("peaks", shape=peaks.shape, dtype=peaks.dtype,
                       chunks=peaks.shape)[...] = peaks
    dest = tmp_path / "ref"
    dest.mkdir()
    inventory = identity.collect(run, dest)
    assert not list(dest.rglob("*.npy")) and not list(dest.rglob("*.npz"))
    stored = identity._load_arrays(dest)
    assert list(inventory["arrays"]) == ["decode_cache.zarr/peaks"]
    got = stored["decode_cache.zarr__peaks"]
    assert got.dtype == peaks.dtype and identity._bits(got).tolist() == identity._bits(peaks).tolist()


def test_record_keeps_the_masks_of_a_v2_project(tmp_path):
    """The masks of a v2 run are the ``images`` stores and the well's mask tables."""
    out = tmp_path / "out"
    (out / "images" / "fov.ome.zarr").mkdir(parents=True)
    (out / "images" / "fov.ome.zarr" / "zarr.json").write_text("{}")
    (out / "measurements" / "wells" / "A1" / "phenotype_masks").mkdir(parents=True)
    (out / "measurements" / "wells" / "A1" / "phenotype_masks" / "n.csv").write_text("a\n1\n")
    kept = tmp_path / "kept"
    kept.mkdir()
    identity._copy_masks(out, kept, "A1")
    assert (kept / "images" / "fov.ome.zarr" / "zarr.json").is_file()
    assert (kept / "measurements" / "wells" / "A1" / "phenotype_masks" / "n.csv").is_file()
    again = tmp_path / "again"
    again.mkdir()
    identity._copy_masks(kept, again, "A1")
    assert (again / "images" / "fov.ome.zarr" / "zarr.json").is_file()


def test_record_still_reads_the_older_mask_folders_and_refuses_an_empty_output(tmp_path):
    """A reference of the older layout is read; a folder with neither layout is refused."""
    old = tmp_path / "old"
    for name in ("sbs_masks", "fov.ome.zarr", "A1/phenotype_masks"):
        (old / name).mkdir(parents=True)
    target = tmp_path / "target"
    target.mkdir()
    identity._copy_masks(old, target, "A1")
    assert (target / "sbs_masks").is_dir() and (target / "A1" / "phenotype_masks").is_dir()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(identity.IdentityError, match="no segmentation output images"):
        identity._copy_masks(empty, target, "A1")


def test_the_settings_and_log_files_of_a_run_are_not_tables(tmp_path):
    """Their names carry the time and run id, so they could never equal a reference."""
    (tmp_path / "settings").mkdir()
    (tmp_path / "settings" / "2026-12-25_144110_b72bc63d__ops.csv").write_text("a\n1\n")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "table.csv").write_text("a\n1\n")
    assert [name for name, _ in identity._loose_tables(tmp_path)] == ["file__reports__table"]


def test_the_well_and_run_tables_of_a_v2_project_are_compared(tmp_path):
    """The Parquet files below measurements/wells and measurements/run are tables; the store's own are not."""
    for folder in ("wells/A1", "run", "tables", "_pending"):
        (tmp_path / "measurements" / folder).mkdir(parents=True)
        pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "measurements" / folder / "t.parquet", index=False)
    names = [name for name, _ in identity._loose_tables(tmp_path)]
    assert names == ["file__measurements__run__t", "file__measurements__wells__A1__t"]
