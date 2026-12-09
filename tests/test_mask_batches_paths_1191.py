"""Item 1191: ``spacr._mask_batches`` on the plan-file, RAM-limit and feeder edges.

Real plan files, real cgroup-shaped folders and real batches; the only stand-ins are the
callables the functions take as arguments for exactly this purpose (free RAM, sleep, build).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from spacr import _mask_batches as MB


SETTINGS = {"timelapse": False, "randomize": False, "batch_size": 2,
            "lower_percentile": 2, "nucleus_channel": 0, "cell_channel": 1,
            "pathogen_channel": None, "organelle_channel": None,
            "nucleus_background": 100, "nucleus_signal_to_noise": 5,
            "remove_background_nucleus": False, "cell_background": 100,
            "cell_signal_to_noise": 5, "remove_background_cell": False,
            "background": 100, "Signal_to_noise": 5, "remove_background": False,
            "plot": False, "figuresize": 4, "cmap": "inferno", "nr": 1}


def _plan(tmp_path, names=("a.npy", "b.npy"), shape=(6, 8, 3), batches=None):
    """Write a small stack folder and its batch plan; return the plan as read back."""
    masks = tmp_path / "masks"
    stack = tmp_path / "stack"
    stack.mkdir(parents=True, exist_ok=True)
    masks.mkdir(exist_ok=True)
    for name in names:
        np.save(stack / name, (np.arange(np.prod(shape)).reshape(shape) % 97 + 10).astype(np.uint16))
    MB._write_plan(masks, stack, batches or [list(names)], [0, 1], dict(SETTINGS), "float32")
    return MB._read_plan(masks)


def test_settings_that_json_cannot_hold_are_left_out_of_the_plan():
    kept = MB._json_safe({"a": 1, "b": object(), "c": [1, 2], "d": {1, 2}})
    assert kept == {"a": 1, "c": [1, 2]}


def test_a_plan_file_that_is_corrupt_or_of_another_version_is_not_read(tmp_path):
    plan = _plan(tmp_path)
    path = MB._plan_file(plan["_masks_dir"])
    record = json.load(open(path))
    record["version"] = 99
    MB._CACHE.clear()
    open(path, "w").write(json.dumps(record))
    assert MB._read_plan(plan["_masks_dir"]) is None
    open(path, "w").write("{not json")
    os.utime(path, ns=(1, 2))
    MB._CACHE.clear()
    assert MB._read_plan(plan["_masks_dir"]) is None
    assert MB._read_plan(tmp_path / "nowhere") is None


def test_only_the_archive_names_of_a_batch_carry_a_number():
    assert MB._batch_index_of("/x/stack_12_norm.npz") == 12
    assert MB._batch_index_of("/x/stack_a_norm.npz") is None
    assert MB._batch_index_of("/x/other.npz") is None


def test_archives_are_listed_in_number_order_and_set_aside_when_a_plan_replaces_them(tmp_path):
    folder = tmp_path / "masks"
    folder.mkdir()
    for number in (10, 2, 1):
        np.savez(folder / f"stack_{number}_norm.npz", data=np.zeros(1))
    (folder / "notes.txt").write_text("x")
    paths = MB._batch_paths(folder, os.listdir)
    assert [os.path.basename(p) for p in paths] == ["stack_1_norm.npz", "stack_2_norm.npz", "stack_10_norm.npz"]
    moved = MB._supersede_archives(folder, os.listdir)
    assert set(moved) == {"stack_1_norm.npz", "stack_10_norm.npz", "stack_2_norm.npz"}
    assert (folder / "stack_1_norm.npz.superseded").is_file()
    assert MB._supersede_archives(tmp_path / "absent", os.listdir) == []
    assert MB._batch_paths(tmp_path / "absent", os.listdir) == []


def test_a_batch_that_has_no_file_and_no_plan_entry_cannot_be_opened(tmp_path):
    plan = _plan(tmp_path)
    masks = plan["_masks_dir"]
    with pytest.raises(FileNotFoundError):
        MB._open_batch(os.path.join(masks, "stack_7_norm.npz"))
    with pytest.raises(FileNotFoundError):
        MB._open_batch(os.path.join(masks, "stack_0_other.npz"))
    batch = MB._open_batch(os.path.join(masks, "stack_0_norm.npz"))
    with batch as opened:
        assert "data" in opened and "nothing" not in opened
        assert {"data", "filenames"} <= set(opened.files)


def test_the_plan_records_name_each_batch_and_refuse_unsafe_or_repeated_fields(tmp_path):
    plan = _plan(tmp_path, batches=[["a.npy"], ["b.npy"]])
    records = MB._plan_records(plan)
    assert [r["fields"] for r in records] == [["a.npy"], ["b.npy"]]
    assert all(r["planes"] == 2 and len(r["sha256"]) == 64 for r in records)
    bad = dict(plan, batches=[{"index": 0, "fields": ["../x.npy"]}])
    with pytest.raises(ValueError, match="unsafe field filename"):
        MB._plan_records(bad)
    twice = dict(plan, batches=[{"index": 0, "fields": ["a.npy"]}, {"index": 1, "fields": ["a.npy"]}])
    with pytest.raises(ValueError, match="belongs to both"):
        MB._plan_records(twice)


def test_the_ram_a_batch_needs_is_zero_when_its_first_field_cannot_be_read(tmp_path):
    plan = _plan(tmp_path)
    assert MB._batch_ram_estimate(plan, 0) > 0
    os.remove(tmp_path / "stack" / "a.npy")
    assert MB._batch_ram_estimate(plan, 0) == 0
    assert MB._field_costs(plan) == (0, 0)


def _cgroup(tmp_path, entry="0::/user.slice/job.scope", files=None):
    """A fake cgroup v2 tree; returns ``(proc_cgroup, root)``."""
    proc = tmp_path / "cgroup"
    proc.write_text(f"1:name=x:/ignored\n{entry}\n" if entry else "1:name=x:/ignored\n")
    root = tmp_path / "sys"
    for relative, content in (files or {}).items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return str(proc), str(root)


def test_the_cgroup_folders_run_from_this_process_up_to_the_root(tmp_path):
    proc, root = _cgroup(tmp_path)
    folders = MB._cgroup_folders(proc, root)
    assert folders[0].endswith("user.slice/job.scope") and folders[-1] == root and len(folders) == 3
    assert MB._cgroup_folders(str(tmp_path / "missing"), root) == []
    proc, root = _cgroup(tmp_path, entry=None)
    assert MB._cgroup_folders(proc, root) == []


def test_the_tightest_cgroup_limit_and_headroom_win(tmp_path):
    gib = 2 ** 30
    proc, root = _cgroup(tmp_path, files={
        "user.slice/job.scope/memory.max": str(8 * gib),
        "user.slice/job.scope/memory.high": "max",
        "user.slice/job.scope/memory.current": str(3 * gib),
        "user.slice/job.scope/memory.stat": f"anon 1\ninactive_file {gib}\n",
        "user.slice/memory.max": "junk",
        "user.slice/memory.current": "junk",
        "memory.high": str(4 * gib), "memory.current": str(gib), "memory.stat": "anon 1\n"})
    assert MB._cgroup_folder_limit(os.path.join(root, "user.slice", "job.scope")) == 8 * gib
    assert MB._cgroup_folder_limit(os.path.join(root, "user.slice")) is None
    assert MB._cgroup_limit_bytes(proc, root) == 4 * gib
    assert MB._cgroup_headroom_bytes(proc, root) == 3 * gib
    assert MB._cgroup_limit_bytes(str(tmp_path / "missing"), root) is None
    assert MB._cgroup_headroom_bytes(str(tmp_path / "missing"), root) is None


def test_a_sched_declaration_is_read_from_the_environment_as_bytes():
    assert MB._sched_declared_ram_bytes({"SCHED_RAM_GB": "4"}) == 4 * 2 ** 30
    assert MB._sched_declared_ram_bytes({"SCHED_RAM_GB": "0"}) is None
    assert MB._sched_declared_ram_bytes({"SCHED_RAM_GB": "lots"}) is None
    assert MB._sched_declared_ram_bytes({}) is None


def test_the_host_reports_its_memory_in_bytes():
    assert MB._host_available_ram_bytes() > 0 and MB._host_total_ram_bytes() > 0
    assert MB._available_ram_bytes() > 0


def test_waiting_for_ram_polls_until_it_frees_up_and_lets_a_cancel_through():
    free = iter([100, 100, 10 ** 12])
    polls, naps = [], []
    waited = MB._wait_for_ram(10 ** 6, margin=0, available=lambda: next(free), sleep=naps.append,
                              checkpoint=lambda: polls.append(1), limit=lambda: (10 ** 12, "cgroup"))
    assert waited == 2 * MB._RAM_POLL_SECONDS and len(polls) == 2 and naps == [1.0, 1.0]

    class Cancelled(Exception):
        """The run was cancelled."""

    def stop():
        """Cancel the run at the first poll."""
        raise Cancelled

    with pytest.raises(Cancelled):
        MB._wait_for_ram(10 ** 6, margin=0, available=lambda: 1, sleep=lambda s: None, checkpoint=stop,
                         limit=lambda: (None, "host"))


def test_a_wait_that_runs_out_under_a_hard_limit_says_how_much_ram_to_declare(monkeypatch):
    monkeypatch.setattr(MB, "_RAM_WAIT_SECONDS", 3.0)
    with pytest.raises(MB.RamLimitError, match="Declare at least"):
        MB._wait_for_ram(4 * 2 ** 30, margin=0, available=lambda: 2 ** 20, sleep=lambda s: None,
                         limit=lambda: (8 * 2 ** 30, "sched"))
    waited = MB._wait_for_ram(4 * 2 ** 30, margin=0, available=lambda: 2 ** 20, sleep=lambda s: None,
                              limit=lambda: (None, "host"))
    assert waited == 3.0


def test_a_device_copy_of_a_batch_reads_back_slices_and_frees_itself_twice_safely():
    torch = pytest.importorskip("torch")
    batch = MB._GpuBatch(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4))
    assert len(batch) == 2 and batch.ndim == 3 and batch.dtype == np.float32
    assert batch[1].shape == (3, 4) and batch[1, 0, 0] == 12
    batch.free()
    batch.free()
    MB._empty_cache()


def test_a_batch_stays_in_ram_when_the_card_is_short_or_the_copy_fails():
    pytest.importorskip("torch")
    array = np.zeros((2, 8, 8, 2), np.float32)
    lines = []
    assert MB._store_on_gpu(array, memory=lambda: (1, 1), model_loaded=True, log=lines.append) is None
    assert "stays in RAM" in lines[0]

    def broken():
        """A card that cannot be asked."""
        raise RuntimeError("no card")

    assert MB._store_on_gpu(array, memory=broken, log=lines.append) is None
    assert "could not start (no card)" in lines[1]
    import torch

    stored = MB._store_on_gpu(array, memory=lambda: (2 ** 40, 2 ** 40), model_loaded=True, log=lines.append,
                              copy=lambda a: torch.from_numpy(a))
    assert len(stored) == 2
    stored.free()


def test_the_feeder_hands_a_failed_build_to_the_caller_and_stops_cleanly(tmp_path):
    plan = _plan(tmp_path)

    def build(given, index):
        """A build that fails."""
        raise OSError("disk went away")

    feeder = MB._BatchFeeder(plan, [0], build=build, store=lambda array: None,
                             wait_for_ram=lambda estimate: None)
    with pytest.raises(OSError, match="disk went away"):
        feeder.next()
    feeder.close()


def test_the_feeder_keeps_a_batch_in_ram_when_it_does_not_go_to_the_card(tmp_path):
    plan = _plan(tmp_path, batches=[["a.npy"], ["b.npy"]])
    arrays = {"data": np.ones((1, 4, 4, 2), np.float32), "filenames": ["a"]}
    feeder = MB._BatchFeeder(plan, [0, 1], build=lambda given, index: dict(arrays),
                             store=lambda array: None, wait_for_ram=lambda estimate: None)
    index, resident = feeder.next()
    assert index == 0 and resident["data"].shape == (1, 4, 4, 2) and feeder.live == 1
    resident.free()
    index, resident = feeder.next()
    assert index == 1
    resident.free()
    feeder.close()
    assert feeder.live == 0
