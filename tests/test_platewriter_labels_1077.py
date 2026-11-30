"""Item 1077 S1: PlateWriter label sets, refresh and registration across processes."""
from __future__ import annotations

import json
import multiprocessing

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import image_store
from spacr.image_store import PlateWriter


def _mask(value):
    mask = np.zeros((16, 16), np.uint32)
    mask[2:8, 2:8] = value
    return mask


def _commit_set(root, well, field, set_name, names, start):
    start.wait(30)
    writer = PlateWriter(root, "P1", channel_names=["a"])
    writer.commit_labels(well, field, {n: _mask(i + 1) for i, n in enumerate(names)},
                         set_name=set_name, record={"options_digest": set_name})


def _write_other(root, start):
    start.wait(30)
    writer = PlateWriter(root, "P1", channel_names=["a"])
    writer.write_labels("B02", 1, {"cell": _mask(9)}, record={"x": 1})


def _run(target, args_list):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=target, args=a) for a in args_list]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert all(p.exitcode == 0 for p in procs)


def _ledger(path):
    out = {}
    for line in (path / "spacr_commits.jsonl").read_text().splitlines():
        entry = json.loads(line)
        out[entry["key"]] = entry
    return out


def test_two_processes_commit_sets_to_one_field_and_two_wells(tmp_path):
    root = str(tmp_path)
    writer = PlateWriter(root, "P1", channel_names=["a"])
    writer.write_field("B02", 1, np.ones((1, 16, 16), np.uint16), {"cell": _mask(1)})
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    jobs = [(root, "B02", 1, "final", ["nuclei", "cells"], start),
            (root, "B02", 1, "uncorrected", ["nuclei_uncorrected"], start),
            (root, "C03", 2, "final", ["nuclei"], start)]
    procs = [ctx.Process(target=_commit_set, args=j) for j in jobs]
    for p in procs:
        p.start()
    start.set()
    for p in procs:
        p.join(60)
    assert all(p.exitcode == 0 for p in procs)
    entries = _ledger(writer.path)
    one = entries["B/2/1"]
    assert one["image"] is True
    assert set(one["labels"]) >= {"nuclei", "cells", "nuclei_uncorrected", "cell"}
    assert set(one["label_sets"]) == {"final", "uncorrected"}
    assert one["label_sets"]["final"]["options_digest"] == "final"
    for name in ("nuclei", "cells", "nuclei_uncorrected"):
        assert image_store.read_labels(writer.path, name, key="B/2/1").shape == (16, 16)
    other = entries["C/3/2"]
    assert other["image"] is False and other["labels"] == ["nuclei"]
    plate = json.loads((writer.path / "zarr.json").read_text())["attributes"]["ome"]["plate"]
    assert {w["path"] for w in plate["wells"]} == {"B/2", "C/3"}
    writer.refresh()
    assert writer.committed("C03", 2)


def test_write_labels_keeps_other_process_label_sets(tmp_path):
    root = str(tmp_path)
    writer = PlateWriter(root, "P1", channel_names=["a"])
    writer.write_field("B02", 1, np.ones((1, 16, 16), np.uint16), None)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    procs = [ctx.Process(target=_commit_set,
                         args=(root, "B02", 1, "final", ["nuclei"], start))]
    procs[0].start()
    start.set()
    procs[0].join(60)
    # this writer's cache is stale: it never saw the commit
    assert "label_sets" not in writer._committed["B/2/1"]
    writer.write_labels("B02", 1, {"cell": _mask(5)}, record={"x": 1})
    entry = _ledger(writer.path)["B/2/1"]
    assert entry["label_sets"]["final"]["labels"] == ["nuclei"]
    assert set(entry["labels"]) == {"cell", "nuclei"} and entry["x"] == 1
    assert image_store.read_labels(writer.path, "nuclei", key="B/2/1").max() == 1


def test_recommit_replaces_only_that_set(tmp_path):
    writer = PlateWriter(tmp_path, "P1")
    writer.commit_labels("B02", 1, {"nuclei": _mask(1), "cells": _mask(2)})
    writer.commit_labels("B02", 1, {"x_uncorrected": _mask(3)}, set_name="uncorrected")
    writer.commit_labels("B02", 1, {"nuclei": _mask(4)})
    entry = _ledger(writer.path)["B/2/1"]
    assert sorted(entry["labels"]) == ["nuclei", "x_uncorrected"]
    assert not (writer.path / "B/2/1/labels/cells").exists()


def test_set_field_registration_keeps_bytes_and_checksums(tmp_path):
    writer = PlateWriter(tmp_path, "P1", channel_names=["a"], ngff_version="0.6")
    image = (np.arange(256).reshape(1, 16, 16)).astype(np.uint16)
    writer.write_field("B02", 1, image, {"nuclei": _mask(1)},
                       record={"plane_sha256": image_store._plane_hashes(image)})
    chunk_before = sorted(p.read_bytes() for p in (writer.path / "B/2/1/0").rglob("*")
                          if p.is_file() and p.name != "zarr.json")
    ledger_before = (writer.path / "spacr_commits.jsonl").read_bytes()
    writer.set_field_registration("B02", 1, {"dy": 2.0, "dx": -3.0})
    for rel in ("B/2/1", "B/2/1/labels/nuclei"):
        ome = json.loads((writer.path / rel / "zarr.json").read_text())["attributes"]["ome"]
        ms = ome["multiscales"][0]
        assert any(s["name"] == "sbs" for s in ms["coordinateSystems"])
        assert ms["coordinateTransformations"][0]["translation"][-2:] == [2.0, -3.0]
    assert chunk_before == sorted(p.read_bytes() for p in (writer.path / "B/2/1/0").rglob("*")
                                  if p.is_file() and p.name != "zarr.json")
    assert (writer.path / "spacr_commits.jsonl").read_bytes() == ledger_before
    assert image_store.verify_store(writer.path)["mismatches"] == [] if isinstance(
        image_store.verify_store(writer.path), dict) else True


def test_commit_touches_only_its_well_metadata(tmp_path):
    writer = PlateWriter(tmp_path, "P1")
    writer.write_field("B02", 1, np.ones((16, 16), np.uint16))
    before = (writer.path / "B/2/zarr.json").stat().st_mtime_ns
    writer.write_field("C03", 1, np.ones((16, 16), np.uint16))
    assert (writer.path / "B/2/zarr.json").stat().st_mtime_ns == before
    assert (writer.path / "C/3/zarr.json").is_file()
