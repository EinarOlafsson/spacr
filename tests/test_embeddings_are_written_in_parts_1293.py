"""Item 1293: embed_project writes vectors in parts, continues a stopped run and reads each field once per block.

A small fake encoder on the CPU, crop pools cut from synthetic fields; no downloads, no GPU.
The old way (every vector of a well in memory, written in one piece) is kept here as ``_old_embed``
so the new store table can be compared with it value by value.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from spacr import crop_store
from spacr import embedder as E
from spacr import store

FIELD_CELLS = 30


def _project(root, n_cells=70, wells=("B03",), n_planes=3):
    """Committed cell crops: ``FIELD_CELLS`` cells per field, several fields per well."""
    from spacr.crop_store import CropPoolWriter, cut_crops

    rng = np.random.default_rng(0)
    for well in wells:
        writer = CropPoolWriter(root, "P1", well, "cell", n_planes, crops_per_shard=16)
        for field, first in enumerate(range(0, n_cells, FIELD_CELLS), start=1):
            count = min(FIELD_CELLS, n_cells - first)
            image = rng.integers(0, 4000, (n_planes, 10 * count // 10 + 12, 12 * 10 + 4)).astype(np.uint16)
            labels = np.zeros(image.shape[1:], np.int32)
            for k in range(count):
                y, x = (k // 10) * 10 + 1, (k % 10) * 12 + 1
                labels[y:y + 6 + k % 3, x:x + 7] = k + 1
            writer.add(cut_crops(image, labels, margin=1), field=field)
        writer.commit()
    return root


def _encoder(stack):
    """A stand-in DINOv3: per-plane means and maxima of each crop."""
    return np.concatenate([stack.mean(axis=(1, 2)), stack.max(axis=(1, 2))], axis=1)


def _wide(stack):
    """A stand-in with 4,096 numbers per cell (the shape of the problem, scaled down)."""
    base = np.concatenate([stack.mean(axis=(1, 2)), stack.max(axis=(1, 2))], axis=1)
    return np.tile(base, (1, 4096 // base.shape[1] + 1))[:, :4096].astype(np.float32)


CHOICE = E.EmbedderChoice("dinov3", channels=(0, 2))


def _tables(root):
    """Every parquet part of the embedding table, as Arrow tables by well."""
    import pyarrow.parquet as pq

    found = {}
    for path in sorted((Path(root) / "tables" / "embedding_dinov3").glob("plate=*/well=*/*.parquet")):
        found[path.parent.name] = pq.read_table(path)
    return found


def _record(root):
    record = E.read_embedding_record(root, "dinov3")
    return record and {k: v for k, v in record.items()
                       if k not in ("written_at", "store", "embedded_wells", "skipped_wells")}


def _old_embed(project, choice, store, encoder, chunk, policy=None):
    """The old embed_project: all vectors of a well in memory, one write_embedding_table per well."""
    spec = E.embedder_spec(choice, project)
    rows = crop_store.committed_rows(project)
    run = encoder
    policy = E._resolved_policy(choice, spec, run, E.InputPolicy.from_any(policy) or E.default_input_policy(choice, spec))
    stack = E._policy_stack(project, rows, choice, spec, run, policy, context=True)
    spec = E._stack_spec(stack, spec, run, None)
    wells = {}
    for i, row in enumerate(rows):
        wells.setdefault((str(row["plate"]), str(row["well"])), []).append(i)
    for (_p, _w), members in sorted(wells.items()):
        result, sizes = E._encode_rows(stack, members, spec, run, chunk)
        keys = E._row_keys([rows[i] for i in members])
        for name in E._SIZE_NAMES:
            keys[name] = np.asarray([s[name] for s in sizes], dtype=np.int32)
        E.write_embedding_table(store, choice, result, keys, input_policy=policy, context=True,
                                crop_geometries=sorted({str(rows[i]["geometry"]) for i in members
                                                    if not crop_store._missing(rows[i].get("geometry"))}))


@pytest.fixture
def small_blocks(monkeypatch):
    monkeypatch.setattr(E, "EMBED_BLOCK_CELLS", 16)


def test_the_new_table_equals_the_old_one(tmp_path, small_blocks):
    project = _project(tmp_path / "project", n_cells=70, wells=("B03", "B04"))
    E.embed_project(project, CHOICE, store=tmp_path / "new", encoder=_encoder, chunk=5)
    _old_embed(project, CHOICE, tmp_path / "old", _encoder, 5)
    new, old = _tables(tmp_path / "new"), _tables(tmp_path / "old")
    assert sorted(new) == sorted(old) == ["well=B03", "well=B04"]
    for name in new:
        assert new[name].num_rows == 70
        assert new[name].schema.equals(old[name].schema), (new[name].schema, old[name].schema)
        assert new[name].equals(old[name])
    assert _record(tmp_path / "new") == _record(tmp_path / "old")
    assert not (tmp_path / "new" / "embeddings" / "_parts").exists()


def test_a_run_that_is_killed_continues_where_it_stopped(tmp_path, small_blocks):
    project = _project(tmp_path / "project", n_cells=70)
    store = tmp_path / "store"
    script = tmp_path / "killed_run.py"
    script.write_text("\n".join([
        "import os, signal", "import numpy as np", "from spacr import embedder as E",
        "E.EMBED_BLOCK_CELLS = 16", "calls = []", "def encoder(stack):", "    calls.append(len(stack))",
        "    if len(calls) == 6:  # in the second block (two stains a batch, two batches a block): really killed, nothing is cleaned up",
        "        os.kill(os.getpid(), signal.SIGKILL)",
        "    return np.concatenate([stack.mean(axis=(1, 2)), stack.max(axis=(1, 2))], axis=1)",
        f"E.embed_project({str(project)!r}, E.EmbedderChoice('dinov3', channels=(0, 2)), "
        f"store={str(store)!r}, encoder=encoder, chunk=8)"]))
    env = dict(os.environ, PYTHONPATH=str(Path(E.__file__).parents[1]), OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, timeout=600)
    assert done.returncode == -signal.SIGKILL, done.stderr.decode()[-2000:]
    folder = store / "embeddings" / "_parts" / "embedding_dinov3" / "P1__B03"
    assert len(list(folder.glob("values-*.npy"))) == 1            # block 0 is whole, block 1 never finished
    # a reader sees nothing finished: no record, no table of the well
    assert E.read_embedding_record(store, "dinov3") is None and _tables(store) == {}

    # other settings, weights, cells or policy never continue from these parts
    def weighted(stack):
        return _encoder(stack)
    weighted.weights = {"sha256": "ab" * 32}
    other_cells = _project(tmp_path / "project2", n_cells=71)
    for what, kwargs in {
            "choice": dict(project=project, choice=E.EmbedderChoice("dinov3", channels=(0, 1)), encoder=_encoder),
            "policy": dict(project=project, choice=CHOICE, encoder=_encoder, input_policy=E.InputPolicy("pad_square", size=16)),
            "weights": dict(project=project, choice=CHOICE, encoder=weighted),
            "cells": dict(project=other_cells, choice=CHOICE, encoder=_encoder),
            "block": dict(project=project, choice=CHOICE, encoder=_encoder, chunk=20)}.items():
        with pytest.raises(E.EmbedderError, match="never continues from them") as err:
            E.embed_project(store=store, **{"chunk": 8, **kwargs})
        assert what in str(err.value) or what == "choice" or what == "policy" or what == "block" or what == "cells"
    assert len(list(folder.glob("values-*.npy"))) == 1            # the refusals left the parts alone

    seen = []
    def counting(stack):
        seen.append(len(stack))
        return _encoder(stack)
    record = E.embed_project(project, CHOICE, store=store, encoder=counting, chunk=8)
    assert record["embedded_wells"] == ["P1/B03"]
    assert sum(seen) == 2 * (70 - 16)                             # two stains; block 0 was not made again
    E.embed_project(project, CHOICE, store=tmp_path / "whole", encoder=_encoder, chunk=8)
    assert _tables(store)["well=B03"].equals(_tables(tmp_path / "whole")["well=B03"])
    assert _record(store) == _record(tmp_path / "whole")
    assert not folder.exists()


def test_a_failed_well_is_not_visible_as_finished(tmp_path, small_blocks):
    project = _project(tmp_path / "project", n_cells=70)
    calls = []

    def breaking(stack):
        calls.append(1)
        if len(calls) == 12:
            raise RuntimeError("stopped")
        return _encoder(stack)

    with pytest.raises(RuntimeError):
        E.embed_project(project, CHOICE, store=tmp_path / "store", encoder=breaking, chunk=8)
    assert E.read_embedding_record(tmp_path / "store", "dinov3") is None
    assert _tables(tmp_path / "store") == {}


def test_each_field_is_opened_once_per_block(tmp_path, small_blocks, monkeypatch):
    project = _project(tmp_path / "project", n_cells=70)
    rows = crop_store.committed_rows(project)
    choice = E.EmbedderChoice("dinov3", channels=(0, 2), channel_scale=(4000.0, 4000.0))
    calls = []
    real = crop_store.read_crops

    def counting(proj, some, **kwargs):
        calls.append([(r["crop_store"], r["crop_array"]) for r in some])
        return real(proj, some, **kwargs)

    monkeypatch.setattr(crop_store, "read_crops", counting)
    E.embed_project(project, choice, store=tmp_path / "store", encoder=_encoder, chunk=4)
    blocks = [c for c in calls if len(c) > 1]
    assert [len(c) for c in blocks] == [16, 16, 16, 16, 6]        # one read per block of 16 cells, not per 4
    assert sum(len(set(c)) for c in blocks) == sum(len(set(map(lambda r: (r["crop_store"], r["crop_array"]), rows[i:i + 16])))
                                                  for i in range(0, 70, 16))
    assert len(blocks) == math.ceil(70 / 16) < math.ceil(70 / 4)


def _peak(tmp_path, n_cells, monkeypatch):
    project = _project(tmp_path / f"p{n_cells}", n_cells=n_cells)
    monkeypatch.setattr(E, "EMBED_BLOCK_CELLS", 50)
    # the store writer holds one row group (at least 1,024 rows, 64 MB at most): make it small here
    monkeypatch.setattr(store, "_row_group_rows", lambda schema, requested=None: 40)
    choice = E.EmbedderChoice("dinov3", channels=(0, 2), channel_scale=(4000.0, 4000.0))
    tracemalloc.start()
    E.embed_project(project, choice, store=tmp_path / f"s{n_cells}", encoder=_wide, chunk=25,
                    input_policy=E.InputPolicy("resize_square", size=16))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_peak_memory_does_not_grow_with_the_cells(tmp_path, monkeypatch):
    _peak(tmp_path, 40, monkeypatch)                             # first call loads modules
    small, large = _peak(tmp_path, 100, monkeypatch), _peak(tmp_path, 400, monkeypatch)
    one_vector = 4096 * 4
    grown = (large - small) / 300                                # bytes of peak per added cell
    print("peak bytes", small, large, "per added cell", grown, "one vector", one_vector)
    # what remains is the crop index rows (about 3 KB a cell); the old path added 2 to 3 vectors a cell
    assert grown < 0.6 * one_vector, (small, large)
    assert large < 1.3 * small, (small, large)
