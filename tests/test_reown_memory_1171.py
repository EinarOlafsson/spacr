"""Item 1171: the re-own's store pass holds one row group, not the well.

``spacr store reown-fields`` peaked at 43.8 GB RSS for one well (plate A
A1: about 1.6 M cells, the per-copy table 36 GB). Profiled per phase on
synthetic wells (evidence/reown_1171), the store stream grew with the
per-copy table (about 1.2 bytes of Arrow memory per byte of the file): the
well table was read with ``ParquetFile.iter_batches``, which keeps the
file's pages alive while the iterator lives. Since 1171 it is read one row
group at a time (:func:`spacr.store._row_group_blocks`), and so is the
written part for its row-major copy.

RATCHET: the blocks are the file's rows in order, never more than the
block size, and the Arrow memory a pass needs stays near one row group
however many row groups the file has; the chunk reader of the store stream
gives the same frames as a whole read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from spacr import ops_engine, store

_GROUP = 2048


def _well_table(path, groups, width=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = groups * _GROUP
    sites = np.repeat(np.arange(rows // 512), 512)
    data = {"site": sites, "label": np.tile(np.arange(1, 513), rows // 512)}
    for j in range(width):
        data[f"cell_f{j}"] = rng.standard_normal(rows).astype(np.float32)
    pq.write_table(pa.table(data), path, row_group_size=_GROUP,
                   compression="zstd")
    return pd.DataFrame(data)


def test_blocks_are_the_files_rows_in_order(tmp_path):
    path = str(tmp_path / "t.parquet")
    frame = _well_table(path, 3, width=5)
    blocks = list(store._row_group_blocks(pq.ParquetFile(path), 1000,
                                          ["label", "cell_f1"]))
    assert max(b.num_rows for b in blocks) <= 1000
    got = pa.concat_tables(blocks).to_pandas()
    pd.testing.assert_frame_equal(got, frame[["label", "cell_f1"]])


def _chunk_peak(destination, groups):
    path = ops_engine._ph_cells_path(destination, "A1")
    frame = _well_table(path, groups)
    sites = frame["site"].to_numpy(np.int64)
    labels = frame["label"].to_numpy(np.int64)
    del frame
    peak = 0
    for _offset, chunk in ops_engine._ph_cell_chunks(destination, "A1", path,
                                                     sites, labels):
        peak = max(peak, pa.total_allocated_bytes())
        del chunk
    return peak


def test_the_store_stream_holds_one_row_group_not_the_well(tmp_path):
    (tmp_path / "small").mkdir()
    (tmp_path / "large").mkdir()
    small = _chunk_peak(str(tmp_path / "small"), 2)
    large = _chunk_peak(str(tmp_path / "large"), 16)
    group_bytes = _GROUP * 200 * 4
    # 16 row groups, 13 MB of floats: a pass that kept the file's pages
    # held most of it; one row group at a time holds a few.
    assert large < 4 * group_bytes, large
    assert large < small + 2 * group_bytes, (small, large)


def test_the_store_streams_chunks_equal_a_whole_read(tmp_path):
    destination = str(tmp_path)
    path = ops_engine._ph_cells_path(destination, "A1")
    frame = _well_table(path, 3, width=4)
    sites = frame["site"].to_numpy(np.int64)
    labels = frame["label"].to_numpy(np.int64)
    chunks = list(ops_engine._ph_cell_chunks(destination, "A1", path, sites,
                                             labels))
    assert [int(c["site"].iloc[0]) for _o, c in chunks] == sorted(set(sites))
    assert all(c["site"].nunique() == 1 for _o, c in chunks)
    offsets = [o for o, _c in chunks]
    assert offsets == [0] + list(np.cumsum([len(c) for _o, c in chunks])[:-1])
    whole = pd.concat([c for _o, c in chunks], ignore_index=True)
    pd.testing.assert_frame_equal(whole, frame)
