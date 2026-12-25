"""Sealing copies one part at a time and the sealed contents equal the parts.

A table sealed in one statement sorted and compared every row of a plate at
once (about 40 GB on PERISCOPE plates). The native table is now filled and
checked part by part.
"""
import os

import numpy as np
import pandas as pd
import pytest

from spacr import store, store_seal


def _frame(seed, n, extra=False):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        'object_key': np.arange(n, dtype=np.int64),
        'area': rng.random(n).astype(np.float32),
        'label': rng.integers(0, 9, n).astype(np.int32),
        'note': [f'n{seed}_{i}' for i in range(n)],
    })
    frame['extra'] = rng.random(n) if extra else np.nan
    if seed == 1:
        frame.loc[::3, 'extra'] = np.nan
        frame.loc[::4, 'note'] = None
    return frame


def _build(root):
    for i, (well, n, extra) in enumerate([('A1', 40, True), ('B2', 25, False),
                                          ('A10', 0, False), ('C3', 60, False)]):
        store.write_table(root, 'cells', _frame(i, n, extra), plate='p1', well=well)
    store.register(root, run={'run_id': 'r1', 'settings': {}})


def _all(root):
    with store.open(root) as handle:
        return handle.sql('SELECT * FROM cells')


class _Spy:
    """A catalog connection that records every statement."""

    def __init__(self, conn, log):
        self._conn, self._log = conn, log

    def execute(self, sql, *args, **kwargs):
        self._log.append(str(sql))
        return self._conn.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_sealed_contents_equal_the_parts_and_the_copy_runs_part_by_part(tmp_path, monkeypatch):
    root = str(tmp_path / 'm')
    _build(root)
    before = _all(root)
    log = []
    real = store._connect
    monkeypatch.setattr(store, '_connect', lambda *a, **k: _Spy(real(*a, **k), log))
    done = store_seal.seal(root)
    monkeypatch.undo()
    assert 'cells' in done['sealed'] and done['parts'] == 8
    after = _all(root)
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))
    inserts = [q for q in log if q.lstrip().startswith('INSERT INTO') and 'read_parquet' in q]
    assert len(inserts) == 6
    assert all(q.count('.parquet') == 1 for q in inserts)
    creates = [q for q in log if 'CREATE TABLE' in q and 'read_parquet' in q]
    assert len(creates) == 2 and all('WHERE filename =' in q for q in creates)
    assert not any('ORDER BY' in q and 'read_parquet' in q for q in log)


def test_nulls_and_empty_parts_survive_sealing(tmp_path):
    root = str(tmp_path / 'm')
    _build(root)
    before = _all(root)
    done = store_seal.seal(root)
    after = _all(root)
    assert after['note'].isna().sum() == before['note'].isna().sum() > 0
    assert len(after) == 125 and (after['well'] == 'A10').sum() == 0
