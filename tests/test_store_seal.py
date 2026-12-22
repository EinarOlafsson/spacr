"""Sealing a store copies its tables into native tables of spacr.duckdb.

Maintainer decision (a), layout stage 3: a v2 run seals its store at the end;
readers attach the catalog only for the span of one read; a write unseals the
tables it touches first; the maintenance functions unseal first.
"""
import glob
import os

import duckdb
import numpy as np
import pandas as pd
import pytest

from spacr import store, store_seal


def _frame(seed, n=50, wells_offset=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        'object_key': np.arange(n, dtype=np.int64) + wells_offset,
        'cell_area': rng.random(n).astype(np.float32),
        'cell_label': rng.integers(0, 9, n).astype(np.int32),
        'cell_half': rng.random(n).astype(np.float16),
        'cell_note': [f'n{seed}_{i}' for i in range(n)],
    })


def _build(root, wells=('A1', 'B2', 'A10')):
    for i, well in enumerate(wells):
        store.write_table(root, 'cells', _frame(i, wells_offset=0),
                          plate='p1', well=well)
        store.write_table(root, 'nucleus', _frame(10 + i), plate='p1',
                          well=well)
    store.register(root, run={'run_id': 'r1', 'settings': {}})


def _read(root, table='cells'):
    with store.open(root) as handle:
        return handle.sql(f'SELECT * FROM {table}')


def _parts(root):
    return sorted(glob.glob(os.path.join(root, 'tables', '**', '*.parquet'),
                            recursive=True))


@pytest.fixture
def two(tmp_path):
    sealed, plain = str(tmp_path / 'sealed'), str(tmp_path / 'plain')
    _build(sealed)
    _build(plain)
    return sealed, plain


def test_seal_then_read_equals_unsealed_row_order_included(two):
    sealed, plain = two
    before = {t: _read(sealed, t) for t in ('cells', 'nucleus')}
    done = store_seal.seal(sealed)
    assert {'cells', 'nucleus'} <= set(done['sealed'])
    assert store_seal.is_sealed(sealed)
    assert _parts(sealed) == []
    for table, frame in before.items():
        after = _read(sealed, table)
        pd.testing.assert_frame_equal(after, frame)
        pd.testing.assert_frame_equal(after, _read(plain, table))


def test_open_reader_between_queries_does_not_block_a_resumed_run(two):
    sealed, _plain = two
    store_seal.seal(sealed)
    with store.open(sealed) as reader:
        first = reader.sql('SELECT count(*) AS n FROM cells')
        store.write_table(sealed, 'cells', _frame(7), plate='p1', well='C3')
        store.register(sealed, run={'run_id': 'r2', 'settings': {}})
    assert int(first['n'].iloc[0]) == 150
    assert len(_read(sealed)) == 200


def test_unseal_write_reseal_equals_never_sealed(two):
    sealed, plain = two
    store_seal.seal(sealed)
    for root in (sealed, plain):
        store.write_table(root, 'cells', _frame(5), plate='p1', well='B2')
        store.write_table(root, 'cells', _frame(6), plate='p1', well='D4')
        store.register(root, run={'run_id': 'r2', 'settings': {}})
    assert not store_seal.is_sealed(sealed) or 'cells' not in store_seal.sealed_tables(
        duckdb.connect(os.path.join(sealed, store.CATALOG), read_only=True))
    store_seal.seal(sealed)
    for table in ('cells', 'nucleus'):
        pd.testing.assert_frame_equal(_read(sealed, table), _read(plain, table))


def test_unseal_keeps_part_types_and_values(two):
    sealed, plain = two
    store_seal.seal(sealed)
    store_seal.unseal(sealed)
    assert not store_seal.is_sealed(sealed)
    assert len(_parts(sealed)) == len(_parts(plain))
    for table in ('cells', 'nucleus'):
        got, want = _read(sealed, table), _read(plain, table)
        pd.testing.assert_frame_equal(got, want)
        assert list(got.dtypes) == list(want.dtypes)


def test_maintenance_functions_unseal_first(two):
    sealed, plain = two
    store_seal.seal(sealed)
    assert sorted(store.snapshot_parts(sealed)) == sorted(store.snapshot_parts(plain))
    assert not store_seal.is_sealed(sealed)


def test_a_write_waiting_at_unseal_keeps_its_file_and_leaves_no_stray_part(two):
    sealed, plain = two
    store_seal.seal(sealed)
    for root in (sealed, plain):
        store.write_table(root, 'cells', _frame(5), plate='p1', well='B2')
        store.register(root, run={'run_id': 'r2', 'settings': {}})
    assert not [p for p in _parts(sealed) if '.sealed-' in p]
    cells = [p for p in _parts(plain) if '/cells' in p]
    assert len(_parts(sealed)) == len(cells)
    pd.testing.assert_frame_equal(_read(sealed), _read(plain))


def test_unsealed_parts_keep_their_arrow_schema(two):
    import pyarrow.parquet as pq
    sealed, plain = two
    store_seal.seal(sealed)
    store_seal.unseal(sealed)
    for a, b in zip(_parts(sealed), _parts(plain)):
        assert os.path.relpath(a, sealed) == os.path.relpath(b, plain)
        assert pq.read_schema(a).remove_metadata() == pq.read_schema(b).remove_metadata()
        assert pq.read_table(a).equals(pq.read_table(b))


def test_key_routed_queries_read_a_sealed_table(two):
    sealed, plain = two
    store_seal.seal(sealed)
    for where in (None, {'well': 'A1'}, "well = 'B2'"):
        frames = []
        for root in (sealed, plain):
            with store.open(root) as opened:
                frames.append(opened.query(where, table='cells'))
        pd.testing.assert_frame_equal(frames[0], frames[1])


def test_a_table_written_empty_is_still_a_table_after_sealing(tmp_path):
    """A table whose only well was written with no rows (an OPS well whose
    earlier exclusions were all cleared, item 43) stays readable as an
    empty table with its columns after a seal, and unseals and reseals as
    such, as it reads before sealing."""
    root = str(tmp_path / 'empty')
    store.write_table(root, 'cells', _frame(0), plate='p1', well='A1')
    store.write_table(root, 'cleared', _frame(1).iloc[:0], plate='p1', well='A1')
    store.register(root, run={'run_id': 'r1', 'settings': {}})
    before = _read(root, 'cleared')
    assert before.empty and list(before.columns)
    store_seal.seal(root)
    after = _read(root, 'cleared')
    assert after.empty and list(after.columns) == list(before.columns)
    assert 'cleared' in store_seal.unseal(root)
    pd.testing.assert_frame_equal(_read(root, 'cleared'), before)
    store_seal.seal(root)
    pd.testing.assert_frame_equal(_read(root, 'cleared'), after)


def test_sealed_tables_of_a_catalog_without_a_file_table_is_empty():
    conn = duckdb.connect()
    try:
        assert store_seal.sealed_tables(conn) == []
    finally:
        conn.close()


def test_a_copy_that_differs_from_its_view_refuses_the_seal_and_changes_nothing(
        two, monkeypatch):
    """The row check of the seal: a native copy that does not hold exactly
    the rows of the view raises, the transaction is rolled back, and the
    parts stay and read as before."""
    sealed, plain = two
    real = store._source

    def short(paths, *, uniform=False):
        return f"(SELECT * FROM {real(paths, uniform=uniform)} LIMIT 1)"

    monkeypatch.setattr(store, '_source', short)
    with pytest.raises(store.StoreError, match='nothing was changed'):
        store_seal.seal(sealed)
    monkeypatch.undo()
    assert not store_seal.is_sealed(sealed)
    assert len(_parts(sealed)) == len(_parts(plain))
    for table in ('cells', 'nucleus'):
        pd.testing.assert_frame_equal(_read(sealed, table), _read(plain, table))


def test_an_unseal_that_fails_before_its_commit_leaves_the_store_sealed(two, monkeypatch):
    sealed, plain = two
    store_seal.seal(sealed)

    def broken(*args, **kwargs):
        raise RuntimeError('views could not be rebuilt')

    monkeypatch.setattr(store, '_rebuild_views', broken)
    with pytest.raises(RuntimeError, match='views could not be rebuilt'):
        store_seal.unseal(sealed)
    monkeypatch.undo()
    assert store_seal.is_sealed(sealed)
    assert not glob.glob(os.path.join(sealed, '**', '*.unseal-tmp'), recursive=True)
    for table in ('cells', 'nucleus'):
        pd.testing.assert_frame_equal(_read(sealed, table), _read(plain, table))


def test_a_part_column_stored_as_null_unseals_as_null(tmp_path):
    """A part may store an all-missing column with the Arrow null type (pandas
    2.2 does for an all-None column). The DuckDB of the minimum-dependencies
    job reads such a column into the native table as INTEGER;
    unsealing gives the part its null column back (minimum-dependencies
    run 51112131151: 'Unsupported cast from int32 to null')."""
    import pyarrow as pa

    root = str(tmp_path / 'nulls')
    frame = _frame(0)
    frame['cell_missing'] = pd.Series([None] * len(frame), dtype=object)
    store.write_table(root, 'cells', frame, plate='p1', well='A1')
    store.register(root, run={'run_id': 'r1', 'settings': {}})
    import pyarrow.parquet as pq
    if not any(pa.types.is_null(f.type) for p in _parts(root)
               for f in pq.read_schema(p)):
        pytest.skip('this pandas writes an all-None column with a real type')
    before = _read(root)
    store_seal.seal(root)
    assert 'cells' in store_seal.unseal(root)
    assert any(pa.types.is_null(f.type) for p in _parts(root) for f in pq.read_schema(p))
    pd.testing.assert_frame_equal(_read(root), before)


def test_restored_column_refuses_values_in_a_null_column():
    import pyarrow as pa

    data = pa.table({'a': pa.array([1, None], pa.int32())})
    with pytest.raises(store.StoreError, match='stored as null'):
        store_seal._restored_column(data, pa.field('a', pa.null()))
    assert store_seal._restored_column(
        pa.table({'a': pa.array([None, None], pa.int32())}),
        pa.field('a', pa.null())).type == pa.null()
