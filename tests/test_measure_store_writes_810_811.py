"""Items 810 and 811: Measure's bulk writes and the measurement join keys.

810 (bulk writes): measurements no longer go to SQLite row by row; each field's
rows are spooled as one Parquet part per table and compacted per well. The
hot spot left was parsing every ``prcfo`` whole for its integer
``object_key``; each distinct field part and object part is now parsed once.
811 (join keys): every object table is written sorted by ``object_key`` with a
narrow key table beside it, which is what the store joins and looks up on.
"""
import os

import numpy as np
import pandas as pd
import pytest

from spacr import measurement_store as ms
from spacr import schema, store
from spacr.measure import _measure_object_keys
from spacr.ops_run_infra import integer_cell_key


def _one_by_one(prcfo):
    """The keys as they were computed before item 810: one whole parse per key."""
    out = np.empty(len(prcfo), dtype=np.int64)
    for position, text in enumerate(prcfo):
        try:
            parsed = schema.parse_prcfo(text)
            out[position] = int(integer_cell_key(
                int(str(parsed.rowID)[1:]), int(str(parsed.columnID)[1:]),
                int(str(parsed.fieldID)[1:]),
                int(schema.object_index(parsed.objectID)))[()])
        except Exception:
            out[position] = 2 ** 62 + position
    return out


ODD_KEYS = ['plate1_r1_c1_f1_o1', 'plate1_r2_c12_f3_o77', ' plate1_r2_c12_f3_o78 ',
            'plate1_r1_c1_f2_nucleus7', 'plate1_r1_c1_f2_pathogen3',
            'plate1_r1_c1_f2_t3_o7', 'bad', '', None, 5, 'plate1_r1_c1_f1_oxy',
            'plate1_r99_c1_f1_o1', 'plate1_r1_c1_f1_o2000000', 'plate1_rA_c1_f1_o1',
            'plate1_r1_c1_f1_7', 'x_y_z_w_o1', 'plate1_r1_c1_f1_o-3',
            'plate1_r1_c1_f16777216_o1', 'pl_ate_r1_c1_f1_o1', 'plate1_r1_c1_f1_o001']


def test_object_keys_equal_one_parse_per_key_on_odd_keys():
    assert np.array_equal(_measure_object_keys(ODD_KEYS), _one_by_one(ODD_KEYS))


def test_object_keys_equal_one_parse_per_key_on_many_fields():
    rng = np.random.default_rng(3)
    keys = [f'plate{p}_r{r}_c{c}_f{f}_o{o}' for p, r, c, f, o in zip(
        rng.integers(1, 3, 5000), rng.integers(1, 17, 5000), rng.integers(1, 25, 5000),
        rng.integers(1, 400, 5000), rng.integers(1, 3000, 5000))]
    keys[17] = 'not a key'
    got = _measure_object_keys(keys)
    assert np.array_equal(got, _one_by_one(keys))
    assert got[17] == 2 ** 62 + 17


def _field(table, field, n):
    column = f'c{1 + field % 2}'
    frame = pd.DataFrame({
        'object_label': np.arange(n, 0, -1), 'plateID': 'plate1', 'rowID': 'r1',
        'columnID': column, 'fieldID': f'f{field}', 'prcf': f'plate1_r1_{column}_f{field}',
        'file_name': f'plate1_r1{column}_{field}'})
    frame['prcfo'] = frame['prcf'] + '_o' + frame['object_label'].astype(str)
    if table != 'cell':
        frame['cell_id'] = frame['object_label']
    frame[f'{table}_area'] = frame['object_label'] * 10.0 + field
    return frame


def test_object_tables_are_stored_in_join_key_order_with_a_key_table(tmp_path):
    db = tmp_path / 'measurements' / 'measurements.db'
    ms.ensure_store(db)
    try:
        for field in (3, 1, 4, 2):
            with ms.field_packet() as packet:
                for table in ('cell', 'nucleus', 'cytoplasm'):
                    ms.append(db, table, _field(table, field, 5))
            ms.spool_field(db, f'plate1_r1c{1 + field % 2}_{field}.npy', packet,
                           ticket=f't{field}', run_id='run')
        ms.compact(db, run_id='run')
        project = os.path.dirname(str(db))
        with store.open(project) as opened:
            for table in ('cell', 'nucleus', 'cytoplasm'):
                rows = opened.sql(f'SELECT well, object_key FROM {table}')
                for _well, part in rows.groupby('well'):
                    keys = part['object_key'].to_numpy()
                    assert np.all(np.diff(keys) > 0), table
                assert store._keys_name(table) in opened._views
            joined = opened.sql(
                'SELECT c.prcfo, c.cell_area, n.nucleus_area, y.cytoplasm_area FROM cell c '
                'JOIN nucleus n USING (object_key) JOIN cytoplasm y USING (object_key) '
                'ORDER BY c.prcfo')
        assert len(joined) == 20
        assert (joined['cell_area'] == joined['nucleus_area']).all()
        assert (joined['cell_area'] == joined['cytoplasm_area']).all()
    finally:
        ms.forget_sessions()
