"""Item 1180: the SQL session cache is bounded, so address space stays bounded.

Each cached session holds a DuckDB database whose worker threads reserve
about 70 MB of virtual size apiece (about 11 GB per session on 32 cores).
The cache grew by one session per project for the life of the process, so a
long run reached hundreds of GB of virtual size and, under the default
overcommit setting, could no longer fork.
"""
import numpy as np
import pandas as pd
import pytest

from spacr import measurement_store as ms


def _vmsize_gb():
    with open('/proc/self/status') as handle:
        for line in handle:
            if line.startswith('VmSize'):
                return int(line.split()[1]) / 2 ** 20
    pytest.skip('no /proc/self/status')


def _project(root, name):
    db = root / name / 'measurements' / 'measurements.db'
    ms.ensure_store(db)
    frame = pd.DataFrame({
        'object_label': np.arange(1, 4), 'plateID': 'plate1', 'rowID': 'r1',
        'columnID': 'c1', 'fieldID': 'f1', 'prcf': 'plate1_r1_c1_f1',
        'file_name': 'plate1_r1c1_1',
        'cell_area': np.linspace(100.0, 900.0, 3)})
    frame['prcfo'] = frame['prcf'] + '_o' + frame['object_label'].astype(str)
    with ms.field_packet() as packet:
        ms.append(db, 'cell', frame)
    ms.spool_field(db, 'plate1_r1c1_1.npy', packet, ticket='t1', run_id='run')
    ms.compact(db, run_id='run', settings={})
    return db


def test_many_projects_keep_a_bounded_cache_and_unchanged_results(tmp_path):
    ms.forget_sessions()
    try:
        databases = [_project(tmp_path, f'p{i}') for i in range(ms.SESSION_CACHE_LIMIT + 6)]
        baseline = _vmsize_gb()
        for db in databases:
            with ms.connect(db) as conn:
                rows = conn.execute(
                    'SELECT cell_area FROM cell ORDER BY cell_area').fetchall()
            conn.close()
            assert [r[0] for r in rows] == [100.0, 500.0, 900.0]
            assert len(ms._SESSIONS) <= ms.SESSION_CACHE_LIMIT
        again = ms.connect(databases[0])
        assert again.execute('SELECT count(*) FROM cell').fetchone()[0] == 3
        again.close()
        grown = _vmsize_gb() - baseline
        assert grown < 50, f'virtual size grew {grown:.1f} GB over 10 projects'
    finally:
        ms.forget_sessions()


def test_a_trimmed_session_still_works_for_the_connection_holding_it(tmp_path):
    ms.forget_sessions()
    try:
        first = _project(tmp_path, 'first')
        conn = ms.connect(first)
        for i in range(ms.SESSION_CACHE_LIMIT + 2):
            other = ms.connect(_project(tmp_path, f'other{i}'))
            other.execute('SELECT count(*) FROM cell').fetchone()
            other.close()
        assert conn.execute('SELECT count(*) FROM cell').fetchone()[0] == 3
        conn.close()
    finally:
        ms.forget_sessions()
