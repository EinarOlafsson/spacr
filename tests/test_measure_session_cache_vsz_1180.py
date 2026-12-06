"""Item 1180: the SQL session cache is bounded, so address space stays bounded.

Each cached session holds a live DuckDB database whose worker threads
reserve address space (about 3 GB of virtual size per database on duckdb
2.0 with 32 cores). The cache grew by one session per project for the life
of the process, so a long run reached hundreds of GB of virtual size and,
under the default overcommit setting, could no longer fork.

Item 1180b: duckdb 1.5.0 alone committed about 80 % of the machine's RAM per
live database (52 GB for the four cached sessions on a 16 GB runner), which
no cache size bounds; the floor is 1.5.1. The bounds below are well above
what 1.5.1 to 2.0 use and well below what 1.5.0 used on any runner with
8 GB of RAM or more.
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
        assert grown < 20, f'virtual size grew {grown:.1f} GB over 10 projects'
    finally:
        ms.forget_sessions()


def test_a_live_duckdb_database_does_not_reserve_the_machines_memory():
    duckdb = pytest.importorskip('duckdb')
    warm = duckdb.connect()
    warm.execute('SELECT 1').fetchall()
    baseline = _vmsize_gb()
    live = [duckdb.connect() for _ in range(3)]
    try:
        for conn in live:
            conn.execute('SELECT 1').fetchall()
        grown = _vmsize_gb() - baseline
        assert grown < 12, (
            f'three live DuckDB {duckdb.__version__} databases reserved '
            f'{grown:.1f} GB of virtual size')
    finally:
        for conn in live + [warm]:
            conn.close()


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
