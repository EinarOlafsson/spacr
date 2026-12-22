"""Item 821: analyze_recruitment reads only the columns it uses.

The RH recruitment merge (5.4 GB database, 326k cells, 1,118 columns) peaked at
25-30 GB because every column of four tables was read. The reader now takes a
column selection, and analyze_recruitment hands it one: keys, metadata, shape
(Zernike aside), the intensity summaries, object percentiles and the ring
statistics the ratios divide, plus any column a setting names.
"""
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import io as sio
from spacr import measurement_store as ms
from spacr import submodules
from spacr.settings import get_analyze_recruitment_default_settings

USED_STATS = ['mean_intensity', 'median_intensity', 'percentile_95', 'percentile_75',
              'periphery_mean', 'outside_mean', 'outside_percentile_75']
UNUSED_STATS = ['skew_intensity', 'maxima_count', 'homogeneity_distance_8', 'bin_0',
                'channel_1_Pearson_correlation', 'outside_percentile_5', 'blur',
                'centroid_weighted-0']
UNUSED_TEXTURE = [f'haralick_{i}' for i in range(40)]


def _table(name, n=6, channels=(0, 1, 2)):
    frame = pd.DataFrame({
        'object_label': np.arange(1, n + 1), 'plateID': 'plate1', 'rowID': 'r1',
        'columnID': 'c1', 'fieldID': 'f1', 'prcf': 'plate1_r1_c1_f1',
        'file_name': 'plate1_r1c1_1'})
    if name != 'cell':
        frame['cell_id'] = frame['object_label']
    values = {}
    for shape in ('area', 'solidity', 'distance_to_field_edge', 'equivalent_diameter_area',
                  'zernike_0', 'zernike_1'):
        values[f'{name}_{shape}'] = np.linspace(1, 2, n)
    for channel in channels:
        for stat in USED_STATS + UNUSED_STATS + UNUSED_TEXTURE:
            values[f'{name}_channel_{channel}_{stat}'] = np.linspace(1, 2, n) + channel
    return pd.concat([frame, pd.DataFrame(values)], axis=1)


TABLES = ('cell', 'nucleus', 'pathogen', 'cytoplasm')


def _expected(name, settings_named=()):
    frame = _table(name)
    keep = []
    for column in frame.columns:
        rest = column[len(name) + 1:] if column.startswith(name + '_') else None
        if rest is None:
            keep.append(column)
        elif not rest.startswith('channel_'):
            if not rest.startswith('zernike_') or column in settings_named:
                keep.append(column)
        elif rest.split('_', 2)[2] in USED_STATS or column in settings_named:
            keep.append(column)
    return keep


def test_the_selection_keeps_used_columns_and_drops_the_rest():
    settings = get_analyze_recruitment_default_settings({'src': '/nowhere'})
    select = submodules._recruitment_read_columns(settings)
    for name in TABLES:
        columns = list(_table(name).columns)
        kept = select(name, columns)
        assert kept == _expected(name)
        assert len(kept) < len(columns) / 4


def test_a_column_a_setting_names_is_read_whatever_its_family():
    settings = get_analyze_recruitment_default_settings({
        'src': '/nowhere', 'confounder_covariates': ['pathogen_zernike_1'],
        'panels': [{'name': 'p', 'value': 'pathogen_channel_2_skew_intensity'}],
        'background_filters': [{'channel': 1, 'statistic': 'outside_percentile_5',
                                'min_ratio': 1.2}]})
    select = submodules._recruitment_read_columns(settings)
    kept = select('pathogen', list(_table('pathogen').columns))
    assert 'pathogen_zernike_1' in kept and 'pathogen_zernike_0' not in kept
    assert 'pathogen_channel_2_skew_intensity' in kept
    assert 'pathogen_channel_1_skew_intensity' not in kept
    assert 'pathogen_channel_1_outside_percentile_5' in kept


def test_a_legacy_spelling_is_judged_by_its_canonical_name():
    settings = get_analyze_recruitment_default_settings({'src': '/nowhere'})
    select = submodules._recruitment_read_columns(settings)
    names = ['plateID', 'pathogen_channel_0_outside_75_percentile',
             'pathogen_channel_0_haralick_1']
    from spacr.schema import canonical_rename_plan
    if canonical_rename_plan(names).get(names[1]) != 'pathogen_channel_0_outside_percentile_75':
        pytest.skip('this release has no legacy outside-ring spelling')
    assert select('pathogen', names) == names[:2]


def _sqlite_db(tmp_path):
    db = tmp_path / 'measurements' / 'measurements.db'
    db.parent.mkdir(parents=True)
    with sqlite3.connect(db) as conn:
        for name in TABLES:
            _table(name).to_sql(name, conn, index=False)
    return str(db)


def _store_db(tmp_path):
    db = tmp_path / 'measurements' / 'measurements.db'
    ms.ensure_store(db)
    for name in TABLES:
        frame = _table(name)
        frame['prcfo'] = frame['prcf'] + '_o' + frame['object_label'].astype(str)
        ms.write_rows(str(db.parent), name, frame, run_id='run')
    return str(db)


@pytest.mark.parametrize('make', [_sqlite_db, _store_db], ids=['sqlite', 'store'])
def test_the_reader_brings_only_the_selected_columns_into_memory(tmp_path, make, monkeypatch):
    db = make(tmp_path)
    settings = get_analyze_recruitment_default_settings({'src': str(tmp_path)})
    select = submodules._recruitment_read_columns(settings)
    asked = {}

    def spy(table, names):
        asked[table] = list(names)
        return select(table, names)

    try:
        merged, frames = sio._read_and_merge_data(
            [db], list(TABLES), nuclei_limit=None, pathogen_limit=None, columns=spy)
        full, _ = sio._read_and_merge_data(
            [db], list(TABLES), nuclei_limit=None, pathogen_limit=None)
    finally:
        ms.forget_sessions()
    assert set(asked) == set(TABLES)
    for name, frame in zip(('cell', 'cytoplasm', 'nucleus', 'pathogen'), frames):
        unused = [c for c in _table(name).columns if c not in _expected(name)]
        assert not set(unused) & set(frame.columns), name
        assert set(_expected(name)) - {'prcfo'} <= set(frame.columns) | {'object_label'}, name
    assert len(merged) == len(full) == 6
    shared = [c for c in merged.columns if c in full.columns]
    assert len(shared) == len(merged.columns)
    pd.testing.assert_frame_equal(merged[shared], full[shared], check_like=True)
    for column in ('pathogen_channel_2_mean_intensity', 'cytoplasm_channel_2_mean_intensity',
                   'cell_channel_2_percentile_95', 'pathogen_channel_2_outside_percentile_75'):
        assert column in merged.columns
    assert 'pathogen_channel_2_haralick_3' in full.columns
    assert 'pathogen_channel_2_haralick_3' not in merged.columns


def test_analyze_recruitment_hands_the_reader_its_selection(tmp_path, monkeypatch):
    seen = {}

    def fake(locs, tables, **kwargs):
        seen.update(kwargs)
        raise RuntimeError('stop after the read')

    monkeypatch.setattr(sio, '_read_and_merge_data', fake)
    with pytest.raises(RuntimeError, match='stop after the read'):
        submodules.analyze_recruitment({'src': str(tmp_path), 'plot': False})
    select = seen['columns']
    assert select('pathogen', list(_table('pathogen').columns)) == _expected('pathogen')
