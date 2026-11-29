"""Graph builder: saving an annotated table works on store projects (1083)."""
import copy
import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")

from spacr import store
from spacr.condition_annotations import (
    AnnotationError, apply_conditions, new_definition, saved_table_annotation,
    save_annotated_table, source_context)


def _frame():
    return pd.DataFrame({
        'plateID': ['p1'] * 6, 'wellID': ['A1', 'A1', 'A2', 'B1', 'B1', 'B2'],
        'object_label': [1, 2, 3, 4, 5, 6],
        'area': [1.5, 2.5, np.nan, 4.0, 5.5, 6.0],
        'gene': ['a', 'b', 'c', 'd', 'e', 'f']})


def _annotated(path, table):
    base = _frame()
    source = source_context(path, table)
    definition = new_definition(base, source, column='treatment')
    definition['conditions'] = [dict(name='treated', metadata_column='wellID', include='^A',
                                     exclude='', manual_rows=[])]
    return apply_conditions(base, definition, source), definition, source


@pytest.fixture
def project(tmp_path):
    folder = str(tmp_path / 'proj')
    frame = _frame()
    store.write_table(folder, 'cell', frame.assign(plate='p1', well='A1'), plate='p1', well='A1')
    store.register(folder)
    return folder


def _read(path, name):
    with store.open(path, verify='none') as opened:
        return opened.sql(f'SELECT * FROM "{name}"')


def test_save_into_store_reads_back_identical(project):
    frame, definition, source = _annotated(project, 'cell')
    assert save_annotated_table(project, 'cell_annotated', frame, definition, source) == 'cell_annotated'
    back = _read(project, 'cell_annotated')
    expected = frame
    assert list(back.columns) == list(expected.columns)
    for column in expected.columns:
        assert back[column].fillna('').tolist() == expected[column].fillna('').tolist(), column
    assert back['object_label'].dtype.kind in 'iu'
    assert back['area'].dtype.kind == 'f'
    assert saved_table_annotation(project, 'cell_annotated', back) is not None


def test_store_refuses_existing_name(project):
    frame, definition, source = _annotated(project, 'cell')
    save_annotated_table(project, 'again', frame, definition, source)
    with pytest.raises(AnnotationError, match='already exists'):
        save_annotated_table(project, 'again', frame, definition, source)
    with pytest.raises(AnnotationError, match='already exists'):
        save_annotated_table(project, 'cell', frame, definition, source)


def test_legacy_sqlite_still_works(tmp_path):
    path = str(tmp_path / 'measurements.db')
    with sqlite3.connect(path) as db:
        _frame().to_sql('cell', db, index=False)
    frame, definition, source = _annotated(path, 'cell')
    assert save_annotated_table(path, 'cell_annotated', frame, definition, source) == 'cell_annotated'
    with sqlite3.connect(path) as db:
        back = pd.read_sql_query('SELECT * FROM cell_annotated', db)
    assert back['treatment'].fillna('').tolist() == frame['treatment'].fillna('').tolist()
