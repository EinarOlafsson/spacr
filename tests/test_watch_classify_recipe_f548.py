"""A watched CV inference run uses one model and collects each field once."""
from __future__ import annotations

from tests import store_sql
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import tifffile

from spacr import core
from tests.test_watch_folder_and_analyse import _name, real_pipeline
from tests.test_watch_pipeline_resume_f548 import _bytes, _settings


def _arrive(folder, well, value):
    for channel in (1, 2):
        tifffile.imwrite(folder / _name(well, channel),
                         np.full((8, 8), value + channel - 1, np.uint16))


def _recipe(folder, model, **extra):
    path = folder / 'classify.json'
    values = {'classifier_family': 'cv', 'model_path': str(model),
              'train': False, 'test': False,
              'generate_training_dataset': False,
              'apply_model_to_dataset': True, 'crop_source': 'merged',
              'extract_channels': [0], 'cell_mask_dim': 1, **extra}
    path.write_text(json.dumps(values), encoding="utf-8")
    return {**_settings(folder, 'mask_measure_classify'),
            'watch_classify_settings': str(path)}


def _predictions(database):
    with store_sql.connect(database) as connection:
        return sorted(connection.execute(
            'SELECT prcfo, value, pred, cv_predictions FROM png_list').fetchall())


@pytest.fixture
def adapter(monkeypatch):
    from spacr import deep_spacr, measure

    calls = []
    hooks = []

    def masks(settings):
        folder = Path(settings['src'])
        value = int(tifffile.imread(sorted(folder.glob('*.tif'))[0])[0, 0])
        merged = folder / 'merged'
        merged.mkdir()
        np.save(merged / (folder.name + '.npy'),
                np.full((8, 8, 2), value, np.float32))

    def measurements(settings):
        merged = Path(settings['src'])
        folder = merged.parent
        value = int(np.load(next(merged.glob('*.npy')))[0, 0, 0])
        output = folder / 'measurements'
        output.mkdir()
        with store_sql.connect(output / 'measurements.db') as connection:
            connection.execute('CREATE TABLE png_list (prcfo TEXT PRIMARY KEY, value REAL)')
            connection.execute('INSERT INTO png_list VALUES (?, ?)',
                               (folder.name, value))

    def infer(settings):
        model = Path(settings['model_path'])
        calls.append((model, json.loads(json.dumps(settings))))
        threshold = float(model.read_text(encoding="utf-8"))
        database = Path(settings['src']) / 'measurements' / 'measurements.db'
        with store_sql.connect(database) as connection:
            connection.execute('ALTER TABLE png_list ADD COLUMN pred REAL')
            connection.execute('ALTER TABLE png_list ADD COLUMN cv_predictions INTEGER')
            connection.execute('UPDATE png_list SET pred = value / 10, '
                               'cv_predictions = value >= ?', (threshold,))
        for hook in hooks:
            hook(settings)

    monkeypatch.setattr(core, 'preprocess_generate_masks', masks)
    monkeypatch.setattr(measure, 'measure_crop', measurements)
    monkeypatch.setattr(deep_spacr, 'deep_spacr', infer)
    return masks, measurements, calls, hooks


def test_watched_predictions_match_the_same_per_field_batch_pipeline(tmp_path, adapter):
    masks, measurements, calls, _hooks = adapter
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    watched = tmp_path / 'watched'
    watched.mkdir()
    _arrive(watched, 'A01', 1)
    _arrive(watched, 'A02', 3)
    settings = _recipe(watched, model)

    result = core._watch_folder_and_analyse(settings)
    assert len(result['done']) == 2
    combined = _predictions(watched / 'spacr_watch/measurements/measurements.db')

    from spacr.classify import classify

    batch = []
    saved = json.loads(Path(settings['watch_classify_settings']).read_text(encoding="utf-8"))
    for well in ('A01', 'A02'):
        field = tmp_path / ('batch_' + well)
        field.mkdir()
        for channel in (1, 2):
            shutil.copy2(watched / _name(well, channel), field / _name(well, channel))
        masks({'src': str(field)})
        measurements({'src': str(field / 'merged')})
        classify({**saved, 'src': str(field)})
        batch.extend(_predictions(field / 'measurements/measurements.db'))

    assert sorted((row[1:] for row in combined)) == sorted(row[1:] for row in batch)
    assert [row[3] for row in combined] == [0, 1]
    assert all(str(model_path).startswith(str(watched / 'spacr_watch'))
               for model_path, _settings_used in calls[:2])


def test_model_and_recipe_are_frozen_until_resume(tmp_path, adapter):
    _masks, _measurements, calls, hooks = adapter
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    _arrive(tmp_path, 'A01', 1)
    _arrive(tmp_path, 'A02', 3)
    settings = _recipe(tmp_path, model, n_top_examples=1)

    def change_sources(_applied):
        if len(calls) == 1:
            model.write_text('4', encoding="utf-8")
            _recipe(tmp_path, model, n_top_examples=9)

    hooks.append(change_sources)
    result = core._watch_folder_and_analyse(settings)
    assert len(result['done']) == 2
    assert _predictions(tmp_path / 'spacr_watch/measurements/measurements.db')[-1][3] == 1
    assert calls[0][0] == calls[1][0]
    assert calls[0][1]['n_top_examples'] == calls[1][1]['n_top_examples'] == 1
    _arrive(tmp_path, 'A03', 5)
    before = _bytes(tmp_path)
    with pytest.raises(ValueError, match='Classify settings or model differ'):
        core._watch_folder_and_analyse(settings)
    assert _bytes(tmp_path) == before


@pytest.mark.parametrize('change', [
    {'classifier_family': 'ml'}, {'train': True}, {'test': True},
    {'generate_training_dataset': True}, {'apply_model_to_dataset': False},
    {'crop_source': 'png'},
])
def test_training_and_unstable_crop_recipes_are_refused_before_output(tmp_path,
                                                                    change):
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    _arrive(tmp_path, 'A01', 1)
    settings = _recipe(tmp_path, model, **change)
    before = _bytes(tmp_path)
    with pytest.raises(ValueError, match='live Classify requires'):
        core._watch_folder_and_analyse(settings)
    assert _bytes(tmp_path) == before


def test_no_predictions_means_the_field_is_not_collected(tmp_path, adapter,
                                                        monkeypatch):
    from spacr import deep_spacr

    monkeypatch.setattr(deep_spacr, 'deep_spacr', lambda _settings: None)
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    _arrive(tmp_path, 'A01', 1)
    settings = _recipe(tmp_path, model)
    result = core._watch_folder_and_analyse(settings)
    assert result['failed'] == ['plate1_A01_0001_001']
    assert not (tmp_path / 'spacr_watch/measurements/measurements.db').exists()


def test_empty_prediction_columns_do_not_count_as_classification(tmp_path, adapter,
                                                                 monkeypatch):
    from spacr import deep_spacr

    def empty_predictions(settings):
        database = Path(settings['src']) / 'measurements' / 'measurements.db'
        with store_sql.connect(database) as connection:
            connection.execute('ALTER TABLE png_list ADD COLUMN pred REAL')
            connection.execute('ALTER TABLE png_list ADD COLUMN cv_predictions INTEGER')

    monkeypatch.setattr(deep_spacr, 'deep_spacr', empty_predictions)
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    _arrive(tmp_path, 'A01', 1)
    result = core._watch_folder_and_analyse(_recipe(tmp_path, model))
    assert result['failed'] == ['plate1_A01_0001_001']
    assert not (tmp_path / 'spacr_watch/measurements/measurements.db').exists()


def test_real_mask_and_measure_predictions_match_batch_size_one(
        tmp_path, real_pipeline, monkeypatch):
    from spacr import deep_spacr
    from spacr.measure import measure_crop
    from tests.test_watch_folder_and_analyse import MASK, MEASURE, _channels, _rows

    def infer(settings):
        database = Path(settings['src']) / 'measurements' / 'measurements.db'
        with store_sql.connect(database) as connection:
            connection.execute('ALTER TABLE png_list ADD COLUMN pred REAL')
            connection.execute('ALTER TABLE png_list ADD COLUMN cv_predictions INTEGER')
            keys = [row[0] for row in connection.execute('SELECT prcfo FROM png_list')]
            for key in keys:
                score = (sum(key.encode('utf-8')) % 10) / 10
                connection.execute('UPDATE png_list SET pred = ?, '
                                   'cv_predictions = ? WHERE prcfo = ?',
                                   (score, int(score >= 0.5), key))

    monkeypatch.setattr(deep_spacr, 'deep_spacr', infer)
    source = tmp_path / 'source'
    source.mkdir()
    for shift, well in enumerate(('A01', 'A02')):
        for channel, image in enumerate(_channels(shift), start=1):
            tifffile.imwrite(source / _name(well, channel), image)
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding="utf-8")
    watched = tmp_path / 'watched'
    batch = tmp_path / 'batch'
    shutil.copytree(source, watched)
    shutil.copytree(source, batch)
    measure = {**MEASURE, 'save_png': True, 'crop_image_format': 'png'}
    measure_file = tmp_path / 'measure.json'
    measure_file.write_text(json.dumps(measure), encoding="utf-8")
    settings = _recipe(watched, model)
    settings.update(MASK, src=str(watched), watch_folder=True,
                    watch_pipeline='mask_measure_classify',
                    watch_measure_settings=str(measure_file))
    result = core._watch_folder_and_analyse(settings)
    assert len(result['done']) == 2

    core.preprocess_generate_masks({**MASK, 'src': str(batch)})
    measure_crop({**measure, 'src': str(batch / 'merged')})
    from spacr.classify import classify
    saved = json.loads(Path(settings['watch_classify_settings']).read_text(encoding="utf-8"))
    classify({**saved, 'src': str(batch)})

    watched_db = watched / 'spacr_watch/measurements/measurements.db'
    batch_db = batch / 'measurements/measurements.db'
    assert _rows(watched_db, 'png_list') == _rows(batch_db, 'png_list')


def test_classify_recipe_refuses_missing_model_and_nonfinite_settings(tmp_path):
    with pytest.raises(ValueError, match='watch_classify_settings must name'):
        core._watch_classify_recipe({'watch_classify_settings': ''})
    missing = tmp_path / 'missing.pt'
    settings = _recipe(tmp_path, missing)
    with pytest.raises(ValueError, match='regular pretrained checkpoint'):
        core._watch_classify_recipe(settings)
    model = tmp_path / 'model.pt'
    model.write_bytes(b'checkpoint')
    settings = _recipe(tmp_path, model, n_top_examples=float('nan'))
    with pytest.raises(ValueError, match='finite JSON-compatible'):
        core._watch_classify_recipe(settings)
    assert not (tmp_path / 'spacr_watch').exists()


def test_classify_model_snapshot_refuses_a_changed_saved_copy(tmp_path):
    source = tmp_path / 'model.pt'
    source.write_bytes(b'fixed checkpoint')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    work = tmp_path / 'watch'
    copied = Path(core._watch_classify_model_snapshot(str(work), str(source), digest))
    assert copied.read_bytes() == source.read_bytes()
    assert core._watch_classify_model_snapshot(str(work), str(source), digest) == str(copied)
    copied.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError, match='saved Classify model snapshot changed'):
        core._watch_classify_model_snapshot(str(work), str(source), digest)
    assert copied.read_bytes() == b'changed checkpoint'


def test_classify_snapshot_clears_stale_partial_and_a_failed_copy(tmp_path,
                                                                  monkeypatch):
    source = tmp_path / 'model.pt'
    source.write_bytes(b'fixed checkpoint')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    work = tmp_path / 'watch'
    folder = work / '.watch_classify'
    folder.mkdir(parents=True)
    partial = folder / f'{digest}.pt.partial'
    partial.write_bytes(b'stale')
    copied = Path(core._watch_classify_model_snapshot(str(work), str(source), digest))
    assert copied.read_bytes() == source.read_bytes() and not partial.exists()

    another = tmp_path / 'second-watch'
    unexpected_partial = another / '.watch_classify' / f'{digest}.pt.partial'

    def changing_copy(_source, target, _expected):
        Path(target).write_bytes(b'changed during copy')
        return hashlib.sha256(b'changed during copy').hexdigest()

    monkeypatch.setattr(core, '_watch_copy_snapshot', changing_copy)
    with pytest.raises(ValueError, match='model changed while being copied'):
        core._watch_classify_model_snapshot(str(another), str(source), digest)
    assert not unexpected_partial.exists()
    assert not unexpected_partial.with_suffix('').exists()
    assert source.read_bytes() == b'fixed checkpoint'


def test_default_ome_zarr_crops_give_watch_predictions(tmp_path, real_pipeline, monkeypatch):
    from spacr import deep_spacr
    from spacr.crop_store import _read_crop_index, crop_predictions
    from spacr.deep_spacr import merge_predictions_into_db
    from tests.test_watch_folder_and_analyse import MASK, MEASURE, _channels
    import pandas as pd

    def infer(settings):
        project = Path(settings['src'])
        crops = _read_crop_index(project)
        scores = pd.DataFrame({'path': [f'{name}.png' for name in crops['crop_key']],
                               'pred': 0.8, 'cv_predictions': 1})
        merge_predictions_into_db(
            scores, str(project / 'measurements' / 'measurements.db'))

    monkeypatch.setattr(deep_spacr, 'deep_spacr', infer)
    source = tmp_path / 'source'
    source.mkdir()
    for channel, image in enumerate(_channels(0), start=1):
        tifffile.imwrite(source / _name('A01', channel), image)
    model = tmp_path / 'model.pt'
    model.write_text('2', encoding='utf-8')
    measure = {key: value for key, value in MEASURE.items() if key != 'crop_image_format'}
    measure_file = tmp_path / 'measure.json'
    measure_file.write_text(json.dumps(measure), encoding='utf-8')
    settings = _recipe(source, model)
    settings.update(MASK, src=str(source), watch_folder=True,
                    watch_pipeline='mask_measure_classify',
                    watch_measure_settings=str(measure_file))
    result = core._watch_folder_and_analyse(settings)
    assert len(result['done']) == 1 and not result['failed']
    predicted = crop_predictions(source / 'spacr_watch')
    assert predicted is not None and len(predicted)
    assert predicted['cv_predictions'].notna().all()


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
