"""The GPU utilisation record is advisory: a plate folder that is gone must not fail the run (train 1641)."""
from spacr import _mask_workers as mw


def test_a_missing_plate_folder_only_skips_the_record(tmp_path, capsys):
    masks = tmp_path / 'plate1' / 'images' / 'labels' / 'masks'
    row = {'samples': 20, 'seconds': 40.0, 'mean_busy_percent': 72.4, 'busy_share': 0.6,
           'peak_memory_gb': 9.5, 'trace': [], 'events': [], 'started_at': 1.0,
           'started_at_iso': '1970-01-01T00:00:01+00:00'}
    mw._report_gpu_utilisation(str(masks), 'cell', {'gpus': {0: 0}}, {0: row})
    assert 'GPU 0' in capsys.readouterr().out
    assert not (tmp_path / 'plate1').exists()


def test_an_existing_plate_folder_still_gets_the_record(tmp_path):
    masks = tmp_path / 'plate1' / 'masks'
    masks.mkdir(parents=True)
    row = {'samples': 1, 'seconds': 1.0, 'mean_busy_percent': 50.0, 'busy_share': 0.5,
           'peak_memory_gb': 1.0, 'trace': [], 'events': [], 'started_at': 1.0,
           'started_at_iso': '1970-01-01T00:00:01+00:00'}
    mw._report_gpu_utilisation(str(masks), 'cell', {'gpus': {0: 0}}, {0: row})
    assert (tmp_path / 'plate1' / 'gpu_utilisation.json').is_file()
