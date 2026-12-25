"""Make Masks runs several resident batches on the GPU at once (item 1226, ported from OPS).

``gpu_fields_in_flight`` is a Make Masks setting too, ``'auto'`` by default,
read by the reader OPS uses and run by the same ``FieldsInFlight``. Each
batch's Cellpose-SAM call runs on a helper thread; filtering, saving and
progress stay in batch order. The masks are the same for any value.
"""
from __future__ import annotations

import os
import re
import threading
import time
import types

import numpy as np
import pytest

import spacr.object as objects
from spacr import _fields_in_flight as fif
from spacr import _gpu_governor as G
from tests.conftest import MISSING_CHANNEL_AXIS
from tests.test_cov_object_masks_sam import _settings, force_cpu  # noqa: F401
from tests.test_masks_come_back_at_the_field_size import FIELD, _WorkingScaleModel

GIB = 1 << 30
CALLS = []


class _SlowFirstModel(_WorkingScaleModel):
    """Labels whose size follows the field's pixels; the first call is the slowest."""

    def eval(self, x, batch_size=8, resample=True, channels=None,
             channel_axis=MISSING_CHANNEL_AXIS, z_axis=None, normalize=True,
             rescale=None, diameter=None, flow_threshold=0.4,
             cellprob_threshold=0.0, do_3D=False, anisotropy=None,
             flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
             max_size_fraction=0.4, niter=None, augment=False,
             tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
        CALLS.append(threading.current_thread() is threading.main_thread())
        time.sleep(0.2 if len(CALLS) == 1 else 0.01)
        masks, flows, styles = super().eval(x, channel_axis=channel_axis, diameter=diameter)
        for mask, image in zip(masks, x):
            mask[:, :int(round(float(np.mean(image)) * 10)) + 2] = 0
        return masks, flows, styles


@pytest.fixture
def four_archives(tmp_path, monkeypatch, force_cpu):  # noqa: F811
    src = tmp_path / "masks"
    src.mkdir()
    for index in range(4):
        pixels = np.full((2, *FIELD, 3), .1 + .2 * index, dtype=np.float32)
        np.savez(src / f"stack_{index}_norm.npz", data=pixels,
                 filenames=[f"plate1_E01_{index}_1.npy", f"plate1_E01_{index}_2.npy"])
    monkeypatch.setattr(objects, "cp_models",
                        types.SimpleNamespace(CellposeModel=_SlowFirstModel))
    CALLS.clear()
    return src


def _fake_card(monkeypatch, per_field_gib=2.0, card_gib=24.0):
    """A 24 GiB card where each batch's call adds ``per_field_gib`` to the peak."""
    state = {'peak': GIB}

    def marks(index):
        state['peak'] += int(per_field_gib * GIB) if CALLS else 0
        return GIB, state['peak'], GIB, state['peak']

    monkeypatch.setattr(fif, 'marks', marks)
    monkeypatch.setattr(fif, 'reset_peaks', lambda index: True)
    monkeypatch.setattr(fif, 'room', lambda index, settings=None: {
        'free': int(card_gib * GIB - GIB), 'card': int(card_gib * GIB),
        'reserved': GIB, 'allocated': GIB, 'cap': None})


def _run(src, monkeypatch, asked, capsys):
    import shutil

    copy = src.parent / f"run_{asked}"
    shutil.copytree(src, copy)
    src = copy
    monkeypatch.setattr(objects, "_mask_fields_in_flight", lambda settings: asked)
    settings = _settings(src, cell_channel=0, nucleus_channel=1, pathogen_channel=None,
                         batch_size=1, cell_diameter=30, nucleus_diameter=30, seg_qc="off")
    objects.generate_cellpose_masks_sam(str(src), settings, "nucleus", run_qc=False,
                                        progress_share=(0, 1))
    out = capsys.readouterr().out
    folder = os.path.join(src, "nucleus_mask_stack")
    masks = {}
    from spacr.image_store import _read_mask
    for name in sorted(os.listdir(folder)):
        masks[name] = np.asarray(_read_mask(os.path.join(folder, name)))
    return masks, out


def test_make_masks_has_the_setting_with_auto_as_default():
    from spacr.settings import set_default_settings_preprocess_generate_masks

    settings = set_default_settings_preprocess_generate_masks({'src': '/nowhere'})
    assert settings['gpu_fields_in_flight'] == 'auto'


def test_the_one_reader_decides_and_the_cpu_runs_one_batch(monkeypatch):
    monkeypatch.setattr(G, '_device_index', lambda device=None: 0)
    assert objects._mask_fields_in_flight({}) == 'auto'
    assert objects._mask_fields_in_flight({'gpu_fields_in_flight': '3'}) == 3
    assert objects._mask_fields_in_flight({'gpu_fields_in_flight': 'auto',
                                           'mask_workers_per_gpu': 2}) == 1
    assert objects._mask_fields_in_flight({'timelapse': True}) == 1
    with pytest.raises(ValueError, match='gpu_fields_in_flight'):
        objects._mask_fields_in_flight({'gpu_fields_in_flight': 0})
    monkeypatch.setattr(G, '_device_index', lambda device=None: None)
    assert objects._mask_fields_in_flight({'gpu_fields_in_flight': 4}) == 1


def test_auto_runs_batches_at_once_with_the_masks_of_one_at_a_time(four_archives, monkeypatch,
                                                                   capsys):
    one, out_one = _run(four_archives, monkeypatch, 1, capsys)
    assert CALLS and all(CALLS), 'one at a time runs every call here'
    CALLS.clear()
    _fake_card(monkeypatch)
    auto, out_auto = _run(four_archives, monkeypatch, 'auto', capsys)
    assert sorted(one) == sorted(auto) and len(one) == 8
    for name in one:
        assert np.array_equal(one[name], auto[name]), name
    assert len({mask.sum() for mask in one.values()}) > 1
    assert not all(CALLS), 'auto ran calls on a helper thread'
    found = re.search(r'gpu_fields_in_flight auto: at most (\d+) batch', out_auto)
    assert found and int(found.group(1)) > 1
    progress = re.findall(r"Progress: (\d+)/8, operation_type: nucleus_mask_gen", out_auto)
    assert [int(p) for p in progress] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_a_number_runs_that_many_and_keeps_batch_order(four_archives, monkeypatch, capsys):
    one, _out = _run(four_archives, monkeypatch, 1, capsys)
    CALLS.clear()
    two, out = _run(four_archives, monkeypatch, 3, capsys)
    for name in one:
        assert np.array_equal(one[name], two[name]), name
    assert 'gpu_fields_in_flight 3: at most 3 batch(es)' in out
