"""Item 1082: volumetric z runs stage their stacks in fov.ome.zarr on a z axis.

No stack/*.npy is written by default; the stack comes back through the shared
field reader as (Z, Y, X, C), value for value; volumetric masks are labels
with a z axis; an explicit mask_image_format='npy' keeps the old path.
"""
import types
from pathlib import Path

import numpy as np
import pytest
import tifffile

import spacr.object as O
from spacr import io
from spacr.image_store import _read_mask, _read_stack, _stack_header, _stack_names
from spacr.settings import set_default_settings_preprocess_generate_masks
from tests.conftest import MISSING_CHANNEL_AXIS, check_cellpose_eval_call

SHAPE = (5, 64, 64)


def _settings(folder, **changes):
    settings = dict(src=str(folder), channels=[0, 1], nucleus_channel=0,
                    cell_channel=1, pathogen_channel=None,
                    z_stack=True, z_segmentation_mode='volumetric', z_axis=0,
                    anisotropy=2, metadata_type='cellvoyager', plot=False,
                    test_mode=False, n_jobs=1, batch_size=8, verbose=False,
                    normalize=True, masks=True, save_original_images=False,
                    remove_background_nucleus=False)
    settings.update(changes)
    return set_default_settings_preprocess_generate_masks(settings)


def _volumes(folder):
    rng = np.random.default_rng(1082)
    volumes = []
    for channel in (1, 2):
        volume = rng.integers(0, 4000, size=SHAPE).astype(np.uint16)
        name = f'plate1_A01_T0001F001L01A01Z01C{channel:02d}.tif'
        tifffile.imwrite(folder / name, volume, metadata={'axes': 'ZYX'},
                         photometric='minisblack')
        volumes.append(volume)
    return np.stack(volumes, axis=-1)


@pytest.fixture
def fake_model(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    seen = {"shapes": []}

    class _M:
        def __init__(self, gpu=None, pretrained_model=None, device=None, **kw):
            pass

        def eval(self, x, batch_size=8, resample=True, channels=None,
                 channel_axis=MISSING_CHANNEL_AXIS, z_axis=None, normalize=True,
                 rescale=None, diameter=None, flow_threshold=0.4,
                 cellprob_threshold=0.0, do_3D=False, anisotropy=None,
                 flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
                 max_size_fraction=0.4, niter=None, augment=False,
                 tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
            check_cellpose_eval_call(x, channel_axis, z_axis=z_axis,
                                     do_3D=do_3D,
                                     stitch_threshold=stitch_threshold)
            volume = np.asarray(x)
            seen["shapes"].append(volume.shape)
            labels = np.zeros(volume.shape[:3], np.uint16)
            labels[:, 2:8, 2:8] = 1
            labels[:, 12:18, 12:18] = 2
            return labels, [np.zeros(labels.shape, np.float32)], None, None

    monkeypatch.setattr(O, "cp_models", types.SimpleNamespace(CellposeModel=_M))
    return seen


def test_volume_is_staged_in_the_store_on_a_z_axis(tmp_path):
    expected = _volumes(tmp_path)
    tiffs = {p.name: p.read_bytes() for p in tmp_path.glob('*.tif')}
    settings, src = io.preprocess_img_data(_settings(tmp_path))
    assert src == str(tmp_path)
    store = tmp_path / 'fov.ome.zarr'
    assert store.is_dir()
    assert not list(tmp_path.rglob('*.npy'))
    assert not (tmp_path / 'stack').exists()
    names = _stack_names(tmp_path / 'stack')
    assert names == ['plate1_A01_1_1.npy']
    path = tmp_path / 'stack' / names[0]
    assert _stack_header(path)[0] == (*SHAPE, 2)
    volume = _read_stack(path)
    assert volume.dtype == np.uint16
    np.testing.assert_array_equal(volume, expected)
    import zarr
    group = next(p for p in sorted(store.glob('*/*/*')) if p.is_dir())
    assert zarr.open_array(str(group / '0'), mode='r').shape == (2, *SHAPE)
    ledger = io._read_volume_receipt(store / '.spacr_volume_ingest.json')
    assert ledger['axes'] == 'ZYXC'
    # raw TIFFs are untouched, and a re-run reuses the staged volume
    assert {p.name: p.read_bytes() for p in tmp_path.glob('*.tif')} == tiffs
    io.preprocess_img_data(_settings(tmp_path))
    np.testing.assert_array_equal(_read_stack(path), expected)


def test_explicit_npy_format_keeps_the_old_path(tmp_path):
    expected = _volumes(tmp_path)
    io.preprocess_img_data(_settings(tmp_path, mask_image_format='npy'))
    stack = np.load(tmp_path / 'stack' / 'plate1_A01_1_1.npy')
    np.testing.assert_array_equal(stack, expected)
    assert not (tmp_path / 'fov.ome.zarr').exists()


def test_volumetric_segmentation_reads_the_store_and_writes_z_labels(tmp_path, fake_model):
    _volumes(tmp_path)
    settings, src = io.preprocess_img_data(_settings(tmp_path))
    masks = tmp_path / 'masks'
    assert list(masks.glob('*.npz')), 'volumetric runs normalise into archives'
    seg = dict(src=str(masks), cell_channel=1, nucleus_channel=0, pathogen_channel=None,
               magnification=20, batch_size=50, verbose=False, plot=False, save=True,
               timelapse=False, n_jobs=1, seg_qc='off', z_stack=True,
               z_segmentation_mode='volumetric', anisotropy=2.0)
    O.generate_cellpose_masks_sam(str(masks), seg, 'cell')
    assert fake_model['shapes'] == [(*SHAPE, 2)]
    mask_path = masks / 'cell_mask_stack' / 'plate1_A01_1_1.npy'
    labels = _read_mask(mask_path)
    assert labels.shape == SHAPE and labels.dtype == np.uint16
    assert set(np.unique(labels)) == {0, 1, 2}
    assert not list(tmp_path.rglob('*.npy'))
    label_array = next((tmp_path / 'fov.ome.zarr').glob('*/*/*/labels/cell/0'))
    import zarr
    assert zarr.open_array(str(label_array), mode='r').shape == SHAPE


def test_merge_stores_the_volume_and_its_masks_with_z(tmp_path, fake_model):
    expected = _volumes(tmp_path)
    io.preprocess_img_data(_settings(tmp_path))
    masks = tmp_path / 'masks'
    seg = dict(src=str(masks), cell_channel=1, nucleus_channel=0, pathogen_channel=None,
               magnification=20, batch_size=50, verbose=False, plot=False, save=True,
               timelapse=False, n_jobs=1, seg_qc='off', z_stack=True,
               z_segmentation_mode='volumetric', anisotropy=2.0)
    O.generate_cellpose_masks_sam(str(masks), seg, 'cell')
    from spacr.image_store import _read_field
    io._load_and_concatenate_arrays(
        str(tmp_path), [0, 1], cell_chann_dim=2, nucleus_chann_dim=None,
        pathogen_chann_dim=None, organelle_chann_dim=None,
        image_format='ome-zarr')
    assert not list(tmp_path.rglob('*.npy'))
    assert not (tmp_path / 'merged').exists()
    merged = _read_field(tmp_path / 'fov.ome.zarr' / 'plate1_A01_1_1.npy')
    assert merged.shape == (*SHAPE, 3)
    np.testing.assert_array_equal(merged[..., :2], expected)
    assert set(np.unique(merged[..., 2])) == {0, 1, 2}


def test_an_old_volumetric_settings_file_keeps_npy_until_it_chooses(caplog):
    import logging

    from spacr import core
    from spacr.core import VOLUME_STORE_VERSION
    from spacr.settings import SETTINGS_VERSION_KEY

    def read(**file):
        settings = {"z_stack": True, "z_segmentation_mode": "volumetric", **file}
        core._volume_replay_format(settings, settings.pop(SETTINGS_VERSION_KEY, 0))
        return settings.get("mask_image_format", "ome-zarr")

    with caplog.at_level(logging.WARNING):
        assert read(**{SETTINGS_VERSION_KEY: VOLUME_STORE_VERSION - 1}) == "npy"
    assert "predate the store layout" in caplog.text
    caplog.clear()
    assert read(**{SETTINGS_VERSION_KEY: VOLUME_STORE_VERSION}) == "ome-zarr"
    assert read() == "ome-zarr"                          # unstamped: fresh run
    assert read(**{SETTINGS_VERSION_KEY: 995, "mask_image_format": "ome-zarr"}) == "ome-zarr"
    assert read(**{SETTINGS_VERSION_KEY: VOLUME_STORE_VERSION, "mask_image_format": "npy"}) == "npy"
    assert not caplog.records
    # other runs are never touched
    for other in ({}, {"z_stack": True}, {"z_stack": True, "z_segmentation_mode": "project"}):
        assert not core._volume_replay_format(dict(other), 995)


def test_the_store_versions_are_reachable_by_new_settings_files():
    """A file saved today is stamped SETTINGS_SCHEMA_VERSION, so each store-layout
    version must be at or below it, or new files would replay the old layout forever."""
    from spacr.core import VOLUME_STORE_VERSION, WATCH_STORE_VERSION
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION

    assert VOLUME_STORE_VERSION <= SETTINGS_SCHEMA_VERSION
    assert WATCH_STORE_VERSION <= SETTINGS_SCHEMA_VERSION
    assert VOLUME_STORE_VERSION in DEFAULT_CHANGES
