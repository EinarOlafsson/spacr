"""ph_segment overlap (item 1069): read-ahead, deferred tracing and the writer thread.

The overlapped path must give the masks of the serial path, in field order,
pass every failure on to the caller and never hang. CUDA is not needed: the
network and tracing calls are stand-ins with the public split-call shape.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from spacr import _mask_tracing as tracing
from spacr import ops_engine
from spacr.ops_run_infra import FieldStager
from tests.test_ops_phenotype_run_v2 import PLATE, SETTINGS, _placed, _write_tiles
from tests.conftest import MISSING_CHANNEL_AXIS, check_cellpose_eval_call

pytest.importorskip('pyarrow')

SITES = (0, 1, 2, 3, 4)


# --------------------------------------------------------------------------
# _DeferredTracer
# --------------------------------------------------------------------------

def _defer_all(monkeypatch):
    """Treat every call as inside the checked split contract, with no CUDA stream."""
    monkeypatch.setattr(tracing, '_can_defer', lambda model, image, keywords: True)
    monkeypatch.setattr(tracing._DeferredTracer, '_stream', lambda self, device: None)


def test_tracer_keeps_order_and_overlaps_the_next_network_call(monkeypatch):
    """Trace k is still running when network k + 1 starts; masks come back in call order."""
    _defer_all(monkeypatch)
    first_started, second_network = threading.Event(), threading.Event()
    active = []

    def trace(flow, shape, keywords, device, stream, api):
        active.append(flow)
        assert len(active) == 1, 'traces must run one at a time'
        if flow == 0:
            first_started.set()
            assert second_network.wait(5), 'the next network call never started'
        active.pop()
        return np.full(shape, flow + 10)

    tracer = tracing._DeferredTracer(trace=trace)
    futures = []
    try:
        for index in range(4):
            def network(index=index, **split):
                assert split == {'compute_masks': False}
                if index == 1:
                    assert first_started.wait(5)
                    second_network.set()
                return np.zeros(0), index, None
            futures.append(tracer.eval(object(), np.zeros((3, 4)), network))
        assert [int(f.result(5)[0, 0]) for f in futures] == [10, 11, 12, 13]
    finally:
        tracer.close()
    assert not active


def test_tracer_passes_trace_errors_to_the_caller(monkeypatch):
    """A failed trace raises from its future; later traces still run."""
    _defer_all(monkeypatch)

    def trace(flow, shape, keywords, device, stream, api):
        if flow == 1:
            raise RuntimeError('trace sentinel')
        return np.full(shape, flow)

    tracer = tracing._DeferredTracer(trace=trace)
    try:
        futures = [tracer.eval(object(), np.zeros((2, 2)),
                               lambda i=i, **split: (None, i, None)) for i in range(3)]
        assert futures[0].result(5)[0, 0] == 0
        with pytest.raises(RuntimeError, match='trace sentinel'):
            futures[1].result(5)
        assert futures[2].result(5)[0, 0] == 2
    finally:
        tracer.close()


def test_tracer_retries_an_out_of_memory_trace(monkeypatch):
    """A trace that runs out of GPU memory is tried again with the cache freed."""
    _defer_all(monkeypatch)
    monkeypatch.setattr(tracing, '_TRACE_OOM_RETRIES', 2)
    monkeypatch.setattr('time.sleep', lambda seconds: None)
    calls = []

    def trace(flow, shape, keywords, device, stream, api):
        calls.append(flow)
        if len(calls) == 1:
            raise RuntimeError('CUDA out of memory. Tried to allocate 2 GiB')
        return np.ones(shape)

    tracer = tracing._DeferredTracer(trace=trace)
    try:
        assert tracer.eval(object(), np.zeros((2, 2)),
                           lambda **split: (None, 7, None)).result(5).all()
    finally:
        tracer.close()
    assert calls == [7, 7]


def test_a_call_outside_the_contract_runs_combined_now():
    """A CPU model (no CUDA device) keeps the combined public eval, already done."""
    seen = []

    def network(**split):
        seen.append(split)
        return np.full((2, 2), 5), None, None

    tracer = tracing._DeferredTracer()
    future = tracer.eval(object(), np.zeros((2, 2)), network)
    assert future.done() and future.result()[0, 0] == 5 and seen == [{}]
    tracer.close()


@pytest.mark.parametrize('changed', [
    {'do_3D': True}, {'stitch_threshold': 0.5}, {'z_axis': 0},
    {'compute_masks': False}, {'resample': False}, {'channels': [0, 0]},
    {'diameter': [30, 40]}, {'diameter': float('nan')}, {'diameter': True},
])
def test_only_the_checked_single_image_contract_defers(monkeypatch, changed):
    """The split call is used only for the checked keyword set."""
    import torch

    class Model:
        device = torch.device('cuda')

        def eval(self):
            return None

    monkeypatch.setattr(tracing, '_single_trace_api', lambda: (Model, Model.eval, None))
    model = Model()
    assert tracing._can_defer(model, np.zeros((8, 8)), {})
    assert tracing._can_defer(model, np.zeros((8, 8, 2)), {'channel_axis': -1})
    assert not tracing._can_defer(model, np.zeros((8, 8, 2)), {})
    assert not tracing._can_defer(model, np.zeros((8, 8)), {'channel_axis': -1})
    assert not tracing._can_defer(model, np.zeros((8, 8)), changed)


def test_the_list_overlap_gate_uses_the_verified_releases():
    """Make Masks list overlap and the single-image split share one release list."""
    from importlib import metadata

    assert {'4.0.9', '4.2.1.1'} <= set(tracing._SPLIT_VERIFIED)
    tracing._public_trace_api.cache_clear()
    found = tracing._public_trace_api()
    installed = metadata.version('cellpose')
    if installed in tracing._SPLIT_VERIFIED:
        assert found is not None
    else:
        assert found is None


# --------------------------------------------------------------------------
# FieldStager kept in memory
# --------------------------------------------------------------------------

def test_memory_stager_reads_ahead_in_order_and_bounded():
    """Fields come back in order; at most ``ahead`` are held; release drops them."""
    read_order, held = [], []
    lock = threading.Lock()

    def read(site):
        with lock:
            read_order.append(site)
        return np.full((2, 2, 1), site, np.float32), []

    stager = FieldStager(None, [3, 1, 2, 0], read, ahead=2, threads=1)
    try:
        for site in (3, 1, 2, 0):
            stack, lost = stager.load(site)
            assert stack[0, 0, 0] == site and lost == []
            held.append(stager.peak_files)
            stager.release(site)
    finally:
        stager.close()
    assert read_order == [3, 1, 2, 0]
    assert max(held) <= 2
    assert stager._kept == {}


def test_memory_stager_passes_on_unreadable_fields_and_errors():
    """An unreadable field is (None, reasons); a read error raises on load."""
    def read(site):
        if site == 1:
            return None, [('f1', 'missing')]
        if site == 2:
            raise OSError('read sentinel')
        return np.zeros((2, 2, 1), np.float32), []

    stager = FieldStager(None, [0, 1, 2], read, ahead=1, threads=1)
    try:
        assert stager.load(0)[0] is not None
        stager.release(0)
        assert stager.load(1) == (None, [('f1', 'missing')])
        with pytest.raises(OSError, match='read sentinel'):
            stager.load(2)
    finally:
        stager.close()


# --------------------------------------------------------------------------
# _ph_fields: overlapped against serial
# --------------------------------------------------------------------------

class _SplitModel:
    """A threshold model with the public split-call shape (flows, then tracing)."""

    def __init__(self, grow, delay=None):
        self.grow = grow
        self.delay = delay

    def _labels(self, plane):
        from skimage.segmentation import expand_labels

        labels, _n = ndimage.label(plane > plane.max() / 2.0)
        return expand_labels(labels, self.grow) if self.grow else labels

    def eval(self, image, batch_size=8, resample=True, channels=None,
             channel_axis=None, z_axis=None, normalize=True,
             rescale=None, diameter=None, flow_threshold=0.4,
             cellprob_threshold=0.0, do_3D=False, anisotropy=None,
             flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
             max_size_fraction=0.4, niter=None, augment=False,
             tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
        plane = np.asarray(image, float)
        if plane.ndim == 3:
            plane = plane[..., -1]
        if compute_masks:
            return self._labels(plane), None, None
        return np.zeros(0), [None, (self, plane), plane], None


TRACED: list = []


def _fake_trace(flow, shape, keywords, device, stream, api):
    """Trace the split model's flow: the same labels the combined call returns."""
    TRACED.append(threading.current_thread().name)
    model, plane = flow[1]
    if model.delay is not None:
        model.delay()
    return model._labels(plane)


def _setup(root, monkeypatch, *, delay=None):
    _write_tiles(root / 'tiles', sites=SITES)
    (root / 'run').mkdir(parents=True)
    db = str(root / 'run' / 'measurements.db')
    _placed(db, sites=SITES)
    models = {}

    def fake(settings, gpu, key='cellpose_model'):
        grow = 0 if 'nucleus' in key else 5
        return models.setdefault(key, _SplitModel(grow, delay))

    monkeypatch.setattr(ops_engine, '_cellpose_model', fake)
    monkeypatch.setattr(tracing, '_can_defer', lambda model, image, keywords:
                        isinstance(model, _SplitModel) and keywords.get('compute_masks', True))
    monkeypatch.setattr(tracing, '_trace_mask', _fake_trace)
    monkeypatch.setattr(tracing._DeferredTracer, '_stream', lambda self, device: None)
    files = ops_engine._index_tiles(str(root / 'tiles'), 'uncycled')['A1']
    settings = dict(SETTINGS, dst_root=str(root / 'run'), phenotype_source=str(root / 'tiles'),
                    ops_ph_cell_model='cyto3_cells', randomize=True, mask_batch_seed=42,
                    ops_store_raw_masks=True)
    return db, files, settings


def _segment(root, db, files, settings, overlap):
    chosen = dict(settings, ops_ph_segment_overlap=overlap)
    return ops_engine._ph_fields(db, PLATE, 'A1', files, chosen, True, str(root / 'run'),
                                 segment=True, measure=False)


def _masks(root):
    folder = Path(root) / 'run' / 'A1' / 'phenotype_masks'
    return {p.name: p.read_bytes() for p in sorted(folder.glob('site-*.npz'))}


def test_overlapped_masks_are_the_serial_masks_byte_for_byte(tmp_path, monkeypatch):
    """Every field file of the overlapped run equals the serial run, and the report agrees."""
    serial_root, overlap_root = tmp_path / 'serial', tmp_path / 'overlap'
    said = {False: [], True: []}
    reports = {}
    for overlap, root in ((False, serial_root), (True, overlap_root)):
        db, files, settings = _setup(root, monkeypatch)
        monkeypatch.setattr(ops_engine, '_say', lambda text, *a, o=overlap, **k:
                            said[o].append(str(text)))
        TRACED.clear()
        reports[overlap] = _segment(root, db, files, settings, overlap)
        traced = list(TRACED)
        assert (len(traced) == 2 * len(SITES)) if overlap else not traced
        assert all(name.startswith('spacr-trace') for name in traced)
    first, second = _masks(serial_root), _masks(overlap_root)
    assert len(first) == len(SITES) and first == second
    assert reports[True]['ph_segment']['objects'] == reports[False]['ph_segment']['objects']
    assert reports[True]['ph_segment']['segmented'] == len(SITES)

    def sites(lines):
        return [line.split('site ')[1].split(',')[0] for line in lines
                if 'ph_segment: site' in line]

    assert sites(said[True]) == sites(said[False]) and len(sites(said[True])) == len(SITES)
    assert sorted(sites(said[True])) != sites(said[True]), 'the order must be the seeded one'


def test_a_trace_failure_stops_the_overlapped_run_without_hanging(tmp_path, monkeypatch):
    """A tracing error reaches the caller; the helper threads finish."""
    calls = []

    def delay():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('trace sentinel')

    db, files, settings = _setup(tmp_path, monkeypatch, delay=delay)
    before = {t.ident for t in threading.enumerate()}
    with pytest.raises(RuntimeError, match='trace sentinel'):
        _segment(tmp_path, db, files, settings, True)
    left = [t for t in threading.enumerate() if t.ident not in before and t.is_alive()
            and t.name.startswith(('spacr-trace', 'spacr-ph-write'))]
    assert not left
    assert len(_masks(tmp_path)) < len(SITES)


def test_a_read_failure_stops_the_overlapped_run(tmp_path, monkeypatch):
    """A read error on the read-ahead thread is raised in the run."""
    db, files, settings = _setup(tmp_path, monkeypatch)
    real = ops_engine._ph_read_field
    seen = []

    def failing(*args, **kwargs):
        seen.append(1)
        if len(seen) == 3:
            raise OSError('read sentinel')
        return real(*args, **kwargs)

    monkeypatch.setattr(ops_engine, '_ph_read_field', failing)
    with pytest.raises(OSError, match='read sentinel'):
        _segment(tmp_path, db, files, settings, True)


def test_the_overlap_needs_the_gpu_and_is_off_by_default(tmp_path, monkeypatch):
    """Without the GPU, or with the default settings, no helper thread is made."""
    from spacr.ops_settings import ops_defaults

    assert ops_defaults()['ops_ph_segment_overlap'] is False
    db, files, settings = _setup(tmp_path, monkeypatch)
    made = []
    monkeypatch.setattr(tracing._DeferredTracer, '__init__',
                        lambda self, trace=None: made.append(1) or None)
    ops_engine._ph_fields(db, PLATE, 'A1', files, dict(settings, ops_ph_segment_overlap=True),
                          False, str(tmp_path / 'run'), segment=True, measure=False)
    assert not made and len(_masks(tmp_path)) == len(SITES)
