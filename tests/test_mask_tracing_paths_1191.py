"""Item 1191: the release gate, the eligibility checks and the deferred tracer of ``_mask_tracing``."""

import contextlib
import time
from importlib import metadata

import numpy as np
import pytest
import torch

from spacr import _mask_tracing as tracing
from tests.cellpose_api_contract import MISSING_CHANNEL_AXIS
from tests.conftest import check_cellpose_eval_call


class _Device:
    """A device stand-in that reports a type, so CUDA contracts can be checked without a GPU."""

    def __init__(self, kind='cuda'):
        """Remember the reported type."""
        self.type = kind

    def __str__(self):
        """The text a stream cache is keyed by."""
        return self.type


class _FakeModel:
    """A model whose class and eval stand in for the verified Cellpose API."""

    device = _Device()

    def eval(self, x, batch_size=8, resample=True, channels=None,
             channel_axis=MISSING_CHANNEL_AXIS, z_axis=None, normalize=True,
             rescale=None, diameter=None, flow_threshold=0.4,
             cellprob_threshold=0.0, do_3D=False, anisotropy=None,
             flow3D_smooth=0, stitch_threshold=0.0, min_size=15,
             max_size_fraction=0.4, niter=None, augment=False,
             tile_overlap=0.1, bsize=None, compute_masks=True, progress=None):
        """Return the combined public tuple; masks are one marker value."""
        check_cellpose_eval_call(x, channel_axis)
        return 'mask', ('flows', np.zeros((2, 2)), np.zeros((4, 4))), 'style'


API = (_FakeModel, _FakeModel.eval, lambda *a, **k: 'traced')


@pytest.fixture
def fake_api(monkeypatch):
    """Make the fake model the verified one for both overlap and single-image checks."""
    monkeypatch.setattr(tracing, '_public_trace_api', lambda: API)
    monkeypatch.setattr(tracing, '_single_trace_api', lambda: API)
    return API


@pytest.fixture
def no_cuda(monkeypatch):
    """Replace CUDA streams by do-nothing ones, since CI has no GPU."""
    monkeypatch.setattr(torch.cuda, 'Stream', lambda device=None: object())
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: contextlib.nullcontext())


def test_the_release_gate_accepts_only_listed_cellpose_versions(monkeypatch):
    """A listed release returns the public API, an unlisted or absent one returns None."""
    installed = metadata.version('cellpose')
    assert tracing._trace_api((installed,))[0].__name__ == 'CellposeModel'
    assert tracing._trace_api(('0.0.0',)) is None

    def missing(name):
        """Pretend the package is not installed."""
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, 'version', missing)
    assert tracing._trace_api((installed,)) is None


def test_the_cached_apis_follow_the_verified_release_list(monkeypatch):
    """Both cached lookups resolve through the shared release list."""
    seen = []
    monkeypatch.setattr(tracing, '_trace_api', lambda versions: seen.append(versions) or 'api')
    tracing._public_trace_api.cache_clear()
    tracing._single_trace_api.cache_clear()
    try:
        assert tracing._public_trace_api() == 'api' == tracing._single_trace_api()
    finally:
        tracing._public_trace_api.cache_clear()
        tracing._single_trace_api.cache_clear()
    assert seen == [tracing._SPLIT_VERIFIED] * 2


def _list(n=2, shape=(5, 6, 1)):
    """A small resident batch."""
    return [np.zeros(shape, np.float32) for _ in range(n)]


FLAT = {'normalize': False, 'channel_axis': -1}


def test_a_batch_must_be_flat_arrays_of_real_images(fake_api):
    """Wrong containers, ranks, tiny planes and empty channels each refuse overlap."""
    model = _FakeModel()
    assert tracing._can_overlap(model, _list(), FLAT)
    assert not tracing._can_overlap(model, tuple(_list()), FLAT)
    assert not tracing._can_overlap(model, _list(1), FLAT)
    assert not tracing._can_overlap(model, [np.zeros((5, 6)), np.zeros((5, 6))], FLAT)
    assert not tracing._can_overlap(model, _list(shape=(1, 6, 1)), FLAT)
    assert not tracing._can_overlap(model, _list(shape=(5, 6, 0)), FLAT)
    assert not tracing._can_overlap(model, [[1], [2]], FLAT)


@pytest.mark.parametrize('diameter, allowed', [
    (None, True), (30, True), (12.5, True), (0, False), (-3, False),
    ('wide', False), (float('inf'), False), (np.bool_(True), False)])
def test_overlap_diameter_must_be_a_positive_finite_number(fake_api, diameter, allowed):
    """Only a positive finite scalar diameter keeps the verified contract."""
    assert tracing._can_overlap(_FakeModel(), _list(), {**FLAT, 'diameter': diameter}) is allowed


def test_overlap_needs_the_verified_model_class_and_eval(monkeypatch):
    """With no verified API, or a model of another class, the combined call is kept."""
    monkeypatch.setattr(tracing, '_public_trace_api', lambda: None)
    assert not tracing._can_overlap(_FakeModel(), _list(), FLAT)
    monkeypatch.setattr(tracing, '_public_trace_api', lambda: (dict, dict.get, None))
    assert not tracing._can_overlap(_FakeModel(), _list(), FLAT)


def test_a_traced_mask_uses_the_diameter_scale_and_resizes_only_when_needed(no_cuda):
    """The tracing call gets niter from the diameter and a resize only for a different shape."""
    calls = []

    def dynamics(dp, cellprob, **options):
        """Record what the public tracing function was given."""
        calls.append((dp, cellprob, options))
        return 'mask'

    api = (None, None, dynamics)
    flow = (None, 'dp', np.zeros((4, 4)))
    kws = {'diameter': 60, 'cellprob_threshold': 0.5}
    assert tracing._trace_mask(flow, (4, 4), kws, 'dev', object(), api) == 'mask'
    assert calls[-1][2]['niter'] == 400 and calls[-1][2]['resize'] is None
    assert calls[-1][2]['cellprob_threshold'] == 0.5
    tracing._trace_mask(flow, (8, 8), {'niter': 7}, 'dev', object(), api)
    assert calls[-1][2]['niter'] == 7 and calls[-1][2]['resize'] == [8, 8]
    tracing._trace_mask(flow, (4, 4), {'niter': 0}, 'dev', object(), api)
    assert calls[-1][2]['niter'] == 200


def test_trace_mask_defaults_to_the_public_api(no_cuda, monkeypatch):
    """Without an explicit API the verified public one is used."""
    monkeypatch.setattr(tracing, '_public_trace_api', lambda: (None, None, lambda *a, **k: 'public'))
    assert tracing._trace_mask((None, 1, np.zeros((2, 2))), (2, 2), {}, 'd', object()) == 'public'


def test_overlap_eval_runs_the_network_then_traces_each_image(fake_api, no_cuda, monkeypatch):
    """A supported batch returns masks, flows and styles in order, tracing off the network thread."""
    traced = []
    monkeypatch.setattr(tracing, '_trace_mask',
                        lambda flow, shape, kws, dev, stream: traced.append(shape) or 'm')
    masks, flows, styles = tracing._overlap_eval(_FakeModel(), _list(3), **FLAT)
    assert masks == ['m'] * 3 and len(flows) == len(styles) == 3 and len(traced) == 3


def test_overlap_eval_falls_back_to_the_combined_call(fake_api):
    """An unsupported batch returns the model eval result unchanged."""
    result = tracing._overlap_eval(_FakeModel(), _list(1), **FLAT)
    assert result[0] == 'mask'


SINGLE = {'channel_axis': None}


@pytest.mark.parametrize('image, keywords, allowed', [
    (np.zeros((6, 6), np.float32), {}, True),
    (np.zeros((6, 6, 1), np.float32), {'channel_axis': -1}, True),
    (np.zeros((6, 6, 1), np.float32), {}, False),
    (np.zeros((6, 6), np.float32), {'channel_axis': -1}, False),
    (np.zeros((6,), np.float32), {}, False),
    (np.zeros((1, 6), np.float32), {}, False),
    ([[1, 2], [3, 4]], {}, False),
    (np.zeros((6, 6), np.float32), {'resample': False}, False),
    (np.zeros((6, 6), np.float32), {'channels': [0, 0]}, False),
    (np.zeros((6, 6), np.float32), {'do_3D': True}, False),
    (np.zeros((6, 6), np.float32), {'diameter': 25}, True),
    (np.zeros((6, 6), np.float32), {'diameter': 0}, False),
    (np.zeros((6, 6), np.float32), {'diameter': 'x'}, False),
    (np.zeros((6, 6), np.float32), {'diameter': True}, False),
    (np.zeros((6, 6), np.float32), {'diameter': [1, 2]}, False),
])
def test_a_single_image_defers_only_inside_the_checked_contract(fake_api, image, keywords, allowed):
    """Each option outside the checked contract keeps the combined call."""
    assert tracing._can_defer(_FakeModel(), image, keywords) is allowed


def test_a_single_image_needs_the_verified_api(monkeypatch):
    """No verified API, or a different model class, never defers."""
    monkeypatch.setattr(tracing, '_single_trace_api', lambda: None)
    assert not tracing._can_defer(_FakeModel(), np.zeros((6, 6)), {})
    monkeypatch.setattr(tracing, '_single_trace_api', lambda: (dict, dict.get, None))
    assert not tracing._can_defer(_FakeModel(), np.zeros((6, 6)), {})


def test_the_deferred_tracer_traces_a_split_call_in_order(fake_api, no_cuda):
    """The network runs now with compute_masks off; the mask comes from the helper thread."""
    options, out = [], {}

    def network(**kws):
        """Return the public tuple the combined or split call would."""
        options.append(kws)
        return 'combined', 'flow', 'style'

    def trace(flow, shape, keywords, device, stream, api):
        """Stand in for the public tracing call."""
        return ('traced', flow, shape)

    tracer = tracing._DeferredTracer(trace)
    try:
        future = tracer.eval(_FakeModel(), np.zeros((6, 7), np.float32), network,
                             flows_out=out, diameter=30)
        assert future.result(5) == ('traced', 'flow', (6, 7))
        again = tracer.eval(_FakeModel(), np.zeros((6, 7), np.float32), network)
        assert again.result(5)[0] == 'traced'
    finally:
        tracer.close()
    assert options == [{'compute_masks': False}] * 2 and out['flows'] == 'flow'


def test_the_deferred_tracer_runs_other_calls_combined(fake_api):
    """A call outside the contract returns a finished future from the plain call."""
    out = {}
    tracer = tracing._DeferredTracer()
    future = tracer.eval(_FakeModel(), np.zeros((6, 6, 3)), lambda **k: ('m', 'f', 's'),
                         flows_out=out, do_3D=True)
    assert future.done() and future.result() == 'm' and out['flows'] == 'f'
    plain = tracer.eval(_FakeModel(), np.zeros((6, 6, 3)), lambda **k: ('m2', 'f', 's'),
                        do_3D=True)
    assert plain.result() == 'm2'
    tracer.close(cancel=True)


def test_the_tracer_keeps_one_stream_per_device(no_cuda):
    """Asking twice for the same device returns the same stream."""
    tracer = tracing._DeferredTracer()
    assert tracer._stream(_Device()) is tracer._stream(_Device())
    assert len(tracer._streams) == 1


class _OutOfMemory(RuntimeError):
    """The text-matched CUDA out-of-memory error."""


def test_a_trace_that_runs_out_of_memory_is_tried_again(monkeypatch):
    """Out-of-memory frees the cache and retries; other errors, and the last attempt, raise."""
    monkeypatch.setattr(time, 'sleep', lambda seconds: None)
    released = []
    from spacr import _gpu_governor
    monkeypatch.setattr(_gpu_governor, '_release', lambda: released.append(1))
    attempts = []

    def flaky(*args):
        """Fail twice with a CUDA out-of-memory message, then work."""
        attempts.append(1)
        if len(attempts) < 3:
            raise _OutOfMemory('CUDA out of memory: could not allocate')
        return 'mask'

    assert tracing._DeferredTracer(flaky)._traced(1, (2, 2), {}, 'd', 's', None) == 'mask'
    assert len(released) == 2

    def broken(*args):
        """Fail with an error that is not memory."""
        raise ValueError('bad flow')

    with pytest.raises(ValueError):
        tracing._DeferredTracer(broken)._traced(1, (2, 2), {}, 'd', 's', None)

    def always(*args):
        """Never get enough memory."""
        raise _OutOfMemory('CUDA out of memory: could not allocate')

    with pytest.raises(_OutOfMemory):
        tracing._DeferredTracer(always)._traced(1, (2, 2), {}, 'd', 's', None)
