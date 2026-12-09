"""Item 1191: the small paths of ``ops_cycles`` that the long registration runs do not reach."""

from __future__ import annotations

import numpy as np
import pytest

from spacr import accelerator
from spacr import ops_cycles as oc

pytest.importorskip("scipy")


def _texture(size=64, seed=3):
    """A smooth textured background, the thing channels share."""
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    return (ndimage.gaussian_filter(rng.normal(size=(size, size)), 2) * 100 + 500).astype(np.float32)


def _spots(size=64, seed=5, n=30):
    """A sparse punctate base channel."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32)
    out[rng.integers(4, size - 4, n), rng.integers(4, size - 4, n)] = 1000.0
    return out


def test_the_target_needs_channels_of_one_shape():
    """No channels, or channels of two shapes, are refused by name."""
    with pytest.raises(ValueError, match="at least one channel"):
        oc.sbs_mean_target([])
    with pytest.raises(ValueError, match="share a shape"):
        oc.sbs_mean_target([np.zeros((4, 4)), np.zeros((5, 5))])


def test_a_flat_target_is_left_undivided():
    """An all-zero channel has no percentile to divide by and stays zero."""
    assert not oc.sbs_mean_target([np.zeros((6, 6))]).any()


def test_registered_cycles_report_the_accepted_ones_in_order():
    """Each cycle is tried against the reference and only accepted ones are listed."""
    target = oc.sbs_mean_target([_spots()])
    moved = np.roll(target, 3, axis=1)
    found = oc.register_cycles(target, {3: moved, 2: target})
    assert set(found) == {2, 3}
    assert oc.accepted_cycles(found) == (2, 3)
    assert found[3].dx == -3 or found[3].dx == 3


def test_a_buffered_move_matches_a_fresh_one_and_blanks_a_move_off_the_frame():
    """Writing into a buffer gives the same values; a move wider than the frame leaves zeros."""
    image = np.arange(36, dtype=np.float32).reshape(6, 6) + 1
    buffer = np.full_like(image, 9)
    assert np.array_equal(oc._translate_into(buffer, image, 2, -1), oc._translate(image, 2, -1))
    assert not oc._translate_into(buffer, image, 6, 0).any()


def test_an_unusable_card_is_reported_as_none(monkeypatch):
    """Only a CUDA card, with float64 where asked, is accepted for the GPU backend."""
    class Found:
        """A resolved accelerator."""

        def __init__(self, gpu=True, device='cuda:0', float64=True):
            """Record what the accelerator reports."""
            self.is_gpu, self.device, self.float64 = gpu, device, float64

    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(accelerator, 'resolve', lambda: Found(gpu=False))
    assert oc._cuda_torch('float32') is None
    monkeypatch.setattr(accelerator, 'resolve', lambda: Found(device='mps'))
    assert oc._cuda_torch('float32') is None
    monkeypatch.setattr(accelerator, 'resolve', lambda: Found(float64=False))
    assert oc._cuda_torch('float64') is None
    monkeypatch.setattr(accelerator, 'resolve', lambda: 1 / 0)
    assert oc._cuda_torch('float32') is None


def test_an_unknown_backend_or_precision_is_refused_and_cpu_is_the_default_without_a_card(monkeypatch):
    """The backend is named in the error, and no card means the CPU."""
    with pytest.raises(ValueError, match="backend must be one of"):
        oc._fft_backend_used('tpu')
    with pytest.raises(ValueError, match="precision must be one of"):
        oc._fft_backend_used('cpu', precision='half')
    monkeypatch.setattr(oc, '_cuda_torch', lambda precision: None)
    assert oc._fft_backend_used('gpu') == 'cpu'
    monkeypatch.setattr(oc, '_cuda_torch', lambda precision: (object(), 'cuda'))
    assert oc._fft_backend_used('gpu') == 'gpu'
    assert oc._fft_backend_used('gpu', gpu=False) == 'cpu'


def test_a_failing_card_moves_the_rest_of_the_spot_registration_to_the_cpu(caplog):
    """When the batched card call raises, the spot peaks are still computed on the CPU."""
    engine = oc._FFTEngine('float64', 'cpu')
    engine.used = 'gpu'

    def broken(function, *args):
        """Stand in for a card that fails."""
        raise RuntimeError('card lost')

    engine._gpu = broken
    target = oc.sbs_mean_target([_spots()])
    peaks = engine.spot_peaks(target, [target], [(0, 0)])
    assert engine.used == 'cpu' and len(peaks) == 1
    assert peaks[0][0] == 0 and peaks[0][1] == 0
    assert 'continues on the CPU' in caplog.text


@pytest.mark.parametrize('mode', ['background', 'spots', 'spots_refine'])
def test_a_field_aligns_its_channels_and_cycles_in_each_mode(mode):
    """A cycle shifted by a few pixels is brought back in every channel mode."""
    base = [_spots(seed=s) for s in range(4)]
    ground = _texture()
    cycle1 = [ground + plane for plane in base]
    cycle2 = [np.roll(plane, (3, -2), axis=(0, 1)) for plane in cycle1]
    recorded = []
    field = oc.align_field({1: cycle1, 2: cycle2}, gpu=False, precision='float64',
                           channel_mode=mode, registrations=recorded)
    assert field.kept == (1, 2) and field.stack.shape == (2, 4, 64, 64)
    assert field.cycle_shifts[2] == (-3, 2)
    assert recorded


def test_a_cycle_that_lands_too_far_away_is_refused_and_dropped_from_the_stack():
    """A cycle beyond the tolerance is listed as refused and left out of the stack."""
    ground = _texture()
    cycle1 = [ground + _spots(seed=s) for s in range(2)]
    cycle2 = [np.roll(plane, 20, axis=1) for plane in cycle1]
    field = oc.align_field({1: cycle1, 2: cycle2, 3: None}, gpu=False, tolerance=4)
    assert field.refused == (2,) and field.kept == (1,) and field.missing == (3,)
    assert field.stack.shape[0] == 1


def test_an_unknown_channel_mode_is_refused():
    """The valid modes are listed in the error."""
    with pytest.raises(ValueError, match="channel_mode must be one of"):
        oc.align_field({1: [_texture()]}, channel_mode='magic')


def test_a_field_with_nothing_to_align_or_no_reference_is_refused():
    """The two empty-input errors name what to change."""
    with pytest.raises(ValueError, match="no cycle of this field has planes"):
        oc.align_field({1: None}, gpu=False)
    with pytest.raises(ValueError, match="reference cycle 2 has no planes"):
        oc.align_field({1: [_texture()], 2: None}, reference=2, gpu=False)


def test_a_move_wider_than_the_frame_is_blank():
    """Zero filling means no intensity is invented at the edge."""
    assert not oc._translate(np.ones((2, 5, 5)), 5, 0).any()


def test_a_missing_cuda_runtime_means_the_cpu(monkeypatch):
    """With torch reporting no CUDA the GPU backend is not chosen."""
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert oc._cuda_torch('float32') is None


def _batched_engine(precision):
    """An engine whose batched path runs on torch tensors on the CPU, the same code the card runs."""
    import torch

    engine = oc._FFTEngine(precision, 'cpu')
    engine.used, engine.torch, engine.device = 'gpu', torch, torch.device('cpu')
    return engine


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_the_batched_path_finds_the_same_shifts_as_the_cpu_path(precision):
    """Channel registration and spot peaks agree between the two transform paths."""
    reference = oc._clipped(_texture())
    others = [np.roll(reference, (2, -1), axis=(0, 1)), np.roll(reference, (-4, 3), axis=(0, 1))]
    cpu = oc._FFTEngine(precision, 'cpu')
    batched = _batched_engine(precision)
    rec_cpu, rec_gpu = [], []
    found_cpu = cpu.register(reference, others, tolerance=16, record=rec_cpu)
    found_gpu = batched.register(reference, others, tolerance=16, record=rec_gpu)
    assert [(r.dy, r.dx) for r in found_gpu] == [(r.dy, r.dx) for r in found_cpu]
    assert [r.accepted for r in found_gpu] == [True, True]
    assert len(rec_gpu) == 2
    assert batched.register(reference, [], tolerance=16) == []

    target = oc.sbs_mean_target([_spots()])
    spots = [np.roll(target, (1, 2), axis=(0, 1)), target]
    near = [(0, 0), (0, 0)]
    want = cpu.spot_peaks(target, spots, near)
    got = batched.spot_peaks(target, spots, near)
    assert [row[:2] for row in got] == [row[:2] for row in want]
    again = batched.spot_peaks(target, spots, near)
    assert [row[:2] for row in again] == [row[:2] for row in want]
    assert batched.used == 'gpu'


def test_an_engine_that_loses_its_card_during_registration_continues_on_the_cpu():
    """A batched failure drops to the CPU path and still returns the answer."""
    engine = _batched_engine('float32')

    def broken(function, *args):
        """Stand in for a card that fails."""
        raise RuntimeError('card lost')

    engine._gpu = broken
    reference = oc._clipped(_texture())
    found = engine.register(reference, [np.roll(reference, 2, axis=1)], tolerance=16)
    assert engine.used == 'cpu' and found[0].accepted


def test_an_aligned_field_on_the_batched_path_matches_the_cpu_field(monkeypatch):
    """Whole fields from either path agree on kept cycles and shifts."""
    import torch

    base = [_spots(seed=s) for s in range(3)]
    ground = _texture()
    cycle1 = [ground + plane for plane in base]
    cycle2 = [np.roll(plane, (2, 1), axis=(0, 1)) for plane in cycle1]
    cpu = oc.align_field({1: cycle1, 2: cycle2}, gpu=False, channel_mode='spots')
    monkeypatch.setattr(oc, '_cuda_torch', lambda precision: (torch, torch.device('cpu')))
    batched = oc.align_field({1: cycle1, 2: cycle2}, gpu=True, channel_mode='spots')
    assert batched.cycle_shifts == cpu.cycle_shifts and batched.kept == cpu.kept
