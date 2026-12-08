"""Item 1197: Zernike moments of degenerate masks stay finite and bounded.

Every moment is ``(n + 1) / pi`` times a weighted mean of values of modulus
at most 1, so ``|zernike_i| <= 9 / pi`` at degree 8 and ``zernike_0`` is
``1 / pi`` for every object. A one-pixel, line, ring, edge or disconnected
mask must keep that bound on the Mahotas path and on the vectorised torch
path (run on the torch CPU device, the same code as on a GPU), and the two
paths must agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mahotas")
torch = pytest.importorskip("torch")

from spacr import measure  # noqa: E402

BOUND = 9 / np.pi


def _blank(shape=(20, 20)):
    return np.zeros(shape, dtype=np.int32)


def _masks():
    one = _blank()
    one[5, 5] = 1
    corner = _blank()
    corner[0, 0] = 1
    hline = _blank()
    hline[5, 2:12] = 1
    vline = _blank()
    vline[2:12, 5] = 1
    diagonal = _blank()
    np.fill_diagonal(diagonal[:10, :10], 1)
    pair = _blank()
    pair[5, 5:7] = 1
    edge = _blank()
    edge[0, :] = 1
    ring = _blank()
    ring[3:6, 3:6] = 1
    ring[4, 4] = 0
    apart = _blank()
    apart[5, 5] = 1
    apart[7, 7] = 1
    many = _blank()
    many[1, 1] = 1
    many[3, 3:9] = 2
    many[10:14, 10:14] = 3
    many[19, 19] = 4
    return {"one pixel": one, "corner pixel": corner, "horizontal line": hline,
            "vertical line": vline, "diagonal": diagonal, "two pixels": pair,
            "image edge row": edge, "ring": ring, "disconnected": apart,
            "several objects": many,
            "one-pixel image": np.ones((1, 1), dtype=np.int32),
            "one-row image": np.ones((1, 50), dtype=np.int32)}


MASKS = _masks()


def _cpu(mask):
    labels = np.unique(mask[mask > 0])
    out = measure._calculate_zernike(mask, pd.DataFrame({"label": labels}))
    return out.filter(like="zernike_").to_numpy(dtype=float)


@pytest.mark.parametrize("name", sorted(MASKS))
def test_degenerate_masks_give_bounded_moments_on_the_mahotas_path(name):
    values = _cpu(MASKS[name])
    assert values.shape[1] == 25
    assert np.isfinite(values).all()
    assert np.abs(values).max() <= BOUND + 1e-9
    assert np.allclose(values[:, 0], 1 / np.pi, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", sorted(MASKS))
def test_the_torch_path_matches_mahotas_on_degenerate_masks(name):
    mask = MASKS[name]
    fast = np.asarray(measure._torch_zernike(mask, 8, torch.device("cpu")))
    fast = np.where(np.abs(fast) < measure._ZERNIKE_ZERO_TOL, 0.0, fast)
    assert np.isfinite(fast).all()
    assert np.abs(fast).max() <= BOUND + 1e-9
    np.testing.assert_allclose(fast, _cpu(mask), rtol=0, atol=1e-9)


def test_random_small_masks_never_leave_the_bound():
    rng = np.random.default_rng(1197)
    for _ in range(200):
        h, w = rng.integers(1, 8, 2)
        mask = np.zeros((h + 2, w + 2), dtype=np.int32)
        mask[1:-1, 1:-1] = rng.random((h, w)) < rng.random()
        mask *= rng.integers(1, 4, mask.shape).astype(np.int32)
        if not mask.any():
            continue
        values = _cpu(mask)
        assert np.isfinite(values).all()
        assert np.abs(values).max() <= BOUND + 1e-9
