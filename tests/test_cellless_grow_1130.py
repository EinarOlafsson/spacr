"""Item 1130: cellless_nuclei 'grow' (one implementation for Measure and OPS)."""
import numpy as np
import pytest

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells


def _disk(shape, centre, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def _field(extra_blob=None):
    """Three bright blobs (radius 12); blobs A and B labelled, C has only a nucleus."""
    shape = (100, 140)
    blobs = [_disk(shape, (30, 25), 12), _disk(shape, (30, 70), 12),
             _disk(shape, (70, 110), 12)]
    image = np.full(shape, 10.0, np.float32)
    cells = np.zeros(shape, np.int32)
    nuclei = np.zeros(shape, np.int32)
    for k, blob in enumerate(blobs, 1):
        image[blob] = 200.0
        centre = np.argwhere(blob).mean(0)
        nuclei[_disk(shape, centre, 4)] = k
        if k < 3:
            cells[blob] = k
    if extra_blob is not None:
        image[extra_blob] = 200.0
    return image, nuclei, cells, blobs[2]


def _measure(image, nuclei, cells, mode, **kw):
    record = {}
    options = measure._nucleus_pairing_options(
        {'cellless_nuclei': mode, 'cellless_grow_min_nucleus_px': 0})
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=options, record=record,
        cell_image=image, **kw)
    return n, c, record


def _ops(image, nuclei, cells, mode):
    options = measure._nucleus_pairing_options(
        {'cellless_nuclei': mode, 'cellless_grow_min_nucleus_px': 0})
    return _pair_nuclei_with_cells(nuclei, cells, options, cell_image=image)


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_grow_creates_cell_over_blob():
    image, nuclei, cells, truth = _field()
    n, c, record = _measure(image, nuclei, cells, 'grow')
    grown = c[nuclei == 3]
    assert grown.min() == grown.max() > 2
    new = c == grown[0]
    assert iou(new, truth) >= 0.8
    assert (nuclei == 3)[...].sum() == ((nuclei == 3) & new).sum()
    assert np.array_equal(c[cells > 0], cells[cells > 0])
    assert record['grown_cells'] == 1
    assert record['grow_foreground'] == 'otsu'
    assert record['cellless'] == []


def test_grow_never_takes_labelled_pixels_with_neighbour_three_px_away():
    # nearest_cell would hand the nucleus to cell 2, which already has a nucleus.
    shape = (80, 120)
    image = np.full(shape, 10.0, np.float32)
    cells = np.zeros(shape, np.int32)
    nuclei = np.zeros(shape, np.int32)
    neighbour = _disk(shape, (40, 30), 12)
    blob = _disk(shape, (40, 30 + 12 + 3 + 12), 12) & ~neighbour
    image[neighbour | blob] = 200.0
    cells[neighbour] = 1
    nuclei[_disk(shape, (40, 30), 4)] = 1
    nuclei[_disk(shape, (40, 49), 4)] = 2
    n, c, record = _measure(image, nuclei, cells, 'grow')
    assert np.array_equal(c[neighbour], cells[neighbour])
    assert (c[nuclei == 2] > 1).all() and len(set(c[nuclei == 2])) == 1
    assert record['grown_cells'] == 1
    n2, c2, rec2 = _measure(image, nuclei, cells, 'nearest_cell')
    assert set(c2[nuclei == 2]) == {1}  # the wrong binucleate that grow avoids


def test_grow_is_capped_at_median_radius():
    shape = (200, 300)
    image = np.full(shape, 200.0, np.float32)
    image[0:20, 0:20] = 0.0  # keep Otsu defined
    cells = np.zeros(shape, np.int32)
    nuclei = np.zeros(shape, np.int32)
    cells[_disk(shape, (50, 50), 12)] = 1
    cells[_disk(shape, (50, 100), 12)] = 2
    nuclei[_disk(shape, (50, 50), 4)] = 1
    nuclei[_disk(shape, (50, 100), 4)] = 2
    nuclei[_disk(shape, (150, 200), 4)] = 3
    n, c, record = _measure(image, nuclei, cells, 'grow')
    new = c == c[nuclei == 3][0]
    radius = record['grow_radius_px']
    assert 11 < radius < 13
    centre = np.array([150, 200])
    areas = np.bincount(cells[cells > 0])
    areas = areas[areas > 0]
    assert new.sum() <= np.percentile(areas, 90) + 1  # item 1130b: cap by area
    assert new.sum() > 0.8 * np.median(areas)


def test_measure_and_ops_agree():
    image, nuclei, cells, truth = _field()
    _n, c, _r = _measure(image, nuclei, cells, 'grow')
    ops_n, ops_c, counts, record = _ops(image, nuclei, cells, 'grow')
    assert counts['grown_cells'] == 1 and record['grown_cells'] == 1
    assert counts['paired'] == 3
    # OPS keys nucleus k in cell k; the grown cell is the one under nucleus 3.
    grown_ops = ops_c == ops_n[nuclei == 3][0]
    grown_measure = c == c[nuclei == 3][0]
    assert np.array_equal(grown_ops, grown_measure)


@pytest.mark.parametrize('mode', ['drop', 'nucleus_only'])
def test_other_modes_unchanged(mode):
    image, nuclei, cells, _truth = _field()
    n, c, record = _measure(image, nuclei, cells, mode)
    assert np.array_equal(c, cells)
    assert record['cellless'] == [3]
    assert 'grown_cells' not in record
    out = _ops(image, nuclei, cells, mode)
    assert out[2]['paired'] == 2
    assert out[2].get('nucleus_only', 0) == (1 if mode == 'nucleus_only' else 0)


def test_default_unchanged_and_grow_validates():
    assert measure._nucleus_pairing_options({})['cellless_nuclei'] == 'drop'
    from spacr.ops_settings import OPS_DEFAULTS
    assert OPS_DEFAULTS['ops_ph_cellless_nuclei'] == 'drop'
    assert measure._nucleus_pairing_options(
        {'ops_ph_cellless_nuclei': 'grow'}, prefix='ops_ph_'
    )['cellless_nuclei'] == 'grow'
    with pytest.raises(ValueError):
        measure._nucleus_pairing_options({'cellless_nuclei': 'bogus'})


def test_grow_without_image_grows_nothing():
    image, nuclei, cells, _t = _field()
    n, c, record = _measure(None, nuclei, cells, 'grow')
    assert np.array_equal(c, cells)
    assert record['grown_cells'] == 0 and record['grow_foreground'] == 'none'
