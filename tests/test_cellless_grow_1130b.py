"""Item 1130b: cellless_nuclei 'grow' at normal cell size, from the corrected image."""
import numpy as np
import pytest

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (300, 400)
CENTRES = [(60, 60), (60, 160), (60, 260), (150, 60), (150, 160), (150, 260)]
RADII = [(34, 36), (35, 35), (36, 34), (34, 35), (35, 36), (36, 36)]


def _ellipse(centre, radii):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return ((yy - centre[0]) / radii[0]) ** 2 + ((xx - centre[1]) / radii[1]) ** 2 <= 1


def _disk(centre, radius):
    return _ellipse(centre, (radius, radius))


def _field(missing=4, level=200.0, gradient=None, nucleus_radius=10, seed=0):
    """Six cells of about 3,800 px; cell ``missing`` keeps a nucleus but loses its label."""
    rng = np.random.default_rng(seed)
    image = np.full(SHAPE, 10.0, np.float32)
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    truth = None
    for k, (centre, radii) in enumerate(zip(CENTRES, RADII)):
        shape = _ellipse(centre, radii)
        image[shape] = level
        nuclei[_disk(centre, nucleus_radius)] = k + 1
        if k == missing:
            truth = shape
        else:
            cells[shape] = k + 1
    image += rng.normal(0, 2.0, SHAPE).astype(np.float32)
    if gradient is not None:
        image = image * gradient
    return image, nuclei, cells, truth


def _grow(image, nuclei, cells, **overrides):
    record = {}
    options = measure._nucleus_pairing_options(
        {'cellless_nuclei': 'grow', **overrides})
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=options, record=record,
        cell_image=image, cell_foreground=overrides.get('_fg'))
    return n, c, record


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_grown_cell_has_normal_size_and_shape():
    image, nuclei, cells, truth = _field()
    assert 3600 < truth.sum() < 4200
    _n, c, record = _grow(image, nuclei, cells)
    new = c == c[nuclei == 5][0]
    assert 0.7 <= new.sum() / truth.sum() <= 1.3
    assert _iou(new, truth) >= 0.8
    assert record['grown_cells'] == 1 and record['cellless'] == []


def test_neighbours_untouched_and_no_overlap():
    image, nuclei, cells, truth = _field()
    _n, c, _r = _grow(image, nuclei, cells)
    assert np.array_equal(c[cells > 0], cells[cells > 0])
    new = c == c[nuclei == 5][0]
    assert not (new & (cells > 0)).any()


def test_two_missing_cells_do_not_overlap():
    image, nuclei, cells, _t = _field()
    cells[cells == 2] = 0
    _n, c, record = _grow(image, nuclei, cells)
    a, b = c[nuclei == 5][0], c[nuclei == 2][0]
    assert a != b and a > 6 and b > 6
    assert record['grown_cells'] == 2
    assert np.array_equal(c[(cells > 0)], cells[cells > 0])


def test_cap_comes_from_field_cell_sizes_not_nucleus():
    # a bright region far larger than any cell: the grown cell stops at the
    # 90th percentile of the field cell areas.
    image, nuclei, cells, truth = _field()
    image[:, :] = 200.0
    image[0:10, 0:10] = 0.0
    _n, c, record = _grow(image, nuclei, cells)
    new = c == c[nuclei == 5][0]
    areas = np.bincount(cells[cells > 0])
    areas = areas[areas > 0]
    assert new.sum() <= np.percentile(areas, 90) + 1
    assert new.sum() >= 0.9 * np.median(areas)
    assert record['grow_cap_px'] == pytest.approx(np.ceil(np.percentile(areas, 90)))


def test_dim_cell_is_grown_with_local_threshold():
    # the missing cell is dim next to bright debris that sets a high Otsu level
    image, nuclei, cells, truth = _field()
    image[truth] = 60.0
    image[250:290, 300:390] = 2000.0
    image[nuclei == 5] = 60.0
    _n, c, record = _grow(image, nuclei, cells)
    new = c == c[nuclei == 5][0]
    assert _iou(new, truth) >= 0.8
    from skimage import filters
    assert record['grow_threshold'] < filters.threshold_otsu(image)


def test_corrected_input_matters_with_illumination_gradient():
    ramp = np.linspace(1.0, 0.18, SHAPE[1], dtype=np.float32)[None, :]
    plane = np.broadcast_to(ramp, SHAPE).astype(np.float32)
    image, nuclei, cells, truth = _field(missing=2, gradient=plane)
    corrected = image / plane
    n_raw, c_raw, rec_raw = _grow(image, nuclei, cells)
    n_cor, c_cor, rec_cor = _grow(corrected, nuclei, cells)
    new_cor = c_cor == c_cor[nuclei == 3][0]
    assert _iou(new_cor, truth) >= 0.8
    raw_cells = c_raw[nuclei == 3]
    new_raw = (c_raw == raw_cells[0]) if raw_cells.min() > 6 else np.zeros(SHAPE, bool)
    assert _iou(new_raw, truth) < _iou(new_cor, truth)


def test_ops_passes_the_corrected_cell_image():
    from spacr import ops_engine

    channels = ["DAPI", "AF750"]
    stack = np.stack([np.full(SHAPE, 50.0, np.float32),
                      np.full(SHAPE, 80.0, np.float32)], -1)
    planes = {"DAPI": np.full(SHAPE, 1.0), "AF750": np.full(SHAPE, 2.0)}
    flat = (planes, {"DAPI": 0.0, "AF750": 0.0})
    settings = {"ops_ph_cellless_nuclei": "grow", "ops_ph_cell_channel": "AF750"}
    got = ops_engine._ph_grow_cell_image(stack, channels, settings, flat)
    assert np.allclose(got, 40.0)
    raw = ops_engine._ph_grow_cell_image(stack, channels, settings, None)
    assert np.allclose(raw, 80.0)
    corrected, picked = ops_engine._ph_corrected_stack(stack, channels, settings, flat)
    dna, body, _e, _f = ops_engine._ph_segmentation_inputs(stack, channels, settings, flat)
    assert np.array_equal(body[..., 0], corrected[..., picked.index("AF750")])


def test_small_nucleus_not_rescued_and_listed():
    image, nuclei, cells, _t = _field(nucleus_radius=7)  # ~150 px
    n, c, record = _grow(image, nuclei, cells)
    assert record['grown_cells'] == 0 and record['grown'] == {}
    assert record['cellless'] == [5]
    assert record['cellless_reasons'] == {5: 'too_small'}
    assert not (c[nuclei == 5] > 0).any()
    # with the threshold lowered it is grown
    _n, c2, rec2 = _grow(image, nuclei, cells, cellless_grow_min_nucleus_px=100)
    assert rec2['grown_cells'] == 1


def test_no_foreground_is_listed():
    image, nuclei, cells, truth = _field()
    image[truth & ~(nuclei == 5)] = 10.0  # only the nucleus is bright
    image[nuclei == 5] = 10.0
    _n, c, record = _grow(image, nuclei, cells)
    assert record['cellless'] == [5]
    assert record['cellless_reasons'][5] == 'no_foreground'


def test_cellprob_foreground_is_used_when_given():
    image, nuclei, cells, truth = _field()
    fg = truth.copy()
    _n, c, record = _grow(image, nuclei, cells, _fg=fg)
    assert record['grow_foreground'] == 'cellprob'
    new = c == c[nuclei == 5][0]
    assert _iou(new, truth) >= 0.8
    # a foreground that only covers half the cell limits the growth to it
    half = truth.copy()
    half[:, 160:] = False
    _n, c2, _r = _grow(image, nuclei, cells, _fg=half)
    new2 = c2 == c2[nuclei == 5][0]
    assert not (new2 & ~half & ~(nuclei == 5)).any()


def test_audit_record_in_ops_and_measure_agree():
    image, nuclei, cells, truth = _field()
    options = measure._nucleus_pairing_options({'cellless_nuclei': 'grow'})
    on, oc, counts, record = _pair_nuclei_with_cells(
        nuclei, cells, options, cell_image=image)
    assert counts['paired'] == 6 and counts['grown_cells'] == 1
    assert record['grown'] == {5: record['grown'][5]}
    assert record['grown_keys'] == {int(on[nuclei == 5][0]): int(oc[nuclei == 5][0])}
    assert record['cellless_left'] == {}
    for key in ('grow_threshold', 'grow_median_area_px', 'grow_cap_px',
                'grow_foreground', 'grow_radius_px', 'grown_cells'):
        assert key in record
    _n, c, mrec = _grow(image, nuclei, cells)
    assert np.array_equal(oc == oc[nuclei == 5][0], c == c[nuclei == 5][0])
    assert mrec['grown'] == record['grown']


def test_ops_record_lists_left_nucleus_with_reason():
    image, nuclei, cells, _t = _field(nucleus_radius=7)
    options = measure._nucleus_pairing_options({'cellless_nuclei': 'grow'})
    *_x, record = _pair_nuclei_with_cells(nuclei, cells, options, cell_image=image)
    assert record['cellless_left'] == {5: 'too_small'}
    assert record['grown'] == {}


def test_default_unchanged():
    from spacr.ops_settings import OPS_DEFAULTS

    assert measure._nucleus_pairing_options({})['cellless_nuclei'] == 'drop'
    assert OPS_DEFAULTS['ops_ph_cellless_nuclei'] == 'drop'
    assert OPS_DEFAULTS['ops_ph_cellless_grow_min_nucleus_px'] == 200.0
    assert measure._nucleus_pairing_options(
        {})['cellless_grow_min_nucleus_px'] == 200.0
    assert measure._nucleus_pairing_options(
        {'ops_ph_cellless_grow_min_nucleus_px': 90}, prefix='ops_ph_'
    )['cellless_grow_min_nucleus_px'] == 90.0
    image, nuclei, cells, _t = _field()
    record = {}
    options = measure._nucleus_pairing_options({})
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=options, record=record, cell_image=image)
    assert np.array_equal(c, cells) and 'grown' not in record
