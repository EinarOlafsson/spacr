"""Item 1107: a raw cell holding two or more substantial nuclei is split
between them (watershed seeded by its nuclei), so the smaller nucleus is no
longer silently dropped by the one-nucleus-per-cell pairing.

Evidence: plate A, well A1, field 228, raw cell 124 holds nuclei 128
(469 px, the physical nucleus 225396), 139 (1,477 px) and 142 (64 px); the
pairing kept 139 and dropped 128.
"""
import numpy as np
import pytest

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (200, 320)


def _disk(centre, radius):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def _ellipse(centre, radii):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (((yy - centre[0]) / radii[0]) ** 2
            + ((xx - centre[1]) / radii[1]) ** 2 <= 1)


def _field():
    """Cell 124 holds nuclei 128 (~470 px), 139 (~1,480 px) and 142
    (~64 px); cells 5, 6 and 7 each hold one nucleus."""
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    cells[_ellipse((70, 95), (55, 85))] = 124
    nuclei[_disk((70, 50), 12.2)] = 128
    nuclei[_disk((70, 125), 21.7)] = 139
    nuclei[_disk((115, 95), 4.5)] = 142
    for label, centre in ((5, (170, 60)), (6, (170, 180)), (7, (60, 260))):
        cells[_ellipse(centre, (25, 30))] = label
        nuclei[_disk(centre, 9)] = label + 200
    return nuclei, cells


def _options(**extra):
    return measure._nucleus_pairing_options(dict(extra))


def test_field_matches_the_evidence():
    nuclei, cells = _field()
    assert 440 <= (nuclei == 128).sum() <= 500
    assert 1430 <= (nuclei == 139).sum() <= 1530
    assert 55 <= (nuclei == 142).sum() <= 75
    for n in (128, 139, 142):
        assert ((nuclei == n) & (cells == 124)).sum() == (nuclei == n).sum()


def test_option_is_off_by_default():
    options = _options()
    assert options['shared_cell_split'] == 'off'
    assert options['shared_cell_split_min_nucleus_px'] == 200.0
    assert not measure._nucleus_pairing_active(options)
    assert measure._nucleus_pairing_active(_options(shared_cell_split='watershed'))
    with pytest.raises(ValueError):
        _options(shared_cell_split='bogus')


def test_split_measure_gives_each_substantial_nucleus_a_cell():
    nuclei, cells = _field()
    record = {}
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='watershed'), record=record)
    # other cells byte-identical
    for label in (5, 6, 7):
        assert np.array_equal(c == label, cells == label)
    # cell 124 is now two cells covering exactly its old footprint
    parts = np.unique(c[cells == 124])
    assert parts.size == 2 and 0 not in parts
    assert np.array_equal(np.isin(c, parts), cells == 124)
    owner = {k: int(np.bincount(c[n == k]).argmax()) for k in (128, 139)}
    assert owner[139] == 124            # the largest nucleus keeps the label
    assert owner[128] != 124 and owner[128] in parts
    assert owner[128] == int(cells.max()) + 1
    # each part holds one substantial nucleus
    for part in parts:
        held = set(np.unique(n[(c == part) & (n > 0)])) - {142}
        assert len(held) == 1
    split = record['shared_cell_split']
    assert split['split'] == {124: {139: 124, 128: owner[128]}}
    assert split['dropped'] == {142: 'below_min_nucleus_px'}


def test_split_ops_pairs_both_nuclei_and_logs_the_fragment():
    nuclei, cells = _field()
    base_n, base_c, base_counts, _ = _pair_nuclei_with_cells(nuclei, cells)
    assert base_counts['paired'] == 4
    assert not (base_n[nuclei == 128]).any()       # the bug: 128 dropped
    on, oc, counts, record = _pair_nuclei_with_cells(
        nuclei, cells, _options(shared_cell_split='watershed'))
    assert counts['paired'] == 5
    assert counts['split_cells'] == 1
    k128 = int(on[nuclei == 128].max())
    k139 = int(on[nuclei == 139].max())
    assert k128 > 0 and k139 > 0 and k128 != k139
    assert np.array_equal(oc == k128, (on == k128) | (oc == k128))
    assert int(np.bincount(oc[nuclei == 128]).argmax()) == k128
    assert int(np.bincount(oc[nuclei == 139]).argmax()) == k139
    # the two new cells tile the old footprint
    assert np.array_equal((oc == k128) | (oc == k139), cells == 124)
    assert 1000 < (oc == k128).sum() < (oc == k139).sum()
    # other cells identical
    for label in (5, 6, 7):
        key = int(oc[cells == label][0])
        assert np.array_equal(oc == key, cells == label)
    assert not on[nuclei == 142].any()
    audit = record['shared_cell_split']
    assert audit['split'] == {124: {139: k139, 128: k128}}
    assert audit['dropped'] == {142: 'below_min_nucleus_px'}


def test_off_is_identical_to_before():
    nuclei, cells = _field()
    base = _pair_nuclei_with_cells(nuclei, cells)
    off = _pair_nuclei_with_cells(nuclei, cells,
                                  _options(shared_cell_split='off'))
    assert np.array_equal(base[0], off[0]) and np.array_equal(base[1], off[1])
    assert base[2] == off[2] and off[3] is None
    n0, c0, *_ = measure._assign_nuclei_to_cells(nuclei.copy(), cells.copy())
    rec = {}
    n1, c1, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=rec)
    assert np.array_equal(n0, n1) and np.array_equal(c0, c1)
    assert 'shared_cell_split' not in rec


def test_min_size_keeps_a_smaller_second_nucleus_unsplit():
    nuclei, cells = _field()
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='watershed',
                         shared_cell_split_min_nucleus_px=600),
        record=record)
    assert np.array_equal(c, cells)
    assert record['shared_cell_split']['split'] == {}
    assert record['shared_cell_split']['dropped'] == {
        128: 'below_min_nucleus_px', 142: 'below_min_nucleus_px'}


def test_settings_keys_registered():
    from spacr.ops_settings import OPS_DEFAULTS, OPS_TYPES
    from spacr.ops_engine import _PH_PAIRING_KEYS
    from spacr.settings import get_measure_crop_settings

    assert OPS_DEFAULTS['ops_ph_shared_cell_split'] == 'off'
    assert OPS_DEFAULTS['ops_ph_shared_cell_split_min_nucleus_px'] == 200.0
    assert 'ops_ph_shared_cell_split' in OPS_TYPES
    assert 'ops_ph_shared_cell_split' in _PH_PAIRING_KEYS
    assert 'ops_ph_shared_cell_split_min_nucleus_px' in _PH_PAIRING_KEYS
    s = get_measure_crop_settings({})
    assert s['shared_cell_split'] == 'off'
    assert s['shared_cell_split_min_nucleus_px'] == 200.0
    assert measure._nucleus_pairing_options(
        {'ops_ph_shared_cell_split': 'watershed'}, prefix='ops_ph_'
    )['shared_cell_split'] == 'watershed'
