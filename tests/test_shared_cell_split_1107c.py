"""Item 1107c: shared_cell_split 'evidence' splits a cell between two nuclei
only when the nuclei are clearly distinct.

Paper's audit of 97 random 'watershed' splits: most were false (one round
cell cut in two, or one nucleus over-segmented into lobes, cuts sometimes
crossing a nucleus), and the cell stain cannot judge a split (real borders
are only a ~5 % ridge, AUC 0.69). 'evidence' therefore asks the nucleus
stain: a DAPI valley between the two nuclei, a centroid distance of at least
the median nuclear diameter of the field, both nuclei of at least
shared_cell_split_min_nucleus_px, and a cut that crosses no nucleus; plus a
cellprob dip along the cut when a cellprob map is given. Otherwise the cell
stays whole (binucleate_or_lobed_kept) and the second nucleus has no cell.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (160, 260)
CELL = 50


def _disk(centre, radius):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def _ellipse(centre, radii):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (((yy - centre[0]) / radii[0]) ** 2
            + ((xx - centre[1]) / radii[1]) ** 2 <= 1)


def _field(kind):
    """Cell 50 (centre (60, 80)) with two candidate nuclei 51 and 52, and
    three reference cells 5, 6, 7 with round nuclei of diameter ~20 px, so
    the field median nuclear diameter is ~20 px."""
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    cells[_ellipse((60, 80), (35, 60))] = CELL
    for label, centre in ((5, (135, 40)), (6, (135, 130)), (7, (60, 215))):
        cells[_ellipse(centre, (20, 30))] = label
        nuclei[_disk(centre, 10)] = label + 200
    if kind in ('distinct', 'crossing'):
        nuclei[_disk((60, 50), 10)] = 51
        nuclei[_disk((60, 110), 10)] = 52
        if kind == 'crossing':
            # a small nucleus on the midline, off the line joining 51 and 52
            nuclei[_disk((35, 80), 5)] = 53
    elif kind == 'lobed':
        # one continuous DAPI blob segmented into two touching halves
        blob = _ellipse((60, 80), (12, 26))
        xx = np.arange(SHAPE[1])[None, :]
        nuclei[blob & (xx < 80)] = 51
        nuclei[blob & (xx >= 80)] = 52
    elif kind == 'close':
        # two narrow nuclei with a 3-px gap, centroids 16 px apart
        nuclei[_ellipse((60, 72), (12, 6))] = 51
        nuclei[_ellipse((60, 88), (12, 6))] = 52
    dna = gaussian_filter((nuclei > 0).astype(np.float32), 1.0) + 0.05
    return nuclei, cells, dna.astype(np.float32)


def _options(**extra):
    return measure._nucleus_pairing_options(dict(extra))


def _run(kind, mode='evidence', **kw):
    nuclei, cells, dna = _field(kind)
    record = {}
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(shared_cell_split=mode),
        dna=dna, record=record, **kw)
    return nuclei, cells, n, c, record


def _others_identical(cells, c):
    for label in (5, 6, 7):
        assert np.array_equal(c == label, cells == label)


def test_mode_is_registered_and_off_by_default():
    assert 'evidence' in measure._SHARED_CELL_SPLIT_MODES
    assert _options()['shared_cell_split'] == 'off'
    assert measure._nucleus_pairing_active(_options(shared_cell_split='evidence'))
    assert measure._nucleus_pairing_options(
        {'ops_ph_shared_cell_split': 'evidence'}, prefix='ops_ph_'
    )['shared_cell_split'] == 'evidence'


def test_field_geometry():
    for kind in ('distinct', 'lobed', 'close', 'crossing'):
        nuclei, cells, _ = _field(kind)
        for n in (51, 52):
            area = (nuclei == n).sum()
            assert area >= 200, (kind, n, area)
            assert ((nuclei == n) & (cells == CELL)).sum() == area


def test_a_distinct_nuclei_with_a_dapi_gap_are_split():
    nuclei, cells, n, c, record = _run('distinct')
    _others_identical(cells, c)
    parts = np.unique(c[cells == CELL])
    assert parts.size == 2 and 0 not in parts
    assert np.array_equal(np.isin(c, parts), cells == CELL)
    audit = record['shared_cell_split']
    assert set(audit['split']) == {CELL}
    assert audit['kept_whole'] == {}
    (cand,) = audit['candidates']
    assert cand['cell'] == CELL and sorted(cand['nuclei']) == [51, 52]
    assert cand['split'] is True and cand['failed'] == []
    assert cand['valley_depth'] > 0.9
    assert cand['distance_ratio'] == pytest.approx(3.0, abs=0.1)
    assert cand['crosses_nucleus'] is False
    assert min(cand['sizes_px']) >= 200
    assert cand['boundary_signal'] == 'none'
    assert audit['median_diameter_px'] == pytest.approx(20.0, abs=1.0)


def test_b_lobed_nucleus_is_kept_and_second_piece_has_no_cell():
    nuclei, cells, n, c, record = _run('lobed')
    assert np.array_equal(c, cells)
    audit = record['shared_cell_split']
    assert audit['split'] == {}
    assert audit['kept_whole'] == {CELL: 'binucleate_or_lobed_kept'}
    (cand,) = audit['candidates']
    assert cand['split'] is False
    assert 'valley' in cand['failed']
    assert cand['valley_depth'] < 0.2
    # the smaller (or later) piece is the one without a cell
    assert len([v for v in audit['dropped'].values()
                if v == 'binucleate_or_lobed_kept']) == 1
    # OPS: one cell, one paired nucleus; the second piece is cell-less
    on, oc, counts, rec = _pair_nuclei_with_cells(
        nuclei, cells, _options(shared_cell_split='evidence'),
        dna=_field('lobed')[2])
    key = int(oc[cells == CELL][0])
    assert np.array_equal(oc == key, cells == CELL)
    dropped = [k for k, v in rec['shared_cell_split']['dropped'].items()
               if v == 'binucleate_or_lobed_kept']
    assert len(dropped) == 1 and not on[nuclei == dropped[0]].any()
    assert rec['shared_cell_split']['kept_whole'] == {
        CELL: 'binucleate_or_lobed_kept'}
    assert rec['shared_cell_split']['candidates'][0]['valley_depth'] < 0.2


def test_c_nuclei_closer_than_the_median_diameter_are_kept():
    nuclei, cells, n, c, record = _run('close')
    assert np.array_equal(c, cells)
    (cand,) = record['shared_cell_split']['candidates']
    assert cand['distance_ratio'] < 1.0
    assert 'distance' in cand['failed'] and cand['split'] is False
    assert record['shared_cell_split']['kept_whole'] == {
        CELL: 'binucleate_or_lobed_kept'}


def test_d_a_cut_across_a_nucleus_is_kept():
    nuclei, cells, n, c, record = _run('crossing')
    assert np.array_equal(c, cells)
    audit = record['shared_cell_split']
    (cand,) = audit['candidates']
    assert cand['crosses_nucleus'] is True
    assert cand['failed'] == ['crosses_nucleus']
    assert cand['valley_depth'] > 0.9 and cand['distance_ratio'] > 1
    assert audit['dropped'][53] == 'below_min_nucleus_px'
    assert audit['kept_whole'] == {CELL: 'binucleate_or_lobed_kept'}


def test_cellprob_is_the_independent_boundary_signal():
    nuclei, cells, dna = _field('distinct')
    flat = np.full(SHAPE, 4.0, np.float32)
    for prob, expect in ((flat, False), (None, True)):
        record = {}
        _n, c, *_ = measure._assign_nuclei_to_cells(
            nuclei.copy(), cells.copy(),
            options=_options(shared_cell_split='evidence'), dna=dna,
            record=record, cellprob=prob)
        (cand,) = record['shared_cell_split']['candidates']
        assert cand['split'] is expect
    dip = flat.copy()
    dip[:, 78:83] = 0.0
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='evidence'), dna=dna,
        record=record, cellprob=dip)
    (cand,) = record['shared_cell_split']['candidates']
    assert cand['boundary_signal'] == 'cellprob'
    assert cand['cellprob_dip'] > 2 and cand['split'] is True
    assert np.unique(c[cells == CELL]).size == 2


def test_no_dna_keeps_the_cell():
    nuclei, cells, _ = _field('distinct')
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='evidence'), record=record)
    assert np.array_equal(c, cells)
    (cand,) = record['shared_cell_split']['candidates']
    assert cand['valley_depth'] is None and 'valley' in cand['failed']


def test_e_off_is_identical_and_watershed_unchanged():
    for kind in ('distinct', 'lobed', 'close', 'crossing'):
        nuclei, cells, dna = _field(kind)
        n0, c0, *_ = measure._assign_nuclei_to_cells(nuclei.copy(), cells.copy())
        rec = {}
        n1, c1, *_ = measure._assign_nuclei_to_cells(
            nuclei.copy(), cells.copy(), options=_options(), dna=dna,
            record=rec)
        assert np.array_equal(n0, n1) and np.array_equal(c0, c1)
        assert 'shared_cell_split' not in rec
        base = _pair_nuclei_with_cells(nuclei, cells)
        off = _pair_nuclei_with_cells(nuclei, cells,
                                      _options(shared_cell_split='off'))
        assert np.array_equal(base[0], off[0]) and np.array_equal(base[1], off[1])
        assert base[2] == off[2] and off[3] is None
        # 'watershed' still splits every one of these cells
        _n, _c, _nn, cw, recw = _run(kind, mode='watershed')
        assert set(recw['shared_cell_split']['split']) == {CELL}
        assert 'candidates' not in recw['shared_cell_split']


def test_ops_pairing_reads_the_nucleus_stain():
    from spacr.ops_engine import _ph_pairing_stain

    stack = np.zeros((8, 8, 2), np.float32)
    stain = _ph_pairing_stain(stack, ['DAPI', 'AF750'],
                              {'ops_ph_shared_cell_split': 'evidence'})
    assert stain is not None and stain.shape == (8, 8)
