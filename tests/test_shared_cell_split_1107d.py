"""Item 1107d (A): the second nucleus that shared_cell_split 'evidence' keeps
in its cell is offered to cellless_nuclei 'grow'.

Step 3 ('grow') runs before step 5 (the split), so a nucleus left without a
cell of its own by 'evidence' (binucleate_or_lobed_kept) was never grown. A
second pass of the one grow implementation now runs after the split, for
those nuclei only. A cell never loses a pixel: a kept nucleus inside its
cell stays there as a second nucleus ('inside_cell'); one lying mostly
outside its cell grows into unlabelled foreground and owns that new cell.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (170, 280)
CELL = 50


def _disk(centre, radius):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def _ellipse(centre, radii):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (((yy - centre[0]) / radii[0]) ** 2
            + ((xx - centre[1]) / radii[1]) ** 2 <= 1)


def _field(kind):
    """Cell 50 (centre (60, 80), cols 20-140) with nuclei 51 and 52 joined by
    a continuous DAPI bridge (no valley, so 'evidence' keeps the cell whole),
    and reference cells 5, 6, 7 with round nuclei.

    'straddle': nucleus 52 (r 9, centre col 145) lies mostly outside cell 50,
    next to free cell-stain foreground; 'inside': nucleus 52 lies inside."""
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    cells[_ellipse((60, 80), (35, 60))] = CELL
    for label, centre in ((5, (140, 40)), (6, (140, 130)), (7, (140, 230))):
        cells[_ellipse(centre, (20, 30))] = label
        nuclei[_disk(centre, 10)] = label + 200
    nuclei[_disk((60, 110), 11)] = 51
    centre52 = (60, 145) if kind == 'straddle' else (60, 75)
    nuclei[_disk(centre52, 9)] = 52
    bridge = np.zeros(SHAPE, bool)
    lo, hi = sorted((centre52[1], 110))
    bridge[56:65, lo:hi] = True
    dna = gaussian_filter(((nuclei > 0) | bridge).astype(np.float32), 1.0)
    dna = (dna + 0.05).astype(np.float32)
    body = (cells > 0) | _ellipse((60, 172), (24, 30))
    image = gaussian_filter(body.astype(np.float32), 1.0) + 0.05
    return nuclei, cells, dna, image.astype(np.float32)


def _options(**extra):
    return measure._nucleus_pairing_options(dict(extra))


def _run(kind, **extra):
    nuclei, cells, dna, image = _field(kind)
    record = {}
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='evidence', **extra), dna=dna,
        record=record, cell_image=image)
    return nuclei, cells, n, c, record


def _no_cell_loses_pixels(cells, c):
    for label in np.unique(cells[cells > 0]):
        assert np.array_equal(c == label, cells == label), label


def test_field_geometry():
    nuclei, cells, _, _ = _field('straddle')
    n52 = nuclei == 52
    inside = int((n52 & (cells == CELL)).sum())
    assert 0 < inside < int(n52.sum()) - inside
    nuclei, cells, _, _ = _field('inside')
    assert ((nuclei == 52) & (cells == CELL)).sum() == (nuclei == 52).sum()


def test_kept_nucleus_mostly_outside_its_cell_is_grown():
    nuclei, cells, n, c, record = _run('straddle', cellless_nuclei='grow')
    audit = record['shared_cell_split']
    assert audit['kept_whole'] == {CELL: 'binucleate_or_lobed_kept'}
    assert set(audit['kept_grown']) == {52}
    new = audit['kept_grown'][52]
    assert new not in np.unique(cells)
    # every existing cell keeps every pixel; the new cell takes free pixels
    _no_cell_loses_pixels(cells, c)
    grown = c == new
    assert grown.sum() > (nuclei == 52).sum()
    assert not (grown & (cells > 0)).any()
    # the nucleus belongs to the grown cell alone, as after step 2
    assert not ((n == 52) & (c == CELL)).any()
    assert ((n == 52) & grown).sum() == ((nuclei == 52) & (cells == 0)).sum()
    assert 52 not in audit['dropped']
    assert record['grown'][52] == new
    assert record['grown_cells'] == 1
    assert record['nuclei_per_cell'][CELL] == 1
    assert CELL not in record['binucleate']


def test_kept_nucleus_inside_its_cell_stays_as_second_nucleus():
    nuclei, cells, n, c, record = _run('inside', cellless_nuclei='grow')
    assert np.array_equal(c, cells) and np.array_equal(n, nuclei)
    audit = record['shared_cell_split']
    assert audit['kept_whole'] == {CELL: 'binucleate_or_lobed_kept'}
    assert audit['kept_grown'] == {}
    assert audit['kept_grow_reasons'] == {52: 'inside_cell'}
    assert audit['dropped'] == {52: 'binucleate_or_lobed_kept'}
    assert record['nuclei_per_cell'][CELL] == 2
    assert CELL in record['binucleate']


def test_without_grow_the_kept_nucleus_is_not_grown():
    nuclei, cells, n, c, record = _run('straddle')
    assert np.array_equal(c, cells)
    audit = record['shared_cell_split']
    assert 'kept_grown' not in audit
    assert audit['dropped'] == {52: 'binucleate_or_lobed_kept'}


def test_first_grow_pass_and_split_are_unchanged():
    """The cells of step 3 and step 5 are byte-identical with the second
    pass: it only adds labels after them."""
    nuclei, cells, dna, image = _field('straddle')
    extra = (cells == 0) & _disk((20, 250), 10)
    nuclei[extra] = 99   # a cell-less nucleus grown by step 3
    image = image + gaussian_filter(
        _disk((22, 245), 18).astype(np.float32), 1.0)
    record = {}
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(),
        options=_options(shared_cell_split='evidence', cellless_nuclei='grow'),
        dna=dna, record=record, cell_image=image)
    alone = cells.copy()
    first = measure._grow_cells_for_cellless_nuclei(
        nuclei.copy(), alone, image)[0]
    assert set(first) == {99} and record['grown'][99] == first[99]
    assert np.array_equal(c == first[99], alone == first[99])
    _no_cell_loses_pixels(cells, c)
    assert set(record['grown']) == {99, 52}
    assert record['grown'][52] > record['grown'][99]


def test_ops_pairing_keys_the_grown_kept_nucleus():
    nuclei, cells, dna, image = _field('straddle')
    on, oc, counts, rec = _pair_nuclei_with_cells(
        nuclei, cells,
        _options(shared_cell_split='evidence', cellless_nuclei='grow'),
        dna=dna, cell_image=image)
    audit = rec['shared_cell_split']
    key = audit['kept_grown'][52]
    assert key > 0
    assert on[nuclei == 52].max() == key
    assert (oc == key).sum() > 0
    assert audit['kept_grow_reasons'] == {}
    old = int(oc[cells == CELL][0])
    assert np.array_equal(oc == old, cells == CELL)
