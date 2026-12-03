"""Item 1130c: cellless_nuclei 'grow' never takes a nucleus from an existing
cell, lists every grown nucleus in the audit, and stops at a cell-signal
boundary before the size cap."""
import numpy as np

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (300, 420)


def _ellipse(centre, radii):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return ((yy - centre[0]) / radii[0]) ** 2 + ((xx - centre[1]) / radii[1]) ** 2 <= 1


def _disk(centre, radius):
    return _ellipse(centre, (radius, radius))


def _stealing_field(seed=0):
    """Cell 1 owns only nucleus 10, which lies mostly outside it, in the
    bright footprint of a cell that lost its label (seed nucleus 20)."""
    rng = np.random.default_rng(seed)
    image = np.full(SHAPE, 10.0, np.float32)
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    a = _ellipse((60, 60), (34, 36))
    missing = _ellipse((60, 130), (35, 35))
    image[a | missing] = 200.0
    cells[a] = 1
    nuclei[_disk((60, 100), 12)] = 10          # ~450 px, about 1/4 inside cell 1
    nuclei[_disk((60, 140), 10)] = 20          # the seed, outside every cell
    for k, centre in enumerate([(200, 60), (200, 160), (200, 260), (60, 300)]):
        shape = _ellipse(centre, (34 + k % 2, 35))
        image[shape] = 200.0
        cells[shape] = k + 2
        nuclei[_disk(centre, 10)] = k + 30
    image += rng.normal(0, 2.0, SHAPE).astype(np.float32)
    return image, nuclei, cells


def _options():
    return measure._nucleus_pairing_options({'cellless_nuclei': 'grow'})


def test_setup_nucleus_mostly_outside_its_cell():
    _image, nuclei, cells = _stealing_field()
    n10 = nuclei == 10
    assert (n10 & (cells == 1)).sum() < 0.4 * n10.sum()
    assert (n10 & (cells == 1)).sum() > 0


def test_existing_cell_keeps_its_nucleus_and_footprint_measure():
    image, nuclei, cells = _stealing_field()
    record = {}
    n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=record,
        cell_image=image)
    assert record['grown_cells'] == 1
    grown = record['grown'][20]
    # existing footprints byte-identical, no nucleus pixel of another
    # nucleus taken by the grown cell
    assert np.array_equal(c[cells > 0], cells[cells > 0])
    for label in np.unique(cells[cells > 0]):
        assert np.array_equal(c == label, cells == label)
    assert not ((c == grown) & (nuclei > 0) & (nuclei != 20)).any()
    # nucleus 10 still belongs to cell 1
    kids, parents, overlap = measure._label_overlaps(n, c)
    owned = dict(zip(*measure._best_parent(kids, parents, overlap)[:2]))
    assert owned[10] == 1 and owned[20] == grown


def test_existing_cell_keeps_its_nucleus_and_footprint_ops():
    image, nuclei, cells = _stealing_field()
    on, oc, counts, record = _pair_nuclei_with_cells(
        nuclei, cells, _options(), cell_image=image)
    assert counts['paired'] == 6
    # every existing cell footprint survives unchanged as one output cell
    for label in np.unique(cells[cells > 0]):
        out = np.unique(oc[cells == label])
        assert out.size == 1 and out[0] > 0
        assert np.array_equal(oc == out[0], cells == label)
    key_a = int(oc[cells == 1][0])
    assert int(on[(nuclei == 10) & (cells == 1)][0]) == key_a


def test_grown_nucleus_is_in_grown_keys():
    image, nuclei, cells = _stealing_field()
    on, oc, _counts, record = _pair_nuclei_with_cells(
        nuclei, cells, _options(), cell_image=image)
    assert 20 in record['grown']
    key = int(on[nuclei == 20].max())
    assert key > 0
    assert record['grown_keys'] == {key: int(oc[nuclei == 20][0])}
    assert set(record['grown']) == {20}
    assert record.get('grown_dropped', {}) == {}


def _sheet_field(seed=1):
    """Cells lost their labels inside a confluent stained sheet: each is a
    brighter dome on a sheet that is itself above the foreground level, so
    the foreground alone is far larger than the cap."""
    rng = np.random.default_rng(seed)
    image = np.full(SHAPE, 10.0, np.float32)
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    # existing cells of 1,900 to 4,500 px (cap ~ p90)
    sizes = [(25, 25), (28, 28), (30, 31), (32, 33), (34, 35), (36, 37),
             (37, 38), (38, 38)]
    centres = [(40, 40), (40, 120), (40, 200), (40, 290), (40, 375),
               (120, 375), (205, 375), (265, 290)]
    for k, (centre, radii) in enumerate(zip(centres, sizes)):
        shape = _ellipse(centre, radii)
        image[shape] = 200.0
        cells[shape] = k + 1
        nuclei[_disk(centre, 10)] = k + 1
    sheet = np.zeros(SHAPE, bool)
    sheet[90:290, 10:330] = True
    sheet &= cells == 0
    image[sheet] = 120.0
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    domes = [((130, 60), 22), ((140, 160), 27), ((150, 260), 31),
             ((235, 70), 24), ((235, 180), 29)]
    for k, (centre, radius) in enumerate(domes):
        r = np.hypot(yy - centre[0], xx - centre[1])
        inside = r <= radius
        image[inside] = 140.0 + 110.0 * (1 - (r[inside] / radius) ** 2)
        nuclei[_disk(centre, 10)] = 100 + k
    image += rng.normal(0, 2.0, SHAPE).astype(np.float32)
    return image, nuclei, cells, domes


def test_grown_sizes_follow_the_signal_not_the_cap():
    image, nuclei, cells, domes = _sheet_field()
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=record,
        cell_image=image)
    cap = record['grow_cap_px']
    assert record['grown_cells'] == len(domes)
    sizes = np.array([(c == record['grown'][100 + k]).sum()
                      for k in range(len(domes))])
    assert (sizes <= cap).all()
    at_cap = (sizes >= cap - 0.02 * cap).sum()
    assert at_cap <= 1, (sizes, cap)
    # sizes vary with the domes: the smallest dome gives a clearly smaller cell
    assert sizes.min() < 0.75 * cap
    for k, (centre, radius) in enumerate(domes):
        truth = np.pi * radius ** 2
        if truth < cap:
            assert 0.8 * truth <= sizes[k] <= 1.2 * truth, (k, sizes[k], truth)
    assert np.array_equal(c[cells > 0], cells[cells > 0])
