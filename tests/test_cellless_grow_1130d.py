"""Item 1130d: a grown cell over the cap is cut where the field's own cells
end (the stain level on their outlines), not at the steepest stain edge, so
grown cells reach the normal size; the p90 cap is only an upper limit.

Evidence: the 1130c re-run on 48 fields gave grown/normal area 0.56 (CI
0.52-0.61) and IoU 0.425 between the field 228 and 244 copies (normal cells
0.874); the strongest-edge cut stopped at the bright perinuclear core.
"""
import numpy as np

from spacr import measure
from spacr.ops_sample import _pair_nuclei_with_cells

SHAPE = (300, 480)
CORE, CYTO, SHEET, BACKGROUND = 250.0, 150.0, 90.0, 10.0


def _disk(centre, radius):
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    return (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius ** 2


def _cell(image, centre, radius):
    """A cell with a bright core (half its radius) and a dimmer cytoplasm:
    the steepest edge is the core, the cell ends at the cytoplasm edge."""
    image[_disk(centre, radius)] = CYTO
    image[_disk(centre, radius / 2)] = CORE
    return _disk(centre, radius)


def _field(seed=3):
    """Normal cells and three cells that lost their label share one stained
    sheet, so the foreground around a cell-less nucleus is far over the cap."""
    rng = np.random.default_rng(seed)
    image = np.full(SHAPE, BACKGROUND, np.float32)
    sheet = np.zeros(SHAPE, bool)
    sheet[115:186, 10:470] = True
    image[sheet] = SHEET
    cells = np.zeros(SHAPE, np.int32)
    nuclei = np.zeros(SHAPE, np.int32)
    normal = [((40, 40), 28), ((40, 130), 30), ((40, 220), 32),
              ((40, 310), 29), ((40, 400), 31), ((260, 40), 30),
              ((260, 130), 31), ((260, 220), 29), ((260, 310), 30),
              ((260, 400), 33), ((150, 400), 30)]
    for k, (centre, radius) in enumerate(normal, start=1):
        cells[_cell(image, centre, radius)] = k
        nuclei[_disk(centre, 9)] = k
    planted = {100: ((150, 60), 29), 101: ((150, 170), 31), 102: ((150, 280), 30)}
    for label, (centre, radius) in planted.items():
        _cell(image, centre, radius)
        nuclei[_disk(centre, 9)] = label
    image += rng.normal(0, 2.0, SHAPE).astype(np.float32)
    return image, nuclei, cells, planted


def _options():
    return measure._nucleus_pairing_options({'cellless_nuclei': 'grow'})


def test_setup_foreground_runs_over_the_cap():
    image, nuclei, cells, planted = _field()
    seeds = np.where(nuclei >= 100, nuclei, 0)
    smooth, _level, levels = measure._grow_levels(image, cells, nuclei, seeds)
    # the sheet is foreground: growing to the level alone would flood it
    assert all(level < SHEET for level in levels.values())


def test_grown_cells_reach_the_planted_size():
    image, nuclei, cells, planted = _field()
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=record,
        cell_image=image)
    assert record['grown_cells'] == len(planted)
    cap = record['grow_cap_px']
    for label, (centre, radius) in planted.items():
        truth = _disk(centre, radius)
        grown = c == record['grown'][label]
        ratio = grown.sum() / truth.sum()
        assert 0.85 <= ratio <= 1.15, (label, ratio)
        assert grown.sum() <= cap
        iou = (grown & truth).sum() / (grown | truth).sum()
        assert iou >= 0.85, (label, iou)
    assert record['grow_border_level'] is not None
    assert SHEET + 10 < record["grow_border_level"] < CYTO


def test_existing_footprints_byte_identical():
    image, nuclei, cells, _planted = _field()
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=record,
        cell_image=image)
    assert np.array_equal(c[cells > 0], cells[cells > 0])
    for label in np.unique(cells[cells > 0]):
        assert np.array_equal(c == label, cells == label)


def test_ops_audit_carries_the_border_level():
    image, nuclei, cells, planted = _field()
    on, oc, counts, record = _pair_nuclei_with_cells(
        nuclei, cells, _options(), cell_image=image)
    assert counts['grown_cells'] == len(planted)
    assert record['grow_border_level'] is not None
    for label in np.unique(cells[cells > 0]):
        out = np.unique(oc[cells == label])
        assert out.size == 1 and np.array_equal(oc == out[0], cells == label)


def test_cap_stays_an_upper_limit():
    """A flat sheet with no cell edge: the cut at the outline level keeps
    the whole sheet, so the cap truncates to a compact cell of the cap size."""
    image, nuclei, cells, _planted = _field()
    flat = image.copy()
    for label in (100, 101, 102):
        flat[_disk(_planted[label][0], _planted[label][1])] = 200.0
    flat[115:186, 10:340] = np.maximum(flat[115:186, 10:340], 200.0)
    flat[cells > 0] = image[cells > 0]
    record = {}
    _n, c, *_ = measure._assign_nuclei_to_cells(
        nuclei.copy(), cells.copy(), options=_options(), record=record,
        cell_image=flat)
    cap = record['grow_cap_px']
    for label in record['grown']:
        assert (c == record['grown'][label]).sum() <= cap + 1
