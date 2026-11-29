"""Item 1060a: one owner rule for reads, pixels and spots, byte-identical to the copies it replaced.

``spacr.point_ownership`` replaced four copies of "which object owns a point":
``ops_sbs.nearest_boundaries`` (the decode), ``ops_sbs._cell_mask_boundaries``
(cell_mask), ``ops_sbs.attribute_reads`` (the reads table), the cell-mask
block of ``ops_engine`` (the reads table under a cell mask) and the label
lookup of ``ops_sbs.assign_reads_to_cells``, with ``ops_decode._object_owners``
as the rule. The copies are frozen below as they stood on nightly 1d128b917b,
and the new code must give the same bytes on random fixtures, for every mode.
"""
import hashlib

import numpy as np
import pytest

from spacr import ops_decode, ops_sbs, point_ownership


def _old_nearest_boundaries(points, centroids, areas, *, neighbours=8):
    from scipy.spatial import cKDTree

    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    centres = np.asarray(centroids, dtype=float).reshape(-1, 2)
    radius = np.sqrt(np.maximum(np.asarray(areas, dtype=float).reshape(-1), 0) / np.pi)
    n = len(pts)
    gap = np.full((n, 2), np.inf)
    index = np.full((n, 2), -1, np.int64)
    if n and len(centres):
        k = min(int(neighbours), len(centres))
        distance, near = cKDTree(centres).query(pts, k=k)
        distance, near = distance.reshape(n, k), near.reshape(n, k)
        gaps = distance - radius[near]
        order = np.argsort(gaps, axis=1, kind="stable")
        gaps = np.take_along_axis(gaps, order, 1)
        near = np.take_along_axis(near, order, 1)
        gap[:, :min(2, k)] = gaps[:, :2]
        index[:, :min(2, k)] = near[:, :2]
    return gap, index


def _old_cell_mask_boundaries(points, cells):
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    cells = np.asarray(cells)
    gap = np.full((len(pts), 2), np.inf)
    gap[:, 0] = 1e30
    index = np.full((len(pts), 2), -1, np.int64)
    if len(pts):
        y = np.rint(pts[:, 0]).astype(np.int64)
        x = np.rint(pts[:, 1]).astype(np.int64)
        inside = (y >= 0) & (y < cells.shape[0]) & (x >= 0) & (x < cells.shape[1])
        label = np.zeros(len(pts), np.int64)
        label[inside] = cells[y[inside], x[inside]]
        hit = label > 0
        gap[hit, 0] = -1.0
        index[hit, 0] = label[hit] - 1
    return gap, index


def _old_attribute_reads(peaks, centroids, areas, *, footprint=10.0, tie=1.0):
    from scipy.spatial import cKDTree

    points = np.asarray(peaks, dtype=float).reshape(-1, 2)
    centres = np.asarray(centroids, dtype=float).reshape(-1, 2)
    radius = np.sqrt(np.maximum(np.asarray(areas, dtype=float).reshape(-1), 0.0) / np.pi)
    owner = np.full(points.shape[0], -1, dtype=np.int64)
    ambiguous = np.zeros(points.shape[0], dtype=bool)
    if points.shape[0] == 0 or centres.shape[0] == 0:
        return owner, ambiguous
    tree = cKDTree(centres)
    reach = float(radius.max()) + float(footprint)
    for index, found in enumerate(tree.query_ball_point(points, r=reach)):
        if not found:
            continue
        found = np.asarray(found, dtype=np.int64)
        gap = np.hypot(centres[found, 0] - points[index, 0],
                       centres[found, 1] - points[index, 1]) - radius[found]
        order = np.argsort(gap, kind="stable")
        if gap[order[0]] > footprint:
            continue
        if order.size > 1 and gap[order[1]] - gap[order[0]] < tie:
            ambiguous[index] = True
            continue
        owner[index] = int(found[order[0]])
    return owner, ambiguous


def _old_object_owners(gap, owned_first, rule, footprint):
    near = gap[:, 0] <= footprint
    ambiguous = near & ((gap[:, 1] - gap[:, 0]) < rule["tie"])
    own = near & owned_first & (bool(rule["territory"]) | ~ambiguous)
    return near, ambiguous, own


def _old_engine_cell_block(peaks, cells, footprint, tie=1.0):
    gap, index = _old_cell_mask_boundaries(peaks.astype(float), cells)
    near, ambiguous, _ = _old_object_owners(gap, index[:, 0] >= 0,
                                            {"tie": tie, "territory": False}, footprint)
    return np.where(near & ~ambiguous, index[:, 0], -1), ambiguous


def _old_cells_lookup(peaks, labels):
    label_image = np.asarray(labels)
    coords = np.asarray(peaks, dtype=np.int64).reshape(-1, 2)
    height, width = label_image.shape[-2:]
    per_cell = {}
    for index, (y, x) in enumerate(coords):
        if not (0 <= y < height and 0 <= x < width):
            continue
        cell = int(label_image[y, x])
        if cell == 0:
            continue
        per_cell.setdefault(cell, []).append(index)
    return per_cell


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _field(seed, n_nuclei=60, n_points=4000, size=256):
    rng = np.random.default_rng(seed)
    centroids = rng.uniform(5, size - 5, (n_nuclei, 2))
    areas = rng.uniform(20, 400, n_nuclei)
    if seed % 3 == 0:
        areas[:3] = 0.0
    points = rng.uniform(-5, size + 5, (n_points, 2))
    if seed % 2:
        points = np.rint(points)
    points[:20] = centroids[:20] + rng.normal(0, 0.5, (20, 2))
    owned = rng.random(n_nuclei) < 0.7
    cells = np.zeros((size, size), np.int32)
    yy, xx = np.mgrid[:size, :size]
    for i, (cy, cx) in enumerate(centroids):
        cells[np.hypot(yy - cy, xx - cx) < np.sqrt(areas[i] / np.pi) + 4] = i + 1
    return centroids, areas, points, owned, cells


SEEDS = range(12)


@pytest.mark.parametrize("seed", SEEDS)
def test_disc_candidates_are_the_nearest_boundaries_of_before(seed):
    centroids, areas, points, _, _ = _field(seed)
    for k in (1, 2, 8):
        assert _digest(*point_ownership.disc_candidates(points, centroids, areas, neighbours=k)) \
            == _digest(*_old_nearest_boundaries(points, centroids, areas, neighbours=k))
        assert _digest(*ops_sbs.nearest_boundaries(points, centroids, areas, neighbours=k)) \
            == _digest(*_old_nearest_boundaries(points, centroids, areas, neighbours=k))


@pytest.mark.parametrize("seed", SEEDS)
def test_cell_candidates_are_the_cell_mask_boundaries_of_before(seed):
    _, _, points, _, cells = _field(seed)
    old = _digest(*_old_cell_mask_boundaries(points, cells))
    assert _digest(*point_ownership.cell_candidates(points, cells)) == old
    assert _digest(*ops_sbs._cell_mask_boundaries(points, cells)) == old


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("footprint", [0.0, 3.0, 5.0, 10.0])
@pytest.mark.parametrize("tie", [0.0, 1.0, 2.5])
def test_attribute_reads_is_unchanged(seed, footprint, tie):
    centroids, areas, points, _, _ = _field(seed)
    old = _old_attribute_reads(points, centroids, areas, footprint=footprint, tie=tie)
    new = ops_sbs.attribute_reads(points, centroids, areas, footprint=footprint, tie=tie)
    assert _digest(*new) == _digest(*old)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("territory", [False, True])
@pytest.mark.parametrize("footprint", [3.0, 5.0, 10.0])
def test_the_owner_rule_is_unchanged_for_discs_and_cells(seed, territory, footprint):
    centroids, areas, points, owned, cells = _field(seed)
    rule = {"tie": 1.0, "territory": territory}
    for gap, index in (_old_nearest_boundaries(points, centroids, areas),
                       _old_cell_mask_boundaries(points, cells)):
        first = np.where(index[:, 0] >= 0, owned[np.maximum(index[:, 0], 0)], False)
        old = _old_object_owners(gap, first, rule, footprint)
        assert _digest(*point_ownership.ownership_of(gap, first, rule, footprint)) == _digest(*old)
        assert _digest(*ops_decode._object_owners(gap, first, rule, footprint)) == _digest(*old)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("footprint", [3.0, 10.0])
def test_the_reads_table_under_a_cell_mask_is_unchanged(seed, footprint):
    _, _, points, _, cells = _field(seed)
    old = _old_engine_cell_block(points, cells, footprint)
    new = point_ownership.point_owners(points, footprint=footprint, tie=1.0, cells=cells)
    assert _digest(new["owner"].astype(np.int64), new["ambiguous"]) == _digest(*old)


@pytest.mark.parametrize("seed", SEEDS)
def test_assign_reads_to_cells_is_unchanged(seed):
    _, _, points, _, cells = _field(seed)
    rng = np.random.default_rng(seed)
    barcodes = [str(b) for b in rng.choice(["AAA", "CCC", "GGG"], len(points))]
    quality = rng.random(len(points))
    old = ops_sbs._vote(_old_cells_lookup(points, cells), barcodes, quality,
                        min_reads=2, min_fraction=0.6)
    new = ops_sbs.assign_reads_to_cells(points, barcodes, cells, quality=quality)
    assert new == old


@pytest.mark.parametrize("seed", SEEDS)
def test_point_owners_reports_every_candidate(seed):
    centroids, areas, points, owned, cells = _field(seed)
    both = point_ownership.point_owners(points, footprint=3.0, centroids=centroids, areas=areas,
                                        cells=cells, owned=owned)
    disc = _old_nearest_boundaries(points, centroids, areas)
    cell = _old_cell_mask_boundaries(points, cells)
    assert _digest(both["disc_gap"], both["disc_index"]) == _digest(*disc)
    assert _digest(both["gap"], both["index"]) == _digest(*cell)
    assert np.array_equal(both["cell_index"], cell[1][:, 0])
    first = np.where(cell[1][:, 0] >= 0, owned[np.maximum(cell[1][:, 0], 0)], False)
    _, _, own = _old_object_owners(cell[0], first, {"tie": 1.0, "territory": False}, 3.0)
    assert np.array_equal(both["owner"], np.where(own, cell[1][:, 0], -1))


def test_point_owners_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match="search"):
        point_ownership.point_owners(np.zeros((1, 2)), footprint=3.0, centroids=np.zeros((1, 2)),
                                     areas=np.ones(1), search="nowhere")
    with pytest.raises(ValueError, match="needs"):
        point_ownership.point_owners(np.zeros((1, 2)), footprint=3.0)


def test_empty_fields_are_unchanged():
    for pts, cen in ((np.zeros((0, 2)), np.ones((3, 2))), (np.ones((4, 2)), np.zeros((0, 2)))):
        areas = np.ones(len(cen))
        assert _digest(*ops_sbs.attribute_reads(pts, cen, areas)) \
            == _digest(*_old_attribute_reads(pts, cen, areas))
        assert _digest(*point_ownership.disc_candidates(pts, cen, areas)) \
            == _digest(*_old_nearest_boundaries(pts, cen, areas))
