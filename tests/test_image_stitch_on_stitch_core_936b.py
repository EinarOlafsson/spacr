"""Item 936b: image import stitches through the shared stitch core.

``spacr.image_stitch`` placed tiles by walking the measured displacements
out from the first tile and averaged overlaps with equal weights. It now
solves every believed displacement together with
``spacr.stitch_core.solve_positions`` (the solve of Align & Stitch and the
OPS core), blends with the OPS distance feather
(``spacr.stitch_core.feather_weights``) and scores overlaps with
``spacr.stitch_core._ncc``. The search over every displacement of tiles whose
overlap is unknown (``_sliding_ncc``) stays, as decided in item D1.
"""
from __future__ import annotations

import numpy as np
import pytest
import tifffile

import spacr.image_stitch as image_stitch
import spacr.stitch_core as stitch_core
from spacr.image_stitch import Mosaic, Placement, stitch_tiles


def _replies(monkeypatch, values):
    """Make ``_pair_shift`` answer ``values`` in grid order."""
    replies = iter(values)
    monkeypatch.setattr(image_stitch, "_pair_shift",
                        lambda _first, _second, _axis: next(replies))


def test_a_loop_that_disagrees_is_solved_not_walked(monkeypatch):
    """Four tiles whose four edges disagree by 4 px share the error."""
    _replies(monkeypatch, [((0, 90), 1.0), ((90, 0), 1.0),
                           ((90, 0), 1.0), ((0, 94), 1.0)])
    images = [np.zeros((100, 100), np.uint16) for _ in range(4)]
    mosaic = image_stitch._mosaic_by_correlation(
        images, [1, 2, 3, 4], 2, 2, "row_major", 100, 100)
    placed = {p.tile: (p.y, p.x) for p in mosaic.placements}
    # The OPS solve spreads the 4 px over the four edges, 1 px each: from
    # tile 1, tile 2 at x 91, tile 3 at x -1 and tile 4 at x 92; the mosaic
    # starts at the leftmost pixel. A walk put all 4 px on one seam.
    assert placed == {1: (0, 1), 2: (0, 92), 3: (90, 0), 4: (90, 93)}


def test_consistent_pairs_place_the_tiles_as_the_walk_did(monkeypatch):
    """Consistent pairs place every tile exactly where the walk did."""
    _replies(monkeypatch, [((0, 90), 1.0), ((90, 0), 1.0),
                           ((90, 0), 1.0), ((0, 90), 1.0)])
    images = [np.zeros((100, 100), np.uint16) for _ in range(4)]
    mosaic = image_stitch._mosaic_by_correlation(
        images, [1, 2, 3, 4], 2, 2, "row_major", 100, 100)
    assert {p.tile: (p.y, p.x) for p in mosaic.placements} == {
        1: (0, 0), 2: (0, 90), 3: (90, 0), 4: (90, 90)}


def test_the_placement_goes_through_the_core_solve(monkeypatch):
    """The planner asks stitch_core.solve_positions, gauge 'lowest_site' (OPS)."""
    calls = []
    solve = stitch_core.solve_positions

    def counted(*args, **kwargs):
        calls.append(kwargs.get("gauge"))
        return solve(*args, **kwargs)

    monkeypatch.setattr(stitch_core, "solve_positions", counted)
    _replies(monkeypatch, [((0, 4), 1.0)])
    images = [np.zeros((8, 8), np.uint16) for _ in range(2)]
    image_stitch._mosaic_by_correlation(images, [1, 2], 1, 2, "row_major", 8, 8)
    assert calls == ["lowest_site"]


def test_the_overlap_is_blended_by_the_ops_feather(tmp_path):
    """Each tile weighs a pixel by its distance to the tile edge, plus one."""
    left = np.full((64, 64), 100, np.uint16)
    right = np.full((64, 64), 200, np.uint16)
    tifffile.imwrite(str(tmp_path / "a.tif"), left)
    tifffile.imwrite(str(tmp_path / "b.tif"), right)
    mosaic = Mosaic(placements=(Placement(1, 0, 0, 0, 0), Placement(2, 0, 1, 0, 48)),
                    height=64, width=112, rows=1, cols=2, arrangement="row_major",
                    how="correlated", confidence=1.0, overlap=(0, 16))
    stitched, _ = stitch_tiles([tmp_path / "a.tif", tmp_path / "b.tif"], mosaic=mosaic)
    weight = stitch_core.feather_weights((64, 64), (0, 64), (0, 64), mode="distance")
    expected = (100 * weight[32, 48] + 200 * weight[32, 0]) / (weight[32, 48] + weight[32, 0])
    assert stitched[32, 48] == int(np.rint(expected))
    assert stitched[32, 48] == 106
    assert stitched[0, 48] == 150


def test_the_overlap_score_is_the_core_ncc():
    """_score_overlap is stitch_core._ncc of the shared region."""
    rng = np.random.default_rng(5)
    first = rng.normal(size=(40, 50))
    second = np.roll(first, -30, axis=1) + rng.normal(scale=0.1, size=(40, 50))
    score = image_stitch._score_overlap(first, second, 0, 30)
    assert score == pytest.approx(stitch_core._ncc(first[:, 30:], second[:, :20]), abs=0)
