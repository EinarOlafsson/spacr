"""Item 1191: ``spacr.ops_stitch`` on refused pairs, empty wells and the worker helpers.

Hand-built wells and small synthetic tiles; the registration and the solve are the real ones.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_stitch as st
from spacr.ops_layout import WellLayout, round_well_layout
from spacr.ops_register import Registration


def _refused():
    """A registration that did not pass."""
    return Registration(dy=0, dx=0, peak_ratio=0.0, accepted=False, backend="none")


def _layout():
    """A round well of 37 fields."""
    return round_well_layout(37)


def test_a_well_with_no_placed_tile_has_an_empty_canvas_and_no_residual():
    well = st.StitchedWell(placements={}, edges={(0, 1): _refused()}, tile_shape=(32, 32),
                           layout=_layout(), overlap=8)
    assert well.canvas == (0, 0) and well.placed == 0 and well.accepted == 0 and well.proposed == 1
    assert well.residuals.size == 0
    assert "residual n/a" in well.summary()
    assert well.canvas_agrees() is False


def test_residuals_skip_refused_edges_and_edges_to_unplaced_tiles():
    edges = {(0, 1): Registration(dy=0, dx=30, peak_ratio=9.0, accepted=True, backend="numpy"),
             (1, 2): _refused(),
             (0, 3): (0, 30)}
    well = st.StitchedWell(placements={0: (0.0, 0.0), 1: (0.0, 31.0), 2: (0.0, 60.0)}, edges=edges,
                           tile_shape=(32, 32), layout=_layout(), overlap=8)
    assert well.residuals.tolist() == [1.0]
    assert well.canvas == (32, 92)
    assert "residual median 1.00 px  max 1.00 px" in well.summary()


def test_the_canvas_is_checked_against_the_layout_within_a_tolerance():
    layout = _layout()
    well = st.StitchedWell(placements={0: (0.0, 0.0)}, edges={}, tile_shape=(32, 32), layout=layout, overlap=8)
    assert well.canvas_agrees(tolerance=10.0) is True
    assert well.canvas_agrees(tolerance=0.001) is False
    empty = st.StitchedWell(placements={0: (0.0, 0.0)}, edges={}, tile_shape=(32, 32),
                            layout=WellLayout(columns=0), overlap=None)
    assert empty.expected_canvas[1] == 32


def test_a_pair_that_cannot_be_cut_or_registered_is_recorded_as_refused():
    tiles = {0: np.zeros((32, 32)), 1: np.zeros((32, 20)), 2: np.zeros((32, 32))}
    found = {}
    tasks = list(st._edge_strips(tiles.__getitem__, [(0, 1, "horizontal"), (0, 2, "diagonal"),
                                                     (0, 9, "horizontal"), (0, 2, "vertical")],
                                 0.3, {}, found))
    assert [t[0] for t in tasks] == [(0, 2)]
    assert set(found) == {(0, 1), (0, 2), (0, 9)}
    assert all(not one.accepted for one in found.values())
    pair, one = st._edge_task(((5, 6), np.zeros((4, 4)), np.zeros((4, 4)), "horizontal", 4, {"bogus": 1}))
    assert pair == (5, 6) and one.accepted is False and one.backend == "none"
    assert st._failed_edge().backend == "none"


def test_a_serial_stitch_of_a_subset_records_unreadable_pairs_as_refused():
    sites = list(range(37))
    rng = np.random.default_rng(5)
    scene = rng.normal(size=(400, 400))

    def tile(site):
        """A tile of the scene; one site cannot be read."""
        if site == 5:
            raise OSError("unreadable tile")
        row, column = divmod(site, 7)
        return scene[row * 24:row * 24 + 32, column * 24:column * 24 + 32]

    well = st.stitch_well(tile, sites=sites, overlap=8, tolerance=4)
    assert well.placed == 37 and well.layout.site_count == 37
    refused = [pair for pair, one in well.edges.items() if not one.accepted]
    assert any(5 in pair for pair in refused)
    with pytest.raises(ValueError, match="no sites cannot be stitched|with no sites"):
        st.stitch_well(tile, layout=round_well_layout(37), sites=[])
    with pytest.raises(ValueError, match="is a 2-D field"):
        st.stitch_well({0: np.zeros((4, 4, 3))}, sites=[0])


def test_a_layout_that_expects_no_canvas_never_agrees():
    flat = st.StitchedWell(placements={0: (0.0, 0.0)}, edges={}, tile_shape=(0, 0), layout=_layout())
    assert flat.expected_canvas == (0, 0) and flat.canvas_agrees() is False
