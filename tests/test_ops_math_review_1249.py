"""Item 1249: findings F4 (read border margin) and F5 (tile solve with a wrong edge)."""
import numpy as np
import pytest

from spacr.ops_settings import OPS_DEFAULTS


def _raster(rows=4, cols=3, height=900.0, width=950.0, noise=0.0):
    """The true tile positions of a raster and its edges, with normal noise in pixels."""
    rng = np.random.default_rng(1)
    truth = {r * cols + c: (r * height + 3.0 * c, c * width - 2.0 * r)
             for r in range(rows) for c in range(cols)}
    edges = {}
    for site, (y, x) in truth.items():
        for other in ((site + 1) if (site + 1) % cols else None, site + cols):
            if other in truth:
                step = np.subtract(truth[other], (y, x)) + rng.normal(0, noise, 2)
                edges[(site, other)] = (float(step[0]), float(step[1]))
    return truth, edges


def _largest_error(found, truth):
    return max(np.hypot(*np.subtract(found[s], truth[s])) for s in truth)


def test_plane_margin_covers_a_cycle_and_a_channel_shift_that_add_up():
    from spacr.ops_cycles import _translate
    from spacr.ops_engine import _read_edge_margin

    cycles, channels = {1: (0, 0), 2: (20, 0)}, {1: ((0, 0),), 2: ((0, 0), (14, 0))}
    assert _read_edge_margin(cycles, channels) == 25
    margin = _read_edge_margin(cycles, channels, "plane_shift")
    assert margin == 39
    plane = _translate(_translate(np.ones((100, 100)), 14, 0), 20, 0)
    assert (plane[25:-25, 25:-25] == 0).any()
    assert (plane[margin:-margin, margin:-margin] == 1).all()


def test_plane_margin_is_never_smaller_and_equal_without_channel_shifts():
    from spacr.ops_engine import _read_edge_margin

    rng = np.random.default_rng(0)
    for _ in range(50):
        cycles = {c: tuple(rng.uniform(-9, 9, 2)) for c in range(4)}
        channels = {c: tuple(map(tuple, rng.uniform(-3, 3, (4, 2)))) for c in range(4)}
        assert _read_edge_margin(cycles, channels, "plane_shift") >= _read_edge_margin(cycles, channels)
        still = {c: ((0, 0),) * 4 for c in range(4)}
        assert _read_edge_margin(cycles, still, "plane_shift") == _read_edge_margin(cycles, still)
    assert _read_edge_margin({}, {}) == 5


def test_edge_margin_setting_defaults_to_the_present_border():
    from spacr.ops_engine import _edge_margin_setting

    assert OPS_DEFAULTS["ops_read_edge_margin"] == "largest_shift" == _edge_margin_setting({})
    assert _edge_margin_setting({"ops_read_edge_margin": "plane_shift"}) == "plane_shift"
    with pytest.raises(ValueError, match="ops_read_edge_margin"):
        _edge_margin_setting({"ops_read_edge_margin": "sum"})


@pytest.mark.parametrize("noise", [0.0, 0.3])
def test_robust_solve_is_the_plain_solve_when_the_edges_agree(noise):
    from spacr.ops_solve import solve_placements

    truth, edges = _raster(noise=noise)
    rejected = []
    assert solve_placements(edges, list(truth), robust=True, rejected=rejected) == \
        solve_placements(edges, list(truth))
    assert rejected == []


def _links(edges):
    """How many edges each tile has."""
    ends = [site for pair in edges for site in pair]
    return {site: ends.count(site) for site in ends}


def test_robust_solve_ignores_a_wrong_edge_between_tiles_with_three_links():
    from spacr.ops_solve import solve_placements

    truth, edges = _raster()
    links = _links(edges)
    plain_worst = robust_worst = 0.0
    for pair, (dy, dx) in edges.items():
        if min(links[site] for site in pair) < 3:
            continue
        bad = {**edges, pair: (dy + 4.0, dx)}
        rejected = []
        plain_worst = max(plain_worst, _largest_error(solve_placements(bad, list(truth)), truth))
        robust_worst = max(robust_worst, _largest_error(
            solve_placements(bad, list(truth), robust=True, rejected=rejected), truth))
        assert rejected == [pair]
    assert plain_worst > 1.5
    assert robust_worst < 0.01


def test_robust_solve_cannot_tell_which_edge_of_a_corner_tile_is_wrong():
    from spacr.ops_solve import solve_placements

    truth, edges = _raster()
    dy, dx = edges[(0, 1)]
    small = {**edges, (0, 1): (dy + 4.0, dx)}
    assert solve_placements(small, list(truth), robust=True) == solve_placements(small, list(truth))
    rejected = []
    solve_placements({**edges, (0, 1): (dy + 8.0, dx)}, list(truth), robust=True, rejected=rejected)
    assert rejected == [(0, 1), (0, 3)]


def test_robust_solve_keeps_a_tile_whose_only_link_is_in_no_loop():
    from spacr.ops_solve import solve_placements

    truth, edges = _raster()
    truth[99] = (truth[0][0] - 900.0, 40.0)
    edges[(0, 99)] = tuple(np.subtract(truth[99], truth[0]) + 4.0)
    rejected = []
    found = solve_placements(edges, list(truth), robust=True, rejected=rejected)
    assert rejected == [] and np.allclose(found[99], np.add(truth[99], 4.0))


def test_robust_solve_keeps_a_whole_well_placed_with_several_wrong_edges():
    from spacr.ops_solve import solve_placements

    truth, edges = _raster(12, 12, noise=0.15)
    bad = dict(edges)
    picked = [list(edges)[i] for i in (10, 90, 170, 240)]
    for pair in picked:
        bad[pair] = (edges[pair][0] - 5.0, edges[pair][1] + 12.0)
    rejected = []
    found = solve_placements(bad, list(truth), robust=True, rejected=rejected)
    assert sorted(rejected) == sorted(picked)
    clean = solve_placements({p: e for p, e in edges.items() if p not in picked}, list(truth))
    assert max(np.hypot(*np.subtract(found[s], clean[s])) for s in truth) < 1e-3


def test_robust_solve_setting_reaches_the_stitch_and_its_report():
    from types import SimpleNamespace

    from spacr.ops_engine import _stitch_residuals, _stitch_robust

    assert OPS_DEFAULTS["ops_stitch_robust_solve"] is False and _stitch_robust({}) is False
    result = SimpleNamespace(residuals=np.array([0.1]), seam_statistic=lambda: {}, rejected_edges=((1, 2),))
    assert "robust_rejected_edges" not in _stitch_residuals(result, {})
    assert _stitch_residuals(result, {"ops_stitch_robust_solve": True})["robust_rejected_edges"] == [[1, 2]]
