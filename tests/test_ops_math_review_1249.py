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


SIZES = {"L": 1000, "D": 4000, "N1": 4000, "N2": 4000}


def _control_sums(rate, even, near=0.0, fields=8, one_l=0.0):
    """Exact control calls of ``fields`` equal fields under known rates, and the true wrong calls."""
    real = 5000.0
    two = {"L": 3.35 * real, "D": 10.5 * real, "N1": 10.3 * real, "N2": 15.1 * real}
    three = {"L": 27.1 * real, "D": 90.4 * real, "N1": 102.0 * real, "N2": 94.3 * real}
    calls = {name: rate * (two[name] + 0.6 * three[name]) + even * SIZES[name] / 1000 * real
             for name in two}
    row = np.ones(fields)
    keywords = {"never1_calls": row * (calls["N1"] + near * 4 * real), "opp1_N1": row * 4 * real,
                "opp1_L": row * one_l * real}
    shells = {"sizes": SIZES, "opp3_L": row * three["L"], "opp2_D": row * two["D"],
              "opp3_D": row * three["D"], "opp3_N2": row * three["N2"], "opp2_N1": row * two["N1"],
              "opp3_N1": row * three["N1"]}
    args = (row * real, row * calls["D"], row * calls["N2"], row * two["N2"], row * two["L"])
    return args, keywords, shells, fields * (calls["L"] + near * one_l * real)


@pytest.mark.parametrize("rate, even, near, one_l", [
    (1e-4, 0.0, 0.0, 0.0), (1e-4, 2e-3, 0.0, 0.0), (1e-4, 1e-3, 5e-3, 0.7), (0.0, 2e-3, 0.0, 0.0)])
def test_shells_background_recovers_the_known_wrong_calls(rate, even, near, one_l):
    from spacr.ops_decode import never_scale

    args, keywords, shells, truth = _control_sums(rate, even, near, one_l=one_l)
    found = never_scale(*args, k=4, shells=shells, **keywords)
    assert found["expected_wrong"] == pytest.approx(truth, rel=1e-6)
    assert found["fdr_cal_pct"] == pytest.approx(100 * truth / 40000, rel=1e-6)


def test_the_distance_two_estimate_is_low_when_three_substitutions_reach_a_guide():
    from spacr.ops_decode import never_scale

    args, keywords, _, truth = _control_sums(1e-4, 0.0)
    assert 0.80 < never_scale(*args, k=4, **keywords)["expected_wrong"] / truth < 0.85


def test_shells_background_holds_no_negative_rate():
    from spacr.ops_decode import never_scale

    args, keywords, shells, _ = _control_sums(1e-4, 1e-3)
    real, decoy, n2, two_n2, two_l = args
    many = never_scale(real, n2 * 1.25, n2, two_n2, two_l, k=4, shells=shells, **keywords)
    assert many["expected_wrong"] == pytest.approx((n2 * 2.25).sum() / 8)
    few = never_scale(real, n2 * 0.5, n2, two_n2, two_l, k=4, shells=shells, **keywords)
    shell = {name: two + 0.6 * three for name, two, three in (
        ("L", 3.35, 27.1), ("D", 10.5, 90.4), ("N2", 15.1, 94.3))}
    assert few["expected_wrong"] == pytest.approx(
        (n2 * 1.5).sum() * shell["L"] / (shell["D"] + shell["N2"]))


def test_the_error_model_reaches_the_calibration_and_its_default_changes_nothing():
    from spacr.ops_decode import calibrate_fdr_scale

    args, keywords, shells, truth = _control_sums(1e-4, 2e-3)
    real, decoy, n2, two_n2, two_l = args
    grid = {key: np.asarray(value).reshape(-1, 1) for key, value in {
        "never2_calls": n2, "opp2_N2": two_n2, "opp2_L": two_l, **keywords,
        **{key: value for key, value in shells.items() if key != "sizes"}}.items()}
    counts = np.stack([real, decoy], axis=1).round().astype(int)[:, None, :]
    never = {**grid, "library_size": 1000, "never_sets": {"sizes": SIZES}}
    call = dict(k=4, scale=1.0, method="never", fdr_max=10)
    run = lambda payload, **more: calibrate_fdr_scale(  # noqa: E731
        counts, None, [9000] * 8, range(8), [("floor", [0.0])], never=payload, **call, **more)
    plain = run({key: value for key, value in never.items()
                 if key not in ("opp3_L", "opp2_D", "opp3_D", "opp3_N2", "opp2_N1", "opp3_N1")})
    assert run(never) == plain == run(never, error_model="distance_2")
    assert "error_model" not in plain["calibration"]
    other = run(never, error_model="shells_background")
    assert other["calibration"]["error_model"] == "shells_background"
    assert other["calibration"]["fdr_cal_pct"] == pytest.approx(100 * truth / 40000, rel=1e-2)
    assert other["calibration"]["fdr_cal_pct"] > plain["calibration"]["fdr_cal_pct"]
    with pytest.raises(ValueError, match="ops_never_error_model"):
        run(never, error_model="other")


def test_the_error_model_setting_is_recorded_only_when_it_is_not_the_default():
    from spacr.ops_decode import decode_rule, threshold_settings
    from spacr.ops_prefix import prefix_settings

    base = {"ops_library": "Barcodes.csv"}
    assert OPS_DEFAULTS["ops_never_error_model"] == "distance_2"
    assert "ops_never_error_model" not in prefix_settings(base)
    assert "error_model" not in threshold_settings(OPS_DEFAULTS, decode_rule(OPS_DEFAULTS))
    changed = {"ops_never_error_model": "shells_background"}
    assert prefix_settings({**base, **changed})["ops_never_error_model"] == "shells_background"
    changed = {**OPS_DEFAULTS, **changed}
    assert threshold_settings(changed, decode_rule(changed))["error_model"] == "shells_background"


@pytest.mark.parametrize("tuning", [False, True])
def test_a_prefix_run_under_the_shells_model_keeps_its_calls(tmp_path, tuning):
    import json
    from pathlib import Path

    from spacr.tabular import read_table
    from tests.test_ops_autotune_942 import _run

    found = {}
    for model in ("distance_2", "shells_background"):
        run = _run(tmp_path, f"{model}-{tuning}", ops_prefix_decoy_k=4,
                   ops_prefix_fdr_calibration="never", ops_never_error_model=model,
                   ops_prefix_threshold_tuning="per_well_decoy" if tuning else "none",
                   ops_prefix_tuning_grid={"ops_read_threshold": [10, 5000]})
        folder = Path(run["folder"])
        found[model] = (json.loads((folder / "fdr_calibration_W1.json").read_text()),
                        read_table(folder / "site_summary.csv", canonicalise=False, report=None))
    assert "error_model" not in found["distance_2"][0]
    assert found["shells_background"][0]["error_model"] == "shells_background"
    assert found["distance_2"][1].equals(found["shells_background"][1])


def test_cubic_interpolation_keeps_the_spot_strength_the_linear_blend_loses():
    from scipy import ndimage

    from spacr.ops_cycles import _shift_cubic_into, _shift_into, _translate_into

    grid = np.arange(41.0) - 20
    spot = np.exp(-(grid[:, None] ** 2 + grid[None] ** 2) / 2).astype(np.float32)
    peak = lambda image: float((-ndimage.gaussian_laplace(image, 1.0)).max())  # noqa: E731
    true = np.exp(-((grid[:, None] - 0.5) ** 2 + (grid[None] - 0.5) ** 2) / 2).astype(np.float32)
    linear, cubic = np.empty_like(spot), np.empty_like(spot)
    _shift_into(linear, spot, 0.5, 0.5)
    _shift_cubic_into(cubic, spot, 0.5, 0.5)
    assert peak(linear) / peak(true) < 0.85
    assert peak(cubic) / peak(true) > 0.95
    assert np.array_equal(_shift_cubic_into(cubic, spot, 3.0, -2.0),
                          _translate_into(np.empty_like(spot), spot, 3, -2))


def test_the_interpolation_setting_is_passed_only_when_it_is_not_linear():
    from spacr.ops_cycles import align_field
    from spacr.ops_engine import _registration_settings
    from tests.test_ops_cycles_subpixel_1214 import _field

    assert "interpolation" not in _registration_settings({})
    assert _registration_settings({"ops_cycle_interpolation": "cubic"})["interpolation"] == "cubic"
    with pytest.raises(ValueError, match="ops_cycle_interpolation"):
        _registration_settings({"ops_cycle_interpolation": "nearest"})
    truth = np.random.default_rng(2).uniform(-1.5, 1.5, (3, 4, 2))
    truth[0, 0] = 0.0
    planes = _field(truth, size=160, reads=200)
    call = dict(gpu=False, backend="cpu", channel_mode="spots", subpixel="per_plane")
    linear, cubic = align_field(planes, **call), align_field(planes, interpolation="cubic", **call)
    assert np.array_equal(linear.stack, align_field(planes, interpolation="linear", **call).stack)
    assert linear.channel_shifts == cubic.channel_shifts and linear.cycle_shifts == cubic.cycle_shifts
    assert not np.array_equal(linear.stack, cubic.stack)
    with pytest.raises(ValueError, match="interpolation"):
        align_field(planes, interpolation="nearest", **call)


def test_a_higher_scale_can_change_the_tuned_threshold_and_a_scale_below_one_cannot():
    from spacr.ops_decode import calibrate_fdr_scale

    parts = [_control_sums(rate, 0.0) for rate in (1e-4, 2e-5)]
    column = lambda values: np.stack(values, axis=1)  # noqa: E731
    names = ("opp3_L", "opp2_D", "opp3_D", "opp3_N2", "opp2_N1", "opp3_N1")
    never = {"never2_calls": column([p[0][2] for p in parts]), "opp2_N2": column([p[0][3] for p in parts]),
             "opp2_L": column([p[0][4] for p in parts]),
             **{key: column([p[1][key] for p in parts]) for key in parts[0][1]},
             **{key: column([p[2][key] for p in parts]) for key in names},
             "library_size": 1000, "never_sets": {"sizes": SIZES}}
    real = np.array([[5000, 4500]] * 8)
    decoy = column([p[0][1] for p in parts]).round().astype(int)
    found = {model: calibrate_fdr_scale(
        np.stack([real, decoy], axis=-1), None, [9000] * 8, range(8), [("floor", [0.0, 0.5])], k=4,
        scale=1.0, method="never", never=never, fdr_max=0.18, ci=False, error_model=model)
        for model in ("distance_2", "shells_background")}
    assert found["distance_2"]["calibration"]["tune"]["scale_point"] < 1.0
    assert found["distance_2"]["fdr_scale"] == 1.0
    assert found["distance_2"]["chosen"] == {"floor": 0.0}
    assert found["shells_background"]["fdr_scale"] > 1.15
    assert found["shells_background"]["chosen"] == {"floor": 0.5}
