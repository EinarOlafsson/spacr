"""Item 1109: capped auto-genotyping (alpha, off by default).

The knee, the caps, the choice with its CI rule for silver and the switches are
checked on hand-made arm tables; the sweep itself on small synthetic field
caches voted by the one revote of the shared core.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_auto_genotype as AG


def _block(v, half=0.0):
    return {"v": v, "lo": v - half, "hi": v + half}


def _arm(y, decoy, split=None, silver=None, half=0.0):
    out = {"yield": _block(y), "decoy": _block(decoy)}
    if split is not None:
        out["split"] = _block(split)
    if silver is not None:
        out["silver"] = _block(silver, half)
    return out


DEFAULT = (0.06, 0.9, 2.0)
AXIS = {"decoy": 0, "split": 1, "silver": 2}


def test_knee_on_a_known_curve():
    """The knee is the point farthest below the chord of the normalised curve."""
    yields = [50, 55, 60, 62, 63, 63.5]
    errors = [0.01, 0.02, 0.03, 0.05, 0.2, 0.6]
    value, distance = AG.knee([(i, y, e) for i, (y, e) in enumerate(zip(yields, errors))])
    assert value == 3
    assert distance[0] == pytest.approx(0) and distance[-1] == pytest.approx(0)
    assert distance[3] == max(distance)
    flat, _ = AG.knee([(0, 1.0, 1.0), (1, 1.0, 1.0), (2, 1.0, 1.0)])
    assert flat in (0, 1, 2)                       # a degenerate line does not divide by zero


def _line(errors_q, yields_q):
    arms = {}
    for q, y, e in zip((0.0, 0.04, 0.06, 0.08, 0.1, 0.15), yields_q, errors_q):
        arms[(q, 0.9, 2.0)] = _arm(y, e)
    return arms


def test_cap_is_the_smaller_of_knee_and_default_error():
    errors = [0.12, 0.08, 0.05, 0.04, 0.038, 0.037]
    yields = [66, 65, 63.9, 63.6, 62.9, 61.0]
    arms = _line(errors, yields)
    knees = AG.error_knees(arms, DEFAULT, ["decoy"], AXIS)
    assert knees["decoy"]["setting"] == 0 and knees["decoy"]["value"] in {0.08, 0.1}
    cap = AG.caps(arms, DEFAULT, knees, ["decoy"])
    assert cap["decoy"]["cap"] == min(knees["decoy"]["error"], 0.05)
    assert cap["decoy"]["source"] in ("knee", "default")
    # a knee error above the default's: the default's binds
    knees = {"decoy": {"error": 0.04}}
    arms[DEFAULT] = _arm(63.9, 0.01)
    assert AG.caps(arms, DEFAULT, knees, ["decoy"])["decoy"] == {"cap": 0.01, "source": "default"}
    arms[DEFAULT] = _arm(63.9, 0.05)
    assert AG.caps(arms, DEFAULT, knees, ["decoy"])["decoy"] == {"cap": 0.04, "source": "knee"}


def _grid():
    """Three arms along Q and two joint ones, with decoy, split and silver errors."""
    arms = {
        DEFAULT: _arm(63.9, 0.052, 2.05, 2.33, 0.45),
        (0.08, 0.9, 2.0): _arm(63.6, 0.044, 2.05, 2.31, 0.45),
        (0.1, 0.9, 2.5): _arm(62.9, 0.039, 2.03, 1.97, 0.4),
        (0.08, 0.85, 2.0): _arm(63.3, 0.044, 2.5, 2.3, 0.45),
        (0.06, 0.9, 2.5): _arm(63.8, 0.052, 2.05, 2.1, 0.4),
    }
    return arms


def test_choice_is_the_largest_yield_within_every_cap():
    arms = _grid()
    cap = {"decoy": {"cap": 0.045, "source": "knee"}, "split": {"cap": 2.06, "source": "default"}}
    out = AG.choose(arms, DEFAULT, cap, ["decoy", "split", "silver"])
    assert out["status"] == "ok" and out["chosen"] == (0.08, 0.9, 2.0)
    assert out["feasible"] == 2 and not out["silver_binds"]


def test_silver_binds_only_when_its_interval_lies_beyond():
    arms = _grid()
    cap = {"decoy": {"cap": 0.045, "source": "knee"}, "split": {"cap": 2.06, "source": "default"},
           "silver": {"cap": 1.97, "source": "knee"}}
    # silver cap picks (0.1, 0.9, 2.5), silver 1.97 [1.57, 2.37]; the others pick silver 2.31
    # [1.86, 2.76]: the intervals overlap, so silver is report-only
    out = AG.choose(arms, DEFAULT, cap, ["decoy", "split", "silver"])
    assert out["silver_binds"] is False and out["chosen"] == (0.08, 0.9, 2.0)
    # narrow the intervals: now 2.37 < 2.31 - ... still needs hi < lo, so shrink further
    for a in arms.values():
        a["silver"]["lo"], a["silver"]["hi"] = a["silver"]["v"] - 0.05, a["silver"]["v"] + 0.05
    out = AG.choose(arms, DEFAULT, cap, ["decoy", "split", "silver"])
    assert out["silver_binds"] is True and out["chosen"] == (0.1, 0.9, 2.5)
    assert "silver" in out["binding"]


def test_no_arm_within_the_caps_keeps_the_defaults_and_names_the_failing_cap():
    arms = _grid()
    del arms[DEFAULT]
    cap = {"decoy": {"cap": 0.03, "source": "knee"}, "split": {"cap": 2.06, "source": "default"}}
    out = AG.choose(arms, DEFAULT, cap, ["decoy", "split"])
    assert out["chosen"] == DEFAULT and out["status"].startswith("no arm is within every cap")
    assert out["failing"] == ["decoy"] and out["nearest"] == (0.1, 0.9, 2.5)
    assert out["feasible"] == 0


def test_no_capped_error_keeps_the_defaults():
    out = AG.choose(_grid(), DEFAULT, {}, ["decoy"])
    assert out["chosen"] == DEFAULT and "no error is capped" in out["status"]


# ---- the sweep on small synthetic field caches --------------------------------------------

LIBRARY = ["ACGTAC", "TGCATG", "CATGCA", "GTACGT", "AACCGG", "TTGGCC", "CCAATT", "GGTTAA"]


def _field(rng, site):
    """One synthetic field: nuclei with reads of one guide, and some with a mixed minority."""
    from spacr import ops_sbs

    rows = []
    for nucleus in range(1, 41):
        guide = LIBRARY[int(rng.integers(len(LIBRARY)))]
        n = int(rng.integers(1, 5))
        rows += [(nucleus, guide, float(rng.uniform(0.0, 0.3)))] * n
        if nucleus % 5 == 0:
            other = LIBRARY[int(rng.integers(len(LIBRARY)))]
            rows += [(nucleus, other, float(rng.uniform(0.0, 0.3)))]
    n = len(rows)
    values = np.full((n, 6, 4), 10.0, np.float32)
    for i, (_, code, margin) in enumerate(rows):
        for c, base in enumerate(code):
            values[i, c, ops_sbs.BASES.index(base)] = 1000.0 * (1 - margin)
    peaks = np.array([[4 + 2 * (i // 30), 4 + 2 * (i % 30)] for i in range(n)], np.int32)
    ids = np.arange(1, 41)
    return {"strength": np.full(n, 500.0, np.float32), "values": values, "peaks": peaks,
            "gap": np.array([[-1.0, 9.0]] * n, np.float32),
            "id0": np.array([r[0] for r in rows]), "id1": np.full(n, -1),
            "owned0": np.ones(n, bool), "owned_ids": ids, "owned_areas": np.full(40, 80.0),
            "cycles": np.arange(1, 7), "nuc_ids": ids,
            "nuc_centroids": np.column_stack([ids * 5.0, ids * 3.0]),
            "nuc_areas": np.full(40, 80.0)}


@pytest.fixture()
def caches(tmp_path):
    rng = np.random.default_rng(7)
    paths = []
    for site in range(6):
        path = str(tmp_path / f"site{site:04d}.npz")
        np.savez(path, **_field(rng, site))
        paths.append(path)
    return paths


def _rule(**settings):
    from spacr import ops_decode

    resolved = ops_decode.resolve_settings({"ops_assign_by_cell_territory": True,
                                            "ops_footprint": 3.0, "ops_ring_owner": False,
                                            "ops_decoy_library_k": 2, **settings})
    rule, library, decoys, crosstalk = ops_decode._cached_rule(
        resolved, LIBRARY, read_threshold=100.0, single_read_quality=0.06, pixel_quality=0.2)
    return rule, library, decoys, crosstalk


def _run(caches, **settings):
    from spacr.ops_settings import ops_defaults

    rule, library, decoys, crosstalk = _rule()
    return AG.run_auto_genotype(
        caches, rule, library, decoys, ops_defaults(settings), crosstalk=crosstalk,
        grids={"Q": (0.0, 0.1, 0.3), "T": (0.5, 0.9, 1.0)}, log=lambda line: None)


def test_sweep_has_default_lines_and_a_joint_grid(caches):
    out = _run(caches, ops_auto_reps=50, ops_err_split=False, ops_err_silver=False)
    default = out["default"]
    assert default == (0.06, 0.9, 0.0)                       # no ring: M is dropped
    assert "M" in out["provenance"]["dropped"] or out["axes"]["M"] is None
    arms = out["arms"]
    assert default in arms and (0.0, 0.9, 0.0) in arms and (0.06, 0.5, 0.0) in arms
    assert out["errors"]["measured"] == ["decoy"]
    assert out["choice"]["status"] in ("ok",) or out["choice"]["chosen"] == default
    row = next(r for r in out["table"] if r["default"])
    assert row["yield_lo"] <= row["yield_v"] <= row["yield_hi"]
    # the sweep point of the default equals one revote of the shared core
    from spacr.ops_decode import revote_grid

    rule, library, decoys, crosstalk = _rule()
    grid = revote_grid(caches, rule, library, decoys, {"Q": [0.06]}, crosstalk=crosstalk)
    assert arms[default]["real"] == int(grid["counts"][:, 0, 0].sum())


def test_an_error_switched_off_is_not_measured(caches):
    out = _run(caches, ops_auto_reps=20, ops_err_decoy=False, ops_err_split=False,
               ops_err_silver=False)
    assert out["errors"]["measured"] == [] and out["errors"]["enabled"] == []
    assert out["choice"]["chosen"] == out["default"] and "decoy" not in out["table"][0].keys() \
        and "decoy_v" not in out["table"][0]
    on = _run(caches, ops_auto_reps=20, ops_err_split=False, ops_err_silver=False)
    assert "decoy_v" in on["table"][0]


def test_bootstrap_is_reproducible_from_the_seed(caches):
    a = _run(caches, ops_auto_reps=60, ops_err_split=False, ops_err_silver=False)
    b = _run(caches, ops_auto_reps=60, ops_err_split=False, ops_err_silver=False)
    c = _run(caches, ops_auto_reps=60, ops_auto_seed=2, ops_err_split=False, ops_err_silver=False)
    d = a["default"]
    assert a["arms"][d]["decoy"] == b["arms"][d]["decoy"]
    assert a["arms"][d]["yield"] == b["arms"][d]["yield"]
    assert a["arms"][d]["yield"]["v"] == c["arms"][d]["yield"]["v"]
    assert (a["arms"][d]["yield"]["lo"], a["arms"][d]["yield"]["hi"]) != (
        c["arms"][d]["yield"]["lo"], c["arms"][d]["yield"]["hi"])


def test_report_files_are_written(caches, tmp_path):
    out = _run(caches, ops_auto_reps=20, ops_err_split=False, ops_err_silver=False)
    paths = AG.write_report(out, str(tmp_path / "rep"), "W1")
    import json
    import os

    assert all(os.path.exists(p) for p in paths.values())
    record = json.load(open(paths["choice"]))
    assert record["provenance"]["bootstrap"]["seed"] == 1 and "chosen" in record
    assert record["provenance"]["fdr"]["scale"] == 1.0  # item 1129: ops_fdr_scale auto is the plain decoy ratio


def test_settings_are_registered_once_and_off():
    from spacr.ops_settings import OPS_DEFAULTS
    from spacr.settings import ALPHA_FEATURES

    assert OPS_DEFAULTS["ops_genotype_auto"] is False
    assert all(OPS_DEFAULTS[f"ops_err_{e}"] is True for e in AG.ERRORS)
    assert OPS_DEFAULTS["ops_auto_seed"] == 1 and OPS_DEFAULTS["ops_auto_reps"] == 2000
    assert "ops_genotype_auto" in ALPHA_FEATURES[1109]["settings"]


def test_sharded_run_equals_one_process(caches):
    from spacr.ops_settings import ops_defaults

    rule, library, decoys, crosstalk = _rule()
    settings = ops_defaults({"ops_auto_reps": 30, "ops_err_split": False, "ops_err_silver": False})
    one, two = (AG.run_auto_genotype(caches, rule, library, decoys, settings, crosstalk=crosstalk,
                                     grids={"Q": (0.0, 0.1), "T": (0.5, 1.0)}, workers=w,
                                     log=lambda line: None) for w in (1, 2))
    assert one["arms"] == two["arms"] and one["choice"]["chosen"] == two["choice"]["chosen"]


def test_minority_axis_exists_on_the_prefix_path_only():
    from spacr.ops_decode import REVOTE_AXES, _rule_at, revote_axis_key

    assert "R" in REVOTE_AXES
    assert revote_axis_key({"prefix_calls": {}}, "R") == ("vote.minority_min_reads", "")
    assert revote_axis_key({}, "R")[0] is None
    rule = {"vote": {"minority_min_reads": 3, "decay_px": 4.0}}
    point = _rule_at(rule, ["vote.minority_min_reads"], [5])
    assert point["vote"] == {"minority_min_reads": 5, "decay_px": 4.0} and rule["vote"]["minority_min_reads"] == 3
