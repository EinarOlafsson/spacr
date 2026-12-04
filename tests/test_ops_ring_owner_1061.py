"""Item 1061: ring_owner, ring reads for nuclei with an empty core.

Hand-built field evidence with a known truth per nucleus, run through
:func:`spacr.ops_decode.field_calls` and a replay of its field cache. Each
nucleus checks one rule: the margin (i), the cell label (ii), the empty core
(iii), the read cap (iv) and the bleed gate.
"""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_decode, ops_sbs
from spacr.point_ownership import RING_REASONS, ring_admission

LIBRARY = ["ACGTAC", "TGCATG", "CATGCA", "GTACGT", "AACCGG", "TTGGCC", "CCAATT"]
A, B, C, D, E, F, G = LIBRARY

#: (id0, id1, gap0, gap1, barcode, cell label at the read)
ROWS = (
    [(1, 7, -1.0, 4.0, A, 1)] * 3                      # 1: called from its core
    + [(2, -1, 5.0, 9.0, B, 2)] * 2                     # 2: ring, admitted -> B
    + [(3, 9, 5.0, 6.0, C, 3)] * 2                      # 3: margin 1 < 2 -> refused
    + [(4, -1, 5.0, 9.0, D, 99)] * 2                    # 4: label of another cell
    + [(5, -1, -1.0, 9.0, E, 5)] + [(5, -1, 5.0, 9.0, F, 5)] * 2   # 5: core not empty
    + [(6, -1, 5.0, 9.0, G, 6)] * 3                     # 6: three ring reads, two kept
    + [(7, 1, 4.0, 6.5, A, 7)] * 2                      # 7: guide of its neighbour 1
    + [(8, -1, 8.0, 12.0, B, 8)] * 2                    # 8: beyond the ring
)


def _evidence(rows=ROWS, labels=True, strength=None, owned_ids=None):
    n = len(rows)
    values = np.full((n, 6, 4), 10.0, np.float32)
    for i, row in enumerate(rows):
        for c, base in enumerate(row[4]):
            values[i, c, ops_sbs.BASES.index(base)] = 1000.0
    peaks = np.array([[4 + 2 * (i // 20), 4 + 2 * (i % 20)] for i in range(n)], np.int32)
    ids = sorted({r[0] for r in rows} | {r[1] for r in rows if r[1] >= 0})
    out = {"strength": (np.full(n, 500.0, np.float32) if strength is None
                        else np.asarray(strength, np.float32)), "values": values, "peaks": peaks,
           "gap": np.array([[r[2], r[3]] for r in rows], np.float32),
           "id0": np.array([r[0] for r in rows]), "id1": np.array([r[1] for r in rows]),
           "owned0": np.ones(n, bool),
           "owned_ids": np.array(ids if owned_ids is None else owned_ids),
           "owned_areas": np.full(len(ids), 80.0), "cycles": np.arange(1, 7)}
    if labels:
        cells = np.zeros((64, 64), np.int32)
        for (y, x), row in zip(peaks, rows):
            cells[y, x] = row[5]
        out["cell_labels"] = cells
    return out


BASE = {"ops_assign_by_cell_territory": True, "ops_footprint": 3.0,
        "ops_decode_runner_up": True, "ops_read_neighbour_discount": 1.0}


def _rule(**settings):
    return ops_decode.decode_rule(ops_decode.resolve_settings({**BASE, **settings}))


def _calls(rule, evidence=None):
    matcher, decoys = ops_decode.matcher_for(LIBRARY, ())
    return ops_decode.field_calls(_evidence() if evidence is None else evidence, rule,
                                  LIBRARY, matcher, decoys, threshold=100.0, footprint=3.0,
                                  max_distance=0, min_fraction=0.6, single_read_quality=0.0,
                                  crosstalk="none", evidence_rows=True)


def _guides(out):
    return {o: h["guide"] for o, h in out["calls"].items()}


def test_off_is_the_rule_before_and_calls_only_the_core():
    off = _rule(ops_ring_owner=False)
    assert "ring" not in off and "ring" not in _rule(ops_ring_owner=False)
    out = _calls(off)
    assert _guides(out) == {1: A, 5: E}
    assert "ring" not in out
    assert repr(_calls(off)) == repr(_calls(_rule(ops_ring_owner=False)))


def test_each_rule_admits_or_refuses_the_ring_reads_it_should():
    out = _calls(_rule(ops_ring_owner=True))
    assert _guides(out) == {1: A, 2: B, 5: E, 6: G, 7: A}
    assert out["ring"]["refused"] == {"margin": 2, "cell_label": 2, "core": 2,
                                      "too_many": 1}
    assert out["ring"]["admitted"] == 6 and out["ring"]["reads"] == 13
    assert out["calls"][2]["source"] == "primary" and out["calls"][2]["n_reads"] == 2


def test_the_margin_is_a_setting():
    assert 3 in _calls(_rule(ops_ring_owner=True, ops_ring_margin_px=1.0))["calls"]
    loose = _calls(_rule(ops_ring_owner=True, ops_ring_margin_px=5.0))
    assert 2 not in loose["calls"] and 7 not in loose["calls"]


def test_the_cell_label_rule_can_be_turned_off():
    out = _calls(_rule(ops_ring_owner=True, ops_ring_require_cell_label=False),
                 _evidence(labels=False))
    assert _guides(out)[4] == D


def test_the_core_rule_keeps_ring_reads_from_a_nucleus_with_a_core_read():
    out = _calls(_rule(ops_ring_owner=True))
    assert out["calls"][5]["guide"] == E and out["calls"][5]["n_reads"] == 1
    open_core = _calls(_rule(ops_ring_owner=True, ops_ring_core_empty=False))
    assert 5 not in open_core["calls"] or open_core["calls"][5]["n_reads"] == 3


def test_the_read_cap_keeps_the_strongest_reads_and_is_a_setting():
    assert _calls(_rule(ops_ring_owner=True))["calls"][6]["n_reads"] == 2
    assert _calls(_rule(ops_ring_owner=True, ops_ring_max_reads=3))["calls"][6]["n_reads"] == 3
    rows = [(6, -1, 5.0, 9.0, G, 6), (6, -1, 5.0, 9.0, A, 6), (6, -1, 5.0, 9.0, A, 6)]
    weak_a = _calls(_rule(ops_ring_owner=True), _evidence(rows, strength=[900, 200, 300]))
    assert weak_a["calls"] == {}
    assert weak_a["ring"]["refused"]["too_many"] == 1
    strong_a = _calls(_rule(ops_ring_owner=True), _evidence(rows, strength=[150, 800, 700]))
    assert _guides(strong_a) == {6: A} and strong_a["calls"][6]["n_agreeing"] == 2
    gap = np.array([[4.0, 9.0]] * 3)
    kept = ring_admission(gap, np.array([6, 6, 6]), np.full(3, -1), np.ones(3, bool),
                          np.ones(3, bool), np.zeros(3, bool), min_px=3.0, max_px=7.0,
                          margin=2.0, max_reads=2, strength=np.array([400.0, 900.0, 600.0]))
    assert kept["admitted"].tolist() == [False, True, True]


def test_the_ring_ends_at_max_px():
    assert 8 not in _calls(_rule(ops_ring_owner=True))["calls"]
    assert _guides(_calls(_rule(ops_ring_owner=True, ops_ring_max_px=8.0)))[8] == B


def test_the_bleed_gate_refuses_the_guide_of_the_called_neighbour():
    gated = _calls(_rule(ops_ring_owner=True, ops_ring_bleed_gate=True))
    assert 7 not in gated["calls"] and gated["ring"]["refused"]["bleed"] == 2
    assert _guides(gated)[2] == B


def test_a_read_with_no_runner_up_is_admitted():
    gap = np.array([[4.0, np.inf]])
    out = ring_admission(gap, np.array([2]), np.array([-1]), np.ones(1, bool),
                         np.ones(1, bool), np.zeros(1, bool), min_px=3.0, max_px=7.0,
                         margin=2.0, max_reads=2)
    assert out["admitted"].tolist() == [True]
    rows = [(2, -1, 5.0, np.inf, B, 2)] * 2
    assert _guides(_calls(_rule(ops_ring_owner=True), _evidence(rows))) == {2: B}


def test_a_read_in_a_cell_the_field_does_not_own_is_refused():
    rows = [(2, -1, 5.0, 9.0, B, 2)] * 2
    out = _calls(_rule(ops_ring_owner=True), _evidence(rows, owned_ids=[]))
    assert out["ring"]["refused"]["cell_label"] == 2 and out["ring"]["admitted"] == 0
    gap = np.array([[4.0, 9.0]])
    refused = ring_admission(gap, np.array([2]), np.array([-1]), np.ones(1, bool),
                             np.ones(1, bool), np.zeros(1, bool), min_px=3.0, max_px=7.0,
                             margin=2.0, max_reads=2, labels=np.array([2]),
                             label_owned=np.array([False]))
    assert refused["admitted"].tolist() == [False]


def test_missing_cell_masks_refuse_with_a_clear_message():
    with pytest.raises(ValueError, match="needs the SBS cell masks"):
        _calls(_rule(ops_ring_owner=True), _evidence(labels=False))


def test_the_settings_are_checked_and_a_run_it_cannot_act_on_says_why():
    other = _rule(ops_ring_owner=True, ops_read_assignment="cell_mask")
    assert "ring" not in other and "nucleus_reach" in other["ring_skipped"]
    with pytest.raises(ValueError, match="ops_ring_min_px"):
        _rule(ops_ring_owner=True, ops_ring_min_px=7.0)
    off = ops_decode.decode_rule(ops_decode.resolve_settings({"ops_ring_owner": True,
                                                                "ops_decoy_library_k": 0}))
    assert "ring" not in off and "decode rules" in off["ring_skipped"]


def test_without_sbs_cells_the_ring_is_set_aside_with_a_reason():
    from spacr.ops_engine import _sbs_cell_options

    assert _sbs_cell_options({"ops_ring_owner": True, "ops_sbs_cell_method": "off"}) is None
    assert _sbs_cell_options({"ops_ring_owner": True, "ops_sbs_cell_method": "watershed"}
                             )["ring"] is True
    aside = ops_decode.ring_without_cells(_rule(ops_ring_owner=True), "no cells")
    assert "ring" not in aside and aside["ring_skipped"].endswith("no cells")


#: The settings version that turned ring_owner on (item 1061f; 989 was reserved,
#: then numbered by landing order).
RING_ROW = 998


def test_the_ring_row_turns_it_on_and_older_files_replay_it_off():
    from spacr.ops_settings import OPS_DEFAULTS
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, _fold_older_defaults

    # item 1152 turned the owner off again; row 1152 replays it on for 998 to 1151
    assert OPS_DEFAULTS["ops_ring_owner"] is False and SETTINGS_SCHEMA_VERSION >= RING_ROW
    assert DEFAULT_CHANGES[RING_ROW] == {"ops_ring_owner": False}
    assert DEFAULT_CHANGES[1152] == {"ops_ring_owner": True}
    old = {}
    _fold_older_defaults(old, RING_ROW - 1)
    assert old["ops_ring_owner"] is False
    new = {}
    _fold_older_defaults(new, RING_ROW)
    assert new["ops_ring_owner"] is True  # stamped 998 to 1151: the owner it ran with
    current = {}
    _fold_older_defaults(current, 1152)
    assert "ops_ring_owner" not in current


def test_the_admission_reads_the_shared_candidates():
    gap = np.array([[4.0, 7.0], [4.0, 5.0], [-1.0, 3.0], [4.0, 9.0]])
    out = ring_admission(gap, np.array([1, 1, 2, 2]), np.array([-1, -1, -1, -1]),
                         np.ones(4, bool), np.ones(4, bool),
                         np.array([False, False, True, False]),
                         min_px=3.0, max_px=7.0, margin=2.0, max_reads=2)
    assert out["admitted"].tolist() == [True, False, False, False]
    assert set(out["refused"]) == {"margin", "core", "too_many"}
    assert set(out["refused"]) <= set(RING_REASONS)


def test_a_replay_from_field_caches_reproduces_the_live_calls(tmp_path):
    folder = tmp_path / "A1" / "field_cache"
    folder.mkdir(parents=True)
    for site in (1, 2):
        np.savez(folder / f"site{site:04d}.npz", **_evidence())
    settings = {**BASE, "ops_decode_pixel_fallback": False, "ops_min_top_share": 0.9,
                "ops_ring_owner": False}
    kw = dict(read_threshold=100.0, single_read_quality=0.0, pixel_quality=0.2)
    off = ops_decode.decode_cached_well(str(folder), settings, LIBRARY, **kw)
    ring = ops_decode.decode_cached_well(str(folder), {**settings, "ops_ring_owner": True},
                                         LIBRARY, **kw)
    assert ring["assigned_real"] == off["assigned_real"] + 6
    for field in ring["fields"]:
        assert _guides(field["rule_a"]) == {1: A, 2: B, 5: E, 6: G, 7: A}
    db = tmp_path / "m.db"
    report = ops_decode.write_well_reports(
        str(db), "P", "A1", [{**f, "n_cycles": 6} for f in ring["fields"]], ring["rule"], [])
    import pandas as pd

    stats = pd.read_csv(report["paths"]["field_stats"])
    assert stats["ring_admitted"].tolist() == [6, 6]
    assert stats["ring_refused_too_many"].tolist() == [1, 1]
    for f in folder.iterdir():
        np.savez(f, **_evidence(labels=False))
    aside = ops_decode.decode_cached_well(str(folder), {**settings, "ops_ring_owner": True},
                                          LIBRARY, **kw)
    assert "ring" not in aside["rule"] and "cell labels" in aside["rule"]["ring_skipped"]
    assert aside["assigned_real"] == off["assigned_real"]


def test_the_defaults_agree_with_the_panel():
    from spacr.ops_settings import OPS_CATEGORIES, OPS_DEFAULTS

    for key, value in ops_decode.RING_OWNER_DEFAULTS.items():
        if key != "ops_ring_owner":
            assert OPS_DEFAULTS[key] == value, key
    assert ops_decode.RING_OWNER_DEFAULTS["ops_ring_owner"] is False  # items 1115, 1152
    assert OPS_DEFAULTS["ops_ring_owner"] is False
    assert OPS_CATEGORIES["Ring owner α"] == list(ops_decode.RING_OWNER_DEFAULTS)
