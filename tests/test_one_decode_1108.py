"""Item 1108: one decode implementation for the barcode and the spacer-prefix paths.

The fixtures in ``tests/data/one_decode_1108`` were frozen from the build
before item 1108 (commit 08da685c85) on synthetic data: the prefix matcher's
rows for four limits and two metrics, and the cell tables of every quality
method. A change of the shared core must reproduce them exactly.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_prefix as P
from spacr.ops_sbs import LibraryMatcher

DATA = os.path.join(os.path.dirname(__file__), "data", "one_decode_1108")


def _whitelist(collision: str):
    table = pd.read_csv(os.path.join(DATA, "library.csv"))
    lib = P.spacer_prefix_library(table, prefix_length=10, collision=collision)
    return lib, P.prefix_decoy_library(lib, 3, 1)


def _text(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(object).where(frame.notna(), "").astype(str)


@pytest.mark.parametrize("collision", ["exclude", "gene_level"])
@pytest.mark.parametrize("metric,limit", [("hamming", 0), ("hamming", 1), ("hamming", 2),
                                          ("levenshtein", 0), ("levenshtein", 1)])
def test_prefix_matcher_keeps_statuses_1108(collision, metric, limit):
    """match_prefix_reads gives the rows the pre-1108 implementation gave."""
    _, whitelist = _whitelist(collision)
    reads = pd.read_csv(os.path.join(DATA, f"match_reads_{collision}.csv"),
                        keep_default_na=False)["read"].astype(str).tolist()
    frozen = pd.read_csv(os.path.join(DATA, f"match_{collision}_{metric}_{limit}.csv"),
                         keep_default_na=False, dtype=str)
    got = P.match_prefix_reads(reads, whitelist, metric=metric, max_distance=limit)
    pd.testing.assert_frame_equal(_text(got), frozen, check_exact=True)
    assert set(got["status"]) >= {"exact", "out_of_library"}


def test_library_matcher_detail_agrees_with_match_1108():
    """match_detail and match agree on target and distance, and tell the failures apart."""
    rng = np.random.default_rng(3)
    entries = ["".join(rng.choice(list("ACGT"), 8)) for _ in range(200)]
    entries += [entries[0][:3] + ("A" if entries[0][3] != "A" else "C") + entries[0][4:]]
    matcher = LibraryMatcher(entries)
    seen = set()
    for _ in range(600):
        read = list(entries[int(rng.integers(len(entries)))])
        for position in rng.choice(8, int(rng.integers(0, 4)), replace=False):
            read[position] = str(rng.choice(list("ACGTN")))
        read = "".join(read)
        for limit in (0, 1, 2):
            target, distance, status = matcher.match_detail(read, limit)
            assert matcher.match(read, limit) == ((target, distance) if status in
                                                  ("exact", "corrected") else (None, -1))
            seen.add(status)
            if status == "ambiguous":
                assert target is None and distance >= 0
            if status == "out_of_library":
                assert target is None and distance == -1
    assert {"exact", "corrected", "ambiguous", "out_of_library"} <= seen


def test_non_callable_entry_matches_as_collision_1108():
    """An entry outside callable_entries is a collision, and gives match no barcode."""
    matcher = LibraryMatcher(["AAAAAAAA", "CCCCCCCC", "GGGGGGGG"], callable_entries=["AAAAAAAA", "GGGGGGGG"])
    assert matcher.match_detail("CCCCCCCC", 1) == ("CCCCCCCC", 0, "collision")
    assert matcher.match_detail("CCCCCCCA", 1) == ("CCCCCCCC", 1, "collision")
    assert matcher.match("CCCCCCCA", 1) == (None, -1)
    assert matcher.match_detail("AAAAAAAT", 1) == ("AAAAAAAA", 1, "corrected")
    assert matcher.match_detail("AAAAAAAA", 0) == ("AAAAAAAA", 0, "exact")


def test_prefix_settings_read_ops_defaults_1108():
    """Every prefix setting of an empty mapping is the OPS default (one default per setting)."""
    from spacr.ops_settings import OPS_DEFAULTS

    chosen = P.prefix_settings({"ops_library": "Barcodes.csv"})
    for key, value in chosen.items():
        if key in ("ops_library", "ops_prefix_threshold_tuning", "ops_prefix_fdr_calibration"):
            continue
        declared = OPS_DEFAULTS[key]
        assert value == declared or (value in (None, "", []) and declared in (None, "", [])), key
    # the two settings whose partial-mapping fallback the tests of items 944 to 967 pin
    assert chosen["ops_prefix_threshold_tuning"] == "none"
    assert chosen["ops_prefix_fdr_calibration"] == "none"


def test_prefix_rule_maps_the_settings_onto_the_shared_rule_1108():
    """The prefix rule carries the cell-mask assignment, the floor, the share and the ring reason."""
    rule = P.prefix_rule({"ops_library": "x", "ops_prefix_quality_method": "recipe_simple",
                          "ops_prefix_min_read_quality": 0.1, "ops_read_mode": "raw"})
    assert rule["read_assignment"] == "cell_mask" and rule["footprint"] == 0.0
    assert rule["read_quality_floor"] == 0.1 and rule["min_top_share"] == 1.0
    assert rule["vote"]["minority_min_reads"] == 3 and rule["values_key"] == "values_raw"
    assert rule["ring_skipped"] == P.RING_SKIPPED and not rule["pixels"]
    spacr = P.prefix_rule({"ops_library": "x", "ops_prefix_quality_method": "spacr",
                           "ops_read_mode": "log"})
    assert spacr["min_top_share"] == 0.0 and spacr["values_key"] == "values"
    with pytest.raises(ValueError, match="auto"):
        P.prefix_rule({"ops_library": "x", "ops_read_mode": "auto"})
