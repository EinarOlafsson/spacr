"""Setting checks of the file registration and pair/tile helpers in spacr.ops_engine (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_engine as engine


def test_the_default_registration_spec_is_valid():
    spec = engine._ph_register_spec({})
    assert len(spec["sigmas"]) == 2 and spec["estimators"][0] == "bandpass"
    assert spec["sources"] == {}


@pytest.mark.parametrize("key, value, message", [
    ("ops_ph_register_bandpass_sigmas", "5,2", "ops_ph_register_bandpass_sigmas must be two widths"),
    ("ops_ph_register_bandpass_sigmas", "3", "ops_ph_register_bandpass_sigmas must be two widths"),
    ("ops_ph_register_edge_sigmas", "4,1", "ops_ph_register_edge_sigmas must be two widths"),
    ("ops_ph_register_estimators", "edge", "ops_ph_register_estimators must be"),
    ("ops_ph_register_estimators", "bandpass,bandpass", "ops_ph_register_estimators must be"),
    ("ops_ph_secondary_min_ncc", 1.5, r"ops_ph_secondary_min_ncc must lie in \(0, 1\]"),
    ("ops_ph_register_min_ncc_bandpass", 0, r"ops_ph_register_min_ncc_bandpass must lie in \(0, 1\]"),
    ("ops_ph_register_max_spread_edge", -1, "ops_ph_register_max_spread_edge must be above 0 px"),
    ("ops_ph_register_fallback", "guess", "ops_ph_register_fallback must be one of"),
    ("ops_ph_register_weak_ncc", 2, r"ops_ph_register_weak_ncc must lie in \[0, 1\]"),
    ("ops_ph_register_linear", "cubic", "ops_ph_register_linear must be one of"),
    ("ops_ph_register_neighbours", 0, "ops_ph_register_neighbours must be at least 1"),
    ("ops_ph_register_min_accepted", 1.5, r"ops_ph_register_min_accepted must lie in \[0, 1\]"),
    ("ops_ph_register_max_residual", 0, "ops_ph_register_max_residual must be above 0 px"),
])
def test_registration_settings_out_of_range_are_refused_by_name(key, value, message):
    with pytest.raises(ValueError, match=message):
        engine._ph_register_spec({key: value})


def test_registration_mapping_takes_a_mapping_or_its_json_text_in_upper_case():
    assert engine._ph_register_mapping({"gfp": " dapi "}, "k", {}) == {"GFP": "DAPI"}
    assert engine._ph_register_mapping('{"a": "b"}', "k", {}) == {"A": "B"}
    assert engine._ph_register_mapping("", "k", {"x": "y"}) == {"X": "Y"}


def test_registration_mapping_refuses_text_that_is_not_json_and_values_that_are_not_mappings():
    with pytest.raises(ValueError, match="ops_ph_register_sources must map names to channels; 'a=b' is not that"):
        engine._ph_register_mapping("a=b", "ops_ph_register_sources", {})
    with pytest.raises(ValueError, match="ops_ph_register_riders must map names to channels; got 5"):
        engine._ph_register_mapping(5, "ops_ph_register_riders", {})


_IDENTITY = (1.0, np.eye(2), np.zeros(2))


def test_pair_intersections_count_the_pixels_two_fields_share():
    a = np.zeros((8, 8), np.int32)
    a[2:4, 2:4] = 3
    b = np.zeros((8, 8), np.int32)
    b[2:6, 2:4] = 9
    first, second, count = engine._ph_pair_intersections(a, _IDENTITY, b, _IDENTITY)
    assert (first.tolist(), second.tolist(), count.tolist()) == ([3], [9], [4])


def test_pair_intersections_are_empty_without_overlap_or_labels():
    a = np.ones((8, 8), np.int32)
    b = np.ones((8, 8), np.int32)
    far = (1.0, np.eye(2), np.array([100.0, 0.0]))
    assert all(x.size == 0 for x in engine._ph_pair_intersections(a, _IDENTITY, b, far))
    zeros = np.zeros((8, 8), np.int32)
    assert all(x.size == 0 for x in engine._ph_pair_intersections(zeros, _IDENTITY, b, _IDENTITY))
    assert all(x.size == 0 for x in engine._ph_pair_intersections(a, _IDENTITY, zeros, _IDENTITY))


def test_any_tile_gives_the_first_path_in_order_or_none():
    assert engine._any_tile({2: {1: {"b": "p3"}}, 1: {2: {"c": "p2", "a": "p1"}}}) == "p1"
    assert engine._any_tile({}) is None
    assert engine._any_tile({1: {}}) is None
    assert engine._any_tile({1: {1: {}}}) is None


def test_raw_file_map_skips_entries_that_are_not_mappings_or_paths():
    sbs = {1: {7: {"DAPI": "/raw/a.tif", "bad": 5}, 8: "x"}, 2: "y"}
    got = engine._raw_file_map(sbs, {1: {3: {"GFP": "/raw/b.tif"}}})
    assert got == {"/raw/a.tif": {"modality": "sbs", "cycle": 1, "site": 7, "channel": "DAPI"},
                   "/raw/b.tif": {"modality": "phenotype", "cycle": 1, "site": 3, "channel": "GFP"}}
    assert engine._raw_file_map(None, None) == {}
