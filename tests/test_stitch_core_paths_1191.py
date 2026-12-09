"""Item 1191: ``spacr.stitch_core`` on the argument checks, solver forms and placement-file edges.

Synthetic textured tiles and small placement files in a temporary folder; no mocks of the
registration, the solve or the file format.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from spacr import stitch_core as sc


def _scene(seed=3, shape=(160, 160)):
    """A smooth random texture, so shifted crops of it correlate sharply."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.normal(size=shape), 1.5)


def _pair(axis="horizontal", size=64, step=48):
    """Two tiles of one scene, the second ``step`` pixels along ``axis`` of the first."""
    scene = _scene()
    if axis == "horizontal":
        return scene[:size, :size], scene[:size, step:step + size]
    return scene[:size, :size].copy(), scene[step:step + size, :size]


def test_a_registration_reads_as_a_shift_pair():
    one = sc.StripRegistration(dy=1.5, dx=-2.0, peak_ratio=9.0, ncc=None, accepted=True, backend="numpy")
    assert one.shift == (1.5, -2.0)


def test_correlation_is_zero_where_it_is_undefined():
    assert sc._ncc(np.zeros((0, 3)), np.zeros((0, 3))) == 0.0
    assert sc._ncc(np.ones((3, 3)), np.ones((3, 4))) == 0.0
    assert sc._ncc(np.ones((3, 3)), np.arange(9.0).reshape(3, 3)) == 0.0
    ramp = np.arange(9.0).reshape(3, 3)
    assert sc._ncc(ramp, ramp) == pytest.approx(1.0)


def test_registration_refuses_an_unknown_axis_acceptance_or_odd_tiles():
    first, second = _pair()
    with pytest.raises(ValueError, match="axis is 'vertical' or 'horizontal'"):
        sc.register_strip_pair(first, second, "diagonal")
    with pytest.raises(ValueError, match="acceptance must be one of"):
        sc.register_strip_pair(first, second, "horizontal", acceptance="vibes")
    with pytest.raises(ValueError, match="between two tiles of one shape"):
        sc.register_strip_pair(first, second[:, :10], "horizontal")
    with pytest.raises(ValueError, match="between two tiles of one shape"):
        sc.register_strip_pair(first[None], second[None], "horizontal")
    with pytest.raises(ValueError, match="strip_fraction=None needs expected_overlap"):
        sc.register_strip_pair(first, second, "horizontal", strip_fraction=None)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_a_strip_cut_to_the_nominal_overlap_finds_the_shift(axis):
    first, second = _pair(axis)
    found = sc.register_strip_pair(first, second, axis, strip_fraction=None, expected_overlap=16,
                                   tolerance=4, acceptance="both")
    assert found.accepted and found.ncc is not None and found.ncc > 0.5
    measured = found.dx if axis == "horizontal" else found.dy
    assert measured == pytest.approx(48, abs=1)
    assert found.overlap_px > 0 and found.note == ""


def test_sub_pixel_refinement_keeps_the_shift_near_the_integer_one_on_both_axes():
    for axis in ("horizontal", "vertical"):
        first, second = _pair(axis)
        coarse = sc.register_strip_pair(first, second, axis, strip_fraction=0.5)
        fine = sc.register_strip_pair(first, second, axis, strip_fraction=0.5, upsample=10)
        assert abs(fine.dx - coarse.dx) <= 0.75 and abs(fine.dy - coarse.dy) <= 0.75


def test_a_refused_pair_says_why():
    noise_a = np.random.default_rng(1).normal(size=(64, 64))
    noise_b = np.random.default_rng(2).normal(size=(64, 64))
    found = sc.register_strip_pair(noise_a, noise_b, "horizontal", acceptance="both", min_ncc=0.99)
    assert not found.accepted
    assert "cross-correlation" in found.note
    by_ncc = sc.register_strip_pair(noise_a, noise_b, "horizontal", acceptance="ncc", min_ncc=0.99)
    assert not by_ncc.accepted and "peak ratio" not in by_ncc.note
    by_ratio = sc.register_strip_pair(noise_a, noise_b, "horizontal", tolerance=1, expected_overlap=64)
    assert "peak ratio" in by_ratio.note or by_ratio.accepted


def test_the_blas_limit_does_nothing_without_threadpoolctl(monkeypatch):
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    with sc._blas_limit(1) as held:
        assert held is None


def test_the_solve_refuses_unknown_gauges_and_stray_weights():
    edges = {(0, 1): (0.0, 10.0)}
    with pytest.raises(ValueError, match="gauge must be one of"):
        sc.solve_positions(edges, [0, 1], gauge="middle")
    with pytest.raises(ValueError, match="is unweighted and has no anchors"):
        sc.solve_positions(edges, [0, 1], weights={(0, 1): 2.0})
    with pytest.raises(ValueError, match="needs an anchor for every site"):
        sc.solve_positions(edges, [0, 1], gauge="anchor", anchors={0: (0.0, 0.0)})
    assert sc.solve_positions(edges, [], gauge="anchor") == {}


def test_the_anchor_gauge_takes_mappings_and_row_lists_and_weights():
    anchors = {0: (0.0, 0.0), 1: (0.0, 9.0), 2: (0.0, 21.0)}
    mapping = sc.solve_positions({(0, 1): (0.0, 10.0), (1, 2): (0.0, 10.0)}, [0, 1, 2], gauge="anchor",
                                 anchors=anchors, weights={(0, 1): 5.0})
    rows = sc.solve_positions([(0, 1, 0.0, 10.0, 5.0), (1, 2, 0.0, 10.0)], [0, 1, 2], gauge="anchor",
                              anchors=anchors, weights={(1, 2): 1.0})
    assert mapping[1][1] == pytest.approx(rows[1][1]) and 9.0 < mapping[1][1] < 10.5
    lone = sc.solve_positions([], [7], gauge="anchor", anchors={7: (3.0, 4.0)})
    assert lone[7] == pytest.approx((3.0, 4.0))


def test_a_large_well_is_solved_on_the_sparse_path():
    count = 520
    sites = list(range(count))
    edges = {(i, i + 1): (0.0, 10.0) for i in range(count - 1)}
    anchors = {i: (0.0, 10.0 * i) for i in sites}
    placed = sc.solve_positions(edges, sites, gauge="anchor", anchors=anchors)
    assert placed[count - 1][1] == pytest.approx(10.0 * (count - 1), abs=0.5)


def test_feather_weights_have_two_modes_and_refuse_a_third():
    distance = sc.feather_weights((6, 8), (0, 6), (0, 8))
    assert distance.shape == (6, 8) and distance.min() == 1.0 and distance.max() == 3.0
    ramp = sc.feather_weights((6, 8), (0, 6), (0, 8), mode="ramp", width=2)
    assert ramp.shape == (6, 8) and ramp.max() == pytest.approx(1.0) and ramp.min() > 0
    flat = sc.feather_weights((6, 8), (0, 6), (0, 8), mode="ramp", width=0)
    assert np.all(flat == 1.0)
    with pytest.raises(ValueError, match="needs the ramp width"):
        sc.feather_weights((6, 8), (0, 6), (0, 8), mode="ramp")
    with pytest.raises(ValueError, match="mode must be 'distance' or 'ramp'"):
        sc.feather_weights((6, 8), (0, 6), (0, 8), mode="blur")


def test_a_well_name_that_does_not_parse_is_compared_as_upper_case_text():
    assert sc._well_key("a01") == sc._well_key("A1")
    assert sc._well_key("zz") == ("ZZ", "ZZ")


def _write(tmp_path, name="w.json", **change):
    """Write a small placement file and return its path."""
    placements = {0: (0.0, 0.0), 1: (0.0, 40.0), 2: (40.0, 0.0)}
    arguments = dict(plate="p1", well="A1", placements=placements, tile_shape=(64, 64),
                     origin=(0.0, 0.0), canvas=(104, 104), created="2026-12-08T00:00:00+00:00")
    arguments.update(change)
    return sc.write_placement_seed(str(tmp_path / name), **arguments)


def test_a_placement_file_refuses_an_unknown_acquisition_and_no_tiles(tmp_path):
    with pytest.raises(ValueError, match="acquisition must be one of"):
        _write(tmp_path, acquisition="mystery")
    with pytest.raises(ValueError, match="needs at least one tile"):
        _write(tmp_path, placements={})


def test_a_placement_file_goes_into_a_folder_under_its_own_name_and_keeps_groups(tmp_path, monkeypatch):
    from spacr import run_journal

    def no_git():
        """Pretend this is not a git checkout."""
        raise RuntimeError("no git")

    monkeypatch.setattr(run_journal, "_git_hash", no_git)
    path = sc.write_placement_seed(
        str(tmp_path), plate="p1", well="A1", placements={0: (0.0, 0.0)}, tile_shape=(8, 8),
        origin=(0.0, 0.0), canvas=(8, 8), tile_groups=[{"name": "g"}],
        tile_files={0: ("t0.tif", 12)}, created="2026-12-08T00:00:00+00:00")
    assert path.endswith("p1_A1.ops_placement.json")
    seed = sc.load_placement_seed(path)
    assert seed["tile_groups"] == [{"name": "g"}] and seed["provenance"]["git_hash"] is None
    assert seed["tiles"][0]["file"] == "t0.tif"


def test_a_placement_file_that_cannot_be_read_names_the_reason(tmp_path):
    with pytest.raises(ValueError, match="cannot be read"):
        sc.load_placement_seed(str(tmp_path / "absent.json"))
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe not json")
    with pytest.raises(ValueError, match="is not valid JSON"):
        sc.load_placement_seed(str(bad))
    bad.write_text("[1, 2]")
    with pytest.raises(ValueError, match="holds no JSON object"):
        sc.load_placement_seed(str(bad))


@pytest.mark.parametrize("edit,message", [
    ({"schema": "other"}, "is not a placement file"),
    ({"schema_version": "x"}, "no readable schema_version"),
    ({"schema_version": 99}, "is newer than this spaCR"),
    ({"canvas": None}, "is missing canvas"),
])
def test_a_placement_file_with_a_wrong_header_is_refused(tmp_path, edit, message):
    path = _write(tmp_path)
    seed = json.loads(open(path).read())
    seed.update(edit)
    if seed.get("canvas", 1) is None:
        del seed["canvas"]
    open(path, "w").write(json.dumps(seed))
    with pytest.raises(ValueError, match=message):
        sc.load_placement_seed(path)


def test_an_older_placement_file_is_brought_up_to_this_version(tmp_path):
    path = _write(tmp_path)
    seed = json.loads(open(path).read())
    seed["schema_version"] = 0
    upgraded = sc.load_placement_seed(seed)
    assert upgraded["schema_version"] == sc.PLACEMENT_SCHEMA_VERSION and upgraded["path"] is None
    assert sc.seed_to_placements(upgraded, sites=[1, 9]) == {1: (0.0, 40.0)}


def test_a_seed_is_checked_against_the_run_in_every_way_it_can_differ(tmp_path):
    seed = sc.load_placement_seed(_write(tmp_path, n_tiles_in_well=3, dtype="uint16", cycle=1,
                                         tile_files={0: ("a", 1), 1: ("b", 2), 2: ("c", 3)}))
    ok = dict(plate="p1", well="a01", sites=[0, 1, 2])
    assert sc.validate_placement_seed(seed, **ok) == []
    with pytest.raises(ValueError, match="ops_placement_seed_mode must be one of"):
        sc.validate_placement_seed(seed, mode="loose", **ok)
    with pytest.raises(ValueError, match="has no tiles to place"):
        sc.validate_placement_seed(seed, plate="p1", well="A1", sites=[])
    with pytest.raises(ValueError, match="is for plate p1 well A1, not plate p2"):
        sc.validate_placement_seed(seed, plate="p2", well="A1", sites=[0])
    with pytest.raises(ValueError, match="has no position for sites"):
        sc.validate_placement_seed(seed, plate="p1", well="A1", sites=[0, 7])
    with pytest.raises(ValueError, match="needs the same tiles"):
        sc.validate_placement_seed(seed, mode="strict", plate="p1", well="A1", sites=[0, 1])
    with pytest.raises(ValueError, match="layout of 3 tiles"):
        sc.validate_placement_seed(seed, n_tiles_in_well=9, **ok)
    with pytest.raises(ValueError, match="px tiles"):
        sc.validate_placement_seed(seed, tile_shape=(1, 1), **ok)
    with pytest.raises(ValueError, match="uint16 tiles"):
        sc.validate_placement_seed(seed, dtype="float32", **ok)
    with pytest.raises(ValueError, match="describes the sbs acquisition"):
        sc.validate_placement_seed(seed, acquisition="phenotype", **ok)
    with pytest.raises(ValueError, match="solved on cycle 1"):
        sc.validate_placement_seed(seed, cycle=4, **ok)
    phenotype = dict(seed, acquisition="phenotype", tile_groups=None)
    with pytest.raises(ValueError, match="holds no tile groups"):
        sc.validate_placement_seed(phenotype, align_model="tile_affine", **ok)


def test_changed_source_files_warn_in_subset_mode_and_stop_a_strict_run(tmp_path):
    seed = sc.load_placement_seed(_write(tmp_path, tile_files={0: ("a", 1), 1: ("b", 2), 2: ("c", 3)}))
    changed = {0: ("a", 1), 1: ("b", 99), 2: ("c", 3)}
    warned = sc.validate_placement_seed(seed, plate="p1", well="A1", sites=[0, 1, 2], tile_files=changed)
    assert len(warned) == 1 and "changed since" in warned[0]
    with pytest.raises(ValueError, match="changed since"):
        sc.validate_placement_seed(seed, mode="strict", plate="p1", well="A1", sites=[0, 1, 2],
                                   tile_files=changed)


def test_a_seed_from_a_database_with_no_geometry_is_refused(tmp_path):
    import sqlite3

    db = tmp_path / "measurements.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (a)")
    with pytest.raises(ValueError, match="has no ops_geometry rows"):
        sc.ops_seed_from_db(str(db), "p1", "A1")


def _phenotype(tmp_path, **change):
    """Write a phenotype placement file and return its path."""
    seed = {"schema": sc.PH_PLACEMENT_SCHEMA, "schema_version": sc.PH_PLACEMENT_SCHEMA_VERSION,
            "plate": "p1", "well": "A1", "phenotype_fields": 37,
            "frame": {"kind": "sbs_tile_anchored", "reference_tiles": {"0": {"y": 0.0, "x": 0.0}}},
            "raster": {"origin": [0, 0], "column_step": [0, 5], "row_step": [5, 0]},
            "transform": {"scale": 1.0, "rotation_deg": 0.0, "field_shape": [8, 8]}}
    seed.update(change)
    path = tmp_path / "ph.json"
    path.write_text(json.dumps({k: v for k, v in seed.items() if v is not None}))
    return str(path)


@pytest.mark.parametrize("change,message", [
    ({"schema": "other"}, "is not a phenotype placement seed"),
    ({"schema_version": "x"}, "is not one this spaCR reads"),
    ({"schema_version": 7}, "is not one this spaCR reads"),
    ({"raster": None}, "is missing raster"),
    ({"frame": {"kind": "other"}}, "frame.kind"),
])
def test_a_phenotype_file_with_a_wrong_header_is_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        sc.load_phenotype_placement_seed(_phenotype(tmp_path, **change))


def test_a_phenotype_file_that_cannot_be_read_is_named(tmp_path):
    with pytest.raises(ValueError, match="cannot be read"):
        sc.load_phenotype_placement_seed(str(tmp_path / "absent.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(ValueError, match="is not valid JSON"):
        sc.load_phenotype_placement_seed(str(bad))
    bad.write_text("[]")
    with pytest.raises(ValueError, match="is not a phenotype placement seed"):
        sc.load_phenotype_placement_seed(str(bad))


def test_the_phenotype_raster_follows_the_reference_tiles_and_refuses_a_misfit(tmp_path):
    seed = sc.load_phenotype_placement_seed(_phenotype(tmp_path))
    raster = sc.phenotype_raster_from_seed(seed, {0: (10.0, 20.0)}, plate="p1", well="a1", fields=37)
    assert raster["offset"] == (10.0, 20.0) and raster["reference_tiles"] == [0]
    assert len(raster["centres"]) == 37 and raster["field_shape"] == (8, 8)
    with pytest.raises(ValueError, match="is for p1 A1, not p2 A1"):
        sc.phenotype_raster_from_seed(seed, {0: (0.0, 0.0)}, plate="p2", well="A1", fields=37)
    with pytest.raises(ValueError, match="describes 37 phenotype fields"):
        sc.phenotype_raster_from_seed(seed, {0: (0.0, 0.0)}, plate="p1", well="A1", fields=9)
    with pytest.raises(ValueError, match="reference tiles"):
        sc.phenotype_raster_from_seed(seed, {5: (0.0, 0.0)}, plate="p1", well="A1", fields=37)
