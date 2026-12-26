"""Cropped-site reader: what is refused, and what is done where a crop or a clear peak is missing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import cpg_cropped as C
from spacr import cpg_full
from tests.test_cpg_crop_pairing_1229 import BATCH, CROP, CYCLES, SHIFT, _tree
from tests.test_cpg_cropped_reader_919 import make_tree

GRID = {"rows": 2, "columns": 2, "pitch": (8, 8), "order": "column", "sites": [1, 2, 3]}


@pytest.fixture(scope="module")
def well(tmp_path_factory):
    top = tmp_path_factory.mktemp("well")
    _tree(top)
    root = str(top / "images" / BATCH / "images_corrected_cropped")
    return root, C.cpg_cropped_index(root)


# the index and the crop grid ----------------------------------------------

def test_a_well_with_no_usable_site_is_refused():
    index = pd.DataFrame([{"plate": "CP1", "well": "Well1", "site": 1, "channel": channel, "size": size}
                          for channel, size in (("CorrDNA", 1), ("CorrER", 100))]
                         + [{"plate": "CP1", "well": "Well1", "site": 2, "channel": channel, "size": size}
                            for channel, size in (("CorrDNA", 100), ("CorrER", 1))])
    missing = pd.DataFrame(columns=["plate", "well", "site", "channel", "expected"])
    with pytest.raises(ValueError, match="no usable site is left under 'root'"):
        C._drop_unusable_sites({"index": index, "missing": missing, "skipped": []},
                               {"cpg_align_source": "none"}, "root")


def test_the_crop_grid_needs_planes_of_one_size(well):
    _root, index = well
    with pytest.raises(ValueError, match="no indexed planes"):
        C.crop_grid(index, "CP9", "W7")
    mixed = index.copy()
    mixed.loc[mixed.index[0], "shape"] = "100x90"
    with pytest.raises(ValueError, match="not of one size"):
        C.crop_grid(mixed, "CP9", "W1")


def test_an_empty_window_overlaps_no_crop():
    assert C.crop_overlaps(GRID, 1, 3, 3, 0, 4) == []


def test_a_crop_without_a_plane_leaves_its_part_of_the_window_empty():
    planes = {1: np.full((8, 8), 5, np.uint16), 2: None}
    window = C.well_window(GRID, 1, 4, 0, 8, 8, planes.get)
    assert (window[:4] == 5).all() and (window[4:] == 0).all()
    assert C.well_window(GRID, 1, 0, 0, 8, 8, lambda site: None).dtype == np.uint16


def test_the_sequencing_stack_is_resized_without_a_nuclear_plane(tmp_path):
    bases = {f"Cycle{c:02d}_{b}": (12, 10) for c in (1, 2, 3) for b in "GTAC"}
    root = make_tree(tmp_path / "images_corrected_cropped", wells=("CP1_Well1",), sites=(1,), shapes=bases)
    index = C.cpg_cropped_index(str(root))
    out = C.load_cpg_site(index, "CP1", "Well1", 1, phenotype_channels=["CorrDNA"], sbs_cycles=3, sbs_bases=list("GTAC"),
                          sbs_dapi=None, resample="nearest")
    assert out["sbs"].shape == (3, 24, 20, 4) and out["dapi"] is None
    assert out["resample_factor"] == (2.0, 2.0)


def test_a_nuclear_plane_alone_is_resized(tmp_path):
    root = make_tree(tmp_path / "images_corrected_cropped", wells=("CP1_Well1",), sites=(1,),
                     shapes={"Cycle01_DAPI": (12, 10)})
    out = C.load_cpg_site(C.cpg_cropped_index(str(root)), "CP1", "Well1", 1, phenotype_channels=["CorrDNA"],
                          sbs_cycles=0, resample="nearest")
    assert out["sbs"] is None and out["dapi"].shape == (24, 20)


def test_the_window_stack_needs_its_own_crop_and_skips_an_incomplete_neighbour(well):
    _root, index = well
    channel = f"Cycle{CYCLES:02d}_A"
    own = index[~((index["site"] == 4) & (index["channel"] == channel))]
    with pytest.raises(ValueError, match=rf"site 4 has no file for \['{channel}'\]"):
        C.load_sbs_window(own, "CP9", "W1", 4, *SHIFT, (CROP, CROP), sbs_cycles=CYCLES)
    beside = index[~((index["site"] == 2) & (index["channel"] == channel))]
    out = C.load_sbs_window(beside, "CP9", "W1", 4, *SHIFT, (CROP, CROP), sbs_cycles=CYCLES)
    assert out["crops"] == [1, 3, 4]
    assert not out["covered"].all() and not out["sbs"][:, ~out["covered"]].any()


# the anchored search ------------------------------------------------------

def _field(size=64, seed=0):
    return np.random.default_rng(seed).integers(100, 2000, (size, size)).astype(np.float32)


def _mosaic(field, reach, dy=0, dx=0):
    out = np.zeros((field.shape[0] + 2 * reach, field.shape[1] + 2 * reach), np.float32)
    out[reach + dy:reach + dy + field.shape[0], reach + dx:reach + dx + field.shape[1]] = field
    return out


def test_a_plane_without_data_is_not_clipped():
    plane = _field(16)
    out = C._anchor_plane(plane, np.zeros(plane.shape, bool))
    assert out.shape == plane.shape and np.isfinite(out).all()


def test_a_peak_beside_an_unscored_offset_is_not_moved():
    surface = np.zeros((3, 3))
    surface[1, 1] = 1.0
    surface[0, 1] = np.nan
    surface[1, 2] = 0.5
    row, column = C._peak_offset(surface, 1, 1)
    assert row == 1.0 and 1.0 < column < 1.5


def test_a_clear_peak_is_accepted_and_one_on_the_border_is_not():
    field = _field()
    found = C.anchored_shift_search(field, _mosaic(field, 8, 2, -3), 8, factor=4)
    assert found["accepted"] and (found["offset_dy"], found["offset_dx"]) == (8, -12)
    edge = C.anchored_shift_search(field, _mosaic(field, 8, 8, 0), 8, factor=4)
    assert not edge["accepted"] and "border of the search" in edge["reason"]


def test_a_repeated_pattern_has_no_clear_peak():
    tile = _field(8, seed=3)
    painting = np.tile(tile, (8, 8))
    mosaic = np.tile(tile, (10, 10))
    found = C.anchored_shift_search(painting, mosaic, 8, factor=4)
    assert not found["accepted"] and "is not clear" in found["reason"]


def test_blocks_without_data_are_not_counted(monkeypatch):
    """Parts of a field no crop covers do not vote; with no readable part the share is NaN."""
    field = _field()
    field[:, 32:] = 0
    found = C.anchored_shift_search(field, _mosaic(field, 8), 8, factor=4)
    assert found["anchor_rigid"] == 1.0 and (found["offset_dy"], found["offset_dx"]) == (0, 0)
    monkeypatch.setattr(C, "SHIFT_ANCHOR_MIN_SIGNAL", 1e6)
    assert np.isnan(C.anchored_shift_search(field, _mosaic(field, 8), 8, factor=4)["anchor_rigid"])
    monkeypatch.undo()
    monkeypatch.setattr(C, "SHIFT_ANCHOR_BLOCKS", 100)
    assert np.isnan(C.anchored_shift_search(field, _mosaic(field, 8), 8, factor=4)["anchor_rigid"])


# the shift check ----------------------------------------------------------

def test_a_site_without_a_nuclear_plane_is_refused(well):
    _root, index = well
    for channel in ("CorrDNA", "Cycle01_DAPI"):
        short = index[~((index["site"] == 4) & (index["channel"] == channel))]
        with pytest.raises(ValueError, match="refusing the site"):
            C.check_painting_shift(short, "CP9", "W1", 4, SHIFT)


def test_a_refinement_that_does_not_fit_leaves_the_coarse_shift(well, monkeypatch):
    _root, index = well
    monkeypatch.setattr(C, "_refine_shift", lambda *a, **k: (5000, 5000))
    out = C.check_painting_shift(index, "CP9", "W1", 4, (0, 0))
    assert out["check"] == "measured"
    assert max(abs(out["dy"] - SHIFT[0]), abs(out["dx"] - SHIFT[1])) <= C.SHIFT_CHECK_DOWNSAMPLE


def test_a_refinement_without_a_peak_returns_the_coarse_shift():
    grid = {"rows": 1, "columns": 1, "pitch": (64, 64), "order": "column", "sites": [1]}
    first, second = _field(64, 1), _field(64, 2)
    assert C._refine_shift(grid, 1, (4, -8), first, {1: second}.get) == (4, -8)


# the full-well layout -----------------------------------------------------

def _prepared(shift):
    """A layout of one 2 x 2 well whose shifts come from ``shift(site, prior)``."""
    layout = object.__new__(cpg_full.Prepared)
    layout.plate, layout.sites, layout.shifts = "CP9", {"W1": [1, 2, 3, 4]}, {}
    layout.grid = lambda well: dict(GRID, sites=[1, 2, 3, 4])
    layout.shift = lambda well, site, prior=None: shift(site, prior)
    return layout


REFUSED = "refusing the site: the shift does not fit the images"


def test_a_site_with_no_checked_neighbour_has_no_neighbour_shift():
    layout = _prepared(None)
    layout.grid = lambda well: {"rows": 4, "columns": 4, "pitch": (8, 8), "order": "column",
                                "sites": list(range(1, 17))}
    assert layout.neighbour_shift("W1", 1, {16: {"dy": 3, "dx": 4}}) is None
    assert layout.neighbour_shift("W1", 1, {2: {"dy": 3, "dx": 4}, 1: {"dy": 9, "dx": 9}}) == (3, 4)


@pytest.mark.parametrize("anchored", [False, True])
def test_an_unreadable_file_is_not_taken_for_a_bad_shift(anchored):
    def shift(site, prior):
        if site == 4 and (prior is not None) == anchored:
            raise ValueError("Site_4.tiff is damaged")
        if site == 4:
            raise ValueError(REFUSED)
        return {"dy": 1, "dx": 2, "check": "logged"}

    layout = _prepared(shift)
    with pytest.raises(ValueError, match="is damaged"):
        layout.well_shifts("W1")
    assert layout.shifts == {}


def test_a_well_whose_every_shift_is_refused_is_refused():
    def shift(site, prior):
        raise ValueError(REFUSED)

    with pytest.raises(ValueError, match="CP9 W1: no site has a painting shift that fits"):
        _prepared(shift).well_shifts("W1")


def test_one_field_overlaps_nothing():
    placed = pd.DataFrame([{"site": 1, "centre_y": 5, "centre_x": 5, "field_height": 10, "field_width": 10}])
    out = cpg_full.field_overlap_check(placed)
    assert out["verdict"] == "PASS" and out["fields"] == 1 and out["pitch_px"] is None
