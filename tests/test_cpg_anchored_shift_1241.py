"""Item 1241: a cropped site that fails the painting shift check is searched around its neighbours' shift.

PERISCOPE sites were refused by the item 1229 check where a haze or a bright
fibre in the sequencing nuclear crop (CP186C W3 sites 50 and 56, CP186H W1
site 18, CP257D W5 site 44) took the NCC at the right shift to 0.2-0.38.
Pinned here, on the synthetic 2 x 2 crop well of item 1229:

* a site whose sequencing crop holds a bright haze and a fibre is refused
  by the plain check, and placed at the right shift by the anchored search
  around the shift of its checked neighbours (``check`` ``'anchored'``), and
  its cells are then called with their own guides;
* a painting field unrelated to the sequencing crops stays refused, with
  the reason, at its neighbours' shift (``source`` ``'neighbour_median'``);
* the search itself: a clear peak is found within one pixel, and noise, a
  field with too little sequencing under it and a field with a seam are refused;
* a well without refused sites gets the same records and report as before.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import cpg_cropped as C
from spacr import cpg_full
from tests.test_cpg_crop_pairing_1229 import BATCH, CROP, GENES, SHIFT, _table, _tree


def _settings(top):
    return {"ops_layout": "cpg_cropped", "plate": "CP9",
            "cpg_root": str(top / "images" / BATCH / "images_corrected_cropped"),
            "cpg_phenotype_channels": ["CorrDNA"], "cpg_sbs_dapi": "Cycle01_DAPI"}


def _soil(top, site=4):
    """Lay a bright haze and a thin fibre over the sequencing nuclear crop of ``site``."""
    path = top / "images" / BATCH / "images_corrected_cropped" / "CP9_Well1" / "Cycle01_DAPI" / f"Cycle01_DAPI_Site_{site}.tiff"
    plane = tifffile.imread(path).astype(np.float64)
    yy, xx = np.mgrid[0:CROP, 0:CROP]
    plane += 40000.0 * np.exp(-((yy - 170) ** 2 + (xx - 150) ** 2) / (2 * 45.0 ** 2))
    fibre = np.abs(yy - (40 + 0.6 * xx)) < 1
    plane[fibre] += 2000.0
    tifffile.imwrite(path, np.clip(plane, 0, 65535).astype(np.uint16))


def test_debris_in_the_sequencing_crop_is_registered_from_the_neighbours(tmp_path):
    labels, guides, masks = _tree(tmp_path)
    _soil(tmp_path)
    root = str(tmp_path / "images" / BATCH / "images_corrected_cropped")
    index = C.cpg_cropped_index(root)
    plain = C.check_painting_shift(index, "CP9", "W1", 4, SHIFT)
    assert plain["check"] == "refused"
    prepared = cpg_full.Prepared(_settings(tmp_path))
    found = prepared.well_shifts("W1")
    assert found[4]["check"] == "anchored"
    assert max(abs(found[4]["dy"] - SHIFT[0]), abs(found[4]["dx"] - SHIFT[1])) <= 1
    assert (found[4]["prior_dy"], found[4]["prior_dx"]) == SHIFT
    assert found[4]["anchor_ratio"] >= C.SHIFT_ANCHOR_MIN_RATIO
    assert {found[s]["check"] for s in (1, 2, 3)} == {"logged"}
    db = str(tmp_path / "out" / "measurements.db")
    os.makedirs(tmp_path / "out", exist_ok=True)
    prepared.place_stitch(db, "W1")
    report = prepared.place_phenotype(db, "W1")
    assert report["painting_shift_refused"] == [] and report["painting_shift_anchored"] == [4]
    assert "painting_shift_refused_reason" not in report
    library = tmp_path / "Barcodes.csv"
    from spacr import ops_prefix as P
    from tests.test_ops_spacer_prefix_decode_920 import SPACERS, library_table

    library_table(SPACERS).to_csv(library, index=False)
    settings = {"ops_layout": "cpg_cropped", "ops_library_mode": "spacer_prefix", "cpg_root": root,
                "cpg_phenotype_channels": ["CorrDNA"], "ops_library": str(library),
                "ops_prefix_masks": masks, "ops_prefix_masks_frame": "painting",
                "ops_read_threshold": 10.0, "n_workers": 1, "dst_root": str(tmp_path / "anchored"),
                "cpg_checked_shifts": {"W1": found}}
    decoded = P.run_prefix_decode(settings)
    record = _table(decoded, "label_frame_CP9_W1.csv").set_index("site")
    assert record.loc[4, "check"] == "anchored"
    cells = _table(decoded, "cells_CP9_W1.csv")
    called = cells[(cells["site"] == 4) & cells["gene"].notna()]
    assert len(called) >= 10
    assert all(row.gene == GENES[guides[row.cell]] for row in called.itertuples())


def test_a_field_unrelated_to_the_sequencing_stays_refused_with_its_reason(tmp_path):
    _tree(tmp_path)
    well = tmp_path / "images" / BATCH / "images_corrected_cropped" / "CP9_Well1"
    noise = np.random.default_rng(5).integers(100, 3000, (CROP, CROP)).astype(np.uint16)
    tifffile.imwrite(well / "CorrDNA" / "CorrDNA_Site_4.tiff", noise)
    prepared = cpg_full.Prepared(_settings(tmp_path))
    found = prepared.well_shifts("W1")
    assert found[4]["check"] == "refused"
    assert found[4]["source"] == "neighbour_median"
    assert (found[4]["dy"], found[4]["dx"]) == SHIFT
    assert "near its neighbours' shift" in found[4]["reason"]
    db = str(tmp_path / "out" / "measurements.db")
    os.makedirs(tmp_path / "out", exist_ok=True)
    prepared.place_stitch(db, "W1")
    report = prepared.place_phenotype(db, "W1")
    assert report["painting_shift_refused"] == [4]
    assert "painting_shift_anchored" not in report
    assert report["painting_shift_refused_source"] == {"4": "neighbour_median"}
    assert "refusing the site" in report["painting_shift_refused_reason"]["4"]


def _nuclei(shape, seed):
    rng = np.random.default_rng(seed)
    plane = np.full(shape, 50.0)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for y, x in rng.integers(0, shape, (int(shape[0] * shape[1] / 60), 2)):
        plane += 1000.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2.0)
    return plane + rng.normal(0, 5, shape)


def test_the_anchored_search_finds_a_clear_peak_and_refuses_the_rest():
    reach = 12
    well = _nuclei((160, 160), 1)
    field = well[30:126, 30:126]
    offset = (5, -3)
    top, left = 30 - offset[0] - reach, 30 - offset[1] - reach
    mosaic = well[top:top + 96 + 2 * reach, left:left + 96 + 2 * reach].copy()
    found = C.anchored_shift_search(field, mosaic, reach, factor=4)
    assert found["accepted"] and found["reason"] == ""
    assert (found["offset_dy"], found["offset_dx"]) == (offset[0] * 4, offset[1] * 4)
    assert found["anchor_rigid"] == 1.0

    other = _nuclei((96, 96), 2)
    refused = C.anchored_shift_search(other, mosaic, reach, factor=4)
    assert not refused["accepted"] and refused["anchor_ncc"] < C.SHIFT_ANCHOR_MIN_NCC

    empty = mosaic.copy()
    empty[:] = 0
    empty[:3, :] = mosaic[:3, :]
    bare = C.anchored_shift_search(field, empty, reach, factor=4)
    assert not bare["accepted"] and "cover at most" in bare["reason"]

    seam = mosaic.copy()
    half = seam.shape[0] // 2
    seam[:half] = well[0:half, 40:40 + seam.shape[1]]
    split = C.anchored_shift_search(field, seam, reach, factor=4)
    assert not split["accepted"]
    assert "not one rigid piece" in split["reason"] or "not clear" in split["reason"]

    with pytest.raises(ValueError, match="needs"):
        C.anchored_shift_search(field, mosaic[1:], reach)


def test_a_well_without_refused_sites_is_placed_as_before(tmp_path):
    _tree(tmp_path, wrong={4: (0, 0)})
    prepared = cpg_full.Prepared(_settings(tmp_path))
    found = prepared.well_shifts("W1")
    assert [found[s]["check"] for s in (1, 2, 3, 4)] == ["logged", "logged", "logged", "measured"]
    for record in found.values():
        assert not any(k.startswith(("anchor_", "prior_")) or k == "refused_reason" for k in record)
    root = str(tmp_path / "images" / BATCH / "images_corrected_cropped")
    index = C.cpg_cropped_index(root)
    assert found[4] == C.painting_to_sbs_shift(index, "CP9", "W1", 4, cpg_root=root,
                                               grid=prepared.grid("W1"))
    db = str(tmp_path / "out" / "measurements.db")
    os.makedirs(tmp_path / "out", exist_ok=True)
    prepared.place_stitch(db, "W1")
    report = prepared.place_phenotype(db, "W1")
    assert not {"painting_shift_anchored", "painting_shift_refused_reason",
                "painting_shift_refused_source"} & set(report)
