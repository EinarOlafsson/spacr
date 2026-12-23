"""Item 1229: the painting shift is checked, the neighbouring sequencing crops are read, fields sit at their true positions.

The cpg0021 crops are tiles of one stitched well image (column-major, one
crop pitch apart). A synthetic 2 x 2 well is cut into four 256 px crops; each
painting field is the well image moved by a shift of more than half a crop,
so most of a field lies over the neighbouring sequencing crops. Pinned here:

* a cell that lies over a neighbouring crop is genotyped from that crop, and
  every cell is called once, with its own guide;
* a wrong logged shift (PERISCOPE logs about 0 where 04Align failed) is
  caught by the image check and replaced by the measured shift;
* the fields are placed at their true crop-grid positions, so only physical
  neighbours overlap (the field-overlap test), and the synthetic gapped grid
  of earlier versions fails that test;
* ``site_summary.csv``, ``cells_per_guide.csv`` and ``cells_per_gene.csv``
  keep every well when a plate is decoded one well per run.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import cpg_cropped as C
from spacr import cpg_full
from spacr import ops_prefix as P
from spacr.tabular import read_table
from tests.test_ops_spacer_prefix_decode_920 import SPACERS, library_table

BASES = ("G", "T", "A", "C")
BATCH = "20200101_TEST"
CROP = 256
CYCLES = 12
SHIFT = (-150, -140)
GUIDES = [SPACERS[k][0] for k in range(3)]
GENES = [SPACERS[k][1] for k in range(3)]


def _well(seed=0):
    """A 2 x 2 crop well: sequencing stack, nuclear plane and cell labels with their guides."""
    rng = np.random.default_rng(seed)
    size = 2 * CROP
    labels = np.zeros((size, size), np.int32)
    stack = np.zeros((CYCLES, size, size, 4), np.uint16)
    dapi = np.full((size, size), 100.0)
    yy, xx = np.mgrid[0:size, 0:size]
    guides = {}
    cell = 0
    for _ in range(4000):
        y0, x0 = (int(v) for v in rng.integers(2, size - 18, 2))
        if labels[max(0, y0 - 2):y0 + 18, max(0, x0 - 2):x0 + 18].any():
            continue
        cell += 1
        labels[y0:y0 + 16, x0:x0 + 16] = cell
        guides[cell] = cell % 3
        spacer = GUIDES[guides[cell]]
        box = (slice(y0, y0 + 16), slice(x0, x0 + 16))
        local_y, local_x = yy[box], xx[box]
        for dy, dx in ((4, 4), (4, 11), (11, 7)):
            spot = np.exp(-((local_y - y0 - dy) ** 2 + (local_x - x0 - dx) ** 2) / 2.0) * 3000
            for c in range(CYCLES):
                k = BASES.index(spacer[c])
                stack[c][box + (k,)] = np.maximum(stack[c][box + (k,)], spot.astype(np.uint16))
        dapi[box] += 2000 * np.exp(-((local_y - y0 - 8) ** 2 + (local_x - x0 - 8) ** 2) / 18.0)
    dapi += rng.normal(0, 20, dapi.shape)
    return stack, np.clip(dapi, 1, None).astype(np.uint16), labels, guides


def _crop(image, site, offset=(0, 0)):
    """Crop ``site`` of a well image (column-major 2 x 2), cut ``offset`` from its grid position."""
    column, row = divmod(site - 1, 2)
    padded = np.pad(image, CROP)
    y, x = CROP + row * CROP + offset[0], CROP + column * CROP + offset[1]
    return padded[y:y + CROP, x:x + CROP].copy()


def _field(image, site, shift=SHIFT):
    """The painting field of ``site``: the well image under the crop moved by ``shift``."""
    column, row = divmod(site - 1, 2)
    padded = np.pad(image, CROP)
    y, x = CROP + row * CROP + shift[0], CROP + column * CROP + shift[1]
    return padded[y:y + CROP, x:x + CROP].copy()


def _write_image_csv(top, well_number, site, logged):
    folder = top / "workspace" / "analysis" / BATCH / f"CP9-Well{well_number}-{site}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "Image.csv").write_text(
        "ImageNumber,Align_Xshift_DAPI_Painting,Align_Yshift_DAPI_Painting\n"
        f"1,{logged[1]},{logged[0]}\n")


def _tree(top, wells=(1,), wrong=None, offset=(0, 0)):
    """The cpg0021 layout of the synthetic well(s) and painting-frame label masks.

    :param wrong: ``{site: logged (dy, dx)}`` written instead of the true shift.
    :param offset: the sequencing crops of the second column are cut this far
        from their grid position (as PERISCOPE's are, by a few pixels); their
        true shift is ``SHIFT - offset``.
    :returns: the truth: labels, guides and the mask template.
    """
    stack, dapi, labels, guides = _well()
    masks = top / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    for number in wells:
        well = top / "images" / BATCH / "images_corrected_cropped" / f"CP9_Well{number}"
        for site in (1, 2, 3, 4):
            moved = offset if site > 2 else (0, 0)
            true = (SHIFT[0] - moved[0], SHIFT[1] - moved[1])
            for c in range(CYCLES):
                for k, base in enumerate(BASES):
                    name = f"Cycle{c + 1:02d}_{base}"
                    (well / name).mkdir(parents=True, exist_ok=True)
                    tifffile.imwrite(well / name / f"{name}_Site_{site}.tiff",
                                     _crop(stack[c, ..., k], site, moved))
            for name, plane in (("Cycle01_DAPI", _crop(dapi, site, moved)), ("CorrDNA", _field(dapi, site))):
                (well / name).mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(well / name / f"{name}_Site_{site}.tiff", np.ascontiguousarray(plane))
            logged = (wrong or {}).get(site, true)
            _write_image_csv(top, number, site, (-logged[0], -logged[1]))
            tifffile.imwrite(masks / f"CP9_Well{number}_{site}_cells.tiff",
                             _field(labels, site).astype(np.uint16))
    return labels, guides, str(masks / "{plate}_{well}_{site}_cells.tiff")


def _decode(top, masks, name, wells=None):
    library = top / "Barcodes.csv"
    library_table(SPACERS).to_csv(library, index=False)
    settings = {"ops_layout": "cpg_cropped", "ops_library_mode": "spacer_prefix",
                "cpg_root": str(top / "images" / BATCH / "images_corrected_cropped"),
                "cpg_phenotype_channels": ["CorrDNA"], "ops_library": str(library),
                "ops_prefix_masks": masks, "ops_prefix_masks_frame": "painting",
                "ops_read_threshold": 10.0, "n_workers": 1, "dst_root": str(top / name)}
    if wells:
        settings["cpg_wells"] = wells
    return P.run_prefix_decode(settings)


def _table(out, name):
    return read_table(os.path.join(out["folder"], name), canonicalise=False, report=None)


def _whole_cells(labels, site, shift=SHIFT):
    """The cells whose whole square lies inside the painting field of ``site``."""
    field = _field(labels, site, shift)
    ids, counts = np.unique(field[field > 0], return_counts=True)
    return {int(i) for i, n in zip(ids, counts) if n == 256}


def test_crop_grid_is_read_from_the_files(tmp_path):
    _tree(tmp_path)
    index = C.cpg_cropped_index(str(tmp_path / "images" / BATCH / "images_corrected_cropped"))
    grid = C.crop_grid(index, "CP9", "W1")
    assert (grid["rows"], grid["columns"], grid["pitch"], grid["order"]) == (2, 2, (CROP, CROP), "column")
    assert [C.crop_origin(grid, s) for s in (1, 2, 3, 4)] == [(0, 0), (CROP, 0), (0, CROP), (CROP, CROP)]
    crops = C.crop_overlaps(grid, 4, *SHIFT, CROP, CROP)
    assert [e["site"] for e in crops] == [1, 2, 3, 4]


def test_cells_over_a_neighbouring_crop_are_genotyped_once(tmp_path):
    labels, guides, masks = _tree(tmp_path)
    out = _decode(tmp_path, masks, "run")
    cells = _table(out, "cells_CP9_W1.csv")
    called = cells[cells["gene"].notna()]
    assert not called.duplicated(["site", "cell"]).any()
    field = _field(labels, 4)
    own = np.zeros((CROP, CROP), bool)
    own[-SHIFT[0]:, -SHIFT[1]:] = True
    elsewhere = {c for c in _whole_cells(labels, 4) if not own[field == c].any()}
    assert len(elsewhere) >= 10
    site4 = called[called["site"] == 4].set_index("cell")
    assert elsewhere <= set(site4.index)
    for cell in elsewhere:
        assert site4.loc[cell, "gene"] == GENES[guides[cell]]
    every = set().union(*(_whole_cells(labels, s) for s in (1, 2, 3, 4)))
    assert called.groupby("cell")["site"].nunique().max() == 1
    assert every <= set(called["cell"])
    for row in called.itertuples():
        assert row.gene == GENES[guides[row.cell]]
    record = _table(out, "label_frame_CP9_W1.csv").set_index("site")
    assert set(record["check"]) == {"logged"}
    assert record.loc[4, "sbs_crops"] == "1;2;3;4"
    assert (record["cells_uncovered"] >= 0).all()


def test_each_crop_under_a_field_is_placed_by_its_own_shift(tmp_path):
    """The second column of crops is cut 12 px off the grid: the field of site 4 reads crops 1 and 2 by their shift."""
    labels, guides, masks = _tree(tmp_path, offset=(0, 12))
    out = _decode(tmp_path, masks, "run")
    record = _table(out, "label_frame_CP9_W1.csv").set_index("site")
    assert (record.loc[4, "dy"], record.loc[4, "dx"]) == (SHIFT[0], SHIFT[1] - 12)
    assert (record.loc[1, "dy"], record.loc[1, "dx"]) == SHIFT
    cells = _table(out, "cells_CP9_W1.csv")
    called = cells[cells["gene"].notna()]
    site4 = called[called["site"] == 4].set_index("cell")
    field = _field(labels, 4)
    left = {c for c in _whole_cells(labels, 4) if np.nonzero(field == c)[1].max() < -SHIFT[1] - 12}
    assert len(left) >= 5 and left <= set(site4.index)
    assert all(row.gene == GENES[guides[row.cell]] for row in called.itertuples())


def test_a_wrong_logged_shift_is_caught_and_replaced(tmp_path):
    labels, guides, masks = _tree(tmp_path, wrong={4: (0, 0)})
    root = str(tmp_path / "images" / BATCH / "images_corrected_cropped")
    index = C.cpg_cropped_index(root)
    found = C.painting_to_sbs_shift(index, "CP9", "W1", 4, cpg_root=root)
    assert found["check"] == "measured" and (found["logged_dy"], found["logged_dx"]) == (0, 0)
    assert (found["dy"], found["dx"]) == SHIFT
    assert found["ncc_logged"] < C.SHIFT_MIN_NCC <= found["ncc_used"]
    right = C.painting_to_sbs_shift(index, "CP9", "W1", 1, cpg_root=root)
    assert right["check"] == "logged" and (right["dy"], right["dx"]) == SHIFT
    out = _decode(tmp_path, masks, "run")
    record = _table(out, "label_frame_CP9_W1.csv").set_index("site")
    assert record.loc[4, "check"] == "measured"
    assert (record.loc[4, "dy"], record.loc[4, "dx"]) == SHIFT
    called = _table(out, "cells_CP9_W1.csv")
    called = called[(called["site"] == 4) & called["gene"].notna()]
    assert len(called) >= 10
    assert all(row.gene == GENES[guides[row.cell]] for row in called.itertuples())


def test_a_shift_no_image_supports_is_refused(tmp_path):
    _tree(tmp_path)
    well = tmp_path / "images" / BATCH / "images_corrected_cropped" / "CP9_Well1"
    noise = np.random.default_rng(5).integers(100, 3000, (CROP, CROP)).astype(np.uint16)
    tifffile.imwrite(well / "CorrDNA" / "CorrDNA_Site_4.tiff", noise)
    root = str(well.parent)
    with pytest.raises(ValueError, match="does not fit the images"):
        C.painting_to_sbs_shift(C.cpg_cropped_index(root), "CP9", "W1", 4, cpg_root=root)


def test_fields_sit_at_their_true_positions_and_only_neighbours_overlap(tmp_path):
    _tree(tmp_path, wrong={4: (0, 0)})
    settings = {"ops_layout": "cpg_cropped", "plate": "CP9",
                "cpg_root": str(tmp_path / "images" / BATCH / "images_corrected_cropped"),
                "cpg_phenotype_channels": ["CorrDNA"], "cpg_sbs_dapi": "Cycle01_DAPI"}
    prepared = cpg_full.Prepared(settings)
    db = str(tmp_path / "out" / "measurements.db")
    os.makedirs(tmp_path / "out", exist_ok=True)
    prepared.place_stitch(db, "W1")
    report = prepared.place_phenotype(db, "W1")
    from spacr.ops_engine import _well_rows

    placed = _well_rows(db, "ops_phenotype", "CP9", "W1").set_index("site")
    for site in (1, 2, 3, 4):
        y, x = C.crop_origin(prepared.grid("W1"), site)
        assert placed.loc[site, "centre_y"] == y + CROP / 2 + SHIFT[0]
        assert placed.loc[site, "centre_x"] == x + CROP / 2 + SHIFT[1]
    assert report["painting_shift_replaced"] == [4]
    assert report["field_overlap"]["verdict"] == "PASS"


def test_the_overlap_test_fails_a_synthetic_grid():
    """Non-neighbours overlapping in the placement fail; the distances use the physical positions."""
    def rows(centres):
        return pd.DataFrame([{"site": s, "centre_y": y, "centre_x": x, "field_height": 100,
                              "field_width": 100} for s, (y, x) in centres.items()])

    true = {s: (((s - 1) % 3) * 100 + 50, ((s - 1) // 3) * 100 + 50) for s in range(1, 10)}
    assert cpg_full.field_overlap_check(rows(true), true)["verdict"] == "PASS"
    gapped = {s: ((n // 3) * 110 + 50, (n % 3) * 110 + 50) for n, s in enumerate(range(1, 10))}
    assert cpg_full.field_overlap_check(rows(gapped), true)["overlapping_pairs"] == 0
    gapped[9] = (gapped[1][0] + 20, gapped[1][1] + 80)
    result = cpg_full.field_overlap_check(rows(gapped), true)
    assert result["verdict"] == "FAIL" and result["non_neighbour_pairs"] >= 1
    assert result["pitch_px"] == 100 and result["non_neighbour_overlap_px"] > 0
    assert max(result["distance_pitches"].values()) > cpg_full.NEIGHBOUR_PITCHES


def test_per_run_summaries_keep_every_well(tmp_path):
    _labels, _guides, masks = _tree(tmp_path, wells=(1, 2))
    first = _decode(tmp_path, masks, "run", wells=["CP9_Well1"])
    one = _table(first, "cells_per_gene.csv")
    _decode(tmp_path, masks, "run", wells=["CP9_Well2"])
    summary = _table(first, "site_summary.csv")
    assert set(summary["well"]) == {"W1", "W2"} and len(summary) == 8
    genes = _table(first, "cells_per_gene.csv")
    assert set(genes["well"]) == {"W1", "W2"}
    assert genes[genes["well"] == "W1"]["cells"].sum() == one["cells"].sum()
    guides = _table(first, "cells_per_guide.csv")
    assert set(guides["well"]) == {"W1", "W2"}
    _decode(tmp_path, masks, "run", wells=["CP9_Well1"])
    again = _table(first, "site_summary.csv")
    assert len(again) == 8 and set(again["well"]) == {"W1", "W2"}


def test_a_rerun_that_rescues_no_cell_is_stored(tmp_path):
    """A well whose rerun rescues nothing writes the rescue provenance all-null and registers.

    Its guides lose the 'all_rescues_biased' exclusion (item 1181) the same way.
    """
    pa = pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from spacr import store

    project = str(tmp_path / "store")

    def write(field, label, fraction, reason):
        table = pa.table({"object_key": pa.array(np.arange(1, 5), pa.int64()),
                          "rescue_source_field": field, "rescue_source_label": label,
                          "rescue_clipped_fraction": fraction, "profile_excluded_reason": reason,
                          "area": pa.array(np.ones(4, "float32"))})
        store.write_table(project, "merge", table, plate="P", well="W4", sort_by=())
        return store.register(project)

    write(pa.array([3, None, None, None], pa.int32()), pa.array([7, None, None, None], pa.uint32()),
          pa.array([0.2, None, None, None], pa.float32()),
          pa.array(["all_rescues_biased", None, None, None], pa.string()))
    write(pa.nulls(4, pa.int32()), pa.nulls(4, pa.uint32()), pa.nulls(4, pa.float32()),
          pa.nulls(4, pa.string()))
    with store.open(project) as handle:
        held = handle.query("SELECT rescue_source_field FROM merge WHERE well = 'W4'")
    assert len(held) == 4 and held["rescue_source_field"].isna().all()
