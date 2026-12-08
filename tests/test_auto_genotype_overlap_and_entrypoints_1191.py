"""Item 1191: capped auto-genotyping on tiles that overlap, and its well and plate entry points.

Two synthetic tiles share nuclei: each reads the other tile's nuclei as foreign
reads, so the split-read disagreement is measurable, and every nucleus carries
enough central reads to be a silver cell. The second tile reads the first
tile's nuclei as the WRONG guide, so exactly half of the split references
disagree with the call that owns them.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from spacr import ops_auto_genotype as AG
from spacr import ops_sbs

LIBRARY = ["ACGTAC", "TGCATG", "CATGCA", "GTACGT", "AACCGG", "TTGGCC", "CCAATT", "GGTTAA"]


def _tile(site, wrong):
    """One tile: owns 30 nuclei with six reads each and reads 10 foreign nuclei twice."""
    owned = np.arange(1, 31) if site % 2 == 0 else np.arange(11, 41)
    foreign = np.arange(31, 41) if site % 2 == 0 else np.arange(1, 11)
    rows = [(int(o), LIBRARY[o % 8], True) for o in owned for _ in range(6)]
    rows += [(int(o), LIBRARY[(o + 1) % 8 if wrong else o % 8], False)
             for o in foreign for _ in range(2)]
    n = len(rows)
    values = np.full((n, 6, 4), 10.0, np.float32)
    for i, (_, code, _owned) in enumerate(rows):
        for c, base in enumerate(code):
            values[i, c, ops_sbs.BASES.index(base)] = 1000.0
    ids = np.arange(1, 41)
    centres = np.column_stack([100.0 + 60 * (ids // 6), 100.0 + 60 * (ids % 6)])
    return {"strength": np.full(n, 500.0, np.float32), "values": values,
            "peaks": np.array([centres[r[0] - 1] for r in rows], np.int32),
            "gap": np.array([[-1.0, 9.0]] * n, np.float32),
            "id0": np.array([r[0] for r in rows]), "id1": np.full(n, -1),
            "owned0": np.array([r[2] for r in rows]), "owned_ids": owned,
            "owned_areas": np.full(len(owned), 80.0), "cycles": np.arange(1, 7),
            "nuc_ids": ids, "nuc_centroids": centres, "nuc_areas": np.full(40, 80.0)}


@pytest.fixture()
def tiles(tmp_path):
    folder = tmp_path / "A01" / "decode_cache"
    folder.mkdir(parents=True)
    paths = []
    for site in range(2):
        path = str(folder / f"site{site:04d}.npz")
        np.savez(path, **_tile(site, wrong=site == 1))
        paths.append(path)
    return paths


def _settings(**extra):
    from spacr.ops_settings import ops_defaults

    return ops_defaults({"ops_auto_reps": 20, "ops_auto_min_silver": 5,
                         "ops_decoy_library_k": 2, "ops_assign_by_cell_territory": True,
                         "ops_footprint": 3.0, "ops_ring_owner": False, **extra})


def _rule():
    from spacr import ops_decode

    resolved = ops_decode.resolve_settings(
        {"ops_assign_by_cell_territory": True, "ops_footprint": 3.0,
         "ops_ring_owner": False, "ops_decoy_library_k": 2})
    return ops_decode._cached_rule(resolved, LIBRARY, read_threshold=100.0,
                                   single_read_quality=0.06, pixel_quality=0.2)


GRIDS = {"Q": (0.0, 0.1, 0.3), "T": (0.5, 0.9, 1.0)}


def _run(tiles, **kw):
    rule, library, decoys, crosstalk = _rule()
    return AG.run_auto_genotype(tiles, rule, library, decoys, _settings(), crosstalk=crosstalk,
                                grids=GRIDS, log=lambda line: None, **kw)


def test_split_read_disagreement_is_half_when_one_tile_reads_the_other_wrongly(tiles):
    out = _run(tiles)
    assert out["errors"]["measured"] == ["decoy", "split", "silver"]
    arm = out["arms"][out["default"]]
    assert arm["split"]["v"] == pytest.approx(50.0)
    assert arm["silver"]["v"] == 0.0 and arm["decoy"]["v"] == 0.0
    assert arm["yield"]["v"] == 100.0 and arm["nuclei"] == 60
    assert out["caps"]["split"]["cap"] == pytest.approx(50.0)
    # silver has no setting to move with the ring owner off: it is reported, never capped
    assert "silver" not in out["caps"]
    assert "ring owner is off" in out["errors"]["notes"]["silver"]


def test_split_and_silver_tallies_do_not_depend_on_the_number_of_workers(tiles):
    one = _run(tiles, workers=1)
    two = _run(tiles, workers=2)
    assert one["arms"] == two["arms"]
    assert one["choice"]["chosen"] == two["choice"]["chosen"]


def test_too_few_silver_cells_is_a_note_not_an_error(tiles):
    rule, library, decoys, crosstalk = _rule()
    out = AG.run_auto_genotype(tiles, rule, library, decoys, _settings(ops_auto_min_silver=1000),
                               crosstalk=crosstalk, grids=GRIDS, log=lambda line: None)
    assert "silver" not in out["errors"]["measured"]
    assert out["errors"]["notes"]["silver"] == "fewer than 1000 silver cells"


def test_no_foreign_reads_means_no_split_error(tmp_path):
    folder = tmp_path / "cache"
    folder.mkdir()
    paths = []
    for site in range(2):
        tile = _tile(site, wrong=False)
        keep = tile["owned0"]
        for key in ("strength", "values", "peaks", "gap", "id0", "id1", "owned0"):
            tile[key] = tile[key][keep]
        path = str(folder / f"site{site:04d}.npz")
        np.savez(path, **tile)
        paths.append(path)
    out = _run(paths)
    assert "split" not in out["errors"]["measured"]
    assert out["errors"]["notes"]["split"] == "no nucleus is read in two tiles"


def test_the_report_and_figure_cover_every_measured_error(tiles, tmp_path):
    out = _run(tiles)
    files = AG.write_report(out, str(tmp_path / "rep"), "A01")
    record = json.load(open(files["choice"]))
    assert record["well"] == "A01" and record["caps"]["split"]["cap"] == pytest.approx(50.0)
    assert record["chosen_row"]["chosen"] and record["default_row"]["default"]
    assert os.path.getsize(files["figure"]) > 1000 and os.path.getsize(files["arms"]) > 0


def test_a_well_is_auto_genotyped_from_its_cache_folder_and_written(tiles, tmp_path):
    folder = os.path.dirname(tiles[0])
    lines = []
    out = AG.auto_genotype_well(folder, _settings(), LIBRARY, folder=str(tmp_path / "out"),
                                grids=GRIDS, sites=[0, 1], log=lines.append)
    assert out["provenance"]["path"] == "barcode" and out["provenance"]["sites"] == [0, 1]
    assert os.path.exists(out["files"]["choice"]) and "A01" in out["files"]["choice"]
    assert any(line.startswith("auto genotyping: defaults") for line in lines)
    only = AG.auto_genotype_well(folder, _settings(), LIBRARY, sites=[0], grids=GRIDS,
                                 log=lambda line: None, read_threshold=100.0,
                                 single_read_quality=0.06, pixel_quality=0.2)
    assert only["provenance"]["sites"] == [0] and "files" not in only
    with pytest.raises(FileNotFoundError):
        AG.auto_genotype_well(str(tmp_path / "empty"), _settings(), LIBRARY)


def test_a_plate_reports_each_decoded_well_and_names_a_well_without_caches(tiles, tmp_path):
    db = str(tmp_path / "measurements.db")
    report = AG.run_auto_genotype_plate(db, "plate1", ["A01"], _settings(ops_auto_reps=10),
                                        LIBRARY, log=lambda line: None)
    assert list(report) == ["A01"] and report["A01"]["settings"] == ["Q", "T", "M"]
    assert report["A01"]["status"] and os.path.exists(report["A01"]["files"]["choice"])
    assert "results" in report["A01"]["files"]["choice"]
    with pytest.raises(ValueError, match="field caches of well B02"):
        AG.run_auto_genotype_plate(db, "plate1", ["B02"], _settings(), LIBRARY)
