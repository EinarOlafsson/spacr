"""OPS end-to-end tests on the published well A1 test data.

The data is ``einarolafsson/spacr-example-ops-e2e`` at the pinned revision
(:data:`spacr.example_archives.OPS_E2E_REVISION`): a 2 x 2 block of
sequencing tiles of Funk et al. 2022 plate A well A1, all eleven cycles, and
three phenotype fields, with the settings files and spaCR's reference outputs
(``reference/PROVENANCE.json``). Two tiers of the same sites:

* core (about 194 MB, raw pixels inside a region of interest only): reader
  and layout, stitch and phenotype tests ONLY;
* full (1.25 GB, unmodified frames): decode tests, opt-in with
  ``SPACR_OPS_E2E_FULL=1``.

What runs by default once the network is reachable (or the tier is cached):
the reader, layout and stitch checks and the seeded phenotype placement and
merge on the reference cells (revision 2's ``reference/phenotype`` and
``reference/merge``), in seconds. Segmentation takes 40 to 60
minutes per tier on a CPU, so the objects check and the phenotype
segmentation and measurement check run only with ``SPACR_OPS_E2E_SEGMENT=1``. The decode check uses the reference nuclei as
its fixed input, so a segmentation difference cannot move it. Everything is
``network``-marked, which every hosted CI selection excludes.

Tolerances are the design card's (2026-11-13, section 3): integers and
categories exact, placements within 1e-6 px, the composite window's md5 or
max |difference| <= 1e-3, call quality and fraction within 1e-6 relative.
Gate (c), restated by the maintainer: >= 99 % same guide where both called,
for nuclei more than 100 px from the subset edge, on the full tier.

Two eras of settings (L6, items 966 to 979 changed OPS defaults). The three
opt-in tests run twice. ``pre_l6`` replays the settings schema before L6
(:data:`PRE_L6_SCHEMA`, through ``spacr.settings._fold_older_defaults``) and
is held to the shipped references, which were made under those defaults; it
proves that a settings file written before L6 still gives what it gave. ``l6``
runs today's defaults against ``tests/data/ops_e2e_l6/`` (a spaCR store since
item 1111), built by
``tools/build_ops_e2e_reference.py --l6`` and explained in its
``PROVENANCE_l6.json``. Each difference between the two is the effect of
named items: the SBS nuclei move from 5025 to 5028 under item 975 (the
cpsam_v2 weights; the nucleus diameter of item 973 was taken back at schema
980); the calls fall from 15125 to
12507 objects under item 966 (``ops_min_top_share`` 0.9); the phenotype cells
move from 485 to 490 under items 974, 975 and 976 (flat-field segmentation,
the cpsam_v2 weights, the best-parent spanning merge).

The shipped file was written at schema 931 and spells out every key. For
``l6`` the keys of its decode preset (``rule_a_s2``) are dropped, so that run
decodes with today's values, such as 4 decoys (the file says 0, the plain
default of its day). The decode test pins four settings, named there. A rebuild of the calls
reference writes what moved, setting by setting, to ``CALLS_CHANGE.json``.
The calls reference went from 12256 to 12280 nuclei with per-plane cycle
registration (schema 1168): 419 gained, 395 lost, 5 with another guide. They
went to 12362 with the read border of the filled pixels (schema 1271): 123
gained, 41 lost, none with another guide. Without the decoys near the guide
scaffold (schema 1267) they are 12369: 7 gained, none lost.

Two stitches (item 1214, commit 81134782e4, schema 1172). The shipped
placements come from the whole-pixel stitch, and ``ops_stitch_subpixel`` False
must still give them, the composite window and the phenotype positions
(``whole_pixel`` below). Today's default measures each seam on its overlap and
is held to the ``placement`` part of ``tests/data/ops_e2e_l6/``
(``overlap`` below); old and new values are in ``PLACEMENT_1214.json``. Tiles
move by up to 1.00 px in y and 1.40 px in x, every phenotype field by the mean
tile move (0.457, 0.698 px), and the composite window is drawn at the new
positions. The merged cells do not change. ``refined_shift_px``, the distance
from the placed to the refined field centre, changes only through the placed
centre: the refined one aligns to the reference nuclei, a fixed input.

The new positions are the better ones by two measures outside the stitch, on
the cycle 1 nuclear planes of the full tier. Residual along each seam, whole-
pixel then overlap placement, in px (2026-12-13):

=========  =================================  ===============================
seam       nucleus centroids segmented in     scikit-image cross-correlation
           each tile, paired, median          of the resampled overlap
=========  =================================  ===============================
322-331    -1.44, -0.30 (264, 303 pairs)      -1.47, -0.11
321-332    -0.85, +0.16 (218, 261 pairs)      -1.21, -0.03
322-321    -0.81, +0.08 (304, 325 pairs)      -1.03, -0.08
331-332    -0.87, -0.12 (333, 352 pairs)      -0.84, -0.06
=========  =================================  ===============================
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.network, pytest.mark.integration,
            pytest.mark.usefixtures("replay_old_settings")]

WELL = "A1"
PLATE = "20200202_6W-LaC024A"
SBS_SITES = {321, 322, 331, 332}
PH_SITES = {1255, 1264, 1280}
TILE = 1480
PRE_L6_SCHEMA = 965
L6_REFERENCE = Path(__file__).resolve().parent / "data" / "ops_e2e_l6"
ERAS = pytest.mark.parametrize("era", [PRE_L6_SCHEMA, None],
                               ids=["pre_l6", "l6"])
#: The stitch setting of a run: False for the shipped references, None for
#: today's default and the ``placement`` part of the L6 store.
STITCHES = pytest.mark.parametrize("subpixel", [False, None],
                                   ids=["whole_pixel", "overlap"])
PATH_KEYS = ("genotype_source", "phenotype_source", "ops_library",
             "ops_flatfield_maps")


def _settings(root: Path, dst: Path, name: str = "ops_testdata_settings.csv",
              era=None, subpixel=None):
    """The tier's shipped settings file, with its paths made absolute.

    :param root: the tier root.
    :param dst: the run folder (``dst_root``).
    :param name: the settings file in ``settings/``.
    :param era: a settings schema version to replay (:data:`PRE_L6_SCHEMA`):
        the keys the file does not set take the defaults they had then,
        through ``spacr.settings._fold_older_defaults``; None for today's: the
        file is stamped as current and the keys of its decode preset, which a
        931 file spells out with the values of its day, are dropped.
    :param subpixel: ``ops_stitch_subpixel``; None leaves the default.
    :returns: the settings mapping.
    """
    from spacr.cli import load_settings_file

    from spacr.ops_decode import RULE_A_S2
    from spacr.ops_settings import OPS_DEFAULTS
    from spacr.settings import (SETTINGS_SCHEMA_VERSION, SETTINGS_VERSION_KEY,
                                _fold_older_defaults)

    settings = dict(load_settings_file(str(root / "settings" / name)))
    if era is None:
        for key in RULE_A_S2:
            settings.pop(key, None)
        settings[SETTINGS_VERSION_KEY] = SETTINGS_SCHEMA_VERSION
    else:
        settings[SETTINGS_VERSION_KEY] = era
        _fold_older_defaults(settings, era, known=set(OPS_DEFAULTS))
        settings["ops_replay_cellpose_weights"] = "cpsam_v1"
    for key in PATH_KEYS:
        settings[key] = str(root / settings[key])
    settings["dst_root"] = str(dst)
    settings["ops_reuse_unprovenanced_objects"] = True
    if subpixel is not None:
        settings["ops_stitch_subpixel"] = subpixel
    return settings


def _table(db: Path, name: str) -> pd.DataFrame:
    """One well's rows of an OPS table, through the store's reader (item 0an).

    The store gives each phenotype-cell row (``ops_merge``) the Measure-style
    integer ``object_key`` of its row, column, field and label; it is checked
    here against :func:`spacr.ops_run_infra.integer_cell_key` and dropped, as
    the references predate it.
    """
    from spacr.ops_run_infra import integer_cell_key
    from spacr.ops_store import _read_rows

    frame = _read_rows(str(db), name, PLATE, [WELL])
    if "object_key" in frame.columns:
        expected = integer_cell_key(1, 1, frame["site"].to_numpy(),
                                    frame["label"].to_numpy())
        assert frame["object_key"].tolist() == expected.tolist(), name
        frame = frame.drop(columns=["object_key"])
    return frame


def _run(settings, phases):
    """Run spaCR's OPS pipeline on well A1."""
    from spacr.ops_engine import run_ops

    return run_ops(settings, wells=[WELL], phases=tuple(phases))


def _pinned_environment(root: Path) -> bool:
    """Whether torch and cellpose are the versions the references used."""
    lock = json.loads((root / "reference" / "PROVENANCE.json").read_text())[
        "environment_lock"]
    try:
        torch = metadata.version("torch").split("+")[0]
        cellpose = metadata.version("cellpose")
    except metadata.PackageNotFoundError:
        return False
    return torch == lock["torch"] and cellpose == lock["cellpose"]


def _reference_frame(root: Path, era, table: str, shipped: str) -> pd.DataFrame:
    """The reference of one table for an era of settings.

    :param root: the tier root.
    :param era: :data:`PRE_L6_SCHEMA` or None.
    :param table: the table in the spaCR store ``tests/data/ops_e2e_l6/``
        (item 1111: ``ops_objects``, ``ops_barcodes``, ``ops_phenotype_cells``).
    :param shipped: the file in the tier's ``reference/``.
    :returns: the shipped reference for the pre-L6 era, else the L6 one, read
        through the store with every file's sha256 checked (a git checkout
        changes mtimes, never bytes). The store puts ``plate`` and ``well``
        last; every comparison here goes by column name.
    """
    if era is not None:
        return pd.read_parquet(root / "reference" / shipped)
    from spacr import store

    with store.open(str(L6_REFERENCE), verify="full") as opened:
        return opened.query(table=table)


def _placement_frame(root: Path, whole_pixel: bool, table: str,
                     shipped: str) -> pd.DataFrame:
    """A position reference: shipped for the whole-pixel stitch, else the L6 store's."""
    return _reference_frame(root, PRE_L6_SCHEMA if whole_pixel else None, table,
                            shipped)


def _assert_geometry(found: pd.DataFrame, root: Path, whole_pixel: bool) -> None:
    """The stitch placements equal the reference's within 1e-6 px.

    :param whole_pixel: whether the run had ``ops_stitch_subpixel`` False.
    """
    ref = _placement_frame(root, whole_pixel, "ops_geometry",
                           "stitch/ops_geometry.parquet")
    keys = ["cycle", "site"]
    found = found.sort_values(keys).reset_index(drop=True)
    ref = ref.sort_values(keys).reset_index(drop=True)
    assert found[keys + ["tile_height", "tile_width"]].astype(int).equals(
        ref[keys + ["tile_height", "tile_width"]].astype(int))
    for column in ("y", "x", "origin_y", "origin_x"):
        np.testing.assert_allclose(found[column], ref[column], rtol=0, atol=1e-6)


def test_the_reader_finds_every_site_and_the_round_well_layouts(ops_e2e_core):
    """Reader and layout: 4 tiles x 11 cycles, 3 fields, 333 / 1281 layouts."""
    from spacr.ops_engine import _UNCYCLED_CYCLE, _index_tiles, _plane_sources
    from spacr.ops_layout import round_well_layout

    root = ops_e2e_core
    sbs = _index_tiles(str(root / PLATE / "sequencing"), "cycled")[WELL]
    assert sorted(sbs) == list(range(1, 12))
    for cycle, sites in sbs.items():
        assert set(sites) == SBS_SITES, cycle
        expected = {"CY3", "A594", "CY5", "CY7"} | ({"DAPI"} if cycle == 1 else set())
        for site, files in sites.items():
            assert set(_plane_sources(files)) == expected, (cycle, site)
    ph = _index_tiles(str(root / PLATE / "phenotype"), "uncycled")[WELL]
    assert set(ph[_UNCYCLED_CYCLE]) == PH_SITES
    assert round_well_layout(max(SBS_SITES) + 1).site_count == 333
    assert round_well_layout(max(PH_SITES) + 1).site_count == 1281


def _composite_blocks(image: np.ndarray, size: int = 20) -> np.ndarray:
    """Means of ``size`` x ``size`` px blocks, in row-major order."""
    rows, cols = image.shape[0] // size, image.shape[1] // size
    return np.asarray(image, float)[:rows * size, :cols * size].reshape(
        rows, size, cols, size).mean(axis=(1, 3)).ravel()


@STITCHES
@pytest.mark.parametrize("settings_file", ["ops_testdata_settings.csv",
                                           "ops_testdata_settings_similarity.csv"])
def test_the_stitch_matches_the_reference(ops_e2e_core, tmp_path, settings_file,
                                          subpixel):
    """Stitch: placements, edges and the feathered composite window."""
    import tifffile

    from spacr.ops_compose import Window, compose_window
    from spacr.ops_engine import _NUCLEAR, _index_tiles, _plane_sources, _read_plane

    root = ops_e2e_core
    result = _run(_settings(root, tmp_path, settings_file, subpixel=subpixel),
                  ["stitch"])
    report = result["wells"][WELL]["stitch"]
    assert (report["placed"], report["edges_proposed"],
            report["edges_accepted"]) == (4, 4, 4)
    assert report["unreadable"] == []
    geometry = _table(Path(result["db"]), "ops_geometry")
    _assert_geometry(geometry, root, whole_pixel=subpixel is False)

    meta = json.loads((root / "reference" / "stitch" /
                       "composite_window.json").read_text())
    index = _index_tiles(str(root / PLATE / "sequencing"), "cycled")[WELL][1]
    sources = {s: _plane_sources(f).get(_NUCLEAR) for s, f in index.items()}
    placements = {int(r.site): (float(r.y), float(r.x))
                  for r in geometry.itertuples()}
    image, _ = compose_window(Window(**meta["window"]), placements,
                              lambda s: _read_plane(sources[s]),
                              tile_shape=(TILE, TILE), blend=meta["blend"])
    image = np.ascontiguousarray(image.astype(np.float32))
    digest = hashlib.md5(image.tobytes()).hexdigest()
    if subpixel is None:
        record = json.loads((L6_REFERENCE / "PLACEMENT_1214.json").read_text())[
            "composite_window"]
        assert record["window"] == meta["window"]
        assert digest != meta["pixel_md5_float32"]
        if digest != record["pixel_md5_float32"]:
            blocks = _placement_frame(root, False, "composite_blocks", "").sort_values(
                ["block_row", "block_col"])
            np.testing.assert_allclose(_composite_blocks(image), blocks["mean"],
                                       rtol=0, atol=1e-3)
    elif digest != meta["pixel_md5_float32"]:
        ref = tifffile.imread(root / "reference" / "stitch" / "composite_window.tif")
        assert float(np.max(np.abs(image - ref))) <= 1e-3


@ERAS
@pytest.mark.slow
@pytest.mark.heavy
def test_the_objects_match_the_reference(ops_e2e_core, tmp_path, era):
    """Stitch then objects: the SBS nuclei equal the reference's.

    About 40 minutes of Cellpose on a CPU, so it runs only with
    ``SPACR_OPS_E2E_SEGMENT=1``. On the pinned torch and cellpose (the
    references' lock) every row must match; on another build the count must
    agree within 0.5 % (the card's open question 7, exact on the lock).
    """
    if os.environ.get("SPACR_OPS_E2E_SEGMENT") != "1":
        pytest.skip("set SPACR_OPS_E2E_SEGMENT=1 to segment (about 40 min on CPU)")
    root = ops_e2e_core
    settings = _settings(root, tmp_path, era=era)
    settings["ops_gpu"] = False
    result = _run(settings, ["stitch", "objects"])
    found = _table(Path(result["db"]), "ops_objects").sort_values(
        "object_id").reset_index(drop=True)
    ref = _reference_frame(root, era, "ops_objects", "objects/ops_objects.parquet"
                           ).sort_values("object_id").reset_index(drop=True)
    if not _pinned_environment(root):
        assert abs(len(found) - len(ref)) <= 0.005 * len(ref)
        return
    assert len(found) == len(ref)
    for column in ref.columns:
        if column in ("plate", "well"):
            continue
        if pd.api.types.is_float_dtype(ref[column]):
            np.testing.assert_allclose(found[column], ref[column], rtol=0,
                                       atol=1e-6, err_msg=column)
        else:
            assert found[column].tolist() == ref[column].tolist(), column


def _assert_frames_equal(found: pd.DataFrame, ref: pd.DataFrame, *,
                         rtol: float, atol: float, what: str) -> None:
    """Two tables equal: the same columns and rows, floats within tolerance.

    Rows are put in the order of every non-float column, so a table written
    in another row order still compares.
    """
    assert sorted(found.columns) == sorted(ref.columns), what
    keys = [c for c in ref.columns
            if not pd.api.types.is_float_dtype(ref[c])]
    found = found[ref.columns].sort_values(keys).reset_index(drop=True)
    ref = ref.sort_values(keys).reset_index(drop=True)
    assert len(found) == len(ref), what
    for column in ref.columns:
        if pd.api.types.is_float_dtype(ref[column]):
            np.testing.assert_allclose(found[column].astype(float), ref[column],
                                       rtol=rtol, atol=atol, equal_nan=True,
                                       err_msg=f"{what}: {column}")
        else:
            # A column with no value at all came back from SQLite as None
            # objects and comes back from the store as NaN (item 0an); both
            # are missing values, compared as such.
            def present(values):
                return [None if pd.isna(v) else v for v in values]

            assert present(found[column]) == present(ref[column]), (what, column)


def _seeded_run(root: Path, dst: Path, settings_file: str, era=None, subpixel=None):
    """Stitch, the reference nuclei and calls, then the seeded phenotype phase.

    :returns: ``(settings, database path)``.
    """
    from spacr.ops_engine import _replace_well_rows

    settings = _settings(root, dst, settings_file, era, subpixel)
    settings["n_workers"] = 1
    settings["ops_gpu"] = False
    settings["ops_ph_placement_seed"] = str(
        root / "reference" / "inputs" / "ops_ph_placement_seed.json")
    db = Path(_run(settings, ["stitch"])["db"])
    for table, path in (("ops_objects", "objects/ops_objects.parquet"),
                        ("ops_barcodes", "genotype/ops_barcodes.parquet")):
        _replace_well_rows(str(db), table, pd.read_parquet(
            root / "reference" / path), PLATE, WELL)
    report = _run(settings, ["phenotype"])["wells"][WELL]["phenotype"]
    assert report["placement"] == "seeded"
    return settings, db


def test_the_two_position_references_differ_as_recorded(ops_e2e_core):
    """Shipped against item 1214's positions: only the recorded values moved."""
    root = ops_e2e_core
    record = json.loads((L6_REFERENCE / "PLACEMENT_1214.json").read_text())
    old, new = (_placement_frame(root, whole, "ops_geometry",
                                 "stitch/ops_geometry.parquet").set_index("site")
                for whole in (True, False))
    assert {str(site) for site in old.index} == set(record["ops_geometry"])
    for site, values in record["ops_geometry"].items():
        for frame, key in ((old, "old"), (new, "new")):
            np.testing.assert_allclose(
                frame.loc[int(site), ["y", "x"]].astype(float), values[key],
                rtol=0, atol=1e-6)
    move = (new[["y", "x"]] - old[["y", "x"]]).astype(float)
    np.testing.assert_allclose(move.abs().max(), [0.999187, 1.400793], atol=1e-5)

    for model in ("tile_affine", "similarity"):
        before, after = (_placement_frame(
            root, whole, f"ops_phenotype_{model}",
            f"merge/{model}/ops_phenotype.parquet").set_index("site").sort_index()
            for whole in (True, False))
        moved = {"centre_y": move.y.mean(), "centre_x": move.x.mean(),
                 "offset_y": move.y.mean(), "offset_x": move.x.mean()}
        assert set(record[f"ops_phenotype_{model}"]) == {*moved, "refined_shift_px"}
        for column, expected in moved.items():
            np.testing.assert_allclose(after[column] - before[column], expected,
                                       rtol=0, atol=1e-6, err_msg=column)
        same = [c for c in before.columns if c not in {*moved, "refined_shift_px"}]
        _assert_frames_equal(after[same].reset_index(), before[same].reset_index(),
                             rtol=1e-6, atol=1e-6, what=model)
        shifts = record[f"refined_shift_px_{model}"]
        for frame, key in ((before, "old"), (after, "new")):
            stored = frame["refined_shift_px"].dropna()
            assert {str(site) for site in stored.index} == set(shifts)
            for site, value in stored.items():
                assert value == pytest.approx(shifts[str(site)][key], abs=1e-6)


@STITCHES
@pytest.mark.parametrize("model, settings_file", [
    ("tile_affine", "ops_testdata_settings.csv"),
    ("similarity", "ops_testdata_settings_similarity.csv")])
def test_the_seeded_phenotype_and_merge_match_the_reference(ops_e2e_core, tmp_path,
                                                            model, settings_file,
                                                            subpixel):
    """Seeded phenotype placement, then merge, against the references.

    The merge is held to the shipped one under both stitches; the field
    positions to the reference of the stitch that ran.

    The phenotype cells are the reference cells (``reference/phenotype``), so
    this runs in seconds; segmenting and measuring them is the opt-in test
    below. The calls joined are the core tier's, which are not a decode
    reference, so only the merge is compared here, never the calls.
    """
    import shutil

    root = ops_e2e_core
    ref = root / "reference" / "merge" / model
    settings, db = _seeded_run(root, tmp_path, settings_file, subpixel=subpixel)
    shutil.copy(root / "reference" / "phenotype" / "ops_phenotype_cells_A1.parquet",
                tmp_path / "ops_phenotype_cells_A1.parquet")
    report = _run(settings, ["merge"])["wells"][WELL]["merge"]
    expected = json.loads((ref / "merge_report.json").read_text())
    for key in ("cells", "merged", "duplicates_dropped", "fields", "fields_refined"):
        assert report[key] == expected[key], key
    _assert_frames_equal(_table(db, "ops_merge"),
                         pd.read_parquet(ref / "ops_merge.parquet"),
                         rtol=1e-6, atol=1e-6, what="ops_merge")
    _assert_frames_equal(_table(db, "ops_phenotype"),
                         _placement_frame(root, subpixel is False,
                                          f"ops_phenotype_{model}",
                                          f"merge/{model}/ops_phenotype.parquet"),
                         rtol=1e-6, atol=1e-6, what="ops_phenotype")


@ERAS
@pytest.mark.slow
@pytest.mark.heavy
def test_the_phenotype_segmentation_and_measurement_match_the_reference(
        ops_e2e_core, tmp_path, era):
    """Seeded phenotype, flat field, segmentation and measurement of the cells.

    About an hour of Cellpose on a CPU, so it runs only with
    ``SPACR_OPS_E2E_SEGMENT=1``. On the references' torch and cellpose lock
    the cell table must match (rtol 1e-5, atol 1e-6, the card's CPU
    phenotype tolerance); on another build the cell count within 0.5 %.

    The reference is revision 3 (``reference/PROVENANCE_rev3_addendum.json``,
    built by ``tools/build_ops_e2e_reference.py``): 490 cells became 485 on
    the pinned torch and cellpose (484 on the WS build, torch 2.10 and
    cellpose 4.0.9) on 2026-11-23, because OPS adopted Measure's
    nucleus-cell ownership rule (a nucleus split under 90 % between two
    cells merges them), the maintainer's decision. The 480 cells the rule
    leaves alone kept their values (largest difference 1e-13). The 0.5 %
    tolerance is unchanged and is for future drift only.
    """
    if os.environ.get("SPACR_OPS_E2E_SEGMENT") != "1":
        pytest.skip("set SPACR_OPS_E2E_SEGMENT=1 to segment (about 1 h on CPU)")
    root = ops_e2e_core
    settings, _ = _seeded_run(root, tmp_path, "ops_testdata_settings.csv", era)
    _run(settings, ["ph_flatfield", "ph_segment", "ph_measure"])
    found = pd.read_parquet(tmp_path / "ops_phenotype_cells_A1.parquet")
    ref = _reference_frame(root, era, "ops_phenotype_cells",
                           "phenotype/ops_phenotype_cells_A1.parquet")
    if not _pinned_environment(root):
        assert abs(len(found) - len(ref)) <= 0.005 * len(ref)
        return
    _assert_frames_equal(found, ref, rtol=1e-5, atol=1e-6, what="cells")


def _gate_c(found: pd.DataFrame, root: Path):
    """Gate (c): same guide where both called, beyond 100 px of the edge.

    The production calls are rebuilt from the reference: a nucleus listed in
    ``provenance_call_differences.parquet`` takes its ``prod_guide``, every
    other nucleus the reference call (they agreed). Nuclei production did not
    match within 3 px are therefore counted as agreeing with the reference;
    the build measured 0.9901 on 13,705 nuclei, this rebuild 0.9901 on 13,297.

    :param found: this run's ``ops_barcodes`` rows.
    :param root: the full tier root.
    :returns: ``(fraction, nuclei both called)``.
    """
    ref_dir = root / "reference"
    objects = pd.read_parquet(ref_dir / "objects" / "ops_objects.parquet")
    reference = pd.read_parquet(ref_dir / "genotype" / "ops_barcodes.parquet")
    differences = pd.read_parquet(ref_dir / "provenance_call_differences.parquet")
    geometry = pd.read_parquet(ref_dir / "stitch" / "ops_geometry.parquet")
    production = objects[["object_id"]].merge(
        reference[["object_id", "mapped_guide"]], on="object_id", how="left")
    listed = differences.set_index("object_id")["prod_guide"]
    differs = production.object_id.isin(listed.index)
    production.loc[differs, "mapped_guide"] = production.loc[
        differs, "object_id"].map(listed).to_numpy()
    frame = objects.merge(
        found[["object_id", "mapped_guide"]], on="object_id", how="left").merge(
        production.rename(columns={"mapped_guide": "prod_guide"}), on="object_id")
    top, left = geometry.y.min(), geometry.x.min()
    bottom, right = geometry.y.max() + TILE, geometry.x.max() + TILE
    y, x = frame.centroid_y, frame.centroid_x
    edge = np.minimum.reduce([y - top, bottom - y, x - left, right - x])
    inner = frame[edge > 100]
    both = inner.mapped_guide.notna() & inner.prod_guide.notna()
    same = (inner.mapped_guide == inner.prod_guide)[both]
    return float(same.mean()), int(both.sum())


@ERAS
@pytest.mark.slow
def test_the_full_tier_decode_meets_gate_c(ops_e2e_full, tmp_path, era):
    """Full tier: stitch, the reference nuclei, decode; gate (c) and identity.

    Opt-in (``SPACR_OPS_E2E_FULL=1``): 1.25 GB and about two minutes of
    decode. The nuclei are the reference ``ops_objects`` written into the
    run's database, so segmentation is not re-run here.

    Pipeline parity (maintainer decision, 2026-11-22): this run pins
    ``ops_read_neighbour_discount = 1.0``, the undiscounted read weighting
    the shipped reference and the production calls were made with. Item
    1013 made 0.25 the default (the item 988 acceptance passed all six
    criteria at b = 0.25), which moves gate (c) to 0.9884 against this
    undiscounted reference. The default is then checked against the same
    production calls with its own floor: the neighbour-bleed discount
    (b = 0.25, maintainer decision 2026-11-22, 988 acceptance) moves ~1.2 %
    of calls away from the undiscounted production calls; measured 0.9884
    on 13,310 cells, so the default must agree >= 0.985.

    The parity run also pins ``ops_pixel_read_gate = False``: the reference
    calls predate the schema-964 read gate (L5 decode audit), which drops
    pixel-fallback calls the reads contradict, so the ungated rule is the one
    that reproduces them object for object. The default run keeps the gate.

    Both runs pin ``ops_stitch_subpixel = False`` (item 1214): the reference
    nuclei are a fixed input found on the whole-pixel stitch, so the tiles
    have to stay where they were. With the new placements under unmoved
    nuclei the reads are up to 1.4 px from their nuclei, and gate (c) falls
    from 0.9928 to 0.9894 through the fixture alone. A spaCR run finds its
    nuclei on the stitch it decodes with.

    Both ``l6`` runs pin ``ops_footprint = 10.0``, the reach the production
    calls were made with. Item 966 made it 3 px. With 3 px, gate (c) is 0.9753
    with the parity pins and 0.9755 without them, below both floors; with 10 px
    it is 0.9928 and 0.9929 (2026-12-13). ``pre_l6`` has 10 from its version.
    """
    from spacr.ops_engine import _replace_well_rows

    root = ops_e2e_full
    settings = _settings(root, tmp_path, era=era, subpixel=False)
    settings["n_workers"] = 1
    settings["ops_read_neighbour_discount"] = 1.0
    settings["ops_pixel_read_gate"] = False
    settings["ops_footprint"] = 10.0
    result = _run(settings, ["stitch"])
    db = Path(result["db"])
    _assert_geometry(_table(db, "ops_geometry"), root, whole_pixel=True)
    objects = pd.read_parquet(root / "reference" / "objects" / "ops_objects.parquet")
    _replace_well_rows(str(db), "ops_objects", objects, PLATE, WELL)
    report = _run(settings, ["decode"])["wells"][WELL]["decode"]
    assert report["fields_decoded"] == 4 and report["channels_refused"] == 0
    found = _table(db, "ops_barcodes")

    fraction, both = _gate_c(found, root)
    assert both > 10_000
    assert fraction >= 0.99, f"gate (c): {fraction:.4f} same guide on {both}"

    ref = _reference_frame(root, era, "ops_barcodes", "genotype/ops_barcodes.parquet")
    found = found.sort_values("object_id").reset_index(drop=True)
    ref = ref.sort_values("object_id").reset_index(drop=True)
    assert found.object_id.tolist() == ref.object_id.tolist()
    for column in ("barcode", "mapped_guide", "n_reads", "n_agreeing", "n_cycles"):
        assert found[column].tolist() == ref[column].tolist(), column
    for column in ("quality", "fraction"):
        np.testing.assert_allclose(found[column], ref[column], rtol=1e-6,
                                   err_msg=column)

    if era is not None:
        return
    default = _settings(root, tmp_path / "default_discount", subpixel=False)
    default["n_workers"] = 1
    default["ops_footprint"] = 10.0
    assert "ops_read_neighbour_discount" not in default or \
        default["ops_read_neighbour_discount"] != 1.0
    default_db = Path(_run(default, ["stitch"])["db"])
    _replace_well_rows(str(default_db), "ops_objects", objects, PLATE, WELL)
    default_report = _run(default, ["decode"])["wells"][WELL]["decode"]
    assert default_report["fields_decoded"] == 4
    default_fraction, default_both = _gate_c(_table(default_db, "ops_barcodes"), root)
    assert default_both > 10_000
    assert default_fraction >= 0.985, (
        f"gate (c), default discount: {default_fraction:.4f} same guide on {default_both}")


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
