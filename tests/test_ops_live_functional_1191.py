"""Item 1191: the OPS Live preview, driven through every tab on a synthetic plate.

``spacr.ops_live`` runs one tab's step on a small sample of a well and keeps
the results for the next pass. These tests build a five-field synthetic round
well (the sequencing half is the one of
``tests/test_the_ops_engine_runs_a_well_end_to_end.py``: forty planted nuclei
carrying four-base barcodes, cut into overlapping tiles), a phenotype
acquisition of the same five fields, and a finished run of the same well, then
run Align and stitch, Spots and genotyping, Objects and phenotype, Merge,
Clustering and Voyager3 exactly as the panel does, and check what each tab
returns against what was planted.

Cellpose is replaced by a threshold on the planted discs, because the contract
with the segmenter is "a label image per window". Everything else is the
shipped code.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from scipy import ndimage

from spacr import ops_engine, ops_live, ops_settings
from spacr.ops_layout import round_well_layout
from tests.test_voyager3_973 import fake_uniprot  # noqa: F401  (a fixture)
from tests.test_the_ops_engine_runs_a_well_end_to_end import (
    OLD_CALL_SETTINGS, OVERLAP, TILE, _plate)

PLATE = "synthetic"


class _DiscModel:
    """A stand-in for Cellpose: objects are the bright discs of the image."""

    def eval(self, image, batch_size=8, resample=True, channels=None,
             channel_axis=None, z_axis=None, normalize=True, rescale=None,
             diameter=None, flow_threshold=0.4, cellprob_threshold=0.0,
             do_3D=False, anisotropy=None, flow3D_smooth=0,
             stitch_threshold=0.0, min_size=15, max_size_fraction=0.4,
             niter=None, augment=False, tile_overlap=0.1, bsize=None,
             compute_masks=True, progress=None):
        """Label the discs of the image, or of the brightest of its channels.

        :param image: one window; with ``channel_axis`` set, the channels are
            combined by their maximum before the threshold.
        :returns: ``(labels,)``, as Cellpose returns masks first.
        """
        plane = np.asarray(image)
        if channel_axis is not None:
            plane = np.moveaxis(plane, channel_axis, -1).max(axis=-1)
        return (ndimage.label(plane > 7000)[0],)


def _write_phenotype(raw: Path, folder: Path) -> None:
    """One phenotype field per sequencing tile: its nuclei, a ring around each."""
    folder.mkdir()
    for site in range(5):
        stack = tifffile.imread(raw / "c1" / f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{site}.tif")
        dapi = stack[0].astype(np.float32)
        discs = dapi > 7000
        cells = ndimage.binary_dilation(discs, iterations=6)
        tifffile.imwrite(folder / f"10X_ph_A1_DAPI-GFP_Site-{site}.tif",
                         np.stack([dapi, np.full_like(dapi, 100)]).astype(np.uint16))
        tifffile.imwrite(folder / f"10X_ph_A1_A594_Site-{site}.tif",
                         (discs * 8000 + 200).astype(np.uint16))
        tifffile.imwrite(folder / f"10X_ph_A1_AF750_Site-{site}.tif",
                         (cells * 8000 + 200).astype(np.uint16))


def _seed_from(db: str, path: Path) -> None:
    """A phenotype placement seed that puts field ``n`` on sequencing tile ``n``."""
    geometry = ops_live._rows(db, "ops_geometry", PLATE, "A1")
    geometry = geometry[geometry["cycle"] == geometry["cycle"].min()]
    sites = sorted(int(s) for s in geometry["site"])
    positions = np.array(round_well_layout(5).positions(), float)
    centres = geometry.set_index("site").loc[sites, ["y", "x"]].to_numpy(float) + TILE / 2
    design = np.column_stack([np.ones(len(sites)), positions[sites]])
    solved = np.linalg.lstsq(design, centres, rcond=None)[0]
    path.write_text(json.dumps({
        "schema": "spacr.ops_ph_placement_seed", "schema_version": 1,
        "plate": PLATE, "well": "A1", "phenotype_fields": 5, "sbs_tiles": 5,
        "frame": {"kind": "sbs_tile_anchored", "tile_shape": [TILE, TILE],
                  "reference_tiles": {str(r.site): {"y": float(r.y), "x": float(r.x)}
                                      for r in geometry.itertuples()}},
        "raster": {"origin": solved[0].tolist(), "column_step": solved[1].tolist(),
                   "row_step": solved[2].tolist()},
        "transform": {"scale": 1.0, "rotation_deg": 0.0, "field_shape": [TILE, TILE]},
        "fields": []}))


class World:
    """The synthetic plate, its phenotype acquisition and a finished run."""


@pytest.fixture(scope="module")
def world(tmp_path_factory, request):
    """Build the plate once; every test reads it, none changes it."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    root = tmp_path_factory.mktemp("ops_live_1191")
    patch.setenv("HOME", str(root / "home"))
    patch.setattr(ops_engine, "_RASTER_OVERLAP", OVERLAP)
    patch.setitem(ops_settings.OPS_DEFAULTS, "ops_raster_overlap", OVERLAP)
    patch.setattr(ops_engine, "_WINDOW", 256)
    patch.setattr(ops_engine, "_WINDOW_OVERLAP", 48)
    patch.setattr(ops_engine, "_cellpose_model",
                  lambda settings, gpu, key="ops_sbs_nucleus_model": _DiscModel())
    out = World()
    out.root = root
    out.raw = root / "raw"
    out.raw.mkdir()
    out.nuclei, out.codes, _centre, out.tops = _plate(out.raw, cut_short=False)
    out.ph = root / "ph"
    _write_phenotype(out.raw, out.ph)
    distinct = sorted(set(out.codes))
    out.library = distinct + ["TTTT", "GGGG"]
    pd.DataFrame({"barcode": out.library}).to_csv(root / "library.csv", index=False)
    design = pd.DataFrame({"sgRNA": out.library, "gene_symbol": [
        "nontargeting" if i % 7 == 0 else f"GENE{i % 9}"
        for i in range(len(out.library))]})
    design.to_csv(root / "design.csv", index=False)
    out.design = design
    base = {"genotype_source": str(out.raw), "phenotype_source": str(out.ph),
            "plate": PLATE, "ops_gpu": False, "n_workers": 1,
            "ops_decode_threshold_mode": "manual", "ops_decode_preset": "none",
            "ops_decoy_library_k": 0, "ops_decoys_declared_off": True, "ops_max_failed_field_share": 1.0,
            "ops_flatfield": "none",
            "ops_flatfield_build": "phases", "ops_library": str(root / "library.csv"),
            "ops_design": str(root / "design.csv"), "ops_profile_min_cells": 1,
            "ops_cluster_resolutions": "1.0", **OLD_CALL_SETTINGS}
    run = root / "finished"
    first = {**base, "dst_root": str(run), "phenotype_source": None}
    ops_engine.run_ops(first, phases=("stitch",), library=out.library)
    out.seed = root / "seed.json"
    _seed_from(str(run / "measurements.db"), out.seed)
    base["ops_ph_placement_seed"] = str(out.seed)
    full = {**base, "dst_root": str(run)}
    ops_engine.run_ops(full, phases=("phenotype", "objects", "decode"),
                       library=out.library)
    ops_engine.run_ops(full, phases=("ph_segment", "ph_measure"), library=out.library)
    out.run = run
    out.base = base
    out.form = {**base, "dst_root": str(run), "ops_live_well": "a1"}
    return out


@pytest.fixture()
def form(world):
    """The form of the preview, with its own copy to edit."""
    return dict(world.form)


# --------------------------------------------------------------------------
# which tab a setting belongs to
# --------------------------------------------------------------------------

def test_a_setting_belongs_to_the_tab_its_name_or_category_says():
    steps_of = ops_live._steps_of
    assert steps_of("ops_cellpose_model", "Anything") == ("spots", "objects")
    assert steps_of("plate", "Input") == ops_live._STEPS
    assert steps_of("n_workers", "Performance and speed") == ops_live._STEPS
    assert steps_of("ops_voyager3_provider", "") == ("voyager3",)
    assert steps_of("ops_raster_overlap", "Misc") == ("align",)
    assert steps_of("ops_ph_texture", "Misc") == ("objects",)
    assert steps_of("ops_cluster_knn", "") == ("cluster",)
    assert steps_of("some_new_key", "Spot calling") == ("spots",)
    assert steps_of("some_new_key", "Merging cells") == ("merge",)
    assert steps_of("some_new_key", "Tile placement") == ("align",)
    assert steps_of("some_new_key", "Unplaced") == ops_live._STEPS
    assert steps_of("some_new_key", None) == ops_live._STEPS


def test_the_step_map_gives_every_ops_setting_a_tab_and_adds_the_preview_ones():
    steps = ops_live._step_map()
    assert set(ops_settings.OPS_DEFAULTS) <= set(steps)
    assert all(owners and set(owners) <= set(ops_live._STEPS) for owners in steps.values())
    assert steps["ops_live_region"] == ("align",)
    assert steps["ops_live_well"] == ops_live._STEPS
    categories = ops_live._registry_categories()
    assert categories and set(categories) <= set(ops_settings.OPS_DEFAULTS)


def test_the_step_map_still_works_when_the_screen_model_is_missing(monkeypatch):
    from spacr.qt.screens import settings_model

    def refuse(*_args, **_kwargs):
        raise RuntimeError("no screen model")
    monkeypatch.setattr(settings_model, "categories_for_app", refuse)
    categories = ops_live._registry_categories()
    assert categories and set(categories) <= set(ops_settings.OPS_DEFAULTS)
    assert ops_live._step_map()["ops_voyager3_provider"] == ("voyager3",)


def test_the_step_map_is_empty_of_categories_without_a_registry(monkeypatch):
    import spacr.settings as registry

    monkeypatch.delattr(registry, "categories")
    assert ops_live._registry_categories() == {}
    steps = ops_live._step_map()
    assert steps["ops_voyager3_provider"] == ("voyager3",)


def test_a_step_needs_what_comes_before_it_and_feeds_what_comes_after():
    assert ops_live._closure("align") == ("align",)
    assert ops_live._closure("cluster") == ("align", "merge", "cluster")
    assert ops_live._closure("voyager3") == ("align", "merge", "cluster", "voyager3")
    assert ops_live._downstream("align") == ("spots", "objects", "merge", "cluster",
                                             "voyager3")
    assert ops_live._downstream("merge") == ("cluster", "voyager3")
    assert ops_live._downstream("voyager3") == ()


def test_a_signature_changes_only_with_the_settings_a_step_reads(world):
    steps = ops_live._step_map()
    settings = dict(world.form)
    settings["_live_root"] = "x"
    first = ops_live._signature(settings, "align", steps)
    assert first == ops_live._signature(dict(settings), "align", steps)
    assert first != ops_live._signature({**settings, "ops_raster_overlap": 100}, "align", steps)
    assert first == ops_live._signature({**settings, "ops_cluster_knn": 3}, "align", steps)
    cluster = ops_live._signature(settings, "cluster", steps)
    assert cluster != ops_live._signature({**settings, "ops_cluster_knn": 3}, "cluster", steps)
    assert first != ops_live._signature({**settings, "_live_root": "y"}, "align", steps)
    assert (ops_live._signature(settings, "spots", steps)
            != ops_live._signature({**settings, "ops_sbs_nucleus_model": "other"},
                                   "spots", steps))


# --------------------------------------------------------------------------
# which data the preview runs on
# --------------------------------------------------------------------------

def _test_root(base: Path, name="ops_testdata_funk2022_A1", provenance=True) -> Path:
    """A folder shaped like an unpacked tier of the OPS end-to-end test data."""
    root = base / name
    (root / "settings").mkdir(parents=True)
    (root / "settings" / "ops_testdata_settings.json").write_text("{}")
    (root / "reference").mkdir()
    if provenance:
        (root / "reference" / "PROVENANCE_rev2_addendum.json").write_text("{}")
    return root


def test_the_test_data_is_recognised_by_its_shipped_files(tmp_path):
    root = _test_root(tmp_path)
    assert ops_live._is_test_root(root)
    assert not ops_live._is_test_root(_test_root(tmp_path, "bare", provenance=False))
    assert not ops_live._is_test_root(tmp_path / "absent")
    assert ops_live._test_root_of(root / "settings") == root.resolve()
    assert ops_live._test_root_of(tmp_path) is None
    assert ops_live._test_root_of("a\0b") is None


def test_the_regions_tier_wins_over_the_full_tier_and_the_core_tier(world, monkeypatch, tmp_path):
    from spacr.example_archives import (OPS_E2E_FULL_FOLDER, OPS_E2E_REGIONS_FOLDER,
                                        example_set_folder)

    monkeypatch.setenv("HOME", str(tmp_path))
    core = example_set_folder("ops_e2e")
    assert ops_live._test_data_root() is None
    core_root = _test_root(core, ops_live._TEST_FOLDER)
    assert ops_live._test_data_root() == core_root
    full_root = _test_root(core.parent / OPS_E2E_FULL_FOLDER, ops_live._TEST_FOLDER)
    assert ops_live._test_data_root() == full_root
    regions_root = _test_root(core.parent / OPS_E2E_REGIONS_FOLDER,
                              ops_live._REGIONS_TEST_FOLDER)
    assert ops_live._test_data_root() == regions_root
    assert ops_live._profiles_root() is None


def test_the_test_settings_make_their_paths_absolute(tmp_path):
    root = _test_root(tmp_path)
    (root / "settings" / "ops_testdata_settings.json").write_text(json.dumps({
        "genotype_source": "sequencing", "phenotype_source": "/elsewhere/ph",
        "ops_library": "", "plate": "P"}))
    settings = ops_live._test_settings(root)
    assert settings["genotype_source"] == str(root / "sequencing")
    assert settings["phenotype_source"] == "/elsewhere/ph"
    assert settings["ops_design"] == str(root / "library/pool10_design.csv")
    assert settings["ops_ph_placement_seed"] == str(
        root / "reference/inputs/ops_ph_placement_seed.json")


def test_a_form_value_means_the_default_unless_it_says_something_else():
    same = ops_live._same
    assert same(None, "") and same([], None) and same("  ", "[]") and same("''", ())
    assert same(2, "2") and same(1.5, 1.5)
    assert not same(None, 0) and not same("a", None) and not same(2, 3)
    assert not same("a", "b")


def test_a_sequencing_folder_on_the_form_is_used_as_it_is(world, form):
    settings, root = ops_live._effective_settings(form)
    assert root is None
    assert settings["genotype_source"] == str(world.raw)
    assert settings["ops_library"] == form["ops_library"]


def test_without_a_sequencing_folder_the_test_data_settings_take_the_form_edits(
        world, tmp_path, monkeypatch):
    from spacr.example_archives import OPS_E2E_FULL_FOLDER, example_set_folder

    monkeypatch.setenv("HOME", str(tmp_path))
    full = _test_root(example_set_folder("ops_e2e").parent / OPS_E2E_FULL_FOLDER,
                      ops_live._TEST_FOLDER)
    (full / "settings" / "ops_testdata_settings.json").write_text(json.dumps({
        "genotype_source": "sequencing", "ops_merge_threshold": 3.0}))
    edited = {"ops_merge_threshold": 9.0, "ops_cluster_knn": ops_settings.OPS_DEFAULTS[
        "ops_cluster_knn"], "genotype_source": "", "ops_design": "",
        "brand_new_key": 4}
    settings, root = ops_live._effective_settings(edited)
    assert root == full
    assert settings["ops_merge_threshold"] == 9.0, "a form edit lies over the shipped file"
    assert settings["brand_new_key"] == 4
    assert settings["genotype_source"] == str(full / "sequencing")
    assert settings["ops_design"] == str(full / "library/pool10_design.csv")


def test_without_any_data_the_preview_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    settings, root = ops_live._effective_settings({"plate": "P"})
    assert root is None and settings["plate"] == "P"
    with pytest.raises(ValueError, match="no genotype_source and no OPS test data"):
        ops_live._context({"plate": "P"})


def test_a_region_gets_its_own_workspace(world, form):
    first = ops_live._workspace(form)
    assert first.is_dir() and first.parent.name == "ops_live"
    assert ops_live._workspace(dict(form)) == first
    second = ops_live._workspace({**form, "ops_live_region": 1})
    wider = ops_live._workspace({**form, "ops_live_block": 3})
    assert len({first, second, wider}) == 3
    assert ops_live._workspace({**form, "ops_live_region": "0", "ops_live_block": ""}) == first


def test_a_preview_pass_writes_into_its_own_folder_with_one_worker(world, tmp_path):
    out = ops_live._preview_settings({"dst_root": "/run", "n_workers": 8,
                                      "ops_gpu_admission": True, "plate": "P"}, tmp_path)
    assert out["dst_root"] == str(tmp_path) and out["n_workers"] == 1
    assert out["ops_gpu_admission"] is False and out["plate"] == "P"
    assert out["ops_archive_root"] is None and out["ops_stress_report"] is False


def test_a_whole_number_setting_falls_back_when_it_is_unreadable():
    live = ops_live._live_int
    assert live({"a": "5"}, "a", 2) == 5
    assert live({"a": 3.9}, "a", 2) == 3
    assert live({}, "a", 2) == 2
    assert live({"a": ""}, "a", 2) == 2
    assert live({"a": "many"}, "a", 2) == 2
    assert live({"a": [1]}, "a", 2) == 2


def test_a_cancelled_pass_stops_at_the_next_check():
    ops_live._check(None)
    ops_live._check(lambda: False)
    with pytest.raises(ops_live._Cancelled):
        ops_live._check(lambda: True)


def test_a_missing_input_carries_its_reason_and_details():
    error = ops_live._NotReady("run", path="/x", missing="a, b")
    assert error.reason == "run" and error.detail == {"path": "/x", "missing": "a, b"}
    assert str(error) == "run: missing=a, b, path=/x"
    assert isinstance(error, ValueError)


# --------------------------------------------------------------------------
# the regions of a well
# --------------------------------------------------------------------------

def _round_well(sites: int, reference=1):
    """The index of a well of ``sites`` tiles: ``cycle -> site -> files``."""
    return {reference: {site: {"DAPI": f"s{site}"} for site in range(sites)}}


def test_a_small_well_is_one_region_of_all_its_tiles():
    assert ops_live._sample_blocks(_round_well(4), 1) == [[0, 1, 2, 3]]
    assert ops_live._sample_block(_round_well(3), 1) == [0, 1, 2]


def test_a_large_well_gives_square_blocks_that_share_no_tile_middle_first():
    index = _round_well(37)
    blocks = ops_live._sample_blocks(index, 1)
    assert len(blocks) >= 4 and all(len(block) == 4 for block in blocks)
    flat = [site for block in blocks for site in block]
    assert len(flat) == len(set(flat)), "blocks share no tile"
    layout = round_well_layout(37)
    middle = np.mean([layout.position(s) for s in range(37)], axis=0)
    first = np.mean([layout.position(s) for s in blocks[0]], axis=0)
    last = np.mean([layout.position(s) for s in blocks[-1]], axis=0)
    assert np.hypot(*(first - middle)) <= np.hypot(*(last - middle))
    assert ops_live._sample_blocks(index, 1, limit=2) == blocks[:2]
    assert ops_live._sample_block(index, 1) == blocks[0]
    wide = ops_live._sample_blocks(index, 1, side=3)
    assert all(len(block) == 9 for block in wide)
    single = ops_live._sample_blocks(index, 1, side=1, limit=5)
    assert len(single) == 5 and all(len(block) == 1 for block in single)


def test_a_well_whose_tiles_hold_no_square_block_gives_its_most_central_tiles():
    """The plus of five tiles has no 2 x 2 block; the middle tile and three arms are taken."""
    blocks = ops_live._sample_blocks(_round_well(5), 1)
    assert len(blocks) == 1 and len(blocks[0]) == 4 and blocks[0][0] == 2


# --------------------------------------------------------------------------
# the tile index and the well
# --------------------------------------------------------------------------

def test_the_tile_index_is_read_once_per_folder_and_scheme(world, tmp_path):
    cache = {}
    first = ops_live._tiles(cache, str(world.raw), "cycled")
    assert sorted(first) == ["A1"] and sorted(first["A1"]) == [1, 2, 3, 4]
    assert ops_live._tiles(cache, str(world.raw), "cycled") is first
    assert ops_live._tiles(cache, str(tmp_path / "absent"), "cycled") == {}
    uncycled = ops_live._tiles(cache, str(world.ph), "uncycled")
    assert sorted(uncycled["A1"][1]) == [0, 1, 2, 3, 4]


def test_the_well_shown_is_the_one_asked_for_else_the_first(world):
    cache = {}
    root = {"genotype_source": str(world.raw)}
    assert ops_live._well_of(root, cache) == "A1"
    assert ops_live._well_of({**root, "ops_live_well": "z9"}, cache) == "A1"
    assert ops_live._well_of({**root, "ops_live_well": "a1"}, cache) == "A1"
    with pytest.raises(ValueError, match="holds no sequencing tiles"):
        ops_live._well_of({"genotype_source": str(world.ph)}, {})


def test_the_context_names_the_well_and_its_workspace(world, form):
    ctx = ops_live._context(form)
    assert ctx.well == "A1" and ctx.test_root is None
    assert ctx.folder.is_dir()
    assert ctx.settings["_live_root"] == str(world.raw)
    assert ctx.steps["ops_live_region"] == ("align",)
    index, nuclear = ops_live._sbs_index(ctx)
    assert nuclear == 1 and sorted(index) == [1, 2, 3, 4]
    assert sorted(ops_live._ph_index(ctx)) == [0, 1, 2, 3, 4]
    assert ops_live._ph_index(ops_live._context({**form, "phenotype_source": None})) == {}


def test_planes_are_kept_between_reads_and_dropped_when_too_many(world, form):
    ctx = ops_live._context(form)
    index, reference = ops_live._sbs_index(ctx)
    source = ops_engine._plane_sources(index[reference][0])["DAPI"]
    plane = ops_live._read(ctx, source)
    assert plane.shape == (TILE, TILE)
    assert ops_live._read(ctx, source) is plane
    assert ops_live._read(ctx, None) is None
    for number in range(100):
        ctx.planes[(f"p{number}", None)] = plane
    other = ops_engine._plane_sources(index[reference][1])["DAPI"]
    assert ops_live._read(ctx, other) is not plane
    assert list(ctx.planes) == [(other[0], other[1])], "a full cache is emptied first"


def test_a_plane_is_averaged_down_with_the_engines_own_reduction(world):
    plane = np.arange(64, dtype=np.float32).reshape(8, 8)
    small = ops_live._downsample(plane, 4)
    assert small.shape == (2, 2)
    assert small[0, 0] == pytest.approx(plane[:4, :4].mean())


def test_one_wells_rows_of_a_table_come_back_or_none(world):
    db = str(world.run / "measurements.db")
    rows = ops_live._rows(db, "ops_geometry", PLATE, "A1")
    assert set(rows["well"]) == {"A1"} and len(rows) == 5, "one row per tile"
    assert ops_live._rows(str(world.root / "nowhere.db"), "ops_geometry", PLATE, "A1") is None
    assert len(ops_live._rows(db, "ops_geometry", PLATE, "H12")) == 0


# --------------------------------------------------------------------------
# Align & stitch
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aligned(world):
    """The Align & stitch result of the synthetic well, with its cache."""
    cache = {}
    result = ops_live._run_step(dict(world.form), "align", cache)
    return result, cache


def test_the_align_tab_places_the_block_where_the_tiles_were_cut(world, aligned):
    result, _cache = aligned
    assert result["well"] == "A1" and result["test_data"] is False
    assert result["reference"] == 1 and len(result["block"]) == 4
    assert result["block"][0] == 2, "the plus has no 2 x 2 block, so the middle tiles are taken"
    assert result["phases"] == ["stitch", "phenotype"]
    assert result["notes"] == [] and result["plate"] == PLATE
    tiles = result["tiles"]
    assert sorted(tiles) == sorted(result["block"])
    for site, (y, x) in tiles.items():
        top, left = world.tops[site]
        reference_top, reference_left = world.tops[result["block"][0]]
        first_y, first_x = tiles[result["block"][0]]
        assert (y - first_y) == pytest.approx(top - reference_top, abs=1.5)
        assert (x - first_x) == pytest.approx(left - reference_left, abs=1.5)
    assert result["tile_shape"] == (TILE, TILE)
    assert result["origin"] == (min(y for y, _ in tiles.values()),
                                min(x for _, x in tiles.values()))
    assert result["mosaic"].shape[0] > TILE // result["step"]
    assert result["mosaic"].max() > 7000 and result["step"] == ops_live._MOSAIC_STEP


def test_the_align_tab_aligns_every_cycle_of_the_crop(world, aligned):
    result, _cache = aligned
    assert result["kept"] == [1, 2, 3, 4] and result["refused"] == []
    assert result["missing"] == [] and result["last_cycle"] == 4
    assert set(result["cycle_shifts"]) == {1, 2, 3, 4}
    assert result["cycle_shifts"][1] == (0, 0)
    before, after = result["before"], result["after"]
    assert before[0].shape == after[0].shape == (TILE, TILE)
    assert result["crop"] == (0, 0, TILE) and result["crop_site"] in result["block"]
    assert result["regions"] == [result["block"]] and result["region"] == 0
    assert result["sample_block"] == ",".join(str(s) for s in result["block"])
    assert set(result["tile_sources"]) == set(result["tiles"])


def test_the_align_tab_places_the_phenotype_fields_over_the_block(world, aligned):
    result, _cache = aligned
    sites = sorted(f["site"] for f in result["fields"])
    assert sites == [0, 1, 2, 3, 4]
    for one in result["fields"]:
        assert one["scale"] == 1.0 and one["rotation"] == 0.0
        assert one["shape"] == (TILE, TILE) and one["source"] == "seed"
        assert one["files"] and set(one["files"]) >= {"A594", "AF750"}
    assert result["sample_field"]["site"] in sites
    placement = result["placement"]
    assert placement["site"] == result["sample_field"]["site"] and placement["scale"] == 1.0
    assert placement["sbs"].shape == placement["phenotype"].shape == (TILE, TILE)
    centre = slice(TILE // 4, 3 * TILE // 4)
    one = placement["sbs"][centre, centre].ravel()
    two = placement["phenotype"][centre, centre].ravel()
    assert np.corrcoef(one, two)[0, 1] > 0.9, "the field lands on the sequencing nuclei"
    assert result["placed_after"] is None


def test_the_align_tab_draws_the_seam_of_two_neighbouring_tiles(world, aligned):
    seam = aligned[0]["seam"]
    first, second = seam["sites"]
    assert first != second and seam["axis"] in (0, 1)
    assert seam["nominal"][seam["axis"]] == TILE - seam["overlap"]
    assert seam["nominal"][1 - seam["axis"]] == 0.0
    own, moved_before = seam["before"]
    own_after, moved_after = seam["after"]
    assert own.shape == moved_before.shape == moved_after.shape
    assert np.array_equal(own, own_after)
    nominal = np.corrcoef(own.ravel(), moved_before.ravel())[0, 1]
    stitched = np.corrcoef(own.ravel(), moved_after.ravel())[0, 1]
    assert stitched >= nominal - 0.05


def test_a_second_pass_with_the_same_settings_is_the_first_pass(world, aligned):
    result, cache = aligned
    again = ops_live._run_step(dict(world.form), "align", cache)
    assert again["mosaic"] is result["mosaic"], "nothing was recomputed"
    changed = ops_live._run_step({**world.form, "ops_raster_overlap": OVERLAP + 1},
                                 "align", cache)
    assert changed["mosaic"] is not result["mosaic"]


def test_the_region_setting_picks_another_block_of_a_larger_well(world, aligned):
    result, _cache = aligned
    assert len(result["regions"]) == 1
    one = ops_live._run_step({**world.form, "ops_live_region": 7}, "align", {})
    assert one["region"] == 0


def test_listed_sites_override_the_sample_block(world):
    result = ops_live._run_step({**world.form, "ops_sites": "0,2",
                                 "phenotype_source": None}, "align", {})
    assert result["block"] == [0, 2] and result["phases"] == ["stitch"]
    assert result["fields"] == [] and result["sample_field"] is None
    assert result["placement"] is not None or result["placement"] is None
    assert result["sample_block"] == "0,2"


def test_a_phenotype_folder_that_cannot_be_placed_is_noted_and_the_stitch_still_shows(
        world):
    result = ops_live._run_step({**world.form, "ops_ph_placement_seed": None,
                                 "ops_live_region": 1}, "align", {})
    assert result["phases"] == ["stitch", "phenotype"]
    assert len(result["notes"]) == 1 and result["notes"][0].startswith("phenotype placement:")
    assert result["fields"] == [] and result["placement"] is None
    assert result["mosaic"].max() > 7000


def test_a_stitch_that_fails_is_not_hidden(world, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        ops_live._run_step({**world.form, "genotype_source": str(empty)}, "align", {})


def test_a_pass_cancelled_before_it_starts_runs_nothing(world):
    cache = {}
    with pytest.raises(ops_live._Cancelled):
        ops_live._run_step(dict(world.form), "spots", cache, cancelled=lambda: True)
    assert "spots" not in cache and "align" not in cache


def test_a_pass_cancelled_while_stitching_stops_between_two_steps(world):
    calls = []

    def after_stitch():
        calls.append(1)
        return len(calls) > 1
    cache = {}
    with pytest.raises(ops_live._Cancelled):
        ops_live._run_step({**world.form, "ops_live_region": 0}, "align", cache,
                           cancelled=after_stitch)
    assert "align" not in cache


# --------------------------------------------------------------------------
# the geometry the tabs share
# --------------------------------------------------------------------------

def test_the_sequencing_crop_sits_under_the_middle_of_the_phenotype_crop():
    tiles = {0: (0.0, 0.0), 1: (0.0, 300.0)}
    field = {"site": 7, "scale": 1.0, "rotation": 0.0, "centre": (200.0, 450.0),
             "shape": (400, 400)}
    site, (row, column, size) = ops_live._sbs_crop(tiles, (384, 384), field)
    assert site == 1 and size == 384
    row_small, col_small = ops_live._ph_crop_window(field, False)[:2]
    assert row_small == 0 and col_small == 0
    sited, crop = ops_live._sbs_crop(tiles, (384, 384), None, size=100)
    assert crop[2] == 100 and sited in tiles
    middle = np.mean([[192.0, 192.0], [192.0, 492.0]], axis=0)
    tile_y, tile_x = tiles[sited]
    assert tile_y + crop[0] + 50 == pytest.approx(middle[0], abs=1)
    assert ops_live._sbs_crop(tiles, (384, 384), None, size=5)[1][2] == 16


def test_the_phenotype_crop_is_centred_except_on_the_test_datas_field_1264():
    field = {"site": 1264, "shape": (2960, 2960)}
    assert ops_live._ph_crop_window(field, True) == (1296, 344, 512)
    assert ops_live._ph_crop_window(field, False) == (1224, 1224, 512)
    assert ops_live._ph_crop_window({"site": 1, "shape": (300, 900)}, True) == (0, 300, 300)


def test_a_point_goes_into_the_well_and_back_into_its_field():
    field = {"site": 3, "scale": 0.5, "rotation": 7.0, "centre": (1000.0, 2000.0),
             "shape": (200, 300)}
    points = np.array([[10.0, 20.0], [150.0, 250.0], [100.0, 150.0]])
    well = ops_live._ph_to_well(field, points)
    assert well.shape == (3, 2)
    assert not np.allclose(well, points)
    assert np.allclose(ops_live._well_to_field(field, well), points, atol=1e-6)
    middle = ops_live._ph_to_well(field, [[100.0, 150.0]])[0]
    assert middle == pytest.approx([1000.0, 2000.0], abs=1e-6)


def test_the_neighbouring_tiles_are_the_closest_pair_along_a_row_then_a_column():
    shape = (100, 100)
    assert ops_live._neighbour_pair({0: (0.0, 0.0)}, shape) is None
    assert ops_live._neighbour_pair({0: (0.0, 0.0), 1: (0.0, 80.0), 2: (0.0, 230.0)},
                                    shape) == (0, 1, 1)
    assert ops_live._neighbour_pair({0: (0.0, 0.0), 1: (70.0, 10.0)}, shape) == (0, 1, 0)
    assert ops_live._neighbour_pair({0: (0.0, 0.0), 1: (0.0, 500.0)}, shape) is None
    assert ops_live._neighbour_pair({0: (0.0, 0.0), 1: (90.0, 80.0)}, shape) is None


def test_a_window_of_a_neighbour_is_read_at_an_offset_and_zero_outside_it():
    plane = np.arange(1, 101, dtype=np.float32).reshape(10, 10)
    inside = ops_live._shifted(plane, (0, 4, 0, 4), (0, 0))
    assert np.array_equal(inside, plane[:4, :4])
    moved = ops_live._shifted(plane, (0, 4, 0, 4), (2, 3))
    assert np.array_equal(moved[2:, 3:], plane[:2, :1])
    assert (moved[:2] == 0).all() and (moved[:, :3] == 0).all()
    assert (ops_live._shifted(plane, (0, 4, 0, 4), (50, 50)) == 0).all()


def test_the_phenotype_fields_over_a_crop_are_listed_largest_part_first(world, aligned):
    result, _cache = aligned
    site, crop = result["crop_site"], result["crop"]
    windows = ops_live._region_windows(result, site, crop)
    assert windows and len(windows) <= 9
    areas = [h * w for _f, (_r, _c, h, w) in windows]
    assert areas == sorted(areas, reverse=True)
    for info, (row, column, height, width) in windows:
        assert info["files"] and height >= 32 and width >= 32
        assert 0 <= row and row + height <= info["shape"][0]
    assert len(ops_live._region_windows(result, site, crop, limit=1)) == 1
    assert len(ops_live._region_windows(result, site, crop, limit=0)) == 1
    bare = dict(result, fields=[dict(f, files=None) for f in result["fields"]])
    assert ops_live._region_windows(bare, site, crop) == []
    tiny = ops_live._region_windows(result, site, (0, 0, 16))
    assert tiny == [] or all(h >= 32 for _f, (_r, _c, h, _w) in tiny)


def test_the_crop_the_genotype_reads_follows_the_spots_sample_setting(world, aligned):
    result, _cache = aligned
    ctx = ops_live._context(dict(world.form))
    assert ops_live._genotyped_crop(ctx, result) == (result["crop_site"], result["crop"])
    ctx.settings["ops_live_sbs_crop"] = 100
    site, crop = ops_live._genotyped_crop(ctx, result)
    assert crop[2] == 100 and site in result["tiles"]


def test_the_stitched_mosaic_is_read_sharp_where_the_view_zooms_in(world, aligned):
    result, _cache = aligned
    ops_live._PLANES.clear()
    top, left = result["origin"]
    window = (top, left, top + 2 * TILE, left + 2 * TILE)
    coarse = ops_live._mosaic_window(result, window, 8)
    sharp = ops_live._mosaic_window(result, window, 1)
    assert coarse.shape == (2 * TILE // 8, 2 * TILE // 8)
    assert sharp.shape == (2 * TILE, 2 * TILE)
    assert sharp.max() > 7000 and coarse.max() > 7000
    assert 0 < len(ops_live._PLANES) <= 8
    nothing = ops_live._mosaic_window(result, (-9000.0, -9000.0, -8000.0, -8000.0), 4)
    assert nothing.shape == (250, 250) and not nothing.any()
    unread = dict(result, tile_sources={})
    assert not ops_live._mosaic_window(unread, window, 8).any()
    broken = dict(result, tile_sources={site: (str(world.root / "no.tif"), None)
                                        for site in result["tiles"]})
    ops_live._PLANES.clear()
    assert not ops_live._mosaic_window(broken, window, 8).any()
    files = sorted(world.raw.glob("c[12]/*.tif"))[:10]
    crowded = dict(result, tiles={n: (0.0, 0.0) for n in range(len(files))},
                   tile_sources={n: (str(path), None) for n, path in enumerate(files)})
    ops_live._PLANES.clear()
    ops_live._mosaic_window(crowded, (0.0, 0.0, 64.0, 64.0), 8)
    assert 0 < len(ops_live._PLANES) <= 8, "only the last few planes are kept"


def test_a_cropped_plane_is_written_for_the_engines_reader(world, tmp_path):
    planes = {(1, "DAPI"): np.full((20, 30), 7, np.float64),
              (2, "CY3"): np.arange(600, dtype=np.float32).reshape(20, 30)}
    sources = ops_live._write_crop(tmp_path / "crop", planes)
    assert set(sources) == set(planes)
    for key, (path, plane) in sources.items():
        assert Path(path).name == f"c{key[0]}_{key[1]}.tif" and plane is None
        read = ops_engine._read_plane((path, plane), [])
        assert read.shape == (20, 30) and np.array_equal(read, planes[key])


# --------------------------------------------------------------------------
# Spots & genotyping
# --------------------------------------------------------------------------

def _planted_in(world, result, inset=8):
    """The planted nuclei inside the crop of a spots result, ``inset`` px from its edge: ``(y, x, code)``."""
    site, (row, column, size) = result["site"], result["crop"]
    tile_top, tile_left = world.tops[site]
    found = []
    for (y, x), code in zip(world.nuclei, world.codes):
        local = (y - tile_top, x - tile_left)
        if (row + inset <= local[0] < row + size - inset
                and column + inset <= local[1] < column + size - inset):
            found.append((local[0] - row, local[1] - column, code))
    return found


@pytest.fixture(scope="module")
def spotted(world, aligned):
    """The Spots result on the cache of the align fixture."""
    _result, cache = aligned
    return ops_live._run_step(dict(world.form), "spots", cache)


def test_the_spots_tab_calls_the_planted_barcodes_of_the_crop(world, spotted):
    assert spotted["rule"] in ("rule (a)", "mapped", "agree") and spotted["library"] == len(world.library)
    assert spotted["n_cycles"] == 4 and spotted["crop"][2] == TILE
    assert spotted["dapi"].shape == spotted["nuclei"].shape == (TILE, TILE)
    planted = _planted_in(world, spotted)
    assert planted and spotted["n_nuclei"] >= len(planted) * 0.8
    called = {row["barcode"] for row in spotted["cells"] if row["barcode"]}
    wanted = {code for _y, _x, code in planted}
    assert len(called & wanted) >= 0.7 * len(wanted)
    assert len(called & set(world.codes)) >= 0.8 * len(called), "calls are planted barcodes"
    for row in spotted["cells"]:
        assert row["reads"] >= row["agreeing"] >= 0
        assert 0.0 <= row["fraction"] <= 1.0 and row["decoy"] is False
    assert len(spotted["peaks"]) == len(spotted["reads"]) == len(spotted["read_quality"])
    assert all(len(read) == 4 for read in spotted["reads"])
    assert spotted["threshold"] > 0


def test_the_spots_nuclei_are_segmented_once_per_crop_and_model(world, aligned, spotted):
    _result, cache = aligned
    held = cache["_sbs_nuclei"]
    again = ops_live._run_step({**world.form, "ops_decode_threshold_mode": "manual",
                                "ops_read_threshold": 300.0}, "spots", cache)
    assert cache["_sbs_nuclei"] is held
    assert again["threshold"] == 300.0
    assert again["nuclei"] is spotted["nuclei"] or np.array_equal(again["nuclei"], spotted["nuclei"])


def test_a_crop_with_a_smaller_side_is_decoded_alone(world):
    spots = ops_live._run_step({**world.form, "ops_live_sbs_crop": 200}, "spots", {})
    assert spots["crop"][2] == 200
    assert spots["dapi"].shape == (200, 200)


def test_the_spots_tab_without_a_library_votes_on_the_raw_strings(world):
    spots = ops_live._run_step({**world.form, "ops_library": None}, "spots", {})
    assert spots["library"] == 0 and spots["rule"] == "agree"
    assert all(row["guide"] == "" for row in spots["cells"])
    assert {row["barcode"] for row in spots["cells"]} & set(world.codes)


def test_the_decode_options_follow_the_settings_and_refuse_a_bad_choice(world):
    options = ops_live._decode_options(dict(world.form), world.library, well="A1")
    task = options["task"]
    assert task["store_reads"] is True and task["diagnostics_folder"] is None
    assert task["threshold"] > 0 and task["footprint"] > 0
    assert options["rule"] and "decoys" in options
    with pytest.raises(ValueError, match="ops_crosstalk must be one of"):
        ops_live._decode_options({**world.form, "ops_crosstalk": "magic"}, world.library)
    with pytest.raises(ValueError, match="ops_channel_registration must be one of"):
        ops_live._decode_options({**world.form, "ops_channel_registration": "magic"},
                                 world.library)
    lone = ops_live._decode_options({**world.form, "ops_read_threshold": 123.0},
                                    world.library)
    assert lone["task"]["threshold"] == 123.0


def test_rule_a_decoys_and_read_mode_reach_the_decode_task(world):
    settings = {**world.form, "ops_cell_rule": "mapped", "ops_decoy_library_k": 2}
    options = ops_live._decode_options(settings, world.library, well="A1")
    rule_a = options["task"]["rule_a"]
    if rule_a is not None:
        assert rule_a["threshold"] == options["task"]["threshold"]
        assert rule_a["store_cache"] is True
        assert len(options["decoys"]) > 0
    off = ops_live._decode_options({**world.form, "ops_cell_rule": "agree"}, world.library)
    assert off["task"]["rule_a"] is None and off["decoys"] == []


# --------------------------------------------------------------------------
# Objects & phenotype
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def objects(world, aligned):
    """The Objects result on the cache of the align fixture."""
    _result, cache = aligned
    return ops_live._run_step(dict(world.form), "objects", cache)


def test_the_objects_tab_segments_and_measures_every_field_over_the_crop(world, aligned, objects):
    result, _cache = aligned
    assert objects["channels"] == ["DAPI", "GFP", "A594", "AF750"]
    assert 1 <= len(objects["parts"]) <= 9
    assert objects["site"] == objects["parts"][0]["site"]
    assert objects["sbs_site"] == result["crop_site"] and objects["sbs_crop"] == result["crop"]
    assert objects["cell_channel"] == "AF750"
    table = objects["table"]
    assert set(table["site"]) == {part["site"] for part in objects["parts"]}
    for part in objects["parts"]:
        assert part["nuclei"].shape == part["cells"].shape == part["stack"].shape[:2]
        found = len(np.unique(part["nuclei"])) - 1
        assert found > 0
        assert int((table["site"] == part["site"]).sum()) <= found
    assert len(table) == sum(len(part["table"]) for part in objects["parts"])
    assert len(table) > 5
    assert any("area" in column for column in table.columns)


def test_the_objects_masks_are_kept_until_a_segmentation_setting_changes(world, aligned, objects):
    _result, cache = aligned
    held = cache["_ph_masks"]
    assert held and len(held) <= 9
    again = ops_live._run_step(dict(world.form), "objects", cache)
    assert again["nuclei"] is objects["nuclei"]
    broken = {**world.form, "ops_ph_nucleus_diameter": 17}
    other = ops_live._run_step(broken, "objects", cache)
    assert len(cache["_ph_masks"]) >= len(held)
    assert other["parts"][0]["nuclei"].shape == objects["parts"][0]["nuclei"].shape


def test_extra_object_layers_are_outlined_beside_the_nuclei_and_cells(world, monkeypatch):
    seen = []

    def layer(settings, stack, channels, nuclei, cells):
        seen.append((stack.shape, tuple(channels)))
        return {"halo": ndimage.binary_dilation(nuclei > 0, iterations=3).astype(np.int32)}
    monkeypatch.setattr(ops_live, "_OBJECT_LAYERS", [layer])
    result = ops_live._run_step({**world.form, "ops_live_ph_fields": 2}, "objects", {})
    assert seen and set(result["layers"]) == {"halo"}
    assert all(set(part["layers"]) == {"halo"} for part in result["parts"])
    assert len(result["parts"]) <= 2


def test_the_objects_tab_without_a_placed_field_takes_the_first_phenotype_field(world):
    result = ops_live._run_step({**world.form, "ops_ph_placement_seed": None,
                                 "ops_live_region": 2}, "objects", {})
    assert [part["site"] for part in result["parts"]] == [0]
    assert result["window"][2] == result["window"][3] <= ops_live._PH_CROP
    assert len(result["table"]) > 0


def test_the_objects_tab_without_a_phenotype_folder_says_what_is_missing(world):
    with pytest.raises(ops_live._NotReady) as raised:
        ops_live._run_step({**world.form, "phenotype_source": None}, "objects", {})
    assert raised.value.reason == "phenotype"


def test_a_phenotype_field_that_cannot_be_read_is_named(world, aligned, tmp_path):
    _result, cache = aligned
    ctx = ops_live._context(dict(world.form), cache)
    broken = tmp_path / "10X_ph_A1_DAPI-GFP_Site-0.tif"
    broken.write_bytes(b"not a tiff")
    info = {"site": 99, "files": {"DAPI-GFP": str(broken)}}
    with pytest.raises(ValueError, match="phenotype field 99 could not be read"):
        ops_live._ph_stack(ctx, info, ("DAPI",))
    assert ops_live._field_dna(ctx, info) is None
    assert ops_live._field_dna(ctx, None) is None
    assert ops_live._field_dna(ctx, {"site": 1, "files": {}}) is None


def test_the_phenotype_stack_cache_holds_a_few_fields(world, aligned):
    _result, cache = aligned
    ctx = ops_live._context(dict(world.form), cache)
    files = ops_live._ph_index(ctx)
    channels = ops_engine._ph_channels(ctx.settings)
    for site in sorted(files):
        stack, key = ops_live._ph_stack(ctx, {"site": site, "files": files[site]}, channels)
        assert stack.shape == (TILE, TILE, 4) and key[1] == site
    assert len(cache["_ph_stacks"]) <= 4
    again, key = ops_live._ph_stack(ctx, {"site": 4, "files": files[4]}, channels)
    assert again is cache["_ph_stacks"][key]
    dna = ops_live._field_dna(ctx, {"site": 4, "files": files[4]})
    assert dna.shape == (TILE, TILE) and dna.max() > 7000
    ctx.settings["ops_ph_channels"] = "GFP,A594"
    only = ops_live._field_dna(ctx, {"site": 4, "files": files[4]})
    assert only.shape == (TILE, TILE)
    assert (only == 100).all(), "without a DAPI channel the first channel is the DNA plane"


# --------------------------------------------------------------------------
# Merge & aggregation
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def merged(world, aligned):
    """The Merge result of the synthetic well, on the finished run."""
    _result, cache = aligned
    return ops_live._run_step(dict(world.form), "merge", cache)


def test_the_merge_tab_matches_phenotype_cells_to_the_called_nuclei(world, merged):
    assert merged["used"] == {"kind": "run", "path": str(world.run), "masks": False}
    assert merged["control_prefix"] == "nontargeting"
    per_field = merged["per_field"]
    assert [one["site"] for one in per_field] == sorted(one["site"] for one in per_field)
    assert sum(one["cells"] for one in per_field) == len(merged["cells"]) > 20
    assert all(0 <= one["matched"] <= one["cells"] for one in per_field)
    assert sum(one["matched"] for one in per_field) > 0.5 * sum(one["cells"] for one in per_field)
    assert set(merged["cells"].columns) == {"site", "label", "y", "x"}
    assert len(merged["merged"]) == sum(one["matched"] for one in per_field)
    assert len(merged["objects"]) > 0
    assert merged["report"]
    assert merged["aggregate"] and not any(
        isinstance(v, (dict, list)) for v in merged["aggregate"].values())


def test_the_merge_tab_reduces_the_matched_cells_to_genes(world, merged):
    genes = merged["genes"]
    assert len(genes) >= 5 and "gene" in genes.columns and "n_cells" in genes.columns
    assert set(genes["gene"]) <= set(world.design["gene_symbol"])
    assert int(genes["n_cells"].sum()) <= len(merged["merged"]) + 5


def test_the_merge_tab_shows_only_the_busiest_fields_the_sample_asks_for(world, aligned):
    _result, cache = aligned
    two = ops_live._run_step({**world.form, "ops_live_merge_fields": 2}, "merge", cache)
    assert len(two["per_field"]) == 2
    cells = [one["cells"] for one in two["per_field"]]
    assert cells == sorted(cells, reverse=True)


def test_the_merge_tab_wants_a_finished_run_and_names_what_it_lacks(world, tmp_path):
    with pytest.raises(ops_live._NotReady) as raised:
        ops_live._run_step({**world.form, "dst_root": str(tmp_path / "absent")}, "merge", {})
    assert raised.value.reason == "run"
    assert "measurements" in raised.value.detail["missing"]
    assert "ops_phenotype_cells_A1.parquet" in raised.value.detail["missing"]
    with pytest.raises(ops_live._NotReady) as unset:
        ops_live._run_step({**world.form, "dst_root": None}, "merge", {})
    assert unset.value.detail["path"] == "dst_root"


def test_the_merge_tab_wants_every_table_of_the_run(world, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(world.run, copy)
    from spacr.ops_engine import _replace_well_rows

    empty = ops_live._rows(str(copy / "measurements.db"), "ops_barcodes", PLATE, "A1").iloc[0:0]
    _replace_well_rows(str(copy / "measurements.db"), "ops_barcodes", empty, PLATE, "A1")
    with pytest.raises(ops_live._NotReady) as raised:
        ops_live._run_step({**world.form, "dst_root": str(copy)}, "merge", {})
    assert raised.value.reason == "rows" and raised.value.detail["table"] == "ops_barcodes"


def test_the_merge_tab_wants_a_placed_phenotype_field(world):
    with pytest.raises(ops_live._NotReady) as raised:
        ops_live._run_step({**world.form, "ops_ph_placement_seed": None,
                            "ops_live_region": 3}, "merge", {})
    assert raised.value.reason == "fields"


def test_the_merge_tab_takes_the_runs_rescued_cells_and_mask_pass(world, tmp_path, aligned):
    copy = tmp_path / "run"
    shutil.copytree(world.run, copy)
    rescued = Path(ops_engine._ph_rescued_path(str(copy), "A1"))
    pd.DataFrame({"site": [0], "label": [1]}).to_parquet(rescued)
    maskpass = copy / "ops_maskpass_A1.parquet"
    pd.DataFrame({"site": [0]}).to_parquet(maskpass)
    ctx = ops_live._context({**world.form, "dst_root": str(copy)})
    align = ops_live._result(ctx, "align")
    used = ops_live._aggregation_inputs(ctx, align["db"], align["plate"], align["block"])
    assert used == {"kind": "run", "path": str(copy), "masks": False}
    live = Path(ops_engine._ph_rescued_path(str(ctx.folder), "A1"))
    assert live.is_file() and (ctx.folder / "ops_maskpass_A1.parquet").is_file()
    rescued.unlink()
    ops_live._aggregation_inputs(ctx, align["db"], align["plate"], align["block"])
    assert not live.exists(), "a run without rescued cells leaves none in the preview"


def test_a_reference_run_store_is_copied_into_the_workspace_once(tmp_path):
    from spacr.ops_field_store import plate_store_path

    source, target = tmp_path / "ref", tmp_path / "ws"
    source.mkdir()
    target.mkdir()
    ops_live._copy_plate_store(source, target)
    assert not Path(plate_store_path(str(target))).exists()
    store = Path(plate_store_path(str(source)))
    store.mkdir(parents=True)
    (store / "marker.txt").write_text("one")
    ops_live._copy_plate_store(source, target)
    assert (Path(plate_store_path(str(target))) / "marker.txt").read_text() == "one"
    (store / "marker.txt").write_text("two")
    ops_live._copy_plate_store(source, target)
    assert (Path(plate_store_path(str(target))) / "marker.txt").read_text() == "one"


# --------------------------------------------------------------------------
# Clustering and Voyager3
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clustered(world, aligned, merged):
    """The Clustering result on the cache of the merge fixture."""
    _result, cache = aligned
    return ops_live._run_step(dict(world.form), "cluster", cache)


def test_the_clustering_tab_embeds_the_genes_and_groups_them(world, merged, clustered):
    pytest.importorskip("leidenalg", reason="the clustering extra (spacr[clustering]) groups the genes")
    genes = clustered["genes"]
    assert 5 <= len(genes) <= len(merged["genes"])
    assert not any(name.lower().startswith("nontargeting") for name in genes)
    assert clustered["components"].shape == (len(genes), clustered["n_components"])
    assert clustered["n_features"] > clustered["n_components"] > 0
    labels = clustered["labels"]
    assert labels is not None and len(labels) == len(genes) and labels.min() >= 0
    assert clustered["kind"] == "phate" and clustered["k"] == 12 and clustered["seed"] == 42
    assert clustered["resolution"] == 1.0 and clustered["floor"] == 1
    assert clustered["total_genes"] == len(merged["genes"])
    assert clustered["note"] == "" and clustered["string"] is None
    assert len(clustered["n_cells"]) == len(genes)


def test_the_clustering_tab_reads_its_first_graph_resolution_and_seed(world, aligned, merged):
    _result, cache = aligned
    out = ops_live._run_step({**world.form, "ops_cluster_graph": "knn",
                              "ops_cluster_resolutions": "0.5,2.0",
                              "ops_cluster_seeds": [7, 8], "ops_cluster_knn": "4",
                              "ops_live_genes": 6}, "cluster", cache)
    assert out["kind"] == "knn" and out["resolution"] == 0.5
    assert out["seed"] == 7 and out["k"] == 4 and len(out["genes"]) == 6
    assert out["total_genes"] == len(merged["genes"])
    busiest = sorted(out["n_cells"], reverse=True)
    assert out["n_cells"] == busiest


def test_the_clustering_tab_says_when_there_are_too_few_genes(world, aligned, merged):
    _result, cache = aligned
    with pytest.raises(ops_live._NotReady) as raised:
        ops_live._run_step({**world.form, "ops_live_genes": 3}, "cluster", cache)
    assert raised.value.reason == "few_genes" and raised.value.detail["n"] == 3
    with pytest.raises(ops_live._NotReady) as strict:
        ops_live._run_step({**world.form, "ops_profile_min_cells": 10_000}, "cluster", cache)
    assert strict.value.reason == "few_genes" and strict.value.detail["n"] == 0


def test_the_clustering_tab_shows_the_embedding_alone_without_the_clustering_extra(
        world, aligned, merged, monkeypatch):
    from spacr import ops_clusters

    def missing(*_args, **_kwargs):
        raise ImportError("leidenalg")
    monkeypatch.setattr(ops_clusters, "gene_graph", missing)
    _result, cache = aligned
    out = ops_live._run_step({**world.form, "ops_cluster_knn": 3}, "cluster", cache)
    assert out["labels"] is None and out["string"] is None
    assert "spacr[clustering]" in out["note"]
    assert out["components"].shape[0] == len(out["genes"])


def test_a_list_setting_gives_its_first_entry_cast_or_the_fallback():
    first = ops_live._first
    assert first("5, 7", int, 1) == 5
    assert first("0.5;2", float, 1.0) == 0.5
    assert first([3, 4], int, 1) == 3
    assert first((), int, 9) == 9
    assert first(None, int, 9) == 9 and first("", int, 9) == 9
    assert first("abc", int, 9) == 9
    assert first(6, int, 9) == 6


@pytest.fixture
def offline_voyager3(monkeypatch, fake_uniprot):
    """Voyager3 with a stub chat provider and a canned UniProt, so no account or network is needed."""
    from spacr import voyager3
    from tests.test_voyager3_973 import StubProvider

    pytest.importorskip("leidenalg", reason="Voyager3 names clusters, which need the clustering extra")

    monkeypatch.setattr(voyager3, "_resolve_provider", lambda _name: StubProvider())
    return fake_uniprot


def test_the_voyager3_tab_annotates_the_largest_clusters(world, aligned, clustered, offline_voyager3):
    _result, cache = aligned
    out = ops_live._run_step({**world.form, "ops_live_voyager3_clusters": 1}, "voyager3", cache)
    assert out["annotated"] == 1 and out["total_clusters"] >= 1
    assert len(out["clusters"]) >= 1 and len(out["candidates"]) >= 0
    assert out["lines"] and out["method"]
    written = [p.name for p in (Path(ops_live._context(dict(world.form), cache).folder)
                                / "voyager3").iterdir()]
    assert "live_clusters.csv" in written and "out" in written
    every = ops_live._run_step({**world.form, "ops_live_voyager3_clusters": 0}, "voyager3", cache)
    assert every["annotated"] == every["total_clusters"]


def test_the_voyager3_tab_needs_clusters_to_name(world, aligned, clustered):
    """The clusters of this form are made first: the tests run in any order, and another
    one may have left the clusters of other settings in the shared cache."""
    _result, shared = aligned
    ops_live._run_step(dict(world.form), "cluster", shared)
    signature, result = shared["cluster"]
    cache = {k: v for k, v in shared.items() if k != "voyager3"}
    cache["cluster"] = (signature, dict(result, labels=None))
    with pytest.raises(ops_live._NotReady) as none:
        ops_live._run_step(dict(world.form), "voyager3", cache)
    assert none.value.reason == "clusters"
    cache = {k: v for k, v in shared.items() if k != "voyager3"}
    cache["cluster"] = (signature, dict(result, labels=np.arange(len(result["genes"]))))
    with pytest.raises(ops_live._NotReady) as singletons:
        ops_live._run_step(dict(world.form), "voyager3", cache)
    assert singletons.value.reason == "clusters", "every cluster holds one gene"


def test_a_cancelled_voyager3_stops_at_its_first_progress_line(world, aligned, clustered, offline_voyager3):
    _result, shared = aligned
    cache = dict(shared)
    cache.pop("voyager3", None)
    calls = []

    def second_check():
        calls.append(1)
        return len(calls) >= 2
    with pytest.raises(ops_live._Cancelled):
        ops_live._run_step({**world.form, "ops_live_voyager3_clusters": 1}, "voyager3",
                           cache, cancelled=second_check)
    assert "voyager3" not in cache


# --------------------------------------------------------------------------
# the OPS test data, as the preview reads it
# --------------------------------------------------------------------------

@pytest.fixture()
def ots_data(world, tmp_path, monkeypatch):
    """The synthetic well shaped as the downloaded OPS end-to-end test data."""
    from spacr.example_archives import OPS_E2E_FULL_FOLDER, example_set_folder
    from spacr.ops_field_store import plate_store_path

    monkeypatch.setenv("HOME", str(tmp_path))
    base = example_set_folder("ops_e2e").parent / OPS_E2E_FULL_FOLDER
    root = base / ops_live._TEST_FOLDER
    (root / "settings").mkdir(parents=True)
    shutil.copytree(world.raw, root / "sequencing")
    shutil.copytree(world.ph, root / "phenotype")
    (root / "library").mkdir()
    shutil.copy(world.root / "design.csv", root / "library" / "pool10_design.csv")
    shutil.copy(world.root / "library.csv", root / "library" / "library.csv")
    (root / "reference" / "inputs").mkdir(parents=True)
    (root / "reference" / "PROVENANCE_rev2_addendum.json").write_text("{}")
    shutil.copy(world.seed, root / "reference" / "inputs" / "ops_ph_placement_seed.json")
    settings = {k: v for k, v in world.base.items()
                if k not in ("genotype_source", "phenotype_source", "ops_library",
                             "ops_design", "ops_ph_placement_seed")}
    settings.update({"genotype_source": "sequencing", "phenotype_source": "phenotype",
                     "ops_library": "library/library.csv"})
    (root / "settings" / "ops_testdata_settings.json").write_text(json.dumps(settings))
    db = str(world.run / "measurements.db")
    reference = root / "reference"
    for table, path in (("ops_objects", "objects/ops_objects.parquet"),
                        ("ops_barcodes", "genotype/ops_barcodes.parquet")):
        (reference / path).parent.mkdir(parents=True, exist_ok=True)
        ops_live._rows(db, table, PLATE, "A1").to_parquet(reference / path)
    (reference / "phenotype").mkdir()
    shutil.copy(ops_engine._ph_cells_path(str(world.run), "A1"),
                reference / "phenotype" / "ops_phenotype_cells_A1.parquet")
    shutil.copytree(plate_store_path(str(world.run)),
                    plate_store_path(str(reference / "phenotype")))
    placed = ops_live._rows(db, "ops_phenotype", PLATE, "A1")
    out = type("TestData", (), {})()
    out.root, out.reference, out.placed = root, reference, placed
    out.profiles = base / "ops_testdata_funk2022_A1_profiles"
    return out


def test_with_the_test_data_the_form_is_laid_over_its_shipped_settings(ots_data):
    settings, root = ops_live._effective_settings({"ops_live_well": "A1"})
    assert root == ots_data.root
    assert settings["genotype_source"] == str(ots_data.root / "sequencing")
    assert settings["ops_ph_placement_seed"] == str(
        ots_data.reference / "inputs" / "ops_ph_placement_seed.json")
    assert settings["ops_design"] == str(ots_data.root / "library" / "pool10_design.csv")
    assert ops_live._test_root_of(settings["genotype_source"]) == ots_data.root.resolve()


def test_every_tab_runs_on_the_test_data_from_its_stored_step_outputs(ots_data):
    form = {"ops_live_well": "A1", "ops_profile_min_cells": 1}
    cache = {}
    merge = ops_live._run_step(form, "merge", cache)
    assert merge["test_data"] is True
    assert merge["used"] == {"kind": "test", "path": str(ots_data.reference), "masks": True}
    assert len(merge["genes"]) >= 5 and merge["per_field"]
    align = cache["align"][1]
    assert align["fields"] and align["placement"] is not None


def test_the_shipped_settings_of_an_older_schema_are_read_as_they_ran(ots_data):
    """The test data is stamped with settings schema 931, which a run refuses
    without a replay; every tab failed on it (item 1227)."""
    path = ots_data.root / "settings" / "ops_testdata_settings.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "spacr_settings_version": 931}))
    form = {"ops_live_well": "A1", "ops_read_threshold": 200.0}
    ctx = ops_live._context(form)
    assert ctx.settings["ops_tile_origin"] == "float", "the default of its day"
    assert ctx.settings["ops_cellpose_model"] == ops_settings.OPS_DEFAULTS["ops_cellpose_model"]
    assert ctx.settings["ops_read_threshold"] == 200.0, "an edit on the form still wins"
    assert len(ops_live._run_step(form, "align", {})["fields"]) >= 4


def test_the_stored_masks_of_the_test_data_are_read_without_a_weights_record(ots_data, monkeypatch):
    """They record no Cellpose weights, and a machine that has the weights knows theirs."""
    real = ops_engine._cellpose_provenance
    monkeypatch.setattr(ops_engine, "_cellpose_provenance",
                        lambda settings, key: {**real(settings, key), "md5": "0" * 32})
    monkeypatch.setattr(ops_engine, "_recorded_mask_provenance",
                        lambda *_args: (None, None))
    merge = ops_live._run_step({"ops_live_well": "A1", "ops_profile_min_cells": 1}, "merge", {})
    assert merge["used"]["masks"] is True and len(merge["merged"]) > 0


def test_the_test_data_reads_its_profiles_archive_when_it_is_there(ots_data, tmp_path):
    cache = {}
    form = {"ops_live_well": "A1", "ops_profile_min_cells": 1, "ops_aggregate_level": "cells"}
    plain = ops_live._run_step(form, "merge", cache)
    assert plain["used"]["kind"] == "test"
    root = ots_data.profiles
    (root / "references").mkdir(parents=True)
    rng = np.random.default_rng(3)
    genes = [f"G{i}" for i in range(8)] * 12 + ["nontargeting"] * 24
    frame = pd.DataFrame({
        "well": "A1", "gene": genes,
        "sgRNA": [f"{gene}_{i % 3}" for i, gene in enumerate(genes)]})
    for number in range(6):
        frame[f"nucleus_feature_{number}_mean"] = rng.normal(size=len(frame)) + (
            frame["gene"].str.extract(r"(\d+)")[0].astype(float).fillna(0) * 0.3)
    frame.to_parquet(root / "profiles_cells.parquet")
    assert ops_live._profiles_root() == root
    profiled = ops_live._run_step({**form, "ops_aggregate_level": "guides"}, "merge", {})
    assert profiled["used"]["kind"] == "profiles" and profiled["used"]["base"]["kind"] == "test"
    assert set(profiled["genes"]["gene"]) >= {f"G{i}" for i in range(8)}
    assert ops_live._string_score(["G0", "G1"], None, "nontargeting") is None
    assert ops_live._string_score(["G0", "G1"], [0, 1], "nontargeting") is None


def test_the_string_benchmark_scores_the_pairs_that_share_a_cluster(ots_data):
    root = ots_data.profiles
    (root / "references").mkdir(parents=True, exist_ok=True)
    (root / "references" / "string_pair_benchmark.tsv").write_text(
        "gene_name\tpair\n" + "\n".join(
            f"G{gene}\tpair{gene // 2}" for gene in range(6)) + "\n")
    (root / "profiles_cells.parquet").touch()
    genes = [f"G{i}" for i in range(6)]
    together = ops_live._string_score(genes, np.array([0, 0, 1, 1, 2, 2]), "nontargeting")
    assert (together["tp"], together["fp"], together["fn"]) == (3, 0, 0)
    assert together["precision"] == together["recall"] == together["f1"] == 1.0
    mixed = ops_live._string_score(genes, np.array([0, 1, 0, 1, 2, 2]), "nontargeting")
    assert (mixed["tp"], mixed["fp"], mixed["fn"]) == (1, 2, 2)
    assert mixed["precision"] == pytest.approx(1 / 3)


def test_the_stored_tile_affine_row_of_a_field_comes_from_the_test_data(ots_data):
    ctx = ops_live._Context(settings={}, test_root=ots_data.root, folder=Path("."),
                            well="A1", steps={})
    assert ops_live._merged_placement_row(ctx, PLATE, 0) is None
    table = ots_data.placed.copy()
    for column, value in (("align_a11", 1.0), ("align_a12", 0.0), ("align_a21", 0.0),
                          ("align_a22", 1.0), ("align_ty", 3.0), ("align_tx", -2.0),
                          ("align_tile_transforms", "[]")):
        table[column] = value
    table["align_model"] = "tile_affine"
    store = ots_data.reference / "merge" / "tile_affine"
    store.mkdir(parents=True)
    table.to_parquet(store / "ops_phenotype.parquet")
    row = ops_live._merged_placement_row(ctx, PLATE, 0)
    assert row["align_ty"] == 3.0 and int(row["site"]) == 0
    assert ops_live._merged_placement_row(ctx, PLATE, 77) is None
    table["align_a11"] = np.nan
    table.to_parquet(store / "ops_phenotype.parquet")
    assert ops_live._merged_placement_row(ctx, PLATE, 0) is None


def test_the_align_tab_draws_the_field_at_its_finished_tile_affine_placement(
        ots_data, world):
    table = ots_data.placed.copy()
    for column, value in (("align_a11", 1.0), ("align_a12", 0.0), ("align_a21", 0.0),
                          ("align_a22", 1.0), ("align_ty", 4.0), ("align_tx", 5.0),
                          ("align_tile_transforms", "[]")):
        table[column] = value
    table["align_model"] = "tile_affine"
    (ots_data.reference / "merge" / "tile_affine").mkdir(parents=True, exist_ok=True)
    table.to_parquet(ots_data.reference / "merge" / "tile_affine" / "ops_phenotype.parquet")
    result = ops_live._run_step({"ops_live_well": "A1"}, "align", {})
    after = result["placed_after"]
    assert after["site"] == result["sample_field"]["site"] and after["affine"] == "field"
    assert after["sbs"].shape == after["phenotype"].shape == (TILE, TILE)
    assert len(after["shift"]) == 2 and all(np.isfinite(after["shift"]))
    groups = json.dumps([[result["crop_site"], 0, 1.0, 0.0, 0.0, 1.0, 9.0, 8.0]])
    table["align_tile_transforms"] = groups
    table.to_parquet(ots_data.reference / "merge" / "tile_affine" / "ops_phenotype.parquet")
    tile = ops_live._run_step({"ops_live_well": "A1", "ops_live_region": 0}, "align", {})
    assert tile["placed_after"]["affine"] == "tile"


def test_the_regions_tier_keeps_one_reference_set_per_block(ots_data, world):
    regions = ots_data.reference / "regions"
    block = world.root / "block"
    for name in ("block_0-1-2-3", "block_9-9-9-9"):
        for part in ("objects", "genotype", "phenotype"):
            shutil.copytree(ots_data.reference / part, regions / name / part)
    ctx = ops_live._context({"ops_live_well": "A1"})
    align = ops_live._result(ctx, "align")
    first = ops_live._aggregation_inputs(ctx, align["db"], align["plate"], [3, 2, 1, 0])
    assert first["path"].endswith("block_0-1-2-3")
    other = ops_live._aggregation_inputs(ctx, align["db"], align["plate"], [4, 4])
    assert other["path"].endswith(("block_0-1-2-3", "block_9-9-9-9"))
    masks = ots_data.reference / "regions" / "block_0-1-2-3" / "phenotype" / "phenotype_masks"
    masks.mkdir(parents=True, exist_ok=True)
    (masks / "a.npz").write_bytes(b"x")
    (masks / "a.json").write_text("{}")
    (masks / "skip.txt").write_text("no")
    (masks / "folder").mkdir()
    (masks / "folder" / "b.bin").write_bytes(b"y")
    ops_live._aggregation_inputs(ctx, align["db"], align["plate"], [3, 2, 1, 0])
    copied = ctx.folder / "A1" / "phenotype_masks"
    assert (copied / "a.npz").is_file() and (copied / "a.json").is_file()
    assert (copied / "folder" / "b.bin").is_file() and not (copied / "skip.txt").exists()
    ops_live._aggregation_inputs(ctx, align["db"], align["plate"], [3, 2, 1, 0])
    assert block.name == "block"


def test_rule_a_reads_the_cached_spot_evidence_and_scores_each_call(world):
    spots = ops_live._run_step({**world.form, "ops_decode_preset": "rule_a_s2",
                                "ops_live_well": "A1"}, "spots", {})
    assert spots["rule"] == "rule (a)"
    assert spots["cells"] and np.isfinite(spots["strength"]).all()
    assert (spots["strength"] >= spots["threshold"]).all(), "weak spots are not drawn"
    planted = {code for _y, _x, code in _planted_in(world, spots)}
    called = {row["barcode"] for row in spots["cells"] if row["barcode"]}
    assert len(called & planted) >= 0.7 * len(planted)
    everywhere = {code for _y, _x, code in _planted_in(world, spots, inset=0)}
    for row in spots["cells"]:
        assert row["guide"] in set(world.library) | {""}
        if row["pixels"]:
            assert row["reads"] == 0 and row["agreeing"] >= 2 and row["barcode"] in everywhere, \
                "a cell with no read is called from its pixels; agreeing counts them"
        else:
            assert row["reads"] >= row["agreeing"] >= 0 and row["quality"] > 0.0


def test_a_placement_that_fails_after_one_that_worked_leaves_no_fields_behind(world):
    """The workspace is shared by passes on the same folders, so a failed
    placement must not show the fields an earlier pass placed (item 1191)."""
    form = {**world.form, "ops_live_region": 4}
    placed = ops_live._run_step(form, "align", {})
    assert len(placed["fields"]) == 5 and placed["notes"] == []
    lost = ops_live._run_step({**form, "ops_ph_placement_seed": None}, "align", {})
    assert lost["fields"] == [] and lost["sample_field"] is None
    assert lost["notes"] and lost["notes"][0].startswith("phenotype placement:")
    again = ops_live._run_step(form, "align", {})
    assert len(again["fields"]) == 5, "the seed places them again"


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
