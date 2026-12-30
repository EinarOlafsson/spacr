"""Item 1227: every number an OPS Live tab shows is the number a plain OPS run writes.

A plain run of all phases, stitch to aggregate, is made on the sample the preview
shows (the same sequencing tiles of the synthetic well of
``tests/test_ops_live_functional_1191.py``, the same settings). Each tab is then
run on the same form and compared with the tables of that run: tile and field
placements and cycle shifts, the call of every nucleus, the masks and every
measured feature of every cell, the merge links, distances and gene table, the
clusters of the genes and the roles of the clusters. Values are compared exactly,
floating-point columns to a relative 1e-6.

What this does not cover: the Cellpose networks are replaced by a threshold on
the planted discs, on both sides, so the test says that the preview hands the
segmenter the same pixels and treats its masks the same way, not that Cellpose
gives one answer on a crop and on a whole field. The auto threshold mode tunes
over a well and has no counterpart on a crop
(:func:`test_a_crop_is_decoded_at_the_entered_thresholds_and_the_tab_says_so`).
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("tifffile")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_clusters, ops_cycles, ops_engine, ops_live  # noqa: E402
from spacr.ops_compose import tile_centres, tile_origin_rule, tile_origins  # noqa: E402
from spacr.ops_settings import ops_setting  # noqa: E402
from tests.test_ops_live_functional_1191 import PLATE, TILE, world  # noqa: E402,F401
from tests.test_ops_live_functional_1191 import offline_voyager3  # noqa: E402,F401
from tests.test_voyager3_973 import fake_uniprot  # noqa: E402,F401

PHASES = ("stitch", "phenotype", "objects", "decode", "ph_segment", "ph_measure",
          "ph_masks", "merge", "aggregate")

#: Read calling settings: the plain vote, the vote on raw strings, the item-873
#: rules, and those rules with the reads given to SBS cells.
DECODES = {
    "mapped": {},
    "mapped, one mismatch, weak reads": {"ops_read_mismatches": 1, "ops_read_threshold": 40.0,
                                         "ops_footprint": 20.0},
    "agree": {"ops_cell_rule": "agree"},
    "rule (a)": {"ops_decode_preset": "rule_a_s2", "ops_decoy_library_k": 2,
                 "ops_decoys_declared_off": False},
    "rule (a), SBS cells": {"ops_decode_preset": "rule_a_s2",
                            "ops_sbs_cell_method": "watershed",
                            "ops_read_assignment": "cell_mask"},
}


def _numbers_equal(run, live, columns=None, rtol=1e-6):
    """Every shared column of two frames in one row order holds the same values."""
    assert len(run) == len(live)
    columns = [c for c in run.columns if c in live.columns] if columns is None else columns
    differ = []
    for column in columns:
        a, b = run[column], live[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.allclose(a.astype(float), b.astype(float), rtol=rtol, atol=1e-9,
                               equal_nan=True)
        else:
            same = a.astype(str).tolist() == b.astype(str).tolist()
        if not same:
            differ.append(column)
    assert not differ, f"{len(differ)} of {len(columns)} columns differ: {differ[:8]}"
    return len(columns)


class Plain:
    """A plain run on the sample of the preview, and what its decode registered."""


@pytest.fixture(scope="module")
def plain(world):
    """Every phase of a plain run on the sequencing tiles the preview stitches."""
    out = Plain()
    out.block = ops_live._run_step(dict(world.form), "align", {})["block"]
    out.root = world.root / "plain"
    out.settings = {**world.base, "dst_root": str(out.root),
                    "ops_sites": ",".join(str(site) for site in out.block)}
    out.shifts = {}
    align, decode = ops_cycles.align_field, ops_engine._decode_field

    def recorded(*args, **kwargs):
        """The registration of a field, kept for the comparison."""
        out.last = align(*args, **kwargs)
        return out.last

    def decoded(task):
        """The decode of a field, its registration filed under its site."""
        result = decode(task)
        out.shifts[int(task["site"])] = out.last
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ops_cycles, "align_field", recorded)
        patch.setattr(ops_engine, "_decode_field", decoded)
        out.report = ops_engine.run_ops(out.settings, phases=PHASES, library=world.library)
    out.db = str(out.report["db"])
    out.form = {**world.form, "dst_root": str(out.root)}
    out.cache = {}
    return out


def _table(db, name):
    """One table of the well, from a run or a preview workspace."""
    return ops_live._rows(db, name, PLATE, "A1")


def test_the_align_tab_shows_the_placements_and_cycle_shifts_of_the_run(plain):
    live = ops_live._run_step(plain.form, "align", plain.cache)
    geometry = _table(plain.db, "ops_geometry")
    geometry = geometry[geometry["cycle"] == live["reference"]]
    rule = tile_origin_rule(ops_setting(plain.settings, "ops_tile_origin"))
    placed = tile_origins({int(r.site): (float(r.y), float(r.x))
                           for r in geometry.itertuples()}, rule)
    assert live["tiles"] == placed and len(placed) == 4
    fields = _table(plain.db, "ops_phenotype").set_index("site")
    assert {f["site"] for f in live["fields"]} == set(fields.index)
    for field in live["fields"]:
        row = fields.loc[field["site"]]
        assert field["centre"] == (row["centre_y"], row["centre_x"])
        assert (field["scale"], field["rotation"]) == (row["scale"], row["rotation_deg"])
    assert live["crop"][2] == TILE, "the crop is the whole tile, so the registration is the run's"
    run = plain.shifts[live["crop_site"]]
    assert live["cycle_shifts"] == {int(k): tuple(v) for k, v in run.cycle_shifts.items()}
    assert (live["kept"], live["refused"]) == (list(run.kept), list(run.refused))


def test_a_cycle_that_moved_is_shown_with_the_shift_the_decode_finds(plain, world, tmp_path):
    """Cycle 3 of every tile moved by 4 rows and -3 columns."""
    import tifffile

    raw = tmp_path / "raw"
    shutil.copytree(world.raw, raw)
    for path in sorted((raw / "c3").glob("*.tif")):
        tifffile.imwrite(path, np.roll(tifffile.imread(path), (4, -3), axis=(-2, -1)))
    live = ops_live._run_step({**plain.form, "genotype_source": str(raw),
                               "phenotype_source": None}, "align", {})
    files = ops_live._sbs_index(ops_live._context({**plain.form, "genotype_source": str(raw)}))[0]
    channels = ops_engine._base_channels(plain.settings)
    planes = {}
    for cycle in files:
        sources = ops_engine._plane_sources(files[cycle][live["crop_site"]])
        planes[cycle] = [ops_engine._read_plane(sources[name], []) for name in channels]
    task = ops_live._decode_options(plain.settings, world.library)["task"]
    run = ops_cycles.align_field(planes, reference=live["reference"], gpu=False,
                                 channel_mode=task["channel_mode"], **task["registration"])
    assert live["cycle_shifts"] == {int(k): tuple(v) for k, v in run.cycle_shifts.items()}
    assert np.abs(live["cycle_shifts"][3]).tolist() == [4, 3]


def _nuclei_of_the_tile(plain, live, inset=24):
    """The nuclei of the run the crop holds whole: ``live label -> object_id``.

    A nucleus cut by the crop border is another object in the crop, and one
    nearer another tile is decoded from that tile in the run; both are left out.
    """
    from spacr.ops_compose import well_to_tile

    geometry = _table(plain.db, "ops_geometry")
    geometry = geometry[geometry["cycle"] == geometry["cycle"].min()]
    rule = tile_origin_rule(ops_setting(plain.settings, "ops_tile_origin"))
    placed = {int(r.site): (float(r.y), float(r.x)) for r in geometry.itertuples()}
    sites = sorted(placed)
    centres = tile_centres([placed[s] for s in sites], (TILE, TILE), rule)
    objects = _table(plain.db, "ops_objects")
    points = objects[["centroid_y", "centroid_x"]].to_numpy(float)
    nearest = np.array(sites)[np.argmin(
        np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)]
    row, column, size = live["crop"]
    local = well_to_tile(points, placed[live["site"]], rule) - (row, column)
    whole = ((local > inset) & (local < size - inset)).all(axis=1) & (nearest == live["site"])
    found = {}
    for point, object_id in zip(local[whole], objects["object_id"][whole]):
        away = np.linalg.norm(live["centroids"] - point, axis=1)
        assert away.min() < 1.0, "a nucleus of the run is a nucleus of the crop"
        found[int(live["ids"][int(np.argmin(away))])] = int(object_id)
    return found


@pytest.mark.parametrize("name", list(DECODES))
def test_the_spots_tab_calls_every_nucleus_as_the_run_does(plain, world, tmp_path, name):
    extra = DECODES[name]
    run = tmp_path / "run"
    shutil.copytree(plain.root, run)
    settings = {**plain.settings, **extra, "dst_root": str(run)}
    report = ops_engine.run_ops(settings, phases=("decode",), library=world.library)
    assert report["wells"]["A1"]["decode"]["fields_decoded"] == 4
    calls = _table(str(report["db"]), "ops_barcodes").set_index("object_id")
    live = ops_live._run_step({**plain.form, **extra, "dst_root": str(run)}, "spots",
                              dict(plain.cache))
    assert live["rule"] == name.split(",")[0]
    nuclei = _nuclei_of_the_tile(plain, live)
    assert len(nuclei) >= 5
    shown = {cell["object_id"]: cell for cell in live["cells"] if not cell["decoy"]}
    called = 0
    for label, object_id in nuclei.items():
        assert (label in shown) == (object_id in calls.index), (label, object_id)
        if label not in shown:
            continue
        called += 1
        cell, row = shown[label], calls.loc[object_id]
        assert (cell["guide"], cell["barcode"]) == (row["mapped_guide"], row["barcode"])
        assert (cell["reads"], cell["agreeing"]) == (row["n_reads"], row["n_agreeing"])
        assert cell["fraction"] == pytest.approx(row["fraction"], abs=1e-6)
        assert cell["quality"] == pytest.approx(row["quality"], abs=1e-6, nan_ok=True)
        assert cell["pixels"] == (row["call_source"] == "pixel_fallback")
        assert live["n_cycles"] == row["n_cycles"]
    assert called >= 5, "the comparison is of real calls"


def test_the_reads_the_spots_tab_draws_are_the_reads_of_the_run(plain, world, tmp_path):
    """Position, bases and quality of every read, against ``ops_reads``."""
    run = tmp_path / "run"
    shutil.copytree(plain.root, run)
    settings = {**plain.settings, "dst_root": str(run), "ops_store_reads": True}
    report = ops_engine.run_ops(settings, phases=("decode",), library=world.library)
    live = ops_live._run_step(plain.form, "spots", dict(plain.cache))
    align = ops_live._run_step(plain.form, "align", plain.cache)
    nuclei = _nuclei_of_the_tile(plain, live)
    reads = _table(str(report["db"]), "ops_reads")
    reads = reads[(reads["site"] == live["site"]) & reads["object_id"].isin(nuclei.values())]
    top, left = align["tiles"][live["site"]]
    held = {}
    for _id, group in reads.sort_values("cycle").groupby("read_id"):
        first = group.iloc[0]
        held[(round(first["y"] - top), round(first["x"] - left))] = (
            "".join(group["base"]), group["quality"].min())
    drawn = {(int(y), int(x)): (code, quality) for (y, x), code, quality in zip(
        live["peaks"] + live["crop"][:2], live["reads"], live["read_quality"])}
    assert len(held) >= 10
    for place, (code, quality) in held.items():
        assert drawn[place][0] == code
        assert drawn[place][1] == pytest.approx(quality, abs=1e-6)


def test_a_crop_is_decoded_at_the_entered_thresholds_and_the_tab_says_so(plain):
    from spacr.qt.widgets.ops_live_preview import _draw_spots, _theme_colours

    form = {**plain.form, "ops_decode_threshold_mode": "auto", "ops_read_threshold": 123.0}
    live = ops_live._run_step(form, "spots", dict(plain.cache))
    assert live["threshold"] == 123.0 and live["mode"] == "auto"
    assert "ops_decode_threshold_mode auto" in _draw_spots(live, _theme_colours())["sample"]
    manual = ops_live._run_step(plain.form, "spots", dict(plain.cache))
    assert "ops_decode_threshold_mode" not in _draw_spots(manual, _theme_colours())["sample"]


def _run_cells(root):
    """The per-cell phenotype table of a run."""
    return pd.read_parquet(ops_engine._ph_cells_path(str(root), "A1"))


@pytest.mark.parametrize("extra", [
    {},
    {"ops_ph_extra_nuclei": "keep_all"},
    {"ops_ph_organelle_channel": "A594", "ops_ph_organelle_method": "otsu"},
    {"ops_ph_profile_features": "profiling", "ops_ph_feature_definitions": 1},
], ids=["as entered", "keep_all", "organelles", "profiling features"])
def test_the_objects_tab_measures_every_cell_as_the_run_does(plain, world, tmp_path, extra):
    if extra:
        run = tmp_path / "run"
        settings = {**plain.settings, **extra, "dst_root": str(run)}
        ops_engine.run_ops(settings, phases=PHASES[:-1], library=world.library)
    else:
        run = plain.root
    live = ops_live._run_step({**plain.form, **extra, "dst_root": str(run)}, "objects",
                              dict(plain.cache))
    whole = [part for part in live["parts"] if part["window"] == (0, 0, TILE, TILE)]
    assert whole, "the field over the crop tile is shown whole"
    part = whole[0]
    cells = _run_cells(run)
    cells = cells[cells["site"] == part["site"]].reset_index(drop=True)
    assert len(cells) >= 8
    shared = _numbers_equal(cells, part["table"].reset_index(drop=True))
    assert shared > 300, "every feature is compared"
    assert not set(cells.columns) - set(part["table"].columns) - {
        "plate", "well", "secondary_partial", "secondary_coverage"}


def test_a_cell_away_from_the_crop_border_is_the_cell_of_the_run(plain):
    """A field the crop covers in part: the cells it holds whole have the area,
    the intensities and the field position the run gives them."""
    live = ops_live._run_step(plain.form, "objects", plain.cache)
    cells = _run_cells(plain.root)
    checked = 0
    for part in live["parts"]:
        top, left, height, width = part["window"]
        if (height, width) == (TILE, TILE):
            continue
        run = cells[cells["site"] == part["site"]]
        assert part["table"]["centroid_row"].between(top, top + height).all()
        assert part["table"]["centroid_col"].between(left, left + width).all()
        for row in part["table"].to_dict("records"):
            y, x = row["centroid_row"] - top, row["centroid_col"] - left
            if min(y, x, height - y, width - x) < 24:
                continue
            away = np.hypot(run["centroid_row"] - row["centroid_row"],
                            run["centroid_col"] - row["centroid_col"])
            twin = run.iloc[int(np.argmin(away))]
            assert away.min() < 1e-6
            for column in ("cell_area", "nucleus_area", "cell_dapi_mean_intensity",
                           "nucleus_a594_mean_intensity"):
                assert row[column] == pytest.approx(twin[column], rel=1e-6), column
            checked += 1
    assert checked >= 3


def test_the_objects_tab_divides_by_the_flat_field_maps_a_run_divides_by(plain, world, tmp_path,
                                                                         monkeypatch):
    """With maps on the form, crops are corrected by the part of the map under them."""
    maps = {name: np.linspace(0.6, 1.4, TILE * TILE, dtype=np.float32).reshape(TILE, TILE)
            for name in ("DAPI", "GFP", "A594", "AF750")}
    offsets = {name: 100.0 for name in maps}
    monkeypatch.setattr(ops_engine, "_ph_flat_planes",
                        lambda folder, channels, shape: (maps, offsets, None))
    form = {**plain.form, "ops_flatfield": "exact", "ops_flatfield_maps": str(tmp_path)}
    live = ops_live._run_step(form, "objects", dict(plain.cache))
    raw = ops_live._run_step(plain.form, "objects", plain.cache)
    assert live["uncorrected"] is False
    from spacr.ops_flatfield import correct_field

    files = ops_live._ph_index(ops_live._context(plain.form))
    for part, plainly in zip(live["parts"], raw["parts"]):
        top, left, height, width = part["window"]
        whole = correct_field(ops_engine._ph_read_field(
            files[part["site"]], live["channels"], []), maps, offsets, live["channels"])
        crop = whole[top:top + height, left:left + width]
        table = part["table"]
        for label, mean in zip(table["label"], table["cell_a594_mean_intensity"]):
            assert mean == pytest.approx(
                crop[..., live["channels"].index("A594")][part["cells"] == label].mean(), rel=1e-5)
        assert not np.allclose(table["cell_a594_mean_intensity"],
                               plainly["table"]["cell_a594_mean_intensity"])


def test_a_crop_measured_without_the_maps_a_run_needs_says_so(plain, tmp_path):
    from spacr.qt.widgets.ops_live_preview import _draw_objects, _theme_colours

    form = {**plain.form, "ops_flatfield": "exact", "ops_flatfield_maps": str(tmp_path)}
    live = ops_live._run_step(form, "objects", dict(plain.cache))
    assert live["uncorrected"] is True
    assert str(tmp_path) in _draw_objects(live, _theme_colours())["sample"]
    plainly = ops_live._run_step(plain.form, "objects", plain.cache)
    assert "flat-field" not in _draw_objects(plainly, _theme_colours())["sample"]


def _by_cell(frame):
    """Rows in field and label order."""
    return frame.sort_values(["site", "label"]).reset_index(drop=True)


def test_the_merge_tab_links_and_reduces_the_cells_as_the_run_does(plain):
    from spacr.qt.widgets.ops_live_preview import _draw_merge, _theme_colours

    live = ops_live._run_step(plain.form, "merge", plain.cache)
    links = _by_cell(_table(plain.db, "ops_merge"))
    assert len(links) >= 20
    _numbers_equal(links, _by_cell(live["merged"]))
    outputs = plain.report["aggregate"]["outputs"]
    for name in ("genes", "guides"):
        table = ops_engine.read_ops_output(outputs, name)
        assert len(table) >= 5
        assert _numbers_equal(table, live[name]) > 100
        assert list(table.columns) == list(live[name].columns)
    cells = _run_cells(plain.root)
    report = plain.report["wells"]["A1"]["merge"]
    assert (live["report"]["merged"], live["report"]["cells"]) == (
        report["merged"], report["cells"])
    placed = {f["site"] for f in ops_live._run_step(plain.form, "align", plain.cache)["fields"]}
    assert {f["site"]: (f["cells"], f["matched"]) for f in live["per_field"]} == {
        int(site): (int((cells["site"] == site).sum()), int((links["site"] == site).sum()))
        for site in placed}
    drawn = _draw_merge(live, _theme_colours())
    distances = next(g for g in drawn["graphs"] if "distance" in g.get("x_label", "").lower())
    counts, _edges = np.histogram(links["distance"], bins=30)
    assert distances["heights"].tolist() == counts.tolist()


def test_the_map_of_matched_cells_is_drawn_where_the_merge_placed_them(plain, world, tmp_path,
                                                                       monkeypatch):
    """A placement seed 2 px off, which the merge corrects: the drawn cells sit at the
    stored matching distance from their nuclei, not 2 px beside them. The fields of
    this well hold 10 to 15 cells, so the refinement is asked to accept 5."""
    import json

    from spacr import ops_merge

    monkeypatch.setitem(ops_merge.refine_field_transform.__kwdefaults__, "min_inliers", 5)
    seed = json.loads(world.seed.read_text())
    seed["raster"]["origin"] = [seed["raster"]["origin"][0] + 2.0, seed["raster"]["origin"][1]]
    moved = tmp_path / "seed.json"
    moved.write_text(json.dumps(seed))
    for model in ("tile_affine", "similarity"):
        live = ops_live._run_step({**plain.form, "ops_ph_placement_seed": str(moved),
                                   "ops_align_model": model, "ops_live_region": 3},
                                  "merge", {})
        joined = live["cells"].merge(live["merged"], on=["site", "label"]).merge(
            live["objects"][["object_id", "centroid_y", "centroid_x"]], on="object_id")
        assert len(joined) >= 20
        drawn = np.hypot(joined["y"] - joined["centroid_y"], joined["x"] - joined["centroid_x"])
        np.testing.assert_allclose(drawn, joined["distance"], atol=1e-6)
        assert np.median(drawn) < 1.0


def test_the_merge_tab_reads_only_the_well_it_shows(plain):
    """``ops_pool_wells`` names wells of the plate the sample does not hold."""
    live = ops_live._run_step({**plain.form, "ops_pool_wells": "A1,B2"}, "merge",
                              dict(plain.cache))
    assert live["aggregate"]["genes"] == plain.report["aggregate"]["genes"]


def _profiles(n_genes=60, n_guides=4, n_controls=14, n_features=24):
    """A gene and a guide table with groups, some genes at and below the cell floor."""
    rng = np.random.default_rng(3)
    features = [f"cell_f{i}" for i in range(n_features)]
    groups = rng.normal(0, 2.0, (6, n_features))
    rows = []
    for g in range(n_genes):
        for k in range(n_guides):
            rows.append([f"GENE{g}_{k}", f"GENE{g}", int(rng.integers(20, 60)),
                         *(groups[g % 6] + rng.normal(0, 0.6, n_features))])
    for k in range(n_controls):
        rows.append([f"nt_{k}", "nontargeting", int(rng.integers(20, 60)),
                     *rng.normal(0, 0.6, n_features)])
    guides = pd.DataFrame(rows, columns=["guide", "gene", "n_cells", *features])
    genes = guides.groupby("gene", as_index=False).agg(
        {"n_cells": "sum", **{f: "median" for f in features}})
    genes.loc[genes["gene"] == "GENE7", "n_cells"] = 10
    genes.loc[genes["gene"] == "GENE8", "n_cells"] = 4
    return genes, guides, features


@pytest.fixture()
def benchmark(tmp_path):
    """The clusters the aggregate phase writes for one profile table."""
    pytest.importorskip("leidenalg", reason="the clustering extra (spacr[clustering])")
    pytest.importorskip("phate")
    genes, guides, features = _profiles()
    names = [g for g in genes["gene"] if g != "nontargeting"]
    for name in ("corum", "kegg"):
        pd.DataFrame({"gene_name": names, "group": [f"G{int(g[4:]) % 6}" for g in names]}
                     ).to_csv(tmp_path / f"{name}.tsv", sep="\t", index=False)
    pd.DataFrame({"gene_name": names, "pair": [f"P{i // 2}" for i in range(len(names))]}
                 ).to_csv(tmp_path / "string.tsv", sep="\t", index=False)
    settings = {"ops_cluster_resolutions": "1.0,2.0", "ops_cluster_seed": 5,
                "ops_profile_min_cells": 10, "ops_cluster_target_clusters": 6,
                **{f"ops_benchmark_{n}": str(tmp_path / f"{n}.tsv")
                   for n in ("corum", "kegg", "string")}}
    summary = ops_clusters._aggregate_benchmark(guides, genes, features, settings,
                                                str(tmp_path), "p")
    return genes, guides, settings, pd.read_csv(summary["outputs"]["cluster_assignments"]), summary


@pytest.fixture()
def clustered(benchmark, plain, monkeypatch):
    """The Clustering tab on the tables the benchmark clustered."""
    genes, guides, settings, _run, _summary = benchmark
    monkeypatch.setitem(ops_live._RUNNERS, "align", lambda ctx, cancelled=None: {})
    monkeypatch.setitem(ops_live._RUNNERS, "merge", lambda ctx, cancelled=None: {
        "genes": genes, "guides": guides, "clustered": None})
    cache = {}
    return ops_live._run_step({**plain.form, **settings}, "cluster", cache), cache, settings


def test_the_clustering_tab_shows_the_clusters_of_the_aggregate_phase(benchmark, clustered):
    _genes, _guides, _settings, run, summary = benchmark
    live, _cache, _form = clustered
    column = next(c for c in run.columns if c.startswith("leiden_r1"))
    wanted = run[~run["gene"].str.startswith("nontargeting")]
    assert live["genes"] == wanted["gene"].tolist()
    assert "GENE7" not in live["genes"], "a gene at the floor is left out, as in the run"
    assert live["n_cells"] == wanted["n_cells"].tolist()
    assert live["labels"].tolist() == wanted[column].tolist()
    assert len(set(live["labels"])) > 1 and live["seed"] == 5
    assert (live["n_components"], live["n_features"]) == (summary["pcs"],
                                                          summary["features_used"])


def test_the_share_of_genes_kept_is_counted_as_the_run_filters_them(benchmark):
    from spacr.qt.widgets.ops_live_preview import _draw_merge, _theme_colours

    genes, guides, _settings, _run, _summary = benchmark
    drawn = _draw_merge({"genes": genes, "guides": guides, "cells": None, "merged": None,
                         "objects": None, "per_field": []}, _theme_colours())
    line = next(g for g in drawn["graphs"] if "ops_profile_min_cells" in g.get("x_label", ""))
    _name, floors, share, _colour = line["series"][0]
    rows = ops_clusters.benchmark_rows(genes, guides, [], min_cells=10)
    kept = int((~rows["gene"].str.startswith("nontargeting")).sum())
    assert share[list(floors).index(10.0)] == pytest.approx(100.0 * kept / 60)


def test_the_voyager3_tab_names_the_clusters_as_the_run_does(benchmark, clustered, plain, tmp_path,
                                                             offline_voyager3):
    from spacr.tabular import read_table
    from spacr.voyager3 import run_voyager3

    _genes, _guides, _settings, run, _summary = benchmark
    live, cache, settings = clustered
    column = next(c for c in run.columns if c.startswith("leiden_r1"))
    wanted = run[~run["gene"].str.startswith("nontargeting")]
    table = tmp_path / "clusters.csv"
    wanted[["gene", column]].rename(columns={column: "cluster"}).to_csv(table, index=False)
    form = {**plain.form, **settings, "ops_live_voyager3_clusters": 0}
    shown = ops_live._run_step(form, "voyager3", cache)
    ran = run_voyager3({**plain.settings, **settings, "ops_voyager3_clusters": str(table),
                        "ops_voyager3_cluster_column": "cluster"},
                       report=lambda text: None, out_dir=str(tmp_path / "out"))
    assert shown["annotated"] == shown["total_clusters"] >= 2
    for name in ("clusters", "candidates"):
        written = read_table(ran["outputs"][name], canonicalise=False, report=None)
        assert list(written.columns) == list(shown[name].columns)
        key = [c for c in ("kind", "cluster", "gene") if c in written.columns]
        _numbers_equal(written.sort_values(key).reset_index(drop=True),
                       shown[name].sort_values(key).reset_index(drop=True))
