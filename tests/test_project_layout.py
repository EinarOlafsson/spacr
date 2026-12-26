"""spacr.project_layout: one place decides every path of a project (1.6.0.1, stage 1).

The v1 layout must resolve to the paths spaCR used before this module, so no
output changes; a v2 project (``images/`` holding a v2 store) resolves to
``images/`` and ``cache/``; ``images/<plate>.ome.zarr`` of the older Measure
layout is not read as v2; ``spacr store reorganize --dry-run`` prints the
plan and moves nothing; and no module may add a new layout folder join
outside ``project_layout.py``.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import pytest

from spacr import project_layout as pl
from spacr.project_layout import Layout

ROOT = Path(__file__).resolve().parents[1]


def _v1(tmp_path):
    project = tmp_path / "run"
    (project / "fov.ome.zarr").mkdir(parents=True)
    return project


def _v2(tmp_path):
    project = tmp_path / "run"
    (project / "images" / "fov.ome.zarr").mkdir(parents=True)
    return project


def test_empty_and_v1_projects_resolve_to_the_paths_used_before(tmp_path):
    from spacr import ops_engine as oe
    from spacr.image_store import _merged_store_path
    from spacr.ops_field_cache import cache_location
    from spacr.ops_field_store import plate_store_path

    for project in (tmp_path / "new", _v1(tmp_path)):
        p = str(project)
        db = os.path.join(p, "measurements.db")
        assert Layout.of(p).version == pl.V1
        assert str(_merged_store_path(p)) == os.path.join(p, "fov.ome.zarr")
        assert plate_store_path(p) == os.path.join(p, "fov.ome.zarr")
        assert cache_location(os.path.join(p, "A1", "decode_cache")) == (
            os.path.join(p, "decode_cache.zarr"), "A1")
        assert oe._ph_flat_folder({}, p) == os.path.join(p, "flatfield")
        assert oe._ph_flat_folder({"ops_flatfield_maps": "/x"}, p) == "/x"
        assert oe._sbs_cells_folder(db) == os.path.join(p, "sbs")
        assert oe._objects_raw_folder_in(p) == os.path.join(p, "sbs_masks")
        assert oe._objects_raw_store(db, "P1") == os.path.join(p, "sbs_masks", "P1.ome.zarr")
        assert str(_merged_store_path(oe._sbs_cells_folder(db))) == os.path.join(
            p, "sbs", "fov.ome.zarr")


def test_results_folder_and_crop_default_unchanged_in_v1(tmp_path):
    from spacr.crop_store import _CROP_ROOTS
    from spacr.ops_decode import results_folder

    project = _v1(tmp_path)
    assert results_folder(str(project / "measurements.db"), "ops_decode") == str(
        project / "results" / "ops_decode")
    assert _CROP_ROOTS[0] == ("crop.ome.zarr", "")
    assert ("images/crops.ome.zarr", "") in _CROP_ROOTS


def test_v2_project_resolves_to_images_measurements_and_cache(tmp_path):
    from spacr import ops_engine as oe
    from spacr.image_store import _merged_store_path
    from spacr.ops_decode import results_folder
    from spacr.ops_field_cache import cache_location
    from spacr.ops_field_store import plate_store_path

    project = _v2(tmp_path)
    p = str(project)
    db = os.path.join(p, "measurements.db")
    layout = Layout.of(p)
    assert layout.version == pl.V2
    assert str(_merged_store_path(p)) == os.path.join(p, "images", "fov.ome.zarr")
    assert plate_store_path(p) == os.path.join(p, "images", "fov.ome.zarr")
    assert cache_location(os.path.join(p, "A1", "decode_cache")) == (
        os.path.join(p, "cache", "decode.zarr"), "A1")
    assert oe._ph_flat_folder({}, p) == os.path.join(
        p, "images", "illumination.ome.zarr", "flatfield")
    sbs = os.path.join(p, "images", "sbs.ome.zarr")
    assert oe._sbs_cells_folder(db) == sbs
    assert str(_merged_store_path(oe._sbs_cells_folder(db))) == sbs
    assert oe._objects_raw_store(db, "P1") == os.path.join(
        p, "images", "labels", "sbs_windows", "P1.ome.zarr")
    assert results_folder(db, "ops_decode") == os.path.join(p, "reports", "ops_decode")
    assert layout.crop_store() == os.path.join(p, "images", "crops.ome.zarr")
    assert layout.measurements() == os.path.join(p, "measurements")
    assert layout.cache("x") == os.path.join(p, "cache", "x")
    assert Layout.of_db(os.path.join(p, "measurements", "spacr.duckdb")) == layout


def test_layout_default_and_unknown(tmp_path):
    assert Layout.of(tmp_path / "none", pl.V2).version == pl.V2
    with pytest.raises(ValueError):
        Layout.of(tmp_path, "v9")
    with pytest.raises(ValueError):
        Layout(str(tmp_path)).image_store("other")


def test_risk5_older_per_plate_images_folder_is_not_read_as_v2(tmp_path):
    """``images/<plate>.ome.zarr`` (older Measure layout) stays v1 and is read
    from its plate store; a v2 ``images/fov.ome.zarr`` is read from there."""
    from spacr import measure

    old = tmp_path / "old"
    (old / "images" / "P1.ome.zarr").mkdir(parents=True)
    (old / "merged").mkdir()
    assert Layout.of(old).version == pl.V1
    assert Layout.of(old).plate_image_store("P1") == str(old / "images" / "P1.ome.zarr")
    loader = measure._measure_plan_loader({"src": str(old / "merged")})
    assert "load_field" in loader
    new = _v2(tmp_path)
    (new / "merged").mkdir()
    assert "load_field" in measure._measure_plan_loader({"src": str(new / "merged")})
    none = tmp_path / "none"
    (none / "merged").mkdir(parents=True)
    assert measure._measure_plan_loader({"src": str(none / "merged")}) == {}


def _v1_ops_run(root):
    """A small v1 OPS run folder with every kind of entry the plan places."""
    def put(rel, data=b"x"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    put("fov.ome.zarr/zarr.json", b"{}")
    put("sbs/fov.ome.zarr/zarr.json", b"{}")
    put("sbs_masks/P1.ome.zarr/zarr.json", b"{}")
    put("crop.ome.zarr/zarr.json", b"{}")
    put("decode_cache.zarr/zarr.json", b"{}")
    put("flatfield/flat_maps.zarr/zarr.json", b"{}")
    put("flatfield/flat_info.json", b"{}")
    put("flatfield/build/A1/phenotype_masks_raw/site-1.parquet")
    put("measurements/STORE_VERSION")
    put("results/ops_report/a.png")
    put("A1/ops_report.json", b"{}")
    put("A1/phenotype_cells/site-1.parquet", b"cells")
    put("A1/phenotype_maskpass/site-1.parquet")
    put("A1/phenotype_masks/nuclei_per_cell_site-1.parquet")
    put("A1/phenotype_rescue/rescue.ome.zarr/zarr.json", b"{}")
    put("A1/phenotype_rescue/site-1.parquet")
    put("ops_phenotype_cells_A1.parquet")
    put("ops_report_P1.json", b"{}")
    put("ops_genes_P1.csv")
    put("P1_A1.ops_placement.json", b"{}")
    put("mystery.bin")
    return root


def test_move_plan_places_every_entry_and_moves_nothing(tmp_path):
    root = _v1_ops_run(tmp_path / "run")
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    rows = {r["source"]: r for r in pl.move_plan(root)}
    assert rows["fov.ome.zarr"]["target"] == "images/fov.ome.zarr"
    assert rows["sbs/fov.ome.zarr"]["target"] == "images/sbs.ome.zarr"
    assert rows["sbs_masks/P1.ome.zarr"]["target"] == "images/labels/sbs_windows/P1.ome.zarr"
    assert rows["crop.ome.zarr"]["target"] == "images/crops.ome.zarr"
    assert rows["decode_cache.zarr"]["target"] == "cache/decode.zarr"
    assert rows["flatfield/flat_maps.zarr"] == dict(
        rows["flatfield/flat_maps.zarr"],
        target="images/illumination.ome.zarr/flatfield/flat_maps.zarr", kind=pl.MOVE)
    assert rows["flatfield/build"]["kind"] == pl.CACHE_KIND
    assert rows["A1/phenotype_cells/site-1.parquet"]["target"] == "measurements/wells/A1/phenotype_cells/site-1.parquet"
    assert rows["A1/ops_report.json"]["target"] == "measurements/wells/A1/ops_report.json"
    assert rows["A1/phenotype_rescue/rescue.ome.zarr"]["target"] == "images/labels/rescue/A1.ome.zarr"
    assert rows["ops_phenotype_cells_A1.parquet"]["target"] == "measurements/run/ops_phenotype_cells_A1.parquet"
    assert rows["ops_genes_P1.csv"]["target"] == "reports/ops/ops_genes_P1.csv"
    assert rows["ops_genes_P1.csv"]["kind"] == pl.REPORT
    assert rows["results"]["target"] == "reports"
    assert rows["measurements"]["kind"] == pl.KEEP
    assert rows["mystery.bin"]["kind"] == "unplaced"
    assert all(r["md5"] and len(r["md5"]) == 32 for r in rows.values())
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*")) == before
    text = pl.format_plan(list(rows.values()))
    assert "fov.ome.zarr -> images/fov.ome.zarr" in text


@pytest.mark.usefixtures("project_moves_on")
def test_reorganize_cli_dry_run_then_move(tmp_path, capsys):
    from spacr.cli_store import main

    root = _v1_ops_run(tmp_path / "run")
    assert main(["reorganize", str(root), "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] and any(r["source"] == "fov.ome.zarr" for r in payload["plan"])
    assert (root / "fov.ome.zarr").is_dir() and not (root / "images").exists()
    staying = {r["source"] for r in payload["plan"] if r["action"] == "stay"}
    assert main(["reorganize", str(root), "--apply", "--json"]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["moved"] > 0 and not done["dry_run"]
    assert pl.Layout.of(root).version == pl.V2
    assert (root / "images" / "fov.ome.zarr").is_dir() and not (root / "fov.ome.zarr").exists()
    assert all((root / s).exists() for s in staying)
    layout = pl.Layout.of(root)
    assert os.path.isfile(os.path.join(layout.illumination(), "flat_info.json"))
    assert os.path.isfile(os.path.join(layout.illumination(), "flat_maps.zarr", "zarr.json"))
    assert (root / "images" / "sbs.ome.zarr" / "zarr.json").is_file()
    assert (root / "images" / "labels" / "sbs_windows" / "P1.ome.zarr").is_dir()
    assert (root / "images" / "labels" / "rescue" / "A1.ome.zarr").is_dir()
    assert (root / "cache" / "flatfield_build").is_dir() and (root / "reports" / "ops_report").is_dir()
    assert not any((root / n).exists() for n in ("sbs", "sbs_masks", "flatfield", "results", "A1"))
    assert (root / "measurements" / "wells" / "A1" / "phenotype_cells" / "site-1.parquet").is_file()
    assert main(["reorganize", str(root), "--apply", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["moved"] == 0


@pytest.mark.usefixtures("project_moves_on")
def test_reorganize_refuses_to_overwrite_and_moves_nothing(tmp_path):
    root = _v1_ops_run(tmp_path / "run")
    (root / "images" / "crops.ome.zarr").mkdir(parents=True)
    (root / "images" / "crops.ome.zarr" / "zarr.json").write_bytes(b"{}")
    with pytest.raises(FileExistsError):
        pl.reorganize(root, dry_run=False)
    assert (root / "fov.ome.zarr").is_dir() and (root / "crop.ome.zarr").is_dir()


#: Path joins naming a layout folder literally, per module, when
#: project_layout.py arrived. A module may lose some, never gain: new code
#: asks :class:`spacr.project_layout.Layout`.
LAYOUT_JOIN_ALLOWLIST = {
    'spacr/anndata_export/__init__.py': 2,
    'spacr/cli_store.py': 1,
    'spacr/core.py': 11,
    'spacr/cpg_full.py': 1,
    'spacr/cpg_measure.py': 1,
    'spacr/curation_queue.py': 4,
    'spacr/external_masks.py': 1,
    'spacr/gene_classes.py': 1,
    'spacr/gene_measurement_compare.py': 1,
    'spacr/host_pathogen.py': 2,
    'spacr/host_pathogen_example.py': 1,
    'spacr/hyperparam.py': 1,
    'spacr/io.py': 2,
    'spacr/measure.py': 5,
    'spacr/ml.py': 6,
    'spacr/moa_benchmark.py': 1,
    'spacr/ops_auto_genotype.py': 1,
    'spacr/ops_cluster_search.py': 2,
    'spacr/ops_clusters.py': 3,
    'spacr/ops_decode.py': 4,
    'spacr/ops_engine.py': 22,
    'spacr/ops_field_store.py': 1,
    'spacr/ops_flatfield.py': 1,
    'spacr/ops_grid_search.py': 1,
    'spacr/ops_insitu.py': 1,
    'spacr/ops_live.py': 2,
    'spacr/ops_maxproj.py': 1,
    'spacr/ops_prefix.py': 4,
    'spacr/ops_run_infra.py': 3,
    'spacr/plaque_papers.py': 3,
    'spacr/plot.py': 10,
    'spacr/power_ops.py': 1,
    'spacr/qt/screens/hyperparam.py': 1,
    'spacr/qt/screens/make_masks.py': 3,
    'spacr/qt/screens/organism_screen.py': 1,
    'spacr/qt/widgets/model_share.py': 2,
    'spacr/qt/widgets/organism_diagram.py': 1,
    'spacr/qt/widgets/picture_export.py': 2,
    'spacr/qt/widgets/qc_field_browser.py': 5,
    'spacr/refit.py': 1,
    'spacr/sequencing.py': 1,
    'spacr/store_inf_repair.py': 2,
    'spacr/submodules.py': 15,
    'spacr/timelapse.py': 3,
    'spacr/utils.py': 1,
    'spacr/validate.py': 1,
    'spacr/voyager3.py': 2
}

LAYOUT_NAMES = frozenset(['crop.ome.zarr', 'crops.ome.zarr', 'decode_cache', 'decode_cache.zarr', 'flat_maps.zarr', 'flatfield', 'fov.ome.zarr', 'images', 'phenotype_cells', 'phenotype_maskpass', 'phenotype_masks', 'phenotype_rescue', 'results', 'sbs', 'sbs_masks'])


def _layout_joins(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    count = 0
    for node in ast.walk(tree):
        args = []
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in ("os.path.join", "Path", "pathlib.Path", "_os.path.join") or name.endswith(".joinpath"):
                args = node.args
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            args = [node.right]
        count += sum(1 for a in args if isinstance(a, ast.Constant) and a.value in LAYOUT_NAMES)
    return count


def test_no_new_layout_folder_joins_outside_project_layout():
    grown = {}
    for path in sorted((ROOT / "spacr").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if "i18n_catalogs" in rel or rel == "spacr/project_layout.py":
            continue
        found = _layout_joins(path)
        if found > LAYOUT_JOIN_ALLOWLIST.get(rel, 0):
            grown[rel] = (LAYOUT_JOIN_ALLOWLIST.get(rel, 0), found)
    assert not grown, ("new layout folder joins; ask spacr.project_layout.Layout "
                       f"for the path instead: {grown}")


def test_merged_folder_is_images_merged_in_v2_and_read_in_place_in_old_projects(tmp_path):
    from spacr import project_layout as pl

    v1 = tmp_path / "v1"
    v1.mkdir()
    assert pl.merged_dir(str(v1)) == os.path.join(str(v1), "merged")
    v2 = tmp_path / "v2"
    pl.start(str(v2), {pl.LAYOUT_SETTING: pl.V2})
    assert pl.merged_dir(str(v2)) == os.path.join(str(v2), "images", "merged")
    assert pl.Layout.of(str(v2)).merged() == pl.merged_dir(str(v2))
    (v2 / "merged").mkdir()
    assert pl.merged_dir(str(v2)) == os.path.join(str(v2), "merged")


@pytest.mark.usefixtures("project_moves_on")
def test_reorganize_moves_merged_under_images(tmp_path):
    from spacr import project_layout as pl

    old = tmp_path / "old"
    (old / "merged").mkdir(parents=True)
    (old / "merged" / "p_A1_1.npy").write_bytes(b"x")
    (old / "fov.ome.zarr").mkdir()
    pl.reorganize(str(old), dry_run=False)
    assert (old / "images" / "merged" / "p_A1_1.npy").read_bytes() == b"x"
    assert not (old / "merged").exists()
    assert pl.merged_dir(str(old)) == os.path.join(str(old), "images", "merged")
