"""Item 1276: a finished OPS project gets new genotypes from its tiles and keeps everything else.

Two wells of a synthetic plate run from tile files to tables, crops and
report under the earlier call settings. ``spacr ops revote-genotypes
--from-tiles`` then decodes them again. Checked: the masks, links, ownership,
measurements, keys and crops stay byte for byte; every table equals the one a
full new run writes; a stop at each step leaves the old state or is finished
by the same command; two processes can work side by side; what is missing is
refused before anything is written.

Cellpose is replaced by a threshold on the planted discs. Everything else is
the shipped code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from spacr import ops_engine, ops_genotypes, ops_run_infra, ops_settings, store  # noqa: E402
from spacr.cli_store import ops_main                                             # noqa: E402
from spacr.ops_sbs import BASES                                                  # noqa: E402
from tests.test_ops_live_functional_1191 import (_DiscModel, _seed_from,         # noqa: E402
                                                 _write_phenotype)
from tests.test_the_ops_engine_runs_a_well_end_to_end import (                   # noqa: E402
    CHANNEL_OFFSET, CYCLES, OVERLAP, TILE, _plate)

SPACR_TEST_LAYOUT = "v1"  # the finished projects this is for have the v1 folders

PLATE = "synthetic"
WELLS = ("A1", "A2")
NEW = {"ops_call_rule": "more_reads", "ops_read_edge_margin": "valid_pixels"}
KEPT_TABLES = ("ops_objects", "ops_geometry", "ops_phenotype", "ops_merge")
GENOTYPE = (*ops_run_infra.GENOTYPE_COLUMNS, "mitotic")


def _tile_path(raw, cycle, k, site):
    names = ("CY3", "A594", "CY5", "CY7")
    if cycle == 1:
        return raw / "c1" / f"10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-{site}.tif", k + 1
    return raw / f"c{cycle}" / f"10X_c{cycle}_A1_{names[k]}_Site-{site}.tif", None


def _add_read(raw, tops, y, x, code):
    """Plant one read at a well position into every tile that shows it."""
    for site, (top, left) in tops.items():
        for cycle in range(1, CYCLES + 1):
            k = BASES.index(code[cycle - 1])
            dy, dx = CHANNEL_OFFSET.get((cycle, k), (0, 0))
            r, c = int(round(y)) - top + dy, int(round(x)) - left + dx
            if not (1 <= r < TILE - 1 and 1 <= c < TILE - 1):
                continue
            path, plane = _tile_path(raw, cycle, k, site)
            data = tifffile.imread(path)
            view = data if plane is None else data[plane]
            view[r - 1:r + 2, c - 1:c + 2] += 6000
            tifffile.imwrite(path, data)


def _plant(raw, nuclei, codes, tops):
    """Give some nuclei a read of another guide, and put nuclei with reads at the outer edges."""
    for n in range(0, 24, 2):
        cy, cx = nuclei[n]
        other = codes[(n + 7) % len(codes)]
        _add_read(raw, tops, cy + 9 * math.sin(1.5), cx + 9 * math.cos(1.5), other)
    first = min(tops, key=lambda s: tops[s])
    last = max(tops, key=lambda s: tops[s])
    edge = [(first, 12, 150, 0), (first, 12, 230, 1), (last, TILE - 13, 150, 2),
            (last, TILE - 13, 230, 3)]
    yy, xx = np.mgrid[:TILE, :TILE]
    for site, r, c, n in edge:
        path, _plane = _tile_path(raw, 1, 0, site)
        data = tifffile.imread(path)
        data[0][(yy - r) ** 2 + (xx - c) ** 2 <= 36] = 9000
        tifffile.imwrite(path, data)
        top, left = tops[site]
        for angle in (0.0, math.pi):
            _add_read(raw, tops, top + r, left + c + 8 * math.cos(angle), codes[n])


def _second_well(raw):
    """The tiles of A2: those of A1 under the name of the second well."""
    for path in sorted(raw.rglob("*_A1_*.tif")):
        shutil.copy(path, path.with_name(path.name.replace("_A1_", "_A2_")))


def _project(root, patch, layout):
    """Two finished wells made with the earlier call settings: ``(settings, library)``."""
    patch.setenv("HOME", str(root / "home"))
    patch.setenv("SPACR_OUTPUT_LAYOUT", layout)
    patch.setattr(ops_engine, "_RASTER_OVERLAP", OVERLAP)
    patch.setitem(ops_settings.OPS_DEFAULTS, "ops_raster_overlap", OVERLAP)
    patch.setattr(ops_engine, "_WINDOW", 256)
    patch.setattr(ops_engine, "_WINDOW_OVERLAP", 48)
    patch.setattr(ops_engine, "_cellpose_model",
                  lambda settings, gpu, key="ops_sbs_nucleus_model": _DiscModel())
    raw = root / "raw"
    raw.mkdir()
    nuclei, codes, _centre, tops = _plate(raw, cut_short=False)
    _plant(raw, nuclei, codes, tops)
    _write_phenotype(raw, root / "ph")
    _second_well(raw)
    _second_well(root / "ph")
    library = sorted(set(codes)) + ["TTTT", "GGGG"]
    pd.DataFrame({"barcode": library}).to_csv(root / "library.csv", index=False)
    pd.DataFrame({"sgRNA": library, "gene_symbol": [
        "nontargeting" if i % 3 == 0 else f"GENE{i % 9}" for i in range(len(library))]}
                 ).to_csv(root / "design.csv", index=False)
    run = root / "finished"
    base = {"genotype_source": str(raw), "phenotype_source": None, "dst_root": str(run),
            "plate": PLATE, "ops_gpu": False, "n_workers": 1, "ops_raster_overlap": OVERLAP,
            "ops_decode_preset": "rule_a_s2", "ops_decode_threshold_mode": "manual",
            "ops_decoy_library_k": 0, "ops_decoys_declared_off": True, "ops_ring_owner": False,
            "ops_decode_library_calibration": False, "ops_decode_pixel_fallback": False,
            "ops_read_threshold": 315.0, "ops_footprint": 10.0, "ops_read_neighbour_reach": None,
            "ops_read_edge_margin": "largest_shift", "ops_call_rule": "top_share",
            "ops_store_field_cache": True, "ops_max_failed_field_share": 1.0,
            "ops_flatfield": "none", "ops_flatfield_build": "phases",
            "ops_library": str(root / "library.csv"), "ops_design": str(root / "design.csv"),
            "ops_align_model": "similarity", "ops_crop_control_fraction": 0.1}
    ops_engine.run_ops(base, phases=("stitch",))
    seed = root / "seed.json"
    _seed_from(str(run / "measurements.db"), seed)
    full = {**base, "phenotype_source": str(root / "ph")}
    for well in WELLS:
        placed = json.loads(seed.read_text())
        placed["well"] = well
        (root / f"seed_{well}.json").write_text(json.dumps(placed))
        ops_engine.run_ops({**full, "ops_ph_placement_seed": str(root / f"seed_{well}.json")},
                           wells=[well], phases=("phenotype", "objects", "decode"))
    ops_engine.run_ops(full, phases=("ph_segment", "ph_measure", "ph_masks", "ph_ownership",
                                     "merge", "aggregate", "ph_tables", "ph_crops", "report"))
    return full


@pytest.fixture(scope="module")
def finished(tmp_path_factory, request):
    """The finished project, made once; tests work on copies."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    root = tmp_path_factory.mktemp("genotypes_1276")
    return root, _project(root, patch, "v1")


@pytest.fixture
def run(finished, tmp_path):
    """A copy of the finished project."""
    target = tmp_path / "run"
    shutil.copytree(finished[0] / "finished", target)
    return target


def _new(folder, *wells, **extra):
    return ops_run_infra.revote_genotypes(str(folder), **{
        "plate": PLATE, "wells": list(wells or WELLS), "rule": "more_reads", "from_tiles": True,
        "apply": True, **extra})


def _full_run(finished, tmp_path, **extra):
    """The same project after a full new run from the decode on, links and ownership included."""
    target = tmp_path / "full"
    shutil.copytree(finished[0] / "finished", target)
    ops_engine.run_ops({**finished[1], **NEW, "dst_root": str(target), **extra},
                       phases=("decode", "ph_ownership", "merge", "aggregate", "ph_tables",
                               "report"))
    return target


def _rows(folder, table, well=None):
    from spacr.ops_store import _read_rows

    return _read_rows(str(folder / "measurements.db"), table, PLATE if well else None,
                      [well] if well else None)


def _table(folder, table):
    with store.open(str(folder / "measurements")) as opened:
        return opened.sql(f'SELECT * FROM "{table}" ORDER BY plate, well, object_key')


def _files(folder, *skip):
    """``relative path -> sha256`` of every file, without locks and the names given."""
    out = {}
    for path in sorted(folder.rglob("*")):
        name = str(path.relative_to(folder))
        if path.is_file() and not path.name.endswith((".lock", ".spacr-run.lock")) \
                and not any(s in name for s in skip):
            out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _kept_files(folder):
    """The files a new genotype must not touch: masks, cells, ownership, crops, images."""
    return _files(folder, "ops_decode", "decode_cache", "spacr.duckdb", "tables/", "ops_report",
                  "ops_run_record", "ops_field_rates", "ops_mitotic_scale", "genotype_",
                  "ops_genes_", "ops_guides_", "ops_feature_qc", "ops_aggregate", ".ops_tile_index",
                  "STORE_VERSION", "_pending")


def _same_kept(before, after):
    """Everything but the genotype is equal, value for value and type for type."""
    for table in KEPT_TABLES:
        pd.testing.assert_frame_equal(_rows(before, table), _rows(after, table))
    for table in ("cell", "nucleus", "cytoplasm", "cell__keys", "nucleus__keys"):
        old, new = _table(before, table), _table(after, table)
        assert list(old.columns) == list(new.columns)
        same = [c for c in old.columns if c not in (*GENOTYPE, "_part")]
        pd.testing.assert_frame_equal(old[same], new[same])
    pd.testing.assert_frame_equal(_table(before, "crop_index"), _table(after, "crop_index"))
    assert _kept_files(before) == _kept_files(after)


def _same_genotype(one, two):
    """Every table that follows from the calls is equal in two projects."""
    from spacr.ops_store import read_table

    for table in ("ops_barcodes", *(f"ops_{k}_{PLATE}" for k in ("cells", "guides", "genes",
                                                                 "funnel"))):
        pd.testing.assert_frame_equal(*(read_table(str(p / "measurements.db"), table)
                                        for p in (one, two)))
    for table in ("cell", "nucleus", "cytoplasm"):
        pd.testing.assert_frame_equal(_table(one, table), _table(two, table))
    for well in WELLS:
        for name in (f"ops_field_rates_{well}.parquet", f"ops_mitotic_scale_{well}.parquet",
                     f"results/ops_decode/calls_{well}.parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(one / name), pd.read_parquet(two / name))
        for name in (f"results/ops_decode/field_stats_{well}.csv",
                     f"ops_genes_{PLATE}.csv", "results/ops_report/funnel_per_well.csv",
                     f"results/ops_decode/decode_fdr_{PLATE}.json"):
            assert (one / name).read_bytes() == (two / name).read_bytes(), name


def test_new_genotypes_equal_a_full_new_run_and_nothing_else_changes(finished, run, tmp_path):
    old = finished[0] / "finished"
    result = _new(run)
    for well in WELLS:
        entry = result["wells"][well]
        assert entry["rows_after"] > entry["rows_before"] and entry["gained"] > 0
        assert (Path(entry["backup"]) / "ops_barcodes.parquet").is_file()
        assert Path(entry["backup"], "decode_cache").is_dir()
    _same_kept(old, run)
    _same_genotype(run, _full_run(finished, tmp_path))
    before, after = _table(old, "cell"), _table(run, "cell")
    changed = {w: int((before["mitotic"].astype(float) != after["mitotic"].astype(float))[
        before["well"] == w].sum()) for w in WELLS}
    tables = result["plate_tables"]
    assert {w: tables["mitotic"][w]["changed"] for w in WELLS} == changed
    assert tables["made"] == ["aggregate", "report"] and tables["outdated"] == []
    assert not (run / ops_genotypes.NEW).exists()
    with store.open(str(run / "measurements"), verify="full"):
        pass


def test_the_record_says_what_changed(run):
    _new(run)
    record = ops_engine.read_run_record(str(run))
    last = record["runs"][-1]
    assert last["phases"] == ["decode"] and {k: last["settings"][k] for k in NEW} == NEW
    entry = {e["well"]: e for e in record["genotypes"]}["A1"]
    assert entry["changed_settings"] == {"ops_call_rule": ["top_share", "more_reads"],
                                         "ops_read_edge_margin": ["largest_shift", "valid_pixels"]}
    assert entry["calls"]["gained"] and "changed" in entry["mitotic"]
    report = json.loads((run / "A1" / "ops_report.json").read_text())
    assert report["decode"]["read_edge_margin"] == "valid_pixels"
    assert ops_genotypes.NEW not in json.dumps(report)
    assert report["merge"]["merged"] and report["genotype_revotes"][-1]["from_tiles"]
    again = _new(run)
    assert all(e == {"already": True} for e in again["wells"].values())
    assert again["plate_tables"] == {}
    conn = store._connect(str(run / "measurements" / store.CATALOG), read_only=True)
    settings = [json.loads(s) for (s,) in conn.execute(
        "SELECT DISTINCT r.settings FROM spacr_files f JOIN spacr_runs r USING (run_id) "
        "WHERE f.table_name = 'cell'").fetchall()]
    conn.close()
    assert settings and all({k: s[k] for k in NEW} == NEW for s in settings)


def test_a_later_vote_from_the_new_caches_agrees_with_the_stored_calls(run):
    _new(run)
    result = ops_run_infra.revote_genotypes(str(run), plate=PLATE, wells=["A1"], rule="more_reads")
    assert result["wells"]["A1"]["identical"] and not result["wells"]["A1"]["gained"]


def test_the_dry_run_counts_and_writes_nothing(run):
    before = _files(run)
    result = _new(run, apply=False, fields=2)
    assert _files(run) == before and not (run / ops_genotypes.NEW).exists()
    well = result["wells"]["A1"]
    assert len(well["sample"]["fields"]) == 2
    recorded = well["sample"]["recorded"]
    assert (recorded["gained"], recorded["lost"], recorded["renamed"]) == (0, 0, 0)
    assert well["sample"]["new"]["gained"] > 0
    assert well["store_rows"]["cell"] and well["changed_settings"]["ops_call_rule"][1] == "more_reads"


def test_the_plate_tables_wait_for_the_last_well(finished, run, tmp_path):
    first = _new(run, "A1")
    assert first["plate_tables"] == {"waiting_for": ["A2"]}
    with pytest.raises(ops_run_infra.GenotypeRevoteError, match="earlier genotypes of A1"):
        ops_engine.run_ops({**finished[1], "dst_root": str(run)}, phases=("ph_tables",))
    assert _new(run, "A2")["plate_tables"]["made"] == ["aggregate", "report"]
    _same_genotype(run, _full_run(finished, tmp_path))


# --------------------------------------------------------------------------
# stops
# --------------------------------------------------------------------------

STEPS = {
    "decode": (ops_genotypes, "_check_new"), "backup": (ops_genotypes, "_back_up"),
    "rates": (ops_genotypes, "_new_field_rates"), "mitotic": (ops_genotypes, "_mitotic"),
    "parts": (store, "_check_filled"), "marker": (ops_genotypes, "_mark_pending"),
    "register": (store, "_register_parts"), "commit": (store, "_commit_manifests"),
    "files": (None, ""), "cache": (ops_genotypes, "_swap_folder"),
    "record": (ops_genotypes, "_record"), "tables": (ops_engine, "_ph_aggregate"),
    "columns": (ops_genotypes, "_plate_columns"), "report": (ops_engine, "_ph_report")}
BEFORE = ("decode", "backup", "rates", "mitotic", "parts", "marker", "register", "commit")


class _Stop(BaseException):
    """A stop that no ``except Exception`` catches."""


@pytest.mark.parametrize("step", STEPS)
def test_a_stop_at_any_step_leaves_the_old_state_or_is_finished(finished, run, tmp_path, step,
                                                               monkeypatch):
    if step == "files":
        from spacr import ops_decode
        place, name = ops_decode, "_write_plate_fdr"
    else:
        place, name = STEPS[step]
    real, on = getattr(place, name), {"stop": True}

    def stop(*args, **kwargs):
        if on["stop"] and not (step in ("files",) and "genotype_new" in str(args[0])) \
                and not (step == "register" and "genotype_new" in str(args[0])) \
                and not (step == "commit" and "genotype_new" in str(args[0])):
            raise _Stop(step)
        return real(*args, **kwargs)

    monkeypatch.setattr(place, name, stop)
    old = finished[0] / "finished"
    with pytest.raises(_Stop):
        _new(run)
    if step in BEFORE:
        for table in ("ops_barcodes", *KEPT_TABLES):
            pd.testing.assert_frame_equal(_rows(old, table), _rows(run, table))
        for table in ("cell", "nucleus", "cytoplasm"):
            pd.testing.assert_frame_equal(_table(old, table), _table(run, table))
        assert _files(run, "genotype_", "spacr.duckdb", ".ops_tile_index", "_pending") \
            == _files(old, "spacr.duckdb", ".ops_tile_index", "_pending")
    else:
        one = "A1" if step not in ("tables", "columns", "report") else None
        if one:
            with pytest.raises(ops_run_infra.GenotypeRevoteError, match="was stopped"):
                ops_engine.run_ops({**finished[1], "dst_root": str(run)}, wells=[one],
                                   phases=("merge",))
    on["stop"] = False
    _new(run)
    _same_kept(old, run)
    _same_genotype(run, _full_run(finished, tmp_path))
    assert not (run / ops_genotypes.NEW).exists()


KILL = """
import os, sys
sys.path.insert(0, {repo!r})
from spacr import store, ops_genotypes, ops_run_infra
place, name = {{"parts": (store, "_check_filled"), "before": (store, "_register_parts"),
              "after": (ops_genotypes, "_replace_files")}}[{step!r}]
real = getattr(place, name)
def kill(*args, **kwargs):
    if "genotype_new" not in str(args[0]) or {step!r} == "after":
        os._exit(9)
    return real(*args, **kwargs)
setattr(place, name, kill)
ops_run_infra.revote_genotypes({run!r}, plate={plate!r}, wells=["A1", "A2"], rule="more_reads",
                               from_tiles=True, apply=True)
"""


@pytest.mark.parametrize("step", ["parts", "before", "after"])
def test_a_killed_process_leaves_one_state_and_the_next_call_finishes(finished, run, tmp_path,
                                                                      step):
    """A kill skips every clean-up; another writer must not register half of the new parts."""
    repo = str(Path(ops_engine.__file__).resolve().parents[1])
    done = subprocess.run([sys.executable, "-c", KILL.format(
        repo=repo, step=step, run=str(run), plate=PLATE)], capture_output=True, text=True)
    assert done.returncode == 9, done.stderr[-2000:]
    old = finished[0] / "finished"
    rows = _rows(run, "ops_objects", "A2")
    ops_engine._replace_well_rows(str(run / "measurements.db"), "ops_objects", rows, PLATE, "A2")
    new = step == "after"
    for table in ("cell", "nucleus", "cytoplasm"):
        mine, held = (t[t["well"] == "A1"].reset_index(drop=True)
                      for t in (_table(run, table), _table(old, table)))
        assert (set(mine["genotype_rule"]) == {"ops_barcodes:mapped:more_reads"}) == new
        if not new:
            pd.testing.assert_frame_equal(mine, held)
    assert (len(_rows(run, "ops_barcodes", "A1")) > len(_rows(old, "ops_barcodes", "A1"))) == new
    _new(run)
    _same_kept(old, run)
    _same_genotype(run, _full_run(finished, tmp_path))


# --------------------------------------------------------------------------
# side by side
# --------------------------------------------------------------------------

def test_two_wells_side_by_side_give_what_one_command_gives(finished, run, tmp_path):
    repo = str(Path(ops_engine.__file__).resolve().parents[1])
    command = [sys.executable, "-c", "import sys; from spacr.cli_store import ops_main; "
               "sys.exit(ops_main(sys.argv[1:]))", "revote-genotypes", str(run), "--plate", PLATE,
               "--rule", "more_reads", "--from-tiles", "--apply", "--json", "--wells"]
    both = [subprocess.Popen([*command, well], cwd=repo, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True) for well in WELLS]
    said = [p.communicate(timeout=900) for p in both]
    assert [p.returncode for p in both] == [0, 0], [e[-1500:] for _o, e in said]
    tables = [json.loads(o)["plate_tables"] for o, _e in said]
    assert sum("made" in t for t in tables) == 1
    _same_kept(finished[0] / "finished", run)
    _same_genotype(run, _full_run(finished, tmp_path))


def test_a_well_another_process_works_on_is_refused(run):
    project = str(run / "measurements")
    with ops_genotypes._well_locks(project, ["A1"]):
        with pytest.raises(ops_run_infra.GenotypeRevoteError, match="another process replaces"):
            _new(run, "A1")


# --------------------------------------------------------------------------
# refusals
# --------------------------------------------------------------------------

def _recorded(run):
    """The settings the latest decode of the project recorded."""
    return [r for r in ops_engine.read_run_record(str(run))["runs"]
            if "decode" in r["phases"]][-1]["settings"]


@pytest.mark.parametrize("what, message", [
    ("tile", "sequencing tiles the earlier decode read"), ("links", "no ops_merge rows"),
    ("ownership", "ownership table"), ("cells", "phenotype cell table"),
    ("objects", "no ops_objects rows")])
def test_what_is_missing_is_refused_before_anything_is_written(finished, run, tmp_path, what,
                                                               message):
    extra = {}
    if what == "tile":
        raw = tmp_path / "raw"
        shutil.copytree(finished[0] / "raw", raw)
        os.remove(raw / "c3" / "10X_c3_A2_CY5_Site-1.tif")
        settings = {**_recorded(run), "genotype_source": str(raw)}
        extra["settings_path"] = str(tmp_path / "settings.json")
        Path(extra["settings_path"]).write_text(json.dumps(settings))
    elif what == "ownership":
        os.remove(ops_engine._ph_cross_field_path(str(run), "A2"))
    elif what == "cells":
        os.remove(ops_engine._ph_cells_path(str(run), "A2"))
    else:
        table = {"links": "ops_merge", "objects": "ops_objects"}[what]
        ops_engine._replace_well_rows(str(run / "measurements.db"), table,
                                      _rows(run, table, "A2").iloc[:0], PLATE, "A2")
    before = _files(run)
    with pytest.raises(ops_run_infra.GenotypeRevoteError, match=message):
        _new(run, **extra)
    after = _files(run, ".ops_tile_index")
    assert after == {k: v for k, v in before.items() if ".ops_tile_index" not in k}


def test_an_ownership_table_that_would_be_made_again_is_refused(run, tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({**_recorded(run), "ops_cross_field_radius_px": 7.5}))
    with pytest.raises(ops_run_infra.GenotypeRevoteError, match="made with other settings"):
        _new(run, settings_path=str(settings))


# --------------------------------------------------------------------------
# independence of links and ownership
# --------------------------------------------------------------------------

@pytest.mark.parametrize("calls", ["shuffled", "halved", "none"])
def test_links_and_ownership_do_not_depend_on_the_calls(finished, run, calls):
    rng = np.random.default_rng(1276)
    for well in WELLS:
        rows = _rows(run, "ops_barcodes", well)
        if calls == "shuffled":
            ids = _rows(run, "ops_objects", well)["object_id"].to_numpy()
            rows["mapped_guide"] = rng.permutation(rows["mapped_guide"].to_numpy())
            rows["object_id"] = rng.choice(ids, len(rows), replace=False)
        else:
            rows = rows.iloc[:0 if calls == "none" else len(rows) // 2]
        ops_engine._replace_well_rows(str(run / "measurements.db"), "ops_barcodes", rows, PLATE,
                                      well)
    ops_engine.run_ops({**finished[1], "dst_root": str(run)}, phases=("ph_ownership", "merge"))
    old = finished[0] / "finished"
    for table in ("ops_merge", "ops_phenotype"):
        pd.testing.assert_frame_equal(_rows(old, table), _rows(run, table))
    changed = 0
    for well in WELLS:
        for name in (f"ops_cross_field_{well}.parquet", f"ops_cross_field_edges_{well}.parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(old / name), pd.read_parquet(run / name))
        name = f"ops_field_rates_{well}.parquet"
        one, two = (pd.read_parquet(p / name) for p in (old, run))
        same = [c for c in one.columns if not c.startswith("genotype")]
        pd.testing.assert_frame_equal(one[same], two[same])
        changed += not one["genotyped"].equals(two["genotyped"])
    assert changed, "the calls did not reach the field rates, so the test shows nothing"


# --------------------------------------------------------------------------
# the gaps between processes of one project
# --------------------------------------------------------------------------

def test_a_run_that_ends_leaves_the_cache_and_the_seal_to_the_last(tmp_path):
    from spacr import project_layout

    project = tmp_path / "p"
    project_layout.start(project, {"output_layout": "v2"})
    working = Path(project_layout.cache_dir(project, "spill")) / "file"
    working.write_text("x")
    script = (f"import sys; sys.path.insert(0, {str(Path(ops_engine.__file__).parents[1])!r})\n"
              "from spacr.project_layout import in_use\n"
              f"with in_use({str(project)!r}):\n    print('in', flush=True); sys.stdin.read()\n")
    other = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "in"
    with project_layout.in_use(project):
        assert project_layout.finish(project, {}) == [] and working.is_file()
        other.communicate("")
        assert project_layout.finish(project, {}) and not working.exists()


def test_a_sealed_store_is_sealed_by_the_last_process(run):
    from spacr.project_layout import in_use
    from spacr.store_seal import is_sealed, seal

    folder = str(run / "measurements")
    seal(folder)
    script = (f"import sys; sys.path.insert(0, {str(Path(ops_engine.__file__).parents[1])!r})\n"
              "from spacr.project_layout import in_use\n"
              f"with in_use({str(run)!r}):\n    print('in', flush=True); sys.stdin.read()\n")
    other = subprocess.Popen([sys.executable, "-c", script], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "in"
    _new(run, "A1")
    assert not is_sealed(folder)
    other.communicate("")
    _new(run, "A2")
    assert is_sealed(folder)
    assert set(_table(run, "cell")["genotype_rule"]) == {"ops_barcodes:mapped:more_reads"}
    with in_use(run):
        pass


def test_a_v2_project_gets_new_genotypes_too(tmp_path, monkeypatch):
    """The v2 layout keeps its reports, caches and per-well records in other places."""
    settings = _project(tmp_path, monkeypatch, "v2")
    run, old = tmp_path / "finished", tmp_path / "old"
    assert (run / "images").is_dir()
    shutil.copytree(run, old)
    assert _new(run)["plate_tables"]["made"] == ["aggregate", "report"]
    for table in ("cell", "nucleus", "cytoplasm"):
        before, after = _table(old, table), _table(run, table)
        same = [c for c in before.columns if c not in GENOTYPE]
        pd.testing.assert_frame_equal(before[same], after[same])
    full = tmp_path / "full"
    shutil.copytree(old, full)
    ops_engine.run_ops({**settings, **NEW, "dst_root": str(full)},
                       phases=("decode", "aggregate", "ph_tables", "report"))
    for table in ("cell", "nucleus", "cytoplasm"):
        pd.testing.assert_frame_equal(_table(run, table), _table(full, table))
    for well in WELLS:
        name = f"reports/ops_decode/calls_{well}.parquet"
        pd.testing.assert_frame_equal(pd.read_parquet(run / name), pd.read_parquet(full / name))
    assert sorted(p.name for p in run.iterdir() if p.is_dir() and not p.name.startswith("genotype_")) \
        == sorted(p.name for p in full.iterdir() if p.is_dir())


def test_wells_written_at_once_keep_their_rows_of_the_plate_files(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from spacr.ops_decode import _merge_threshold_rows

    wells = [f"{r}{c}" for r in "ABCD" for c in range(1, 7)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda w: _merge_threshold_rows(str(tmp_path), PLATE, [{"well": w, "v": 1}]),
                      wells))
    table = pd.read_csv(tmp_path / f"decode_thresholds_{PLATE}.csv")
    assert sorted(table["well"]) == sorted(wells)


def test_the_confidence_does_not_put_an_old_well_back(tmp_path, monkeypatch):
    """A decode that ends while the confidence is fitted waits, so its calls are the last written."""
    import threading

    from spacr import ops_decode

    db = str(tmp_path / "measurements.db")
    rows = pd.DataFrame({"plate": PLATE, "object_id": [1, 2], "mapped_guide": ["AAAA", "CCCC"]})
    for well in WELLS:
        ops_engine._replace_well_rows(db, "ops_barcodes", rows.assign(well=well), PLATE, well)
    inside, order = threading.Event(), []

    def slow(*_args):
        inside.set()
        read = ops_engine._well_rows(db, "ops_barcodes", PLATE, "A2")
        threading.Event().wait(0.5)
        ops_engine._replace_well_rows(db, "ops_barcodes", read, PLATE, "A2")
        order.append("confidence")
        raise RuntimeError("enough")

    monkeypatch.setattr(ops_decode, "_confidence_wells", slow)

    def fit():
        with pytest.raises(RuntimeError, match="enough"):
            ops_decode.run_decode_qc(db, PLATE, ["A1"], {"ops_genotype_confidence": True}, [])

    worker = threading.Thread(target=fit)
    worker.start()
    inside.wait(10)
    with ops_engine._barcodes_lock(db):
        ops_engine._replace_well_rows(db, "ops_barcodes", rows.iloc[:1].assign(well="A2"), PLATE,
                                      "A2")
        order.append("decode")
    worker.join()
    assert order == ["confidence", "decode"]
    assert len(ops_engine._well_rows(db, "ops_barcodes", PLATE, "A2")) == 1


def test_a_changed_rule_name_does_not_cut_the_crops_again(finished, run):
    _new(run)
    before, index = _files(run, "ops_ph_crops", "ops_store_", "ops_report", "spacr.duckdb",
                           "run_record"), _table(run, "crop_index")
    out = ops_engine.run_ops({**finished[1], **NEW, "dst_root": str(run)}, phases=("ph_crops",))
    assert all(e.get("resumed") for e in out["ph_crops"]["wells"].values())
    assert before == _files(run, "ops_ph_crops", "ops_store_", "ops_report", "spacr.duckdb",
                            "run_record")
    pd.testing.assert_frame_equal(index, _table(run, "crop_index"))


def test_the_command_line(run, capsys):
    arguments = ["revote-genotypes", str(run), "--plate", PLATE, "--wells", "A1,A2", "--rule",
                 "more_reads", "--from-tiles"]
    assert ops_main(arguments) == 0
    said = capsys.readouterr().out
    assert "dry run: nothing was written" in said and "largest_shift -> valid_pixels" in said
    assert ops_main([*arguments, "--apply"]) == 0
    said = capsys.readouterr().out
    assert "plate tables made again: aggregate, report" in said and "mitotic calls changed" in said
    assert ops_main([*arguments[:-1], "--edge-margin", "valid_pixels"]) == 1
    assert "--edge-margin needs --from-tiles" in capsys.readouterr().err
