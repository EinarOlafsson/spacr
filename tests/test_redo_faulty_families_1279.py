"""Item 1279: the faulty feature families of a finished two-well plate are redone, then its genotypes.

The plate of the item 1276 tests, run from tile files to report in the v1
folders with the first feature definitions, stands for a finished Funk plate.
Checked: the families are replaced well by well while the plate is refused to
every reader that pools wells; the plate tables stay marked out of date until
``spacr ops revote-genotypes --from-tiles`` makes them once; named columns can
be taken out, with a reason, and put back exactly; a stop leaves the old or the
new state.
"""
from __future__ import annotations

import json
import os
import shutil
import warnings

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine, ops_run_infra, ops_settings, ops_tvn, store            # noqa: E402
from spacr import store_inf_repair as sir                                            # noqa: E402
from spacr.cli_store import main as store_main                                       # noqa: E402
from spacr.measurement_schema import MixedFeatureDefinitionsError                    # noqa: E402
from tests import test_ops_new_genotypes_from_tiles_1276 as plate                    # noqa: E402

SPACR_TEST_LAYOUT = "v1"  # the finished Funk projects have the v1 folders

FAMILIES = ["changed", "neighbours", "outside"]
SKELETON = "cell_*_skeleton_*"


@pytest.fixture(scope="module")
def finished(tmp_path_factory, request):
    """The finished plate, measured with the first definitions; tests work on copies."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    root = tmp_path_factory.mktemp("families_1279")
    with patch.context() as first:
        first.setitem(ops_settings.OPS_DEFAULTS, "ops_ph_feature_definitions", 1)
        first.setitem(ops_settings.OPS_DEFAULTS, "ops_ph_profile_features",
                      ["neighbours", "outside", "cytoskeleton"])
        settings = plate._project(root, patch, "v1")
    return root, settings


@pytest.fixture
def run(finished, tmp_path):
    """A copy of the finished plate."""
    target = tmp_path / "run"
    shutil.copytree(finished[0] / "finished", target)
    return target


def _redo(run, **options):
    options = {"workers": 1, "removed_columns": "keep", "say": lambda _t: None, **options}
    return sir.recompute_families(run, FAMILIES, **options)


TAKEN = [SKELETON, "cytoplasm_*_outside_*", "cytoplasm_enclosed"]


def _one_pass(run, **options):
    """The call for a Funk plate: everything in one pass, the two groups of columns taken out."""
    return _redo(run, **{"removed_columns": None, "remove": TAKEN,
                         "reason": "skeleton misses filaments; the ring counted the nucleus",
                         **options})


def _tables(run):
    with store.open(str(run / "measurements")) as opened:
        return {t: opened.sql(f'SELECT * FROM "{t}"') for t in opened.tables()}


def _keys_follow(run):
    """Every key table holds the columns of its table that are no float, with the table's values."""
    root = str(run / "measurements")
    for rel, (table, _p, _w) in store._part_index(root).items():
        if table not in ("cell", "nucleus", "cytoplasm"):
            continue
        main = pq.read_table(os.path.join(root, rel))
        keys = pq.read_table(os.path.join(root, rel.replace(f"/{table}/", f"/{table}__keys/")))
        wanted = [f.name for f in main.schema if not str(f.type) in ("halffloat", "float", "double")]
        assert set(wanted) <= set(keys.column_names) <= {
            *main.column_names, "_part", "_row_group", "_group_row"}, rel
        for name in set(keys.column_names) & set(main.column_names):
            assert keys.column(name).equals(main.column(name)), (rel, name)


def _run_files(run):
    return {str(p.relative_to(run)): pq.read_table(p) for p in sorted(run.rglob("*.parquet"))
            if not any(n.startswith("measurements") for n in p.relative_to(run).parts)
            and "genotype" not in str(p)}


def _parts(run):
    root = str(run / "measurements")
    return {rel: pq.read_table(os.path.join(root, rel)) for rel, (table, _p, _w)
            in store._part_index(root).items() if table in ("cell", "nucleus", "cytoplasm")}


def test_the_choice_about_columns_no_longer_written_is_asked_for(run):
    with pytest.raises(store.StoreError, match="say what happens to them"):
        _redo(run, removed_columns=None)
    kept = _redo(run, removed_columns="keep", dry_run=True)
    assert not kept["columns"]["cytoplasm"] or not [
        c for c in kept["columns"]["cytoplasm"] if "_outside_" in c]
    assert any("keep the values of the earlier" in n for n in kept["notes"])


def test_families_then_genotypes_make_the_plate_tables_once(finished, run):
    before = _tables(run)
    genes = (run / f"ops_genes_{plate.PLATE}.csv").read_bytes()
    first = _redo(run, wells=["A1"])
    assert first["state"] == "incomplete" and first["wells"]["replaced"] == ["synthetic/A1"]

    half = {**finished[1], "dst_root": str(run)}
    for phases in (("aggregate",), ("report",)):
        with pytest.raises(store.StoreError, match="A1 hold new values.*A2 the earlier ones"):
            ops_engine.run_ops(half, phases=phases)
    with pytest.raises(store.StoreError, match="the wells are not pooled"):
        ops_engine._ph_aggregate(str(run / "measurements.db"), plate.PLATE, ["A1", "A2"],
                                 half, str(run))
    cells = {(plate.PLATE, w): [ops_engine._ph_cells_path(str(run), w)] for w in plate.WELLS}
    with pytest.raises(MixedFeatureDefinitionsError, match="_entropy_intensity|_mode_intensity"):
        ops_tvn.store_feature_columns(cells)
    with pytest.raises(MixedFeatureDefinitionsError):
        ops_tvn.stream_store_wells(cells, ["cell_dapi_entropy_intensity"], None)
    from spacr.tabular import read_table

    with pytest.warns(UserWarning, match="rows of feature_definitions 1, 2"):
        read_table(str(run / "measurements" / "measurements.db"), table="cell", report=None)

    early = plate._new(run)
    assert early["plate_tables"] == {"waiting_for": ["A2"],
                                     "waiting_for_recompute": first["run_id"]}
    assert (run / f"ops_genes_{plate.PLATE}.csv").read_bytes() == genes

    done = _redo(run)
    assert done["state"] == "complete"
    stale = {m["name"] for m in done["outdated"]}
    assert {f"genes_{plate.PLATE}", f"guides_{plate.PLATE}", f"ops_genes_{plate.PLATE}.csv",
            f"ops_aggregate_{plate.PLATE}.json", f"ops_report_{plate.PLATE}.json"} <= stale
    assert not [n for n in stale if "ops_decode" in n]
    with pytest.raises(ops_run_infra.GenotypeRevoteError, match="still made from the earlier"):
        ops_engine.run_ops(half, phases=("report",))

    made = plate._new(run)["plate_tables"]
    assert made["made"] == ["aggregate", "report"]
    assert sir.recompute_status(run)["outdated"] == []
    with open(run / f"ops_aggregate_{plate.PLATE}.json", encoding="utf-8") as handle:
        assert json.load(handle)["feature_definitions"] == 2
    after = _tables(run)
    assert set(after["cell"]["feature_definitions"]) == {2}
    column = "cell_dapi_entropy_intensity"
    assert not after["cell"][column].equals(before["cell"][column])
    same = [c for c in before["cell"].columns if c not in (*plate.GENOTYPE, "feature_definitions")
            and sir.family_of(c) not in {sir.family_of(x) for x in done["columns"]["cell"]}]
    pd.testing.assert_frame_equal(before["cell"][same], after["cell"][same])
    ring = [c for c in before["cytoplasm"] if "_outside_" in c or c.endswith("_enclosed")]
    assert ring
    pd.testing.assert_frame_equal(before["cytoplasm"][ring], after["cytoplasm"][ring])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*feature_definitions")
        read_table(str(run / "measurements" / "measurements.db"), table="cell", report=None)
    genes_table = after[f"genes_{plate.PLATE}"]
    ops_engine.run_ops({**half, **plate.NEW}, phases=("aggregate",))
    pd.testing.assert_frame_equal(genes_table, _tables(run)[f"genes_{plate.PLATE}"])
    _keys_follow(run)

    back = sir.restore_families(run, say=lambda _t: None)
    assert len(back["wells"]) == 2 and back["outdated"]
    old = _tables(run)
    features = [c for c in before["cell"].columns if sir.family_of(c)]
    pd.testing.assert_frame_equal(before["cell"][features], old["cell"][features])
    pd.testing.assert_frame_equal(after["cell"][list(plate.GENOTYPE)],
                                  old["cell"][list(plate.GENOTYPE)])
    _keys_follow(run)


def test_one_pass_measures_adds_and_takes_out(finished, run):
    """Values, new columns and columns taken out change together, well by well, and equal a new run."""
    before, files = _tables(run), _run_files(run)
    with pytest.raises(store.StoreError, match="a reason is needed"):
        _one_pass(run, reason="")
    state = plate._files(run, ".recompute")
    dry = _one_pass(run, dry_run=True)
    assert dry["state"] == "dry run" and plate._files(run, ".recompute") == state
    half = _one_pass(run, wells=["A1"])
    assert half["state"] == "incomplete"
    now = _tables(run)["cytoplasm"].set_index("well")
    assert now.loc["A2"][half["added"]].isna().all().all()
    done = _one_pass(run)
    assert done["state"] == "complete" and "skeleton" not in done["families"]
    assert done["added"] and all(c.startswith("cytoplasm_") and "_inside_" in c
                                 for c in done["added"])
    gone = {c for names in done["removed"].values() for c in names}
    assert {c for c in gone if "_skeleton_" in c} and "cytoplasm_enclosed" in gone
    after = _tables(run)
    for name in ("cell", "nucleus", "cytoplasm"):
        assert not gone & set(after[name].columns)
        assert set(after[name]["feature_definitions"]) == {2}
    assert set(done["added"]) <= set(after["cytoplasm"].columns)
    _keys_follow(run)
    for path, table in _run_files(run).items():
        assert not gone & set(table.column_names), path
        if "cell_dapi_outside_mean" in table.column_names:
            assert set(done["added"]) <= set(table.column_names), path
    with pytest.raises(store.StoreError, match="are made from values that were replaced since"):
        ops_engine.run_ops({**finished[1], "dst_root": str(run)}, phases=("report",))
    status = sir.recompute_status(run)
    assert {(r["table_name"], r["well"]) for r in status["removed"]} == {
        (t, w) for t in ("cell", "cytoplasm") for w in plate.WELLS}
    assert {r["well"] for r in status["recomputed"] if r["family"] == "inside_ring"} == set(
        plate.WELLS)

    back = sir.restore_families(run, say=lambda _t: None)
    assert len(back["wells"]) == 2 and back["outdated"] == []
    _keys_follow(run)
    old = _tables(run)
    for name in ("cell", "nucleus", "cytoplasm"):
        pd.testing.assert_frame_equal(before[name], old[name].drop(
            columns=[c for c in ("feature_definitions",) if c not in before[name]]))
    for path, table in _run_files(run).items():
        assert table.schema.equals(files[path].schema) and table.equals(files[path]), path


def test_one_pass_equals_a_plate_measured_new(finished, run, tmp_path):
    """Every feature of the ordinary cells is the one a run with the current definitions measures."""
    _one_pass(run)
    new = tmp_path / "new"
    shutil.copytree(finished[0] / "finished", new)
    for well in plate.WELLS:
        shutil.rmtree(new / well / "phenotype_cells", ignore_errors=True)
        os.remove(ops_engine._ph_cells_path(str(new), well))
    settings = {**finished[1], "dst_root": str(new), "ops_ph_feature_definitions": 2,
                "ops_ph_profile_features": ["neighbours", "outside", "cytoskeleton"]}
    ops_engine.run_ops(settings, phases=("ph_measure",))
    for well in plate.WELLS:
        one = pd.read_parquet(ops_engine._ph_cells_path(str(run), well))
        two = pd.read_parquet(ops_engine._ph_cells_path(str(new), well))
        two = two.set_index(["site", "label"]).loc[
            pd.MultiIndex.from_frame(one[["site", "label"]])].reset_index()
        for column in [c for c in one if "_inside_" in c]:
            np.testing.assert_array_equal(one[column].to_numpy(np.float32),
                                          two[column].to_numpy(np.float32), err_msg=column)
        assert [c for c in one if "_inside_" in c]


def _measured_new(finished, target, definitions, *families):
    """The well tables of a copy whose fields are measured again with more families on."""
    shutil.copytree(finished[0] / "finished", target)
    for well in plate.WELLS:
        shutil.rmtree(target / well / "phenotype_cells", ignore_errors=True)
        os.remove(ops_engine._ph_cells_path(str(target), well))
    ops_engine.run_ops({**finished[1], "dst_root": str(target),
                        "ops_ph_feature_definitions": definitions,
                        "ops_ph_profile_features": ["neighbours", "outside", "cytoskeleton",
                                                    *families]}, phases=("ph_measure",))
    return {well: pd.read_parquet(ops_engine._ph_cells_path(str(target), well))
            .set_index(["site", "label"]).sort_index() for well in plate.WELLS}


def test_a_family_measured_without_is_added_and_equals_a_new_run(finished, run, tmp_path):
    """Gabor, which the plate was measured without, is added alone, kept consistent and taken out."""
    before, files = _tables(run), _run_files(run)
    done = sir.recompute_families(run, ["gabor"], workers=1, say=lambda _t: None)
    assert done["state"] == "complete" and done["added"]
    assert all(sir.family_of(c) == "gabor" for c in done["added"])
    new = _measured_new(finished, tmp_path / "new", 1, "texture_gabor")
    columns = [c for c in new["A1"] if sir.family_of(c) == "gabor"]
    assert sorted(columns) == done["added"]
    for well in plate.WELLS:
        one = pd.read_parquet(ops_engine._ph_cells_path(str(run), well)).set_index(
            ["site", "label"]).sort_index()
        pd.testing.assert_frame_equal(one[columns], new[well][columns])
    after = _tables(run)
    for name in ("cell", "nucleus", "cytoplasm"):
        mine = [c for c in columns if c.startswith(f"{name}_")]
        assert mine and after[name][mine].notna().any().all()
        pd.testing.assert_frame_equal(before[name], after[name][list(before[name])])
    for path in files:
        if path.endswith(".parquet") and "ops_phenotype_" in path:
            assert set(columns) <= set(pq.read_schema(run / path).names), path
    again = sir.recompute_families(run, ["gabor"], workers=1, say=lambda _t: None)
    assert again["added"] == [] and not any(again["changed_rows"].values())
    sir.restore_families(run, say=lambda _t: None)
    back = sir.restore_families(run, run_id=done["run_id"], say=lambda _t: None)
    assert back["outdated"] == []
    for name in ("cell", "nucleus", "cytoplasm"):
        pd.testing.assert_frame_equal(before[name], _tables(run)[name])
    assert all(t.equals(files[p]) and t.schema.equals(files[p].schema)
               for p, t in _run_files(run).items())
    assert sir.recompute_families(run, ["shape"], workers=1, dry_run=True,
                                  say=lambda _t: None)["state"] == "dry run"


def test_a_new_family_goes_into_the_one_pass(finished, run, tmp_path):
    done = sir.recompute_families(run, [*FAMILIES, "inside", "gabor"], workers=1, remove=TAKEN,
                                  reason="test", say=lambda _t: None)
    assert done["state"] == "complete"
    assert {sir.family_of(c) for c in done["added"]} == {"gabor", "inside_ring"}
    new = _measured_new(finished, tmp_path / "new", 2, "texture_gabor")
    for well in plate.WELLS:
        one = pd.read_parquet(ops_engine._ph_cells_path(str(run), well)).set_index(
            ["site", "label"]).sort_index()
        same = [c for c in new[well] if c in one and sir.family_of(c) in (
            "gabor", "inside_ring", "intensity_entropy", "intensity_mode", "homogeneity")]
        pd.testing.assert_frame_equal(one[same], new[well][same], check_dtype=False)
        assert not [c for c in new[well] if c not in one and "_skeleton_" not in c]


@pytest.mark.parametrize("where", ["_record_well", "_finish_files"])
def test_a_stopped_one_pass_is_old_or_new_and_goes_on(run, monkeypatch, where):
    before = _tables(run)

    class Killed(BaseException):
        """The process ends here."""

    real = getattr(sir, where)

    def stop(*args, **kwargs):
        """End the first well."""
        if where == "_finish_files" and len(args) == 1:
            return real(*args, **kwargs)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(sir, where, stop)
        with pytest.raises(Killed):
            _one_pass(run)
    now = _tables(run)
    if where == "_record_well":
        for name, old in before.items():
            pd.testing.assert_frame_equal(old, now[name])
    assert _one_pass(run)["state"] == "complete"
    assert not [p for p in run.rglob("*recompute-*") if ".recompute" not in str(p)]
    sir.restore_families(run, say=lambda _t: None)
    for name in ("cell", "nucleus", "cytoplasm"):
        pd.testing.assert_frame_equal(before[name], _tables(run)[name][list(before[name])])


def test_leftovers_in_the_tile_folder_change_nothing_when_the_planes_are_in_the_project(
        finished, run, tmp_path):
    """The folder gone, every name a broken link beside a stopped download, one file of each field broken, or a few left."""
    folder, away = finished[0] / "ph", finished[0] / "ph_away"
    runs = {"gone": run, **{name: tmp_path / name for name in ("links", "half", "few")}}
    for name in ("links", "half", "few"):
        shutil.copytree(run, runs[name])
    os.rename(folder, away)
    try:
        for name, target in runs.items():
            shutil.rmtree(folder, ignore_errors=True)
            tiles = [p for p in sorted(away.rglob("*.tif")) if name != "gone"]
            for number, path in enumerate(tiles):
                place = folder / path.relative_to(away)
                place.parent.mkdir(parents=True, exist_ok=True)
                if name == "links":
                    place.symlink_to(tmp_path / "deleted" / path.name)
                    if number == 1:
                        (place.parent / (path.name + ".partial")).write_bytes(b"x" * 100)
                elif name == "half":
                    broken = "_DAPI-GFP_" in path.name
                    place.symlink_to(tmp_path / "deleted" / path.name if broken else path)
                elif number < 2:
                    place.write_bytes(path.read_bytes()[:100 if number else None])
            assert _redo(target)["state"] == "complete"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        os.rename(away, folder)
    wanted = _run_files(run)
    for name in ("links", "half", "few"):
        found = _run_files(runs[name])
        assert set(found) == set(wanted)
        assert all(found[path].equals(table) for path, table in wanted.items()), name


@pytest.mark.parametrize("left", [["DAPI-GFP"], ["A594"], ["DAPI-GFP", "A594", "AF750"], []])
def test_a_recorded_transform_is_applied_whatever_files_are_left(left):
    moves = {token: ops_engine._ph_transform_record(dy, 0.0, channels=[token], stamp="table")
             for token, dy in (("A594", 2.5), ("AF750", -3.25))}
    found = ops_engine._ph_channel_transforms(
        moves, None, {token: f"/tiles/{token}.tif" for token in left})
    assert {channel: move["dy"] for channel, move in found.items()} == {
        "A594": 2.5, "AF750": -3.25}


def test_a_removal_is_dry_unless_applied_and_names_what_it_would_take(run, capsys):
    before = plate._files(run)
    report = sir.remove_columns(run, [SKELETON], reason="misses most filaments",
                                say=lambda _t: None)
    assert report["state"] == "dry run" and plate._files(run, ".recompute") == before
    assert len(report["columns"]["cell"]) >= 4 and list(report["columns"]) == ["cell"]
    assert set(report["derived"]) == {name for name, table in _tables(run).items() if name not in (
        "cell", "nucleus", "cytoplasm") and set(report["columns"]["cell"]) & set(table)}
    for columns, reason, why in (
            (["object_key"], "x", "hold no measured feature"), (["cell_wings"], "x", "no object table"),
            ([SKELETON], " ", "a reason is needed"), ([], "x", "no column was named"),
            (["nucleus_area"], "x", "the mitotic call of this project reads nucleus_area")):
        with pytest.raises(store.StoreError, match=why):
            sir.remove_columns(run, columns, reason=reason)
    assert store_main(["remove-columns", str(run), "--column", SKELETON, "--reason", "x"]) == 0
    assert "dry run; 0 well(s) done, 2 to do" in capsys.readouterr().out


def test_removed_columns_leave_everything_else_and_come_back_exactly(finished, run):
    tables, files, parts = _tables(run), _run_files(run), _parts(run)
    first = sir.remove_columns(run, [SKELETON], reason="misses most filaments", wells=["A1"],
                               apply=True, say=lambda _t: None)
    assert first["state"] == "incomplete" and first["wells"]["to_do"] == ["synthetic/A2"]
    half = {**finished[1], "dst_root": str(run)}
    with pytest.raises(store.StoreError, match="the wells are not pooled"):
        ops_engine.run_ops(half, phases=("aggregate",))
    with pytest.raises(store.StoreError, match="column removal .* is not complete"):
        _redo(run)
    done = sir.remove_columns(run, [SKELETON], reason="misses most filaments", apply=True,
                              say=lambda _t: None)
    assert done["state"] == "complete"
    gone = done["columns"]["cell"]
    after = _tables(run)
    assert not set(gone) & set(after["cell"].columns)
    for name, old in tables.items():
        pd.testing.assert_frame_equal(old.drop(columns=[c for c in gone if name == "cell"
                                                        and c in old]), after[name])
    for path, old in files.items():
        new = _run_files(run)[path]
        assert not set(gone) & set(new.column_names)
        assert old.select(new.column_names).equals(new), path
    record = sir.recompute_status(run)["removed"]
    assert {(r["well"], r["reason"]) for r in record} == {
        (w, "misses most filaments") for w in plate.WELLS}
    assert all(r["removed_at"] and json.loads(r["columns"]) == gone for r in record)
    ops_engine.run_ops(half, phases=("aggregate", "ph_tables", "report"))
    assert not set(gone) & set(_tables(run)[f"genes_{plate.PLATE}"].columns)
    back = sir.restore_columns(run, say=lambda _t: None)
    assert f"genes_{plate.PLATE}" in {m["name"] for m in back["outdated"]}


def test_a_removal_can_be_put_back(run):
    tables, files, parts = _tables(run), _run_files(run), _parts(run)
    sir.remove_columns(run, [SKELETON, "cytoplasm_*_outside_*", "cytoplasm_enclosed"],
                       reason="test", apply=True, say=lambda _t: None)
    _keys_follow(run)
    back = sir.restore_columns(run, say=lambda _t: None)
    assert len(back["wells"]) == 2 and back["outdated"] == []
    _keys_follow(run)
    for name, old in tables.items():
        pd.testing.assert_frame_equal(old, _tables(run)[name])
    assert all(new.schema.equals(parts[p].schema) and new.equals(parts[p])
               for p, new in _parts(run).items())
    assert all(new.schema.equals(files[p].schema, check_metadata=True) and new.equals(files[p])
               for p, new in _run_files(run).items())
    assert sir.recompute_status(run)["removed"] == []


@pytest.mark.parametrize("where", ["_record_removal", "_finish_files"])
def test_a_stopped_removal_is_old_or_new_and_goes_on(run, monkeypatch, where):
    tables = _tables(run)

    class Killed(BaseException):
        """The process ends here."""

    real = getattr(sir, where)

    def stop(*args, **kwargs):
        """End the first well once."""
        if where == "_finish_files" and len(args) == 1:
            return real(*args, **kwargs)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(sir, where, stop)
        with pytest.raises(Killed):
            sir.remove_columns(run, [SKELETON], reason="x", apply=True, say=lambda _t: None)
    if where == "_record_removal":
        for name, old in tables.items():
            pd.testing.assert_frame_equal(old, _tables(run)[name])
    done = sir.remove_columns(run, [SKELETON], reason="x", apply=True, say=lambda _t: None)
    assert done["state"] == "complete"
    assert not [p for p in run.rglob("*removal-*") if ".recompute" not in str(p)]
    for table in _run_files(run).values():
        assert not [c for c in table.column_names if "_skeleton_" in c]
    sir.restore_columns(run, say=lambda _t: None)
    for name, old in tables.items():
        pd.testing.assert_frame_equal(old, _tables(run)[name])


def test_a_sealed_store_is_sealed_again_after_a_removal(run):
    from spacr.store_seal import is_sealed, seal

    seal(run / "measurements")
    before = _tables(run)
    sir.remove_columns(run, [SKELETON], reason="x", apply=True, say=lambda _t: None)
    assert is_sealed(run / "measurements")
    sir.restore_columns(run, say=lambda _t: None)
    assert is_sealed(run / "measurements")
    for name, old in before.items():
        pd.testing.assert_frame_equal(old, _tables(run)[name])


def test_labelled_rows_of_two_definitions_are_not_trained_on_together(run):
    _redo(run, wells=["A1"])
    project = str(run / "measurements")
    with store.open(project) as opened:
        keys = opened.sql("SELECT object_key, well FROM cell ORDER BY well, object_key")
    chosen = [int(keys.loc[keys["well"] == w, "object_key"].iloc[0]) for w in plate.WELLS]
    store.edit(project, [{"table": "cell", "object_key": k, "column": "state", "value": v}
                         for k, v in zip(chosen, ("x", "y"))], kind="labels", source="test")
    with store.open(project) as opened:
        with pytest.raises(MixedFeatureDefinitionsError):
            opened.training("cell", "state", features=["cell_dapi_entropy_intensity"])
        found = opened.training("cell", "state", features=["cell_area"])
    assert len(found) == 2 and "feature_definitions" not in found
    assert np.isfinite(found["cell_area"]).all()


@pytest.mark.parametrize("phases", [["report"], ["ph_tables", "report"], ["aggregate", "report"], ["decode"]])
def test_a_new_project_has_nothing_to_refuse(tmp_path, phases):
    """The report phase of a first run is asked before the store exists."""
    from spacr.store_inf_repair import _refuse_after_recompute

    assert _refuse_after_recompute(str(tmp_path), phases) is None
    (tmp_path / "measurements").mkdir()
    assert _refuse_after_recompute(str(tmp_path), phases) is None
    assert [str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")] == ["measurements"]
