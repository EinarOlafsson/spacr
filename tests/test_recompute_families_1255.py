"""Item 1255: named feature families of a finished project are recomputed and only their columns replaced.

Three synthetic projects are run end to end: an OPS well of two
acquisitions (AF750 stored with a registration shift), an OPS well with a
rescued seam cell, and a classic Measure plate of three wells. Recomputing a
family whose definition is unchanged has to leave every table as it was; a
family with a test-only changed definition has to change its own columns
and nothing else. The run is stopped at three points and made again, rows
are removed on either side, and the recorded inputs are changed.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from spacr import measure, measurement_schema, ops_engine, store, store_inf_repair as sir
from spacr.cli_store import main as store_main
from spacr.ports import run_db_path
from spacr.store_seal import is_sealed, seal
from tests import test_ops_phenotype_run_v2 as run_v2
from tests import test_store_repair_inf_secondary_shift_1201h as shifted
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)

SPACR_TEST_LAYOUT = "v1"  # the shared OPS fixtures read the v1 folders


def _quiet(_text):
    """No progress lines."""


def _run(project, families, **options):
    """A recompute in this process."""
    options.setdefault("workers", 1)
    return sir.recompute_families(project, families, say=_quiet, **options)


def _tables(project):
    """``table -> DataFrame`` of every table of the store, in stored order."""
    with store.open(os.path.join(project, "measurements")) as opened:
        return {t: opened.sql(f'SELECT * FROM "{t}"') for t in opened.tables()}


def _files(project):
    """``path -> DataFrame`` of the run tables outside the store."""
    out = {}
    for folder, _dirs, names in os.walk(project):
        if os.sep + "measurements" in folder[len(str(project)):]:
            continue
        for name in names:
            if name.endswith(".parquet"):
                path = os.path.join(folder, name)
                out[os.path.relpath(path, project)] = pd.read_parquet(path)
    return out


def _same(before, after, changed=()):
    """Every table equals its earlier state outside ``changed``; returns the columns that differ."""
    assert sorted(before) == sorted(after)
    differ = set()
    for name, old in before.items():
        new = after[name]
        added = [c for c in new.columns if c not in old.columns]
        assert added in ([], ["feature_definitions"]), name
        assert changed or not added or new[added[0]].isna().all(), name
        new = new[[c for c in new.columns if c not in added]]
        assert list(old.columns) == list(new.columns), name
        for column in old.columns:
            nulled = (any(column.endswith(e) for e in changed) and new[column].isna().all()
                      and not old[column].isna().all())
            assert nulled or old[column].dtype == new[column].dtype, (name, column)
        for column in old.columns:
            if changed and column == "feature_definitions":
                assert set(new[column]) == {2}, name
            elif not old[column].equals(new[column]):
                differ.add(column)
    assert all(any(c.endswith(e) for e in changed) for c in differ), sorted(differ)
    return differ


#: The definitions of the code, which :func:`first_definitions` hides.
DEFINITIONS = ((measurement_schema, "FEATURE_DEFINITION_CHANGES",
                measurement_schema.FEATURE_DEFINITION_CHANGES),
               (measurement_schema, "FEATURE_DEFINITION_REMOVED",
                measurement_schema.FEATURE_DEFINITION_REMOVED),
               (sir, "_FAMILY_SINCE", sir._FAMILY_SINCE))


def _changed_entropy(monkeypatch, removed=()):
    """Test-only definitions 2: the entropy is that of definitions 1 plus 1, and ``removed`` is not written.

    The stored projects are measured with definitions 1, and every other
    column is measured with them too, so only the test's change is seen.
    """
    field, cells = measure._measure_field_objects, ops_engine._ph_measure_table

    def new(frame):
        """``frame`` under definitions 2."""
        for column in list(frame.columns):
            if str(column).endswith("_entropy_intensity"):
                frame[column] = frame[column] + 1.0
        return frame[[c for c in frame.columns
                      if not any(fnmatch.fnmatch(str(c), p) for p in removed)]]

    def objects(masks, arrays, settings, **options):
        """Measure's field with the definitions its settings name."""
        out = field(masks, arrays, {**settings, "feature_definitions": 1}, **options)
        if settings.get("feature_definitions") == 2:
            out["intensity"] = {k: new(f) for k, f in out["intensity"].items()}
        return out

    def table(task):
        """The OPS field with the definitions its task names."""
        found, *rest = cells({k: v for k, v in task.items() if k != "feature_definitions"})
        return (new(found) if task.get("feature_definitions") == 2 else found, *rest)

    monkeypatch.setattr(measure, "_measure_field_objects", objects)
    monkeypatch.setattr(ops_engine, "_ph_measure_table", table)
    monkeypatch.setattr(measurement_schema, "FEATURE_DEFINITION_CHANGES",
                        {2: ("*_entropy_intensity",)}, raising=False)
    monkeypatch.setattr(measurement_schema, "FEATURE_DEFINITION_REMOVED",
                        {2: dict.fromkeys(removed, "")}, raising=False)


@pytest.fixture(autouse=True)
def first_definitions(monkeypatch):
    """No definition has changed until :func:`_changed_entropy` says so.

    The real corrected definitions are recomputed in
    ``test_rescue_definitions_recompute_1670.py``.
    """
    monkeypatch.setattr(measurement_schema, "FEATURE_DEFINITION_CHANGES", {})
    monkeypatch.setattr(measurement_schema, "FEATURE_DEFINITION_REMOVED", {})
    monkeypatch.setattr(sir, "_FAMILY_SINCE", {})


@pytest.fixture
def ops(tmp_path, models):
    """A finished, sealed OPS well of two acquisitions."""
    shifted._write_tiles(tmp_path / "tiles")
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    run_v2._placed(db)
    extra = dict(shifted.EXTRA, ops_ph_texture=True, ops_ph_feature_definitions=1,
                 ops_ph_profile_features=["neighbours", "outside"])
    run_v2._run(tmp_path, ("ph_segment", "ph_measure"), **extra)
    run_v2._sequencing(db, tmp_path, pd.read_parquet(
        ops_engine._ph_cells_path(str(run), "A1")))
    run_v2._run(tmp_path, run_v2.FULL, **extra)
    seal(run / "measurements")
    return str(run)


def test_an_unchanged_family_gives_the_stored_values(ops):
    """Texture, histogram, ring and neighbour families of all four channels, AF750 read at its shift."""
    before, files = _tables(ops), _files(ops)
    report = _run(ops, ["homogeneity", "intensity-histogram", "outside", "neighbours",
                        "intensity_basic"])
    assert report["state"] == "complete" and report["wells"]["replaced"] == ["P_1/A1"]
    assert is_sealed(os.path.join(ops, "measurements"))
    assert not _same(before, _tables(ops)) and not _same(files, _files(ops))
    channels = report["check"]["channels"]
    assert set(channels) == {"dapi", "gfp", "a594", "af750"}
    assert "cell_af750_mean_intensity" in channels["af750"]
    assert report["columns"]["cell"] and all(report["check"]["compared"].values())


def test_the_record_names_code_version_and_sources(ops):
    _run(ops, ["intensity_entropy"])
    rows = sir.recompute_status(ops)["recomputed"]
    assert {r["table_name"] for r in rows} == {"cell", "nucleus", "cytoplasm"}
    row = rows[0]
    assert row["definition_version"] == 1 and row["code_sha"] and row["computed_at"]
    images, labels = json.loads(row["image_source"]), json.loads(row["label_source"])
    assert images["fields"] == labels["fields"] == 2 and images["digest_of"]
    assert labels["names"] == ["cells", "nuclei"] and labels["digest_of"] == ["sha256"]
    moved = json.loads(row["registration"])
    assert moved["recorded_in"] == "ops_phenotype: secondary_dy, secondary_dx"


def test_a_changed_family_replaces_its_columns_only_and_can_be_put_back(ops, monkeypatch):
    before, files = _tables(ops), _files(ops)
    _changed_entropy(monkeypatch)
    report = _run(ops, ["entropy"])
    after = _tables(ops)
    differ = _same(before, after, ("_entropy_intensity",))
    assert {f"{o}_{c}_entropy_intensity" for o in ("cell", "nucleus", "cytoplasm")
            for c in ("dapi", "gfp", "a594", "af750")} == differ
    for column in sorted(c for c in differ if c.startswith("cell_")):
        assert np.allclose(after["cell"][column], before["cell"][column] + 1.0, atol=1e-3)
    changed = _files(ops)
    assert _same(files, changed, ("_entropy_intensity",)) == differ
    for table in ("cell", "nucleus", "cytoplasm"):
        assert set(after[table]["feature_definitions"]) == {2}, table
    marker = os.path.join(ops, "A1", "phenotype_cells", "part_options.json")
    with open(marker, encoding="utf-8") as handle:
        assert json.load(handle)["feature_definitions"] == 2
    stamped = [v for v in sir._run_settings(os.path.join(ops, "measurements")).values()
               if v.get("ops_ph_feature_definitions") == 2]
    assert stamped
    stale = {m["name"] for m in report["outdated"]}
    assert {t for t in before if t.startswith(("genes_", "guides_"))} <= stale
    listed = {f["family"]: f for f in sir.feature_families(ops)}
    assert listed["intensity_entropy"]["computed_at"]
    assert not any(f["changed"] for f in listed.values())
    assert {r["definition_version"] for r in sir.recompute_status(ops)["recomputed"]} == {2}
    back = sir.restore_families(ops, say=_quiet)
    assert "cell_dapi_entropy_intensity" in next(
        f for f in sir.feature_families(ops) if f["family"] == "intensity_entropy")["changed"]
    assert back["wells"] == ["P_1/A1"] and back["outdated"] == []
    assert not _same(before, _tables(ops)) and not _same(files, _files(ops))
    assert sir.recompute_status(ops)["runs"][0]["state"] == "restored"
    with open(marker, encoding="utf-8") as handle:
        assert "feature_definitions" not in json.load(handle)
    assert not [v for v in sir._run_settings(os.path.join(ops, "measurements")).values()
                if v.get("ops_ph_feature_definitions") == 2]


def test_definitions_that_changed_together_are_replaced_together(ops, monkeypatch):
    """One changed family alone is refused; ``changed`` takes all, and removed columns become null."""
    before = _tables(ops)
    removed = ("cytoplasm_*_outside_*", "cytoplasm_enclosed")
    _changed_entropy(monkeypatch, removed)
    monkeypatch.setitem(measurement_schema.FEATURE_DEFINITION_CHANGES, 2,
                        ("*_entropy_intensity", "*_homogeneity_distance_*"))
    with pytest.raises(store.StoreError, match="homogeneity, intensity_entropy changed together"):
        _run(ops, ["entropy"])
    unchanged = _run(ops, ["neighbours"])
    assert unchanged["state"] == "complete" and unchanged["changed_elsewhere"]
    assert not _same(before, _tables(ops))
    report = _run(ops, ["changed"], removed_columns="null")
    assert report["families"] == ["homogeneity", "intensity_entropy"]
    after = _tables(ops)
    _same(before, after, ("_entropy_intensity", "_enclosed", *(
        c for c in before["cytoplasm"].columns if "_outside_" in c)))
    stored = {f.name: f.type for f in next(
        p for p in sir._Parts(os.path.join(ops, "measurements")).parts
        if p["table_name"] == "cytoplasm")["schema"]}
    assert stored["cytoplasm_enclosed"] == pa.uint8()
    gone = [c for c in before["cytoplasm"].columns
            if any(fnmatch.fnmatch(c, p) for p in removed)]
    assert len(gone) > 4 and after["cytoplasm"][gone].isna().all().all()
    assert after["cell"]["cell_enclosed"].equals(before["cell"]["cell_enclosed"])
    with pytest.raises(store.StoreError, match="no feature definition changed"):
        _run(ops, ["changed"])


def test_rounded_object_keys_do_not_move_a_value(ops, monkeypatch):
    """Finished plates hold ``object_key`` rounded to a multiple of 8; rows go by field and label."""
    import duckdb

    conn = duckdb.connect(os.path.join(ops, "measurements", "spacr.duckdb"))
    for table in ("cell", "nucleus", "cytoplasm"):
        conn.execute(f"UPDATE spacr_sealed__{table} SET object_key = (object_key // 8) * 8")
    conn.close()
    before = _tables(ops)
    assert before["cell"]["object_key"].duplicated().any()
    _changed_entropy(monkeypatch)
    report = _run(ops, ["entropy"])
    assert any("matched by field and label" in n for n in report["notes"])
    after = _tables(ops)
    _same(before, after, ("_entropy_intensity",))
    for column in ("cell_dapi_entropy_intensity", "cell_af750_entropy_intensity"):
        assert np.allclose(after["cell"][column], before["cell"][column] + 1, atol=1e-3)


def test_two_stored_rows_of_one_cell_are_refused(ops):
    import duckdb

    conn = duckdb.connect(os.path.join(ops, "measurements", "spacr.duckdb"))
    conn.execute("UPDATE spacr_sealed__cell SET object_label = 1 WHERE object_label = 2")
    conn.close()
    before = _tables(ops)
    with pytest.raises(store.StoreError, match="object key.s. of cell are not unique"):
        _run(ops, ["entropy"])
    assert not _same(before, _tables(ops))


def test_only_the_rows_a_rule_names_may_change(ops, monkeypatch):
    """An unchanged definition with known wrong rows: those change and are counted, no other row may."""
    before, files = _tables(ops), _files(ops)
    real = ops_engine._ph_measure_table
    wrong = {1}

    def corrected(task):
        """One neighbour more for the cells in ``wrong``."""
        table, *rest = real(task)
        mine = table["label"].isin(wrong)
        table.loc[mine, "cell_neighbors_within_50"] += 1
        return (table, *rest)

    monkeypatch.setattr(ops_engine, "_ph_measure_table", corrected)
    with pytest.raises(store.StoreError, match="cell_neighbors_within_50 of cells is not repro"):
        _run(ops, ["neighbours"])
    monkeypatch.setattr(sir, "AFFECTED_ROWS", [
        lambda reader, plate, well, field: [(re.compile("^cell_neighbors_within_"), [1])]])
    wrong.add(2)
    with pytest.raises(store.StoreError, match="is not reproduced in 1 row"):
        _run(ops, ["neighbours", "homogeneity"])
    assert not _same(before, _tables(ops))
    wrong.discard(2)
    report = _run(ops, ["neighbours", "homogeneity"])
    assert report["state"] == "complete"
    counts = report["changed_rows"]["P_1/A1"]
    assert counts["cells"] == {"neighbours": 2}
    after = _tables(ops)
    assert _same(before, after, ("cell_neighbors_within_50",)) == {"cell_neighbors_within_50"}
    old, new = before["cell"], after["cell"]
    touched = old["object_label"] == 1
    column = "cell_neighbors_within_50"
    assert counts["cell"] == {"neighbours": int(touched.sum())}
    assert (new.loc[touched, column] == old.loc[touched, column] + 1).all()
    assert new.loc[~touched].equals(old.loc[~touched])
    assert _same(files, _files(ops), (column,)) == {column}
    kept = {(r["table_name"], r["family"]): r["changed_rows"]
            for r in sir.recompute_status(ops)["recomputed"]}
    assert kept["cell", "neighbours"] == int(touched.sum())
    assert kept["cell", "homogeneity"] == kept["nucleus", "neighbours"] == 0


@pytest.mark.parametrize("where", ["measuring", "committing", "moving"])
def test_a_stopped_recompute_goes_on(ops, monkeypatch, where, caplog):
    """Stopped while measuring, inside the catalog transaction and before the run tables move."""
    before, files = _tables(ops), _files(ops)
    _changed_entropy(monkeypatch)

    class Killed(BaseException):
        """The process ends here."""

    name = {"measuring": "_field_problems", "committing": "_record_well",
            "moving": "_finish_files"}[where]
    real = getattr(sir, name)

    def stop(*args, **kwargs):
        """End the run once, at the point tested."""
        if where == "moving" and len(args) == 1:
            return real(*args, **kwargs)
        if where == "measuring" and not os.path.isdir(os.path.join(
                ops, "measurements.recompute", "never")) and stop.calls < 6:
            stop.calls += 1
            return real(*args, **kwargs)
        raise Killed

    stop.calls = 0
    with monkeypatch.context() as patch:
        patch.setattr(sir, name, stop)
        with pytest.raises(Killed):
            _run(ops, ["entropy"])
    middle = _tables(ops)
    if where == "moving":
        assert _same(before, middle, ("_entropy_intensity",))
        assert sir.recompute_status(ops)["runs"][0]["state"] == "running"
        store._WARNED_RECOMPUTE.clear()
        with caplog.at_level("WARNING", logger="spacr.store"):
            _tables(ops)
        assert "is not complete" in caplog.text
    else:
        assert not _same(before, middle)
    assert not _same(files, _files(ops)) or where == "moving"
    report = _run(ops, ["entropy"])
    assert report["state"] == "complete"
    assert len(_same(before, _tables(ops), ("_entropy_intensity",))) == 12
    assert len(_same(files, {k: v for k, v in _files(ops).items()}, ("_entropy_intensity",))) == 12
    assert not [n for _d, _s, names in os.walk(ops) for n in names if "recompute-" in n]


def test_a_stored_row_without_a_measurement_leaves_the_well(ops, monkeypatch):
    before = _tables(ops)
    real = ops_engine._ph_measure_table

    def short(task):
        """The measurement without its last cell."""
        table, *rest = real(task)
        return (table.iloc[:-1], *rest)

    monkeypatch.setattr(ops_engine, "_ph_measure_table", short)
    with pytest.raises(store.StoreError, match="1 stored row.s. of cells are not in the new"):
        _run(ops, ["entropy"])
    assert not _same(before, _tables(ops))


def test_changed_settings_are_refused_by_name(ops):
    before = _tables(ops)
    marker = os.path.join(ops, "A1", "phenotype_cells", "part_options.json")
    with open(marker, encoding="utf-8") as handle:
        options = json.load(handle)
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump(dict(options, zernike=True), handle)
    with pytest.raises(store.StoreError, match="zernike is False now and was True"):
        _run(ops, ["entropy"])
    assert not _same(before, _tables(ops))


def test_a_missing_shift_or_another_shift_is_refused(ops):
    rows = shifted._phenotype(ops)
    moved = rows.assign(secondary_dy=rows["secondary_dy"].astype(float) + 2)
    ops_engine._replace_well_rows(run_db_path(ops), "ops_phenotype", moved, run_v2.PLATE, "A1")
    with pytest.raises(store.StoreError, match="cell_af750_|registration digest"):
        _run(ops, ["intensity_entropy"])
    lost = rows.assign(secondary_dy=rows["secondary_dy"].astype(float).where(rows["site"] == 0))
    ops_engine._replace_well_rows(run_db_path(ops), "ops_phenotype", lost, run_v2.PLATE, "A1")
    with pytest.raises(store.StoreError, match="has no stored secondary shift"):
        _run(ops, ["intensity_entropy"])


def test_missing_images_labels_families_and_disk_are_named(ops, monkeypatch):
    with pytest.raises(store.StoreError, match="holds no column of object_summary, and measuring"):
        _run(ops, ["object_summary"])
    with pytest.raises(store.StoreError, match="'wings' is not a feature family"):
        _run(ops, ["wings"])
    with monkeypatch.context() as patch:
        patch.setattr(sir.shutil, "disk_usage", lambda _p: type("U", (), {"free": 10}))
        with pytest.raises(store.StoreError, match="GB are needed on the disk"):
            _run(ops, ["entropy"])
    with monkeypatch.context() as patch:
        patch.setattr(sir, "_mask_path", lambda *a: os.path.join(ops, "no-labels"))
        with pytest.raises(store.StoreError, match="its labels .*no-labels are not there"):
            _run(ops, ["entropy"])


def test_a_dry_run_writes_nothing_to_the_store(ops):
    path = os.path.join(ops, "measurements", "spacr.duckdb")
    with open(path, "rb") as handle:
        before = handle.read()
    report = _run(ops, ["entropy"], dry_run=True)
    assert report["state"] == "dry run" and report["estimate"]["fields"] == 2
    assert report["disk"]["total"] > 0
    with open(path, "rb") as handle:
        assert handle.read() == before


@pytest.fixture
def rescued(tmp_path, monkeypatch):
    """A two-field OPS well measured from its images, with one seam cell rescued into field 1."""
    from tests import test_seam_rescue_1139b as seam

    tiles = tmp_path / "tiles"
    tiles.mkdir()
    rng = np.random.default_rng(1)
    for site in (0, 1):
        for name in ("DAPI", "GFP"):
            tifffile.imwrite(tiles / f"20X_DAPI-GFP_A1_{name}_Site-{site}.tif",
                             rng.integers(50, 900, (seam.SIDE, seam.SIDE)).astype(np.uint16))
    plain = seam._settings
    monkeypatch.setattr(seam, "_settings", lambda **extra: plain(
        phenotype_source=str(tiles), ops_ph_register_files="none", ops_ph_feature_definitions=1,
        ops_ph_profile_features=["neighbours", "outside"], **extra))
    run = tmp_path / "run"
    run.mkdir()
    db, report = seam._run(run, seam.NORMAL + [seam.SEAM], raw=True)
    assert report["cells_rescued"] == 1
    index = ops_engine._index_tiles(str(tiles), "uncycled")
    settings = seam._settings()
    ops_engine._ph_fields(db, seam.PLATE, "A1", index["A1"], settings, False, str(run),
                          segment=False, measure=True)
    ops_engine._ph_cross_field_ownership(db, seam.PLATE, "A1", settings, str(run))
    ops_engine._ph_tables(db, seam.PLATE, ["A1"], settings, str(run))
    return str(run)


def test_neighbour_and_ring_values_change_only_beside_a_rescued_cell(rescued):
    """Every row but those the rule of item 1253 names is reproduced, and the changed rows are counted."""
    before = _tables(rescued)
    report = _run(rescued, ["neighbours", "outside"])
    after = _tables(rescued)
    allowed = {}
    if hasattr(ops_engine, "_ph_context_rows"):
        stored = pd.read_parquet(ops_engine._ph_cross_field_path(rescued, "A1"))
        rows = ops_engine._ph_context_rows(rescued, "A1", stored, ops_engine._ph_mask_paths(
            rescued, "P1", "A1", sir._recompute_job(sir._project_store(rescued), ["neighbours"],
                                                    rescued, 0.0)["settings"].popitem()[1]))
        for kind in rows.values():
            for feature, keys in kind.items():
                allowed.setdefault(feature.split("_")[0], set()).update(keys)
    for table in ("cell", "nucleus", "cytoplasm"):
        old, new = before[table], after[table]
        keys = list(zip(old["field"].astype(int), old["object_label"].astype(int)))
        differ = np.zeros(len(old), bool)
        for column in old.columns:
            if not old[column].equals(new[column]):
                assert sir.family_of(column) in ("neighbours", "outside_ring"), column
                differ |= ~((old[column] == new[column])
                            | (old[column].isna() & new[column].isna())).to_numpy(bool)
        assert {k for k, d in zip(keys, differ) if d} <= allowed.get(table, set())
        counted = report["changed_rows"]["P1/A1"].get(table, {})
        assert max(counted.values(), default=0) <= differ.sum() <= sum(counted.values())


def test_a_rescued_cell_is_recomputed_on_its_rescue_masks(rescued, monkeypatch):
    run = rescued
    before, files = _tables(str(run)), _files(str(run))
    assert (before["cell"]["owner_status"] == "rescued").sum() == 1
    same = _run(str(run), ["intensity_histogram"])
    assert "P1/A1/rescue-1" in same["check"]["fields"]
    assert not _same(before, _tables(str(run))) and not _same(files, _files(str(run)))
    _changed_entropy(monkeypatch)
    _run(str(run), ["entropy"])
    after = _tables(str(run))["cell"]
    assert np.allclose(after["cell_gfp_entropy_intensity"],
                       before["cell"]["cell_gfp_entropy_intensity"] + 1, atol=1e-3)
    path = os.path.relpath(ops_engine._ph_rescued_path(str(run), "A1"), run)
    assert np.allclose(_files(str(run))[path]["cell_dapi_entropy_intensity"],
                       files[path]["cell_dapi_entropy_intensity"] + 1, atol=1e-3)


def _classic_plate(folder, **changed):
    """A finished, sealed Measure plate: three wells of one field, every object role."""
    from spacr.measure import measure_crop
    from spacr.settings import get_measure_crop_settings
    from tests.test_column_name_canonicalization import _merged_stack

    root = folder / "plate1"
    (root / "merged").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for well in ("A01", "A02", "B01"):
        np.save(root / "merged" / f"plate1_{well}_F001.npy", _merged_stack(rng))
    settings = get_measure_crop_settings(settings={})
    settings.update({
        "src": str(root / "merged"), "channels": [0, 1], "cell_mask_dim": 2,
        "nucleus_mask_dim": 3, "pathogen_mask_dim": 4, "organelle_mask_dim": 5,
        "summarize_organelles_by": ["cell"], "save_measurements": True, "save_png": False,
        "save_arrays": False, "plot": False, "verbose": False, "timelapse": False,
        "crop_mode": ["cell"], "normalize": [1, 99], "normalize_by": "png",
        "experiment": "exp", "n_jobs": 1, "test_mode": False, "cytoplasm": True,
        "cell_min_size": 0, "nucleus_min_size": 0, "pathogen_min_size": 0,
        "organelle_min_area": 0, "number_of_organelles": 1, "homogeneity": True,
        "feature_definitions": 1,
        "profile_features": ["cytoskeleton", "granularity", "neighbours"], **changed})
    measure_crop(dict(settings))
    from spacr.measurement_store import forget_sessions

    forget_sessions()
    seal(root / "measurements")
    return str(root)


def test_a_missing_run_table_is_named_before_anything_is_written(rescued):
    """The per-cell table, the rescued cells, the ownership table and the rescue masks."""
    before = _tables(rescued)
    for path in (ops_engine._ph_cells_path(rescued, "A1"),
                 ops_engine._ph_rescued_path(rescued, "A1"),
                 ops_engine._ph_cross_field_path(rescued, "A1"),
                 os.path.dirname(str(ops_engine._ph_rescue_path(rescued, "A1", 1)))):
        os.rename(path, path + ".away")
        with pytest.raises(store.StoreError, match="nothing was replaced") as why:
            _run(rescued, ["neighbours", "outside"])
        assert os.path.basename(path) in str(why.value), (path, str(why.value))
        assert not _same(before, _tables(rescued))
        os.rename(path + ".away", path)
    assert _run(rescued, ["neighbours", "outside"])["state"] == "complete"


@pytest.fixture
def classic(tmp_path):
    """:func:`_classic_plate` with the settings of an older project."""
    return _classic_plate(tmp_path)


def test_classic_families_measured_without_are_added_and_equal_a_new_run(
        classic, tmp_path, monkeypatch):
    """Gabor and the cytoplasm ring inside the cell border, with the change of definitions."""
    for where, name, value in DEFINITIONS:
        monkeypatch.setattr(where, name, value)
    before = _tables(classic)
    report = _run(classic, ["changed", "gabor"], removed_columns="null")
    assert report["state"] == "complete"
    assert {sir.family_of(c) for c in report["added"]} == {"gabor", "inside_ring"}
    after, new = _tables(classic), _tables(_classic_plate(
        tmp_path / "new", feature_definitions=2,
        profile_features=["cytoskeleton", "granularity", "neighbours", "texture_gabor"]))
    for name, table in new.items():
        if name not in ("cell", "nucleus", "pathogen", "organelle", "cytoplasm"):
            continue
        mine = [c for c in table if sir.family_of(c) in (
            "gabor", "inside_ring", "homogeneity", "intensity_entropy", "skeleton")]
        assert mine and set(mine) <= set(after[name])
        for column in mine:
            np.testing.assert_allclose(
                after[name][column].to_numpy(float), table[column].to_numpy(float),
                rtol=1e-6, err_msg=column)
    sir.restore_families(classic, say=_quiet)
    back = _tables(classic)
    for name, table in before.items():
        assert list(back[name][list(table)]) == list(table)
        assert not {sir.family_of(c) for c in back[name]} & {"gabor", "inside_ring"}


def test_classic_unchanged_families_give_the_stored_values(classic):
    before = _tables(classic)
    merged = {n: os.stat(os.path.join(classic, "merged", n)).st_mtime_ns
              for n in os.listdir(os.path.join(classic, "merged"))}
    report = _run(classic, ["skeleton", "outside-ring", "homogeneity", "granularity",
                            "neighbours", "intensity_histogram"], workers=2)
    assert report["kind"] == "classic" and report["state"] == "complete"
    assert len(report["wells"]["replaced"]) == 3
    assert not _same(before, _tables(classic))
    assert merged == {n: os.stat(os.path.join(classic, "merged", n)).st_mtime_ns
                      for n in os.listdir(os.path.join(classic, "merged"))}


def test_classic_one_well_with_a_missing_row_is_left_and_the_plate_is_not_complete(
        classic, monkeypatch):
    before = _tables(classic)
    _changed_entropy(monkeypatch)
    inner = measure._measure_crop_core

    def short(index, times, file, settings, *rest):
        """Well B01 measured without its last cell."""
        if "B01" not in file:
            return inner(index, times, file, settings, *rest)
        real = measure._read_field_or_leave_out

        def erased(*args):
            """The field with label 3 removed from every label plane."""
            data = np.array(real(*args))
            data[..., 2:][data[..., 2:] == 3] = 0
            return data

        with monkeypatch.context() as patch:
            patch.setattr(measure, "_read_field_or_leave_out", erased)
            return inner(index, times, file, settings, *rest)

    with monkeypatch.context() as patch:
        patch.setattr(measure, "_measure_crop_core", short)
        report = _run(classic, ["entropy"], sample=1)
    assert report["state"] == "incomplete"
    (well, why), = report["wells"]["refused"].items()
    assert well.endswith("r2c1") and "1 stored row(s) of cell are not in the new" in why[0]
    assert len(report["wells"]["replaced"]) == 2
    after = _tables(classic)
    left = before["cell"]["well"] == "r2c1"
    column = "cell_channel_1_entropy_intensity"
    assert after["cell"].loc[left, column].equals(before["cell"].loc[left, column])
    assert np.allclose(after["cell"].loc[~left, column],
                       before["cell"].loc[~left, column] + 1, atol=1e-3)
    status = sir.recompute_status(classic)
    assert status["runs"][0]["state"] == "incomplete" and status["runs"][0]["wells_done"] == 2
    with pytest.raises(store.StoreError, match="is not complete, and this call differs"):
        _run(classic, ["homogeneity"])
    assert _run(classic, ["entropy"])["state"] == "complete"
    assert _same(before, _tables(classic), ("_entropy_intensity",))


def test_classic_well_by_well_then_complete(classic, monkeypatch):
    before = _tables(classic)
    _changed_entropy(monkeypatch)
    first = _run(classic, ["entropy"], wells=["r1c1"])
    assert first["state"] == "incomplete" and len(first["wells"]["to_do"]) == 2
    assert _run(classic, ["entropy"])["state"] == "complete"
    sir.restore_families(classic, say=_quiet)
    assert not _same(before, _tables(classic))


def test_classic_changed_labels_and_missing_fields_are_refused(classic):
    path = os.path.join(classic, "merged", "plate1_A01_F001.npy")
    data = np.load(path)
    kept = data.copy()
    data[6, 6, 2] = 0
    np.save(path, data)
    with pytest.raises(store.StoreError, match="is not reproduced in 1 row"):
        _run(classic, ["entropy"])
    np.save(path, kept)
    os.rename(path, path + ".away")
    with pytest.raises(store.StoreError, match="1 measured field.s. are not in"):
        _run(classic, ["entropy"])


def test_every_measured_column_has_one_family():
    """Each block's columns fall in the families that name the block."""
    size = 64
    yy, xx = np.mgrid[:size, :size]
    cells, nuclei = np.zeros((size, size), np.int32), np.zeros((size, size), np.int32)
    for index, (y, x) in enumerate(((16, 16), (16, 46), (46, 16), (46, 46)), 1):
        cells[np.hypot(yy - y, xx - x) < 11] = index
        nuclei[np.hypot(yy - y, xx - x) < 5] = index
    image = np.random.default_rng(0).normal(100, 20, (size, size, 2)).astype(np.float32)
    from spacr.ops_sample import _measure_phenotype_field

    def columns(**options):
        """The measured columns."""
        return set(_measure_phenotype_field(nuclei, cells, image, ["DAPI", "A594"],
                                            **options).columns)

    base = columns(texture=False)
    assert {c for c in base if sir.family_of(c) is None} == {
        "label", "centroid_row", "centroid_col"}
    blocks = {n: dict(profile_features=[n]) for n in (
        *measure.PROFILE_FEATURE_FAMILIES, *measure.MEASURE_BLOCK_FAMILIES)}
    blocks.update(texture=dict(texture=True), funk=dict(funk_features=True))
    for block, options in blocks.items():
        for column in columns(**dict(dict(texture=False), **options)) - base:
            family = sir.family_of(column)
            assert family and block in sir.FEATURE_FAMILIES[family]["needs"], (block, column)


def test_the_commands_list_check_and_report(ops, capsys):
    assert store_main(["feature-families"]) == 0
    assert "homogeneity: grey-level" in capsys.readouterr().out
    assert store_main(["feature-families", ops]) == 0
    out = capsys.readouterr().out
    assert "skeleton" in out and "not in this project" in out
    assert "cell_af750_homogeneity_distance_2" in out
    assert store_main(["recompute-features", ops, "--family", "entropy", "--dry-run"]) == 0
    assert "dry run" in capsys.readouterr().out
    assert store_main(["recompute-features", ops, "--family", "object_summary"]) == 1
    assert store_main(["recompute-features", ops, "--family", "entropy", "--workers", "1"]) == 0
    assert "complete; 1 well(s) replaced" in capsys.readouterr().out
    assert store_main(["recompute-features", ops, "--status"]) == 0
    assert "out of date: table genes_" in capsys.readouterr().out
    assert store_main(["recompute-features", ops, "--restore"]) == 0
    assert "put back" in capsys.readouterr().out
