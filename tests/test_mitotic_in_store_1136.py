"""Item 1136: ``mitotic`` is called where the store's phenotype tables are written.

Plate A's plate-layout run had no aggregate phase, and the only mitotic call
lived there, so ``mitotic`` was null in every row of ``cell__keys`` and
``nucleus__keys`` and an "interphase only" filter kept mitotic cells.

Checked: a plate-layout run without the aggregate phase writes a mitotic call
for every row; with the aggregate phase (per-well layout) the store's calls
equal the aggregate's own; a key column null in every row is warned about and
listed in the ph_tables report; and ``spacr store backfill-mitotic`` fills the
null rows of an older store, leaves every other column equal, changes nothing
with ``--dry-run``, and leaves the store as it was when it fails.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pc = pytest.importorskip("pyarrow.compute")
pytest.importorskip("duckdb")

from spacr import cli_store, ops_engine, store                    # noqa: E402
from tests import test_ops_phenotype_run_v2 as fixture             # noqa: E402
from tests.test_ops_phtables_store import (                        # noqa: E402,F401
    PLATE, _build, _tables, shipped_dtype_map)

models = fixture.models


def _keys(folder, table):
    """Every row of ``table``'s key table, read from its files."""
    root = os.path.join(folder, "tables", f"{table}__keys")
    parts = [os.path.join(here, name) for here, _dirs, names in os.walk(root)
             for name in names if name.endswith(".parquet")]
    assert parts, root
    return pd.concat([pq.read_table(p).to_pandas() for p in parts],
                     ignore_index=True)


def _run_plate(root, layout, phases, dna_z=0.5):
    """The synthetic plate run end to end; DNA and area varied so calls differ."""
    from spacr.tabular import read_table

    root.mkdir()
    sites = (1, 2, 10)
    # Item 1138: the per-well ("split") layout is the npz mask format now that
    # ops_ph_store_layout is retired; "plate" is the default field-label layout.
    settings = {**fixture.SETTINGS,
                "ops_ph_image_format": "npz" if layout == "split" else "ome-zarr",
                "dst_root": str(root / "run"), "phenotype_source": str(root / "tiles"),
                "ops_design": str(root / "design.csv"), "ops_merged_root": str(root / "nas"),
                "ops_crop_masks": False, "ops_crop_control_fraction": 0.0,
                "ops_ph_measure_gpu": False, "ops_mitotic_dna_z": dna_z}
    fixture._write_tiles(root / "tiles", sites=sites)
    run = root / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    fixture._placed(db, sites=sites)
    ops_engine.run_ops(settings, phases=("ph_segment", "ph_measure"))
    path = ops_engine._ph_cells_path(str(run), "A1")
    cells = read_table(path, canonicalise=False, report=None)
    rng = np.random.default_rng(3)
    cells["nucleus_dapi_mean_intensity"] = rng.gamma(4, 250, len(cells))
    cells["nucleus_area"] = rng.uniform(100, 400, len(cells))
    cells.to_parquet(path, index=False)
    fixture._sequencing(db, root, cells)
    report = ops_engine.run_ops(settings, phases=phases)
    return report, db, run


NO_AGGREGATE = tuple(p for p in fixture.FULL if p != "aggregate")


def test_a_plate_layout_run_without_aggregate_writes_mitotic(tmp_path, models):
    report, _db, run = _run_plate(tmp_path / "plate", "plate", NO_AGGREGATE)
    assert "aggregate" not in report
    folder = report["ph_tables"]["store"]
    for table in ("cell", "nucleus"):
        keys = _keys(folder, table)
        assert len(keys)
        assert keys["mitotic"].notna().all(), table
        assert set(keys["mitotic"].astype(int)) <= {0, 1}
    assert report["ph_tables"]["wells"]["A1"]["mitotic"]["called"] is True
    for table, wells in report["ph_tables"]["all_null_key_columns"].items():
        assert "mitotic" not in wells.get("A1", []), table


def test_the_per_well_layout_equals_the_aggregate_calls(tmp_path, models):
    report, db, _run = _run_plate(tmp_path / "split", "split", fixture.FULL, dna_z=-10.0)
    aggregated = ops_engine._ph_genotype_frame(
        db, PLATE, report["aggregate"]["outputs"]["cells_table"])
    assert aggregated["mitotic"].astype(bool).any()
    assert not aggregated["mitotic"].astype(bool).all()
    expected = {(int(s), int(l)): int(bool(m)) for s, l, m in zip(
        aggregated["site"], aggregated["label"], aggregated["mitotic"])}
    for table in ("cell", "nucleus", "cytoplasm"):
        keys = _keys(report["ph_tables"]["store"], table)
        found = {(int(f[1:]), int(l)): int(m) for f, l, m in zip(
            keys["fieldID"], keys["object_label"], keys["mitotic"])}
        shared = expected.keys() & found.keys()
        assert shared == expected.keys()
        assert {k: found[k] for k in shared} == expected, table


def test_the_rule_with_a_reference_equals_the_reference_alone():
    from spacr.gene_measurement_compare import mitotic_calls

    rng = np.random.default_rng(1)
    cells = pd.DataFrame({"well": "A1", "dna": rng.gamma(4, 250, 300),
                          "area": rng.uniform(100, 400, 300)})
    reference = np.arange(300) % 3 != 0
    alone = mitotic_calls(cells[reference], dna="dna", area="area", dna_z=1.0)
    both = mitotic_calls(cells, dna="dna", area="area", dna_z=1.0,
                         reference=reference)
    assert alone.any()
    assert both[reference].tolist() == alone.tolist()


def test_an_all_null_key_column_warns_and_is_reported(tmp_path, monkeypatch):
    run, _cells = _build(tmp_path)
    monkeypatch.setattr(ops_engine, "_ph_well_mitotic", lambda *a, **k: (
        np.full(len(a[7]), np.nan), {"called": False, "reason": "test"}))
    with pytest.warns(UserWarning, match="mitotic"):
        report = _tables(run)
    nulls = report["all_null_key_columns"]
    for table in ("cell", "nucleus", "cytoplasm"):
        assert "mitotic" in nulls[table]["A1"]
        assert "timeID" not in nulls[table]["A1"]
    saved = json.loads(json.dumps(report, default=str))
    assert saved["all_null_key_columns"]["cell"]["A1"]


def test_a_called_well_reports_no_null_mitotic(tmp_path):
    run, _cells = _build(tmp_path)
    report = _tables(run)
    assert report["wells"]["A1"]["mitotic"]["called"] is True
    assert all("mitotic" not in wells.get("A1", [])
               for wells in report["all_null_key_columns"].values())
    assert _keys(report["store"], "cell")["mitotic"].notna().all()


def _hashes(folder):
    """``relative path -> sha256`` of every file of a store but its lock."""
    out = {}
    for here, _dirs, files in os.walk(folder):
        for name in files:
            if name.endswith(".lock") or name.endswith(".wal"):
                continue
            path = os.path.join(here, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, folder)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return out


@pytest.fixture
def old_store(tmp_path, monkeypatch):
    """A store written as before item 1136 (mitotic null), and the calls a run now gives."""
    fresh, _cells = _build(tmp_path / "fresh")
    _tables(fresh)
    now = {t: _keys(str(fresh / "measurements"), t) for t in
           ("cell", "nucleus", "cytoplasm")}
    run, _cells = _build(tmp_path / "old")
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, "_ph_well_mitotic", lambda *a, **k: (
            np.full(len(a[7]), np.nan), {"called": False, "reason": "pre-1136"}))
        with pytest.warns(UserWarning):
            _tables(run)
    folder = str(run / "measurements")
    assert _keys(folder, "cell")["mitotic"].isna().all()
    return folder, now


def _parts(folder, table):
    """The registered main part of ``table`` as an Arrow table."""
    with store.open(folder) as opened:
        path = [f["path"] for f in opened._files if f["table_name"] == table]
    assert len(path) == 1
    return pq.read_table(os.path.join(folder, path[0]))


def test_backfill_fills_mitotic_and_nothing_else(old_store):
    folder, now = old_store
    before = {t: _parts(folder, t) for t in ("cell", "nucleus", "cytoplasm")}
    keys_before = {t: _keys(folder, t) for t in before}
    report = ops_engine.backfill_mitotic(folder)
    assert report["filled"] == sum(b.num_rows for b in before.values())
    assert report["still_null"] == 0 and report["disagree"] == 0
    for table, old in before.items():
        new = _parts(folder, table)
        assert new.column_names == old.column_names
        for name in old.column_names:
            if name != "mitotic":
                assert new.column(name).type == old.column(name).type
                assert new.column(name).equals(old.column(name)), name
        keys = _keys(folder, table)
        for name in keys.columns:
            if name not in ("mitotic", "_part"):
                pd.testing.assert_series_equal(keys[name], keys_before[table][name])
        assert keys["mitotic"].tolist() == now[table]["mitotic"].tolist()
        assert new.column("mitotic").to_pylist() == keys["mitotic"].tolist()
    with store.open(folder, verify="full") as opened:
        assert opened.query(table="cell")["mitotic"].notna().all()
    again = ops_engine.backfill_mitotic(folder)
    assert again["filled"] == 0 and again["registered"] is None


def test_backfill_dry_run_changes_nothing(old_store):
    folder, _now = old_store
    first = _hashes(folder)
    report = ops_engine.backfill_mitotic(folder, dry_run=True)
    assert report["dry_run"] and report["filled"] > 0
    assert report["registered"] is None
    assert _hashes(folder) == first
    assert _keys(folder, "cell")["mitotic"].isna().all()


def test_a_failed_backfill_leaves_the_store_as_it_was(old_store, monkeypatch):
    folder, _now = old_store
    first = _hashes(folder)
    checked = []
    real = store._check_filled

    def fail_on_second(*args, **kwargs):
        checked.append(1)
        real(*args, **kwargs)
        if len(checked) == 2:
            raise store.StoreError("injected")

    monkeypatch.setattr(store, "_check_filled", fail_on_second)
    with pytest.raises(store.StoreError, match="injected"):
        ops_engine.backfill_mitotic(folder)
    assert _hashes(folder) == first
    monkeypatch.setattr(store, "_check_filled", real)

    def broken_register(*args, **kwargs):
        raise RuntimeError("register failed")

    monkeypatch.setattr(store, "register", broken_register)
    with pytest.raises(RuntimeError, match="register failed"):
        ops_engine.backfill_mitotic(folder)
    assert _hashes(folder) == first
    with store.open(folder, verify="full") as opened:
        assert opened.query(table="cell")["mitotic"].isna().all()


def test_a_part_that_would_change_beyond_mitotic_is_refused(old_store, monkeypatch):
    folder, _now = old_store
    first = _hashes(folder)
    real = store.WellWriter.append

    def tamper(self, frame, **kwargs):
        index = frame.schema.get_field_index("object_label")
        column = pc.add(frame.column(index), 1).cast(
            frame.schema.field(index).type)
        return real(self, frame.set_column(index, frame.schema.field(index), column),
                    **kwargs)

    monkeypatch.setattr(store.WellWriter, "append", tamper)
    with pytest.raises(store.StoreError, match="object_label"):
        ops_engine.backfill_mitotic(folder)
    assert _hashes(folder) == first


def test_the_cli_runs_the_backfill(old_store, capsys):
    folder, _now = old_store
    assert cli_store.main(["backfill-mitotic", folder, "--dry-run", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and out["filled"] > 0
    assert _keys(folder, "cell")["mitotic"].isna().all()
    assert cli_store.main(["backfill-mitotic", folder]) == 0
    assert "filled" in capsys.readouterr().out
    assert _keys(folder, "cell")["mitotic"].notna().all()


def test_dry_run_reports_per_well_fractions(old_store, capsys):
    """The dry run reports rows, fill counts and the mitotic fraction per well and table."""
    folder, now = old_store
    first = _hashes(folder)
    report = ops_engine.backfill_mitotic(folder, dry_run=True)
    assert _hashes(folder) == first
    assert report["parts"]
    for part in report["parts"]:
        planted = now[part["table"]]["mitotic"].to_numpy(float)
        planted = planted[~np.isnan(planted)]
        assert part["rows"] == part["filled"] == part["null_before"]
        assert part["true_after"] == int((planted == 1).sum())
        assert part["fraction_after"] == pytest.approx(
            (planted == 1).sum() / len(planted))
    assert cli_store.main(["backfill-mitotic", folder, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "mitotic fraction" in out
    assert _hashes(folder) == first


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
