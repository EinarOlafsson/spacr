"""Item 1139h: ``reown-fields`` writes the store, the one source of truth.

Before, a non-dry ``spacr store reown-fields`` wrote the new owners and the
rescued cells only to the run folder's per-copy tables
(``ops_phenotype_cells_<well>``, ``ops_maskpass_<well>``,
``ops_cross_field_<well>``); the store's ``cell`` table, which the Database
Browser, Classify, the aggregate's readers and ``ph_tables`` users read,
kept the OLD ownership.

RATCHET: a store written from a stale ownership table (one owner flipped
to the other copy, the seam cell not rescued) is re-owned without a dry
run; afterwards the store ``cell`` table equals the new ownership table row
for row -- the owned set, ``owner_status`` and the rescue provenance
(``rescue_source_field``, ``rescue_source_label``,
``rescue_clipped_fraction``) in the key vocabulary's dtypes -- and a dry
run leaves every byte of the store as it was. ``ph_tables``, ``merge`` and
``aggregate`` carry ``owner_status`` to their outputs.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine, store
from tests.test_seam_rescue_1139b import NORMAL, PLATE, SEAM, _run, _settings
from tests.test_ops_phenotype_run_v2 import (  # noqa: F401  (fixtures)
    FULL, _run as _run_v2, measured, models)

_PROVENANCE = list(ops_engine._PH_OWNER_PROVENANCE)


def _stale(root):
    """Make the ownership table an older one: the seam cell not rescued
    (owned by its farther copy) and one normal seam cell owned by its other
    copy. Returns the table as it was."""
    path = ops_engine._ph_cross_field_path(str(root), "A1")
    good = pd.read_parquet(path)
    table = good[~(good["is_owner"] & good["rescue_source_field"].notna())
                 ].copy()
    seam = table["owner_status"] == "rescued"
    for name in ("rescue_source_field", "rescue_source_label",
                 "rescue_clipped_fraction"):
        table.loc[seam, name] = np.nan
    first = table[seam].iloc[0]
    table.loc[seam, ["owner_field", "owner_label"]] = [first["site"],
                                                       first["label"]]
    table.loc[seam, "owner_status"] = "nearest_missed"
    pairs = table[(table["n_copies"] == 2) & ~seam]
    component = pairs["component"].iloc[0]
    other = pairs[(pairs["component"] == component) & ~pairs["is_owner"]
                  ].iloc[0]
    mine = table["component"] == component
    table.loc[mine, ["owner_field", "owner_label"]] = [other["site"],
                                                       other["label"]]
    table["is_owner"] = ((table["site"] == table["owner_field"])
                         & (table["label"] == table["owner_label"]))
    table.to_parquet(path)
    return good


def _store_cells(root):
    """The store ``cell`` table, every column."""
    with store.open(os.path.join(str(root), "measurements")) as opened:
        return opened.query(table="cell")


def _owned_rows(root):
    """The owned, whole copies of the ownership table, as the store keys them."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    owned = table[table["is_owner"].astype(bool)
                  & ~table["touches_field_edge"].astype(bool)]
    return owned.assign(field=owned["site"].astype(np.int64),
                        object_label=owned["label"].astype(np.int64))


def _compare(cells, owned):
    """The store rows equal the owned copies, row for row."""
    key = ["field", "object_label"]
    found = cells.assign(field=cells["field"].astype(np.int64),
                         object_label=cells["object_label"].astype(np.int64)
                         ).sort_values(key).reset_index(drop=True)
    expected = owned.sort_values(key).reset_index(drop=True)
    assert found[key].values.tolist() == expected[key].values.tolist()
    assert found["owner_status"].tolist() == expected["owner_status"].tolist()
    for name in ("rescue_source_field", "rescue_source_label"):
        assert (found[name].astype("Float64").tolist()
                == pd.array(expected[name], dtype="Float64").tolist()), name
    assert np.allclose(found["rescue_clipped_fraction"].to_numpy(float),
                       expected["rescue_clipped_fraction"].to_numpy(float),
                       equal_nan=True)


def _digest(folder):
    """Every file under ``folder`` with its sha256."""
    out = {}
    for base, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(base, name)
            with open(path, "rb") as handle:
                out[os.path.relpath(path, folder)] = hashlib.sha256(
                    handle.read()).hexdigest()
    return out


@pytest.fixture
def stale_store(tmp_path, monkeypatch):
    """A two-field run whose store was written from a stale ownership table."""
    db, report = _run(tmp_path, NORMAL + [SEAM], raw=True,
                      monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    good = _stale(tmp_path)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(tmp_path))
    return tmp_path, db, good


def test_a_reown_writes_the_store_cell_table_row_for_row(stale_store):
    root, _db, good = stale_store
    before = _store_cells(root)
    assert "rescued" not in set(before["owner_status"])
    assert len(before) == len(_owned_rows(root))

    result = ops_engine.reown_cross_field(str(root), settings=_settings())
    well = result["wells"][0]
    assert well["owners_changed"] == 2
    assert well["store"]["tables"] == ["cell", "cytoplasm", "nucleus"]

    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    pd.testing.assert_frame_equal(table, good)
    cells = _store_cells(root)
    owned = _owned_rows(root)
    _compare(cells, owned)
    rescued = cells[cells["owner_status"] == "rescued"]
    assert len(rescued) == 1
    assert int(rescued["field"].iloc[0]) == 1
    assert int(rescued["rescue_source_field"].iloc[0]) == 0
    assert (cells["owner_status"] == "rescued").sum() == 1
    assert (cells.loc[cells["owner_status"] != "rescued",
                      "rescue_source_field"].isna().all())
    # The merged-away and excluded copies left the store: one row per cell.
    assert len(cells) == len(owned) == int(owned["component"].nunique())
    with store.open(os.path.join(str(root), "measurements")) as opened:
        parts = [f for f in opened._files if f["table_name"] == "cell"
                 and f["kind"] == "parquet"]
        assert len(parts) == 1
        for name in ("nucleus", "cytoplasm"):
            other = opened.query(table=name)
            assert sorted(other["object_key"]) == sorted(cells["object_key"])
            assert other["owner_status"].notna().all()
    import pyarrow.parquet as pq

    schema = pq.ParquetFile(os.path.join(str(root), "measurements",
                                         parts[0]["path"])).schema_arrow
    assert {n: str(schema.field(n).type) for n in _PROVENANCE} == {
        "owner_status": "string", "rescue_source_field": "int32",
        "rescue_source_label": "uint32", "rescue_clipped_fraction": "float"}


def test_a_dry_run_leaves_the_store_untouched(stale_store):
    root, _db, _good = stale_store
    folder = os.path.join(str(root), "measurements")
    before = _digest(folder)
    result = ops_engine.reown_cross_field(str(root), settings=_settings(),
                                          dry_run=True)
    assert result["wells"][0]["owners_changed"] == 2
    assert "store" not in result["wells"][0]
    assert _digest(folder) == before


def test_a_run_without_ph_tables_is_left_for_ph_tables(tmp_path, monkeypatch):
    """No store cell table yet: the re-own says so and writes no store."""
    _run(tmp_path, NORMAL + [SEAM], raw=True, monkeypatch=monkeypatch)
    result = ops_engine.reown_cross_field(str(tmp_path), settings=_settings())
    assert "no cell table" in result["wells"][0]["store"]["skipped"]
    with store.open(str(tmp_path / "measurements")) as opened:
        assert "cell" not in opened.tables()


def test_ph_tables_carries_owner_status_and_rescue_provenance(tmp_path,
                                                             monkeypatch):
    db, _report = _run(tmp_path, NORMAL + [SEAM], raw=True,
                       monkeypatch=monkeypatch)
    ops_engine._ph_tables(db, PLATE, ["A1"], _settings(), str(tmp_path))
    _compare(_store_cells(tmp_path), _owned_rows(tmp_path))
    with store.open(os.path.join(str(tmp_path), "measurements")) as opened:
        found = opened.query(table="cell", features=["owner_status"])
    assert set(found["owner_status"]) == {"owned", "rescued"}


def test_merge_and_aggregate_carry_owner_status(measured):
    out = _run_v2(measured, ("ph_masks", "ph_ownership", "merge",
                             "aggregate", "ph_tables"),
                  ops_ph_measure_gpu=False)
    run = measured / "run"
    owners = pd.read_parquet(ops_engine._ph_cross_field_path(str(run), "A1"))
    status = {(int(s), int(l)): v for s, l, v in zip(
        owners["site"], owners["label"], owners["owner_status"])}
    cells = ops_engine.read_ops_output(out["aggregate"]["outputs"], "cells")
    assert set(_PROVENANCE) <= set(cells.columns)
    assert cells["owner_status"].notna().all()
    assert [status[(int(s), int(l))] for s, l in zip(
        cells["site"], cells["label"])] == cells["owner_status"].tolist()
    from spacr.ops_store import read_table

    links = read_table(str(run / "measurements.db"), "ops_merge")
    assert set(_PROVENANCE) <= set(links.columns)
    assert [status.get((int(s), int(l))) for s, l in zip(
        links["site"], links["label"])] == links["owner_status"].tolist()
    stored = _store_cells(run)
    assert stored["owner_status"].notna().all()


def test_the_provenance_join_keeps_order_and_nulls_unlisted_copies(tmp_path):
    root = tmp_path
    pd.DataFrame({"plate": PLATE, "well": "A1", "site": [0, 1, 1],
                  "label": [1, 1, 2], "owner_status": ["owned", "owned",
                                                       "rescued"],
                  "rescue_source_field": [np.nan, np.nan, 0.0],
                  "rescue_source_label": [np.nan, np.nan, 7.0],
                  "rescue_clipped_fraction": [np.nan, np.nan, 0.25]}
                 ).to_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))
    cells = pd.DataFrame({"well": "A1", "site": [1, 0, 3], "label": [2, 1, 9],
                          "x": [10, 20, 30]}, index=[5, 6, 7])
    out = ops_engine._ph_with_owner_provenance(cells, str(root), ["A1"],
                                               _settings())
    assert out.index.tolist() == [5, 6, 7] and out["x"].tolist() == [10, 20, 30]
    assert out["owner_status"].tolist()[:2] == ["rescued", "owned"]
    assert pd.isna(out["owner_status"].iloc[2])
    assert str(out["rescue_source_field"].dtype) == "Int32"
    assert str(out["rescue_source_label"].dtype) == "UInt32"
    assert out["rescue_clipped_fraction"].dtype == np.float32
    assert int(out["rescue_source_label"].iloc[0]) == 7
    off = ops_engine._ph_with_owner_provenance(
        cells, str(root), ["A1"], _settings(ops_cross_field_policy="flag_only"))
    assert off is cells


# --- item 1139h (b): the rescued cells are written beside the per-copy table ---


def test_a_missing_per_copy_table_raises_before_anything_is_measured(
        tmp_path, monkeypatch):
    """Paper's plate A A1 stage had neither the 36 GB per-copy table nor a
    store cell table: 2,077 rescued cells were measured and dropped with no
    error. Now the re-own refuses before measuring."""
    _run(tmp_path, NORMAL + [SEAM], raw=True, monkeypatch=monkeypatch)
    os.remove(ops_engine._ph_cells_path(str(tmp_path), "A1"))

    def measure(task):
        """No field may be measured for a rescue that cannot be written."""
        raise AssertionError("measured a rescue with nowhere to write it")

    monkeypatch.setattr(ops_engine, "_ph_measure_table", measure)
    with pytest.raises(ValueError, match="nowhere to write"):
        ops_engine.reown_cross_field(str(tmp_path), settings=_settings())
    # The dry run still decides from the masks alone.
    dry = ops_engine.reown_cross_field(str(tmp_path), settings=_settings(),
                                       dry_run=True)
    assert dry["wells"][0]["rescued"] == 1


def test_the_writer_raises_on_a_missing_mask_pass(tmp_path):
    pd.DataFrame({"site": [0], "label": [1]}).to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), "A1"))
    with pytest.raises(ValueError, match="ops_maskpass_A1"):
        ops_engine._ph_write_rescued_rows(str(tmp_path), PLATE, "A1", {}, [])


def test_rescued_cells_land_in_the_store_with_their_features(stale_store):
    root, _db, _good = stale_store
    per_copy = ops_engine._ph_cells_path(str(root), "A1")
    before = open(per_copy, "rb").read()
    ops_engine.reown_cross_field(str(root), settings=_settings())
    assert open(per_copy, "rb").read() == before, "the per-copy table is not rewritten"
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(root), "A1"))
    assert len(rescued) == 1
    cells = _store_cells(root)
    row = cells[cells["owner_status"] == "rescued"]
    assert len(row) == 1
    means = [c for c in cells.columns if c.startswith("cell_")
             and c.endswith("_mean_intensity")]
    assert means and np.allclose(row[means].to_numpy(float), 2.0)
    # Every reader of the per-copy table reads the rescued table after it.
    parts = ops_engine._ph_cell_parts(str(root), "A1")
    assert parts[-1] == ops_engine._ph_rescued_path(str(root), "A1")
    stacked = ops_engine._ph_read_cell_parts(parts, ["site", "label"])
    assert (int(row["field"].iloc[0]), int(row["object_label"].iloc[0])) in set(
        zip(stacked["site"].astype(int), stacked["label"].astype(int)))


_PEAK = r'''
import resource, sys, json
sys.path.insert(0, sys.argv[2])
from spacr import ops_engine
import pandas as pd
root = sys.argv[1]
measured = {3: pd.read_parquet(root + "/measured.parquet")}
new_rows = json.load(open(root + "/new_rows.json"))
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
ops_engine._ph_write_rescued_rows(root, "P1", "A1", measured, new_rows, {})
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({"before_kb": before, "after_kb": after}))
'''


def _peak_kb(root, rows, columns=200, check=True):
    """Peak RSS (kB) of a fresh process that writes 5 rescued cells beside a per-copy table of
    ``rows`` x ``columns`` float32 features, in a fresh process."""
    import json
    import subprocess
    import sys

    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir()
    rng = np.random.default_rng(0)
    sites = np.repeat(np.arange(rows // 1000 + 1), 1000)[:rows]
    names = [f"cell_f{i}" for i in range(columns)]
    writer = None
    for start in range(0, rows, 50_000):
        n = min(50_000, rows - start)
        arrays = {"plate": pa.array(["P1"] * n), "well": pa.array(["A1"] * n),
                  "site": pa.array(sites[start:start + n].astype(np.int64)),
                  "label": pa.array(np.arange(start, start + n, dtype=np.int64)),
                  **{c: pa.array(rng.random(n, dtype=np.float32)) for c in names}}
        table = pa.table(arrays)
        if writer is None:
            writer = pq.ParquetWriter(str(root / "ops_phenotype_cells_A1.parquet"),
                                      table.schema)
        writer.write_table(table, row_group_size=50_000)
    writer.close()
    pq.write_table(pa.table({
        "plate": pa.array(["P1"] * rows), "well": pa.array(["A1"] * rows),
        "site": pa.array(sites.astype(np.int64)),
        "label": pa.array(np.arange(rows, dtype=np.int64)),
        "cell_px": pa.array(np.full(rows, 450, np.int64)),
        "touches_field_edge": pa.array(np.zeros(rows, bool))}),
        str(root / "ops_maskpass_A1.parquet"), row_group_size=50_000)
    new = [{"component": i, "site": 3, "label": 10_000_000 + i, "source": 2,
            "source_label": i + 1, "cell_px": 400, "nucleus_px": 80}
           for i in range(5)]
    (root / "new_rows.json").write_text(json.dumps(new))
    pd.DataFrame({"site": 3, "label": [r["label"] for r in new],
                  **{c: np.float32(1.0) for c in names}}).to_parquet(
        root / "measured.parquet")
    out = subprocess.run([sys.executable, "-c", _PEAK, str(root),
                          str(os.path.dirname(os.path.dirname(
                              os.path.abspath(ops_engine.__file__))))],
                         capture_output=True, text=True, check=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    found = json.loads(out.stdout.strip().splitlines()[-1])
    if not check:
        return found["after_kb"]
    rescued = pd.read_parquet(root / "ops_phenotype_rescued_A1.parquet")
    assert len(rescued) == 5 and rescued["cell_f0"].eq(1.0).all()
    assert len(pd.read_parquet(root / "ops_maskpass_A1.parquet",
                               columns=["site"])) == rows + 5
    return found["after_kb"]


def test_writing_rescues_does_not_scale_with_the_per_copy_table(tmp_path):
    """Before, the per-copy table was read whole to append the rescues
    (plate A A1: 36 GB on disk); measured on this table, the old writer
    peaked at 1,179 MB for 400,000 x 200 float32 rows and 2,654 MB for
    1,000,000, the new one at 331 and 340 MB. Past a row group or two the
    peak no longer grows with the table: 600,000 more rows (458 MB of
    features) may add less than a tenth of that."""
    small = _peak_kb(tmp_path / "small", 200_000)
    large = _peak_kb(tmp_path / "large", 800_000)
    added_kb = 600_000 * 200 * 4 // 1024
    assert large - small < 0.1 * added_kb, (small, large, added_kb)


# --- item 1139h (2): the rescue fields are measured in parallel ---


def _tiled_well(root, rows=2, cols=3):
    """A many-field seam well (tests.seam_well_1139d) with real tile files,
    so spawned workers read the same pixels the parent would."""
    tifffile = pytest.importorskip("tifffile")
    from tests.seam_well_1139d import build

    settings = build(root, rows=rows, cols=cols, side=400, step=320)[0]
    tiles = root.parent / (root.name + "_tiles")
    tiles.mkdir()
    for site in range(rows * cols):
        rng = np.random.default_rng(site)
        for channel in ("DAPI", "GFP"):
            tifffile.imwrite(tiles / f"20X_DAPI-GFP_A1_{channel}_Site-{site}.tif",
                             rng.integers(0, 4000, (400, 400), dtype=np.uint16))
    return dict(settings, phenotype_source=str(tiles), ops_ph_channels="DAPI,GFP",
                ops_flatfield="none", ops_ph_texture=False)


def test_parallel_rescue_measurement_writes_the_same_bytes(tmp_path):
    import shutil

    one = tmp_path / "one"
    settings = _tiled_well(one)
    many = tmp_path / "many"
    shutil.copytree(one, many)
    first = ops_engine.reown_cross_field(str(one), settings=settings, n_workers=1)
    second = ops_engine.reown_cross_field(str(many), settings=settings, n_workers=3)
    assert first["wells"][0]["rescued"] > 3, "several fields get rescues"
    targets = sorted(p.name for p in (one / "A1" / "phenotype_rescue").glob("*.npz"))
    assert len(targets) > 1
    for name in ("ops_phenotype_rescued_A1.parquet", "ops_cross_field_A1.parquet",
                 "ops_maskpass_A1.parquet"):
        assert (one / name).read_bytes() == (many / name).read_bytes(), name
    # Each field's measured table (the fixture's per-copy table holds no
    # features, so the rescued table keeps only its keys here).
    for name in targets:
        table = one / "A1" / "phenotype_rescue" / (name + ".parquet")
        assert table.read_bytes() == (many / "A1" / "phenotype_rescue" /
                                      (name + ".parquet")).read_bytes()
        measured = pd.read_parquet(table)
        means = [c for c in measured.columns if c.endswith("_mean_intensity")]
        assert means and measured[means].notna().all().all()


def test_two_workers_land_every_rescue_part_under_its_own_name(tmp_path):
    """1139h-rename: the parallel rescue path with 2 workers writes each
    field's masks and measured table under the names the rescue renames to,
    and leaves no partial file behind (no shared ``.part`` names)."""
    root = tmp_path / "two"
    settings = _tiled_well(root)
    report = ops_engine.reown_cross_field(str(root), settings=settings, n_workers=2)
    assert report["wells"][0]["rescued"] > 3
    folder = root / "A1" / "phenotype_rescue"
    masks = sorted(p.name for p in folder.glob("site-*.npz"))
    assert len(masks) > 1
    for name in masks:
        with np.load(folder / name) as saved:
            assert set(saved.files) == {"cells", "nuclei"} and saved["cells"].max() > 0
        table = pd.read_parquet(folder / (name + ".parquet"))
        labels = set(np.unique(np.load(folder / name)["cells"])) - {0}
        assert set(table["label"].astype(int)) == labels
    left = [p.name for p in folder.iterdir()
            if p.name.endswith((".part", ".partial", ".part.npz"))]
    assert left == []
    rescued = pd.read_parquet(root / "ops_phenotype_rescued_A1.parquet")
    assert set(rescued["site"].astype(int)) == {int(n[5:-4]) for n in masks}


def test_the_rescue_lock_makes_a_second_holder_wait(tmp_path):
    """Two rescues of one well never write the same names at once."""
    import threading
    import time

    entered = threading.Event()

    def second():
        with ops_engine._ph_rescue_lock(str(tmp_path), "A1"):
            entered.set()

    with ops_engine._ph_rescue_lock(str(tmp_path), "A1"):
        thread = threading.Thread(target=second)
        thread.start()
        time.sleep(0.3)
        assert not entered.is_set()
    thread.join(10)
    assert entered.is_set()
    with ops_engine._ph_rescue_lock(str(tmp_path), "B1", active=False):
        assert not (tmp_path / "B1").exists()
