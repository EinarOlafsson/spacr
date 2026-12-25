"""Item 1261: an integer cell key is never rounded by a pass through float64.

``integer_cell_key`` is below 2**53 for wells A1 to E11 and above it from
E12 on, where float64 holds only every 2nd, 4th or 8th integer.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

from spacr import crop_store, embedder, ops_engine, ops_store, schema, store  # noqa: E402
from spacr.ops_run_infra import integer_cell_key  # noqa: E402
from tests import test_ops_phtables_store as tables  # noqa: E402

PLATE = tables.PLATE
WELLS = ("A1", "E11", "E12", "H12", "P24", "W1")
shipped_dtype_map = tables.shipped_dtype_map


def _keys(well, site, label):
    row, column = schema.parse_well(well)
    return integer_cell_key(int(row[1:]), int(column[1:]), site, label)


def test_the_first_rounded_well_is_e12():
    big = 2 ** 20 - 1
    for well in WELLS:
        exact = _keys(well, 2 ** 24 - 1, np.array([big - 1, big]))
        same = np.array_equal(exact.astype(float).astype(np.int64), exact)
        assert same == (well in ("A1", "E11")), well


@pytest.mark.parametrize("integer_keys", [False, True])
def test_the_arrow_keys_keep_integers_with_and_without_gaps(integer_keys):
    keys = _keys("W1", 4, np.arange(33, 50))
    frame = pd.DataFrame({name: None for name in ops_engine._PH_TABLE_KEYS},
                         index=range(len(keys)))
    frame["object_key"] = keys
    frame["cell_key"] = keys
    frame["object_label"] = np.arange(33, 50)
    frame["object_id"] = pd.Series([None, *(int(k) for k in keys[1:])], dtype=object)
    frame["mitotic"] = [np.nan, *([1.0, 0.0] * 8)]
    frame["owned"] = 1
    frame["timeID"] = np.nan
    made = ops_engine._ph_arrow_keys(frame, ops_engine._ph_key_fields(integer_keys))
    assert made.column("object_key").to_pylist() == keys.tolist()
    if integer_keys:
        assert made.column("cell_key").to_pylist() == keys.tolist()
    assert made.column("object_id").to_pylist() == [None, *keys[1:].tolist()]
    assert made.column("mitotic").to_pylist() == [None, *([1, 0] * 8)]
    assert made.column("timeID").null_count == len(keys)
    frame["object_id"] = pd.array([None, *keys[1:].tolist()], dtype="Int64")
    again = ops_engine._ph_arrow_keys(frame, ops_engine._ph_key_fields(integer_keys))
    assert again.column("object_id").to_pylist() == [None, *keys[1:].tolist()]


def _run(tmp_path, monkeypatch, wells):
    """The fixture run of the ph_tables tests, on ``wells``, with a crop index."""
    run = tmp_path / "run"
    held = {}
    links = []
    for number, well in enumerate(wells):
        rng = np.random.default_rng(number)
        folder = run / well / "phenotype_cells"
        folder.mkdir(parents=True)
        frames = []
        for site in tables.SITES:
            frame = tables._field(site, rng)
            frame.to_parquet(folder / f"site-{site}.parquet", index=False)
            frames.append(frame)
        cells = pd.concat(frames, ignore_index=True)
        cells.insert(0, "well", well)
        cells.insert(0, "plate", PLATE)
        cells.to_parquet(ops_engine._ph_cells_path(str(run), well), index=False)
        edge = cells[["site", "label"]].assign(touches_field_edge=False)
        edge.to_parquet(ops_engine._ph_maskpass_path(str(run), well), index=False)
        tables._owners(run, well, cells)
        links.append(cells[["plate", "well", "site", "label"]].assign(
            object_id=np.arange(1, len(cells) + 1, dtype=np.int64)))
        held[well] = cells
    db = str(run / "measurements.db")
    ops_store.write_table(db, "ops_merge", pd.concat(links, ignore_index=True))
    ops_engine._ph_tables(db, PLATE, list(wells), {
        **tables.SETTINGS, "dst_root": str(run)}, str(run))
    rows = [{"object_type": "cell", "plate": PLATE, "well": well,
             "row": well[0], "column": int(well[1:]), "field": int(s),
             "object_label": int(n), "object_id": None if n % 7 == 0 else int(n),
             "height": 8, "width": 8, "bbox_y0": 0, "bbox_x0": 0, "bbox_y1": 8,
             "bbox_x1": 8, "crop_key": f"{PLATE}_{well}_{s}_cell_{n}"}
            for well, cells in held.items()
            for s, n in zip(cells["site"], cells["label"])]
    crop_store._write_crop_index(db, pd.DataFrame(rows), project=run)
    return run, held


def test_the_tables_of_every_well_join_one_to_one(tmp_path, monkeypatch):
    run, held = _run(tmp_path, monkeypatch, WELLS)
    with store.open(str(run / "measurements")) as opened:
        for well, cells in held.items():
            expected = sorted(_keys(well, cells["site"].to_numpy(),
                                    cells["label"].to_numpy()).tolist())
            for table in ("cell", "nucleus", "cytoplasm", "merge", "crop_index"):
                found = opened.sql(f"SELECT object_key FROM {table} WHERE well = ? "
                                   f"ORDER BY object_key", [well])
                assert found["object_key"].tolist() == expected, (well, table)
            for table in ("nucleus", "cytoplasm"):
                parents = opened.sql(f"SELECT parent_cell_key AS k FROM {table} WHERE "
                                     f"well = ? ORDER BY k", [well])
                assert parents["k"].tolist() == expected
            for table in ("nucleus", "cytoplasm", "merge", "crop_index"):
                joined = opened.sql(
                    f"SELECT count(*) AS n, count(DISTINCT c.object_key) AS d FROM "
                    f"cell c JOIN {table} o ON c.well = o.well AND c.object_key = "
                    f"o.object_key WHERE c.well = ?", [well])
                assert joined.iloc[0].tolist() == [len(cells)] * 2, (well, table)


def test_links_appended_to_a_well_keep_its_keys(tmp_path):
    db = str(tmp_path / "ops.db")
    first = pd.DataFrame({"plate": "P1", "well": "W1", "site": 4,
                          "label": np.arange(33, 41), "object_id": np.arange(33, 41)})
    ops_store.write_table(db, "ops_merge", first)
    ops_store.write_table(db, "ops_merge", first.assign(
        label=first["label"] + 8, object_id=first["object_id"] + 8), if_exists="append")
    found = ops_store.read_table(db, "ops_merge").sort_values("label")
    assert found["object_key"].tolist() == _keys("W1", 4, np.arange(33, 49)).tolist()


def _crop_row(label, **extra):
    return {"plate": "P1", "well": "W1", "field": 4, "object_label": label,
            "object_type": "cell", "crop_key": f"P1_W1_4_cell_{label}", **extra}


def test_a_crop_row_without_a_key_does_not_round_the_others():
    rows = [_crop_row(33), _crop_row(35), _crop_row(None)]
    expected = [int(_keys("W1", 4, n)) for n in (33, 35)]
    frame = crop_store.canonical_crop_frame(pd.DataFrame(rows, dtype=object))
    assert frame["object_key"].tolist()[:2] == expected and pd.isna(frame["object_key"][2])
    canonical = [crop_store.canonical_crop_row(r) for r in rows]
    for made in (crop_store._index_frame(crop_store._row_frame(canonical)),
                 crop_store._set_frame([{**r, "set_name": "s"} for r in rows])):
        assert made["object_key"].tolist()[:2] == expected
        assert str(made["object_key"].dtype) == "Int64"
    lines = [json.loads(json.dumps(r)) for r in canonical]
    assert crop_store._row_frame(lines)["object_key"].tolist()[:2] == expected
    named = embedder._row_keys([{**r, "label": r["object_label"]} for r in canonical])
    assert named["object_key"].tolist()[:2] == expected


def test_a_read_returns_keys_beside_a_missing_one_whole(tmp_path):
    project = str(tmp_path)
    keys = _keys("W1", 4, np.arange(33, 41))
    store.write_table(project, "cell", pa.table({
        "object_key": pa.array(keys, pa.int64()),
        "other_key": pa.array([None, *keys[1:].tolist()], pa.int64()),
        "small": pa.array([None, *range(1, 8)], pa.int64())}),
        plate="P1", well="W1", key_columns=("object_key",))
    store.register(project)
    with store.open(project) as opened:
        page, _cursor = opened.page("cell")
        for frame in (opened.query(table="cell"), page,
                      opened.sql("SELECT * FROM cell ORDER BY object_key")):
            assert frame["other_key"].tolist()[1:] == keys[1:].tolist()
            assert frame["object_key"].dtype == np.int64
            assert frame["small"].dtype == np.float64
        assert store._select_frame(opened, "cell", ["object_key", "other_key"],
                                   order_by=["object_key"]
                                   )["object_key"].tolist() == keys.tolist()


def test_labels_by_key_and_by_text_stay_on_their_cells(tmp_path):
    project = str(tmp_path)
    keys = _keys("W1", 4, np.arange(33, 41))
    frame = pd.DataFrame({"object_key": keys, "f0": np.arange(8.0)})
    store.write_table(project, "cell", frame, plate="P1", well="W1",
                      key_columns=("object_key",))
    store.register(project)
    chosen = [int(keys[0]), int(keys[2])]
    with store.journal(project, kind="annotation", source="test") as log:
        for number, key in enumerate(chosen):
            log.add(object_key=key, value=number + 1, column="label", table="cell")
        log.add(key="a.png", value=1, column="label", table="png_list")
        with store.open(project) as opened:
            seen = opened.edits(table="cell")
            assert sorted(int(k) for k in seen["object_key"]) == chosen
            every = opened.edits()["object_key"].dropna()
            assert sorted(int(k) for k in every) == chosen
    with store.open(project) as opened:
        found = opened.training("cell", "label")
        assert sorted(found["object_key"].tolist()) == chosen
        labelled = opened.sql("SELECT object_key FROM cell_labeled WHERE label IS NOT NULL "
                              "ORDER BY object_key")
        assert labelled["object_key"].tolist() == chosen


def _rounded(values):
    """The integers of a column as spaCR 1.6.0.1 wrote them, through float64."""
    numbers = pd.to_numeric(values, errors="coerce").to_numpy(float)
    missing = np.isnan(numbers)
    return np.where(missing, 0, numbers), missing


@pytest.fixture
def old_run(tmp_path, monkeypatch):
    """A run of wells A1 and W1 whose object tables were written by 1.6.0.1."""
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, "_exact_numbers", _rounded)
        return _run(tmp_path, patch, ("A1", "W1"))


def _refused():
    return pytest.raises(store.StoreError, match="ph_tables")


def test_a_shared_key_is_refused_by_every_lookup(old_run):
    run, held = old_run
    project = str(run / "measurements")
    with store.open(project) as opened:
        assert opened.count("cell") == sum(map(len, held.values()))
        key = int(opened.sql("SELECT object_key FROM cell WHERE well = 'W1' LIMIT 1").iloc[0, 0])
        for _again in range(2):
            with _refused():
                opened.cell_nucleus()
        with _refused():
            opened.sql("SELECT count(*) FROM cell_nucleus")
        with _refused():
            opened.query({"object_key": [key]}, table="cell")
        opened._build_all()
    with _refused():
        store.edit(project, [{"object_key": key, "value": 1}], kind="annotation",
                   source="test", table="cell", column="label")
    with store.journal(project, kind="annotation", source="test") as log:
        log.add(object_key=key, value=1, column="label", table="cell")
    with store.open(project) as opened:
        assert opened.count("cell")
        with _refused():
            opened.training("cell", "label")
        with _refused():
            opened.sql("SELECT * FROM cell_labeled")
        cells = opened.sql("SELECT plate, well, object_key FROM cell")
    with _refused():
        store.write_scores(project, cells.assign(score=1.0), model="m", run_id="r",
                           target="cell")


def test_running_ph_tables_again_repairs_an_old_project(old_run):
    run, held = old_run
    project = str(run / "measurements")
    drop = ["object_key", "parent_cell_key"]

    def rows(table):
        with store.open(project) as opened:
            found = opened.sql(f"SELECT * FROM {table}")
        found = found.sort_values(["well", *(
            ("field", "object_label") if "object_label" in found else ("site", "label"))]
            ).reset_index(drop=True)
        return found.drop(columns=[c for c in drop if c in found]), found

    before = {t: rows(t)[0] for t in ("cell", "nucleus", "cytoplasm", "merge", "crop_index")}
    ops_engine._ph_tables(str(run / "measurements.db"), PLATE, list(held), {
        **tables.SETTINGS, "dst_root": str(run)}, str(run))
    for table, old in before.items():
        new, whole = rows(table)
        pd.testing.assert_frame_equal(new, old)
        for well in held:
            mine = whole[whole["well"] == well]
            assert mine["object_key"].tolist() == _keys(
                well, mine["field" if "object_label" in mine else "site"].to_numpy(),
                mine["object_label" if "object_label" in mine else "label"].to_numpy()).tolist()
    with store.open(project) as opened:
        joined = opened.cell_nucleus()
        assert len(joined) == sum(map(len, held.values()))
        nucleus = opened.sql("SELECT prcfo, nucleus_area FROM nucleus").set_index("prcfo")
        assert (joined["nucleus_area"].to_numpy()
                == nucleus.loc[joined["prcfo"], "nucleus_area"].to_numpy()).all()


def test_carried_mitotic_calls_come_from_the_cell_itself(old_run):
    run, held = old_run
    found = ops_engine._ph_stored_mitotic(str(run / "measurements"), PLATE, "W1")
    assert sorted(found["object_key"].tolist()) == sorted(_keys(
        "W1", held["W1"]["site"].to_numpy(), held["W1"]["label"].to_numpy()).tolist())


def test_tables_that_repeat_a_key_for_a_reason_are_not_refused(tmp_path):
    project = str(tmp_path)
    keys = _keys("B2", 1, np.arange(1, 5))
    timed = pd.concat([pd.DataFrame({"object_key": keys, "timeID": t, "field": 1,
                                     "cell_area": 10.0 * t + np.arange(4),
                                     }) for t in (1, 2)], ignore_index=True)
    for plate in ("P1", "P2"):
        store.write_table(project, "cell", timed, plate=plate, well="B2",
                          key_columns=("object_key", "timeID", "field"))
        store.write_table(project, "nucleus", timed.rename(
            columns={"cell_area": "nucleus_area"}), plate=plate, well="B2",
            key_columns=("object_key", "timeID", "field"))
    store.register(project)
    with store.open(project) as opened:
        joined = opened.cell_nucleus()
        assert len(joined) == 16
        assert (joined["cell_area"] == joined["nucleus_area"]).all()
