"""Item 1214 G8: the cytoplasm of a cell with several nuclei, per ``ops_ph_extra_nuclei``.

Under ``'drop'`` the nuclei the OPS pairing drops stay part of the cell, so
their pixels are measured as cytoplasm. ``'drop_exclude'`` (the default since
schema 1173) keeps one row and one measured nucleus per cell and leaves every
nucleus out of the cytoplasm; ``'merge'`` measures the cell's nuclei as one.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from spacr import ops_engine, ops_sample
from spacr.measure import _derive_cytoplasm, _nucleus_pairing_options
from spacr.ops_settings import OPS_DEFAULTS, ops_defaults

MODES = ("drop", "drop_exclude", "merge", "keep_all")
#: Raw labels of :func:`_field`.
LARGE, SMALL, SINGLE = 1, 2, 3


def _disc(shape, centre, radius):
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    return (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2


def _field():
    """Cell 1 with two separate nuclei, cell 2 with one; DAPI 100 in nuclei, 10 outside."""
    shape = (70, 130)
    cells = np.zeros(shape, np.int32)
    nuclei = np.zeros(shape, np.int32)
    cells[5:60, 5:60] = 1
    nuclei[_disc(shape, (32, 20), 9)] = LARGE
    nuclei[_disc(shape, (32, 44), 7)] = SMALL
    cells[5:60, 65:120] = 2
    nuclei[_disc(shape, (32, 90), 10)] = SINGLE
    dna = np.where(nuclei > 0, 100.0, 10.0).astype(np.float32)
    rng = np.random.default_rng(0)
    other = rng.normal(50, 5, shape).astype(np.float32)
    return nuclei, cells, np.stack([dna, other], axis=-1)


def _measured(tmp_path, mode):
    """The field paired under ``mode`` and measured by the ``ph_measure`` path."""
    nuclei, cells, stack = _field()
    settings = ops_defaults({"ops_ph_extra_nuclei": mode, "ops_ph_texture": False,
                             "ops_ph_zernike": False})
    record: dict = {}
    n_out, c_out, counts = ops_engine._ph_pair_raw(nuclei, cells, settings,
                                                   pairing_record=record)
    folder = tmp_path / mode
    folder.mkdir()
    masks = str(folder / "site-0.npz")
    np.savez_compressed(masks, nuclei=n_out, cells=c_out)
    staged = str(folder / "stack.npy")
    np.save(staged, stack)
    path = ops_engine._ph_cell_counts_path(str(folder), 0)
    ops_engine._ph_write_cell_counts(path, record["nuclei_per_cell"], mode)
    options = ops_engine._ph_measure_options(settings)
    lists = ops_engine._ph_lists_fragments(ops_engine._ph_pairing_options(settings))
    fragments = ops_engine._ph_fragments_path(str(folder), 0)
    if lists:
        ops_engine._ph_write_fragments(fragments, "A1", 0, record)
    task = ops_engine._ph_measure_task(
        settings, options, site=0, files=None, channels=["DAPI", "GFP"],
        mask_path=masks, cell_path="", store_source={}, flat_folder=None,
        fragments_path=fragments if lists else None,
        one_row_per_cell=mode == "keep_all", counts_path=path)
    table, unreadable, _shape = ops_engine._ph_measure_table(dict(task, staged=staged))
    assert not unreadable
    return n_out, c_out, counts, table


def test_the_dropped_nucleus_is_cytoplasm_under_drop_only(tmp_path):
    raw, raw_cells, _stack = _field()
    second = int((raw == SMALL).sum())
    both = second + int((raw == LARGE).sum())
    cell = int((raw_cells == 1).sum())
    expected = {"drop": cell - both + second, "drop_exclude": cell - both,
                "merge": cell - both, "keep_all": cell - both}
    for mode in MODES:
        nuclei, cells, _counts, table = _measured(tmp_path, mode)
        key = int(cells[raw == LARGE][0])
        cytoplasm = _derive_cytoplasm(cells, [nuclei])
        assert int((cytoplasm[raw == SMALL] == key).sum()) == (
            second if mode == "drop" else 0), mode
        assert int((cytoplasm == key).sum()) == expected[mode], mode
        row = table.set_index("label").loc[key]
        assert row["cytoplasm_area"] == expected[mode], mode
        level = 10.0 if mode != "drop" else (
            (10.0 * (cell - both) + 100.0 * second) / expected["drop"])
        assert row["cytoplasm_dapi_mean_intensity"] == pytest.approx(level, rel=1e-4), mode


def test_every_mode_gives_one_row_per_cell_and_counts_two_nuclei(tmp_path):
    raw, _cells, _stack = _field()
    large, small = int((raw == LARGE).sum()), int((raw == SMALL).sum())
    for mode in MODES:
        _nuclei, cells, _counts, table = _measured(tmp_path, mode)
        rows = table.set_index("label")
        key = int(cells[raw == LARGE][0])
        single = int(cells[raw == SINGLE][0])
        assert sorted(rows.index) == sorted([key, single]), mode
        assert rows.loc[key, "n_nuclei"] == 2 and rows.loc[single, "n_nuclei"] == 1, mode
        assert str(table["n_nuclei"].dtype) == "Int32"
        assert rows.loc[key, "nucleus_area"] == (
            large + small if mode == "merge" else large), mode
    assert "n_nuclei" not in ops_engine._ph_feature_columns(["n_nuclei"])


def test_a_mononucleate_cell_is_the_same_under_every_mode(tmp_path):
    raw, _cells, _stack = _field()
    found = {}
    for mode in MODES:
        _n, cells, _c, table = _measured(tmp_path, mode)
        found[mode] = table[table["label"] == int(cells[raw == SINGLE][0])]
    base = found["drop"].reset_index(drop=True)
    for mode in MODES[1:]:
        pd.testing.assert_frame_equal(
            found[mode].reset_index(drop=True)[list(base.columns)], base,
            check_dtype=mode != "keep_all")
    assert list(found["drop_exclude"].columns) == list(base.columns)
    assert list(found["merge"].columns) == list(base.columns)


def test_drop_exclude_measures_the_kept_nucleus_as_drop_does(tmp_path):
    raw, _cells, _stack = _field()
    rows = {}
    for mode in ("drop", "drop_exclude"):
        _n, cells, _c, table = _measured(tmp_path, mode)
        rows[mode] = table.set_index("label").loc[int(cells[raw == LARGE][0])]
    columns = [c for c in rows["drop"].index if c.startswith("nucleus_")]
    assert columns
    for name in columns:
        a, b = rows["drop"][name], rows["drop_exclude"][name]
        assert (pd.isna(a) and pd.isna(b)) or a == b, name


def test_the_check_reads_a_nucleus_left_in_the_cytoplasm(tmp_path):
    ratios = {}
    for mode in MODES:
        table = _measured(tmp_path, mode)[3]
        report = ops_sample.binucleate_check(table)
        assert report["cells"] == 2 and report["binucleate"] == 1
        assert report["share"] == 0.5 and report["share_by_field"] == {0: 0.5}
        ratios[mode] = report["cytoplasm_ratio"]
    assert ratios["drop"] > 1.2
    for mode in MODES[1:]:
        assert ratios[mode] == pytest.approx(1.0, rel=1e-4)
    bare = ops_sample.binucleate_check(pd.DataFrame(
        {"site": [0, 0], "n_nuclei": pd.array([1, pd.NA], dtype="Int32")}))
    assert bare["cells"] == 1 and bare["cytoplasm_ratio"] is None


def test_the_check_runs_where_pandas_hands_out_read_only_columns():
    """pandas 3 returns read-only arrays from a column; the check divided in one."""
    cells = pd.DataFrame({
        "site": [1, 1, 1, 2, 2], "n_nuclei": [1, 1, 2, 1, 2],
        "cytoplasm_dapi_mean_intensity": [10.0, 30.0, 40.0, 0.0, 5.0]})
    before = pd.options.mode.copy_on_write if pd.__version__ < "3" else None
    if before is not None:
        pd.options.mode.copy_on_write = True
    try:
        report = ops_sample.binucleate_check(cells)
    finally:
        if before is not None:
            pd.options.mode.copy_on_write = before
    assert report["binucleate"] == 2
    assert report["cytoplasm_ratio"] == pytest.approx(2.0)


def test_an_old_stamp_replays_drop():
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, _fold_older_defaults

    assert OPS_DEFAULTS["ops_ph_extra_nuclei"] == "drop_exclude"
    assert DEFAULT_CHANGES[1173] == {"ops_ph_extra_nuclei": "drop"}
    assert SETTINGS_SCHEMA_VERSION >= 1173
    old: dict = {}
    applied = _fold_older_defaults(old, 1171, known={"ops_ph_extra_nuclei"})
    assert old["ops_ph_extra_nuclei"] == "drop"
    assert applied["ops_ph_extra_nuclei"] == ("drop", 1173)
    new: dict = {}
    _fold_older_defaults(new, 1173, known={"ops_ph_extra_nuclei"})
    assert new == {}
    assert ops_engine._ph_pairing_options(ops_defaults(old)) is None
    assert ops_engine._ph_pairing_options({})["extra_nuclei"] == "drop_exclude"

    nuclei, cells, _stack = _field()
    replay = ops_engine._ph_pair_raw(nuclei, cells, old)
    before = ops_sample.pair_nuclei_with_cells(nuclei, cells)
    assert replay[0].tobytes() == before[0].tobytes()
    assert replay[1].tobytes() == before[1].tobytes()
    assert replay[2] == before[2]


def test_measure_accepts_the_ops_modes():
    """Item 1214b: Measure's extra_nuclei takes the OPS modes too (it refused them before)."""
    for mode in ("drop_exclude", "merge"):
        assert _nucleus_pairing_options({"extra_nuclei": mode})["extra_nuclei"] == mode
        assert _nucleus_pairing_options(
            {"ops_ph_extra_nuclei": mode}, prefix="ops_ph_")["extra_nuclei"] == mode
    with pytest.raises(ValueError, match="extra_nuclei"):
        _nucleus_pairing_options({"extra_nuclei": "both"})


def test_the_column_is_declared_and_belongs_to_the_cell_table():
    from spacr.store_columns import declared_type, root_type

    for table in ("cell", "cell_wide"):
        assert declared_type(table, "n_nuclei") == "int32"
    for table in ("ops_phenotype_cells", "ops_phenotype_rescued"):
        assert root_type(table, "n_nuclei") == "int32"
    assert ops_engine._ph_compartment_column("n_nuclei", "cell")
    assert not ops_engine._ph_compartment_column("n_nuclei", "nucleus")
    assert not ops_engine._ph_compartment_column("cell_id", "cell")


@pytest.mark.parametrize("mode", [None, "merge", "drop"])
def test_a_real_run_writes_the_count_and_reports_the_check(tmp_path, monkeypatch, mode):
    import tests.test_ops_engine_phenotype_coverage as cover

    monkeypatch.setattr(ops_engine, "_cellpose_model",
                        lambda settings, gpu, key="cellpose_model":
                        cover._ThresholdModel(grow=0 if "nucleus" in key else 5))
    index = ops_engine._index_tiles(str(cover._write_fields(tmp_path / "pheno")), "uncycled")
    root = tmp_path / "run"
    (root / "A1").mkdir(parents=True)
    db = str(root / "measurements.db")
    cover._placed(db)
    settings = dict(cover.SETTINGS)
    if mode:
        settings["ops_ph_extra_nuclei"] = mode
    report = ops_engine._ph_fields(db, cover.PLATE, "A1", index["A1"], settings,
                                   False, str(root), segment=True, measure=True)["ph_measure"]
    mode = mode or "drop_exclude"
    assert report["extra_nuclei"] == mode
    assert report["masks_extra_nuclei"] == {mode: report["measured"]}
    table = pd.read_parquet(os.path.join(str(root), "ops_phenotype_cells_A1.parquet"))
    assert not table.duplicated(["site", "label"]).any()
    assert table["n_nuclei"].ge(1).all()
    assert report["binucleate"]["cells"] == len(table)
    assert "nucleus_fragment_count" not in table
    assert not os.path.isfile(root / "ops_nucleus_fragments_A1.parquet")


@pytest.mark.parametrize("mode, left_out", [("drop_exclude", True), ("keep_all", False)])
def test_a_rescued_cell_keeps_its_second_nucleus_out_and_its_count(
        tmp_path, monkeypatch, mode, left_out):
    """The seam rescue moves the further nuclei with the cell; the store holds the count."""
    pytest.importorskip("scipy")
    from spacr import store
    from tests import test_seam_rescue_1139b as seam

    db, _report = seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False,
                            monkeypatch=monkeypatch)
    source = tmp_path / "A1" / "phenotype_masks" / "site-0.npz"
    with np.load(source) as saved:
        masks = {name: saved[name] for name in saved.files}
    yy, xx = np.mgrid[:seam.SIDE, :seam.SIDE]
    second = np.hypot(yy - 109, xx - 175) <= 2
    assert (masks["cells"][second] == 4).all() and not masks["nuclei"][second].any()
    masks["nuclei"][second] = 99
    np.savez_compressed(source, **masks)
    cells_path = ops_engine._ph_cells_path(str(tmp_path), "A1")
    cells = pd.read_parquet(cells_path)
    cells["n_nuclei"] = np.where((cells["site"] == 0) & (cells["label"] == 4), 2, 1
                                 ).astype(np.int32)
    cells.to_parquet(cells_path)

    settings = seam._settings(ops_ph_extra_nuclei=mode)
    assert ops_engine.reown_cross_field(
        str(tmp_path), settings=settings)["wells"][0]["rescued"] == 1
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert rescued["label"].tolist() == [4] and rescued["n_nuclei"].tolist() == [2]
    moved = ops_engine._ph_read_masks(ops_engine._ph_rescue_path(str(tmp_path), "A1", 1))
    cytoplasm = _derive_cytoplasm(moved["cells"], [moved["nuclei"]])
    pixels = int((moved["cells"] == 4).sum())
    nucleus = int((moved["nuclei"] == 4).sum())
    expected = pixels - nucleus - (int(second.sum()) if left_out else 0)
    assert int((cytoplasm == 4).sum()) == expected

    ops_engine._ph_tables(db, seam.PLATE, ["A1"], settings, str(tmp_path))
    with store.open(os.path.join(str(tmp_path), "measurements")) as opened:
        held = opened.query(table="cell")
        assert "n_nuclei" not in opened.query(table="nucleus").columns
    assert sorted(held["n_nuclei"].astype(int)) == [1] * (len(held) - 1) + [2]
    assert held.loc[held["owner_status"] == "rescued", "n_nuclei"].astype(int).tolist() == [2]


def test_the_fragment_columns_count_the_nuclei_left_out(tmp_path):
    """With the fragment rule on, ``nucleus_count`` still counts a nucleus without a row."""
    nuclei, cells, stack = _field()
    settings = ops_defaults({"ops_ph_nucleus_fragment_merge": "rule"})
    record: dict = {}
    n_out, c_out, _counts = ops_engine._ph_pair_raw(
        nuclei, cells, settings, dna=stack[..., 0], pairing_record=record)
    path = ops_engine._ph_fragments_path(str(tmp_path), 0)
    ops_engine._ph_write_fragments(path, "A1", 0, record)
    key = int(c_out[nuclei == LARGE][0])
    table = ops_engine._ph_pairing_columns(
        pd.DataFrame({"label": np.unique(c_out[c_out > 0]).astype(np.int64)}),
        c_out, path, further_left_out=True).set_index("label")
    assert table.loc[key, "nucleus_count"] == 2 and bool(table.loc[key, "binucleate"])
    assert record["nuclei_per_cell"][key] == 2
