"""Item 1207: a refill writeback keeps every untouched cell's mitotic call.

Plate A B1: after a refill of some fields the store writeback called every
cell of the well again against a scale made afresh from the well's
reference cells, which the refilled fields had changed, so six cells in
fields nobody touched flipped from 0 to 1. The scale is now made once per
well, written as ``ops_mitotic_scale_<well>.parquet`` and stamped in the
store's ``spacr_runs`` settings; a writeback calls every cell against it.

Checked, on a small run folder built by hand (four fields, then a fifth
"refilled" one whose cells shift the well's DNA median): the frozen scale
equals a fresh one when nothing changed, and without a given scale the z
and calls are byte-identical to nightly's arithmetic; a refill writeback (``ph_tables``
and the re-own store writer) keeps every untouched call byte-identical
although a fresh scale flips some, and the refill record counts the
changes by field kind; a well stored before the frozen scale carries its
stored calls and freezes nothing; a scale made with another rule is
refused; the stored mitotic inputs are float32 and the stored flag is
recomputed bit for bit from the stored table and the frozen scale; the
classifier's statistics survive the scale table; ``spacr store-diff
--fields`` reports key-column changes in the fields not refilled; and the
item 1208 seam report counts owners without a link beside a linked cell.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")

from spacr import ops_engine, ops_run_infra, store                 # noqa: E402
from spacr.gene_measurement_compare import (                       # noqa: E402
    MITOTIC_SCALE_COLUMNS, mitotic_calls)
from tests import test_ops_phtables_store as phtables              # noqa: E402

PLATE = phtables.PLATE
DNA = "nucleus_dapi_mean_intensity"
DNA_Z = 0.5
REFILLED = 41
SEAM = 40


def _run(tmp_path):
    """A run folder whose store and frozen scale ``ph_tables`` has written."""
    run, _cells = phtables._build(tmp_path)
    report = _tables(run)
    return run, report


def _tables(run):
    """``ph_tables`` on well A1 with a DNA threshold that calls some cells."""
    return phtables._tables(run, ops_mitotic_dna_z=DNA_Z)


def _stored(run, table="cell"):
    """``object_key -> mitotic`` of the store's ``table`` part of A1, read from its file."""
    paths = glob.glob(os.path.join(str(run), "measurements", "tables", table,
                                   f"plate={PLATE}", "well=A1", "*.parquet"))
    assert len(paths) == 1, paths
    frame = pq.read_table(paths[0]).to_pandas()
    return frame.set_index("object_key")


def _add_refilled_field(run, dna):
    """Add field 41 to well A1 as a refill does: its cells, mask pass, owners and links."""
    rng = np.random.default_rng(REFILLED)
    frame = phtables._field(REFILLED, rng)
    frame[DNA] = np.full(len(frame), float(dna))
    frame.to_parquet(run / "A1" / "phenotype_cells" / f"site-{REFILLED}.parquet",
                     index=False)
    path = ops_engine._ph_cells_path(str(run), "A1")
    cells = pd.read_parquet(path)
    added = frame.copy()
    added.insert(0, "well", "A1")
    added.insert(0, "plate", PLATE)
    cells = pd.concat([cells, added], ignore_index=True)
    cells.to_parquet(path, index=False)
    maskpass = ops_engine._ph_maskpass_path(str(run), "A1")
    edge = pd.read_parquet(maskpass)
    edge = pd.concat([edge, pd.DataFrame({
        "site": frame["site"].to_numpy(np.int64),
        "label": frame["label"].to_numpy(np.int64),
        "touches_field_edge": False})], ignore_index=True)
    edge.to_parquet(maskpass, index=False)
    phtables._owners(run, "A1", cells)
    db = str(run / "measurements.db")
    links = ops_engine._well_rows(db, "ops_merge", PLATE, "A1")
    more = pd.DataFrame({"plate": PLATE, "well": "A1",
                         "site": frame["site"].to_numpy(np.int64),
                         "label": frame["label"].to_numpy(np.int64)})
    more["object_id"] = np.arange(len(more), dtype=np.int64) + int(
        links["object_id"].max()) + 1
    ops_engine._replace_well_rows(db, "ops_merge", pd.concat(
        [links[["plate", "well", "site", "label", "object_id"]], more],
        ignore_index=True), PLATE, "A1")


def _record_refill(run):
    """The run record of a refill of field 41 with its seam to field 40."""
    path = os.path.join(str(run), ops_engine.RUN_RECORD)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"refills": [{"well": "A1", "fields": [REFILLED],
                                "seams_reowned": [[SEAM, REFILLED]]}]}, handle)


def _refill(run, dna=1.0e5):
    """A refill of field 41 whose cells are bright enough to move the DNA median."""
    _add_refilled_field(run, dna)
    _record_refill(run)


def _fields(keys):
    """The field of each ``object_key``."""
    return (np.asarray(keys, np.int64) >> 20) & (2 ** 24 - 1)


def _untouched(frame):
    """The rows of fields neither refilled nor seam."""
    return frame[~np.isin(_fields(frame.index), [REFILLED, SEAM])]


def _fresh_calls(run):
    """What a fresh scale calls now: the writer run on a copy without the frozen scale or refill record."""
    copy = run.parent / "fresh"
    shutil.copytree(run, copy)
    os.remove(ops_engine._ph_mitotic_scale_path(str(copy), "A1"))
    os.remove(os.path.join(str(copy), ops_engine.RUN_RECORD))
    _tables(copy)
    return _stored(copy)["mitotic"]


def test_the_frozen_scale_equals_a_fresh_one_when_nothing_changed(tmp_path):
    run, report = _run(tmp_path)
    note = report["wells"]["A1"]["mitotic"]
    assert note["frozen_scale"] == "written"
    path = ops_engine._ph_mitotic_scale_path(str(run), "A1")
    assert note["scale_table"] == path
    frozen = pd.read_parquet(path)
    assert list(frozen.columns) == list(ops_engine._PH_MITOTIC_SCALE_COLUMNS)
    assert set(frozen["term"]) == {"dna", "area"}
    first = _stored(run)["mitotic"]
    assert 0 < first.sum() < len(first)

    again = _tables(run)["wells"]["A1"]["mitotic"]
    assert again["frozen_scale"] == "read"
    assert again["scale_digest"] == note["scale_digest"]
    pd.testing.assert_series_equal(_stored(run)["mitotic"], first)

    os.remove(path)
    rebuilt = _tables(run)["wells"]["A1"]["mitotic"]
    assert rebuilt["frozen_scale"] == "written"
    assert rebuilt["scale_digest"] == note["scale_digest"]
    pd.testing.assert_series_equal(_stored(run)["mitotic"], first)


def test_the_store_run_is_stamped_with_the_scale_digest(tmp_path):
    run, report = _run(tmp_path)
    import duckdb

    conn = duckdb.connect(os.path.join(str(run), "measurements", store.CATALOG),
                          read_only=True)
    try:
        rows = conn.execute("SELECT run_id, settings FROM spacr_runs").fetchall()
    finally:
        conn.close()
    stamps = [json.loads(text).get("mitotic_scale_stamp") for _r, text in rows]
    stamp = next(s for s in stamps if s)["A1"]
    note = report["wells"]["A1"]["mitotic"]
    assert stamp["digest"] == note["scale_digest"]
    assert stamp["table"] == "ops_mitotic_scale_A1.parquet"
    assert stamp["run_id"] in {str(r) for r, _t in rows}


@pytest.mark.parametrize("writer", ["ph_tables", "reown"])
def test_a_refill_keeps_untouched_calls_byte_identical(tmp_path, writer):
    run, _report = _run(tmp_path)
    before = _stored(run)
    _refill(run)
    if writer == "ph_tables":
        note = _tables(run)["wells"]["A1"]["mitotic"]
    else:
        settings = {**phtables.SETTINGS, "dst_root": str(run),
                    "ops_mitotic_dna_z": DNA_Z}
        note = ops_engine._ph_reown_store(str(run / "measurements.db"), PLATE,
                                          "A1", str(run), settings)["mitotic"]
    assert note["frozen_scale"] == "read"
    after = _stored(run)
    kept = _untouched(before).index
    assert after.loc[kept, "mitotic"].to_numpy().tobytes() == _untouched(
        before)["mitotic"].to_numpy().tobytes()

    fresh = _fresh_calls(run)
    flipped = (fresh.loc[kept] != before.loc[kept, "mitotic"]).sum()
    assert flipped > 0, "the added cells must move a fresh scale"

    block = note["writeback"]
    assert block["scale"] == "read"
    assert block["changed"]["untouched"]["changed"] == 0
    assert block["added"] == int(np.isin(_fields(after.index), [REFILLED]).sum())
    with open(os.path.join(str(run), ops_engine.RUN_RECORD), encoding="utf-8") as handle:
        record = json.load(handle)
    assert record["refills"][-1]["mitotic"]["changed"]["untouched"]["changed"] == 0


def test_a_borderline_cell_keeps_its_call(tmp_path):
    run, report = _run(tmp_path)
    frozen = pd.read_parquet(report["wells"]["A1"]["mitotic"]["scale_table"])
    dna = frozen[frozen["term"] == "dna"].iloc[0]
    stored = _stored(run, "nucleus")
    called = _untouched(stored)[_untouched(stored)["mitotic"] == 1]
    z = (called[DNA].astype(np.float64) - dna["centre"]) / dna["spread"]
    border = z.idxmin()
    assert z.min() - DNA_Z < 1.0
    _refill(run)
    _tables(run)
    assert _stored(run).loc[border, "mitotic"] == 1
    assert _fresh_calls(run).loc[border] == 0


def test_a_well_stored_before_the_frozen_scale_carries_its_calls(tmp_path):
    run, _report = _run(tmp_path)
    os.remove(ops_engine._ph_mitotic_scale_path(str(run), "A1"))
    before = _stored(run)
    assert ops_run_infra._refill_mitotic_scale(str(run), PLATE, "A1") == "carried"
    _refill(run)
    note = _tables(run)["wells"]["A1"]["mitotic"]
    assert note["frozen_scale"] == "carried"
    assert note["rewritten_fields"] == [SEAM, REFILLED]
    assert not os.path.isfile(ops_engine._ph_mitotic_scale_path(str(run), "A1"))
    after = _stored(run)
    outside = before.index[~np.isin(_fields(before.index), [SEAM, REFILLED])]
    assert note["carried_rows"] == len(outside)
    assert after.loc[outside, "mitotic"].to_numpy().tobytes() == before.loc[
        outside, "mitotic"].to_numpy().tobytes()
    assert note["writeback"]["changed"]["untouched"]["changed"] == 0
    with open(os.path.join(str(run), ops_engine.RUN_RECORD), encoding="utf-8") as handle:
        assert json.load(handle)["refills"][-1]["mitotic"]["scale"] == "carried"


def _nightly_robust_z(cells, features, *, control, group="well"):
    """``robust_z_to_controls`` exactly as nightly c395fee3bf computed it, before item 1207."""
    from spacr.batch_correction import _center, _scale
    from spacr.gene_measurement_compare import MAD_TO_SD

    control = pd.Series(control, index=cells.index).fillna(False).astype(bool)
    values = cells.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")
    out = pd.DataFrame(np.nan, index=cells.index, columns=list(features))
    for _key, rows in cells.groupby(group, sort=False).groups.items():
        rows = pd.Index(rows)
        reference = values.loc[rows[control.loc[rows].to_numpy()]]
        if reference.empty:
            continue
        centre = _center(reference, True)
        spread = _scale(reference, True, centre=centre, constant=MAD_TO_SD,
                        zero_scale="nan")
        out.loc[rows] = ((values.loc[rows] - centre) / spread).to_numpy()
    return out


def _float32_cells(seed=5):
    """Two wells of float32 measurements, a few NaN, and a control mask."""
    rng = np.random.default_rng(seed)
    count = 400
    cells = pd.DataFrame({
        "well": np.where(np.arange(count) < 250, "A1", "B2"),
        "dna": rng.gamma(4, 250, count).astype(np.float32),
        "area": rng.uniform(100, 400, count).astype(np.float32),
        "cv": rng.normal(0.3, 0.05, count).astype(np.float32)})
    cells.loc[[3, 300], "dna"] = np.nan
    control = pd.Series(np.arange(count) % 3 == 0, index=cells.index)
    return cells, control


def test_without_a_scale_z_and_calls_are_byte_identical_to_nightly():
    from spacr.gene_measurement_compare import robust_z_to_controls

    cells, control = _float32_cells()
    features = ["dna", "area", "cv"]
    old = _nightly_robust_z(cells, features, control=control)
    new = robust_z_to_controls(cells, features, control=control)
    assert new.to_numpy().tobytes() == old.to_numpy().tobytes()
    assert list(new.dtypes) == list(old.dtypes)
    recorded, scale = robust_z_to_controls(cells, features, control=control,
                                           return_scale=True)
    assert recorded.to_numpy().tobytes() == old.to_numpy().tobytes()
    assert set(scale["group"]) == {"A1", "B2"}

    z = _nightly_robust_z(cells, ["dna", "area"], control=control)
    expected = (z["dna"] > 0.5) & (z["area"] <= 0.0)
    for kwargs in ({}, {"return_scale": True}):
        calls = mitotic_calls(cells, dna="dna", area="area", dna_z=0.5,
                              reference=control, **kwargs)
        calls = calls[0] if kwargs else calls
        assert calls.to_numpy().tobytes() == expected.to_numpy().tobytes()


def test_a_frozen_scale_agrees_with_the_fresh_z_to_float_precision():
    from spacr.gene_measurement_compare import robust_z_to_controls

    cells, control = _float32_cells()
    fresh, scale = robust_z_to_controls(cells, ["dna", "area"], control=control,
                                        return_scale=True)
    frozen = robust_z_to_controls(cells, ["dna", "area"], scale=scale)
    np.testing.assert_allclose(frozen.to_numpy(), fresh.to_numpy(),
                               rtol=1e-5, atol=1e-5, equal_nan=True)


def test_a_classifier_call_is_unchanged_by_returning_its_statistics():
    from sklearn.linear_model import LogisticRegression

    from spacr.ops_mitotic import predict_mitotic

    cells, _control = _float32_cells()
    cells = cells.fillna(0.0)
    labels = cells["dna"] > cells["dna"].median()
    model = LogisticRegression().fit(cells[["dna", "area"]].to_numpy(), labels)
    bundle = {"features": ["dna", "area"], "normalise_by": "well",
              "threshold": 0.5, "model": model}
    plain = predict_mitotic(bundle, cells, probability=True,
                            reference_cells=cells)
    again, stats = predict_mitotic(bundle, cells, probability=True,
                                   reference_cells=cells,
                                   return_normalization=True)
    assert plain.to_numpy().tobytes() == again.to_numpy().tobytes()
    frozen = predict_mitotic(bundle, cells, probability=True,
                             normalization=stats)
    assert frozen.to_numpy().tobytes() == plain.to_numpy().tobytes()


def test_a_scale_made_with_another_rule_is_refused():
    rng = np.random.default_rng(2)
    cells = pd.DataFrame({"well": "A1", "dna": rng.gamma(4, 250, 200),
                          "area": rng.uniform(100, 400, 200)})
    calls, scale = mitotic_calls(cells, dna="dna", area="area", dna_z=1.0,
                                 return_scale=True)
    assert list(scale.columns) == list(MITOTIC_SCALE_COLUMNS)
    again = mitotic_calls(cells, dna="dna", area="area", dna_z=1.0, scale=scale)
    assert again.tolist() == calls.tolist()
    with pytest.raises(ValueError, match="frozen mitotic scale"):
        mitotic_calls(cells, dna="dna", area="area", dna_z=2.0, scale=scale)


def test_the_mitotic_flag_is_recomputed_from_the_store(tmp_path):
    run, report = _run(tmp_path)
    paths = glob.glob(os.path.join(str(run), "measurements", "tables", "nucleus",
                                   f"plate={PLATE}", "well=A1", "*.parquet"))
    stored = pq.read_table(paths[0])
    for column in (DNA, "nucleus_area"):
        assert pa.types.is_float32(stored.schema.field(column).type) or \
            pa.types.is_float64(stored.schema.field(column).type), column
    frame = stored.to_pandas()
    frame["well"] = "A1"
    frozen = pd.read_parquet(report["wells"]["A1"]["mitotic"]["scale_table"])
    again = mitotic_calls(frame.astype({DNA: np.float32,
                                        "nucleus_area": np.float32}),
                          dna=DNA, area="nucleus_area", dna_z=DNA_Z,
                          scale=frozen[list(MITOTIC_SCALE_COLUMNS)])
    assert frame["mitotic"].notna().all()
    assert again.astype(float).to_numpy().tobytes() == frame[
        "mitotic"].astype(float).to_numpy().tobytes()


def test_the_store_keeps_the_mitotic_inputs_at_float32():
    from spacr.store_columns import least_float

    from spacr.store_columns import LEAST_FLOAT_RULES, MITOTIC_INPUTS

    for column in (DNA, "nucleus_area", "nucleus_dapi_cv_intensity",
                   "nucleus_dapi_homogeneity_distance_2", "nucleus_solidity",
                   "cytoplasm_dapi_mean_intensity"):
        assert least_float(column) == "float32", column
    assert least_float("cell_area") is None
    assert LEAST_FLOAT_RULES[1207] == ("float32", MITOTIC_INPUTS)


def test_a_classifier_scale_round_trips_its_statistics():
    from spacr.ops_mitotic import (_fit_population_normalization,
                                   normalization_scale, scale_normalization)

    rng = np.random.default_rng(4)
    cells = pd.DataFrame({"well": ["A1"] * 50 + ["A2"] * 50,
                          "a": rng.normal(0, 1, 100), "b": rng.gamma(2, 3, 100)})
    fitted = _fit_population_normalization(cells, ["a", "b"], "well")
    bundle = {"features": ["a", "b"], "normalise_by": "well", "threshold": 0.5}
    back = scale_normalization(normalization_scale(fitted, 0.5), bundle)
    for well in ("A1", "A2"):
        for key in ("median", "scale"):
            assert back["groups"][well][key].tobytes() == \
                fitted["groups"][well][key].tobytes()
    with pytest.raises(ValueError, match="frozen mitotic scale"):
        scale_normalization(normalization_scale(fitted, 0.5),
                            {**bundle, "threshold": 0.7})


def test_store_diff_reports_key_column_changes_outside_the_refilled_fields(tmp_path):
    run, _report = _run(tmp_path)
    before = tmp_path / "before"
    shutil.copytree(run / "measurements", before)
    _refill(run)
    _tables(run)
    clean = store.store_diff(str(before), str(run / "measurements"), ["A1"],
                             fields=[SEAM, REFILLED])
    checked = [p for p in clean["parts"] if p.get("fields") is not None]
    assert checked and all(not p["fields"]["violations"] for p in checked)
    assert clean["ok"], clean["violations"]

    os.remove(ops_engine._ph_mitotic_scale_path(str(run), "A1"))
    os.remove(os.path.join(str(run), ops_engine.RUN_RECORD))
    _tables(run)
    flipped = store.store_diff(str(before), str(run / "measurements"), ["A1"],
                               fields=[SEAM, REFILLED])
    assert not flipped["ok"]
    assert any("mitotic" in v and "field " in v for v in flipped["violations"])
    unchecked = store.store_diff(str(before), str(run / "measurements"), ["A1"])
    assert unchecked["ok"]


def test_the_store_diff_command_takes_fields(tmp_path, capsys):
    run, _report = _run(tmp_path)
    before = tmp_path / "before"
    shutil.copytree(run / "measurements", before)
    _refill(run)
    _tables(run)
    code = store.store_diff_main([str(before), str(run / "measurements"),
                                  "--well", "A1", "--fields", f"{SEAM},{REFILLED}"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FIELDS P_1/A1 cell:" in out


def _seam_table(path):
    """An ownership table with one linked cell, an owner beside it in each field and one far away."""
    table = pd.DataFrame({
        "plate": PLATE, "well": "A1",
        "site": [1, 2, 2, 1, 2],
        "label": [1, 7, 5, 2, 6],
        "component": [0, 0, 1, 2, 3],
        "is_owner": [True, False, True, True, True],
        "well_y": [100.0, 101.0, 106.0, 110.0, 500.0],
        "well_x": [100.0, 100.0, 100.0, 100.0, 500.0],
        "area": [900.0, 900.0, 400.0, 800.0, 900.0]})
    table.attrs["refused_edges"] = 1
    table.to_parquet(path, index=False)


def test_the_seam_report_counts_owners_without_a_link_beside_a_linked_cell(tmp_path):
    _seam_table(ops_engine._ph_cross_field_path(str(tmp_path), "A1"))
    links = pd.DataFrame({"site": [1], "label": [1], "object_id": [11]})
    report = ops_engine._ph_seam_gap_report(str(tmp_path), "A1", links)
    assert report["mode"] == "report"
    assert report["owners"] == 4
    assert report["owners_without_link"] == 3
    assert report["refused_same_field_edges"] == 1
    other = report["other_field"]
    assert other["owners"] == 1
    assert other["distance_px"]["4-8"] == 1
    assert other["area_below_600"] == 1
    assert other["refused_same_field"] == 1
    same = report["same_field"]
    assert same["owners"] == 1
    assert same["distance_px"]["8-12"] == 1
    assert same["area_below_600"] == 0
    assert ops_engine._ph_seam_gap_report(str(tmp_path / "none"), "A1", links) is None


def test_the_seam_report_counts_nothing_when_every_owner_is_linked(tmp_path):
    _seam_table(ops_engine._ph_cross_field_path(str(tmp_path), "A1"))
    links = pd.DataFrame({"site": [1, 2, 1, 2], "label": [1, 5, 2, 6],
                          "object_id": [11, 12, 13, 14]})
    report = ops_engine._ph_seam_gap_report(str(tmp_path), "A1", links)
    assert report["owners_without_link"] == 0
    assert report["other_field"]["owners"] == report["same_field"]["owners"] == 0


#: The real-data fixture of the measurement below: the L6 phenotype cells of
#: tests/test_ops_e2e_testdata.py (Funk plate 20200202_6W-LaC024A, well A1).
L6_CELLS = os.path.join(os.path.dirname(__file__), "data", "ops_e2e_l6", "tables",
                        "ops_phenotype_cells", "plate=20200202_6W-LaC024A",
                        "well=A1", "part-0.parquet")


@pytest.mark.skipif(not os.path.isfile(L6_CELLS), reason="no L6 fixture")
@pytest.mark.parametrize("dna_z", [3.0, 2.0, 1.0, 0.5])
def test_measurement_the_float32_cast_flips_no_call_on_real_cells(dna_z):
    """MEASUREMENT (item 1207): the call on float64 inputs (nightly) and on float32-cast ones (1207).

    Same rows, same scale (the float64 one) and also each with its own fresh
    scale. Measured 2026-12-10 on 490 cells: 0 flips at every threshold;
    the stored DAPI mean and nucleus area are already exact in float32, so
    the cast changes no value. Deterministic: a fixed file.
    """
    cells = pd.read_parquet(L6_CELLS)
    cells["well"] = "A1"
    cast = cells.astype({DNA: np.float32, "nucleus_area": np.float32})
    nightly, scale = mitotic_calls(cells, dna=DNA, area="nucleus_area",
                                   dna_z=dna_z, return_scale=True)
    same_scale = mitotic_calls(cast, dna=DNA, area="nucleus_area",
                               dna_z=dna_z, scale=scale)
    own_scale = mitotic_calls(cast, dna=DNA, area="nucleus_area", dna_z=dna_z)
    assert len(cells) == 490 and nightly.any()
    assert int((nightly != same_scale).sum()) == 0
    assert int((nightly != own_scale).sum()) == 0
