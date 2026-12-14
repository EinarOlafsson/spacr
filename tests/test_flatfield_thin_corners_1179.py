"""Item 1179: a flat-field block with too few objects takes the nearest well-supported value.

Synthetic object tables of a known flat-field; the corner the old fit ran wild in holds no,
few, or only stray bright objects.
"""
import importlib.util
import json
import os
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from spacr import ops_flatfield as F

CELLS, BLOCK, OFFSET = 60, 16, 300.0
PX = CELLS * BLOCK
OPTIONS = dict(column="nucleus_dapi_mean_intensity", offset=OFFSET, field_px=PX, map_grid="lookup",
               lookup="zoom_endpoints")


def truth(y, x):
    """The known flat-field: 1 at the centre, 0.55 in the corners; per block it falls as a real one does."""
    radius = np.hypot(y - PX / 2, x - PX / 2) / (PX / 2 * np.sqrt(2))
    return np.exp(-0.6 * radius ** 2)


def truth_map():
    """The truth where the zoom lookup reads each block."""
    at = np.linspace(0, PX - 1, CELLS)
    return truth(*np.meshgrid(at, at, indexing="ij"))


def objects(per_block=30, seed=0, reach=8, kind="empty", wells=1, fields=1):
    """A table with a thin top-left corner: ``empty``, ``few`` (density falls to 0) or ``stray``."""
    rng = np.random.default_rng(seed)
    n = rng.poisson(per_block * CELLS ** 2)
    y, x = rng.uniform(0, PX, (2, n))
    values = truth(y, x) * np.exp(rng.normal(0, 0.45, n))
    distance = np.hypot(y, x) / BLOCK / reach
    if kind != "even":
        keep = distance > 1 if kind == "empty" else rng.uniform(size=n) < np.clip(distance, 0, 1) ** 6
        y, x, values = y[keep], x[keep], values[keep]
    if kind == "stray":
        y = np.r_[y, rng.uniform(0, 5 * BLOCK, 6)]
        x = np.r_[x, rng.uniform(0, 5 * BLOCK, 6)]
        values = np.r_[values, rng.uniform(1, 4, 6)]
    return pd.DataFrame({"well": [f"A{i % wells + 1}" for i in range(len(y))],
                         "site": rng.integers(0, fields, len(y)), "nucleus_cy": y, "nucleus_cx": x,
                         "nucleus_dapi_mean_intensity": OFFSET + 3000 * values})


def replaced_mask(info):
    """The replaced blocks of a map record as a mask."""
    mask = np.zeros((CELLS, CELLS), bool)
    for row, column in info["replaced_blocks"]["cells"]:
        mask[row, column] = True
    return mask


@pytest.mark.parametrize("kind", ["empty", "few", "stray"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_thin_corner_gives_no_extrapolated_value_and_the_rest_is_unchanged(kind, seed):
    table = objects(kind=kind, seed=seed)
    old, off = F.build_nuclear_flat(table, min_objects=0, **OPTIONS)
    new, info = F.build_nuclear_flat(table, **OPTIONS)
    mask = replaced_mask(info)
    assert off["replaced_blocks"]["count"] == 0 and off["replaced_blocks"]["cells"] == []
    assert mask[0, 0] and mask.sum() == info["replaced_blocks"]["count"]
    assert not mask[12:, :].any() and not mask[:, 12:].any()
    assert info["replaced_blocks"]["share_pct"] == pytest.approx(100 * mask.mean())
    assert new.dtype == old.dtype == np.float32
    assert new[~mask].tobytes() == old[~mask].tobytes()
    assert set(new[mask].tolist()) <= set(old[~mask].tolist())
    error = np.abs(np.log(new / truth_map()))[:14, :14]
    assert np.exp(error.max()) < 1.45


def test_the_old_fit_runs_wild_where_stray_objects_stand_in_an_empty_corner():
    worst = {0: 0.0, F.FLAT_MIN_OBJECTS: 0.0}
    for seed in range(6):
        for needed in worst:
            flat, _info = F.build_nuclear_flat(objects(kind="stray", seed=seed), min_objects=needed, **OPTIONS)
            worst[needed] = max(worst[needed], float(np.exp(np.abs(np.log(flat / truth_map()))[:14, :14].max())))
    assert worst[0] > 5 and worst[F.FLAT_MIN_OBJECTS] < 1.45


def test_support_falls_when_objects_are_on_one_side_only():
    even = F.block_support(np.full((CELLS, CELLS), 100.0))
    assert even[0, 0] / even[30, 30] == pytest.approx(0.098, abs=0.005)
    half = np.full((CELLS, CELLS), 100.0)
    half[:, :30] = 0
    hole = np.full((CELLS, CELLS), 100.0)
    hole[27:33, 27:33] = 0
    near = [gaussian_filter(c, 2.0, mode="constant")[at] for c, at in ((half, (30, 28)), (hole, (30, 30)))]
    one_side, around = F.block_support(half)[30, 28], F.block_support(hole)[30, 30]
    assert near[0] > 0.5 * near[1], "about as many objects are near both blocks"
    assert one_side < 0.2 * around, "the value with objects on one side rests on far fewer"
    assert F.block_support(np.zeros((CELLS, CELLS))).max() == 0


def test_support_is_the_variance_of_the_fitted_value():
    """The number equals ``1 / sum(l_i^2 / n_i)`` with the weights of the fit itself."""
    rng = np.random.default_rng(3)
    count = rng.poisson(6, (24, 24)).astype(float)
    count[:5, :5] = 0
    support = F.block_support(count)
    terms = F._QUADRATIC_TERMS
    for row, column in ((12, 12), (3, 8), (23, 23), (5, 5)):
        total = 0.0
        yy, xx = np.mgrid[:24, :24].astype(float)
        bell = np.exp(-((yy - row) ** 2 + (xx - column) ** 2) / 8) * (abs(yy - row) <= 8) * (abs(xx - column) <= 8)
        design = np.stack([(xx - column) ** a * (yy - row) ** b for a, b in terms], -1).reshape(-1, 6)
        weight = (count * bell).ravel()
        solve = np.linalg.solve(design.T @ (weight[:, None] * design), np.eye(6)[0])
        line = (design @ solve) * weight
        total = np.sum(line[weight > 0] ** 2 / count.ravel()[weight > 0])
        assert line.sum() == pytest.approx(1)
        assert support[row, column] == pytest.approx(1 / total, rel=1e-4)


@pytest.mark.parametrize("per_block", [2, 4, 30])
def test_an_evenly_filled_field_keeps_every_block(per_block):
    table = objects(per_block=per_block, kind="even")
    old, _off = F.build_nuclear_flat(table, min_objects=0, **OPTIONS)
    new, info = F.build_nuclear_flat(table, **OPTIONS)
    assert info["replaced_blocks"]["count"] == 0 and new.tobytes() == old.tobytes()


def test_a_thin_map_needs_less_than_the_full_count():
    _flat, info = F.build_nuclear_flat(objects(per_block=4, kind="few"), **OPTIONS)
    record = info["replaced_blocks"]
    assert record["median_count"] == 4
    assert record["needed"] == pytest.approx(F.FLAT_EVEN_SHARE * 4 * 20.06, rel=0.1)
    assert record["needed"] < record["min_objects"] == F.FLAT_MIN_OBJECTS
    assert 0 < record["share_pct"] < 6


def test_the_count_is_derived_from_a_table():
    found = F.support_for_interval(objects(per_block=12, kind="even", fields=30), draws=60, **OPTIONS)
    assert found["resampled"] == "fields" and 350 < found["count"] < 700
    widths = [line["half_width_pct"] for line in found["curve"] if line["blocks"] > 20]
    assert widths == sorted(widths, reverse=True)


def test_the_tool_derives_the_count_and_uses_the_same_rule(tmp_path):
    path = pathlib.Path(F.__file__).parents[1] / "tools" / "flat_sample_size.py"
    if not path.is_file():
        pytest.skip("the tools folder is not installed")
    spec = importlib.util.spec_from_file_location("flat_sample_size_1179", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    table = objects(per_block=12, kind="few", fields=30)
    table.to_parquet(tmp_path / "objects_p_DAPI.parquet")
    field = tool.Field((PX, PX), OPTIONS["column"], "nucleus_cy", "nucleus_cx", OFFSET, 32.0)
    field.build(table)
    _flat, info = F.build_nuclear_flat(table, **OPTIONS)
    assert field.replaced == info["replaced_blocks"]
    tool.main(["--tables", str(tmp_path), "--field-px", str(PX), "--out", str(tmp_path / "o.csv"),
               "--offset", str(OFFSET), "--support", "--support-draws", "20"])
    derived = pd.read_csv(tmp_path / "o_support.csv")
    assert derived["count_for_5_pct"].iloc[0] > 100


def test_the_written_record_lists_the_replaced_blocks(tmp_path):
    flat, info = F.build_nuclear_flat(objects(), **OPTIONS)
    folder = str(tmp_path / "maps")
    written = F.write_nuclear_flat(folder, "p", "DAPI", flat, info)
    cells = info["replaced_blocks"]["cells"]
    assert written["method"]["DAPI"]["replaced_blocks"]["cells"] == cells
    assert json.loads((tmp_path / "maps" / "flat_p_DAPI.json").read_text())["replaced_blocks"]["cells"] == cells
    maps, _offsets, loaded = F.load_flat_maps(folder, ["DAPI"])
    assert maps["DAPI"].tobytes() == flat.tobytes()
    assert loaded["method"]["DAPI"]["replaced_blocks"]["count"] == len(cells)


def test_a_sparse_map_says_so_in_plain_words():
    _flat, info = F.build_nuclear_flat(objects(per_block=4, kind="few"), **OPTIONS)
    record = info["replaced_blocks"]
    assert "sparse" in record["note"] and "can be less certain" in record["note"]
    assert "in every channel measured" in record["basis"] and str(F.FLAT_MIN_OBJECTS) in record["basis"]
    assert f"{record['needed']:.0f} effective objects" in record["note"]
    assert f"rests on {record['least_kept']:.0f}" in record["note"]
    assert record["kept_below_min_pct"] > 90
    summary = F.replaced_summary(info)
    assert summary["note"] == record["note"] and "cells" not in summary
    _flat, dense = F.build_nuclear_flat(objects(per_block=130, kind="few"), **OPTIONS)
    assert "note" not in dense["replaced_blocks"] and "reason" not in dense["replaced_blocks"]


def test_a_map_without_one_supported_block_is_left_as_fitted_with_the_reason(monkeypatch):
    flat = np.linspace(0.2, 1, CELLS ** 2, dtype=np.float32).reshape(CELLS, CELLS)
    same, record = F.replace_thin_blocks(flat, np.zeros((CELLS, CELLS)))
    assert same.tobytes() == flat.tobytes() and record["count"] == 0 and record["rule"] == "off"
    assert record["reason"] == "left as fitted: the median block holds no object"
    monkeypatch.setattr(F, "FLAT_EVEN_SHARE", 2.0)
    same, record = F.replace_thin_blocks(flat, np.ones((CELLS, CELLS)))
    assert same.tobytes() == flat.tobytes() and record["count"] == 0 and record["cells"] == []
    assert record["reason"] == "left as fitted: no block rests on enough objects"


def _without(table, cy, cx, radius):
    """The table without the objects within ``radius`` blocks of a block."""
    far = np.hypot(table["nucleus_cy"] / BLOCK - cy, table["nucleus_cx"] / BLOCK - cx) > radius
    return table[far].reset_index(drop=True)


@pytest.mark.parametrize("per_block", [30, 290])
@pytest.mark.parametrize("radius", [9, 14, 20])
def test_an_empty_corner_takes_supported_values_up_to_its_rim(per_block, radius):
    table = _without(objects(per_block=per_block, kind="even"), 0, 0, radius)
    flat, info = F.build_nuclear_flat(table, **OPTIONS)
    _median, count = F.nuclear_median_grid(*(table[c].to_numpy() for c in (
        "nucleus_cy", "nucleus_cx", "nucleus_dapi_mean_intensity")), block=BLOCK, size=CELLS)
    mask, reach = replaced_mask(info), F._objects_in_reach(count, 2.0)
    assert mask[0, 0] and mask[reach < 3].all() and not mask[:, 35:].any()
    assert info["centre_support"] > 6
    assert np.abs(flat / truth_map() - 1)[~mask].max() < 0.25
    assert flat[mask].min() >= flat[~mask].min() and flat[mask].max() <= flat[~mask].max()


def test_an_empty_centre_and_a_sparse_map_still_lack_support():
    _flat, info = F.build_nuclear_flat(_without(objects(kind="even"), 30, 30, 14), **OPTIONS)
    assert info["replaced_blocks"]["count"] and info["centre_support"] < 6
    _flat, info = F.build_nuclear_flat(objects(per_block=0.05, kind="even"), **OPTIONS)
    assert info["replaced_blocks"]["rule"] == "off" and info["least_support"] < 6


def test_the_limit_is_written_in_one_place():
    from spacr.illumination import illumination_settings
    from spacr.ops_settings import OPS_DEFAULTS, OPS_TOOLTIPS

    assert F.FLAT_MIN_OBJECTS == 600 == OPS_DEFAULTS["ops_flatfield_min_objects"]
    assert illumination_settings({})["illumination_min_objects"] == 600
    assert "Default 600." in OPS_TOOLTIPS["ops_flatfield_min_objects"]


def test_old_settings_files_keep_the_old_fit():
    from spacr.illumination import _nuclear_settings_options, illumination_settings
    from spacr.ops_settings import OPS_TOOLTIPS, ops_defaults
    from spacr.settings import DEFAULT_CHANGES, SETTINGS_SCHEMA_VERSION, _fold_older_defaults

    row = next(v for v, keys in DEFAULT_CHANGES.items() if "ops_flatfield_min_objects" in keys)
    assert SETTINGS_SCHEMA_VERSION >= row
    old, new = {"plate": "P"}, {"plate": "P"}
    _fold_older_defaults(old, row - 1)
    _fold_older_defaults(new, row)
    assert old["ops_flatfield_min_objects"] == old["illumination_min_objects"] == 0
    assert "ops_flatfield_min_objects" not in new
    assert F._nuclear_options(ops_defaults({**old}))["min_objects"] == 0
    assert F._nuclear_options(ops_defaults({}))["min_objects"] == F.FLAT_MIN_OBJECTS
    assert _nuclear_settings_options({"illumination_min_objects": 0})["min_objects"] == 0
    assert illumination_settings({})["illumination_min_objects"] == F.FLAT_MIN_OBJECTS
    assert len(OPS_TOOLTIPS["ops_flatfield_min_objects"]) <= 600
    with pytest.raises(ValueError, match="cannot be negative"):
        F._nuclear_options({"ops_flatfield_min_objects": -1})


@pytest.mark.parametrize("lookup", ["zoom_endpoints", "block_centre"])
def test_cells_centred_in_a_replaced_block_are_flagged_and_kept(tmp_path, lookup):
    from spacr.ops_engine import _ph_compartment_column, _ph_feature_columns, _ph_flat_flag

    grid = "lookup" if lookup == "zoom_endpoints" else "block_centre"
    flat, info = F.build_nuclear_flat(objects(), **{**OPTIONS, "map_grid": grid, "lookup": lookup})
    folder = str(tmp_path / "maps")
    F.write_nuclear_flat(folder, "p", "DAPI", flat, info)
    at = np.arange(CELLS) * ((PX - 1) / (CELLS - 1) if lookup == "zoom_endpoints" else BLOCK)
    at = at + (0 if lookup == "zoom_endpoints" else 8)
    cy, cx = (v.ravel() for v in np.meshgrid(at, at, indexing="ij"))
    table = pd.DataFrame({"label": np.arange(len(cy) + 1), "y": np.r_[cy, np.nan], "x": np.r_[cx, np.nan]})
    out = _ph_flat_flag(table, folder, ["DAPI", "GFP"], (PX, PX), "y", "x")
    assert len(out) == len(table) and str(out["flatfield_replaced"].dtype) == "boolean"
    assert out["flatfield_replaced"].isna().tolist() == [False] * len(cy) + [True]
    flagged = out["flatfield_replaced"][:-1].to_numpy(bool).reshape(CELLS, CELLS)
    assert (flagged == replaced_mask(info)).all() and flagged.any()
    assert "flatfield_replaced" not in _ph_feature_columns(["flatfield_replaced"])
    assert _ph_compartment_column("flatfield_replaced", "cell")
    assert not _ph_compartment_column("flatfield_replaced", "nucleus")
    plain, old = F.build_nuclear_flat(objects(), min_objects=0, **OPTIONS)
    F.write_nuclear_flat(str(tmp_path / "old"), "p", "DAPI", plain, old)
    assert list(_ph_flat_flag(table, str(tmp_path / "old"), ["DAPI"], (PX, PX), "y", "x")) == list(table)


def test_the_flag_reaches_the_cell_table_of_the_store(tmp_path, monkeypatch):
    from spacr import ops_engine, store
    from spacr.store_columns import declared_type, root_type
    from tests import test_seam_rescue_1139b as seam

    assert declared_type("cell", "flatfield_replaced") == "bool"
    assert root_type("ops_phenotype_cells", "flatfield_replaced") == "bool"
    assert root_type("ops_maskpass", "flatfield_replaced") == "bool"
    db, _report = seam._run(tmp_path, seam.NORMAL, raw=False, monkeypatch=monkeypatch)
    path = ops_engine._ph_cells_path(str(tmp_path), "A1")
    cells = pd.read_parquet(path)
    cells["flatfield_replaced"] = (cells["site"] == cells["site"].min()).astype("boolean")
    cells.to_parquet(path)
    ops_engine._ph_tables(db, seam.PLATE, ["A1"], seam._settings(), str(tmp_path))
    with store.open(os.path.join(str(tmp_path), "measurements")) as opened:
        held = opened.query(table="cell")
        assert "flatfield_replaced" not in opened.query(table="nucleus").columns
    flagged = held["flatfield_replaced"].astype(bool)
    assert len(held) == 3 and (flagged == (held["field"] == cells["site"].min())).all() and flagged.any()
