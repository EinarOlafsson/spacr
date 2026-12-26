"""Item 1254: a field whose alignment failed gives no links and owns no cell; per-field rates.

Known truth: nine overlapping fields image one well of planted cells. The
stored placement of the middle field is wrong by (17, -23) px, more than the
re-solve can recover, so every link it gets is a chance link and every well
position of its cells is wrong. Before this item such a field kept its links
(``ops_drop_failed_fields`` acts in the aggregate phase only) and took
ownership of cells from correctly placed fields.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_merge import (_assign_field_owners, field_transform,
                             interior_fields, low_rate_outliers)
from spacr.ops_flatfield import mask_pass
from spacr.ops_store import write_table

PLATE, WELL, SIDE, STEP = "P1", "A1", 240, 200
#: The misplaced field and the edge field without sequencing under most of it.
BAD, BARE = 4, 0
SPACING = 18


def _settings(**extra):
    return ops_engine.ops_defaults({
        "ops_align_model": "similarity", "ops_ph_image_format": "npz",
        "ops_ph_channels": "DAPI", "ops_ph_texture": False,
        "ops_flatfield": "none", **extra})


def _well(tmp_path, *, shift=(17.0, -23.0), silent=()):
    """Nine fields over planted cells; returns the database and the true cell of every copy."""
    rng = np.random.default_rng(1254)
    extent = 2 * STEP + SIDE
    grid = np.arange(SPACING, extent - SPACING / 2, SPACING)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    true = np.column_stack([yy.ravel(), xx.ravel()]) + rng.uniform(
        -5, 5, (yy.size, 2))
    db = str(tmp_path / "measurements.db")
    placed, cells, passes, copies = [], [], [], []
    folder = tmp_path / WELL / "phenotype_masks"
    folder.mkdir(parents=True)
    my, mx = np.mgrid[:SIDE, :SIDE]
    for site in range(9):
        origin = np.array([STEP * (site // 3), STEP * (site % 3)], float)
        error = np.asarray(shift, float) if site == BAD else np.zeros(2)
        centre = origin + SIDE / 2.0 + error
        transform = field_transform(1.0, 0.0, centre, (SIDE, SIDE))
        placed.append({
            "plate": PLATE, "well": WELL, "site": site,
            "centre_y": centre[0], "centre_x": centre[1], "is_anchor": 1,
            "scale": 1.0, "rotation_deg": 0.0,
            "offset_y": float(transform[2][0]),
            "offset_x": float(transform[2][1]), "field_height": SIDE,
            "field_width": SIDE, "transform_source": "anchor", "refined": 0})
        masks = np.zeros((SIDE, SIDE), np.uint32)
        nuclei = np.zeros_like(masks)
        label = 0
        for k, (y, x) in enumerate(true - origin):
            if not (0 <= y < SIDE and 0 <= x < SIDE):
                continue
            label += 1
            gap = np.hypot(my - y, mx - x)
            masks[(gap <= 6) & (masks == 0)] = label
            nuclei[gap <= 3] = label
            cells.append({"plate": PLATE, "well": WELL, "site": site,
                          "label": label, "centroid_row": y, "centroid_col": x,
                          "cell_dapi_mean_intensity": np.nan,
                          "nucleus_dapi_mean_intensity": np.nan})
            copies.append((site, label, k))
        np.savez_compressed(folder / f"site-{site}.npz", nuclei=nuclei,
                            cells=masks, nuclei_raw=nuclei)
        passed = mask_pass(nuclei, masks)
        passed.insert(0, "site", site)
        passes.append(passed)
    write_table(db, "ops_phenotype", pd.DataFrame(placed))
    pd.DataFrame(cells).to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), WELL))
    maskpass = pd.concat(passes, ignore_index=True)
    maskpass.insert(0, "well", WELL)
    maskpass.insert(0, "plate", PLATE)
    maskpass.to_parquet(ops_engine._ph_maskpass_path(str(tmp_path), WELL))
    seen = ~((true[:, 0] < 160) & (true[:, 1] < 200))
    objects = pd.DataFrame({
        "plate": PLATE, "well": WELL, "object_id": np.arange(len(true)),
        "centroid_y": true[:, 0], "centroid_x": true[:, 1]})[seen]
    write_table(db, "ops_objects", objects)
    truth = pd.DataFrame(copies, columns=["site", "label", "cell"])
    quiet = set(truth.loc[truth["site"].isin(silent), "cell"])
    calls = objects.loc[~objects["object_id"].isin(quiet),
                        ["plate", "well", "object_id"]]
    write_table(db, "ops_barcodes", calls.assign(
        barcode="ACGT", mapped_guide="ACGT", call_source="read"))
    return db, truth


def _run(tmp_path, **settings):
    db, truth = _well(tmp_path)
    chosen = _settings(**settings)
    owned = ops_engine._ph_cross_field_ownership(db, PLATE, WELL, chosen,
                                                 str(tmp_path))
    merged = ops_engine._ph_merge(db, PLATE, WELL, chosen, str(tmp_path),
                                  False)
    links = ops_engine._well_rows(db, "ops_merge", PLATE, WELL)
    owners = pd.read_parquet(ops_engine._ph_cross_field_path(
        str(tmp_path), WELL))
    return owned, merged, links.merge(truth, on=["site", "label"]), \
        owners.merge(truth, on=["site", "label"])


def test_by_default_the_failed_field_keeps_its_chance_links_and_cells(tmp_path):
    owned, merged, links, owners = _run(tmp_path)
    bad = links[links["site"].eq(BAD)]
    assert len(bad) > 0 and (bad["object_id"] != bad["cell"]).all()
    assert owners.loc[owners["site"].eq(BAD), "is_owner"].any()
    assert "failed_alignment" not in merged and merged["field_check"] is None
    assert "failed_alignment_fields" not in owned
    assert not (tmp_path / "ops_fieldcheck_A1.parquet").exists()
    assert set(owners["owner_status"]).isdisjoint({"failed_field"})
    assert merged["field_rates"]["alignment_failed"] == [BAD]


def test_a_failed_field_gets_no_links_and_owns_no_cell(tmp_path, capsys):
    owned, merged, links, owners = _run(
        tmp_path, ops_failed_field_links="drop")
    assert not links["site"].eq(BAD).any()
    assert (links["object_id"] == links["cell"]).all()
    bad = owners[owners["site"].eq(BAD)]
    assert not bad["is_owner"].any() and bad["owner_field"].isna().all()
    assert set(bad["owner_status"]) == {"failed_field"}
    assert not owners["nearest_field"].eq(BAD).any()
    assert owned["failed_alignment_fields"] == [BAD]
    assert owned["cells_not_owned_on_failed_fields"] > 0
    failed = merged["failed_alignment"]
    assert [f["site"] for f in failed["fields"]] == [BAD]
    assert failed["cells"] == len(bad) and failed["links_removed"] > 0
    assert "alignment" in failed["fields"][0]["reason"] or \
        "chance" in failed["fields"][0]["reason"]
    assert "alignment of fields [4] failed" in capsys.readouterr().out


def test_another_fields_copy_owns_the_cells_of_a_failed_field(tmp_path):
    _owned, _merged, _links, owners = _run(
        tmp_path, ops_failed_field_links="drop")
    good = owners[~owners["site"].eq(BAD)]
    whole = good[~good["touches_field_edge"].astype(bool)]
    assert good[good["is_owner"]].groupby("cell").size().eq(1).all()
    assert set(whole["cell"]) == set(good.loc[good["is_owner"], "cell"])
    both = set(owners.loc[owners["site"].eq(BAD), "cell"]) & set(whole["cell"])
    assert len(both) > 10


def test_a_well_without_a_failed_field_is_the_same_with_either_value(tmp_path):
    tables = {}
    for value in ("keep", "drop"):
        folder = tmp_path / value
        folder.mkdir()
        db, _truth = _well(folder, shift=(0.0, 0.0))
        chosen = _settings(ops_failed_field_links=value)
        ops_engine._ph_cross_field_ownership(db, PLATE, WELL, chosen,
                                             str(folder))
        report = ops_engine._ph_merge(db, PLATE, WELL, chosen, str(folder),
                                      False)
        assert report["field_rates"]["alignment_failed"] == []
        tables[value] = (
            ops_engine._well_rows(db, "ops_merge", PLATE, WELL),
            pd.read_parquet(ops_engine._ph_cross_field_path(str(folder),
                                                            WELL)))
    for kept, dropped in zip(tables["keep"], tables["drop"]):
        pd.testing.assert_frame_equal(kept, dropped)


def test_the_margin_rule_owns_nothing_on_a_failed_field(tmp_path):
    db, _truth = _well(tmp_path)
    chosen = _settings(ops_failed_field_links="drop", ops_ownership="a1",
                       ops_cross_field_ownership=False)
    ops_engine._ph_merge(db, PLATE, WELL, chosen, str(tmp_path), False)
    flags = pd.read_parquet(ops_engine._ph_ownership_path(str(tmp_path),
                                                          WELL))
    cells = pd.read_parquet(ops_engine._ph_cells_path(str(tmp_path), WELL))
    assert len(flags) == len(cells)
    assert not flags.loc[flags["site"].eq(BAD), "owned"].any()
    assert flags.loc[~flags["site"].eq(BAD), "owned"].any()


def test_an_ownership_table_made_with_the_other_value_is_made_again(tmp_path):
    db, _truth = _well(tmp_path)
    keep, drop = _settings(), _settings(ops_failed_field_links="drop")
    ops_engine._ph_cross_field_ownership(db, PLATE, WELL, keep, str(tmp_path))
    path = ops_engine._ph_cross_field_path(str(tmp_path), WELL)
    same = ops_engine._ph_stale_cross_field(
        path, ops_engine._ph_cross_field_options(keep))
    other = ops_engine._ph_stale_cross_field(
        path, ops_engine._ph_cross_field_options(drop))
    assert same["settings_differ"] == {}
    assert other["settings_differ"] == {
        "failed_fields": {"table": "keep", "run": "drop"}}
    assert "failed_fields" not in ops_engine._ph_read_cross_field_stamp(path)


def test_reown_keeps_a_failed_field_without_owners(tmp_path):
    db, _truth = _well(tmp_path)
    chosen = _settings(ops_failed_field_links="drop")
    ops_engine._ph_cross_field_ownership(db, PLATE, WELL, chosen,
                                         str(tmp_path))
    path = ops_engine._ph_cross_field_path(str(tmp_path), WELL)
    before = pd.read_parquet(path)
    ops_engine.reown_cross_field(str(tmp_path), wells=[WELL], db=db,
                                 settings=chosen)
    after = pd.read_parquet(path)
    assert not after.loc[after["site"].eq(BAD), "is_owner"].any()
    pd.testing.assert_series_equal(before["is_owner"], after["is_owner"])


def test_an_unknown_value_is_refused():
    with pytest.raises(ValueError, match="ops_failed_field_links"):
        ops_engine._ph_failed_field_links({"ops_failed_field_links": "off"})
    assert ops_engine._ph_failed_field_links({}) == "keep"


def test_the_merge_writes_rates_per_field_and_flags_the_interior_field_only(
        tmp_path, capsys):
    db, truth = _well(tmp_path)
    report = ops_engine._ph_merge(
        db, PLATE, WELL, _settings(ops_cross_field_ownership=False),
        str(tmp_path), False)["field_rates"]
    rates = pd.read_parquet(tmp_path / "ops_field_rates_A1.parquet")
    assert tuple(rates.columns) == ops_engine._PH_FIELD_RATE_COLUMNS
    rates = rates.set_index("site")
    assert rates["cells"].tolist() == truth.groupby("site").size().tolist()
    assert rates.index[rates["interior"]].tolist() == [BAD]
    assert rates.loc[BARE, "link_rate"] < 0.6
    assert not rates.loc[BARE, "link_rate_outlier"]
    good = rates.drop(index=[BAD, BARE])
    assert good["link_rate"].min() > 0.9
    assert rates.loc[BAD, "link_rate"] < 3 * rates.loc[BAD, "chance_rate"]
    assert rates.loc[BAD, "distance_median_px"] > 1.5
    assert good["distance_median_px"].max() < 0.5
    assert report["alignment_failed"] == [BAD]
    assert "see " in capsys.readouterr().out


def test_a_field_without_a_called_cell_is_named_wherever_it_lies(tmp_path):
    db, _truth = _well(tmp_path, shift=(0.0, 0.0), silent=(8,))
    report = ops_engine._ph_merge(
        db, PLATE, WELL, _settings(ops_cross_field_ownership=False),
        str(tmp_path), False)["field_rates"]
    assert report["fields_without_genotype"] == [8]


def test_a_merge_without_any_link_or_call_still_writes_the_rates(tmp_path):
    db, _truth = _well(tmp_path)
    far = ops_engine._well_rows(db, "ops_objects", PLATE, WELL)
    far["centroid_y"] += 1e5
    write_table(db, "ops_objects", far)
    report = ops_engine._ph_merge(
        db, PLATE, WELL, _settings(ops_cross_field_ownership=False,
                                   ops_genotype_table=str(tmp_path / "no.csv")),
        str(tmp_path), False)["field_rates"]
    assert report["link_rate_median"] == 0.0
    assert report["genotype_rate_median"] is None
    rates = pd.read_parquet(tmp_path / "ops_field_rates_A1.parquet")
    assert rates["genotyped"].isna().all() and len(rates) == 9


def test_low_rate_outliers_compares_the_taking_fields_only():
    rates = np.array([0.95, 0.96, 0.94, 0.95, 0.12, 0.20, np.nan])
    taking = np.array([True] * 5 + [False, True])
    assert np.flatnonzero(low_rate_outliers(rates, taking)).tolist() == [4]
    assert not low_rate_outliers(np.array([0.95, 0.90, 0.95]),
                                 np.ones(3, bool)).any()
    assert not low_rate_outliers(rates, np.zeros(7, bool)).any()


def test_interior_fields_ignore_a_missing_neighbour():
    grid = np.array([(y, x) for y in range(5) for x in range(5)], float) * 100
    inside = interior_fields(grid)
    assert inside.sum() == 9
    kept = np.arange(25) != 12
    assert interior_fields(grid[kept]).sum() == 8
    assert not interior_fields(grid[:5]).any()
    assert not interior_fields(grid[:3]).any()


def test_edges_to_a_failed_field_do_not_join_two_cells():
    cells = pd.DataFrame({
        "site": [0, 1, 2], "label": [1, 1, 1], "whole": True,
        "well_y": [0.0, 10.0, 5.0], "well_x": [0.0, 0.0, 0.0], "area": 1.0})
    edges = pd.DataFrame({"site_a": [0, 1], "label_a": [1, 1],
                          "site_b": [2, 2], "label_b": [1, 1],
                          "distance": [5.0, 5.0]})
    centres = {0: (0.0, 0.0), 1: (10.0, 0.0), 2: (5.0, 0.0)}
    owned = _assign_field_owners(cells, edges, centres=centres,
                                 centroid="linked", failed=(2,))
    assert owned["component"].nunique() == 3
    assert owned["is_owner"].tolist() == [True, True, False]
    assert owned["owner_status"].tolist() == ["owned", "owned", "failed_field"]
    assert owned.attrs["failed_field_owners"] == 1
    assert "placed_at_well_median" not in owned
