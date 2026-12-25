"""Item 1209: field-edge distances, the whole-copy margin and the stale ownership guard.

``nucleus_touches_field_edge`` is 0 on every owner by construction (only a
whole copy can own, and a whole cell holds a whole nucleus), and a cut edge
sliver that stops 1 or 2 px short of the field edge counts as whole. The
mask pass now records ``cell_edge_distance_px`` and
``nucleus_edge_distance_px``; the ownership table carries them with
``nucleus_near_field_edge``; ``ops_cross_field_whole_margin_px`` (default 0,
the rule before) makes a copy whole only beyond that margin; rescued seam
cells get computed values instead of a hard-coded False; and an implicit
ownership pass never silently keeps a stale ownership table.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

pytest.importorskip("scipy")

from spacr import ops_engine
from spacr.ops_flatfield import field_edge_distance, mask_pass
from spacr.ops_merge import field_transform
from spacr.ops_store import write_table

SIDE = 200
PLATE = "P1"
CHANNELS = "DAPI,GFP"
NEW = ["cell_edge_distance_px", "nucleus_edge_distance_px",
       "nucleus_near_field_edge"]


def _settings(**extra):
    """The run settings the tests share."""
    return ops_engine.ops_defaults({
        "ops_align_model": "similarity", "ops_ph_image_format": "npz",
        "ops_ph_channels": CHANNELS, "ops_ph_texture": False,
        "ops_flatfield": "none", **extra})


def _cell(y, x, *, radius=12, nucleus=None, nucleus_radius=5, missing_in=()):
    """One planted cell in well coordinates; the nucleus centre defaults to the cell's."""
    return {"y": y, "x": x, "radius": radius,
            "nucleus": nucleus or (y, x), "nucleus_radius": nucleus_radius,
            "missing_in": set(missing_in)}


#: Fields 0 and 1 side by side, overlapping in well x 120 to 200. The
#: sliver sits only in field 0, its cell mask two columns short of the
#: left edge (columns 2 to 26) and its nucleus three (columns 3 to 9).
SLIVER = _cell(150.0, 14.0, nucleus=(150.0, 6.0), nucleus_radius=3)
NORMAL = [_cell(40.0, 135.0), _cell(100.0, 150.0), _cell(160.0, 185.0),
          _cell(60.0, 60.0)]
SEAM = _cell(100.0, 175.0, missing_in={1})


def _run(tmp_path, cells, *, maskpass_distances=True, own=True, **extra):
    """A stored two-field run whose mask pass is :func:`mask_pass` of the planted masks."""
    origins = {0: (0.0, 0.0), 1: (0.0, 120.0)}
    db = str(tmp_path / "measurements.db")
    rows = []
    for site, (oy, ox) in origins.items():
        transform = field_transform(1.0, 0.0, (oy + 100.0, ox + 100.0),
                                    (SIDE, SIDE))
        rows.append({"plate": PLATE, "well": "A1", "site": site,
                     "centre_y": oy + 100.0, "centre_x": ox + 100.0,
                     "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0,
                     "offset_y": float(transform[2][0]),
                     "offset_x": float(transform[2][1]),
                     "field_height": SIDE, "field_width": SIDE,
                     "transform_source": "anchor", "refined": 0})
    write_table(db, "ops_phenotype", pd.DataFrame(rows))
    yy, xx = np.mgrid[:SIDE, :SIDE]
    folder = tmp_path / "A1" / "phenotype_masks"
    folder.mkdir(parents=True, exist_ok=True)
    table, passes = [], []
    for site, (oy, ox) in origins.items():
        nuclei = np.zeros((SIDE, SIDE), np.uint32)
        masks = np.zeros((SIDE, SIDE), np.uint32)
        raw = np.zeros((SIDE, SIDE), np.uint32)
        label = 0
        for k, cell in enumerate(cells):
            body = np.hypot(yy - (cell["y"] - oy), xx - (cell["x"] - ox)) \
                <= cell["radius"]
            core = np.hypot(yy - (cell["nucleus"][0] - oy),
                            xx - (cell["nucleus"][1] - ox)) \
                <= cell["nucleus_radius"]
            if not body.any():
                continue
            raw[core] = k + 1
            if site in cell["missing_in"]:
                continue
            label += 1
            masks[body] = label
            nuclei[core & body] = label
            table.append({"plate": PLATE, "well": "A1", "site": site,
                          "label": label,
                          "centroid_row": float(cell["nucleus"][0] - oy),
                          "centroid_col": float(cell["nucleus"][1] - ox)})
        np.savez_compressed(folder / f"site-{site}.npz", nuclei=nuclei,
                            cells=masks, nuclei_raw=raw)
        passed = mask_pass(nuclei, masks)
        passed.insert(0, "site", site)
        passes.append(passed)
    means = {f"{part}_{ch.lower()}_mean_intensity": np.nan
             for part in ("cell", "nucleus") for ch in CHANNELS.split(",")}
    pd.DataFrame(table).assign(**means).to_parquet(
        ops_engine._ph_cells_path(str(tmp_path), "A1"))
    maskpass = pd.concat(passes, ignore_index=True)
    maskpass.insert(0, "well", "A1")
    maskpass.insert(0, "plate", PLATE)
    if not maskpass_distances:
        maskpass = maskpass.drop(columns=NEW[:2])
    maskpass.to_parquet(ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    report = None
    if own:
        report = ops_engine._ph_cross_field_ownership(
            db, PLATE, "A1", _settings(**extra), str(tmp_path))
    return db, report


def _images(monkeypatch):
    """Field ``s`` reads as a constant ``s + 1`` image in every channel."""
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {
                            s: {"site": str(s)} for s in (0, 1)})

    def read(files, channels, unreadable, secondary=None):
        """A constant field: its site number plus one."""
        return np.full((SIDE, SIDE, len(channels)),
                       float(int(files["site"]) + 1), np.float32)

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)


def _table(tmp_path):
    return pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path), "A1"))


# --- the distances ----------------------------------------------------------

def test_the_distance_is_zero_at_the_edge_and_counts_free_pixels():
    assert int(field_edge_distance(0, 50, 10, 60, 100, 100)) == 0
    assert int(field_edge_distance(2, 50, 10, 60, 100, 100)) == 2
    assert int(field_edge_distance(40, 50, 98, 60, 100, 100)) == 2
    assert int(field_edge_distance(40, 50, 60, 100, 100, 100)) == 0
    assert field_edge_distance(np.array([0, 5]), np.array([9, 9]),
                               np.array([3, 8]), np.array([12, 12]),
                               20, 20).tolist() == [0, 5]


def test_mask_pass_writes_both_distances_and_the_flags_follow_them():
    cells = np.zeros((40, 50), np.uint32)
    nuclei = np.zeros_like(cells)
    cells[0:6, 10:16] = 1
    nuclei[1:4, 11:14] = 1
    cells[2:8, 20:26] = 2
    nuclei[3:6, 21:24] = 2
    cells[20:30, 38:48] = 3
    nuclei[35:38, 2:5] = 4
    table = mask_pass(nuclei, cells).set_index("label")
    assert table.loc[1, "cell_edge_distance_px"] == 0
    assert table.loc[1, "nucleus_edge_distance_px"] == 1
    assert table.loc[2, "cell_edge_distance_px"] == 2
    assert table.loc[2, "nucleus_edge_distance_px"] == 3
    assert table.loc[3, "cell_edge_distance_px"] == 2
    assert pd.isna(table.loc[3, "nucleus_edge_distance_px"])
    assert table.loc[4, "cell_edge_distance_px"] == 2
    assert table.loc[4, "nucleus_edge_distance_px"] == 2
    assert table["touches_field_edge"].tolist() == [True, False, False, False]
    assert not table["nucleus_touches_field_edge"].any()
    assert str(table["cell_edge_distance_px"].dtype) == "int32"
    assert str(table["nucleus_edge_distance_px"].dtype) == "Int32"


def test_the_ownership_table_carries_the_distances_in_their_declared_types(
        tmp_path):
    _run(tmp_path, NORMAL + [SLIVER])
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    schema = pq.read_schema(path)
    assert str(schema.field("cell_edge_distance_px").type) == "int32"
    assert str(schema.field("nucleus_edge_distance_px").type) == "int32"
    assert str(schema.field("nucleus_near_field_edge").type) == "bool"
    table = _table(tmp_path)
    sliver = table[(table["site"] == 0) & (table["n_copies"] == 1)
                   & (table["cell_edge_distance_px"] == 2)]
    assert len(sliver) == 1
    assert int(sliver["nucleus_edge_distance_px"].iloc[0]) == 3


# --- the margin -------------------------------------------------------------

def test_margin_zero_writes_the_columns_it_wrote_before(tmp_path):
    """At the default the old columns are exactly those of a mask pass without distances."""
    _run(tmp_path / "now", NORMAL + [SLIVER])
    _run(tmp_path / "zero", NORMAL + [SLIVER],
         ops_cross_field_whole_margin_px=0)
    _run(tmp_path / "before", NORMAL + [SLIVER], maskpass_distances=False)
    now, zero, before = (_table(tmp_path / n) for n in ("now", "zero",
                                                         "before"))
    pd.testing.assert_frame_equal(now, zero, check_exact=True)
    assert not set(NEW) & set(before)
    pd.testing.assert_frame_equal(now.drop(columns=NEW), before,
                                  check_exact=True)
    edges = [pd.read_parquet(ops_engine._ph_cross_field_edges_path(
        str(tmp_path / n), "A1")) for n in ("now", "before")]
    pd.testing.assert_frame_equal(*edges, check_exact=True)


def test_margin_three_demotes_the_sliver(tmp_path):
    _run(tmp_path / "zero", NORMAL + [SLIVER])
    _run(tmp_path / "three", NORMAL + [SLIVER],
         ops_cross_field_whole_margin_px=3)
    zero, three = _table(tmp_path / "zero"), _table(tmp_path / "three")
    pick = lambda t: t[(t["cell_edge_distance_px"] == 2)  # noqa: E731
                       & (t["n_copies"] == 1)].iloc[0]
    assert bool(pick(zero)["is_owner"]) and pick(zero)["owner_status"] == "owned"
    assert not bool(pick(three)["is_owner"])
    assert pick(three)["owner_status"] == "cut_single"
    rest = lambda t: t[(t["cell_edge_distance_px"] != 2)  # noqa: E731
                       | (t["n_copies"] != 1)].drop(
        columns=["component"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(rest(zero), rest(three), check_exact=True,
                                  check_dtype=False)


def test_the_margin_is_checked_and_needs_the_distances(tmp_path):
    with pytest.raises(ValueError, match="ops_cross_field_whole_margin_px"):
        ops_engine._ph_cross_field_options({"ops_cross_field_whole_margin_px": -1})
    with pytest.raises(ValueError, match="ops_cross_field_whole_margin_px"):
        ops_engine._ph_cross_field_options({"ops_cross_field_whole_margin_px": 1.5})
    assert ops_engine._ph_cross_field_options({})["whole_margin_px"] == 0
    with pytest.raises(ValueError, match="rerun the ph_masks phase"):
        _run(tmp_path, NORMAL, maskpass_distances=False,
             ops_cross_field_whole_margin_px=2)


def test_the_setting_is_registered_as_alpha_in_cell_ownership():
    from spacr import settings as S
    from spacr.ops_settings import OPS_CATEGORIES, OPS_DEFAULTS, OPS_TOOLTIPS

    assert OPS_DEFAULTS["ops_cross_field_whole_margin_px"] == 0
    assert "ops_cross_field_whole_margin_px" in OPS_CATEGORIES["Cell ownership"]
    assert OPS_TOOLTIPS["ops_cross_field_whole_margin_px"].endswith("Alpha.")
    assert S.ALPHA_FEATURES[1209]["settings"] == (
        "ops_cross_field_whole_margin_px",)


# --- the near-edge flag -----------------------------------------------------

def test_an_owner_near_the_edge_is_flagged_and_keeps_its_ownership(tmp_path):
    _run(tmp_path, NORMAL + [SLIVER])
    table = _table(tmp_path)
    owners = table[table["is_owner"].astype(bool)]
    assert not owners["nucleus_touches_field_edge"].any()
    flagged = owners[owners["nucleus_near_field_edge"]]
    assert flagged["nucleus_edge_distance_px"].tolist() == [3]
    assert (owners.loc[~owners["nucleus_near_field_edge"],
                       "nucleus_edge_distance_px"] > 3).all()
    assert ops_engine._PH_NUCLEUS_NEAR_EDGE_PX == 3


# --- rescued cells ----------------------------------------------------------

def test_a_rescued_cell_gets_computed_distances(tmp_path, monkeypatch):
    _images(monkeypatch)
    _db, report = _run(tmp_path, NORMAL + [SEAM])
    assert report["rescued"] == 1
    table = _table(tmp_path)
    rescued = table[table["owner_status"].eq("rescued")
                    & table["rescue_source_field"].notna()
                    & (table["site"] == table["owner_field"])
                    & (table["label"] == table["owner_label"])]
    assert len(rescued) == 1
    row = rescued.iloc[0]
    assert int(row["cell_edge_distance_px"]) == 43
    assert int(row["nucleus_edge_distance_px"]) == 50
    assert not row["touches_field_edge"] and not row["nucleus_near_field_edge"]
    maskpass = pd.read_parquet(ops_engine._ph_maskpass_path(str(tmp_path), "A1"))
    moved = maskpass[maskpass["rescue_source_field"].notna()]
    assert moved["cell_edge_distance_px"].tolist() == [43]
    assert moved["nucleus_edge_distance_px"].tolist() == [50]


def test_a_rescued_mask_at_the_edge_touches_it():
    mask = np.zeros((10, 10), bool)
    mask[0:4, 3:6] = True
    assert ops_engine._ph_mask_edge_distance(mask, (5, 15, 190, 200),
                                             (200, 200)) == 4
    assert ops_engine._ph_mask_edge_distance(mask, (0, 10, 50, 60),
                                             (200, 200)) == 0
    assert ops_engine._ph_mask_edge_distance(np.zeros((3, 3), bool),
                                             (0, 3, 0, 3), (9, 9)) is None


# --- the stamp and the stale-table guard ------------------------------------

def test_the_table_records_the_code_and_the_settings(tmp_path):
    _run(tmp_path, NORMAL)
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    stamp = ops_engine._ph_read_cross_field_stamp(path)
    assert stamp["schema_version"] == ops_engine._PH_CROSS_FIELD_SCHEMA
    assert stamp["metric"] == "centroid" and stamp["rule"] == "nearest_centre"
    assert stamp["radius_px"] == 24.0 and stamp["cut_radius_px"] == 36.0
    assert stamp["owner_centroid"] == "nucleus_linked"
    assert stamp["whole_margin_px"] == 0
    from spacr.store import _code_sha
    assert stamp["code_sha"] == _code_sha()
    attrs = json.loads(pq.read_schema(path).metadata[b"PANDAS_ATTRS"])
    assert "refused_edges" in attrs and "ownership_stamp" in attrs


def _stale(tmp_path, drop):
    """A finished run whose ownership table is replaced by an older layout without a stamp."""
    db, _report = _run(tmp_path, NORMAL)
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    old = pd.read_parquet(path).drop(columns=drop)
    old.attrs = {}
    old.to_parquet(path, index=False)
    return db, path


#: The 1137b/1139/1209 columns, which a table from the frozen f914 code
#: may lack; none of them is read unconditionally.
INFORMATIVE = ["nucleus_touches_field_edge", "rescue_source_field",
               "rescue_source_label", "rescue_failed",
               "rescue_clipped_fraction", "rescue_unclipped", "rescue_biased",
               *NEW]


def test_a_table_without_a_column_the_code_reads_is_refused(tmp_path):
    _db, path = _stale(tmp_path, ["well_y", "well_x"])
    for gate in (
            lambda: ops_engine._ph_ownership_with_merge(
                _settings(), ["merge"], str(tmp_path), "A1"),
            lambda: ops_engine._ph_ownership_before_tables(
                str(tmp_path / "measurements.db"), PLATE, ["A1"], _settings(),
                str(tmp_path), ["aggregate"])):
        with pytest.raises(ValueError) as caught:
            gate()
        message = str(caught.value)
        assert "well A1" in message and "well_y, well_x" in message
        assert f"spacr store reown-fields {tmp_path} --well A1" in message
        assert "ph_ownership" in message
    assert "well_y" not in pq.read_schema(path).names


def test_a_table_lacking_only_informative_columns_is_kept_with_a_warning(
        tmp_path, capsys):
    _db, path = _stale(tmp_path, [])
    table = pd.read_parquet(path)
    table.drop(columns=[c for c in INFORMATIVE if c in table]).to_parquet(
        path, index=False)
    before = open(path, "rb").read()
    capsys.readouterr()
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["merge"], str(tmp_path), "A1") is False
    said = capsys.readouterr()
    text = said.out + said.err
    assert "was kept as it is" in text and "nucleus_touches_field_edge" in text
    assert "reown-fields" in text
    assert open(path, "rb").read() == before


def test_naming_ph_ownership_replaces_the_stale_table(tmp_path):
    db, path = _stale(tmp_path, ["well_y", "well_x"])
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["ph_ownership", "merge"], str(tmp_path), "A1") is False
    assert ops_engine._ph_ownership_before_tables(
        db, PLATE, ["A1"], _settings(), str(tmp_path),
        ["ph_ownership", "aggregate"]) == {}
    ops_engine._ph_cross_field_ownership(db, PLATE, "A1", _settings(),
                                         str(tmp_path))
    found = ops_engine._ph_stale_cross_field(path)
    assert found["missing_required"] == [] and not found["older"]
    assert found["missing_optional"] == []
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["merge"], str(tmp_path), "A1") is False


def test_reown_brings_an_informative_stale_table_up_to_date(tmp_path):
    _db, path = _stale(tmp_path, INFORMATIVE)
    assert ops_engine._ph_stale_cross_field(path)["older"]
    ops_engine.reown_cross_field(str(tmp_path), settings=_settings(),
                                 dry_run=False)
    found = ops_engine._ph_stale_cross_field(path)
    assert not found["older"] and found["missing_optional"] == []
    assert set(NEW) <= set(pq.read_schema(path).names)


def test_a_current_table_passes_quietly_and_a_well_without_one_is_owned(
        tmp_path, capsys):
    db, _report = _run(tmp_path, NORMAL)
    path = ops_engine._ph_cross_field_path(str(tmp_path), "A1")
    before = open(path, "rb").read()
    capsys.readouterr()
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["merge"], str(tmp_path), "A1") is False
    assert ops_engine._ph_ownership_before_tables(
        db, PLATE, ["A1"], _settings(), str(tmp_path), ["aggregate"]) == {}
    said = capsys.readouterr()
    assert "kept as it is" not in said.out + said.err
    assert open(path, "rb").read() == before
    found = ops_engine._ph_stale_cross_field(path, ops_engine._ph_cross_field_options(
        _settings()))
    assert found == {"missing_required": [], "missing_optional": [],
                     "schema_version": ops_engine._PH_CROSS_FIELD_SCHEMA, "older": False,
                     "settings_differ": {}}
    import os
    os.remove(path)
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["merge"], str(tmp_path), "A1") is True


def _owners(tmp_path):
    """The ownership table without its file metadata, in a fixed row order."""
    return _table(tmp_path).sort_values(["site", "label"]).reset_index(drop=True)


def test_a_table_made_with_other_settings_is_made_again(tmp_path, capsys):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _run(fresh, NORMAL)
    stale = tmp_path / "stale"
    stale.mkdir()
    db, _report = _run(stale, NORMAL, ops_cross_field_radius_px=20.0)
    capsys.readouterr()
    assert ops_engine._ph_ownership_with_merge(
        _settings(), ["merge"], str(stale), "A1") is True
    said = capsys.readouterr()
    assert "other settings (radius_px)" in said.out + said.err
    assert set(ops_engine._ph_ownership_before_tables(
        db, PLATE, ["A1"], _settings(), str(stale), ["aggregate"])) == {"A1"}
    pd.testing.assert_frame_equal(_owners(stale), _owners(fresh))
    assert ops_engine._ph_ownership_before_tables(
        db, PLATE, ["A1"], _settings(), str(stale), ["aggregate"]) == {}


def test_a_table_that_lacks_measured_copies_is_made_again(tmp_path):
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    _run(fresh, NORMAL)
    late = tmp_path / "late"
    late.mkdir()
    db, _report = _run(late, NORMAL)
    path = ops_engine._ph_cross_field_path(str(late), "A1")
    table = pd.read_parquet(path)
    attrs = dict(table.attrs)
    table = table[table["site"] != 1].reset_index(drop=True)
    table.attrs = attrs
    table.to_parquet(path, index=False)
    lacking = int((_owners(fresh)["site"] == 1).sum())
    found = ops_engine._ph_check_cross_field_table(str(late), "A1", _settings())
    assert found["unlisted_copies"] == lacking > 0 and found["rebuild"]
    assert set(ops_engine._ph_ownership_before_tables(
        db, PLATE, ["A1"], _settings(), str(late), ["aggregate"])) == {"A1"}
    pd.testing.assert_frame_equal(_owners(late), _owners(fresh))


def test_a_linked_copy_the_table_does_not_list_breaks_linked_in_measured():
    owners = pd.DataFrame({"well": "A1", "site": [0, 0], "label": [1, 2],
                           "component": [0, 1], "area": 10.0,
                           "is_owner": [True, True], "owner_field": [0, 0],
                           "owner_label": [1, 2]})
    links = pd.DataFrame({"well": "A1", "site": [0, 0, 1], "label": [1, 2, 7],
                          "object_id": [10, 20, 70]})
    sites = np.array([0, 0, 1])
    labels = np.array([1, 2, 7])
    owned = np.array([True, True, False])
    missing = ops_engine._ph_linked_unmeasured("A1", links, owners, sites,
                                               labels, owned)
    assert missing[["site", "label", "object_id"]].values.tolist() == [[1, 7, 70]]
    unmeasured = links.assign(label=[1, 2, 9])
    assert not len(ops_engine._ph_linked_unmeasured(
        "A1", unmeasured, owners, sites, labels, owned))
