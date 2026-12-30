"""Item 1297, finding 6: linked merged copies of one group of cells own nothing."""
from __future__ import annotations

import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

import pandas as pd
from spacr import ops_engine
from tests import test_seam_relink_1139c as relink
from tests import test_seam_rescue_1139b as seam

FIELDS = {**relink.ORIGINS, 2: (60.0, 105.0)}
FIRST, SECOND = (100.0, 163.0), (125.0, 165.0)
BLOB = [(*FIRST, 10), (*SECOND, 10), (112.5, 164.0, 8)]


def _copies(*rows):
    """An owner table of ``(component, site, label, distance, owner site, owner label)``."""
    frame = pd.DataFrame(rows, columns=["component", "site", "label", "centre_distance_px",
                                        "owner_field", "owner_label"])
    frame = frame.astype({"owner_field": float, "owner_label": float})
    return frame.assign(whole=True, owner_status="owned", owner_fallback=False, area=100.0,
                        n_copies=frame.groupby("component")["site"].transform("size"))


def test_two_linked_merged_copies_own_nothing():
    """Cells 0/1 and 0/2; fields 1 and 2 each hold both of them as one cell, linked to each other."""
    cells = _copies((0, 0, 1, 9.0, 0, 1), (1, 0, 2, 9.0, 0, 2), (2, 1, 1, 5.0, 1, 1), (2, 2, 1, 6.0, 1, 1))
    cells, counts = ops_engine._ph_split_merged(cells, [(0, 1, 1), (1, 2, 1)])
    owners = cells[cells["is_owner"]]
    assert owners[["site", "label"]].values.tolist() == [[0, 1], [0, 2]]
    assert set(owners["owner_status"]) == {"split_in_source"}
    merged = cells[cells["site"] > 0]
    assert set(merged["owner_status"]) == {"merged"} and merged["owner_field"].isna().all()
    assert merged["component"].nunique() == 2 and set(merged["n_copies"]) == {1}
    assert counts == {"split_in_source": 2, "merged_excluded": 2, "merged_kept": 0}


def _seam_run(root, monkeypatch, objects, cut):
    """The well of ``objects`` in three fields after its ownership; the copy ``cut`` touches its edge."""
    root.mkdir()
    real, stop = ops_engine._ph_cross_field_ownership, RuntimeError("stored")

    def stored(*_args):
        """The well is stored; its ownership runs below."""
        raise stop

    with monkeypatch.context() as patch:
        patch.setattr(relink, "ORIGINS", FIELDS)
        patch.setattr(ops_engine, "_ph_cross_field_ownership", stored)
        with pytest.raises(RuntimeError, match="stored"):
            relink._run(root, relink.NORMAL + objects)
    path = ops_engine._ph_maskpass_path(str(root), "A1")
    passed = pd.read_parquet(path)
    passed.loc[(passed["site"] == cut[0]) & (passed["label"] == cut[1]), "touches_field_edge"] = True
    passed.to_parquet(path)
    seam._images(monkeypatch, FIELDS)
    report = real(str(root / "measurements.db"), relink.PLATE, "A1",
                  seam._settings(ops_ph_measure_workers=1), str(root))
    return report, pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))


def _ends_owned_once(table):
    """The two cells of field 0 are owned once each, in their nearest field, and nothing else there is."""
    ours = table[(table["site"] == 0) & table["label"].isin((3, 4))].sort_values("label")
    assert ours["owner_status"].tolist() == ["rescued", "rescued"]
    assert ours["owner_field"].astype(int).tolist() == [1, 2]
    owners = table[table["is_owner"].astype(bool)]
    return owners[~owners["component"].isin(ours["component"]) & owners["well_y"].between(60, 150)]


def test_the_plan_of_a_merged_copy_is_withdrawn(tmp_path, monkeypatch):
    """The merged copies are linked, and one of them was to be moved into the field of the other."""
    blob = [relink._obj((site,), BLOB, [(112.5, 164.0, 4)], shift={site: (-40.0, 0.0)}) for site in (1, 2)]
    _report, table = _seam_run(tmp_path / "run", monkeypatch, [
        relink._obj((0,), [(*FIRST, 10)], [(*FIRST, 4)]),
        relink._obj((0,), [(*SECOND, 10)], [(*SECOND, 4)]), *blob], cut=(1, 3))
    assert _ends_owned_once(table).empty
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path / "run"), "A1"))
    moved = rescued[["rescue_source_field", "rescue_source_label"]].astype(int).values.tolist()
    assert sorted(m for m in moved if m[1] > 2) == [[0, 3], [0, 4]]
