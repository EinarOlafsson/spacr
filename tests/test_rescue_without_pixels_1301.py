"""Item 1301: a rescued cell that other rescued cells cover completely has no pixel of its own.

``_ph_rescue_nearest`` places the rescued cells of a field one after the other
and gives each the pixels still free. A cell without a pixel has no centre, so
it hands none to :func:`spacr.ops_engine._ph_rescue_context`. It gets no row in
the measured table, ``rescue_failed`` is ``'not_measured'``, and the cell stays
with its owner in the other field.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine

FAMILIES = ["neighbours", "outside"]
ORIGINS = {0: (0.0, 0.0), 1: (0.0, 120.0), 2: (60.0, 120.0)}
#: Both lie nearest to field 1, which holds neither. Field 0 alone holds the
#: large cell, field 2 alone the small one inside its outline.
LARGE = seam._cell(110.0, 161.0, missing_in={1, 2}, radius=36)
SMALL = seam._cell(110.0, 190.0, missing_in={0, 1}, nucleus=1, radius=3)
#: One cell of field 1, and one only field 0 covers.
AROUND = [seam.NORMAL[0], seam._cell(40.0, 80.0)]


def _well(folder, monkeypatch, cells, families=FAMILIES):
    """The ownership table, the rescued cells of field 1 and the report of a planted well."""
    settings = seam._settings
    folder.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(seam, "_settings", lambda **extra: settings(
            ops_ph_profile_features=families, ops_ph_measure_workers=1, **extra))
        _db, report = seam._run(folder, cells, raw=False, origins=ORIGINS, monkeypatch=patch)
    part = folder / "A1" / "phenotype_rescue" / "site-1.parquet"
    return (pd.read_parquet(ops_engine._ph_cross_field_path(str(folder), "A1")),
            pd.read_parquet(part) if part.is_file() else None, report)


def _covered(owners):
    """The rows of the one physical cell without a pixel of its own."""
    rows = owners[owners["rescue_clipped_fraction"].eq(1.0)]
    assert rows["component"].nunique() == 1
    assert set(rows["rescue_failed"]) == {"not_measured"}
    assert rows.loc[rows["is_owner"], "site"].tolist() == [2]
    assert owners.groupby("component")["is_owner"].sum().eq(1).all()
    return rows


@pytest.mark.parametrize("families", [FAMILIES, ["edge_intensity"]])
def test_a_covered_rescue_is_not_measured_and_keeps_its_owner(tmp_path, monkeypatch, families):
    owners, rescued, report = _well(tmp_path / "run", monkeypatch, AROUND + [LARGE, SMALL], families)
    _covered(owners)
    assert report["cells_rescued"] == len(rescued) == 1


def test_the_cell_that_covers_it_keeps_its_values(tmp_path, monkeypatch):
    _owners, rescued, _report = _well(tmp_path / "with", monkeypatch, AROUND + [LARGE, SMALL])
    _owners, alone, _report = _well(tmp_path / "without", monkeypatch, AROUND + [LARGE])
    pd.testing.assert_frame_equal(rescued, alone)
    distance = [c for c in rescued if c.endswith("nearest_neighbor_distance")]
    assert distance and np.isfinite(rescued[distance].to_numpy(float)).all()


def test_a_field_whose_only_rescue_has_no_pixel(tmp_path, monkeypatch):
    """No centre is left: nothing surrounds the field's rescues, and it rescues nothing.

    A first rescue always keeps a pixel, so the mask and the centre are emptied here.
    """
    from spacr import ops_field_store

    context, write, seen = ops_engine._ph_rescue_context, ops_field_store.write_label_field, []

    def without_centre(cells, target, components, centres, transforms, paths):
        """The context of the same cell without a centre."""
        assert len(components) == len(centres) == 1
        seen.append(context(cells, target, components, np.empty((0, 2)), transforms, paths))
        return seen[-1]

    monkeypatch.setattr(ops_engine, "_ph_rescue_context", without_centre)
    monkeypatch.setattr(ops_field_store, "write_label_field", lambda writer, well, site, masks: write(
        writer, well, site, {name: np.zeros_like(mask) for name, mask in masks.items()}))
    owners, rescued, report = _well(tmp_path / "run", monkeypatch, AROUND + [SMALL])
    assert [c["others"] for c in seen] == [[]]
    assert report["cells_rescued"] == 0 and (rescued is None or rescued.empty)
    lost = owners[owners["rescue_failed"].notna()]
    assert set(lost["rescue_failed"]) == {"not_measured"}
    assert lost.loc[lost["is_owner"], "site"].tolist() == [2]
