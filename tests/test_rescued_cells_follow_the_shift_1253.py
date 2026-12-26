"""Item 1253: a rescued cell is read with the shift the field's own cells get.

Under ``ops_ph_register_files`` ``'none'`` the second acquisition is moved by
the whole pixels of ``secondary_dy``/``secondary_dx``. The rescue ignored
that rule, so the moved channel of a rescued cell was measured beside it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine

SHIFT = (-8, 5)


def test_the_moved_channel_lies_on_the_rescued_cell(tmp_path, monkeypatch):
    settings = seam._settings
    monkeypatch.setattr(seam, "_settings", lambda **extra: settings(
        ops_ph_secondary_channels="GFP", ops_ph_register_files="none",
        ops_ph_measure_workers=1, **extra))
    write = seam.write_table

    def with_shift(db, name, frame):
        """The placed fields with the stored shift of their second acquisition."""
        if name == "ops_phenotype":
            frame = frame.assign(secondary_dy=float(SHIFT[0]), secondary_dx=float(SHIFT[1]))
        return write(db, name, frame)

    monkeypatch.setattr(seam, "write_table", with_shift)
    monkeypatch.setattr(seam, "_images", lambda patch, origins: None)
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {s: {"site": str(s)} for s in (0, 1)})
    yy, xx = np.mgrid[:seam.SIDE, :seam.SIDE]

    def read(files, channels, unreadable, secondary=None):
        """DAPI bright on the seam cell; GFP the same, acquired SHIFT away and moved back."""
        disk = np.hypot(yy - seam.SEAM["y"], xx - (seam.SEAM["x"] - 120.0 * int(files["site"])))
        plane = np.where(disk <= seam.SEAM["radius"], 500.0, 0.0).astype(np.float32)
        acquired = np.roll(plane, (-SHIFT[0], -SHIFT[1]), (0, 1))
        moves = ops_engine._ph_channel_map(secondary)
        return np.stack([plane, ops_engine._ph_apply_transform(acquired, moves.get("GFP"))], -1)

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)
    _db, report = seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False,
                            monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    row = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert row["cell_dapi_mean_intensity"].tolist() == [500.0]
    assert row["cell_gfp_mean_intensity"].tolist() == [500.0]
