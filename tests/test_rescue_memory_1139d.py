"""Item 1139d: the seam rescue's memory follows the field, not the well.

On Home plate A A1 (about 1.6 M copies) ``reown-fields --dry-run`` with the
stage B/C rescue was killed at 12 and 32 GB, where stage A needed under
6 GB. The cause: every planned rescue kept two FIELD-SIZED bool masks (the
cell and its nucleus, 2 x 8.8 MB on a 2960 px field, x 2,155 nearest-missed
cells = about 38 GB), and every field the rescue touched stayed in memory
with all its label images. The rescue now reads label windows around one
cell at a time, keeps at most two whole NPZ fields, and plans with
bounding-box masks.

REGRESSION: on a synthetic 15-field well (800 px fields, hundreds of
nearest-missed cells) the traced peak of the dry run was 757 MB before the
fix; it must stay under 200 MB, with every lost cell still rescued.
"""
from __future__ import annotations

import tracemalloc

import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.seam_well_1139d import build


def test_the_rescue_dry_run_memory_is_bounded_by_the_field(tmp_path):
    settings, report, lost = build(tmp_path, rows=3, cols=5)
    assert lost > 300
    assert report["nearest_missed_before"] == lost
    tracemalloc.start()
    try:
        result = ops_engine.reown_cross_field(str(tmp_path), dry_run=True,
                                              settings=settings)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    well = result["wells"][0]
    assert (well["nearest_missed_before"], well["rescued"],
            well["still_missed"]) == (lost, lost, 0)
    assert peak < 200e6, f"dry-run peak {peak / 1e6:.0f} MB"


def test_a_dry_run_reads_no_image(tmp_path, monkeypatch):
    settings, _report, _lost = build(tmp_path, rows=2, cols=2)

    def refuse(*args, **kwargs):
        """A dry run must not read pixels."""
        raise AssertionError("a dry run read an image")

    for name in ("_ph_read_field", "_ph_stored_field", "_ph_rescue_files",
                 "_ph_measure_table"):
        monkeypatch.setattr(ops_engine, name, refuse)
    result = ops_engine.reown_cross_field(str(tmp_path), dry_run=True,
                                          settings=settings)
    assert result["wells"][0]["rescued"] > 0


def test_label_windows_hold_at_most_two_npz_fields(tmp_path):
    build(tmp_path, rows=2, cols=3)
    paths = ops_engine._ph_mask_paths(str(tmp_path), "P1", "A1", {
        "ops_ph_image_format": "npz"})
    reader = ops_engine._PhLabelWindows(paths)
    for site in sorted(paths):
        full = ops_engine._ph_read_labels(paths[site], ("cells",))["cells"]
        part = reader.window(site, "cells", (10, 90, 20, 70))
        assert (part == full[10:90, 20:70]).all()
        assert len(reader.held) <= 2
