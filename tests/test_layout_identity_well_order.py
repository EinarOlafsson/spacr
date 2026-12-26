"""Identity risk 2: the per-well globs read wells in the same order in v1 and v2.

v1 keeps the per-well folders at the run root, v2 under measurements/wells/.
Both are read through one glob (project_layout.wells_dir) and sorted, so a
reader that walks the wells sees A1, A10, A2, B1 in the same order whichever
layout holds them, and no non-well entry of the v1 root changes it.
"""
import json
import os

import pytest

from spacr import ops_engine
from spacr import project_layout as pl

WELLS = ("B1", "A2", "A10", "A1")


def _project(root, layout):
    root.mkdir()
    if layout == pl.V2:
        pl.start(str(root), {pl.LAYOUT_SETTING: pl.V2})
    for i, well in enumerate(WELLS):
        folder = pl.well_dir(str(root), well)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "ops_report.json"), "w", encoding="utf-8") as handle:
            json.dump({"provenance": {"software": {"cellpose": f"4.{i}"}}}, handle)
    return str(root)


def _order(project):
    found = ops_engine._recorded_cellpose_versions(project)
    return [(os.path.basename(os.path.dirname(p)), v) for p, v in found.items()]


def test_well_globs_read_the_same_wells_in_the_same_order(tmp_path):
    v1 = _project(tmp_path / "v1", pl.V1)
    v2 = _project(tmp_path / "v2", pl.V2)
    assert pl.Layout.of(v1).version == pl.V1 and pl.Layout.of(v2).version == pl.V2
    assert pl.wells_dir(v2) == os.path.join(v2, "measurements", "wells")
    first, second = _order(v1), _order(v2)
    assert first == second
    assert [w for w, _ in first] == sorted(WELLS)


@pytest.mark.usefixtures("project_moves_on")
def test_a_reorganized_run_reads_its_wells_in_the_old_order(tmp_path):
    v1 = _project(tmp_path / "old", pl.V1)
    (tmp_path / "old" / "fov.ome.zarr").mkdir()
    before = _order(v1)
    pl.reorganize(v1, dry_run=False)
    assert pl.Layout.of(v1).version == pl.V2
    assert _order(v1) == before
