"""Item 1100: ph_flatfield touches only the wells it was asked to run.

Two lanes run different wells of one plate at once; the flat-field phase of one
must not rewrite the ``ops_report.json`` of the other's well.
"""
from __future__ import annotations

import json
import multiprocessing
import os

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from spacr.ops_store import write_table

PLATE = "P1"
SIZE = 48
SETTINGS = {"ops_ph_channels": "DAPI,AF750", "ops_flatfield": "none", "n_workers": 1,
            "ops_flatfield_fields": 4, "ops_gpu": False}


def _prepare(root):
    import pandas as pd

    tiles = root / "pheno"
    tiles.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    rows = []
    for well in ("A1", "A2"):
        for site in (0, 1):
            for channel in ("DAPI", "AF750"):
                image = (200 + rng.integers(0, 50, (SIZE, SIZE))).astype(np.uint16)
                tifffile.imwrite(tiles / f"20X_DAPI-AF750_{well}_{channel}_Site-{site}.tif", image)
            rows.append({"plate": PLATE, "well": well, "site": site,
                         "centre_y": 1000.0 + 100 * site, "centre_x": 1000.0,
                         "sbs_site": 0, "is_anchor": int(site == 0)})
        (root / well).mkdir(exist_ok=True)
        (root / well / "ops_report.json").write_text(
            json.dumps({"phenotype": {"expected_scale": 0.25}, "well": well}))
    frame = ops_engine._ph_transform_columns(pd.DataFrame(rows), 0.25, 0.0, (SIZE, SIZE))
    write_table(str(root / "measurements.db"), "ops_phenotype", frame)
    return tiles


def _run(root, tiles, well):
    ops_engine.run_ops({**SETTINGS, "dst_root": str(root), "plate": PLATE,
                        "phenotype_source": str(tiles)},
                       wells=[well], phases=["ph_flatfield"])


def _report(root, well):
    return root / well / "ops_report.json"


def test_one_well_leaves_the_other_report_untouched(tmp_path):
    tiles = _prepare(tmp_path)
    before = _report(tmp_path, "A2").read_bytes()
    _run(tmp_path, tiles, "A1")
    assert _report(tmp_path, "A2").read_bytes() == before
    assert "ph_flatfield" in json.loads(_report(tmp_path, "A1").read_text())


def _worker(root, tiles, well):
    _run(__import__("pathlib").Path(root), tiles, well)


def test_two_processes_on_two_wells_lose_nothing(tmp_path):
    tiles = _prepare(tmp_path)
    context = multiprocessing.get_context("spawn")
    procs = [context.Process(target=_worker, args=(str(tmp_path), tiles, w))
             for w in ("A1", "A2")]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
        assert p.exitcode == 0
    for well in ("A1", "A2"):
        report = json.loads(_report(tmp_path, well).read_text())
        assert report["well"] == well
        assert "ph_flatfield" in report


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
