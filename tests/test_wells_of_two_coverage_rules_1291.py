"""Item 1291: wells with and without empty values at the rim of a shifted channel are not pooled."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine, ops_tvn, store_inf_repair as sir
from spacr.measurement_schema import MixedFeatureDefinitionsError
from spacr.project_layout import Layout
from tests import test_recompute_families_1255 as plate
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_recompute_families_1255 import first_definitions, ops  # noqa: F401  (fixtures)

SPACR_TEST_LAYOUT = "v1"  # the shared OPS fixtures read the v1 folders
FEATURES = ["cell_dapi_mean_intensity", "cell_af750_mean_intensity"]


@pytest.fixture(autouse=True)
def measured_before_the_rule(monkeypatch):
    """The finished project of these tests was measured without the rule."""
    monkeypatch.setitem(plate.shifted.EXTRA, "ops_ph_min_channel_coverage", None)
    monkeypatch.setitem(plate.shifted.EXTRA, "ops_ph_shifted_pixels", "resampled")


def _record(run, well, **options):
    """The record of the options a well was measured with."""
    folder = Layout.of(str(run)).phenotype_cells(well)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "part_options.json"), "w", encoding="utf-8") as handle:
        json.dump({"flatfield": None, "secondary": None, **options}, handle)


def test_two_rules_are_refused_and_the_wells_named(tmp_path):
    moved = {"channels": ["AF750"], "method": "phase_correlation"}
    wells = {w: (str(tmp_path), w) for w in ("A1", "A2", "A3", "A4")}
    _record(tmp_path, "A1", secondary=moved)
    _record(tmp_path, "A3")
    ops_engine._ph_require_one_coverage_rule(wells, FEATURES)
    _record(tmp_path, "A2", secondary=moved, min_channel_coverage=1.0)
    with pytest.raises(MixedFeatureDefinitionsError, match="A1: None; A2: 1.0.*empty-uncovered") as error:
        ops_engine._ph_require_one_coverage_rule(wells, FEATURES)
    assert "A3" not in str(error.value) and "A4" not in str(error.value)
    ops_engine._ph_require_one_coverage_rule(wells, FEATURES[:1])
    _record(tmp_path, "A1", secondary=moved, min_channel_coverage=1.0)
    ops_engine._ph_require_one_coverage_rule(wells, FEATURES)


@pytest.mark.parametrize("path, run", [
    ("run/ops_phenotype_cells_A1.parquet", "run"),
    ("run/measurements/run/ops_phenotype_cells_A1.parquet", "run"),
    ("run/measurements/tables/cell/plate=P1/well=A1/part-0.parquet", "run")])
def test_the_run_folder_of_a_table(tmp_path, path, run):
    assert ops_tvn._run_of_table(str(tmp_path / path)) == str(tmp_path / run)


def test_the_correction_records_the_rule_of_the_well(ops):  # noqa: F811
    path = sir._part_options(ops, "A1")
    with open(path, encoding="utf-8") as handle:
        before = json.load(handle)
    assert ops_engine._ph_coverage_rule(ops, "A1")[0] is None
    sir._empty_uncovered(ops, 1.0, apply=True, say=plate._quiet)
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == {**before, "min_channel_coverage": 1.0}
    assert ops_engine._ph_coverage_rule(ops, "A1")[0] == 1.0
    cells = ops_engine._ph_cells_path(ops, "A1")
    other = os.path.join(os.path.dirname(ops), "other")
    _record(other, "A2", secondary=before["secondary"])
    for parts, refused in (({("P", "A1"): [cells]}, False),
                           ({("P", "A1"): [cells], ("Q", "A2"): [cells.replace(ops, other)]}, True)):
        rules = {f"{p} {w}": (ops_tvn._run_of_table(v[0]), w) for (p, w), v in parts.items()}
        if refused:
            with pytest.raises(MixedFeatureDefinitionsError, match="P A1: 1.0; Q A2: None"):
                ops_engine._ph_require_one_coverage_rule(rules, FEATURES)
        else:
            ops_tvn._refuse_mixed_definitions(parts, FEATURES)
    sir.restore_columns(ops, say=plate._quiet)
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle) == before
