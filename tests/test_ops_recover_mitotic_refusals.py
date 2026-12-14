"""Refusals and the frozen-scale record of ops_engine.recover_mitotic (synthetic data only)."""
from __future__ import annotations

import pandas as pd
import pytest

from spacr import ops_engine
from tests.test_recover_mitotic_1211 import damaged  # noqa: F401  (the fixture)


def test_an_unknown_mode_is_refused(damaged):  # noqa: F811
    live, backup, _first, _added = damaged
    with pytest.raises(ops_engine.MitoticRecoveryError, match="mode must be restore or recompute, not 'merge'"):
        ops_engine.recover_mitotic(live, backup, wells=["A1"], mode="merge")


def test_a_well_without_a_nucleus_part_in_the_live_store_is_refused(damaged):  # noqa: F811
    live, backup, _first, _added = damaged
    with pytest.raises(ops_engine.MitoticRecoveryError, match="Z9: the live store holds no nucleus part"):
        ops_engine.recover_mitotic(live, backup, wells=["Z9"])


def test_a_backup_without_a_nucleus_part_is_refused(damaged, tmp_path):  # noqa: F811
    live, _backup, _first, _added = damaged
    empty = tmp_path / "empty_backup"
    empty.mkdir()
    with pytest.raises(ops_engine.MitoticRecoveryError,
                       match=r"A1: the backup holds no nucleus part under .*/tables/nucleus"):
        ops_engine.recover_mitotic(live, str(empty), wells=["A1"])


def test_a_backup_whose_calls_are_all_null_is_refused(damaged):  # noqa: F811
    live, _backup, _first, _added = damaged
    with pytest.raises(ops_engine.MitoticRecoveryError, match="the backup's mitotic is all null too"):
        ops_engine.recover_mitotic(live, live, wells=["A1"])


def test_a_frozen_scale_of_the_same_rule_is_recorded_in_the_report(damaged, tmp_path):  # noqa: F811
    live, backup, _first, _added = damaged
    plain = ops_engine.recover_mitotic(live, backup, wells=["A1"])
    method = plain["wells"]["A1"]["rule"]["method"]
    path = str(tmp_path / "scale.parquet")
    pd.DataFrame({"rule": [method], "group": ["g"], "term": ["median"], "feature": ["f"]}).to_parquet(path)
    report = ops_engine.recover_mitotic(live, backup, wells=["A1"], scale=path)
    frozen = report["wells"]["A1"]["frozen_scale"]
    assert frozen["path"] == path and frozen["rows"] == 1
    assert "frozen_scale" not in plain["wells"]["A1"]
    assert report["wells"]["A1"]["restored"] == plain["wells"]["A1"]["restored"]
