"""Item 1239: a revote, a report merge, a two-part cell table and the digest check refuse or say what they lose.

F7: a revote refuses a well report it cannot read, so it does not decode cycle 1
only over the earlier report. F10: a report merge keeps an unreadable report as a
copy before it writes this run's entries. F8: the float guard of a well's cell
parts pools the SD over both parts, as one part holding every row gives. F12: the
fields measured without a registration digest are named.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from spacr import ops_engine, store


def _cache(tmp_path, well="A1"):
    folder = tmp_path / well / "decode_cache"
    folder.mkdir(parents=True)
    np.savez(folder / "site0001.npz", x=np.zeros(1))
    return tmp_path


def test_a_revote_refuses_an_unreadable_well_report(tmp_path):
    run = _cache(tmp_path)
    report = os.path.join(ops_engine._well_dir(str(run), "A1"), "ops_report.json")
    with open(report, "w", encoding="utf-8") as handle:
        handle.write('{"cycles": [1, 2, 3], "reference_cycle": 2, "decode": {"cel')
    with pytest.raises(ValueError, match="well A1.*cannot be read"):
        ops_engine._revote_cache_index(str(run), ["A1"])
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"cycles": [1, 2, 3], "reference_cycle": 2}, handle)
    assert sorted(ops_engine._revote_cache_index(str(run), ["A1"])["A1"]) == [1, 2, 3]


def test_a_revote_of_a_well_without_a_report_starts_at_cycle_one(tmp_path):
    run = _cache(tmp_path)
    assert sorted(ops_engine._revote_cache_index(str(run), ["A1"])["A1"]) == [1]


@pytest.mark.parametrize("writer", ["plate", "well"])
def test_an_unreadable_report_is_kept_as_a_copy_before_the_merge(tmp_path, capsys, writer):
    path = str(tmp_path / "ops_ph_crops_P1.json")
    torn = b'{"wells": {"A1": {"crops": 10}, "A2": {"cro'
    with open(path, "wb") as handle:
        handle.write(torn)
    if writer == "plate":
        ops_engine._write_plate_report(path, {"wells": {"A3": {"crops": 5}}})
    else:
        ops_engine._write_well_report(path, {"wells": {"A3": {"crops": 5}}}, merge=True)
    copies = [n for n in os.listdir(tmp_path) if ".unreadable-" in n]
    assert len(copies) == 1
    assert open(tmp_path / copies[0], "rb").read() == torn
    assert json.load(open(path, encoding="utf-8"))["wells"]["A3"] == {"crops": 5}
    said = capsys.readouterr()
    assert copies[0] in said.out + said.err


def test_the_pooled_spread_is_the_spread_of_both_parts_together():
    rng = np.random.default_rng(0)
    main = rng.normal(100.0, 10.0, 10)
    rescued = rng.normal(100.0, 0.01, 5000)
    first, second = store._float_evidence(main), store._float_evidence(rescued)
    both = store._float_evidence(np.concatenate([main, rescued]))
    pooled = store._pooled_spread(first, second)
    assert pooled["sd"] == pytest.approx(both["sd"], rel=1e-9)
    assert pooled["n"] == both["n"] and pooled["mean"] == pytest.approx(both["mean"])
    assert store._pooled_spread({"sd": 3.0}, {"sd": 2.0}) == {"sd": 2.0}


def test_a_two_part_cell_table_narrows_as_one_part_with_every_row(monkeypatch):
    rng = np.random.default_rng(0)
    values = {"main": rng.normal(100.0, 10.0, 10), "rescued": rng.normal(100.0, 0.01, 5000)}

    def ranges(path, **_):
        """A float column's range and value evidence, from the planted values."""
        v = values[path]
        return {"cell_area": (float(v.min()), float(v.max()), store._float_evidence(v))}

    monkeypatch.setattr(store, "_file_ranges", ranges)
    low, high, evidence = ops_engine._ph_cell_ranges(["main", "rescued"])["cell_area"]
    together = np.concatenate([values["main"], values["rescued"]])
    one = store._float_evidence(together)
    assert evidence["sd"] == pytest.approx(one["sd"], rel=1e-9)
    assert (store._float_fits("float16", low, high, evidence)
            == store._float_fits("float16", together.min(), together.max(), one)
            == "rounding error over 1 % of SD")


def test_fields_measured_without_a_registration_digest_are_named(tmp_path, capsys):
    ops_engine._ph_digest_check(str(tmp_path), "A1", {3: {}, 7: {}})
    said = capsys.readouterr()
    text = said.out + said.err
    assert "well A1: 2 fields have no registration digest" in text and "3, 7" in text


def test_float_or_nullable_site_and_label_still_get_their_object_key(caplog):
    import pandas as pd

    from spacr import ops_store

    plain = pd.DataFrame({"site": np.array([1, 2], np.int64), "label": np.array([5, 9], np.int64)})
    expected = ops_store._object_keys(plain, "ops_merge", "A1")["object_key"].to_numpy()
    floats = plain.astype({"site": "float64", "label": "Int64"})
    np.testing.assert_array_equal(
        ops_store._object_keys(floats, "ops_merge", "A1")["object_key"].to_numpy(), expected)
    gap = plain.astype({"site": "float64"})
    gap.loc[1, "site"] = np.nan
    with caplog.at_level("WARNING", logger="spacr.ops_store"):
        assert "object_key" not in ops_store._object_keys(gap, "ops_merge", "A1")
    assert "ops_merge, well A1: object_key is not written" in caplog.text
