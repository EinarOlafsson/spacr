"""Item 1289: an object outside a shifted channel's image has no value of that channel.

The shift that aligns a phenotype channel leaves a rim without an image. It was
measured as 0: on Funk plates 10,319 of 16 million cells had more than half of
their pixels there in A594 or AF750.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine, store, store_inf_repair as sir
from spacr.cli_store import main as store_main
from tests import test_recompute_families_1255 as plate
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_recompute_families_1255 import first_definitions, ops  # noqa: F401  (fixtures)

SPACR_TEST_LAYOUT = "v1"  # the shared OPS fixtures read the v1 folders


def _spec(dx=10):
    """AF750 moved right by ``dx`` pixels."""
    return {"channels": ["AF750"], "dy": 0, "dx": dx}


def _field():
    """Three cells of 8 columns: outside, half inside and inside the image of AF750."""
    cells, nuclei = np.zeros((20, 40), np.int32), np.zeros((20, 40), np.int32)
    for label, left in ((1, 0), (2, 6), (3, 24)):
        cells[4:12, left:left + 8] = label
        nuclei[6:10, left:left + 3] = label
    return nuclei, cells


def test_the_rule_is_asked_for_each_object():
    nuclei, cells = _field()
    covered = ops_engine._ph_channel_coverage(_spec(), ["DAPI", "AF750"], cells.shape)
    assert list(covered) == ["AF750"]
    short = ops_engine._ph_uncovered(nuclei, cells, [], covered, 0.4)
    assert {k[0]: v.tolist() for k, v in short.items() if k[2] == "object"} == {
        "cell": [1], "nucleus": [1, 2], "cytoplasm": [1]}
    whole = ops_engine._ph_uncovered(nuclei, cells, [], covered, 1)
    assert whole["cell", "AF750", "object"].tolist() == [1, 2]
    assert ops_engine._ph_channel_coverage(_spec(0), ["DAPI", "AF750"], cells.shape) == {}


@pytest.mark.parametrize("gap, empty", [(4, True), (5, False)])
def test_a_ring_that_reaches_the_rim_is_empty_and_the_object_is_not(gap, empty):
    from spacr.measure import _outside_ring_selections

    cells = np.zeros((20, 40), np.int32)
    cells[4:12, 10 + gap:20 + gap] = 1
    nuclei = np.where(np.arange(40) < 24, cells, 0).astype(np.int32)
    covered = ops_engine._ph_channel_coverage(_spec(), ["DAPI", "AF750"], cells.shape)
    _exclude, ((_label, window, ring),) = _outside_ring_selections(cells, "cell")
    assert bool((~covered["AF750"][window])[ring].any()) is empty, "the ring that is measured"
    table = pd.DataFrame({"label": [1], "cell_af750_mean_intensity": [3.0],
                          "cell_af750_outside_mean": [2.0], "cell_dapi_outside_mean": [1.0]})
    out = ops_engine._ph_empty_uncovered(table, nuclei, cells, [], covered, 1)
    assert out.isna().iloc[0].tolist() == [False, False, empty, False]


def test_only_the_columns_of_the_channel_are_emptied():
    nuclei, cells = _field()
    covered = ops_engine._ph_channel_coverage(_spec(), ["DAPI", "AF750"], cells.shape)
    table = pd.DataFrame({
        "label": [1, 2, 3], "cell_area": [64, 64, 64], "cell_dapi_mean_intensity": [5.0, 6.0, 7.0],
        "cell_af750_mean_intensity": [0.0, 3.0, 6.0], "cell_dapi_af750_correlation": [0.0, 0.5, 0.9],
        "nucleus_af750_puncta_count": [0, 0, 4], "cell_af7501_mean_intensity": [1.0, 1.0, 1.0]})
    out = ops_engine._ph_empty_uncovered(table, nuclei, cells, [], covered, 0.4)
    gone = {c: out["label"][out[c].isna()].tolist() for c in table if out[c].isna().any()}
    assert gone == {"cell_af750_mean_intensity": [1], "cell_dapi_af750_correlation": [1],
                    "nucleus_af750_puncta_count": [1, 2]}
    assert out["nucleus_af750_puncta_count"].dropna().tolist() == [4]
    assert list(out.columns) == list(table.columns)
    pd.testing.assert_frame_equal(out[["label", "cell_area", "cell_dapi_mean_intensity"]],
                                  table[["label", "cell_area", "cell_dapi_mean_intensity"]])


@pytest.mark.parametrize("value, option", [(None, {}), (0, {}), ("", {}), (1, {"min_channel_coverage": 1.0}),
                                           (0.5, {"min_channel_coverage": 0.5})])
def test_the_setting_asks_for_full_cover_and_is_recorded_when_set(value, option):
    from spacr import settings
    from spacr.ops_settings import ops_defaults

    assert ops_defaults({})["ops_ph_min_channel_coverage"] == 1
    assert settings.DEFAULT_CHANGES[1289] == {"ops_ph_min_channel_coverage": None}
    assert ops_engine._ph_measure_options({}).get("min_channel_coverage") is None, "an older run"
    got = ops_engine._ph_measure_options(ops_defaults({"ops_ph_min_channel_coverage": value}))
    assert {k: v for k, v in got.items() if k == "min_channel_coverage"} == option


def test_a_share_above_one_is_refused():
    with pytest.raises(ValueError, match="from 0 to 1"):
        ops_engine._ph_min_coverage_option({"ops_ph_min_channel_coverage": 1.5})


def _emptied(before, after):
    """``{(table, column): rows}`` that became empty; anything else that changed fails."""
    out = {}
    for name, old in before.items():
        if name not in ("cell", "nucleus", "cytoplasm", "cell_wide"):
            continue
        new = after[name]
        assert list(old.columns) == list(new.columns)
        for column in old.columns:
            gone = old[column].notna() & new[column].isna()
            pd.testing.assert_series_equal(old[column][~gone], new[column][~gone])
            assert old[column].dtype == new[column].dtype, (name, column)
            if gone.any():
                out[name, column] = np.flatnonzero(gone).tolist()
    return out


def _recorded(project):
    """The limits in the settings the store records for its wells' runs."""
    found = sir._run_settings(str(project) + "/measurements")
    return {s.get("ops_ph_min_channel_coverage") for s in found.values() if sir._measuring_settings(s)}


@pytest.fixture(autouse=True)
def measured_before_the_rule(monkeypatch):
    """The finished project of these tests was measured without the rule."""
    monkeypatch.setitem(plate.shifted.EXTRA, "ops_ph_min_channel_coverage", None)
    monkeypatch.setitem(plate.shifted.EXTRA, "ops_ph_shifted_pixels", "resampled")


@pytest.fixture
def wide_rim(monkeypatch):
    """The rim of the test plate, 5 pixels, made half a field wide: some cells lie in it."""
    real = ops_engine._ph_channel_coverage

    def wider(*args):
        """The real masks, without the upper half of the field."""
        found = real(*args)
        for mask in found.values():
            mask[:mask.shape[0] // 2] = False
        return found

    monkeypatch.setattr(ops_engine, "_ph_channel_coverage", wider)


def test_a_finished_project_gets_the_values_of_a_new_measurement_and_can_go_back(  # noqa: F811
        ops, wide_rim, capsys):
    before, files, recorded = plate._tables(ops), plate._files(ops), _recorded(ops)
    assert recorded == {None}
    count = sir._empty_uncovered(ops, 1.0, say=plate._quiet)
    assert count["state"] == "dry run" and count["channels"] == ["AF750"]
    assert sum(sum(v.values()) for v in count["objects"].values()) > 0
    for name, old in before.items():
        pd.testing.assert_frame_equal(old, plate._tables(ops)[name])

    done = sir._empty_uncovered(ops, 1.0, apply=True, say=plate._quiet)
    assert done["state"] == "complete" and done["wells"]["to_do"] == []
    gone = _emptied(before, plate._tables(ops))
    assert gone and all("af750" in column for _table, column in gone)

    # the same rows and columns are empty in a new measurement with the setting
    job = sir._uncovered_job(str(ops / "measurements") if hasattr(ops, "joinpath")
                             else ops + "/measurements", 1.0, "unused")
    reader = sir._OpsFields(job)
    well = tuple(job["wells"][0])
    index = reader.index(*well)
    now = plate._files(ops)
    cells = next(t for p, t in now.items() if "ops_phenotype_cells_" in p).set_index(["site", "label"])
    for site in sorted(set(index["site"])):
        task = reader.build(*well, f"site-{site}")[0]
        new = ops_engine._ph_measure_table(dict(task, min_channel_coverage=1.0))[0].set_index(["site", "label"])
        held = [c for c in new.columns if c in cells.columns]
        assert any("af750" in c for c in held)
        pd.testing.assert_frame_equal(new[held].isna(), cells.loc[new.index, held].isna())

    # a later recompute of this project measures with the rule
    assert _recorded(ops) == {1.0}
    assert sir.restore_columns(ops, say=plate._quiet)["run_id"] == done["run_id"]
    assert _recorded(ops) == recorded
    for name, old in before.items():
        pd.testing.assert_frame_equal(old, plate._tables(ops)[name])
    for path, old in plate._files(ops).items():
        pd.testing.assert_frame_equal(files[path], old)

    assert store_main(["empty-uncovered", str(ops)]) == 0
    assert "channels: AF750; coverage below 1" in capsys.readouterr().out
    assert store_main(["empty-uncovered", str(ops), "--min-coverage", "0"]) != 0


def test_a_project_without_a_moved_channel_and_a_wrong_limit_are_refused(ops, monkeypatch):  # noqa: F811
    with pytest.raises(store.StoreError, match="above 0 and at most 1"):
        sir._empty_uncovered(ops, 0)
    monkeypatch.setattr(ops_engine, "_ph_channel_map", lambda *_a, **_k: {})
    with pytest.raises(store.StoreError, match="no channel of .* is moved"):
        sir._empty_uncovered(ops, 1.0)


@pytest.mark.parametrize("limit", [1.0, 0.7, 0.4])
def test_the_rule_equals_the_count_over_every_pixel(limit):
    """The rule looks at the rim only; the plain count over the field gives the same objects."""
    rng = np.random.default_rng(8)
    cells = np.repeat(np.repeat(rng.integers(0, 40, (12, 16)), 9, 0), 9, 1).astype(np.uint32)
    nuclei = np.where(rng.random(cells.shape) < 0.3, cells, 0).astype(np.uint32)
    here = np.ones(cells.shape, bool)
    here[:7] = here[:, -11:] = False
    found = ops_engine._ph_uncovered(nuclei, cells, [], {"AF750": here}, limit)
    for name, mask in (("cell", cells), ("nucleus", nuclei), ("cytoplasm", np.where(nuclei == 0, cells, 0))):
        want = [v for v in np.unique(mask)[1:] if here[mask == v].mean() < limit]
        assert found[name, "AF750", "object"].tolist() == want and len(want) > 1


def test_the_number_of_workers_does_not_change_the_result(ops, wide_rim):  # noqa: F811
    job = sir._uncovered_job(str(ops) + "/measurements", 1.0, "unused")
    well, said = tuple(job["wells"][0]), []
    one, many = (sir._uncovered_cells(job, sir._OpsFields(job), *well, workers=n, say=said.append) for n in (1, 3))
    assert one and set(one) == set(many) and all(one[k].equals(many[k]) for k in one)
    assert said == [], "a line per hundred fields"
