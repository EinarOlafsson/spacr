"""Item 1299: a run that measures names the feature families it measures, those that are off and their settings."""
import json

import pytest

from spacr import measure
from spacr.store_inf_repair import FEATURE_FAMILIES
from tests.ops_project import write_ops_project

#: The column family (``spacr.store_inf_repair.FEATURE_FAMILIES``) only one measured family writes.
ONLY = {"texture": "homogeneity", "zernike": "zernike", "edge_intensity": "edge_intensity",
        "periphery": "periphery_ring", "texture_lbp": "lbp", "neighbours": "neighbours"}


@pytest.mark.parametrize("settings, on", [
    ({"ops_ph_texture": True}, {"texture"}),
    ({"ops_ph_texture": False, "ops_ph_zernike": True,
      "ops_ph_profile_features": ["edge_intensity", "neighbours"]},
     {"zernike", "edge_intensity", "neighbours"}),
])
def test_an_ops_run_names_them_in_the_log_and_the_report(tmp_path, monkeypatch, capsys, settings, on):
    if "ops_ph_zernike" in settings:
        pytest.importorskip("mahotas")
    from spacr import ops_engine

    tables = {}
    real = ops_engine._ph_measure_table

    def watched(task):
        table = real(task)
        tables["columns"] = list(table[0].columns)
        return table

    monkeypatch.setattr(ops_engine, "_ph_measure_table", watched)
    write_ops_project(tmp_path, monkeypatch, wells=("A1",), sites=(0, 1), ops_ph_measure_workers=1, **settings)
    lines = [line for line in capsys.readouterr().out.splitlines() if "feature families" in line]
    first = lines[:2]
    assert first[0].startswith("OPS: feature families measured: intensity, shape")
    assert first[1].startswith("OPS: feature families off, by the setting that switches them on: ")
    assert ("ops_ph_funk_features: funk" in first[1]) and ("ops_ph_profile_features: " in first[1])
    assert len(lines) in (2, 4), "one pair of lines per run that measures"
    reports = list(tmp_path.rglob("ops_report.json"))
    assert len(reports) == 1
    told = json.loads(reports[0].read_text())["ph_fields"]["ph_measure"]["feature_families"]
    assert told == measure._measured_families(settings, "ops")
    assert set(told["measured"]) == on
    written = {name for name, family in ONLY.items()
               if any(FEATURE_FAMILIES[family]["columns"].search(c) for c in tables["columns"])}
    assert written == on, "the named families are those with columns"


def test_every_family_is_named_once_and_with_a_setting_that_switches_it_on():
    from spacr.ops_settings import OPS_DEFAULTS
    from spacr.settings import get_measure_crop_settings

    classic = get_measure_crop_settings({})
    for kind, settings in (("ops", dict(OPS_DEFAULTS)), ("classic", {**classic, "zernike": False})):
        told = measure._measured_families(settings, kind)
        every = [*told["measured"], *told["off"]]
        assert len(every) == len(set(every))
        assert set(every) >= {*measure.PROFILE_FEATURE_FAMILIES, *measure.PROFILE_FEATURE_NAMED,
                              *measure.MEASURE_BLOCK_FAMILIES, *measure._BLOCK_SETTINGS[kind]}
        for name, setting in told["off"].items():
            assert setting in settings
            value = [name] if setting.endswith("profile_features") else True
            assert name in measure._measured_families({**settings, setting: value}, kind)["measured"]


def test_measure_follows_its_own_switches(monkeypatch):
    told = measure._measured_families({"radial_dist": True, "calculate_correlation": False, "homogeneity": True,
                                       "zernike": None, "profile_features": "neighbours"}, "classic")
    assert {"legacy_radial", "texture", "neighbours", "outside", "periphery"} <= set(told["measured"])
    assert told["off"]["coloc_block"] == "calculate_correlation"
    assert ("zernike" in told["measured"]) == measure._zernike_is_available()


def test_all_on_gives_one_line():
    assert len(measure._measured_families_lines({"measured": ["texture"], "off": {}})) == 1


def test_measure_prints_the_same_two_lines(tmp_path, capsys):
    import numpy as np

    from tests.test_measure_ops_features_934 import _measure_settings, _merged_field

    merged = tmp_path / "plate1" / "merged"
    merged.mkdir(parents=True)
    np.save(merged / "plate1_A01_F001.npy", _merged_field())
    measure.measure_crop(_measure_settings(merged, zernike=False))
    lines = [line for line in capsys.readouterr().out.splitlines() if "feature families" in line]
    assert len(lines) == 2
    assert lines[0].startswith("Measure: feature families measured: intensity, shape, texture, ")
    assert "zernike: zernike" in lines[1] and "profile_features: edge_intensity, " in lines[1]
