"""Item 1273: in OPS one setting decides one thing; the retired names are read as their run did."""
from __future__ import annotations

import importlib.util
import json
import logging
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "ops_settings_guard_1273"
_spec = importlib.util.spec_from_file_location("ops_settings_guard", ROOT / "tools" / "ops_settings_guard.py")
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

FILES = sorted(p.name for p in DATA.glob("*.json") if p.name != "expected.json")


def _file(tmp_path, **settings):
    """The settings the engine holds for a file with these keys."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    return guard.resolve(str(path))


def _old(tmp_path, **settings):
    """As :func:`_file`, stamped with the last version before the merges."""
    return _file(tmp_path, spacr_settings_version=1184, **settings)


def _new(tmp_path, **settings):
    """As :func:`_file`, stamped with the version of today."""
    from spacr.settings import SETTINGS_SCHEMA_VERSION

    return _file(tmp_path, spacr_settings_version=SETTINGS_SCHEMA_VERSION, **settings)


@pytest.mark.parametrize("name", FILES)
def test_an_old_file_gives_the_values_its_run_used(name):
    """``expected.json`` was written by the code before the merges (tools/ops_settings_guard.py)."""
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))[name]
    found = guard.effective(guard.resolve(str(DATA / name)))
    assert {key: found[key] for key in expected["effective"]} == expected["effective"]
    assert found["barcode_rule"]["decoy_k"] == expected["barcode_decoy_k"]
    if expected["prefix"]:
        assert {key: found["prefix_rule"][key] for key in expected["prefix"]} == expected["prefix"]


def test_the_settings_of_a_production_funk_plate_give_the_values_its_run_used(tmp_path):
    """All 715 settings of a Funk plate A run (``preset_resolution/plate_record.json``, settings version 1177)."""
    settings = json.loads((DATA.parent / "preset_resolution" / "plate_record.json").read_text(
        encoding="utf-8"))["settings"]
    expected = json.loads((DATA / "expected.json").read_text(encoding="utf-8"))["funk_plate_a_1177.json"]
    found = guard.effective(_file(tmp_path, **{**settings, "spacr_settings_version": 1177}))
    assert {key: found[key] for key in expected["effective"]} == expected["effective"]
    assert found["barcode_rule"]["decoy_k"] == expected["barcode_decoy_k"]


def test_a_resolved_old_file_is_stable(tmp_path):
    """What a run records and reads again resolves to the same settings."""
    from spacr.ops_settings import ops_defaults

    for name in FILES:
        once = guard.resolve(str(DATA / name))
        assert ops_defaults(json.loads(json.dumps(once, default=str))) == json.loads(json.dumps(once, default=str))
        again = tmp_path / name
        from spacr.settings import _stamp_settings_version

        again.write_text(json.dumps(_stamp_settings_version(once), default=str), encoding="utf-8")
        assert guard.effective(guard.resolve(str(again))) == guard.effective(once), name


def test_crop_size_is_not_hidden_by_the_margin(tmp_path, caplog):
    """A size works on its own; an old file keeps the boxes its run cut and says so; both together are refused."""
    from spacr.crops import _crop_extent

    assert _crop_extent(_new(tmp_path, ops_crop_size=128)) == (128, None)
    assert _crop_extent(_new(tmp_path, crop_margin_px=16)) == (None, 16)
    with caplog.at_level(logging.WARNING):
        assert _crop_extent(_old(tmp_path, ops_crop_size=128, crop_margin_px=16)) == (None, 16)
    assert "ops_crop_size: 128 had no effect" in caplog.text
    with pytest.raises(ValueError, match="crop_margin_px is 16"):
        _crop_extent(_new(tmp_path, ops_crop_size=128, crop_margin_px=16))


def test_one_setting_names_the_registration_rule(tmp_path, caplog):
    """The three settings beside ops_ph_register_files are read where they counted, named where they did not."""
    from spacr import ops_engine as oe
    from spacr.ops_settings import ops_defaults

    old = {"ops_ph_register_files": "none", "ops_ph_secondary_registration": "phase_correlation"}
    assert _old(tmp_path, **old)["ops_ph_register_files"] == "shift_ncc"
    found = _old(tmp_path, **old, ops_ph_secondary_accept="running_median", ops_ph_secondary_fallback="none")
    assert found["ops_ph_register_files"] == "shift_running_median_no_fallback"
    assert "ops_ph_secondary_registration" not in found
    with caplog.at_level(logging.WARNING):
        assert _old(tmp_path, ops_ph_secondary_registration="phase_correlation")["ops_ph_register_files"] == "ncc"
    assert "ops_ph_secondary_registration: 'phase_correlation' had no effect" in caplog.text
    same = ops_defaults({"ops_ph_register_files": "shift_ncc", "ops_ph_secondary_registration": "phase_correlation"})
    assert same["ops_ph_register_files"] == "shift_ncc"
    with pytest.raises(ValueError, match="They are one setting"):
        ops_defaults({"ops_ph_register_files": "shift_ncc", "ops_ph_secondary_registration": "none"})
    new = _new(tmp_path, ops_ph_register_files="shift_running_median", ops_ph_secondary_channels="AF750")
    assert oe._ph_secondary(new)["registration"] == "phase_correlation"
    assert oe._ph_secondary_acceptance(new)["accept"] == "running_median"


def test_the_mitotic_source_decides_alone(tmp_path, monkeypatch, caplog):
    """'rule' beside a model runs the rule now; an old file keeps the classifier its run used and says so."""
    from spacr import ops_engine as oe
    from spacr import ops_mitotic

    monkeypatch.setattr(ops_mitotic, "load_mitotic_classifier",
                        lambda path: {"features": ["nucleus_area"], "normalise_by": None})
    both = {"ops_mitotic_source": "rule", "ops_mitotic_model": "model.joblib"}
    assert oe._ph_mitotic_inputs(["nucleus_area"], _new(tmp_path, **both))[2] is None
    with caplog.at_level(logging.WARNING):
        old = _old(tmp_path, **both)
    assert "ops_mitotic_source: read as 'classifier'" in caplog.text
    assert oe._ph_mitotic_inputs(["nucleus_area"], old)[2]["features"] == ["nucleus_area"]
    assert _new(tmp_path, ops_mitotic_model="model.joblib")["ops_mitotic_source"] == "classifier"
    assert _old(tmp_path, ops_mitotic_source="rule")["ops_mitotic_source"] == "rule"
    assert _old(tmp_path, ops_mitotic_source="cell_cycle", ops_mitotic_model="m")["ops_mitotic_source"] == "cell_cycle"


def test_ops_phases_alone_names_the_phases(tmp_path, monkeypatch, caplog):
    """The phase switches fold into ops_phases; what an old run ran stays, and a phase can be left out."""
    from spacr import ops_engine as oe
    from spacr import ops_tvn
    from spacr.ops_settings import ops_defaults, with_sweep_phases

    ran = []
    monkeypatch.setattr(ops_tvn, "run_profile_phases",
                        lambda settings, phases, report=None: ran.append(with_sweep_phases(settings, phases)) or {})
    monkeypatch.setattr(oe, "_version_check", lambda settings: None)
    path = tmp_path / "s.json"
    for stamp, extra, want in (
            (1184, {}, ["cluster_sweep", "cluster_consensus"]),
            (1184, {"ops_consensus_enabled": False}, ["cluster_sweep"]),
            (1159, {}, ["cluster_sweep"]),
            (1184, {"ops_cluster_search_enabled": True}, ["cluster_sweep", "cluster_search", "cluster_consensus"])):
        path.write_text(json.dumps({"spacr_settings_version": stamp, "ops_phases": "cluster_sweep",
                                    "dst_root": str(tmp_path), **extra}), encoding="utf-8")
        settings = guard.resolve(str(path))
        ran.clear()
        oe.run_ops(settings)
        oe.run_ops({key: value for key, value in settings.items()}, phases=["cluster_sweep"])
        assert [sorted(run) for run in ran] == [sorted(want)] * 2, (stamp, extra)
    ran.clear()
    oe.run_ops({"dst_root": str(tmp_path)}, phases=["cluster_search"])
    assert ran == [["cluster_search"]]
    with caplog.at_level(logging.WARNING):
        _old(tmp_path, ops_phases=["cluster_consensus"], ops_consensus_enabled=False)
    assert "False did not stop cluster_consensus" in caplog.text
    assert ops_defaults({"ops_power_sim": True})["ops_phases"] == ["power_sim"]
    assert _new(tmp_path, ops_phases=["cluster_sweep"])["ops_phases"] == ["cluster_sweep"]


def test_the_pixel_radius_no_longer_cuts_the_pixel_footprint(tmp_path, caplog):
    """ops_pixel_footprint is the reach; an old file keeps the reach the radius cut it to; the gate radius stays."""
    import numpy as np

    from spacr import ops_decode as od

    evidence = {"pix_gap": np.array([[4.0, 9e9], [9.0, 9e9], [12.0, 9e9]]), "pix_id0": np.ones(3, int),
                "pix_id1": np.full(3, -1), "pix_owned0": np.ones(3, bool)}

    def voting(settings):
        rule = od.decode_rule(od.resolve_settings(settings))
        assert rule["pixel_radius"] == 10.0
        return od._pixel_owners(evidence, rule, 3.0, "read_rule")[1].tolist()

    assert voting(_new(tmp_path, ops_pixel_footprint=14)) == [0, 1, 2]
    with caplog.at_level(logging.WARNING):
        assert voting(_old(tmp_path, ops_pixel_footprint=14)) == [0, 1]
    assert "ops_pixel_footprint: 14 had no full effect" in caplog.text
    with pytest.raises(ValueError, match="at most 15"):
        voting(_new(tmp_path, ops_pixel_footprint=16))


def test_one_diameter_for_the_sequencing_nuclei(tmp_path):
    """cellpose_diameter won over ops_sbs_cellpose_diameter, so an old file keeps its value there."""
    from spacr.ops_engine import _sbs_diameter
    from spacr.ops_settings import ops_defaults

    both = {"cellpose_diameter": 14, "ops_sbs_cellpose_diameter": 9}
    assert _sbs_diameter(_old(tmp_path, **both)) == {"diameter": 14.0}
    assert _sbs_diameter(_old(tmp_path, cellpose_diameter=0, ops_sbs_cellpose_diameter=9)) == {"diameter": 9.0}
    assert _sbs_diameter(_new(tmp_path, cellpose_diameter=14)) == {"diameter": 14.0}
    assert ops_defaults({"cellpose_diameter": 9, "ops_sbs_cellpose_diameter": 9})["ops_sbs_cellpose_diameter"] == 9
    assert _sbs_diameter(_new(tmp_path, ops_sbs_cellpose_diameter=9)) == {"diameter": 9.0}
    with pytest.raises(ValueError, match="They are one setting"):
        ops_defaults(dict(both))


def test_one_reference_folder_and_one_cluster_count(tmp_path):
    """ops_reference_dir and ops_cluster_target_clusters serve every phase; an old run keeps its second value."""
    from spacr.ops_clusters import _benchmark_target, _cluster_reference_dir
    from spacr.ops_settings import ops_defaults

    assert _old(tmp_path, ops_cluster_reference_dir="refs")["ops_reference_dir"] == "refs"
    both = _old(tmp_path, ops_cluster_reference_dir="refs", ops_reference_dir="other")
    assert (_cluster_reference_dir(both), both["ops_reference_dir"]) == ("refs", "other")
    both["ops_reference_dir"] = "edited"
    assert _cluster_reference_dir(both) == "edited"
    with pytest.raises(ValueError, match="They are one setting"):
        ops_defaults({"ops_cluster_reference_dir": "refs", "ops_reference_dir": "other"})
    assert _benchmark_target(_old(tmp_path, ops_cluster_benchmark=True)) == 251
    assert _benchmark_target(_old(tmp_path, ops_cluster_benchmark=True, ops_cluster_target=60)) == 60
    assert _benchmark_target(_new(tmp_path, ops_cluster_benchmark=True, ops_cluster_target_clusters=80)) == 80
    assert _new(tmp_path)["ops_cluster_target_clusters"] == 227


def test_a_switch_beside_a_mode_is_a_value_of_the_mode(tmp_path):
    """Escapers, the cell model's say in a cut and the raw tiles are each a value of the setting that stays."""
    from spacr import ops_engine as oe
    from spacr.measure import _nucleus_pairing_options
    from spacr.ops_settings import ops_defaults, penetrance_mode, sbs_pixel_mode

    assert penetrance_mode(_old(tmp_path, ops_penetrance=True, ops_escapers=True)) == "escapers"
    assert penetrance_mode(_old(tmp_path, ops_penetrance=True)) == "on"
    assert penetrance_mode(_new(tmp_path)) == "off" and penetrance_mode(_new(tmp_path, ops_penetrance="on")) == "on"
    with pytest.raises(ValueError, match="Set ops_penetrance to escapers"):
        ops_defaults({"ops_penetrance": "off", "ops_escapers": True})
    split = _old(tmp_path, ops_ph_shared_cell_split="evidence", ops_ph_shared_cell_split_cellprob=True)
    assert split["ops_ph_shared_cell_split"] == "evidence_cellprob" and oe._ph_wants_split_cellprob(split)
    assert _nucleus_pairing_options(split, prefix="ops_ph_")["shared_cell_split"] == "evidence"
    assert _old(tmp_path, ops_ph_shared_cell_split_cellprob=True)["ops_ph_shared_cell_split"] == "off"
    modes = {(True, True): "both", (True, False): "store", (False, True): "raw", (False, False): "raw"}
    for (store, keep), mode in modes.items():
        assert sbs_pixel_mode(_old(tmp_path, ops_sbs_store_pixels=store, ops_sbs_keep_raw=keep)) == mode
    assert sbs_pixel_mode(_old(tmp_path, ops_sbs_keep_raw=False)) == "store"
    assert sbs_pixel_mode(_new(tmp_path, ops_sbs_store_pixels="store")) == "store"
    with pytest.raises(ValueError, match="They are one setting"):
        ops_defaults({"ops_sbs_store_pixels": "store", "ops_sbs_keep_raw": True})
    gone = _old(tmp_path, ops_storage="current", ops_decode_qc_split="field")
    assert not {"ops_storage", "ops_decode_qc_split"} & set(gone)


def test_one_setting_names_the_painting_shift(tmp_path):
    """cpg_align_source serves masks and images; an old file that set two sources keeps both."""
    from spacr.cpg_measure import painting_frame_mode

    assert painting_frame_mode(_new(tmp_path, cpg_align_source="register")) == "register"
    assert painting_frame_mode(_old(tmp_path, cpg_align_source="register")) == "periscope_logged"
    assert painting_frame_mode(_old(tmp_path, cpg_painting_frame_shift="register")) == "register"
    assert painting_frame_mode(_new(tmp_path, ops_prefix_masks_frame="painting")) == "none"
    same = _old(tmp_path, cpg_painting_frame_shift="register", cpg_align_source="register")
    assert painting_frame_mode(same) == "register"
    same["cpg_align_source"] = "periscope_logged"
    assert painting_frame_mode(same) == "periscope_logged"


def test_n_workers_serves_the_analysis_phases(tmp_path):
    """Six worker counts are one; an old file keeps the counts it ran with until n_workers is changed."""
    from spacr.ops_settings import ops_defaults, phase_workers

    old = _old(tmp_path, n_workers=8, ops_scoring_workers=2)
    assert [phase_workers(old, p) for p in ("scoring", "cluster_search", "consensus", "etest")] == [2, 4, 1, 0]
    old["n_workers"] = 3
    assert phase_workers(old, "scoring") == 3
    new = _new(tmp_path, n_workers=5)
    assert {phase_workers(new, p) for p in ("scoring", "maxproj", "etest", "power_sim")} == {5}
    alone = ops_defaults({"n_workers": 5, "ops_consensus_workers": 2})
    assert phase_workers(alone, "consensus") == 2 and phase_workers(alone, "scoring") == 5


def test_a_run_record_from_before_reads_as_that_run(tmp_path):
    """The recorded settings of an older run carry no version; they are read with the older precedence, once."""
    from spacr.ops_engine import RUN_RECORD, read_run_record

    settings = {"ops_crop_size": 128, "crop_margin_px": 16, "ops_consensus_enabled": False,
                "ops_phases": ["cluster_sweep"], "ops_mitotic_source": "rule", "ops_mitotic_model": "m"}
    (tmp_path / RUN_RECORD).write_text(json.dumps({"runs": [{"settings": settings}]}), encoding="utf-8")
    run = read_run_record(str(tmp_path))["runs"][0]
    assert run["settings"]["ops_crop_size"] is None and run["settings"]["ops_mitotic_source"] == "classifier"
    assert run["settings"]["ops_phases"] == ["cluster_sweep_only"]
    (tmp_path / RUN_RECORD).write_text(json.dumps({"runs": [run]}), encoding="utf-8")
    assert read_run_record(str(tmp_path))["runs"][0] == run


def test_the_command_line_names_the_setting_that_stayed():
    """--set of a retired name is refused with the name to use."""
    from spacr.cli import SettingsError, resolve_module, resolve_settings

    with pytest.raises(SettingsError, match="'ops_phases' took over"):
        resolve_settings(resolve_module("ops"), None, ["ops_consensus_enabled=False"])
