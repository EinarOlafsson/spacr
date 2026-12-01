"""Item 1103: a decode revote keeps every mask role the well report recorded."""
from __future__ import annotations

import copy
import json

import pytest

from spacr.ops_engine import _well_provenance

ROLES = ("sbs_nuclei", "sbs_cells", "ph_nuclei", "ph_cells")
STAMP = {"revote": True, "source_cache": "/x/decode_cache", "fields_cached": 4,
         "settings_digest": "d", "code_sha": "abc"}


def _earlier():
    models = {role: {"setting": f"{role}_model", "model": f"/w/{role}", "md5": f"md5-{role}",
                     "settings_digest": f"dig-{role}"} for role in ROLES}
    models["sbs_cells"]["made_by"] = "decode"
    return {"cellpose_models": models, "software": {"cellpose": "4.2"},
            "gpu_deterministic": False, "segment_flatfield_md5": {"DAPI": "m"}}


@pytest.mark.parametrize("method", ["watershed", "off", "cellpose"])
def test_revote_keeps_every_role_and_adds_the_stamp(method):
    earlier = _earlier()
    kept = copy.deepcopy(earlier["cellpose_models"])
    report = {"provenance": copy.deepcopy(earlier), "decode": {"revote": STAMP}}
    block = _well_provenance({"ops_sbs_cell_method": method}, ("decode",), report)
    assert set(block["cellpose_models"]) == set(ROLES)
    for role in ROLES:
        assert json.dumps(block["cellpose_models"][role], sort_keys=True) == \
            json.dumps(kept[role], sort_keys=True)
        assert block["cellpose_models"][role]["md5"] == f"md5-{role}"
    assert block["revote"] == STAMP
    assert block["segment_flatfield_md5"] == {"DAPI": "m"}


def test_decode_without_cells_still_drops_a_stale_cell_role():
    report = {"provenance": _earlier(), "decode": {}}
    block = _well_provenance({"ops_sbs_cell_method": "off"}, ("decode",), report)
    assert "sbs_cells" not in block["cellpose_models"]
    assert "revote" not in block


@pytest.mark.network
@pytest.mark.integration
@pytest.mark.usefixtures("replay_old_settings")
def test_a_revote_report_lists_every_role_with_model_and_md5(ops_e2e_full, tmp_path):
    """Full tier (SPACR_OPS_E2E_FULL=1): decode, then revote; no role is lost."""
    from pathlib import Path

    import pandas as pd

    from tests.test_ops_e2e_testdata import PLATE, WELL, _run, _settings
    from spacr.ops_engine import _replace_well_rows

    root = ops_e2e_full
    settings = _settings(root, tmp_path)
    settings.update({"n_workers": 1, "ops_store_field_cache": True, "ops_footprint": 3.0,
                     "ops_sbs_cell_method": "watershed"})
    db = Path(_run(settings, ["stitch"])["db"])
    objects = pd.read_parquet(root / "reference" / "objects" / "ops_objects.parquet")
    _replace_well_rows(str(db), "ops_objects", objects, PLATE, WELL)
    _run(settings, ["decode"])
    path = db.parent / WELL / "ops_report.json"
    first = json.loads(path.read_text())["provenance"]["cellpose_models"]
    _run({**settings, "ops_decode_revote": True}, ["decode"])
    report = json.loads(path.read_text())
    models = report["provenance"]["cellpose_models"]
    assert "sbs_cells" in models and "model" in models["sbs_cells"] and "md5" in models["sbs_cells"]
    for role, record in first.items():
        assert models[role] == record
    assert report["decode"]["revote"]["revote"] is True
    assert report["provenance"]["revote"]["revote"] is True
