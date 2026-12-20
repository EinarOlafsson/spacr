"""``spacr ops refill-fields``: run some fields of a finished well again (item 1143d).

A phenotype well run with one channel file missing, and a sequencing well run
with one truncated tile, are refilled once the files are back; each must then
hold the rows a run with every file intact gives, once only, and a dry run
must write nothing and report 0 rows for a complete field.

The sequencing plate comes from the end-to-end module, imported by a built
name so ``tests/conftest.py`` leaves the raw preflight on here (see
``tests/test_missing_fields_1143.py``).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")
pytest.importorskip("scipy")

from spacr import ops_engine, ops_settings                          # noqa: E402
from spacr import ops_run_infra as ops_refill                        # noqa: E402
from spacr.cli_store import ops_main                                 # noqa: E402
from spacr.ports import run_db_path                                  # noqa: E402
from tests.test_ops_phenotype_run_v2 import (                        # noqa: E402,F401
    PLATE, SETTINGS, _placed, _write_tiles, models)

base = importlib.import_module("tests.test_the_ops_engine_runs_a_well" + "_end_to_end")

SITES = (0, 1, 2, 3)
PHASES = ("ph_segment", "ph_measure")
GFP_1 = "20X_DAPI-GFP-AF750_A1_GFP_Site-1.tif"


def _phenotype_run(root, *, lose_gfp):
    """Four placed phenotype fields under ``root``, segmented and measured."""
    _write_tiles(root / "tiles", sites=SITES)
    if lose_gfp:
        shutil.move(root / "tiles" / GFP_1, root / GFP_1)
    (root / "run").mkdir(parents=True)
    _placed(str(root / "run" / "measurements.db"), sites=SITES)
    settings = {**SETTINGS, "dst_root": str(root / "run"),
                "phenotype_source": str(root / "tiles"),
                "ops_max_failed_field_share": 1.0}
    ops_engine.run_ops(settings, phases=PHASES)
    return root / "run"


def _cells(run):
    """The well's phenotype cell table, in a fixed order."""
    table = pd.read_parquet(os.path.join(run, "ops_phenotype_cells_A1.parquet"))
    return table.sort_values(["site", "label"]).reset_index(drop=True)


def _tree_digest(folder):
    """A digest of every file under ``folder``: names, sizes and bytes."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture
def phenotype_pair(tmp_path, models):
    """A full run, and a run that lost site 1's GFP file, which is then put back."""
    full = _phenotype_run(tmp_path / "full", lose_gfp=False)
    lost = _phenotype_run(tmp_path / "lost", lose_gfp=True)
    assert ops_engine._ph_missing_fields(str(lost), "A1").keys() == {1}
    assert 1 not in set(_cells(lost)["site"])
    shutil.move(tmp_path / "lost" / GFP_1, tmp_path / "lost" / "tiles" / GFP_1)
    return full, lost


def test_a_refilled_field_has_the_rows_a_full_run_gives(phenotype_pair):
    full, lost = phenotype_pair
    result = ops_refill.refill_fields(str(lost), "A1", from_missing=True)
    assert result["fields"] == [1] and not result["code_mismatch"]
    pd.testing.assert_frame_equal(_cells(lost), _cells(full))
    assert result["rows"]["phenotype_cells"]["added"] == int((_cells(full)["site"] == 1).sum())
    assert ops_engine._ph_missing_fields(str(lost), "A1") == {}
    with open(os.path.join(lost, "A1", "ops_report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["missing_fields"] == 0 and report["refills"][-1]["fields"] == [1]


def test_a_second_refill_adds_nothing_and_leaves_no_duplicate(phenotype_pair):
    full, lost = phenotype_pair
    ops_refill.refill_fields(str(lost), "A1", fields="1")
    again = ops_refill.refill_fields(str(lost), "A1", fields="1")
    assert again["rows"]["phenotype_cells"] == {"added": 0, "replaced": 0, "removed": 0}
    cells = _cells(lost)
    assert not cells.duplicated(["site", "label"]).any()
    pd.testing.assert_frame_equal(cells, _cells(full))


def test_the_dry_run_writes_nothing_and_counts_0_for_complete_fields(phenotype_pair):
    full, lost = phenotype_pair
    before = _tree_digest(full)
    result = ops_refill.refill_fields(str(full), "A1", fields=[0, 1, 2, 3], dry_run=True)
    assert _tree_digest(full) == before
    fields = result["inspect"]["phenotype"]
    assert [f["rows_to_add"] for f in fields] == [0, 0, 0, 0]
    assert all(f["complete"] and f["intact"] for f in fields)
    assert result["inspect"]["seams"] == []
    pending = ops_refill.refill_fields(str(lost), "A1", fields=[1], dry_run=True)
    field = pending["inspect"]["phenotype"][0]
    assert field["intact"] and not field["complete"] and field["rows_to_add"] is None


def test_the_cli_dry_run_reports_0_rows_as_json(phenotype_pair, capsys):
    full, _lost = phenotype_pair
    code = ops_main(["refill-fields", str(full), "--well", "A1", "--fields", "0-3",
                         "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["ok"]
    assert [f["rows_to_add"] for f in payload["inspect"]["phenotype"]] == [0, 0, 0, 0]


def test_a_code_stamp_mismatch_is_refused_unless_allowed_and_then_recorded(phenotype_pair):
    _full, lost = phenotype_pair
    path = os.path.join(lost, ops_engine.RUN_RECORD)
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    for run in record["runs"]:
        run["code_stamp"] = {"spacr": "0.0.0", "git": "abc1234"}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    with pytest.raises(ops_refill.CodeStampMismatch):
        ops_refill.refill_fields(str(lost), "A1", fields=[1])
    assert 1 not in set(_cells(lost)["site"])
    assert ops_main(["refill-fields", str(lost), "--well", "A1", "--fields", "1"]) == 1
    result = ops_refill.refill_fields(str(lost), "A1", fields=[1], allow_code_mismatch=True)
    assert result["code_mismatch"]
    refills = ops_engine.read_run_record(str(lost))["refills"]
    assert refills[-1]["allow_code_mismatch_used"] is True


def test_a_failed_refill_restores_the_well(phenotype_pair, monkeypatch):
    _full, lost = phenotype_pair
    before = _cells(lost)
    real = ops_engine._ph_fields

    def broken(*args, **kwargs):
        """The phase runs, then the refill fails."""
        real(*args, **kwargs)
        raise RuntimeError("the card went away")

    monkeypatch.setattr(ops_engine, "_ph_fields", broken)
    with pytest.raises(RuntimeError):
        ops_refill.refill_fields(str(lost), "A1", fields=[1])
    pd.testing.assert_frame_equal(_cells(lost), before)
    assert ops_engine._ph_missing_fields(str(lost), "A1").keys() == {1}
    assert not os.path.exists(os.path.join(lost, "A1", "phenotype_cells", "site-1.parquet"))


def test_a_run_folder_without_a_record_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ops_run_record.json"):
        ops_refill.refill_fields(str(tmp_path), "A1", fields=[1])


@pytest.fixture(scope="module")
def sbs_pair(tmp_path_factory, request):
    """The end-to-end sequencing well run intact, and run with one tile cut, then put back."""
    patch = pytest.MonkeyPatch()
    request.addfinalizer(patch.undo)
    patch.setattr(ops_engine, "_RASTER_OVERLAP", base.OVERLAP)
    patch.setitem(ops_settings.OPS_DEFAULTS, "ops_raster_overlap", base.OVERLAP)
    patch.setattr(ops_engine, "_WINDOW", 256)
    patch.setattr(ops_engine, "_WINDOW_OVERLAP", 48)
    patch.setattr(ops_engine, "_cellpose_model",
                  lambda settings, gpu: base._ThresholdModel())
    out = {}
    for name in ("full", "cut"):
        root = tmp_path_factory.mktemp(f"refill_sbs_{name}")
        raw = root / "raw"
        raw.mkdir()
        _nuclei, codes, centre, _tops = base._plate(raw)
        target = raw / "c3" / f"10X_c3_A1_A594_Site-{centre}.tif"
        other = next(s for s in range(5) if s != centre)
        shutil.copyfile(raw / "c3" / f"10X_c3_A1_A594_Site-{other}.tif", target)
        kept = root / "kept.tif"
        shutil.copyfile(target, kept)
        if name == "cut":
            data = target.read_bytes()
            target.write_bytes(data[: int(len(data) * 0.7)])
        settings = {"ops_max_failed_field_share": 1.0, "genotype_source": str(raw),
                    "dst_root": str(root / "out"), "plate": "synthetic", "ops_gpu": False,
                    "n_workers": 1, "ops_decode_threshold_mode": "manual",
                    "ops_decode_preset": "none", "ops_decoy_library_k": 0, "ops_decoys_declared_off": True,
                    **base.OLD_CALL_SETTINGS}
        ops_engine.run_ops(settings, library=sorted(set(codes)) + ["TTTT", "GGGG"])
        if name == "cut":
            shutil.copyfile(kept, target)
        out[name] = (str(root / "out"), centre)
    return out


def _barcodes(run):
    """The well's stored barcodes, in object order."""
    rows = ops_engine._well_rows(run_db_path(run), "ops_barcodes", "synthetic", "A1")
    return rows.sort_values("object_id").reset_index(drop=True)


def test_a_refilled_sequencing_field_gives_the_barcodes_of_an_intact_run(sbs_pair):
    full, centre = sbs_pair["full"]
    cut, _ = sbs_pair["cut"]
    assert not _barcodes(cut).equals(_barcodes(full))
    dry = ops_refill.refill_fields(cut, "A1", from_missing=True, dry_run=True)
    assert dry["sbs_fields"] == [centre]
    field = dry["inspect"]["sbs"][0]
    assert field["intact"] and not field["complete"] and field["rows_to_replace"] > 0
    result = ops_refill.refill_fields(cut, "A1", from_missing=True)
    pd.testing.assert_frame_equal(_barcodes(cut), _barcodes(full))
    assert ops_engine._missing_field_count(cut, "A1")["missing_fields"] == 0
    with open(os.path.join(cut, "A1", "ops_report.json"), encoding="utf-8") as handle:
        report = json.load(handle)
    assert str(centre) not in report["decode"]["cycles_missing"]
    assert "objects" in report and result["rows"]["ops_barcodes"]["removed"] == 0
    again = ops_refill.refill_fields(cut, "A1", sbs_fields=[centre])
    assert again["rows"]["ops_barcodes"] == {"added": 0, "replaced": 0, "removed": 0}
    complete = ops_refill.refill_fields(cut, "A1", sbs_fields=[centre], dry_run=True)
    assert complete["inspect"]["sbs"][0]["rows_to_replace"] == 0


def _without_record(run, tmp_path):
    """Remove the run record, as a run made before item 1143d has none; return a settings file."""
    record = ops_engine.read_run_record(str(run))
    os.remove(os.path.join(run, ops_engine.RUN_RECORD))
    path = tmp_path / "run_settings.json"
    settings = {k: v for k, v in record["runs"][-1]["settings"].items()}
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def test_a_folder_without_a_record_names_the_flag_to_pass(phenotype_pair, tmp_path):
    full, _lost = phenotype_pair
    _without_record(full, tmp_path)
    with pytest.raises(ValueError, match="pass --settings"):
        ops_refill.refill_fields(str(full), "A1", fields=[1], dry_run=True)


def test_a_folder_without_a_record_refills_from_settings_and_says_so(phenotype_pair, tmp_path,
                                                                    capsys):
    full, lost = phenotype_pair
    settings = _without_record(full, tmp_path)
    before = _tree_digest(full)
    dry = ops_refill.refill_fields(str(full), "A1", fields="0-3", dry_run=True,
                                   settings_path=str(settings))
    assert _tree_digest(full) == before
    assert [f["rows_to_add"] for f in dry["inspect"]["phenotype"]] == [0, 0, 0, 0]
    assert dry["record"]["reconstructed"] and dry["record"]["settings"].startswith("--settings")
    assert dry["record"]["code_stamp"] == "A1/ops_report.json provenance.software.spacr"
    assert not dry["code_mismatch"]
    settings = _without_record(lost, tmp_path)
    code = ops_main(["refill-fields", str(lost), "--well", "A1", "--from-missing",
                     "--settings", str(settings), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0 and payload["record"]["reconstructed"]
    pd.testing.assert_frame_equal(_cells(lost), _cells(full))
    refill = ops_engine.read_run_record(str(lost))["refills"][-1]
    assert refill["record"]["settings"].startswith("--settings")
    with pytest.raises(ops_refill.CodeStampMismatch, match="--code-stamp"):
        ops_refill.refill_fields(str(lost), "A1", fields=[1], dry_run=True,
                                 settings_path=str(settings), code_stamp="0000000")


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
