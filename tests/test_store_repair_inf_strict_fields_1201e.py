"""Item 1201e: ``spacr-store repair-inf`` patches a field only when every cell of it reproduces.

The dry run's measure check of item 1201d passed when one cell of the
field reproduced. It is now strict: every inf cell of the field must
reproduce ALL its finite stored columns, the new value cast to the
column's stored dtype EQUAL to the stored one. The apply makes the same
check per field before patching, and a field with one cell that does not
reproduce is refused whole: none of its cells is patched.

The store is the two-field OPS store of ``test_store_repair_inf_ops_layout_1201c``
(inf in the ``cell``, ``nucleus`` and ``cytoplasm`` tables), and one
finite column of one inf cell of the first field is perturbed.

RATCHET: an unperturbed store passes the dry run with every cell
reproduced; with the perturbed cell the dry run fails (exit 1) naming
the column with its stored and measured values and writes nothing; the
apply refuses that field (exit 1, REFUSED with the column), leaves every
cell of it as it was, and patches the other field exactly as measured.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import store, store_inf_repair
from spacr.cli_store import main as store_main
from tests.test_ops_phenotype_run_v2 import models  # noqa: F401  (fixture)
from tests.test_store_repair_inf_1201 import OTHER, _rewrite
from tests.test_store_repair_inf_ops_layout_1201c import ops_store  # noqa: F401  (fixture)


def _bytes(project):
    return {rel: open(os.path.join(project, rel), "rb").read()
            for rel in store._part_index(project)}


def _perturb(project):
    """Scale ``cell_gfp_mean_intensity`` of one inf cell of the first field by 1.5; that cell and its field."""
    fields, cells, _refused = store_inf_repair._targets(
        store.find_inf(project), project)
    assert len(fields) == 2
    first = min(fields)
    cell = next(c for c in cells if c["table"] == "cell"
                and (c["plate"], c["well"], c["site"], c["rescued"]) == first)
    full = os.path.join(project, cell["path"])
    data = pq.read_table(full)
    values = data.column(OTHER).to_numpy().copy()
    assert np.isfinite(values[cell["row"]])
    values[cell["row"]] *= 1.5
    data = data.set_column(data.schema.get_field_index(OTHER), OTHER,
                           pa.array(values, data.schema.field(OTHER).type))
    _rewrite(project, cell["path"], data)
    return cell, first, cells


def test_every_cell_of_the_checked_field_reproduces(ops_store, tmp_path):
    project = ops_store[0]
    report = store_inf_repair.repair_inf(project, dry_run=True,
                                         work=str(tmp_path / "work"))
    check = report["measure_check"]
    assert check["ok"] and check["first"] is None and not check["left"]
    assert check["reproduced"] == check["cells"] > 1


def test_one_perturbed_column_fails_the_dry_run(ops_store, tmp_path, capsys):
    project = ops_store[0]
    cell, first, _cells = _perturb(project)
    before = _bytes(project)
    work = str(tmp_path / "work")
    report = store_inf_repair.repair_inf(project, dry_run=True, work=work)
    check = report["measure_check"]
    assert not check["ok"]
    assert check["reproduced"] == check["cells"] - 1
    assert check["field"]["site"] == first[2]
    assert check["first"]["label"] == cell["label"]
    assert [d["column"] for d in check["first"]["diffs"]] == [OTHER]
    found = check["first"]["diffs"][0]
    assert found["measured"] * 1.5 == pytest.approx(found["stored"], rel=1e-6)
    assert found["diff"] == pytest.approx(abs(found["stored"]
                                              - found["measured"]))
    capsys.readouterr()
    assert store_main(["repair-inf", project, "--dry-run", "--work",
                       work]) == 1
    out = capsys.readouterr().out
    assert (f"MEASURE CHECK FAILED P_1/A1 field {first[2]}: "
            f"{check['cells'] - 1} of {check['cells']} cell(s)") in out
    assert f"  {OTHER}: stored " in out and "measured" in out
    assert "|diff|" in out and "max |diff| in the field" in out
    assert _bytes(project) == before


def test_the_apply_refuses_the_field_and_patches_the_other(ops_store, tmp_path,
                                                          capsys):
    project, measured, _planted = ops_store
    cell, first, cells = _perturb(project)
    perturbed = {rel: pq.read_table(os.path.join(project, rel))
                 for rel in {c["path"] for c in cells}}
    report = store_inf_repair.repair_inf(project, work=str(tmp_path / "w"))
    refused = report["refused_fields"]
    assert [(f["site"], f["label"], f["table"]) for f in refused] == [
        (first[2], cell["label"], "cell")]
    assert [d["column"] for d in refused[0]["diffs"]] == [OTHER]
    assert refused[0]["max_diff"][OTHER] >= refused[0]["diffs"][0]["diff"]
    assert report["patched"]
    assert all(c["site"] != first[2] for c in report["patched"])
    assert report["diff"]["ok"], report["diff"]["violations"]
    left = [c for c in cells if c["site"] == first[2]]
    assert {(c["path"], c["row"]) for c in report["unreproduced"]} == {
        (c["path"], c["row"]) for c in left}
    by_rel = {rel: data for _t, (rel, data) in measured.items()}
    for patched in report["patched"]:
        now = pq.read_table(os.path.join(project, patched["path"]))
        for name in patched["columns"]:
            assert (now.column(name)[patched["row"]].as_py()
                    == by_rel[patched["path"]].column(name)[patched["row"]].as_py())
    for c in left:
        now = pq.read_table(os.path.join(project, c["path"]))
        for name in c["columns"]:
            assert np.isinf(now.column(name)[c["row"]].as_py())
            assert (now.column(name)[c["row"]].as_py()
                    == perturbed[c["path"]].column(name)[c["row"]].as_py())
    capsys.readouterr()
    assert store_main(["repair-inf", project, "--work",
                       str(tmp_path / "w")]) == 1
    out = capsys.readouterr().out
    assert f"REFUSED P_1/A1 field {first[2]}:" in out
    assert "nothing in this field was patched" in out
    assert f"  {OTHER}: stored " in out


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
