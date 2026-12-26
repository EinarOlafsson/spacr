"""Every module reads a project whose store is sealed, with and without labels (item 1259).

A sealed store keeps its tables inside ``spacr.duckdb``. In 1.6.0.2 before
release it could not be opened once Annotate had made its column, and filter
lists, exports, transactions, the Database Browser and parallel readers failed
even without one. The projects here are real small runs: Make Masks and
Measure, and OPS.
"""
from __future__ import annotations

import os
import shutil

import pytest

pytest.importorskip("scipy")
pytest.importorskip("zarr")
pytest.importorskip("duckdb")

from spacr import store, store_seal
from tests import reader_entry_points as readers
from tests import test_a_rerun_trusts_nothing_a_killed_run_left as mask_run
from tests import test_ops_phenotype_run_v2 as ops_run
from tests import test_project_layout_v2_ops as ops_layout
from tests import test_v2_classic_mask_measure_writes_no_npy as classic_run
from tests.test_store_seal import _build, _frame

yokogawa = classic_run.plate
fake_cellpose = classic_run.fake_cellpose
models = ops_run.models

KINDS = ("classic", "classic_sealed", "ops_unsealed", "ops_sealed", "ops_reorganized")

SMALL = dict(cell_min_size=0, nucleus_min_size=0, cytoplasm_min_size=0, cytoplasm=True,
             save_png=True, crop_mode=["cell", "nucleus"])


def _store(project):
    return os.path.join(str(project), "measurements")


@pytest.fixture
def project(request, tmp_path, yokogawa, fake_cellpose, models):
    """One project of ``KINDS``, freshly run."""
    kind = request.param
    if kind.startswith("classic"):
        root = tmp_path / "classic"
        shutil.copytree(yokogawa, root)
        classic_run._mask(root, "v2")
        classic_run._measure(root, **SMALL)
    else:
        layout = "v1" if kind == "ops_reorganized" else "v2"
        root = ops_layout._run(tmp_path / "ops", layout, save_png=False)
        if kind == "ops_reorganized":
            from spacr.project_layout import reorganize

            request.node.crops = readers.crop_digest(str(root))
            reorganize(root, dry_run=False)
    if kind.endswith("_sealed"):
        store_seal.seal(_store(root))
        assert store_seal.is_sealed(_store(root))
    if kind.endswith("_unsealed"):
        store_seal.unseal(_store(root))
        assert not store_seal.is_sealed(_store(root))
    yield kind, root
    readers.forget()


def _expected(kind):
    return readers.NOT_FROM_SEALING["ops" if kind.startswith("ops") else "classic"]


@pytest.mark.usefixtures("project_moves_on")
@pytest.mark.parametrize("project", KINDS, indirect=True)
def test_every_reader_opens_the_project_without_and_with_labels(project, tmp_path, request):
    """Both passes give exactly the failures an unsealed project has."""
    kind, root = project
    sealed = store_seal.is_sealed(_store(root))
    for labelled in (False, True):
        if labelled:
            assert readers.label(str(root)) == 8
        found = readers.failures(root, tmp_path, labelled)
        expected = _expected(kind)
        assert sorted(found) == sorted(expected), (labelled, found)
        for name, text in expected.items():
            assert text in found[name]
        assert store_seal.is_sealed(_store(root)) == sealed
    if kind == "ops_reorganized":
        assert readers.crop_digest(str(root)) == request.node.crops


def _declared(tmp_path, order):
    root = str(tmp_path / order)
    for number, well in enumerate(("A1", "B2", "A10")):
        store.write_table(root, "cells", _frame(number, wells_offset=100 * number),
                          plate="p1", well=well)
    store.register(root)
    if order == "seal_first":
        store_seal.seal(root)
    store.ensure_columns(root, "cells", {"annotate": "INTEGER"})
    if order == "label_first":
        store_seal.seal(root)
    return root


@pytest.mark.parametrize("order", ["seal_first", "label_first"])
def test_a_declared_label_column_and_a_seal_in_either_order(tmp_path, order):
    """A store that already holds edits/columns.jsonl opens again without a repair."""
    root = _declared(tmp_path, order)
    with store.open(root) as handle:
        assert int(handle.sql("SELECT count(*) AS n FROM cells_labeled")["n"][0]) == 150
        assert "annotate" in handle.sql("SELECT * FROM cells_labeled LIMIT 1")


@pytest.mark.parametrize("sealed", [False, True])
def test_the_labelled_copy_of_a_crop_table_is_never_stored(tmp_path, sealed):
    """A write through the SQL session of a labelled project leaves no helper table,
    and a project in which 1.6.0.0 or 1.6.0.1 left one opens (both failed before)."""
    from spacr import measurement_store as ms

    import pandas as pd

    root = str(tmp_path / "measurements")
    db = os.path.join(root, "measurements.db")
    crops = pd.DataFrame({"png_path": [f"/p/plate1_A01_1_{i}.png" for i in range(4)],
                          "file_name": [f"plate1_A01_1_{i}.png" for i in range(4)],
                          "prcfo": [f"plate1_r1_c1_f1_o{i}" for i in range(4)]})
    ms.ensure_store(db)
    ms.append(db, "png_list", crops)
    store.ensure_columns(root, "png_list", {"annotate": "INTEGER"})
    if sealed:
        store_seal.seal(root)
    for number in range(2):
        connection = ms.connect(db)
        connection.execute(f"CREATE TABLE notes{number} AS SELECT 1 AS a")
        connection.commit()
        connection.close()
        ms.forget_sessions()
    with store.open(root) as handle:
        assert not [t for t in handle.tables() if t.startswith("__")]
        left = handle.sql("SELECT * FROM png_list")
    store.write_table(root, "__labeled_png_list", left.drop(columns=["plate", "well"]),
                      plate="plate1", well="A1")
    store.register(root)
    connection = ms.connect(db, readonly=True)
    names = {r[0] for r in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
    assert "png_list" in names and not [n for n in names if n.startswith("__")]
    assert len(connection.execute("SELECT annotate FROM png_list").fetchall()) == 4
    connection.close()
    ms.forget_sessions()


def test_an_open_sql_session_reads_on_after_another_run_wrote_the_store(tmp_path):
    """A sealed table rewritten and sealed again between two statements of one connection."""
    from spacr import measurement_store as ms
    root = str(tmp_path / "measurements")
    _build(root)
    store_seal.seal(root)
    connection = ms.connect(os.path.join(root, "measurements.db"), readonly=True)
    assert connection.execute("SELECT count(*) FROM cells").fetchall() == [(150,)]
    store.write_table(root, "cells", _frame(7), plate="p1", well="C3")
    store.register(root)
    assert connection.execute("SELECT count(*) FROM cells").fetchall() == [(200,)]
    store_seal.seal(root)
    assert connection.execute("SELECT count(*) FROM cells").fetchall() == [(200,)]
    connection.close()
    ms.forget_sessions()


def test_a_session_made_while_another_run_unseals_is_made_again(tmp_path, monkeypatch):
    """The sealed tables are gone between its reading of the catalog and its first query."""
    from spacr import measurement_store as ms

    root = str(tmp_path / "measurements")
    _build(root)
    store_seal.seal(root)
    asked = store_seal.is_sealed
    calls = []

    def once(project):
        if not calls:
            calls.append(1)
            store_seal.unseal(root)
        return asked(project)

    monkeypatch.setattr(store_seal, "is_sealed", once)
    connection = ms.connect(os.path.join(root, "measurements.db"), readonly=True)
    assert calls and connection.execute("SELECT count(*) FROM cells").fetchall() == [(150,)]
    connection.close()
    ms.forget_sessions()


def test_a_writer_waits_for_a_reader_on_another_thread(tmp_path):
    """A read of a sealed store in progress no longer stops a write in the same process."""
    import threading
    import time

    root = str(tmp_path / "measurements")
    _build(root)
    store_seal.seal(root)
    with store.open(root) as handle:
        reading = threading.Event()

        def read():
            with handle._sealed_read():
                reading.set()
                time.sleep(1.0)

        thread = threading.Thread(target=read)
        thread.start()
        reading.wait()
        store.write_table(root, "cells", _frame(7), plate="p1", well="C3")
        store.register(root)
        thread.join()
        assert handle.count("cells", "object_key >= 0") == 200


@pytest.mark.parametrize("sealed", [False, True])
def test_the_key_lookup_is_exact_and_refuses_shared_keys_in_a_sealed_store(tmp_path, sealed):
    """store._base_keys of items 1259 and 1261 together: keys of well W1, beyond 2**53,
    beside a missing one, come back whole; two rows with one key are refused."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    from spacr.ops_run_infra import integer_cell_key

    keys = [int(k) for k in integer_cell_key(23, 1, 4, np.arange(33, 41))]
    assert min(keys) > 2 ** 53
    roots = {}
    for name, held in (("exact", keys), ("shared", [keys[0], *keys[:-1]])):
        root = roots[name] = str(tmp_path / name)
        store.write_table(root, "cell", pa.table({
            "object_key": pa.array(held, pa.int64()),
            "parent_cell_key": pa.array([None, *held[1:]], pa.int64()),
            "crop_name": [f"c{i}" for i in range(8)]}),
            plate="P1", well="W1", key_columns=("object_key",))
        store.register(root)
        if sealed:
            store_seal.seal(root)
        assert store_seal.is_sealed(root) is sealed
    names = ["c0", "c3", "c7"]
    found = store._base_keys(roots["exact"], "cell", "crop_name", names,
                             want=["object_key", "parent_cell_key"]).sort_values("crop_name")
    assert found["object_key"].tolist() == [keys[0], keys[3], keys[7]]
    assert found["parent_cell_key"].tolist()[1:] == [keys[3], keys[7]]
    assert pd.isna(found["parent_cell_key"].iloc[0])
    by_key = store._base_keys(roots["exact"], "cell", "object_key", [keys[3]], want=["crop_name"])
    assert by_key["crop_name"].tolist() == ["c3"]
    assert store._base_keys(roots["exact"], "cell", "crop_name", [], want=["object_key"]).empty
    with pytest.raises(store.StoreError, match="cannot be matched by object_key"):
        store._base_keys(roots["shared"], "cell", "crop_name", names, want=["object_key"])
    assert store_seal.is_sealed(roots["exact"]) is sealed
