"""Item 1149: opening a store validates no table until it is queried."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

import pyarrow.parquet as pq

from spacr import store


def _frame(n=20, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "object_key": np.arange(n, dtype=np.int64),
        "f0": rng.normal(size=n).astype(np.float32)})


@pytest.fixture
def project(tmp_path):
    root = str(tmp_path)
    for name in ("good", "broken"):
        store.write_table(root, name, _frame(), plate="P1", well="A1",
                          sort_by=("object_key",),
                          key_columns=("object_key",))
    store.register(root)
    return root


def _broken_part(root):
    folder = os.path.join(root, "tables", "broken")
    for base, _d, files in os.walk(folder):
        for name in files:
            if name.endswith(".parquet"):
                return os.path.join(base, name)
    raise AssertionError("no part")


def test_open_succeeds_with_a_missing_file_in_an_untouched_table(project):
    os.remove(_broken_part(project))
    with store.open(project) as opened:
        assert opened.count("good") == 20
        assert len(opened.query(table="good")) == 20


def test_querying_the_broken_table_raises_the_existing_error(project):
    os.remove(_broken_part(project))
    with store.open(project) as opened:
        with pytest.raises(store.StoreError, match="missing"):
            opened.query(table="broken")
        with pytest.raises(store.StoreError, match="missing"):
            opened.sql("SELECT count(*) FROM broken")


def test_verify_still_reports_the_missing_file(project):
    os.remove(_broken_part(project))
    with store.open(project) as opened:
        with pytest.raises(store.StoreError, match="is missing"):
            opened.verify()
    with pytest.raises(store.StoreError, match="missing"):
        store.open(project, verify="full")


def test_open_reads_no_footer_of_an_untouched_table(project, monkeypatch):
    seen = []
    real = pq.ParquetFile
    monkeypatch.setattr(pq, "ParquetFile",
                        lambda path, *a, **k: seen.append(str(path))
                        or real(path, *a, **k))
    calls = []
    real_source = store._source
    monkeypatch.setattr(store, "_source",
                        lambda paths, **k: calls.append(list(paths))
                        or real_source(paths, **k))
    with store.open(project) as opened:
        assert calls == [] and seen == []
        opened.count("good")
        assert calls
        assert not any("tables/broken" in p for c in calls for p in c)


def test_a_registered_table_named_like_an_edit_view_is_built_on_first_query(tmp_path):
    """A watch collection registers ``<table>_labeled`` as a table of its own; it reads lazily too."""
    root = str(tmp_path)
    for name in ("crops", "crops_labeled"):
        store.write_table(root, name, _frame(n=5), plate="P1", well="A1",
                          sort_by=("object_key",), key_columns=("object_key",))
    store.register(root)
    with store.open(root) as opened:
        assert "crops_labeled" in opened.tables()
        assert len(opened.query(table="crops_labeled")) == 5
        assert len(opened.query(table="crops")) == 5
