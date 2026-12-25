"""labeled_crop_rows on stores without crop rows, or without the labeled view."""
import contextlib

import pandas as pd
import pytest

from spacr import measurement_store, store
from spacr.training_basis import labeled_crop_rows


class _FakeStore:
    def __init__(self, tables, labeled):
        self._tables, self._labeled = tables, labeled

    def tables(self):
        return list(self._tables)

    def query(self, table=None):
        if table == "ssCell_Crops_labeled" and not self._labeled:
            raise store._StoreAbsent("no labeled view")
        return pd.DataFrame({"object_key": [1, 2, 3],
                             "object_type": ["cell", "nucleus", "cell"]})


@pytest.fixture
def fake(monkeypatch):
    def use(tables, labeled):
        monkeypatch.setattr(measurement_store, "store_folder", lambda db: "/store")
        monkeypatch.setattr(store, "open", lambda folder: contextlib.nullcontext(
            _FakeStore(tables, labeled)))
    return use


def test_no_store_folder_gives_none(monkeypatch):
    monkeypatch.setattr(measurement_store, "store_folder", lambda db: None)
    assert labeled_crop_rows("/nowhere/measurements.db") is None


def test_a_store_without_crop_rows_gives_none(fake):
    fake(["cell"], labeled=True)
    assert labeled_crop_rows("/p/measurements.db") is None


def test_crop_rows_without_the_labeled_view_are_the_plain_rows(fake):
    fake(["ssCell_Crops"], labeled=False)
    assert labeled_crop_rows("/p/measurements.db", "cell")["object_key"].tolist() == [1, 3]


def test_the_labeled_view_is_used_when_present(fake):
    fake(["ssCell_Crops"], labeled=True)
    assert labeled_crop_rows("/p/measurements.db", "nucleus")["object_key"].tolist() == [2]
