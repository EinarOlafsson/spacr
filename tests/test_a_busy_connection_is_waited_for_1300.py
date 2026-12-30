"""Item 1300: a read or a close of a store waits for a connection that is busy for a moment.

Six threads that read one shared store failed about once in some thousand rounds:
DuckDB 2 refuses a call on a connection that another call holds, and Python can
free an earlier result of a connection on any thread.
"""
from __future__ import annotations

import pytest

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

from spacr import store
from tests.test_store_browse_paths_1191 import project  # noqa: F401  (fixture)


class ResourceInUseException(Exception):
    """The error of DuckDB 2, by its name: older versions do not have it."""


class _Busy:
    """A connection that refuses the first ``times`` calls of each kind."""

    def __init__(self, real, times):
        self.real, self.times, self.asked = real, times, {}

    def _call(self, name, *args):
        self.asked[name] = self.asked.get(name, 0) + 1
        if self.asked[name] <= self.times:
            raise ResourceInUseException("connection is busy with another call")
        return getattr(self.real, name)(*args)

    def close(self):
        return self._call("close")

    def sql(self, *args, **kwargs):
        self.asked["sql"] = self.asked.get("sql", 0) + 1
        if self.asked["sql"] <= self.times:
            raise ResourceInUseException("connection is busy with another call")
        return self.real.sql(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.real, name)


def test_a_reader_reads_and_closes_on_a_connection_that_is_busy_at_first(project):  # noqa: F811
    with store.open(project) as opened:
        twin = store.fork(opened)
        twin._duck = busy = _Busy(twin._duck, 3)
        expected = opened.sql("SELECT count(*) AS n FROM cell")
        assert twin.sql("SELECT count(*) AS n FROM cell").equals(expected)
        twin.close()
    assert busy.asked == {"sql": 4, "close": 4} and twin._duck is None


def test_other_errors_are_not_repeated_and_waiting_ends(monkeypatch):
    calls = []

    def wrong():
        calls.append(1)
        raise ValueError("no such column")

    with pytest.raises(ValueError, match="no such column"):
        store._when_free(wrong)
    assert len(calls) == 1
    monkeypatch.setattr(store, "_BUSY_TRIES", 3)
    monkeypatch.setattr(store, "_BUSY_PAUSE", 0)
    busy = _Busy(None, 10)
    with pytest.raises(ResourceInUseException):
        store._when_free(busy.close)
    assert busy.asked == {"close": 3}
