"""Item 1196: the decode report lists an absent tile beside a truncated one, with its reason.

An absent tile (no file) never enters the index, so its source is None and
:func:`spacr.ops_engine._read_plane` was never asked about it: the cycle was
reported missing and the base called N, but ``unreadable`` held only the
truncated files. Now both are in ``unreadable`` as ``(path or label, reason)``
pairs, and the calls are the same either way.
"""
from __future__ import annotations

import pytest

pytest.importorskip("tifffile")
pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from spacr import ops_engine
from tests.test_the_ops_engine_decodes_what_a_field_can_give import (
    CODES, _field, _rings, _task)


def test_an_absent_and_a_truncated_tile_are_both_unreadable_with_their_reasons(
        tmp_path, monkeypatch):
    """Cycle 2 has no files, one cycle 3 file is cut short; both are listed."""
    monkeypatch.setattr(ops_engine, "_LIBRARY", frozenset(CODES))
    _field(tmp_path, 3, 4, _rings(), skip=(2,))
    cut = tmp_path / "c3" / "10X_c3_A1_CY3_Site-3.tif"
    cut.write_bytes(cut.read_bytes()[:200])
    task = _task(tmp_path, 3)
    task["cycles"] = [1, 2, 3, 4]
    task["planes"][2] = [None] * len(ops_engine._BASE_CHANNELS)
    task["channel_names"] = list(ops_engine._BASE_CHANNELS)

    result = ops_engine._decode_field(task)
    plain = ops_engine._decode_field({k: v for k, v in task.items() if k != "channel_names"})

    assert result["missing"] == [2, 3]
    assert [p for p, _ in result["unreadable"]] == [str(cut)]
    assert result["absent"] == [(f"c2 {name} Site-3", "absent")
                                for name in ops_engine._BASE_CHANNELS]
    merged = ops_engine._decode_unreadable([result])
    assert dict(merged)[str(cut)].startswith("raw_read_error: ")
    assert [r for _p, r in merged].count("absent") == 4
    assert result["skipped"] == plain["skipped"] == "2 usable cycles"
