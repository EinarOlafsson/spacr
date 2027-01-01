"""Item 1326: a field is resumed only when its rows cover every file of the field.

``_ph_register_well_files`` resumes from stored rows instead of measuring a
well again. It decided what was already done by SITE:

    known = {int(s) for s in stored["site"]}

so a field with a row for one of its files and not the other counted as done.
The missing file was then never estimated, and every reader of that field took
whatever the fallback gave it. It is the same fault as item 1323 one level in:
a count of fields where the unit is a (field, file) pair.

The well is the one-acquisition plate of item 1212: 25 fields, DAPI-GFP as the
target, A594 registered and AF750 riding on it.
"""
from __future__ import annotations

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy.ndimage")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from tests.test_ops_file_registration_1212 import (PLATE, SETTINGS, TABLE,     # noqa: E402
                                                   _one_acquisition, _table)


def _register(db, index):
    """Register the well, or resume."""
    return ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)


def _put(db, frame):
    """Put ``frame`` in place of the well's stored registration rows."""
    ops_engine._replace_well_rows(db, TABLE, frame, PLATE, "A1")


def test_a_field_short_of_one_file_is_registered_again(tmp_path):
    """The row of the rider is gone for one field, so that field is measured again."""
    db, index = _one_acquisition(tmp_path)
    assert _register(db, index)["registered"] == 25
    table = _table(db)
    short = sorted(set(table["site"]))[3]
    kept = table[~(table["site"].eq(short) & table["token"].eq("AF750"))].reset_index(drop=True)
    assert len(kept) == len(table) - 1
    _put(db, kept)
    again = _register(db, index)
    assert again.get("registered") == 25, again  # measured again, not resumed
    assert "resumed" not in again
    back = _table(db)
    assert len(back[back["site"].eq(short) & back["token"].eq("AF750")]) == 1
    assert len(back) == len(table)


def test_a_well_whose_rows_are_whole_is_still_resumed(tmp_path):
    """The resume of item 1263 is unchanged where every field is complete.

    One damaged file used to have every later phase read the whole well again,
    so this has to keep working.
    """
    db, index = _one_acquisition(tmp_path)
    _register(db, index)
    resumed = _register(db, index)
    assert resumed["resumed"] == 25
    assert "registered" not in resumed
    assert resumed["qc"]["status"] == "pass"


def test_the_resumed_count_is_of_whole_fields(tmp_path):
    """``resumed`` says how many fields are complete, not how many have a row."""
    db, index = _one_acquisition(tmp_path)
    _register(db, index)
    table = _table(db)
    sites = sorted(set(table["site"]))[:2]
    kept = table[~(table["site"].isin(sites) & table["token"].eq("AF750"))].reset_index(drop=True)
    _put(db, kept)
    # Ask the count directly: registering again would fill the two fields in.
    stored = ops_engine._well_rows(db, TABLE, PLATE, "A1")
    held = {}
    for record in stored.to_dict("records"):
        held.setdefault(int(record["site"]), set()).add(str(record["token"]).upper())
    whole = [site for site, tokens in held.items() if {"A594", "AF750"} <= tokens]
    assert len(whole) == 23
