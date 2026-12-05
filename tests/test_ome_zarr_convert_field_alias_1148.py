"""The converter reads the integer ``field`` item 1148 adds beside ``fieldID`` as the same key."""
from __future__ import annotations

import pytest

from spacr.ome_zarr_convert import _crop_row_key, _same_field


def _row(**extra):
    return {"plateID": "p1", "rowID": "r1", "columnID": "c1", **extra}


@pytest.mark.parametrize("row", [
    _row(fieldID="f1", field=1),
    _row(field=1, fieldID="f1"),
    _row(fieldID="f1", field="1"),
])
def test_field_and_field_id_naming_one_field_agree(row):
    assert _crop_row_key(row) == ("p1", "r1", "c1", "f1")


def test_field_and_field_id_naming_two_fields_still_conflict():
    with pytest.raises(ValueError, match="aliases conflict"):
        _crop_row_key(_row(fieldID="f1", field=2))


def test_only_an_agreeing_field_is_not_a_reserved_column():
    assert _same_field(1, "f1") and _same_field("f1", "f1")
    assert not _same_field(2, "f1") and not _same_field("x", "f1")
