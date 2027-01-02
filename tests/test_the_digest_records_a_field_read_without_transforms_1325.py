"""Item 1325: a field segmented without transforms records that, instead of nothing.

``registration_digest.json`` beside a well's masks says which transforms each
field was segmented with, and :func:`spacr.ops_engine._ph_digest_check` refuses
to measure masks made under other transforms than the run now reads. A field
read WITHOUT transforms used to leave no entry, and the check measures a field
with no entry, so a well segmented unregistered and then measured under a
registration passed through both. That is the state in which item 1323 could
not be seen at all.

These tests work on the digest functions directly: the record and the check are
a pair, and what matters is that the pair now says 'none' rather than nothing.
"""
from __future__ import annotations

import json
import os

import pytest

from spacr import ops_engine


def _digests(folder):
    """The recorded ``site -> digest`` of a mask folder."""
    with open(os.path.join(folder, ops_engine._PH_DIGEST_FILE), encoding="utf-8") as handle:
        return json.load(handle)


def _with_shift(dy, dx):
    """A read spec of one field moved by whole pixels."""
    return {"channels": ["A594"], "dy": dy, "dx": dx}


def test_a_field_read_without_transforms_records_none(tmp_path):
    """The entry is written, so a later run has something to compare against."""
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: None, 1: {}, 2: _with_shift(3, 4)})
    recorded = _digests(folder)
    assert recorded["0"] == ops_engine._PH_NO_TRANSFORMS
    assert recorded["1"] == ops_engine._PH_NO_TRANSFORMS
    assert recorded["2"] not in (None, ops_engine._PH_NO_TRANSFORMS)
    assert len(recorded) == 3


def test_measuring_an_unregistered_field_under_a_registration_is_refused(tmp_path):
    """The fault of item 1323, caught one step later.

    The masks were segmented with no transforms; the run that measures them
    reads the field with a shift. Until this item there was no entry to
    compare, and the field was measured.
    """
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: None})
    with pytest.raises(ValueError) as refused:
        ops_engine._ph_digest_check(folder, "A1", {0: _with_shift(3, 4)})
    said = str(refused.value)
    assert "digest none" in said
    assert "run ph_segment for the well again" in said


def test_an_unregistered_field_measured_unregistered_is_served(tmp_path):
    """The entry does not refuse a run that reads the field as it was segmented.

    Both fields were segmented with no transform, so both are served: the check
    returns nothing, and the recorded entries are unchanged by being read.
    """
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: None, 1: None})
    before = dict(ops_engine._ph_digests(folder))
    assert ops_engine._ph_digest_check(folder, "A1", {0: None, 1: {}}) is None
    assert ops_engine._ph_digests(folder) == before
    assert set(before) == {"0", "1"}
    assert set(before.values()) == {ops_engine._PH_NO_TRANSFORMS}


def test_a_registered_field_measured_unregistered_is_refused(tmp_path):
    """The other direction was always caught, and still is."""
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: _with_shift(3, 4)})
    with pytest.raises(ValueError) as refused:
        ops_engine._ph_digest_check(folder, "A1", {0: None})
    assert "have digest none" in str(refused.value)


def test_a_field_with_no_entry_at_all_is_still_measured_and_said(tmp_path, capsys):
    """A well segmented before this item keeps its entry missing, and is named.

    Those wells are the third state ``spacr store check-registration`` reports
    (item 1324): nothing proves either way what they were segmented with.
    """
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: _with_shift(3, 4)})
    ops_engine._ph_digest_check(folder, "A1", {0: _with_shift(3, 4), 7: _with_shift(1, 1)})
    said = capsys.readouterr().out
    assert "1 fields have no registration digest" in said
    assert "measured without the transform check" in said


def test_the_record_keeps_what_an_earlier_segment_wrote(tmp_path):
    """Segmenting more fields adds to the record rather than replacing it."""
    folder = str(tmp_path)
    ops_engine._ph_digest_record(folder, {0: _with_shift(3, 4)})
    ops_engine._ph_digest_record(folder, {1: None})
    recorded = _digests(folder)
    assert set(recorded) == {"0", "1"}
    assert recorded["1"] == ops_engine._PH_NO_TRANSFORMS
