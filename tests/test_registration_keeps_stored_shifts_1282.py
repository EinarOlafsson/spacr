"""Item 1282: a registration that can read no file does not replace the stored transforms.

The raw tiles of a finished run were deleted, and their folder still listed
every name as a broken link. The crop phase registered the channels anew,
read nothing, stored an empty table and ended with success.
"""
import os

import pandas as pd
import pytest

from spacr import ops_engine
from tests.test_ops_file_registration_1212 import PLATE, SETTINGS, _one_acquisition, _table

pytest.importorskip("pyarrow")
#: Settings under which the stored rows are not taken over, so that the registration runs again.
OTHER = {**SETTINGS, "ops_ph_register_min_ncc_bandpass": 0.12}


def _break(index, sites=None, tokens=None):
    """The files of the fields as links to nowhere; every name stays."""
    for site, files in index[1].items():
        for token, path in files.items():
            if (sites is None or site in sites) and (tokens is None or token in tokens) and not os.path.islink(path):
                os.remove(path)
                os.symlink(path + ".deleted", path)


def _case(tmp_path):
    db, index = _one_acquisition(tmp_path)[:2]
    ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
    return db, index, _table(db)


def test_readable_files_are_registered_again(tmp_path):
    db, index, before = _case(tmp_path)
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", index, OTHER)
    assert "resumed" not in report and len(_table(db)) == len(before)


@pytest.mark.parametrize("sites, tokens", [
    (None, None), ("one", None), (None, {"A594"}), ("one", {"A594"}), (None, {"DAPI-GFP"})])
def test_broken_links_do_not_replace_the_stored_rows(tmp_path, sites, tokens):
    """All files, one field, or one file of each field gone: a deleted folder, or a network drive that drops out midway."""
    db, index, before = _case(tmp_path)
    _break(index, None if sites is None else {min(index[1])}, tokens)
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="stored registration is kept"):
        ops_engine._ph_register_well_files(db, PLATE, "A1", index, OTHER)
    pd.testing.assert_frame_equal(_table(db), before)


def test_a_first_registration_that_reads_nothing_is_no_success(tmp_path):
    db, index = _one_acquisition(tmp_path)[:2]
    _break(index)
    with pytest.raises(ops_engine.PhenotypeRegistrationError, match="could not be read"):
        ops_engine._ph_register_well_files(db, PLATE, "A1", index, SETTINGS)
