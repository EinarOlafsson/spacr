"""Item 1331: whether a field has one file or several is shown by evidence, not guessed.

A well with NO stored ``ops_phenotype_registration`` rows is either a well whose
registration never ran (the fault of item 1323) or a well stored from ONE file
per field, which writes no row and is complete as it is. Item 1323 first guessed
from the channel count and refused legitimate one-file wells; it then asked only
whether a SECOND ACQUISITION was declared, which leaves out a real layout: a
single acquisition split over several files, as on Funk plates A and D (two
files per field, A594 and AF750, no second acquisition). Such a well with all
rows gone would have been measured unaligned again.

``_ph_pairs_evidence`` answers from evidence instead, cheapest first: a declared
second acquisition, rows of another well of the same plate, a registration
digest beside this well's masks, and the inventory of one field in
``phenotype_source``. Where nothing shows it, the run measures the well and says
so once, and ``spacr store check-registration`` names it as ``no_rows_unproven``.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from spacr.ops_store import write_table                                        # noqa: E402

PLATE = "plate_a_like"
TABLE = ops_engine._PH_REGISTER_TABLE
#: The layout of Funk plates A and D: two files to a field, both of the one
#: acquisition, so no ops_ph_secondary_channels and no ops_ph_acquisitions.
CHANNELS = ["DAPI", "A594", "AF750"]
SITES = [0, 1]


def _settings(root, **extra):
    """Run settings in the one-acquisition, several-files layout."""
    return ops_engine.ops_defaults({
        "dst_root": str(root), "plate": PLATE, "ops_ph_channels": ",".join(CHANNELS),
        "ops_ph_register_files": "ncc", "ops_flatfield": "none", **extra})


def _placed(db, wells):
    """``ops_phenotype`` rows, so the wells have fields at all."""
    write_table(db, "ops_phenotype", pd.DataFrame([
        {"plate": PLATE, "well": well, "site": site, "centre_y": 0.0, "centre_x": 0.0,
         "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0, "offset_y": 0.0, "offset_x": 0.0,
         "field_height": 8, "field_width": 8, "transform_source": "anchor", "refined": 0}
        for well in wells for site in SITES]))


def _registered(db, well):
    """Registration rows of one well, two files to a field."""
    rows = [{"plate": PLATE, "well": well, "site": site, "token": token,
             "target_token": "DAPI", "source": token, "target": "DAPI", "route": "direct",
             "method": "bandpass", "raw_dy": 1.0, "raw_dx": 1.0, "dy": 1.0, "dx": 1.0,
             "rule": "bandpass_ncc>=0.3", "accepted": 1}
            for site in SITES for token in ("A594", "AF750")]
    write_table(db, TABLE, pd.DataFrame(rows))


def _tiles(root, well, files_per_field):
    """A phenotype_source folder with that many files to a field."""
    import tifffile

    folder = root / f"tiles_{well}_{files_per_field}"
    folder.mkdir(parents=True, exist_ok=True)
    image = np.zeros((8, 8), np.uint16)
    # The naming of the item 1212 harness: <mag>_<stains>_<well>_<file>_Site-<n>.tif.
    for site in SITES:
        names = ["DAPI-A594-AF750"] if files_per_field == 1 else ["DAPI", "A594"]
        for name in names:
            tifffile.imwrite(folder / f"20X_DAPI-A594-AF750_{well}_{name}_Site-{site}.tif", image)
    return str(folder)


def _ask(db, well, settings, destination=None):
    """Ask what the project shows about the well's file layout."""
    return ops_engine._ph_pairs_evidence(db, PLATE, well, settings, destination)


def test_another_well_of_the_plate_shows_the_layout_has_pairs(tmp_path):
    """Master's case 1: two wells of the plate-A layout, one well's rows deleted.

    The well with no rows is held back, because the other well of the same
    plate proves the layout registers files.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1", "A2"])
    _registered(db, "A2")
    settings = _settings(run)
    pairs, shown = _ask(db, "A1", settings)
    assert pairs is True
    assert "A2" in shown and "same plate" in shown
    fields, why, hold = ops_engine._ph_registration_gap(None, SITES, settings, (pairs, shown))
    assert hold is True and fields == SITES
    assert "no registration of the well is stored" in why and "A2" in why


def test_the_tiles_show_several_files_to_a_field(tmp_path):
    """Master's case 2: one well only, and its tiles are there.

    The inventory of a field is asked of phenotype_source. Two files to a
    field means a registration is owed, so the well is held back and the run
    reads and registers the tiles.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    settings = _settings(run, phenotype_source=_tiles(tmp_path, "A1", 2))
    pairs, shown = _ask(db, "A1", settings, str(run))
    assert pairs is True
    assert "phenotype_source" in shown or "files" in shown
    assert ops_engine._ph_registration_gap(None, SITES, settings, (pairs, shown))[2] is True


def test_the_tiles_show_one_file_to_a_field(tmp_path):
    """One file to a field: no row was ever going to be written, so the well is served."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    settings = _settings(run, phenotype_source=_tiles(tmp_path, "A1", 1))
    pairs, _shown = _ask(db, "A1", settings, str(run))
    assert pairs is False
    assert ops_engine._ph_registration_gap(None, SITES, settings, (pairs, "")) == ([], "", False)


def test_nothing_shows_it_so_the_well_is_measured_and_said(tmp_path):
    """Master's case 3: one well, no rows anywhere, and the tiles are gone."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    settings = _settings(run)
    pairs, shown = _ask(db, "A1", settings, str(run))
    assert pairs is None and shown == ""
    fields, why, hold = ops_engine._ph_registration_gap(None, SITES, settings, (pairs, shown))
    assert hold is False and fields == []
    assert why == ops_engine._PH_PAIRS_UNKNOWN
    assert "nothing in the project shows whether this well was imaged in one file" in why


def test_a_digest_in_the_masks_shows_the_well_was_registered(tmp_path):
    """A recorded digest other than 'none' proves this well was read with transforms."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    masks = os.path.join(ops_engine._well_dir(str(run), "A1"), "phenotype_masks")
    os.makedirs(masks, exist_ok=True)
    with open(os.path.join(masks, ops_engine._PH_DIGEST_FILE), "w", encoding="utf-8") as handle:
        json.dump({"0": "abcdef0123456789"}, handle)
    pairs, shown = _ask(db, "A1", _settings(run), str(run))
    assert pairs is True
    assert "registration digest" in shown


def test_a_digest_of_none_does_not_show_pairs(tmp_path):
    """'none' says the field was read WITHOUT transforms, which proves nothing here (item 1325)."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    masks = os.path.join(ops_engine._well_dir(str(run), "A1"), "phenotype_masks")
    os.makedirs(masks, exist_ok=True)
    with open(os.path.join(masks, ops_engine._PH_DIGEST_FILE), "w", encoding="utf-8") as handle:
        json.dump({"0": ops_engine._PH_NO_TRANSFORMS}, handle)
    assert _ask(db, "A1", _settings(run), str(run))[0] is None


def test_a_declared_second_acquisition_is_enough_on_its_own(tmp_path):
    """The cheapest evidence, and the only one the settings can give."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    settings = _settings(run, ops_ph_secondary_channels="A594,AF750")
    pairs, shown = _ask(db, "A1", settings)
    assert pairs is True
    assert shown == "the settings declare a second acquisition"


def test_the_evidence_reads_no_plane(tmp_path):
    """The tile folder is used to decide whether a registration is OWED, not to read pixels.

    That is why a project served from its store still gives the same values:
    the answer changes which route the run takes, never what a plane holds.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _placed(db, ["A1"])
    settings = _settings(run, phenotype_source=_tiles(tmp_path, "A1", 2))
    opened = []
    import tifffile

    real = tifffile.TiffFile

    class Watched(real):
        """A TiffFile that records that it was opened."""

        def __init__(self, *args, **rest):
            opened.append(args[0] if args else None)
            super().__init__(*args, **rest)

    tifffile.TiffFile = Watched
    try:
        assert _ask(db, "A1", settings, str(run))[0] is True
    finally:
        tifffile.TiffFile = real
    assert opened == [], opened
