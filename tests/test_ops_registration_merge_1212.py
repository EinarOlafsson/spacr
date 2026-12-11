"""Item 1212 merge: the file tokens the registration writes are the tokens the reader maps back to files.

Funk plate B on disk (a DAPI-GFP stack and an A594 file in the first
acquisition; an A594 file and an AF750 file in the second, ``register_on``
A594), indexed by ``_ph_acquisition_index``. The rows
``_ph_register_well_files`` writes name exactly the index's non-target tokens;
``_ph_field_reads`` with the site's files gives each channel the transform
of the file it is read from, so AF750 (its own file, riding the second
A594 file) gets the rider row's transform. With the acquisition order
reversed (item 1201h S1) the first acquisition's A594 file is ``A594@0``
and the same holds.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
tifffile = pytest.importorskip("tifffile")

from spacr import ops_engine
from tests.test_ops_file_registration_1212 import (
    FIELD, OFFSET_A594, PLATE, ROTATION, SETTINGS, TRANSLATION, _a594, _centres,
    _dapi, _nuclei, _rows, _table)

PRIMARY, SECOND = "phenotype", "phenotype_af750"


def _plate_b(tmp_path):
    """The plate B layout as tiles under ``tmp_path``; returns the db."""
    rng = np.random.default_rng(21)
    nuclei, amplitude = _nuclei()
    moved_all = nuclei @ ROTATION.T + TRANSLATION
    first, second = tmp_path / PRIMARY, tmp_path / SECOND
    first.mkdir()
    second.mkdir()
    for site, centre in enumerate(_centres()):
        here = nuclei - centre + FIELD / 2.0
        there = moved_all - centre + FIELD / 2.0
        tifffile.imwrite(first / f"20X_B_A1_DAPI-GFP_Site-{site}.tif",
                         np.stack([_dapi(here, rng), _dapi(here, rng)]))
        tifffile.imwrite(first / f"20X_B_A1_A594_Site-{site}.tif",
                         _a594(here - OFFSET_A594, amplitude, rng, False))
        tifffile.imwrite(second / f"20X_B_A1_A594_Site-{site}.tif",
                         _a594(there, amplitude, rng, False))
        tifffile.imwrite(second / f"20X_B_A1_AF750_Site-{site}.tif",
                         rng.integers(100, 400, (FIELD, FIELD)).astype(np.uint16))
    db = str(tmp_path / "measurements.db")
    _rows(db, _centres())
    return db


def _settings(reversed_order):
    acquisitions = {PRIMARY: "DAPI,GFP,A594", SECOND: "AF750", "register_on": "A594"}
    if reversed_order:
        acquisitions["order"] = [SECOND, PRIMARY]
    return dict(SETTINGS, ops_ph_acquisitions=acquisitions,
                ops_ph_secondary_channels="AF750", ops_ph_register_files="ncc")


def _index(tmp_path, settings):
    acquisitions = ops_engine._ph_acquisitions(settings)
    index, _ignored = ops_engine._ph_acquisition_index(str(tmp_path), acquisitions)
    return index["A1"]


def _row_transform(row):
    """The transform of one ``ops_phenotype_registration`` row, as the reader builds it."""
    return ops_engine._ph_transform_record(
        float(row["dy"]), float(row["dx"]),
        ((float(row["m11"]), float(row["m12"])), (float(row["m21"]), float(row["m22"]))),
        1, route=str(row["route"]), method=str(row["method"]), stamp="table")


@pytest.mark.parametrize("reversed_order, second", [(False, "A594@1"), (True, "A594@0")])
def test_the_written_tokens_are_the_index_tokens_and_the_rider_reads_its_transform(
        tmp_path, reversed_order, second):
    db = _plate_b(tmp_path)
    settings = _settings(reversed_order)
    well = _index(tmp_path, settings)
    sites = well[next(iter(well))]
    assert sorted(sites[0]) == sorted(["A594", second, "AF750", "DAPI-GFP"])
    assert ops_engine._ph_secondary_pair(sites[0], ["AF750"]) == ("A594", second)
    inventory = ops_engine._ph_file_inventory(sites[0], ops_engine._ph_register_spec(settings))
    assert inventory["target"] == "DAPI-GFP"
    assert inventory["files"]["A594"]["set"] == "within"
    assert inventory["files"][second]["set"] == "cross"
    assert inventory["files"][second]["channel"] == "A594"
    assert inventory["files"]["AF750"]["rides"] == second
    report = ops_engine._ph_register_well_files(db, PLATE, "A1", well, settings)
    assert report["qc"]["status"] == "pass"
    table = _table(db)
    assert set(table["token"]) == {"A594", second, "AF750"}
    assert (table.query("token == 'AF750'")["route"] == f"rides:{second}").all()
    reads = ops_engine._ph_field_reads(db, PLATE, "A1", settings, sites)
    assert sorted(reads) == sorted(sites)
    rows = table.set_index(["site", "token"])
    plane = np.arange(FIELD * FIELD, dtype=np.float32).reshape(FIELD, FIELD)
    for site, files in sites.items():
        moves = ops_engine._ph_channel_map(reads[site], files)
        assert "DAPI" not in moves and "GFP" not in moves
        for channel, token in (("A594", "A594"), ("AF750", "AF750")):
            row = rows.loc[(site, token)]
            moved = moves[channel]
            assert (moved["dy"], moved["dx"]) == pytest.approx((row["dy"], row["dx"]))
            assert np.allclose(moved["m"], [[row["m11"], row["m12"]], [row["m21"], row["m22"]]])
        np.testing.assert_array_equal(
            ops_engine._ph_apply_transform(plane, moves["AF750"]),
            ops_engine._ph_apply_transform(plane, _row_transform(rows.loc[(site, second)])))
