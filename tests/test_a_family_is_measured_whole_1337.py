"""Item 1337: a recomputed feature family is measured whole, not only its first block.

A family of :data:`spacr.store_inf_repair.FEATURE_FAMILIES` can need several
measuring blocks. ``colocalisation`` needs four and ``correlation`` three.
Until this item the recompute switched on the FIRST block of each family only,
and only for a family the project held no column of, so a project measured with
the first block kept a part of the family for ever and called it current: on a
PERISCOPE plate of six wells the nine coefficients of ``colocalisation_otsu``
and the channel-pair ``correlation`` of the ``funk`` block, 300 columns, were
missing after a recompute that named both families and reported complete.

A plate measured with one block of the family is the fixture here: the
recompute has to add what the other blocks write, leave Costes off, and give
the values a plate measured with those blocks from the start gives.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import measure
from spacr import store_inf_repair as sir
from tests.test_recompute_families_1255 import _classic_plate, _run, _tables

SPACR_TEST_LAYOUT = "v1"

OTSU = ("lstsq_slope_ij", "lstsq_slope_ji", "raw_overlap", "raw_k1", "raw_k2",
        "otsu_m1", "otsu_m2", "otsu_rwc1", "otsu_rwc2")


def _named(tables, part):
    """Every column of the object tables whose name holds ``part``."""
    return sorted({c for name, table in tables.items() for c in table
                   if part in c and name in ("cell", "nucleus", "cytoplasm",
                                             "pathogen", "organelle")})


@pytest.fixture
def part_of_a_family(tmp_path):
    """A sealed Measure plate with the first block of colocalisation and none of the others."""
    return _classic_plate(tmp_path, profile_features=["colocalisation"])


def test_a_family_held_in_part_gains_what_its_other_blocks_write(part_of_a_family, tmp_path):
    """The Otsu coefficients arrive, Costes does not, and the values equal a plate measured with them."""
    before = _tables(part_of_a_family)
    assert _named(before, "_icq"), "the fixture has to hold the first block of the family"
    for part in OTSU:
        assert not _named(before, part), part

    report = _run(part_of_a_family, ["colocalisation"])
    assert report["state"] == "complete"
    added = sorted(report["added"])
    assert added and {sir.family_of(c) for c in added} == {"colocalisation"}
    for part in OTSU:
        assert [c for c in added if part in c], part
    assert not [c for c in added if "costes" in c]

    after = _tables(part_of_a_family)
    with_block = _tables(_classic_plate(
        tmp_path / "from the start",
        profile_features=["colocalisation", "colocalisation_extra",
                          "colocalisation_otsu"]))
    compared = 0
    for column in added:
        table = next(n for n, t in after.items() if column in t)
        if column not in with_block[table]:
            continue
        compared += 1
        np.testing.assert_allclose(
            after[table][column].to_numpy(float),
            with_block[table][column].to_numpy(float), rtol=1e-6, err_msg=column)
    assert compared == len(added), sorted(set(added) - {
        c for t in with_block.values() for c in t})


def test_the_columns_the_family_already_held_keep_their_values(part_of_a_family):
    """Adding the rest of a family does not move the part that was there."""
    before = _tables(part_of_a_family)
    standing = [c for c in _named(before, "_icq") + _named(before, "_rwc1")
                if "otsu" not in c]
    assert standing
    _run(part_of_a_family, ["colocalisation"])
    after = _tables(part_of_a_family)
    for column in standing:
        table = next(n for n, t in before.items() if column in t)
        np.testing.assert_allclose(after[table][column].to_numpy(float),
                                   before[table][column].to_numpy(float),
                                   rtol=1e-6, err_msg=column)


def test_a_family_that_is_whole_gains_nothing(part_of_a_family):
    """A second recompute of the same family adds no column."""
    _run(part_of_a_family, ["colocalisation"])
    again = _run(part_of_a_family, ["colocalisation"])
    assert again["state"] == "complete"
    assert not again["added"]


def test_every_block_a_family_needs_is_switched_on_and_costes_stays_off():
    """The settings a recompute writes name every block of the family but Costes."""
    for name in ("colocalisation", "correlation", "shape_extended", "mass_displacement"):
        needs = sir.FEATURE_FAMILIES[name]["needs"]
        assert len(needs) > 1, name
        written = sir._with_blocks("ops", {}, needs)
        chosen = set(written.get("ops_ph_profile_features") or ())
        switched = {k for k, v in written.items() if v is True}
        for block in needs:
            if block == "colocalisation_costes":
                assert block not in chosen
                continue
            setting = measure._BLOCK_SETTINGS["ops"].get(block)
            assert block in chosen or (setting and setting in switched), (name, block)
