"""Item 1333: a field owes registration rows only for the files it has.

The gate of items 1323 and 1328 holds a well back when its stored
``ops_phenotype_registration`` rows do not cover the fields and files this run
reads. WHICH rows a field is owed was inferred three ways, and each inference
has a layout it refuses wrongly:

  * the fullest sibling field as the model of a complete field, so a field that
    arrived with fewer files looks short of a row never owed;
  * the NUMBER of files in a field, so a file that rides the target (AF750 on
    the A594 plane of the target file) counts as a row owed;
  * the count of MEASURED channels, which says nothing about which file the one
    channel lies in.

The authority is ``_ph_file_inventory``, the reading the registration itself
uses: an entry with no ``source`` gets no row. These tests pin each refusal
that is now served, and the two that must still refuse.
"""
from __future__ import annotations

import importlib
import json
import os

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

from spacr import ops_engine                                                   # noqa: E402
from spacr.ops_store import write_table                                        # noqa: E402

PLATE = "plate_1333"
TABLE = ops_engine._PH_REGISTER_TABLE
CHANNELS = ["DAPI", "A594", "AF750"]
#: Five fields, as in the case the maintainer named.
SITES = [0, 1, 2, 3, 4]


def _settings(root, **extra):
    """Run settings that apply stored transforms when the planes are read."""
    return ops_engine.ops_defaults({
        "dst_root": str(root), "plate": PLATE, "ops_ph_channels": ",".join(CHANNELS),
        "ops_ph_register_files": "ncc", "ops_flatfield": "none", **extra})


def _rows(db, well, per_site):
    """Registration rows: ``per_site`` maps a field to the tokens it has rows for."""
    write_table(db, TABLE, pd.DataFrame([
        {"plate": PLATE, "well": well, "site": site, "token": token,
         "target_token": "DAPI", "source": token, "target": "DAPI", "route": "direct",
         "method": "bandpass", "raw_dy": 1.0, "raw_dx": 1.0, "dy": 1.0, "dx": 1.0,
         "rule": "bandpass_ncc>=0.3", "accepted": 1}
        for site, tokens in sorted(per_site.items()) for token in tokens]))


def _missing(destination, well, site, reason, channel="A594"):
    """Record one of the well's raw files as missing, as a run does."""
    frame = pd.DataFrame([{"plate": PLATE, "well": well, "modality": "phenotype",
                           "phase": "ph_segment", "site": site, "cycle": None,
                           "channel": channel, "path": f"/gone/{channel}_Site-{site}.tif",
                           "reason": reason}])
    path = ops_engine._ph_missing_path(str(destination), well)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_parquet(path, index=False)


def _tiles(root, name, names_per_site):
    """A phenotype_source folder holding those files for every field."""
    import tifffile

    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    image = np.zeros((8, 8), np.uint16)
    for site in SITES:
        for token in names_per_site:
            # The item 1212 naming: <mag>_<stains>_<well>_<file>_Site-<n>.tif.
            tifffile.imwrite(folder / f"20X_DAPI-A594-AF750_A1_{token}_Site-{site}.tif", image)
    return str(folder)


# ---------------------------------------------------------------- served now


def test_a_field_whose_missing_file_is_recorded_is_served_and_said(tmp_path):
    """Five fields, one short of a file the project records as damaged, tiles gone.

    The maintainer's case. The well has every row its files could give, so it
    is measured from the project, and the short field is named rather than
    refused.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    per_site = {site: ["A594", "AF750"] for site in SITES}
    per_site[2] = ["AF750"]                      # field 2 lost its A594 tile
    _rows(db, "A1", per_site)
    _missing(run, "A1", 2, "the file could not be read")
    table = ops_engine._ph_registration_rows(db, PLATE, "A1")
    fields, why, hold = ops_engine._ph_registration_gap(
        table, SITES, _settings(run), None, ops_engine._ph_missing_fields(str(run), "A1"))
    assert hold is False and fields == []
    assert "records as missing or unreadable" in why and "field 2" in why


def test_a_field_short_of_a_file_it_never_had_is_served(tmp_path):
    """The same well with NOTHING recorded, but its tiles still in place.

    The field's own inventory is one file, which owes no row, so the well is
    complete as it is. Without the inventory the fullest sibling field is the
    model and the field looks short.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    per_site = {site: ["A594"] for site in SITES}
    per_site[2] = []                              # field 2 was stored from one file
    _rows(db, "A1", per_site)
    settings = _settings(run, phenotype_source=_tiles(tmp_path, "tiles", ["DAPI", "A594"]))
    table = ops_engine._ph_registration_rows(db, PLATE, "A1")
    # Without the inventory field 2 is refused.
    assert ops_engine._ph_registration_gap(table, SITES, settings)[2] is True

    # The inventory of field 2 alone decides, and it owes the A594 row it lacks,
    # so this well IS short: the inventory refuses where the files say so.
    def owed(site):
        return {"A594"} if site == 2 else {"A594"}

    assert ops_engine._ph_registration_gap(table, SITES, settings, None, None, owed=owed)[2] is True

    # A field stored from ONE file owes nothing, and the well is served.
    def one_file(site):
        return set() if site == 2 else {"A594"}

    fields, why, hold = ops_engine._ph_registration_gap(
        table, SITES, settings, None, None, owed=one_file)
    assert hold is False and fields == []
    # What is left to say is about the rules of the stored rows, not the coverage.
    assert "no stored registration of every file" not in why


def test_the_inventory_lookup_reads_the_folder_once_per_well(tmp_path):
    """``_ph_owed_lookup`` walks phenotype_source at most once, and not at all unasked."""
    run = tmp_path / "run"
    run.mkdir()
    settings = _settings(run, phenotype_source=_tiles(tmp_path, "tiles", ["DAPI", "A594"]))
    calls = []
    real = ops_engine._ph_rescue_files

    def counted(*args, **rest):
        calls.append(args[1:3])
        return real(*args, **rest)

    ops_engine._ph_rescue_files = counted
    try:
        owed = ops_engine._ph_owed_lookup(settings, str(run), "A1")
        assert calls == []                       # nothing read before a field is asked
        first = owed(0)
        assert owed(1) == first
        assert len(calls) == 1
    finally:
        ops_engine._ph_rescue_files = real


def test_a_file_that_rides_the_target_is_not_a_row_owed(tmp_path):
    """Two files to a field, the second riding the target: no row is owed.

    ``ops_ph_register_never`` holds AF750 and ``ops_ph_register_riders`` maps it
    to A594; the target file holds A594, so the AF750 file takes the target's
    transform and stores nothing. Counting its files said a registration was
    owed and refused a complete well.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    write_table(db, "ops_phenotype", pd.DataFrame([
        {"plate": PLATE, "well": "A1", "site": site, "centre_y": 0.0, "centre_x": 0.0,
         "is_anchor": 1, "scale": 1.0, "rotation_deg": 0.0, "offset_y": 0.0, "offset_x": 0.0,
         "field_height": 8, "field_width": 8, "transform_source": "anchor", "refined": 0}
        for site in SITES]))
    folder = _tiles(tmp_path, "rider_tiles", ["DAPI-A594", "AF750"])
    settings = _settings(run, phenotype_source=folder)
    spec = ops_engine._ph_register_spec(settings)
    assert spec["never"] and spec["riders"]
    files = ops_engine._ph_rescue_files(settings, str(run), "A1")
    assert len(files[0]) == 2                    # two files to the field
    assert ops_engine._ph_owed_tokens(files[0], spec) == set()
    pairs, _shown = ops_engine._ph_pairs_evidence(db, PLATE, "A1", settings, str(run))
    assert pairs is False
    assert ops_engine._ph_registration_gap(None, SITES, settings, (pairs, "")) == ([], "", False)


def test_the_rescue_is_not_refused_when_it_will_measure_unregistered(tmp_path):
    """The rescue measures under the well's recorded options, not the run settings.

    A well whose ``part_options.json`` holds neither a warp nor moved channels
    is measured with ``ops_ph_register_files`` of ``'none'``, so its rescued
    cells are measured exactly as its own cells were and there is nothing to
    refuse. Asked with the run settings, the gate refused it.
    """
    run = tmp_path / "run"
    run.mkdir()
    from spacr.project_layout import Layout

    cells = Layout.of(str(run)).phenotype_cells("A1")
    os.makedirs(cells, exist_ok=True)
    with open(os.path.join(cells, "part_options.json"), "w", encoding="utf-8") as handle:
        json.dump({"secondary": None, "warp": None, "flatfield": None}, handle)
    recorded = ops_engine._ph_recorded_options(str(run), "A1")
    assert recorded is not None and not recorded.get("warp") and not recorded.get("secondary")
    # No rows at all, which with the run settings is the refusal of item 1328.
    ops_engine._ph_refuse_rescue_unregistered(str(run), PLATE, "A1", [0, 1], _settings(run))


# ------------------------------------------------------------ still refused


def test_one_measured_channel_in_another_file_is_still_owed_its_row(tmp_path):
    """A single channel says nothing about the file it lies in.

    ``ops_ph_channels`` is the measured channels. One channel that is the
    register target lies in the target file and is never shifted, so there is
    nothing to register; one that is NOT the target is read from a file that
    owes a row, and serving it unregistered would be the fault of item 1323.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    target = _settings(run, ops_ph_channels="DAPI")
    assert ops_engine._ph_pairs_evidence(db, PLATE, "A1", target)[0] is False
    assert ops_engine._ph_registration_gap(None, SITES, target) == ([], "", False)

    other = _settings(run, ops_ph_channels="A594")
    assert ops_engine._ph_pairs_evidence(db, PLATE, "A1", other, str(run))[0] is None
    fields, why, hold = ops_engine._ph_registration_gap(None, SITES, other)
    assert hold is False and fields == [] and why == ops_engine._PH_PAIRS_UNKNOWN


def test_a_well_with_no_row_for_any_measured_field_is_still_refused(tmp_path):
    """The inventory does not loosen the case the family exists for."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _rows(db, "A1", {99: ["A594"]})              # rows, but for no field this run measures
    table = ops_engine._ph_registration_rows(db, PLATE, "A1")
    fields, why, hold = ops_engine._ph_registration_gap(
        table, SITES, _settings(run), None, None, owed=lambda site: {"A594"})
    assert hold is True and fields == SITES
    assert "no field this run measures has a stored registration row" in why


def test_the_gap_falls_back_to_the_sibling_model_without_the_files(tmp_path):
    """A lookup that can read nothing answers None, and the model still refuses."""
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    per_site = {site: ["A594", "AF750"] for site in SITES}
    per_site[3] = ["AF750"]
    _rows(db, "A1", per_site)
    table = ops_engine._ph_registration_rows(db, PLATE, "A1")
    gone = ops_engine._ph_owed_lookup(_settings(run), None, "A1")
    assert gone(3) is None
    fields, why, hold = ops_engine._ph_registration_gap(
        table, SITES, _settings(run), None, None, owed=gone)
    assert hold is True and fields == [3]
    assert "field 3 is short of A594" in why


# ------------------------------- the same rule decides in a recompute


def _recompute_reason(tmp_path, per_site, site, *, owed=None, missing=None):
    """What ``_recompute_registration`` says about one field of the well."""
    from spacr import store_inf_repair

    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    db = str(run / "measurements.db")
    _rows(db, "A1", per_site)
    if missing is not None:
        _missing(run, "A1", missing, "the file could not be read")
    masks = os.path.join(ops_engine._well_dir(str(run), "A1"), "phenotype_masks")
    os.makedirs(masks, exist_ok=True)
    with open(os.path.join(masks, ops_engine._PH_DIGEST_FILE), "w", encoding="utf-8") as handle:
        json.dump({str(s): "abcdef0123456789" for s in SITES}, handle)
    if owed is not None:
        ops_engine._ph_owed_lookup = lambda settings, destination, well: owed
    try:
        return store_inf_repair._recompute_registration(
            ops_engine, db, str(run), PLATE, "A1", site, _settings(run), masks)
    finally:
        if owed is not None:
            importlib.reload(ops_engine)


def test_a_recompute_of_a_field_short_of_a_file_runs(tmp_path):
    """The inline rule in the recompute refused what item 1333 serves everywhere else."""
    per_site = {s: ["A594", "AF750"] for s in SITES}
    per_site[2] = ["AF750"]
    why, _note = _recompute_reason(tmp_path, per_site, 2,
                                   owed=lambda site: {"AF750"} if site == 2 else {"A594", "AF750"})
    assert why == "", why


def test_a_recompute_of_a_field_recorded_as_damaged_runs(tmp_path):
    """recorded_missing was not passed to the gap from the recompute at all."""
    per_site = {s: ["A594", "AF750"] for s in SITES}
    per_site[3] = ["AF750"]
    why, _note = _recompute_reason(tmp_path, per_site, 3, missing=3)
    assert why == "", why


def test_a_recompute_of_a_field_with_no_row_at_all_is_still_refused(tmp_path):
    """The case the family exists for still refuses in the recompute."""
    per_site = {s: ["A594", "AF750"] for s in SITES}
    per_site[4] = []
    why, _note = _recompute_reason(tmp_path, per_site, 4)
    assert why and "field 4" in why
    assert "ph_segment" in why


def test_a_recompute_of_a_served_field_is_not_refused_for_another_field(tmp_path):
    """A well held back for field 4 still measures field 0, which is whole."""
    per_site = {s: ["A594", "AF750"] for s in SITES}
    per_site[4] = []
    why, _note = _recompute_reason(tmp_path, per_site, 0)
    assert why == "", why


# -------------------------------------------- the sample field, and the store


def test_a_file_missing_from_every_field_is_seen_through_the_sample(tmp_path):
    """No field looks odd, because the model is short of the file too.

    One sample field is checked against its own files all the same, which is
    what makes this visible.
    """
    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    _rows(db, "A1", {s: ["A594"] for s in SITES})        # AF750 missing everywhere
    table = ops_engine._ph_registration_rows(db, PLATE, "A1")
    both = {"A594", "AF750"}
    fields, why, hold = ops_engine._ph_registration_gap(
        table, SITES, _settings(run), None, None, owed=lambda site: both)
    assert hold is True and SITES[0] in fields
    assert "AF750" in why


def test_a_damaged_store_is_not_read_as_an_absent_table(tmp_path):
    """_read_rows answers None for an absent table and raises only for a damaged one."""
    from spacr.ops_store import StoreError

    run = tmp_path / "run"
    run.mkdir()
    db = str(run / "measurements.db")
    real = ops_engine._ph_register_spec

    def broken(*_args, **_rest):
        raise StoreError("the catalog names a part file that is not there")

    import spacr.ops_store as ops_store

    was = ops_store._read_rows
    ops_store._read_rows = broken
    try:
        with pytest.raises(StoreError):
            ops_engine._ph_pairs_evidence(db, PLATE, "A1", _settings(run), str(run))
    finally:
        ops_store._read_rows = was
        assert ops_engine._ph_register_spec is real
