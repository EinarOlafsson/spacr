"""Item 1297: the findings 3 to 9 of the independent review of 1.6.0.6, one part per finding."""
from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("skimage")
pytest.importorskip("pyarrow")
pytest.importorskip("tifffile")

import pandas as pd

from spacr import ops_engine
from spacr.ops_store import read_table, write_table
from tests import test_seam_relink_1139c as relink
from tests import test_seam_rescue_1139b as seam
from tests import test_run_builds_its_flat_maps_1216 as maps

TWO = {"ops_ph_acquisitions": {"first": "DAPI,GFP,A594", "second": "AF750", "register_on": "A594"}}


# Finding 9: a flat-field sample of a plate with two acquisitions goes on after a stop.

class _Stopped(BaseException):
    """Stands for a killed run: no handler of the engine catches it."""


def _sample_rows(run):
    """The ``ops_phenotype`` and registration rows of the sample of ``run``."""
    from spacr.ports import run_db_path

    store = run_db_path(str(run / "flatfield" / "build"))
    return [read_table(store, name).sort_values(["well", "site"]).reset_index(drop=True)
            for name in ("ops_phenotype", "ops_phenotype_registration")]


@pytest.fixture(scope="module")
def two_acquisitions(tmp_path_factory):
    """The tiles of two wells of six fields in two acquisitions, and an undisturbed run of them."""
    root = tmp_path_factory.mktemp("two")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(maps, "WELLS", ("A1", "A2"))
        patch.setattr(maps, "SITES", 6)
        tiles = maps._write_two_acquisitions(root / "tiles")
        maps._run(root / "whole", tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    return tiles, root / "whole"


@pytest.mark.parametrize("name, call", [("_ph_fields", 1), ("_ph_digest_check", 2),
                                        ("_ph_segment_sample", 2)])
def test_a_stopped_sample_of_two_acquisitions_goes_on(two_acquisitions, tmp_path, monkeypatch,
                                                      name, call):
    """Stopped after its registration, before a well is recorded and in the second well."""
    tiles, whole = two_acquisitions
    kept, calls = getattr(ops_engine, name), []

    def stopping(*rest, **named):
        calls.append(1)
        if len(calls) == call:
            raise _Stopped
        return kept(*rest, **named)

    run = tmp_path / "run"
    with monkeypatch.context() as patch:
        patch.setattr(ops_engine, name, stopping)
        with pytest.raises(_Stopped):
            maps._run(run, tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    maps._run(run, tiles, ["A2"], ops_flatfield_fields_per_well=4, **TWO)
    for expected, found in zip(_sample_rows(whole), _sample_rows(run)):
        pd.testing.assert_frame_equal(found[expected.columns], expected)
    for channel, plane in maps._maps(whole / "flatfield")[0].items():
        assert maps._maps(run / "flatfield")[0][channel].tobytes() == plane.tobytes(), channel
    pd.testing.assert_frame_equal(maps._measured(run, "A2"), maps._measured(whole, "A2"))


# Finding 3: the channels of the later acquisition are known without a tile of the run.

def test_the_ownership_alone_reads_a_shared_channel_unmoved(tmp_path, monkeypatch):
    """Stacks DAPI-GFP-A594 and A594-AF750: A594 is measured in the first and gets no shift.

    ``ops_ph_secondary_channels`` is empty and no phase of the call reads tiles.
    """
    db = str(tmp_path / "measurements.db")
    maps._place(db, ["A1"])
    write_table(db, "ops_phenotype_registration", pd.DataFrame([{
        "plate": maps.PLATE, "well": "A1", "site": site, "token": "A594-AF750", "dy": 4.0,
        "dx": -6.0, "m11": 1.0, "m12": 0.0, "m21": 0.0, "m22": 1.0, "route": "direct",
        "method": "pc", "fallback": 0} for site in maps.PLACED]))
    asked = []

    def ownership(db, plate, well, settings, destination, **_named):
        """What the rescue of the phase reads its target fields with."""
        files = {site: {"DAPI-GFP-A594": "a.tif", "A594-AF750": "b.tif"} for site in maps.PLACED}
        asked.append(ops_engine._ph_rescue_reads(settings, destination, plate, well, files))
        return {}

    monkeypatch.setattr(ops_engine, "_ph_cross_field_ownership", ownership)
    ops_engine.run_ops({"plate": maps.PLATE, "dst_root": str(tmp_path), "ops_gpu": False,
                        "ops_ph_channels": ",".join(maps.CHANNELS), **TWO}, wells=["A1"],
                       phases=("ph_ownership",))
    for read in asked[0].values():
        assert set(ops_engine._ph_channel_map(read)) == {"AF750"}
    assert sorted(asked[0]) == list(maps.PLACED)


# Finding 4: a field that is segmented again passes through ph_masks again.

def test_a_field_segmented_again_gets_a_new_mask_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "WELLS", ("A1",))
    tiles = maps._write_plate(tmp_path / "tiles", sites=2, wells=("A1",))
    run, plain = tmp_path / "run", {"ops_flatfield": "none", "ops_ph_segment_flatfield": False}

    def labels():
        """``{site: labels}`` of the masks and of the mask pass."""
        passed = pd.read_parquet(ops_engine._ph_maskpass_path(str(run), "A1"))
        paths = ops_engine._ph_mask_paths(str(run), maps.PLATE, "A1", {"plate": maps.PLATE})
        return [{site: set(np.unique(ops_engine._ph_read_masks(path)["cells"]).tolist()) - {0}
                 for site, path in paths.items()},
                {site: set(passed.loc[passed["site"] == site, "label"]) for site in paths}]

    maps._run(run, tiles, ["A1"], ("ph_segment", "ph_masks"), **plain)
    masks, passed = labels()
    assert masks == passed
    stored, kept = ops_engine._ph_mask_paths, maps._Model.eval

    def fewer(self, image, *rest, **named):
        """The same objects without those of the upper half."""
        found = kept(self, image, *rest, **named)
        found[0][:maps.SIZE // 2] = 0
        return found

    untouched = ops_engine._well_dir(str(run), "A1") + "/phenotype_maskpass/site-1.parquet"
    before = os.stat(untouched).st_mtime_ns
    with monkeypatch.context() as patch:
        patch.setattr(maps._Model, "eval", fewer)
        patch.setattr(ops_engine, "_ph_mask_paths", lambda *rest, **named: {
            site: path for site, path in stored(*rest, **named).items() if int(site) != 0})
        # the hidden masks of field 0 also count as a field without output (item 1265)
        maps._run(run, tiles, ["A1"], ("ph_segment",), **plain, ops_max_failed_field_share=1)
    maps._run(run, tiles, ["A1"], ("ph_masks",), **plain)
    again, passed = labels()
    assert len(again[0]) < len(masks[0]) and again[1] == masks[1]
    assert again == passed
    assert os.stat(untouched).st_mtime_ns == before, "the other field is not passed again"


# Finding 5: every option a well records reaches its rescued cells.

_REGISTERED = {"ops_ph_register_files": "ncc", "ops_ph_secondary_channels": "AF750"}
_GRANULARITY = {"ops_ph_profile_features": "granularity", "ops_ph_granularity_subsample": 0.5}

#: Per recorded option: the settings of the measurement and the other ones of a later run.
OPTIONS = {
    "flatfield": ({"ops_flatfield": "exact"}, {}),
    "funk_features": ({"ops_ph_funk_features": True}, {}),
    "zernike": ({"ops_ph_zernike": True}, {}),
    "profile_features": ({"ops_ph_profile_features": "edge_intensity"}, {}),
    "cytoskeleton_channels": ({"ops_ph_cytoskeleton_channels": "GFP"}, {}),
    "granularity_subsample": (_GRANULARITY, {**_GRANULARITY, "ops_ph_granularity_subsample": 0.25}),
    "measure_gpu": ({"ops_ph_measure_gpu": True}, {}),
    "outside_rule": ({"ops_ph_profile_features": "outside", "ops_ph_profile_outside_rule": "background"},
                     {"ops_ph_profile_features": "outside", "ops_ph_profile_outside_rule": "object"}),
    "granularity_prefilter": ({**_GRANULARITY, "ops_ph_granularity_prefilter": "smooth"}, _GRANULARITY),
    "foci": ({"ops_ph_profile_features": "foci", "pixel_size_um": 0.3, "foci_tophat_radius_px": 5},
             {"ops_ph_profile_features": "foci", "pixel_size_um": 0.3, "foci_tophat_radius_px": 9}),
    "feature_definitions": ({}, {"ops_ph_feature_definitions": 1}),
    "min_channel_coverage": ({"ops_ph_min_channel_coverage": 0.9}, {}),
    "shifted_pixels": ({**_REGISTERED, "ops_ph_shifted_pixels": "recorded"}, _REGISTERED),
    "secondary": (_REGISTERED, {"ops_ph_register_files": "none"}),
    "warp": (_REGISTERED, {**_REGISTERED, "ops_ph_secondary_warp": "translation"}),
}


def _recorded_option_names():
    """Every option ``ph_measure`` can record, read from the code that makes the record."""
    def keys(node):
        """The names a dict display holds, the dicts it unpacks included."""
        for key, value in zip(node.keys, node.values):
            if key is not None:
                yield key.value
                continue
            for part in ast.walk(value):
                if isinstance(part, ast.Dict):
                    yield from (k.value for k in part.keys if k is not None)
                elif isinstance(part, ast.Call) and getattr(part.func, "id", "").endswith("_option"):
                    helper = ast.parse(inspect.getsource(getattr(ops_engine, part.func.id)))
                    for back in (n.value for n in ast.walk(helper) if isinstance(n, ast.Return)):
                        for shown in ([back.body, back.orelse] if isinstance(back, ast.IfExp) else [back]):
                            yield from keys(shown)

    source = ast.parse(inspect.getsource(ops_engine._ph_measure_options))
    found = set(keys(next(n.value for n in ast.walk(source) if isinstance(n, ast.Return))))
    for node in ast.walk(ast.parse(inspect.getsource(ops_engine._ph_fields))):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) \
                and getattr(node.value, "id", "") == "options":
            found.add(node.slice.value)
    return found


def test_every_option_a_well_records_is_tested_here():
    """A new option of ``ph_measure`` belongs in ``OPTIONS``, so that it is shown to reach the rescue.

    ``objects`` is the exception: a rescued cell has no masks of further objects.
    """
    assert _recorded_option_names() == {*OPTIONS, "objects"}


@pytest.fixture
def measured_well(tmp_path, monkeypatch):
    """``measure(settings) -> (options, task)`` of ``ph_measure`` on one field, recorded as it does."""
    from spacr import ops_flatfield
    from spacr.project_layout import Layout

    db, root = str(tmp_path / "measurements.db"), str(tmp_path)
    maps._place(db, ["A1"])
    write_table(db, "ops_phenotype_registration", pd.DataFrame([{
        "plate": maps.PLATE, "well": "A1", "site": site, "token": "AF750", "dy": 4.25, "dx": -6.0,
        "m11": 1.0, "m12": 0.001, "m21": 0.0, "m22": 1.0, "route": "direct", "method": "pc",
        "fallback": 0} for site in maps.PLACED]))
    monkeypatch.setattr(ops_flatfield, "load_flat_maps", lambda folder, channels: (
        {}, {}, {"md5": {c: f"map of {c}" for c in channels}}))
    folder = Layout.of(root).phenotype_cells("A1")
    os.makedirs(folder)

    def task(settings, reads, options, flat_folder):
        """The task of field 0."""
        return ops_engine._ph_measure_task(
            settings, options, site=0, files=None, channels=maps.CHANNELS, mask_path="m",
            cell_path="c", store_source={}, flat_folder=flat_folder, secondary=reads.get(0))

    def measure(settings):
        """What the phase does before it measures a field."""
        reads = ops_engine._ph_field_reads(db, maps.PLATE, "A1", settings)
        options = ops_engine._ph_measure_options(settings, bool(reads),
                                                 ops_engine._ph_reads_warp(reads, settings))
        flat = None
        if ops_engine._ph_flatfield_mode(settings) == "exact":
            flat = ops_engine._ph_flat_folder(settings, root)
            options["flatfield"] = ops_flatfield.load_flat_maps(flat, maps.CHANNELS)[2]["md5"]
        Path(folder, "part_options.json").unlink(missing_ok=True)
        ops_engine._ph_options_marker(folder, options)
        pd.DataFrame({"site": [0], "label": [1], **(
            {"feature_definitions": [options["feature_definitions"]]}
            if "feature_definitions" in options else {})}).to_parquet(ops_engine._ph_cells_path(root, "A1"))
        return options, task(settings, reads, options, flat)

    def rescue(settings):
        """What the rescue of a later run with ``settings`` measures with."""
        reads, options, flat = ops_engine._ph_rescue_measurement(settings, root, maps.PLATE, "A1", {})
        return options, task(settings, reads, options, flat)

    return measure, rescue


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("option", sorted(OPTIONS))
def test_a_recorded_option_reaches_the_rescued_cells(measured_well, option, back):
    """Measured with the one value and rescued under the other, in both directions."""
    measure, rescue = measured_well
    plain = {"ops_flatfield": "none", "ops_ph_register_files": "none",
             "ops_ph_channels": ",".join(maps.CHANNELS)}
    first, later = ({**plain, **part} for part in OPTIONS[option][::-1 if back else 1])
    unlike, _task = measure(later)
    options, task = measure(first)
    assert options.get(option) != unlike.get(option), "the case varies the option"
    found, made = rescue(later)
    assert json.loads(json.dumps(found)) == json.loads(json.dumps(options))
    assert json.loads(json.dumps(made)) == json.loads(json.dumps(task))
    assert json.loads(json.dumps(rescue(first))) == json.loads(json.dumps([options, task])), (
        "the same settings change nothing")


def test_maps_other_than_those_of_the_measurement_are_refused(measured_well, monkeypatch):
    from spacr import ops_flatfield

    measure, rescue = measured_well
    settings = {"ops_flatfield": "exact", "ops_ph_channels": ",".join(maps.CHANNELS)}
    measure(settings)
    monkeypatch.setattr(ops_flatfield, "load_flat_maps", lambda folder, channels: (
        {}, {}, {"md5": {c: "another map" for c in channels}}))
    with pytest.raises(ValueError, match="not those the cells of the well were measured with"):
        rescue(settings)


def test_the_rescue_of_a_run_measures_with_the_recorded_options(tmp_path, monkeypatch):
    from spacr.project_layout import Layout

    folder = Path(Layout.of(str(tmp_path)).phenotype_cells("A1"))
    folder.mkdir(parents=True)
    (folder / "part_options.json").write_text(json.dumps({"min_channel_coverage": 0.7, "zernike": True}))
    kept, tasks = ops_engine._ph_measure_rescues, []

    def measuring(made, *rest, **named):
        """Keep the tasks of the rescue."""
        tasks.extend(made.values())
        return kept(made, *rest, **named)

    monkeypatch.setattr(ops_engine, "_ph_measure_rescues", measuring)
    _db, report = seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False, monkeypatch=monkeypatch)
    assert report["cells_rescued"] == 1
    assert [(task["min_channel_coverage"], task["zernike"]) for task in tasks] == [(0.7, True)]


# Finding 6: two merged copies of the same two cells own nothing.

def _copies(*rows):
    """An owner table of ``(component, site, label, distance, owner site, owner label)``."""
    frame = pd.DataFrame(rows, columns=["component", "site", "label", "centre_distance_px",
                                        "owner_field", "owner_label"])
    frame = frame.astype({"owner_field": float, "owner_label": float})
    return frame.assign(whole=True, owner_status="owned", owner_fallback=False, area=100.0,
                        n_copies=frame.groupby("component")["site"].transform("size"))


def test_two_linked_merged_copies_own_nothing():
    """Cells 0/1 and 0/2; fields 1 and 2 each hold both of them as one cell, linked to each other."""
    cells = _copies((0, 0, 1, 9.0, 0, 1), (1, 0, 2, 9.0, 0, 2), (2, 1, 1, 5.0, 1, 1), (2, 2, 1, 6.0, 1, 1))
    cells, counts = ops_engine._ph_split_merged(cells, [(0, 1, 1), (1, 2, 1)])
    owners = cells[cells["is_owner"]]
    assert owners[["site", "label"]].values.tolist() == [[0, 1], [0, 2]]
    assert set(owners["owner_status"]) == {"split_in_source"}
    merged = cells[cells["site"] > 0]
    assert set(merged["owner_status"]) == {"merged"} and merged["owner_field"].isna().all()
    assert merged["component"].nunique() == 2 and set(merged["n_copies"]) == {1}
    assert counts == {"split_in_source": 2, "merged_excluded": 2, "merged_kept": 0}


FIELDS = {**relink.ORIGINS, 2: (60.0, 105.0)}


def _seam_run(root, monkeypatch, objects, cut):
    """The well of ``objects`` in three fields after its ownership; the copy ``cut`` touches its edge."""
    root.mkdir()
    real, stop = ops_engine._ph_cross_field_ownership, RuntimeError("stored")

    def stored(*_args):
        """The well is stored; its ownership runs below."""
        raise stop

    with monkeypatch.context() as patch:
        patch.setattr(relink, "ORIGINS", FIELDS)
        patch.setattr(ops_engine, "_ph_cross_field_ownership", stored)
        with pytest.raises(RuntimeError, match="stored"):
            relink._run(root, relink.NORMAL + objects)
    path = ops_engine._ph_maskpass_path(str(root), "A1")
    passed = pd.read_parquet(path)
    passed.loc[(passed["site"] == cut[0]) & (passed["label"] == cut[1]), "touches_field_edge"] = True
    passed.to_parquet(path)
    seam._images(monkeypatch, FIELDS)
    report = real(str(root / "measurements.db"), relink.PLATE, "A1",
                  seam._settings(ops_ph_measure_workers=1), str(root))
    return report, pd.read_parquet(ops_engine._ph_cross_field_path(str(root), "A1"))


FIRST, SECOND = (100.0, 163.0), (125.0, 165.0)
BLOB = [(*FIRST, 10), (*SECOND, 10), (112.5, 164.0, 8)]


def _ends_owned_once(table):
    """The two cells of field 0 are owned once each, in their nearest field, and nothing else there is."""
    ours = table[(table["site"] == 0) & table["label"].isin((3, 4))].sort_values("label")
    assert ours["owner_status"].tolist() == ["rescued", "rescued"]
    assert ours["owner_field"].astype(int).tolist() == [1, 2]
    owners = table[table["is_owner"].astype(bool)]
    return owners[~owners["component"].isin(ours["component"]) & owners["well_y"].between(60, 150)]


def test_the_plan_of_a_merged_copy_is_withdrawn(tmp_path, monkeypatch):
    """The merged copies are linked, and one of them was to be moved into the field of the other."""
    blob = [relink._obj((site,), BLOB, [(112.5, 164.0, 4)], shift={site: (-40.0, 0.0)}) for site in (1, 2)]
    _report, table = _seam_run(tmp_path / "run", monkeypatch, [
        relink._obj((0,), [(*FIRST, 10)], [(*FIRST, 4)]),
        relink._obj((0,), [(*SECOND, 10)], [(*SECOND, 4)]), *blob], cut=(1, 3))
    assert _ends_owned_once(table).empty
    rescued = pd.read_parquet(ops_engine._ph_rescued_path(str(tmp_path / "run"), "A1"))
    moved = rescued[["rescue_source_field", "rescue_source_label"]].astype(int).values.tolist()
    assert sorted(m for m in moved if m[1] > 2) == [[0, 3], [0, 4]]


def test_a_merged_copy_that_keeps_owning_is_not_moved(tmp_path, monkeypatch):
    """The only merged copy lies in field 1 and field 2 is its nearest; it stays, and says why."""
    _report, table = _seam_run(tmp_path / "run", monkeypatch, [
        relink._obj((0,), [(*FIRST, 10)], [(*FIRST, 4)]),
        relink._obj((0,), [(*SECOND, 10)], [(*SECOND, 4)]),
        relink._obj((1,), BLOB, [(112.5, 164.0, 4)], shift={1: (40.0, 0.0)}),
        relink._obj((2,), [(235.0, 250.0, 12)], [(235.0, 250.0, 5)])], cut=(9, 9))
    blob, = table[(table["site"] == 1) & (table["label"] == 3)].to_dict("records")
    assert (blob["owner_status"], blob["owner_field"], blob["rescue_failed"]) == ("merged", 1, "merged")
    assert blob["is_owner"] and blob["nearest_field"] == 2 and blob["n_copies"] == 1


# Finding 7: a well that needs no rescue any more loses the labels of the earlier one.

def test_labels_of_an_earlier_rescue_are_removed(tmp_path, monkeypatch):
    from spacr.image_store import _stack_writer, _write_stack_field, field_key
    from spacr.ops_field_store import plate_store_path

    writer = _stack_writer(str(tmp_path), seam.PLATE)
    for site in (0, 1):
        _write_stack_field(writer, ops_engine._ph_field_name(seam.PLATE, "A1", site), np.full(
            (seam.SIDE, seam.SIDE, 2), site + 1, np.uint16), ["DAPI", "GFP"])
    seam._run(tmp_path, seam.NORMAL + [seam.SEAM], raw=False, monkeypatch=monkeypatch)
    labels = os.path.join(plate_store_path(str(tmp_path)), field_key("A1", 1), "labels")
    assert "cell_rescued" in os.listdir(labels)
    cells = pd.read_parquet(ops_engine._ph_cross_field_path(str(tmp_path), "A1"))
    cells = cells[~cells["owner_status"].eq("rescued") | cells["site"].eq(0)].copy()
    cells["owner_status"] = "owned"
    call = dict(cells=cells, destination=str(tmp_path), plate=seam.PLATE, well="A1", settings={},
                transforms={}, radius=10)
    ops_engine._ph_rescue_nearest(**call, dry_run=True)
    assert "cell_rescued" in os.listdir(labels)
    ops_engine._ph_rescue_nearest(**call)
    assert not os.path.isfile(ops_engine._ph_rescued_path(str(tmp_path), "A1"))
    assert not [name for name in os.listdir(labels) if name.endswith("_rescued")]


# Finding 8: the report says how many real guides meet the rule that leaves decoys out.

def test_the_guides_under_the_decoy_rule_are_reported(tmp_path, monkeypatch):
    from spacr import ops_decode, ops_prefix, ops_sbs
    from tests import test_ops_decoys_near_scaffold_1267 as decoys
    from tests.test_ops_spacer_prefix_decode_920 import library_table

    guides = [g for g in decoys._guides(400, 10) if g not in set(
        ops_sbs._barcodes_left_out(decoys._guides(400, 10), ops_sbs._DecoyRule()))]
    guides += [decoys.NEAR[:10], "ACTTTTTTTC"]
    assert len(ops_sbs._barcodes_left_out(guides, ops_sbs._DecoyRule())) == 2
    library = tmp_path / "library.csv"
    library_table([(g + "ACGTACGTAC", f"G{i}") for i, g in enumerate(guides)]).to_csv(library, index=False)

    def barcode(settings):
        """What the report of a well takes from the rule of a barcode run."""
        return ops_decode._cached_rule(ops_decode._replay_settings(settings), guides, read_threshold=50.0,
                                       single_read_quality=0.0, pixel_quality=0.1)[0].get("guides_under_rule")

    def prefix(settings):
        """What a spacer-prefix run writes for a well without a decoy call."""
        chosen = ops_prefix.prefix_settings(ops_decode._replay_settings(
            {**settings, "ops_library": str(library), "ops_prefix_length": 10}))
        matching = ops_prefix._prefix_library_of(chosen)[1]
        return ops_prefix._prefix_decoy_calls(
            pd.DataFrame(columns=["prefix", "gene", "decoy", "quality"]), matching, k=4, scale=1.0,
            rule=ops_prefix._chosen_decoy_rule(chosen), real=5, calibrated=False).get("guides_under_rule")

    for decode in (barcode, prefix):
        assert decode({}) == 2
        assert decode(decoys.OFF) is None and decode(decoys.OLD) is None
    call = dict(real=5, k=4, scale=1.0, decoys=["ACGTACGTAC"], rule=ops_sbs._DecoyRule())
    assert ops_decode._decoy_call_report({}, guides_under_rule=0, **call)["guides_under_rule"] == 0
    assert "guides_under_rule" not in ops_decode._decoy_call_report({}, **call)


SPACR_TEST_LAYOUT = "v1"  # asserts the v1 folders; see tests/conftest.py
