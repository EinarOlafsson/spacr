"""Paths added since item 1191 in the smaller modules, each checked by its values."""
from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
import pytest

from spacr import _mask_array_batches as array_batches
from spacr import image_store, ops_engine, ops_field_store, ops_settings, ops_solve, training_basis
from spacr import measurement_schema as schema_module
from tests.test_field_metadata_1253 import PLATE, WELL, run  # noqa: F401

# ------------------------------------------------------------ measurement_schema


def test_first_names_shows_eight_and_counts_the_rest():
    assert schema_module._first_names(["a", "b"]) == "a, b"
    assert schema_module._first_names(list(range(10))) == "0, 1, 2, 3, 4, 5, 6, 7 and 2 more"


def test_rows_of_two_definitions_are_refused_naming_the_sources_and_the_changed_columns():
    sources = {"plate1": [1, 1], "plate2": [2], "empty": []}
    with pytest.raises(schema_module.MixedFeatureDefinitionsError) as caught:
        schema_module._require_one_feature_definition(sources)
    text = str(caught.value)
    assert "plate1: 1; plate2: 2." in text and "empty" not in text
    shown = ", ".join(sorted(schema_module.FEATURE_DEFINITION_CHANGES[2]))
    assert f"{shown} hold different quantities under one name" in text
    with pytest.raises(schema_module.MixedFeatureDefinitionsError,
                       match=r"cell_dna_entropy_intensity hold different quantities"):
        schema_module._require_one_feature_definition(
            sources, ["cell_dna_entropy_intensity", "label"])


def test_rows_of_two_definitions_are_kept_together_when_no_shared_column_changed():
    sources = {"plate1": [1], "plate2": [2]}
    assert schema_module._require_one_feature_definition(sources, ["label", "area"]) == 2
    assert schema_module._require_one_feature_definition({"a": [], "b": []}) is None
    assert schema_module._require_one_feature_definition({"a": [1, 1]}) == 1


def test_a_model_applied_to_other_definitions_names_its_changed_inputs():
    features = ["cell_dna_entropy_intensity", "nucleus_dna_area"]
    said = schema_module._model_definitions_warning("model_a", None, {2}, features)
    assert said.startswith("model_a was trained on rows of feature_definitions 1 and is "
                           "applied to rows of 2; its inputs cell_dna_entropy_intensity hold "
                           "different quantities in the two. Train it again, or measure with "
                           "feature_definitions 1.")
    assert schema_module._model_definitions_warning("model_a", 2, {2}, features) is None
    assert schema_module._model_definitions_warning("model_a", 1, {2}, ["nucleus_dna_area"]) is None


# ---------------------------------------------------------------- training_basis


class _Crops:
    """What ``labeled_crop_rows`` gives, for a project that is not an OPS one."""

    def __init__(self, frame):
        self.frame = frame

    def __call__(self, database, object_type="cell"):
        return self.frame.copy()


def test_crops_keep_their_own_well_keys_and_get_the_missing_ones(tmp_path, monkeypatch):
    frame = pd.DataFrame({"plate": ["P1", "P1", "P2"], "well": ["A01", "A", "AA02"],
                          "field": [1, 2, np.nan], "plateID": ["mine", "mine", "mine"]})
    monkeypatch.setattr(training_basis, "labeled_crop_rows", _Crops(frame))
    out = training_basis._crops_with_identity(str(tmp_path / "measurements.db"))
    assert out["plateID"].tolist() == ["mine"] * 3
    assert out["rowID"].tolist()[0] == "r1" and out["columnID"].tolist()[0] == "c1"
    assert out["rowID"].tolist()[2] == "r27" and out["columnID"].tolist()[2] == "c2"
    assert out["rowID"].isna().tolist() == [False, True, False]
    assert out["columnID"].isna().tolist() == [False, True, False]
    assert out["fieldID"].tolist()[:2] == ["f1", "f2"]
    assert out["fieldID"].isna().tolist() == [False, False, True]


def test_crops_without_well_columns_are_returned_as_they_are(tmp_path, monkeypatch):
    frame = pd.DataFrame({"object_key": [1, 2]})
    monkeypatch.setattr(training_basis, "labeled_crop_rows", _Crops(frame))
    out = training_basis._crops_with_identity(str(tmp_path / "measurements.db"))
    assert out.columns.tolist() == ["object_key"]
    monkeypatch.setattr(training_basis, "labeled_crop_rows", lambda *a, **k: None)
    assert training_basis._crops_with_identity(str(tmp_path / "measurements.db")) is None


# --------------------------------------------------------------------- ops_solve


def test_a_well_without_sites_has_no_placements():
    assert ops_solve.solve_placements({}, []) == {}
    assert ops_solve.solve_placements({(1, 2): (3.0, 4.0)}, []) == {}


def test_a_wrong_edge_is_dropped_without_a_list_to_name_it_in():
    from tests.test_ops_math_review_1249 import _largest_error, _raster

    truth, edges = _raster()
    pair = (4, 5)
    dy, dx = edges[pair]
    bad = {**edges, pair: (dy + 4.0, dx)}
    found = ops_solve.solve_placements(bad, list(truth), robust=True)
    assert _largest_error(found, truth) < 0.01
    assert _largest_error(ops_solve.solve_placements(bad, list(truth)), truth) > 1.0


# ------------------------------------------------------------ _mask_array_batches


def _plan(settings, groups, path):
    _, plan = array_batches._batch_plan(None, settings)
    plan["groups"] = groups
    array_batches._write_plan(path, plan)
    return path


def _run(records, settings, plan_path=None, **options):
    seen = []

    def load(record):
        return (None if record in options.pop("missing", ()) else np.full((2, 2), int(record), np.uint8)), {"r": record}

    with array_batches._array_batches(records, load, settings, plan_path=plan_path, **options) as batches:
        for record, image, metadata, count in batches:
            seen.append((record, None if image is None else int(image[0, 0]), metadata["r"], count))
    return seen


def test_a_saved_group_in_the_plan_cuts_the_next_batch_in_both_sizing_modes(tmp_path):
    for size in (4, "auto_vram"):
        settings = {"batch_size": size}
        path = tmp_path / f"plan_{size}.json"
        _plan(settings, [{"records": ["2", "3"], "fields": 2}], path)
        seen = _run(["0", "1", "2", "3"], settings, path)
        assert [r[0] for r in seen] == ["0", "1", "2", "3"]
        assert [r[3] for r in seen] == [2, 2, 2, 2]


def test_a_streamed_group_is_read_field_by_field_and_a_loader_that_disagrees_is_refused(tmp_path):
    settings = {"batch_size": 2}
    seen = []

    def load(record):
        return (None if record == "1" else np.full((2, 2), int(record), np.uint8)), {}

    with array_batches._array_batches(["0", "1"], load, settings, stream=True,
                                      present=lambda name: True) as batches:
        with pytest.raises(ValueError, match="Input 1 was expected to have an image, but the "
                                             "loader returned none."):
            for record, _image, _meta, count in batches:
                seen.append((record, count))
    assert seen == [("0", 2)]

    def load_all(record):
        return np.full((2, 2), 1, np.uint8), {}

    with array_batches._array_batches(["0", "1"], load_all, settings, stream=True,
                                      present=lambda name: name != "1") as batches:
        with pytest.raises(ValueError, match="Input 1 was expected to have no image, but the "
                                             "loader returned one."):
            list(batches)


def test_one_by_one_reading_of_a_saved_group_leaves_its_plan_as_it_was(tmp_path):
    settings = {"batch_size": 2}
    path = _plan(settings, [{"records": ["0", "1"], "fields": 2}], tmp_path / "plan.json")
    seen = _run(["0", "1"], settings, path, stream=True, one_by_one=True)
    assert seen == [("0", 0, "0", 2), ("1", 1, "1", 2)]
    assert json.loads(path.read_text(encoding="utf-8"))["groups"] == [
        {"records": ["0", "1"], "fields": 2}]


def test_a_field_without_an_image_is_noted_in_the_group_that_was_being_read(tmp_path):
    settings = {"batch_size": 2}
    path = _plan(settings, [{"records": ["0", "1"], "fields": 2, "absent": []}],
                 tmp_path / "plan.json")

    def load(record):
        return (None if record == "0" else np.zeros((2, 2), np.uint8)), {}

    with array_batches._array_batches(["0", "1"], load, settings, plan_path=path) as batches:
        found = [(record, image is None, count) for record, image, _m, count in batches]
    assert found == [("0", True, 1), ("1", False, 2)]
    assert json.loads(path.read_text(encoding="utf-8"))["groups"] == [
        {"records": ["0", "1"], "fields": 1}]


def test_a_missing_field_read_one_by_one_without_a_plan_still_ends_the_group():
    settings = {"batch_size": 2}

    def load(record):
        return (None if record == "1" else np.zeros((2, 2), np.uint8)), {}

    with array_batches._array_batches(["0", "1"], load, settings, stream=True,
                                      one_by_one=True) as batches:
        found = [(record, image is None, count) for record, image, _m, count in batches]
    assert found == [("0", False, 2), ("1", True, 2)]


def test_the_robust_solve_stops_after_its_rounds_on_edges_that_never_settle():
    from tests.test_ops_math_review_1249 import _raster

    truth, edges = _raster(rows=4, cols=4, noise=3.0)
    dy, dx = edges[(6, 10)]
    rejected = []
    found = ops_solve.solve_placements({**edges, (6, 10): (dy + 12.3, dx + 31.3)}, list(truth),
                                       robust=True, rejected=rejected)
    assert (6, 10) in rejected and len(rejected) < len(edges)
    assert set(found) == set(truth)


# ------------------------------------------------------------------ cpg_measure


def test_an_unknown_shift_source_or_mask_frame_is_refused_by_name():
    from spacr import cpg_measure

    with pytest.raises(ValueError, match="cpg_align_source must be one of .*; got guess."):
        cpg_measure.painting_frame_mode({"cpg_align_source": "guess"})
    with pytest.raises(ValueError, match="ops_prefix_masks_frame must be one of .*; got bogus."):
        cpg_measure.painting_frame_mode({"ops_prefix_masks_frame": "bogus"})


def test_a_measure_run_needs_a_destination_and_masks_that_fit_the_images(tmp_path):
    import tifffile

    from spacr import cpg_measure
    from tests.test_cpg_measure_998 import write_run

    settings, _ = write_run(tmp_path)
    with pytest.raises(ValueError, match="The cpg_measure phase needs dst_root."):
        cpg_measure.run_cpg_measure({**settings, "dst_root": ""})
    nuclei = settings["ops_prefix_nuclei_masks"].format(site=1)
    tifffile.imwrite(nuclei, np.zeros((10, 12), np.uint16))
    with pytest.raises(ValueError, match=r"The masks of site 1 of CP9 Well1 are \(10, 12\) / "
                                         r"\(160, 160\), but its painting images are \(160, 160\)."):
        cpg_measure.run_cpg_measure(settings, report=lambda text: None)
    with pytest.raises(ValueError, match="No cell or nucleus labels for site 1 of CP9 Well1"):
        cpg_measure.run_cpg_measure({**settings, "ops_prefix_nuclei_masks": ""},
                                    report=lambda text: None)


def test_a_logged_shift_that_is_not_a_number_is_refused_for_its_site(tmp_path, monkeypatch):
    from spacr import cpg_cropped, cpg_measure
    from tests.test_cpg_measure_998 import write_run

    settings, _ = write_run(tmp_path)
    monkeypatch.setattr(cpg_cropped, "painting_to_sbs_shift",
                        lambda *a, **k: {"dy": float("nan"), "dx": 1.0, "record": "x"})
    with pytest.raises(ValueError, match="No recorded Align shift for site 1 of CP9 Well1"):
        cpg_measure.run_cpg_measure(settings, report=lambda text: None)


def test_foci_settings_are_written_on_every_row_and_the_first_definitions_add_no_column(tmp_path):
    from spacr import cpg_measure
    from tests.test_cpg_measure_998 import write_run

    settings, _ = write_run(tmp_path)
    asked = {**settings, "ops_ph_profile_features": "foci", "foci_tophat_radius_px": 5,
             "foci_sigma_px": 1.5, "ops_ph_feature_definitions": 1}
    out = cpg_measure.run_cpg_measure(asked, report=lambda text: None)
    table = pd.read_parquet(out["tables"]["CP9_W1"])
    assert set(table["foci_parameters"]) == {"r5px s1.5px t6"}
    assert "feature_definitions" not in table.columns
    assert any("foci" in column for column in table.columns)


# ------------------------------------------------------------------ ops_settings

RECORD = ops_settings.MERGED_RECORD_KEY


def _fold(settings, version=None):
    return ops_settings._fold_merged_ops_settings(dict(settings), version, quiet=True)


def test_a_merged_record_kept_as_text_is_read_and_a_broken_one_says_nothing():
    kept = {"k": 5, RECORD: repr({"phase_workers": [5, {"scoring": 2}]})}
    assert ops_settings.merged_override(kept, "phase_workers", "k") == {"scoring": 2}
    assert ops_settings.merged_override({**kept, "k": 6}, "phase_workers", "k") is None
    assert ops_settings.merged_override({"k": 5, RECORD: "{not a dict"}, "phase_workers", "k") is None
    assert ops_settings.merged_override({"k": 5, RECORD: "[1, 2]"}, "phase_workers", "k") is None


def test_a_word_setting_outside_its_choices_names_the_choices():
    assert ops_settings._one_of("ops_x", "B ", ("a", "b")) == "b"
    assert ops_settings._one_of("ops_x", "", ("a", "b")) == "a"
    with pytest.raises(ValueError, match=r"ops_x must be one of \['a', 'b'\]; got 'c'"):
        ops_settings._one_of("ops_x", "c", ("a", "b"))
    with pytest.raises(ValueError, match="ops_penetrance must be off, on or escapers; got 'maybe'"):
        ops_settings.penetrance_mode({"ops_penetrance": "maybe"})
    assert ops_settings.penetrance_mode({"ops_penetrance": True}) == "on"
    assert ops_settings.sbs_pixel_mode({"ops_sbs_store_pixels": False}) == "raw"


def test_the_power_simulation_switch_becomes_the_phase_unless_others_are_named(caplog):
    with caplog.at_level(logging.WARNING, logger="spacr.ops_settings"):
        none_named = ops_settings._fold_merged_ops_settings({"ops_power_sim": True}, None)
        default = ops_settings._fold_merged_ops_settings(
            {"ops_power_sim": "true", "ops_phases": ["stitch", "phenotype", "objects", "decode"]},
            None)
        other = ops_settings._fold_merged_ops_settings(
            {"ops_power_sim": True, "ops_phases": ["decode", "stitch"]}, None)
        same = ops_settings._fold_merged_ops_settings(
            {"ops_power_sim": True, "ops_phases": ["power_sim"]}, None)
        off = ops_settings._fold_merged_ops_settings({"ops_power_sim": "False"}, None)
    assert none_named["ops_phases"] == default["ops_phases"] == ["power_sim"]
    assert other["ops_phases"] == ["decode", "stitch"]
    assert same["ops_phases"] == ["power_sim"] and "ops_phases" not in off
    said = [r.getMessage() for r in caplog.records]
    assert sum("read as ops_phases='power_sim'" in text for text in said) == 2
    assert any("True had no effect, because ops_phases names" in text for text in said)
    assert len(said) == 3


def test_the_same_reference_folder_under_both_names_is_one_setting():
    out = _fold({"ops_cluster_reference_dir": "refs", "ops_reference_dir": "refs"})
    assert out["ops_reference_dir"] == "refs" and "ops_cluster_reference_dir" not in out
    assert RECORD not in out


def test_a_cluster_count_equal_to_the_kept_one_leaves_no_record():
    out = _fold({"ops_cluster_target": 227, "ops_cluster_benchmark": True,
                 "ops_cluster_target_clusters": 227})
    assert RECORD not in out and "ops_cluster_target" not in out
    differs = _fold({"ops_cluster_target": 60, "ops_cluster_benchmark": True,
                     "ops_cluster_target_clusters": 227})
    assert differs[RECORD]["benchmark_target"] == [227, 60]


def test_a_cell_probability_switch_beside_an_unchanged_mode_changes_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="spacr.ops_settings"):
        out = ops_settings._fold_merged_ops_settings(
            {"ops_ph_shared_cell_split_cellprob": True,
             "ops_ph_shared_cell_split": "evidence_cellprob"}, None)
    assert out["ops_ph_shared_cell_split"] == "evidence_cellprob"
    assert "ops_ph_shared_cell_split_cellprob" not in out
    assert caplog.records == []


def test_blank_phase_worker_counts_leave_the_one_setting_alone():
    out = _fold({"ops_scoring_workers": "", "ops_etest_workers": None, "n_workers": 6})
    assert out == {"n_workers": 6}
    assert ops_settings.phase_workers(out, "scoring") == 6


# ---------------------------------------------------------------- ops_field_store



def _ledger_path(root):
    return os.path.join(ops_field_store.plate_store_path(str(root)), ops_field_store._LEDGER)


def test_a_torn_ledger_line_is_skipped_and_the_rest_is_read(run):  # noqa: F811
    root, _rescued, _core = run
    before = ops_field_store._ledger(ops_field_store.plate_store_path(str(root)))
    with open(_ledger_path(root), "a", encoding="utf-8") as handle:
        handle.write("{torn\n")
    after = ops_field_store._ledger(ops_field_store.plate_store_path(str(root)))
    assert after == before and len(after) == 2


def test_fields_with_a_label_set_are_not_the_fields_of_the_layout_field(run):  # noqa: F811
    root, _rescued, _core = run
    store_path = ops_field_store.plate_store_path(str(root))
    both = ops_field_store.field_label_fields(store_path, WELL)
    assert sorted(both) == [0, 1]
    entries = [json.loads(line) for line in open(_ledger_path(root), encoding="utf-8")]
    entries[0]["label_sets"] = {"final": {"labels": ["cell"], "options_digest": "d"}}
    with open(_ledger_path(root), "w", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(e) + "\n" for e in entries))
    left = ops_field_store.field_label_fields(store_path, WELL)
    assert sorted(left) == [1]


def test_publishing_without_a_store_or_for_an_unknown_well_is_refused(run, tmp_path):  # noqa: F811
    root, _rescued, _core = run
    with pytest.raises(ValueError, match="holds no fov.ome.zarr"):
        ops_field_store.publish_field_metadata(str(tmp_path / "empty"))
    with pytest.raises(ValueError, match="no stored field of well Z9 in "):
        ops_field_store.publish_field_metadata(str(root), wells=["Z9"], settings={})
    assert ops_field_store._publish_rescued_labels(str(tmp_path / "empty"), PLATE, WELL) == {
        "fields": 0, "cells": 0, "written": 0, "unchanged": 0, "removed": 0, "linked": 0,
        "without_image": []}


def test_publishing_a_run_without_a_record_asks_for_the_settings_file(run):  # noqa: F811
    root, _rescued, _core = run
    with pytest.raises(ValueError, match="has no ops_run_record.json .* pass --settings"):
        ops_field_store.publish_field_metadata(str(root), dry_run=True)


def test_rescued_labels_of_two_fields_are_written_once_each_and_a_field_without_a_source_is_skipped(run):  # noqa: F811
    root, rescued, _core = run
    table = ops_engine._ph_rescued_path(str(root), WELL)
    pd.DataFrame({"site": [0, 1, 5], "label": [2, 2, 2]}).to_parquet(table)
    store_path = ops_field_store.plate_store_path(str(root))
    first = ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    assert (first["fields"], first["written"], first["unchanged"]) == (2, 2, 0)
    for site in (0, 1):
        np.testing.assert_array_equal(
            image_store.read_labels(os.path.join(store_path, image_store.field_key(WELL, site)),
                                    "cell_rescued"), rescued)
    again = ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    assert (again["written"], again["unchanged"]) == (0, 2)


def test_a_rescued_field_without_a_stored_image_is_listed_and_not_written(run):  # noqa: F811
    from spacr.ops_field_store import label_store_writer, write_label_field
    from spacr.project_layout import Layout

    root, rescued, core = run
    folder, name = Layout.of(str(root)).rescue_store(WELL)
    writer = label_store_writer(folder, PLATE, {}, name)
    write_label_field(writer, WELL, 9, {"cells": rescued, "nuclei": core})
    pd.DataFrame({"site": [1, 9], "label": [2, 2]}).to_parquet(
        ops_engine._ph_rescued_path(str(root), WELL))
    done = ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    assert done["without_image"] == [9] and done["fields"] == 2 and done["written"] == 1


def test_a_dry_run_counts_the_labels_it_would_remove_and_removes_none(run):  # noqa: F811
    root, _rescued, _core = run
    ops_field_store._publish_rescued_labels(str(root), PLATE, WELL)
    os.remove(ops_engine._ph_rescued_path(str(root), WELL))
    labels = os.path.join(ops_field_store.plate_store_path(str(root)),
                          image_store.field_key(WELL, 1), "labels")
    held = sorted(os.listdir(labels))
    assert ops_field_store._publish_rescued_labels(str(root), PLATE, WELL, dry_run=True)[
        "removed"] == 1
    assert sorted(os.listdir(labels)) == held


def test_channel_transforms_look_only_at_the_stored_fields_of_their_well(run):  # noqa: F811
    from tests.test_field_metadata_1253 import _reads

    root, _rescued, _core = run
    assert ops_field_store._store_channel_transforms(str(root), PLATE, "B2", _reads()) == {
        "fields": 0, "moved": 0, "written": 0, "skipped": 0}  # skipped: item 1330
    one = ops_field_store._store_channel_transforms(str(root), PLATE, WELL, _reads(), sites=[1])
    assert one == {"fields": 1, "moved": 1, "written": 1, "skipped": 0}
