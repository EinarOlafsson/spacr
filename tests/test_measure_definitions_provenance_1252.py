"""Item 1252: rows of two feature definitions are told apart and never put together without an error."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from spacr import measurement_schema as D
from spacr import settings as S
from spacr import utils as U

KEYS = ("feature_definitions", "ops_ph_feature_definitions")


def _rows(definitions, *, plate="plate1", labels=(1, 2)):
    """Two measured cells; None leaves the column out, as an older spaCR did."""
    frame = pd.DataFrame({
        "plateID": plate, "rowID": "r1", "columnID": "c1", "fieldID": "f1",
        "prcf": f"{plate}_r1_c1_f1", "object_label": list(labels),
        "file_name": f"{plate}_A01_1", "path_name": "x",
        "cell_area": [100.0, 140.0],
        "cell_channel_0_entropy_intensity": [2.5, 2.7],
        "measurement_ndim": 2, "measurement_units": "px", "n_z": 1,
        "voxel_size_z_um": None, "voxel_size_xy_um": None})
    if definitions is not None:
        frame["feature_definitions"] = definitions
    return frame


def _database(folder, *frames):
    """A ``measurements.db`` whose cell table holds ``frames``, older rows NULL."""
    path = folder / "measurements" / "measurements.db"
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as conn:
        pd.concat(frames).to_sql("cell", conn, index=False)
    return str(path)


def test_new_settings_measure_with_the_current_definitions_and_old_files_with_theirs(tmp_path):
    """The defaults are the current definitions; files stamped before the change replay definitions 1."""
    from spacr.cli import _in_its_own_era, load_settings_file
    from spacr.ops_settings import OPS_TO_MEASURE_KEYS, ops_defaults

    measure, ops = S.get_measure_crop_settings({}), ops_defaults({})
    assert measure[KEYS[0]] == ops[KEYS[1]] == D.CURRENT_FEATURE_DEFINITIONS == 2
    assert OPS_TO_MEASURE_KEYS[KEYS[1]] == KEYS[0]
    row = max(v for v, change in S.DEFAULT_CHANGES.items() if KEYS[0] in change)
    assert S.DEFAULT_CHANGES[row] == dict.fromkeys(KEYS, 1)
    for defaults, key in ((measure, KEYS[0]), (ops, KEYS[1])):
        for version, wanted in ((None, None), (row - 1, None), (row, 2)):
            path = tmp_path / f"{key}-{version}.json"
            path.write_text(json.dumps(
                {} if version is None else {S.SETTINGS_VERSION_KEY: version}))
            loaded = _in_its_own_era(load_settings_file(str(path)), known=defaults)
            assert {**defaults, **loaded}[key] == (wanted or 1)


@pytest.mark.parametrize("value", [0, 3, 1.5, "two", True])
def test_an_unknown_definition_is_refused(value):
    """Only the known numbers are accepted; the error names the setting."""
    with pytest.raises(ValueError, match="feature_definitions must be"):
        D._resolve_feature_definitions(value)


def test_every_measured_row_is_stamped():
    """The stamp Measure writes on each row holds the definitions of its settings."""
    from spacr.measure import resolve_measurement_spacing

    for wanted, settings in ((2, {}), (1, {"feature_definitions": 1})):
        assert resolve_measurement_spacing(settings, 2)[1]["feature_definitions"] == wanted
    assert "feature_definitions" in U.MEASUREMENT_STAMP_COLUMNS


@pytest.mark.parametrize("older", [None, 1])
def test_rows_of_other_definitions_are_not_appended(tmp_path, older):
    """A project of definitions 1, stamped or not, takes only rows of definitions 1."""
    path = _database(tmp_path, _rows(older))
    stamp = {"measurement_ndim": 2, "measurement_units": "px"}
    U._assert_measurement_units_compatible(path, "cell", {**stamp, "feature_definitions": 1})
    U._assert_measurement_units_compatible(path, "cell", stamp)
    with pytest.raises(U.MeasurementUnitsMismatch, match="Set feature_definitions to 1"):
        U._assert_measurement_units_compatible(path, "cell", {**stamp, "feature_definitions": 2})


def test_a_store_project_is_checked_like_a_database(tmp_path):
    """The definitions of a spaCR store's rows are read as those of a measurements.db."""
    from spacr.measurement_store import ensure_store, write_rows

    path = str(tmp_path / "measurements" / "measurements.db")
    ensure_store(path)
    assert U._stored_feature_definitions(path, "cell") == set()
    write_rows(str(tmp_path / "measurements"), "cell", _rows(2))
    assert U._stored_feature_definitions(path, "cell") == {2}
    with pytest.raises(U.MeasurementUnitsMismatch):
        U._assert_feature_definitions_compatible(path, "cell", 1)


def test_a_resume_with_other_definitions_stops_before_a_field_is_measured(tmp_path):
    """The check of a resumed run names the value that finishes the project."""
    from spacr.measure import _refuse_mixed_definitions_resume

    _database(tmp_path, _rows(None))
    settings = {"src": str(tmp_path / "merged"), "save_measurements": True}
    _refuse_mixed_definitions_resume({**settings, "feature_definitions": 1})
    with pytest.raises(U.MeasurementUnitsMismatch, match="Set feature_definitions to 1"):
        _refuse_mixed_definitions_resume(settings)


def test_projects_of_two_definitions_are_not_merged(tmp_path):
    """Both cross-project readers refuse, also when only common columns would be kept."""
    from spacr.io import _read_and_merge_data
    from spacr.multi_database import MergeRefused, read_merged

    old = _database(tmp_path / "old", _rows(None, plate="plate1"))
    new = _database(tmp_path / "new", _rows(2, plate="plate2"))
    same = _database(tmp_path / "same", _rows(2, plate="plate3"))
    for columns in ("common", "union"):
        with pytest.raises(MergeRefused, match="entropy_intensity"):
            read_merged([old, new], "cell", columns=columns)
    assert len(read_merged([new, same], "cell")) == 4
    for policy in ("raise", "prefer_left", "prefer_right"):
        with pytest.raises(D.MixedFeatureDefinitionsError, match="entropy_intensity"):
            _read_and_merge_data([old, new], ["cell"], nuclei_limit=None,
                                 pathogen_limit=None, acquisition_conflict=policy)


def test_columns_that_did_not_change_can_be_merged(tmp_path):
    """A read of the area alone is allowed, and gets no column it did not ask for."""
    from spacr.io import _read_and_merge_data

    old = _database(tmp_path / "old", _rows(None, plate="plate1"))
    new = _database(tmp_path / "new", _rows(2, plate="plate2"))

    def chosen(_table, names):
        """Every column but the entropy and the stamp."""
        return [n for n in names if "entropy" not in n and n != "feature_definitions"]

    merged, _ = _read_and_merge_data([old, new], ["cell"], nuclei_limit=None,
                                     pathogen_limit=None, columns=chosen)
    assert len(merged) == 4 and "feature_definitions" not in merged


def test_a_table_that_holds_both_is_not_aggregated(tmp_path):
    """Per-well summaries and the object-table merge refuse, though each well holds one definition."""
    from spacr import merge_tables as T

    mixed = pd.concat([_rows(None), _rows(2, plate="plate2")], ignore_index=True)
    with pytest.raises(T.MergeError, match="entropy_intensity"):
        T.aggregate_by_feature(mixed, "plateID")
    kept = T.aggregate_by_feature(_rows(2), "plateID")
    assert kept["feature_definitions"].tolist() == [2]
    path = _database(tmp_path, _rows(None), _rows(2, plate="plate2"))
    with pytest.raises(T.MergeError, match="entropy_intensity"):
        T.merge_tables(path, ["cell"])


def test_the_ops_options_record_the_definitions_only_when_they_are_not_the_first(tmp_path):
    """A replayed run keeps its part marker; a folder of parts does not take fields of the other definitions."""
    from spacr import ops_engine as E

    first = E._ph_measure_options({"ops_ph_feature_definitions": 1})
    now = E._ph_measure_options({})
    assert "feature_definitions" not in first and "granularity_prefilter" not in first
    assert now == {**first, "feature_definitions": 2}
    smooth = E._ph_measure_options({
        "ops_ph_profile_features": ["granularity"], "ops_ph_granularity_subsample": 0.25,
        "ops_ph_granularity_prefilter": "smooth"})
    assert smooth["granularity_prefilter"] == "smooth"
    E._ph_options_marker(str(tmp_path), first)
    (tmp_path / "site-1.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="same options"):
        E._ph_options_marker(str(tmp_path), now)


def test_ops_wells_and_classifiers_of_two_definitions_are_not_combined(tmp_path):
    """The aggregate reads each cell table's definitions; a classifier trained on the first is refused for the second."""
    from spacr import ops_engine as E

    paths = {}
    for number in (1, 2):
        frame = pd.DataFrame({"well": ["A1"], "nucleus_dapi_entropy_intensity": [1.0]})
        if number > 1:
            frame["feature_definitions"] = np.int32(number)
        paths[number] = str(tmp_path / f"cells{number}.parquet")
        frame.to_parquet(paths[number], index=False)
    held = E._ph_cells_definitions([
        (path, set(pd.read_parquet(path).columns)) for path in paths.values()])
    assert list(held.values()) == [{1}, {2}]
    with pytest.raises(D.MixedFeatureDefinitionsError):
        D._require_one_feature_definition(held, ["nucleus_dapi_entropy_intensity"])
    assert D._require_one_feature_definition(held, ["nucleus_area"]) == 2
    old = {"features": ["nucleus_dapi_entropy_intensity"]}
    E._ph_check_model_definitions(old, {1})
    E._ph_check_model_definitions({"features": ["nucleus_area"]}, {2})
    E._ph_check_model_definitions(None, {1, 2})
    with pytest.raises(D.MixedFeatureDefinitionsError, match="ops_mitotic_model"):
        E._ph_check_model_definitions(old, {2})


def test_the_ops_cell_store_declares_the_column():
    """The definitions travel with the cell rows into the store and are no feature of a profile."""
    from spacr import ops_engine as E
    from spacr.store_columns import declared_type

    for table in ("cell", "nucleus", "cytoplasm", "cell_wide"):
        assert declared_type(table, "feature_definitions") == "int32"
    assert E._ph_compartment_column("feature_definitions", "cell")
    assert not E._ph_feature_columns(["feature_definitions"])


def test_a_rescued_cell_is_measured_as_the_other_cells_of_its_well(tmp_path, monkeypatch):
    """The options of a rescue take the definitions of the well's cell table over those of the settings."""
    from spacr import ops_engine as E

    frame = pd.DataFrame({"site": [1], "label": [1], "nucleus_area": [9.0]})
    path = str(tmp_path / "cells.parquet")
    monkeypatch.setattr(E, "_ph_cell_parts", lambda _folder, _well: [path])
    for held, asked in ((1, 2), (2, 1)):
        (frame if held == 1 else frame.assign(feature_definitions=np.int32(held))
         ).to_parquet(path, index=False)
        settings = E._ph_with_cells_definitions(
            {"ops_ph_feature_definitions": asked}, str(tmp_path), "A1")
        assert E._ph_measure_options(settings).get("feature_definitions", 1) == held
    monkeypatch.setattr(E, "_ph_cell_parts", lambda _folder, _well: [])
    assert E._ph_with_cells_definitions({"a": 1}, str(tmp_path), "A1") == {"a": 1}


def _stage_cells(definitions, seed=0):
    """Labelled cells of two stages that a DNA model separates."""
    rng = np.random.default_rng(seed)
    stage = np.repeat(["interphase", "metaphase"], 40)
    frame = pd.DataFrame({
        "plate": "p", "well": "A1", "site": np.tile(np.arange(10), 8),
        "label": np.arange(80),
        "nucleus_dapi_mean_intensity": rng.normal(np.where(stage == "metaphase", 9, 3), 1),
        "nucleus_dapi_entropy_intensity": rng.normal(2, 0.2, 80)})
    if definitions > 1:
        frame["feature_definitions"] = definitions
    return frame, stage


def test_a_cell_cycle_model_carries_its_definitions_and_warns_on_the_others(tmp_path):
    """The card keeps the number through a save; predicting or tuning on rows of the other number warns."""
    import warnings

    from spacr import ops_cell_cycle as C

    cells, stage = _stage_cells(1)
    bundle = C.train_cell_cycle_model(cells, stage, repeats=1, permutations=2,
                                      reference_cells=cells)
    assert bundle["card"]["feature_definitions"] == 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = C.load_cell_cycle_checkpoint(
            C.save_cell_cycle_checkpoint(bundle, str(tmp_path)))
    assert loaded["card"]["feature_definitions"] == 1
    newer, stages = _stage_cells(2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        C.predict_stages(loaded, cells)
    with pytest.warns(UserWarning, match="feature_definitions 1"):
        C.predict_stages(loaded, newer)
    with pytest.warns(UserWarning, match="feature_definitions 1"):
        tuned = C.fine_tune(loaded, newer, stages, reference_cells=newer)
    assert tuned["card"]["feature_definitions"] == 2


def test_the_label_pool_keeps_only_rows_of_the_same_definitions(tmp_path):
    """Labelled rows of another plate that were measured with the other definitions are left out."""
    from spacr import ops_cell_cycle as C

    features = ["nucleus_dapi_mean_intensity", "nucleus_dapi_entropy_intensity"]
    path = str(tmp_path / "pool.parquet")
    for plate, definitions, others in (("p1", 1, 0), ("p2", 1, 80), ("p3", 2, 0)):
        cells, stage = _stage_cells(definitions)
        rows = C._labelled_rows(cells, stage, features, plate, reference_cells=cells)
        assert len(C._screen_pool(path, plate, rows, features)) == others


def test_a_saved_round_model_names_its_definitions(tmp_path):
    """The number an active-learning round stores is that of the project's rows."""
    from spacr.active_learning import _round_definitions

    assert _round_definitions(_database(tmp_path / "a", _rows(None))) == 1
    assert _round_definitions(_database(tmp_path / "b", _rows(2))) == 2


def test_the_warning_names_only_inputs_that_differ():
    """A model of unchanged inputs, or of the same definitions, gives no warning."""
    entropy = ["cell_dapi_entropy_intensity", "cell_area"]
    assert D._model_definitions_warning("m", 2, {2}, entropy) is None
    assert D._model_definitions_warning("m", None, {2}, ["cell_area"]) is None
    text = D._model_definitions_warning("m", None, {2}, entropy)
    assert "cell_dapi_entropy_intensity" in text and "cell_area" not in text


def test_foci_of_two_settings_are_told_apart_and_not_put_together(tmp_path):
    """Merges, summaries and a well's part folder refuse foci counted with other values."""
    from spacr import merge_tables as T
    from spacr import ops_engine as E
    from spacr.io import _read_and_merge_data
    from spacr.multi_database import MergeRefused, read_merged

    paths, frames = [], []
    for k, text in enumerate(("r5px s1.5px t6", "r3px s1.5px t6"), 1):
        frames.append(_rows(2, plate=f"plate{k}").assign(
            cell_channel_0_foci_count=[1.0, 2.0], foci_parameters=text))
        paths.append(_database(tmp_path / str(k), frames[-1]))
    with pytest.raises(MergeRefused, match="r3px s1.5px t6"):
        read_merged(paths, "cell")
    with pytest.raises(D.MixedFeatureDefinitionsError, match="r3px s1.5px t6"):
        _read_and_merge_data(paths, ["cell"], nuclei_limit=None, pathogen_limit=None)
    with pytest.raises(T.MergeError, match="r3px s1.5px t6"):
        T.aggregate_by_feature(pd.concat(frames, ignore_index=True), "plateID")
    assert len(T.aggregate_by_feature(frames[0], "plateID")) == 1
    lengths = [f"r1.0625um s0.31875um t6 ({used})" for used in ("r5px s1.5px", "r3px s0.98px")]
    D._require_one_foci_setting({"two magnifications": lengths})
    asked = {"ops_ph_profile_features": ["foci"], "pixel_size_um": 0.2125}
    one = E._ph_measure_options(asked)
    assert one["foci"] == {
        "foci_tophat_radius_px": 5, "foci_sigma_px": 1.5, "foci_threshold": 6.0,
        "foci_parameters": "r1.0625um s0.31875um t6 (r5px s1.5px)"}
    assert "foci" not in E._ph_measure_options({"foci_threshold": 9})
    E._ph_options_marker(str(tmp_path), one)
    (tmp_path / "site-1.parquet").write_bytes(b"")
    with pytest.raises(ValueError, match="same options"):
        E._ph_options_marker(str(tmp_path), E._ph_measure_options({**asked, "foci_threshold": 5}))
