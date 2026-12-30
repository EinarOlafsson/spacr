"""Item 1295: a shifted channel is measured on its recorded pixels.

A shift by a fraction of a pixel was a weighted mean of neighbouring pixels. The
fraction differs between fields, so the fine texture of the channel did too.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")
pytest.importorskip("scipy")
pytest.importorskip("tifffile")

from spacr import ops_engine, ops_sample, settings as spacr_settings
from spacr.measurement_schema import MixedFeatureDefinitionsError
from spacr.ops_settings import ops_defaults
from spacr.project_layout import Layout
from tests.test_columns_that_read_beside_their_object_1294 import _field

CHANNELS = ["DAPI", "A594"]
TEXTURE = ("_lbp_", "_haralick_", "_pftas_", "_homogeneity_", "_edge", "_blur")


def _spec(dy, dx, m=None):
    """The read spec of a field whose A594 file has a registration row."""
    move = ops_engine._ph_transform_record(dy, dx, m, 1, channels=["A594"], stamp="table")
    return ops_engine._ph_read_spec({"A594": move}, [])


def _settings(value="recorded"):
    """Current settings with two channels and the texture families."""
    return ops_defaults({"ops_ph_channels": CHANNELS, "ops_ph_shifted_pixels": value,
                         "ops_ph_profile_features": ["texture_lbp", "texture_haralick", "texture_pftas",
                                                     "edge_intensity"]})


def _table(tmp_path, monkeypatch, spec, value="recorded"):
    """One field through the task and the reader of ``ph_measure``."""
    nuclei, cells, image = _field()
    raw = image.astype(np.uint16)
    monkeypatch.setattr(ops_engine, "_ph_read_masks", lambda _p: {"nuclei": nuclei, "cells": cells})
    import tifffile

    files = {}
    for i, name in enumerate(CHANNELS):
        files[name] = str(tmp_path / f"{name}.tif")
        tifffile.imwrite(files[name], raw[..., i])
    settings = _settings(value)
    options = ops_engine._ph_measure_options(settings, False, ops_engine._ph_reads_warp({1: spec}, settings))
    task = ops_engine._ph_measure_task(
        settings, options, site=1, files=files, channels=CHANNELS, mask_path="masks", cell_path="",
        store_source={}, flat_folder=None, secondary=spec)
    table = ops_engine._ph_measure_table(task)[0].set_index("label")
    return task, options, table


def test_texture_does_not_depend_on_the_fraction_of_the_shift(tmp_path, monkeypatch):
    _t, _o, whole = _table(tmp_path, monkeypatch, _spec(3.0, 4.0))
    texture = [c for c in whole if "a594" in c and any(t in c for t in TEXTURE)]
    assert len(texture) > 100
    for dy, dx in ((2.7, 4.4), (3.4, 3.6)):
        task, options, table = _table(tmp_path, monkeypatch, _spec(dy, dx))
        assert options["shifted_pixels"] == task["shifted_pixels"] == "recorded"
        both = table[texture].notna() & whole[texture].notna()
        assert both.to_numpy().sum() > 1000
        pd.testing.assert_frame_equal(table[texture].where(both), whole[texture].where(both))
    old_task, old_options, old = _table(tmp_path, monkeypatch, _spec(2.7, 4.4), "resampled")
    assert "shifted_pixels" not in old_options and "shifted_pixels" not in old_task
    assert not np.allclose(old["cell_a594_lbp_r1_0"], whole["cell_a594_lbp_r1_0"], equal_nan=True)


def test_every_output_pixel_is_a_recorded_pixel_and_the_rim_is_the_same():
    plane = np.random.default_rng(1).permutation(90 * 70).reshape(90, 70).astype(np.uint16) + 1
    turned = ((1.0004, 0.0006), (-0.0006, 1.0004))
    for spec in (_spec(-20.7, 4.4), _spec(2.5, -3.5), _spec(0.3, 0.2, turned)):
        near = ops_engine._ph_recorded_pixels(spec)
        moved, covered = ops_engine._ph_apply_transform(plane, near["by_channel"]["A594"], coverage=True)
        assert np.isin(moved[covered], plane).all() and (moved[covered] > 0).all()
        assert (moved[~covered] == 0).all()
        _mixed, before = ops_engine._ph_apply_transform(plane, spec["by_channel"]["A594"], coverage=True)
        np.testing.assert_array_equal(covered, before)
        shape = plane.shape
        np.testing.assert_array_equal(
            ops_engine._ph_channel_coverage(near, CHANNELS, shape)["A594"], covered)
        assert spec["transforms"]["A594"]["order"] == 1, "the masks keep the resampled image"
    # at most half a pixel off along each axis
    ramp = np.add.outer(np.zeros(90), np.arange(70.0))
    moved, covered = ops_engine._ph_apply_transform(
        ramp, ops_engine._ph_recorded_pixels(_spec(0.0, 4.4))["by_channel"]["A594"], coverage=True)
    assert np.abs(moved - (ramp - 4.4))[covered].max() <= 0.5


def test_the_percentiles_of_the_field_leave_the_rim_out():
    nuclei, cells, image = _field()
    covered = np.ones(cells.shape, bool)
    covered[:, :20] = False
    cut = image.copy()
    cut[..., 1][~covered] = 0
    low, high = np.percentile(image[..., 1][covered], [10, 90])
    kwargs = dict(texture=False, feature_definitions=2)
    new = ops_sample._measure_phenotype_field(nuclei, cells, cut, CHANNELS, covered={"A594": covered},
                                              **kwargs).set_index("label")
    old = ops_sample._measure_phenotype_field(nuclei, cells, cut, CHANNELS, **kwargs).set_index("label")
    inside = cut[..., 1][cells == 14]
    assert covered[cells == 14].all()
    assert new.loc[14, "cell_a594_frac_high90"] == pytest.approx((inside > high).mean())
    assert new.loc[14, "cell_a594_frac_low10"] == pytest.approx((inside < low).mean())
    assert old.loc[14, "cell_a594_frac_low10"] != new.loc[14, "cell_a594_frac_low10"]
    changed = [c for c in new if not new[c].equals(old[c])]
    assert changed and all(c.endswith(("a594_frac_high90", "a594_frac_low10")) for c in changed)


def test_a_plate_without_a_shifted_channel_is_measured_and_recorded_as_before(tmp_path, monkeypatch):
    for spec in (None, {}):
        got = {value: _table(tmp_path, monkeypatch, spec, value) for value in ("recorded", "resampled")}
        assert got["recorded"][0] == got["resampled"][0]
        assert got["recorded"][1] == got["resampled"][1] and "shifted_pixels" not in got["recorded"][1]
        pd.testing.assert_frame_equal(got["recorded"][2], got["resampled"][2])


def test_a_whole_pixel_shift_of_an_older_registration_keeps_its_pixels():
    spec = {"channels": ["A594"], "dy": 3, "dx": -2}
    assert ops_engine._ph_recorded_pixels(spec) is spec
    assert ops_engine._ph_recorded_pixels(None) is None


def test_older_settings_keep_the_resampled_image():
    assert ops_defaults({})["ops_ph_shifted_pixels"] == "recorded"
    assert spacr_settings.DEFAULT_CHANGES[1295] == {"ops_ph_shifted_pixels": "resampled"}
    assert not ops_engine._ph_records_pixels({}), "an earlier run"
    with pytest.raises(ValueError, match="recorded.*resampled.*nearest"):
        ops_engine._ph_records_pixels({"ops_ph_shifted_pixels": "nearest"})


def test_wells_of_both_kinds_are_not_pooled(tmp_path):
    wells = {w: (str(tmp_path), w) for w in ("A1", "A2", "A3")}

    def record(well, **options):
        """The record of the options a well was measured with."""
        folder = Layout.of(str(tmp_path)).phenotype_cells(well)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "part_options.json"), "w", encoding="utf-8") as handle:
            json.dump(options, handle)

    warp = {"mode": "affine", "order": 1}
    record("A1", warp=warp, min_channel_coverage=1.0)
    record("A2", warp=warp, min_channel_coverage=1.0, shifted_pixels="recorded")
    record("A3", min_channel_coverage=1.0)
    with pytest.raises(MixedFeatureDefinitionsError, match="A1: resampled; A2: recorded") as error:
        ops_engine._ph_require_one_coverage_rule(wells, ["cell_a594_mean_intensity"])
    assert "A3" not in str(error.value)
    record("A1", warp=warp, min_channel_coverage=1.0, shifted_pixels="recorded")
    ops_engine._ph_require_one_coverage_rule(wells, ["cell_a594_mean_intensity"])
