"""Every OPS setting has a type, a category and help -- checked, not assumed.

Instruction 364 found what an unregistered module costs: a setting absent from
the shared tables is never validated, and that is how a checkbox came to ship
the string ``'False'`` -- truthy, silently, for a whole release. The old OPS
engine carried sixty-three settings and not one of them was declared.

This is a RATCHET on that. It compares the declarations against the settings
factory itself, so adding a setting without declaring it fails here rather
than shipping a box nobody can validate or explain.
"""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def declared():
    """The settings the factory produces, and what has been declared for them."""
    from spacr import ops_settings

    keys = set(ops_settings.ops_defaults({}))
    categorised = {k for keys_ in ops_settings.OPS_CATEGORIES.values()
                   for k in keys_}
    return keys, ops_settings, categorised


def test_no_setting_is_untyped(declared):
    """An untyped setting cannot be validated, so a wrong value reaches a run.

    A key may be typed HERE or already typed by another module -- `plate` is
    shared, and `register_defaults` rightly refuses to let one module rewrite
    another's declaration. What matters is that nothing is untyped anywhere.
    """
    from spacr import settings as shared

    keys, ops_settings, _cat = declared
    missing = sorted(k for k in keys
                     if k not in ops_settings.OPS_TYPES
                     and k not in shared.expected_types)
    assert not missing, f"no declared type for: {missing}"


def test_no_setting_is_without_help(declared):
    """A setting with no tooltip is a labelled box the user has to guess at."""
    from spacr import settings as shared

    keys, ops_settings, _cat = declared
    missing = sorted(k for k in keys
                     if k not in ops_settings.OPS_TOOLTIPS
                     and k not in shared.tooltips)
    assert not missing, f"no tooltip for: {missing}"

    # A tooltip that only restates the label helps nobody. This is a floor on
    # effort, not a style rule: every one of these should say what the setting
    # does to the RESULT.
    thin = sorted(k for k, v in ops_settings.OPS_TOOLTIPS.items()
                  if len(v.split()) < 6)
    assert not thin, f"tooltips too thin to be worth reading: {thin}"


def test_no_setting_is_uncategorised(declared):
    """A setting in no category does not appear in the panel at all.

    ASKED OF THE WHOLE MAP, not of OPS_CATEGORIES alone, and only here.
    One of these settings -- `plate` -- is shared with the rest of spaCR
    and keeps its existing home under Plate Layout & Controls. Repeating
    it under an OPS heading is not a display
    preference: Tk renders each copy and Qt drops all but the first, so a
    setting in two categories is either duplicated or invisible depending
    on which toolkit is drawing.

    The widening is local to this test. The fixture's `categorised` is
    OPS's own groups, which is what `test_nothing_is_declared_that_does_
    not_exist` reads in the other direction -- widening it there would
    hand that test every setting in the package.
    """
    from spacr.settings import categories as all_categories

    keys, _ops, categorised = declared
    everywhere = categorised | {k for keys_ in all_categories.values()
                                for k in keys_}
    missing = sorted(keys - everywhere)
    assert not missing, f"in no category, so invisible in the GUI: {missing}"


def test_nothing_is_declared_that_does_not_exist(declared):
    """A declaration for a setting the factory does not produce is stale.

    It is harmless in itself and it is evidence that a setting was renamed or
    removed without the tables following, which is how they drift out of date.
    """
    keys, ops_settings, categorised = declared
    declared_keys = (set(ops_settings.OPS_TYPES)
                     | set(ops_settings.OPS_TOOLTIPS) | categorised)
    extra = sorted(declared_keys - keys)
    assert not extra, f"declared but not produced by the factory: {extra}"


def test_registering_twice_is_not_an_error(declared):
    """A module imported from both the GUI and a headless run registers twice."""
    _keys, ops_settings, _cat = declared
    ops_settings.register()
    after_one = {k: set(v) for k, v in ops_settings.OPS_CATEGORIES.items()}
    ops_settings.register()

    # IDEMPOTENT, not merely tolerant. Registering twice without raising
    # would still be a defect if the second pass appended a duplicate copy
    # of every key: the categories are read as a set of claims about which
    # group owns a setting, and a doubled entry is what turns that into a
    # collision report.
    assert {k: set(v) for k, v in ops_settings.OPS_CATEGORIES.items()} == \
        after_one
    for group, keys in ops_settings.OPS_CATEGORIES.items():
        assert len(keys) == len(set(keys)), (
            f"registering twice duplicated keys in {group}")


def test_the_registration_reaches_the_shared_tables(declared):
    """After registering, the shared tables must actually carry the settings."""
    keys, ops_settings, _cat = declared
    from spacr import settings as shared

    ops_settings.register()
    for key in sorted(keys):
        assert key in shared.expected_types, f"{key} never reached expected_types"
    assert shared.descriptions.get("ops"), "the module blurb did not register"


def test_a_measured_default_says_the_same_thing_in_both_places(declared):
    """The settings that expose a measured constant must agree with it.

    Each of these numbers was measured on the reference plate and is
    recorded with its measurement in `spacr.ops_engine`; the setting exists
    so another acquisition can be run without editing the package. The two
    copies are written out separately -- importing the engine into the
    settings module would pull numpy, scipy and the whole OPS stack into
    every registration, including the GUI's -- so nothing but this stops
    them drifting, and a drift would move the shipped default silently.
    """
    _keys, ops_settings, _cat = declared
    from spacr import ops_engine

    pairs = {
        "ops_raster_overlap": ops_engine._RASTER_OVERLAP,
        "ops_window_overlap": ops_engine._WINDOW_OVERLAP,
        "ops_read_threshold": ops_engine._THRESHOLD_READS,
        "ops_footprint": ops_engine._FOOTPRINT,
        "ops_cell_rule": ops_engine._CELL_RULE,
        "ops_crosstalk": ops_engine._CROSSTALK,
        "ops_channel_registration": ops_engine._CHANNEL_REGISTRATION,
        "ops_single_read_quality": ops_engine._SINGLE_READ_QUALITY,
        "ops_read_mismatches": ops_engine._READ_MISMATCHES,
        "ops_min_fraction": ops_engine._MIN_FRACTION,
    }
    for key, constant in pairs.items():
        assert ops_settings.OPS_DEFAULTS[key] == constant, key
    assert ops_settings.OPS_DEFAULTS["ops_base_channels"] == \
        ",".join(ops_engine._BASE_CHANNELS)
    from spacr import ops_compose
    assert ops_settings.OPS_DEFAULTS["ops_compose_blend"] == \
        ops_compose._BLENDS[0]


def test_the_engine_reads_every_setting_the_panel_offers(declared):
    """Check every registered setting against its engine or delegated workflow.

    The Convert upgrade action passes its captured link setting to
    `ome_zarr_convert.upgrade_ngff`. Include that reader alongside the
    engine phase readers; every declared key must still occur in a consumer.
    """
    import inspect

    keys, _ops, _cat = declared
    from spacr import (cpg_cropped, gene_measurement_compare, gpu_admission,
                       ops_clusters, ops_decode, ops_engine, ops_flatfield,
                       ops_feature_info, ops_grid_search, ops_modules,
                       ops_prefix, ops_reference, ops_scoring, ops_tvn,
                       power_ops, voyager3)

    # 879: run_ops hands the profile phases to ops_tvn.run_profile_phases,
    # which reads the ops_profile_* settings and passes the ops_eval_* ones
    # to ops_reference; reading them there is reading them in the engine.
    # 888: the modules phase reads the ops_modules_* settings in ops_modules;
    # 908: the mitocarta phase reads its ops_eval_* settings in ops_clusters;
    # 872: the GPU admission reads the ops_gpu_* settings in gpu_admission.
    # 912 and 913: run_ops hands the flat_nuclear / flat_validate phases to
    # ops_flatfield.run_flat_phases and the score phase to
    # ops_scoring.score_ops_profiles, which read their settings there.
    # 916 and 917: the profile path's cluster_sweep and etest phases read
    # their settings in ops_clusters and gene_measurement_compare.
    # 919 and 920: the cropped-site phases read the cpg_* settings in
    # cpg_cropped and the prefix decode its settings in ops_prefix.
    # 973: the voyager3 phase reads the ops_voyager3_* settings in voyager3.
    # 961: the prefix decode reads its in situ settings in ops_insitu.
    from spacr import ops_insitu
    from spacr import ome_zarr_convert
    # 998: the cpg_measure phase reads cpg_painting_frame_shift in cpg_measure.
    from spacr import cpg_measure
    # 990: the cell-cycle phase reads the ops_cell_cycle_* settings in ops_cell_cycle.
    # 992: the maxproj phase reads the ops_maxproj_* settings in ops_maxproj.
    from spacr import ops_cell_cycle, ops_maxproj
    # 1123: the cluster_search phase reads the ops_cluster_search_* settings in ops_cluster_search.
    from spacr import ops_cluster_search

    # 1109: auto-genotyping reads the ops_err_* and ops_auto_* settings in ops_auto_genotype.
    from spacr import ops_auto_genotype

    # 1187: ph_crops hands its work to crops.cut_project_crops, which reads the
    # ops_crop_*, crop_margin_px and save_png settings in crops.
    from spacr import crops

    # 1204: after ph_crops, _ops_embedding_step hands the embedder* settings to
    # embedder.run_embedding_step, which reads them in embedder.
    from spacr import embedder

    # 1226: ph_segment reads gpu_fields_in_flight in _fields_in_flight.
    from spacr import _fields_in_flight

    # 960: the prefix_grid_search phase reads the ops_grid_* settings in
    # ops_grid_search.
    # 968: the power_sim phase reads the ops_power_sim settings in power_ops.
    # 964: the ops_feature_screen phase reads the ops_feature_screen_*
    # settings in ops_feature_info.
    source = "".join(inspect.getsource(m)
                     for m in (ops_engine, ops_decode, ops_tvn, ops_reference,
                               ops_modules, ops_clusters, gpu_admission,
                               ops_flatfield, ops_scoring,
                               gene_measurement_compare, cpg_cropped,
                               ops_prefix, voyager3, ops_grid_search, power_ops,
                               ops_feature_info, ops_insitu, cpg_measure,
                               ops_cell_cycle, ops_maxproj, ops_cluster_search,
                               ops_auto_genotype, crops, embedder,
                               _fields_in_flight))
    source += inspect.getsource(ome_zarr_convert.upgrade_ngff)
    # 1077/1138: the phenotype phases hand the mask store to ops_field_store,
    # which reads ops_ph_image_format there.
    from spacr import ops_field_store
    source += inspect.getsource(ops_field_store)
    # 1259: run_ops asks project_layout whether the finished run seals its store, which reads ops_seal_store there.
    from spacr import project_layout
    assert "SEAL_SETTING" in inspect.getsource(project_layout)
    source += f'"{project_layout.SEAL_SETTING}"'
    # 1053: run_ops checks the settings stamp with settings.check_settings_stamp,
    # which reads ops_replay_old_settings through REPLAY_OLD_SETTINGS_KEY.
    from spacr import settings as spacr_settings
    assert "check_settings_stamp(" in inspect.getsource(ops_engine)
    assert "REPLAY_OLD_SETTINGS_KEY" in inspect.getsource(spacr_settings.check_settings_stamp)
    source += f'"{spacr_settings.REPLAY_OLD_SETTINGS_KEY}"'
    # 1226: _fields_in_flight names the key once as SETTING and reads it through that name.
    assert inspect.getsource(_fields_in_flight).count("SETTING") > 1
    source += f'"{_fields_in_flight.SETTING}"'
    unread = sorted(key for key in keys if f'"{key}"' not in source)
    assert not unread, f"in the OPS panel and never read by the engine: {unread}"
