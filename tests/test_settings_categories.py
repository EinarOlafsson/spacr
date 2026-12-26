"""Structural invariants of ``spacr.settings.categories``.

The category map is the ONLY thing that groups the settings panel in either
GUI -- the Tk dropdown built by ``gui_core.toggle_settings`` and the Qt section
boxes built by ``qt.screens.settings_model.SettingsWidgets.build_sections``
both read it and nothing else. Regrouping it is therefore a user-visible
change with a silent failure mode: a key that drops out of the map stops being
grouped at all (Tk pins it to the top of the panel, Qt dumps it into "Other"),
and a key that appears twice is rendered twice by Tk and dropped from the
second section by Qt.

These tests pin the invariants so the map can be reorganised again later
without losing anything:

* no key that was ever categorised falls out of the map;
* every key appears in exactly one category;
* every categorised key is a real setting;
* every setting a GUI module offers has a category;
* the organelle settings live under exactly one heading;
* the category names the GUIs reference by string literal still exist.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

import spacr.settings as S


# ---------------------------------------------------------------------------
# Frozen baselines
# ---------------------------------------------------------------------------

#: Every key that was categorised before the categories map was regrouped
#: (generated from the version of spacr/settings.py at that commit). Keys may
#: be ADDED to the map, never dropped: dropping one removes the setting from
#: its group in both GUIs.
KEYS_BEFORE_REGROUP = frozenset({
    "CP_prob", "Signal_to_noise", "adjust_cells", "agg_type", "all_to_mip", "alpha", "amsgrad",
    "analyze_clusters", "annotated_classes", "annotation_column", "apply_model_to_dataset",
    "augment", "background", "backgrounds", "barcodes", "batch_size", "black_background",
    "calculate_correlation", "cam_type", "cell_cellprob_threshold", "cell_flow_threshold", "cell_signal_to_noise",
    "cell_background", "cell_chann_dim", "cell_channel",
    "cell_diameter", "cell_intensity_merge", "cell_intensity_threshold",
    "cell_intensity_range", "cell_intensity_split",
    "cell_loc", "cell_mask_dim", "cell_max_area",
    "cell_min_area", "cell_min_watershed_distance",
    "cell_minimum_area_to_split", "cell_min_size", "cell_perimeter_fraction", "cell_plate_metadata",
    "cell_remove_border_objects", "cell_size_range", "cell_types", "cells", "cells_per_well",
    "channel_dims", "channel_of_interest", "channels", "chunk_size", "class_balance",
    "class_metadata", "classes", "clustering", "cmap", "col_to_compare", "color_by",
    "column_csv", "comp_level", "comp_type", "compartments", "compression", "consolidate",
    "controls", "correlation", "count_data", "cov_type", "crop_mode", "cross_validation_enabled",
    "cross_validation_folds", "custom_measurement", "custom_model", "custom_model_path",
    "custom_regex", "cv_group_by", "cytoplasm", "cytoplasm_min_size", "dataset",
    "dataset_mode", "db_table_name", "delete_intermediate", "denoise", "dependent_variable",
    "dialate_png_ratios", "dialate_pngs", "diameter", "diameter_estimate_n_fields",
    "distance_gaussian_sigma", "dot_size", "dropout_rate", "dry_run", "embedding_by_controls",
    "epochs", "eps", "examples_to_plot", "exclude", "exclude_conditions", "expected_end",
    "experiment", "figuresize", "file_metadata", "file_type", "fill_in", "filter", "filter_by",
    "filter_column", "filter_value", "flow_threshold", "fps", "fraction_threshold",
    "from_scratch", "generate_training_dataset", "gradient_accumulation",
    "gradient_accumulation_steps", "grayscale", "grna", "grna_csv", "grouping",
    "heatmap_feature", "highlight", "homogeneity", "homogeneity_distances", "image_nr",
    "image_size", "img_zoom", "infection_intensity_mode", "infection_intensity_n_bins",
    "infection_intensity_qc", "infection_intensity_qc_graphs",
    "infection_intensity_qc_panel_path", "infection_intensity_qc_scope",
    "infection_intensity_strategy", "infection_pca_log_intensity", "infection_pca_max_cells",
    "infection_pca_method", "infection_pca_min_gt_separation", "infection_pca_min_silhouette",
    "infection_pca_pathogen_weight", "infection_pca_random_state",
    "infection_pca_tsne_learning_rate_grid", "infection_pca_tsne_perplexity",
    "infection_pca_tsne_perplexity_grid", "infection_pca_tsne_search",
    "infection_pca_umap_min_dist", "infection_pca_umap_min_dist_grid",
    "infection_pca_umap_n_neighbors", "infection_pca_umap_n_neighbors_grid",
    "infection_pca_umap_search", "infection_xgb_ambiguous_high", "infection_xgb_ambiguous_low",
    "infection_xgb_colsample_bytree", "infection_xgb_drop_ambiguous",
    "infection_xgb_learning_rate", "infection_xgb_margin", "infection_xgb_max_depth",
    "infection_xgb_min_cells_per_class", "infection_xgb_n_estimators", "infection_xgb_n_jobs",
    "infection_xgb_proba", "infection_xgb_proba_column", "infection_xgb_proba_threshold",
    "infection_xgb_random_state", "infection_xgb_reg_lambda", "infection_xgb_subsample",
    "infection_xgb_top_features", "init_weights", "intermedeate_save", "invert",
    "keep_intermediate", "keep_original_images", "learning_rate", "location_column",
    "log_data", "log_x", "log_y", "loss_type", "lower_percentile", "magnification",
    "manders_thresholds", "masks", "max_displacement", "measurement",
    "merge_edge_pathogen_cells", "merge_pathogens", "metadata_files", "metadata_type",
    "metadata_type_by", "metadata_types", "metric", "min_cells_per_well", "min_dist", "min_max",
    "min_n", "min_samples", "minimum_cell_count", "mix", "mode", "model_name", "model_path",
    "model_type", "model_type_ml", "motility_analysis", "motility_xlim", "motility_ylim",
    "n_epochs", "n_estimators", "n_jobs", "n_neighbors", "n_repeats", "nc", "nc_loc", "neg",
    "negative_control_id", "normalize", "normalize_by", "normalize_input", "normalize_plots",
    "nr_imgs", "nuclei_limit", "nucleus_cellprob_threshold", "nucleus_flow_threshold", "nucleus_signal_to_noise",
    "nucleus_background", "nucleus_chann_dim", "nucleus_channel",
    "nucleus_diameter", "nucleus_intensity_merge", "nucleus_intensity_threshold",
    "nucleus_intensity_range", "nucleus_intensity_split",
    "nucleus_loc", "nucleus_mask_dim", "nucleus_max_area",
    "nucleus_min_area", "nucleus_min_watershed_distance",
    "nucleus_minimum_area_to_split", "nucleus_min_size", "nucleus_perimeter_fraction",
    "nucleus_remove_border_objects", "nucleus_size_range", "offset", "offset_start",
    "optimizer_type", "organelle_cellprob_threshold", "organelle_flow_threshold", "organelle_adaptive_block_size",
    "organelle_adaptive_offset", "organelle_chann_dim",
    "organelle_channel", "organelle_clahe", "organelle_clahe_clip_limit", "organelle_diameter",
    "organelle_dog_sigma_high", "organelle_dog_sigma_low", "organelle_fill_holes",
    "organelle_hysteresis_high", "organelle_hysteresis_low", "organelle_intensity_merge", "organelle_intensity_threshold",
    "organelle_intensity_split",
    "organelle_log_max_sigma",
    "organelle_log_min_sigma", "organelle_log_num_sigma", "organelle_log_threshold",
    "organelle_mask_dim", "organelle_mask_within_cells", "organelle_max_area",
    "organelle_max_area", "organelle_method",
    "organelle_min_area", "organelle_min_watershed_distance",
    "organelle_minimum_area_to_split", "organelle_min_area", "organelle_model_name",
    "organelle_morph_radius", "organelle_morphology", "organelle_network_threshold",
    "organelle_perimeter_fraction", "organelle_remove_border",
    "organelle_remove_border_objects", "organelle_resample", "organelle_ridge_filter",
    "organelle_ridge_sigmas", "organelle_ring_fill_method", "organelle_ring_min_prominence",
    "organelle_ring_sigma_inner", "organelle_ring_sigma_outer", "organelle_rolling_ball",
    "organelle_rolling_ball_radius", "organelle_skeletonize", "organelle_tophat_radius",
    "organelle_unet_model_path", "organelle_unet_threshold", "organelle_watershed_spots",
    "other", "outlier_detection", "overlay", "pathogen_cellprob_threshold", "pathogen_flow_threshold",
    "pathogen_signal_to_noise", "pathogen_background",
    "pathogen_chann_dim", "pathogen_channel", "pathogen_diameter", "pathogen_intensity_merge", "pathogen_intensity_threshold",
    "pathogen_intensity_range", "pathogen_intensity_split",
    "pathogen_limit", "pathogen_loc",
    "pathogen_mask_dim", "pathogen_max_area",
    "pathogen_min_area", "pathogen_min_watershed_distance",
    "pathogen_minimum_area_to_split", "pathogen_min_size", "pathogen_model",
    "pathogen_perimeter_fraction", "pathogen_plate_metadata", "pathogen_remove_border_objects",
    "pathogen_size_range", "pathogen_types", "pathogens", "pc", "pc_loc", "percentiles",
    "pin_memory", "pixels_per_um", "plate", "plot", "plot_by_cluster", "plot_cluster_grids",
    "plot_control", "plot_images", "plot_nr", "plot_outlines", "plot_points", "png_dims",
    "png_size", "png_type", "pos", "positive_control_id", "preprocess", "prune_features",
    "radial_dist", "random_row_column_effects", "random_test", "randomize", "reduction_method",
    "reg_alpha", "reg_lambda", "regex", "regression_type", "remove_background",
    "remove_background_cell", "remove_background_nucleus", "remove_background_pathogen",
    "remove_border_cells", "remove_border_nuclei", "remove_border_organelles",
    "remove_border_pathogens", "remove_cluster_noise", "remove_highly_correlated",
    "remove_highly_correlated_features", "remove_image_canvas", "remove_low_variance_features",
    "resample", "rescale", "resize", "resnet_features", "reuse_existing_measurements",
    "row_csv", "row_limit", "sample", "save", "save_arrays", "save_figure", "save_h5",
    "save_measurements", "save_png", "save_to_db", "schedule", "score_data", "score_threshold",
    "seconds_per_frame", "seg_qc", "seg_qc_border_fraction", "seg_qc_count_ratio",
    "seg_qc_foreground_fraction", "seg_qc_max_object_fraction", "seg_qc_min_diameter",
    "seg_qc_min_objects", "seg_qc_outlier_fraction", "seg_qc_outlier_mad",
    "seg_qc_plate_fail_fraction", "seg_qc_size_ratio", "seg_qc_split_ratio",
    "seg_qc_tiny_fraction", "shuffle", "signal_direction", "single_direction", "size",
    "smooth_lines", "split_axis_lims", "src", "drop_straight_tracks", "straightness_threshold",
    "summarize_organelles_by", "tables", "target", "target_height", "target_intensity_min",
    "target_layer", "target_sequence", "target_unique_count", "target_width", "test",
    "test_images", "test_mode", "test_nr", "test_size", "test_split", "threshold_method",
    "threshold_multiplier", "timeflows_model", "timelapse", "timelapse_displacement", "timelapse_frame_limits",
    "timelapse_memory", "timelapse_mode", "timelapse_objects", "timelapse_remove_transient",
    "top_features", "toxo", "trackastra_linking", "trackastra_model", "tracked_object",
    "train", "train_channels", "transform", "treatment_loc", "treatment_plate_metadata",
    "treatments", "ultrack_contour_sigma", "ultrack_division_weight", "ultrack_max_distance",
    "ultrack_n_workers", "um_per_pixel", "uninfected", "upscale", "upscale_factor",
    "use_bounding_box", "use_checkpoint", "use_sam_cell", "use_sam_nucleus",
    "use_sam_pathogen", "val_split", "verbose", "visualize", "volcano", "weight_decay",
    "width_height", "x_lim", "track_outlier_zscore",
})

#: Keys added to the map by the regroup. They were previously offered by a
#: module but had no category, so they rendered ungrouped. Extending this set
#: is fine; it exists so that "the union grew" is always a deliberate act.
#: Settings RETIRED on 2026-08-11, at the maintainer's instruction to
#: "remove dead settings entirely". They used to live in a ``DEAD_SETTINGS``
#: registry that kept them declared so an old CSV could be told what to use
#: instead; that registry is gone and so are they. Named here, once, so a key
#: legitimately dropping out of the category map is distinguishable from one
#: that fell out by accident -- which is the whole point of this file.
KEYS_RETIRED = frozenset({
    "ops_ph_batch_size",
    # Feature 418 removes post-segmentation watershed splitting and merging
    # by boundary intensity. Mean-intensity bounds are new controls, not
    # replacement names for any value held by these retired settings.
    "cell_minimum_area_to_split", "cell_min_watershed_distance",
    "cell_intensity_threshold", "cell_intensity_merge", "cell_intensity_split",
    "nucleus_minimum_area_to_split", "nucleus_min_watershed_distance",
    "nucleus_intensity_threshold", "nucleus_intensity_merge", "nucleus_intensity_split",
    "pathogen_minimum_area_to_split", "pathogen_min_watershed_distance",
    "pathogen_intensity_threshold", "pathogen_intensity_merge", "pathogen_intensity_split",
    "organelle_minimum_area_to_split", "organelle_min_watershed_distance",
    "organelle_intensity_threshold", "organelle_intensity_merge", "organelle_intensity_split",
    # RETIRED into `object_filters` rows on 2026-09-25, item 511: "RETIRE
    # Mask's old per-object {obj}_min_area, _max_area, _min_intensity,
    # _max_intensity settings from the form" (the maintainer). An old file's
    # values become `area` / `intensity_mean` rows when it is loaded.
    "cell_min_area", "cell_max_area", "cell_min_intensity", "cell_max_intensity",
    "nucleus_min_area", "nucleus_max_area", "nucleus_min_intensity",
    "nucleus_max_intensity",
    "pathogen_min_area", "pathogen_max_area", "pathogen_min_intensity",
    "pathogen_max_intensity",
    # RENAMED to `nontargeting_control_grnas` on 2026-09-10, instruction
    # 364, and the last of the seven. `controls` is a common word doing
    # four jobs -- a figure panel key, a sweep payload field, a dependency
    # token and a column constant all spell it the same -- and only the
    # setting moved. Its own tooltip already said the true meaning
    # ("Non-targeting control gRNA identifiers"), and `object_roles` had
    # carried a LABEL OVERRIDE for it, whose comment is the argument for
    # the rename: "`controls` names guide or gene identifiers, whereas the
    # neighbouring control settings name wells."
    "controls",
    # RENAMED to `window_length` on 2026-09-09, instruction 364. "Expected
    # end" reads as a coordinate and the value is a LENGTH -- the
    # parameter's own docstring had to say "window *length*, not an end
    # coordinate", which is a name explaining itself away. The new name is
    # categorised in its place, `validate.RETIRED_SETTINGS` maps the pair,
    # and `settings._fold_renamed_settings` moves an old key onto the new
    # one before any default is filled in, so a settings file in the wild
    # keeps working.
    "expected_end",
    # THE EIGHT THE PACKAGE READ NOWHERE, retired 2026-09-09 (357-Q4).
    # Each had exactly one consumer and it was the setting's own defaults
    # setter. Two of them documented a job they did not do: `mask_array`
    # claimed to choose the labelled plane for the 'array' stream method
    # while `stream_dataset` takes it from `object_array` for both, and
    # `load_path_regex` claimed to select already-exported crops while
    # nothing consulted it.
    "denoise", "load_path_regex", "mask_array", "normalization",
    "normalization_scope", "normalize_plots", "save_to_db", "visualize",
    # RENAMED to `min_observations_per_hit` on 2026-09-09, instruction 364.
    # "min_n" is the minimum of an unnamed n, and the tooltip had to say
    # which n twice over: "gRNA hits need n_grna > min_n, gene hits need
    # n_gene > min_n".
    "min_n",
    # RENAMED to `min_cells_per_well` on 2026-09-09, instruction 364.
    # It counts cells and drops WELLS, and the count is per well --
    # which the tooltip has to say because the name does not.
    "min_cells_per_well",
    # FOLDED into `gradient_accumulation_steps` on 2026-09-09, instruction
    # 364. The boolean sat beside the step count and could contradict it:
    # `gradient_accumulation: false` with the default four steps says two
    # things at once, and `steps = 1` already IS the off position.
    # `spacr.settings._fold_gradient_accumulation` migrates a stored
    # `false` to one step, and `validate.RETIRED_SETTINGS` tells an old
    # settings CSV what replaced it.
    "gradient_accumulation",
    # MERGED into `min_cells_per_well` on 2026-08-23, at the maintainer's
    # instruction ("Merge the names, and fix whatever breaks, never mind
    # old runs"). The two were one idea under two names that differ by
    # four letters: drop a well that holds too few cells. `min_cells_per_well`
    # did it before a regression fit, `minimum_cell_count` before the
    # machine-learning plate heatmap. They never appeared on the same
    # screen, so nobody could see they were different -- which is what made
    # the pair a trap rather than a choice.
    #
    # The surviving name is the one with the wider reach and the better
    # reading. Each module keeps its own default: 100 for a well entering a
    # fit, 25 for a heatmap tile.
    "minimum_cell_count",
    "all_to_mip", "barecode_length_1", "barecode_length_2",
    "class_1_threshold", "custom_measurement", "gene_weights_csv",
    "metadata_types", "nc", "nc_loc", "nucleus_loc", "pc", "pc_loc",
    "pick_slice", "postprocess_cell_masks", "postprocess_nucleus_masks",
    "postprocess_organelle_masks", "postprocess_pathogen_masks",
    "redunction_method", "remove_border_cells", "remove_border_nuclei",
    "remove_border_organelles", "remove_border_pathogens",
    "signal_direction", "skip_mode", "use_sam_cell", "use_sam_nucleus",
    "use_sam_pathogen",
    # Retired 2026-08-12. Verified dead before being named here: neither is
    # produced by any set_default_*/get_*_settings helper, neither is in
    # expected_types, and a grep of spacr/ finds no reader of either -- Tk
    # included. They were falling out of the category map with nothing to
    # say whether that was deliberate, which is the exact ambiguity this set
    # exists to remove.
    "highlight", "offset",
    # A GHOST, not a setting: `infection_xgb_proba` was in the Motility
    # Advanced category list, but the setting is `infection_xgb_proba_column`
    # -- whose DEFAULT VALUE is the string 'infection_xgb_proba'. The value
    # had been pasted into the category list beside the key it belongs to.
    "infection_xgb_proba",
    # Retired 2026-08-17 with instruction 132. `volcano` chose WHICH
    # coefficient table the volcano plot drew, genes or guides -- a question
    # the interactive volcano now answers by right-click, on every tab at
    # once, from `level`. `set_default_*` pops it, nothing reads it, and it
    # has neither an expected_types entry nor a default, so leaving its name
    # in a category made the panel offer a control that could not be built.
    "volcano",
    # RENAMED, not removed, on 2026-08-17 with instruction 133: "change the
    # toxo settings to Toxoplasma". `get_perform_regression_default_settings`
    # migrates an old CSV's value onto the new key and pops this one, so the
    # panel offers one control for one question. `ml._toxoplasma_is_on` still
    # accepts either spelling, so a caller handing ml.py a raw dict with the
    # old key keeps working.
    "toxo",
    # NOTE ON THE 230 SUPERSESSIONS: `crop_source`, `file_metadata`,
    # `file_type` and `coordinate_columns` are NOT here. They are superseded
    # as CONTROLS and hidden from the panel by `_APP_HIDDEN_KEYS`, but the
    # runtime still reads them -- so they stay in the settings dict and in
    # the category map, because an uncategorised key renders ungrouped
    # rather than not at all. Retired means GONE, and these are not.
    #
    # `png_type` was already the older half of the path-filter pair and is
    # popped from the defaults; it left the category map with the 230
    # rename that retired the rest of that pair.
    "png_type",
    # REMOVED 2026-08-21 with instruction 229. `metadata_type_by` named the
    # column a class is defined by, which is the Classes editor's own column
    # field; `measurement_rules` was a second vocabulary for "a class is a
    # rule about a column", written as hand-edited JSON because it had no
    # editor. `io._class_column` honours the first as a fallback so an old
    # CSV runs unchanged.
    "metadata_type_by", "measurement_rules",
    # REMOVED 2026-08-21 with instruction 211. The page size is a
    # consequence of the container size and the image size, so a configured
    # count could only contradict the geometry.
    "cells_per_page",
    # REPLACED 2026-08-21 by `train_channels` (230 A): the channels that
    # matter are the ones the model sees. `deep_spacr_defaults` moves an old
    # file's value across before any default lands.
    "extract_channels",
    # RETIRED 2026-08-22. Five keys that were offered and read by nothing:
    # each was checked against expected_types, the set_default_* helpers and
    # a grep of spacr/ (Tk included) before being named here.
    #   compartments      -- superseded by the per-role object settings; a
    #                        measure run derives what it measures from the
    #                        masks it was given.
    #   compression       -- an HDF5 argument from a storage backend spaCR
    #                        stopped writing.
    #   split_axis_lims   -- one of the plot-axis settings that went with
    #                        instruction 135, when the limits stopped being
    #                        settings and became something you change on the
    #                        plot.
    #   upscale, upscale_factor -- a Cellpose-1 resize that Cellpose 4 does
    #                        itself from `diameter`.
    "compartments", "compression", "split_axis_lims",
    "upscale", "upscale_factor",
    # RETIRED outright on 2026-09-14, instruction 364, approved by the
    # maintainer on 2026-09-09 with the rest of the retirement group. `grna`
    # was DECLARED ONLY BY `get_map_barcodes_default_settings`, which nothing
    # under `spacr/` calls, and its own tooltip said so in as many words:
    # "it exists only in get_map_barcodes_default_settings, which no pipeline
    # calls, so changing it has no effect on any run".
    # `settings['grna']` and `settings.get('grna')` appear nowhere.
    # The live equivalent is `grna_csv`, read by `generate_barecode_mapping`.
    #
    # IT IS HERE AND NOT IN A RENAME LIST because nothing replaces it for a
    # user: `grna_csv` was always the key that worked, so an old settings CSV
    # naming `grna` was never doing anything and `validate.RETIRED_SETTINGS`
    # maps it to "" -- withdrawn, no replacement -- rather than pointing at a
    # key the user was probably already setting.
    #
    # `barcodes`, its sibling in the same dead factory and approved in the
    # same breath, was HELD until 2026-09-19 because a reviewed zh_CN
    # translation was pinned to its tooltip. The maintainer decided that day
    # to withdraw the record and retire the key ("Retire both", with
    # `Toxoplasma`, which was never in a category and so is not listed).
    "grna", "barcodes",
})


from spacr.division_prediction import PREDICTION_DEFAULTS  # noqa: E402
from spacr.host_pathogen import TITRATION_DEFAULTS, TRANSLOCATION_DEFAULTS  # noqa: E402
from spacr.gene_function import _DEFAULTS as GENE_FUNCTION_DEFAULTS  # noqa: E402
from spacr.gene_graph import _DEFAULTS as GENE_GRAPH_DEFAULTS  # noqa: E402
from spacr.gene_knowledge import _DEFAULTS as GENE_KNOWLEDGE_DEFAULTS  # noqa: E402

KEYS_ADDED_BY_REGROUP = frozenset({
    # 1252: the granularity prefilter, the sizes of the foci family and the
    # OPS name of feature_definitions.
    "foci_sigma_px", "foci_sigma_um", "foci_threshold",
    "foci_tophat_radius_px", "foci_tophat_radius_um",
    "ops_ph_feature_definitions", "ops_ph_granularity_prefilter",
    "profile_granularity_prefilter",
    "ops_replay_cellpose_weights", "ops_reuse_unprovenanced_objects",
    "ops_replay_old_settings",
    "ops_sbs_store_pixels", "ops_sbs_keep_raw", "ops_seal_store",
    # 1146b: mitotic-call condensation terms (the rule and its per-term z thresholds).
    "ops_mitotic_rule", "ops_mitotic_term_z",
    # 1033, alpha: the dataset threshold tuner (ops_decode_threshold_mode
    # 'dataset'), in Decoys & auto thresholds.
    "ops_decode_target_fdr", "ops_decode_split_guard", "ops_decode_dataset_weights",
    "ops_decode_target_fdr_reference", "ops_brieflow_fair_fdr", "ops_decode_dataset_rule",
    "ops_brieflow_yield", "ops_brieflow_split_read",
    # 1024, alpha, schema 967: nucleus fragments and cell-less nuclei, in the
    # one shared pairing (Measure Features and OPS Nucleus pairing α).
    "nucleus_fragment_merge", "nucleus_fragment_max_gap_px",
    "nucleus_fragment_min_solidity", "nucleus_fragment_max_dip",
    "cellless_nuclei", "cellless_nucleus_max_distance_px",
    "nucleus_fragment_min_contact_px", "nucleus_fragment_max_valley_dip",
    "nucleus_fragment_max_area_rel",
    "ops_ph_nucleus_fragment_min_contact_px", "ops_ph_nucleus_fragment_max_valley_dip",
    "ops_ph_nucleus_fragment_max_area_rel",
    "ops_ph_nucleus_fragment_merge", "ops_ph_nucleus_fragment_max_gap_px",
    "ops_ph_nucleus_fragment_min_solidity", "ops_ph_nucleus_fragment_max_dip",
    "ops_ph_cellless_nuclei", "ops_ph_cellless_nucleus_max_distance_px",
    # Items 1028/1029 (alpha): keep every nucleus of a cell, and one shared
    # small-fragment merge, in the one pairing (no schema row: off by default).
    "extra_nuclei", "merge_small_nuclei_px",
    "ops_ph_extra_nuclei", "ops_ph_merge_small_nuclei_px",
    # Item 1130b (alpha): smallest nucleus 'grow' rescues; off with 'grow'.
    "cellless_grow_min_nucleus_px", "ops_ph_cellless_grow_min_nucleus_px",
    # Item 1107 (alpha): split a cell between its nuclei; off by default.
    "shared_cell_split", "shared_cell_split_min_nucleus_px",
    "ops_ph_shared_cell_split", "ops_ph_shared_cell_split_min_nucleus_px",
    # Item 1107d (alpha): the cell model cellprob map as the 'evidence' split
    # boundary signal, in memory only; off by default.
    "ops_ph_shared_cell_split_cellprob",
    # Item 1031, schema 971: the tile origin of every well-tile conversion.
    "ops_tile_origin",
    # Item 1025 (alpha, schema 969): SBS cell segmentation (OPS SBS cells α).
    "ops_sbs_cell_method", "ops_sbs_cell_model", "ops_sbs_cell_threshold",
    "ops_read_assignment",
    # Item 1052 (alpha): the nucleus_first bleed gate (no schema row: default unchanged).
    "ops_nucleus_first_bleed_curve", "ops_nucleus_first_max_bleed",
    "ops_nucleus_first_min_reads",
    # Item 1063 (alpha): revote a decoded well from its field caches.
    "ops_decode_revote",
    # Item 1117: share of unreadable fields a phase may skip.
    "ops_max_failed_field_share",
    # Item 1061 (alpha): the ring owner rule (no schema row: off by default).
    "ops_ring_owner", "ops_ring_margin_px", "ops_ring_min_px", "ops_ring_max_px",
    "ops_ring_max_reads", "ops_ring_require_cell_label", "ops_ring_core_empty",
    "ops_ring_bleed_gate",
    # Item 1109 (alpha): capped auto-genotyping (off by default; schema row if one is needed: 1003).
    "ops_genotype_auto", "ops_err_decoy", "ops_err_split", "ops_err_silver",
    "ops_auto_reps", "ops_auto_seed", "ops_auto_min_silver",
    # L5 audit, schema 965: the ring of the outside profiling family.
    "profile_outside_rule", "ops_ph_profile_outside_rule",
    # Merge 4: one size-filter boundary rule; the legacy rule is kept for old files.
    "size_filter_inclusive",
    # 0aj P1b: split a source of several plates into plate folders (Mask).
    "split_plates",
    # 977, alpha: ops_phases, a settings file names its own OPS phases (OPS input).
    "ops_phases", "ops_require_versions",
    # 983 and 984, alpha: the image and crop formats, filed under Object Crops.
    "mask_image_format", "crop_image_format", "crops_per_shard",
    "crop_margin_px", "crop_zero_outside",
    # 879-882, alpha: the OPS profile path from stored cell tables and its
    # retrieval metrics, filed under OPS phenotype with the rest of 752.
    "ops_profile_cells", "ops_profile_wells", "ops_profile_run",
    "ops_profile_recipe", "ops_profile_min_cells", "ops_profile_active_filter",
    "ops_profile_shrinkage", "ops_profile_weighting", "ops_profile_similarity",
    "ops_reference_dir", "ops_eval_references", "ops_eval_split",
    "ops_eval_null_size", "ops_eval_heldout_folds", "ops_eval_decoys",
    "ops_eval_time_split", "ops_eval_covariates", "ops_deterministic_blas", "ops_blas_threads",
    # Per-cell nuisance regression of the profile features (alpha, off).
    "ops_profile_nuisance", "ops_profile_nuisance_fit", "ops_profile_phase_filter",
    # 1159, alpha: out-of-core profile path for large plates (off by default).
    "ops_profile_out_of_core", "ops_profile_scratch_dir",
    # 1159c, alpha: per-well or plate-wide clean of the profile features (default per well).
    "ops_profile_clean_scope",
    # 1166b, alpha: the aggregate phase's TVN engine (the one engine; 'legacy' replays old files).
    "ops_tvn_engine", "ops_profile_clean_memory_gb",
    # 1141d, alpha: guide-level TVN of the profile rows (off by default).
    "ops_profile_guide_tvn", "ops_profile_guide_tvn_whiten_epsilon",
    # 1141c, alpha: the profile recipe rows as their own settings.
    "ops_profile_impute", "ops_profile_outlier_filter", "ops_profile_pca_sample",
    "ops_profile_nt_grouping", "ops_profile_aggregation",
    # NEW SETTINGS (2026-11-09, BMC paper items 898-901 and 909-911, lane E).
    *PREDICTION_DEFAULTS, *TITRATION_DEFAULTS, *TRANSLOCATION_DEFAULTS,
    "timelapse_division_onset", "timelapse_division_onset_ci",
    "ml_eval_report", "ml_eval_split", "ml_eval_controls", "ml_eval_shuffle_seed",
    "ml_eval_shuffle_repeats", "ml_model_type", "ml_label_column", "ml_eval_classes",
    "ml_eval_features", "ml_eval_features_table", "ml_eval_join_column",
    "ml_eval_random_folds", "annotate_sample_n", "annotate_sample_seed",
    "annotate_sample_strata",
    # 899's CNN route (2026-11-12): held-out evaluation of Classify's network.
    "train_eval_split", "train_eval_controls", "train_eval_shuffle_seed",
    "train_eval_shuffle_repeats",
    "figure_condition_labels", "figure_model_labels", "figure_detections",
    "figure_mode_folder", "figure_segmentation_folder", "figure_score_folder",
    "figure_metric", "compare_permutations", "compare_seed", "figure_low_confidence",
    "figure_second_look", "figure_condition_aggregate", "figure_size_stat",
    "figure_scales", "figure_absolute_units", "figure_ratio_floor",
    "figure_scale_permutations", "figure_scale_seed",
    # 888, alpha: the module atlas of the OPS modules phase.
    "ops_modules_runs", "ops_modules_precomputed_embedding",
    "ops_modules_profiles", "ops_modules_driver_profiles",
    # 908, alpha: the MitoCarta and external-module benchmark.
    "ops_eval_mitocarta", "ops_eval_external_modules", "ops_eval_arms",
    # NEW SETTINGS (2026-11-10, lane K): Measure's vacuole signal channel
    # (item 898) and Plaque mode's per-well size readouts (item 911).
    "vacuole_signal_channel", "plaque_size_readouts",
    # 884-886, alpha: the gene graph, the protein-knowledge blocks and the
    # screen x knowledge fusion, four headings of their own each.
    *GENE_GRAPH_DEFAULTS, *GENE_KNOWLEDGE_DEFAULTS, *GENE_FUNCTION_DEFAULTS,
    # NEW SETTINGS, not a regrouping: Mask's pixel-size diameter default and
    # per-image diameter estimate, and the ML classifier's class list.
    "pixel_size_um", "estimate_diameters_per_image", "ml_classes",
    # Recruitment and replication: publication panels and their filters.
    "panels", "condition_order", "condition_labels", "figures",
    "exclude_edge_objects", "max_vacuoles_per_cell", "control_color_by", "background_filters", "min_solidity", "merged_dir", "background_mask_channel", "confounder_filter",
    "report", "report_tiles_per_condition", "report_tile_size", "report_tile_seed",
    "report_tile_channels", "report_max_conditions_per_row", "report_layout",
    "well_qc", "well_qc_mad", "well_qc_measures", "object_qc", "object_qc_mad", "object_qc_measures", "qc_group", "outlier_points",
    "outlier_points_method", "representative_crops", "representative_crops_n", "x_axis_style", "condition_factors", "factor_order", "bracket_pairs",
    "max_area_quantile", "bin_labels", "field_qc_min_objects",
    # Measure: raw or stretched crop intensities (2026-11-07).
    "crop_intensity",
    # Classify: fixed crop scaling and the preprocessing contract (2026-11-07).
    "crop_scaling", "crop_scale_clip", "crop_scale_file", "preprocessing_mismatch",
    "input_statistics",
    "control_shuffled_labels",
    # Recruitment: field QC and confounder adjustment.
    "field_qc", "field_qc_mad", "field_qc_min_cells",
    "field_qc_max_pathogens_per_cell", "field_qc_columns",
    "confounder_covariates", "adjust_covariates", "adjust_log_outcome",
    # Map Barcodes: the sequencer the reads came from, checked against headers.
    "sequencer",
    # Regression drug-screen mode: response source, plate map and treatment columns.
    "screen_type", "drug_data", "drug_table", "treatment_map", "drug_column",
    "concentration_column", "concentration_unit", "vehicle_control",
    "replicate_column",
    # item 441: explicit plate-scoped well mapping for indexed ScanR filenames.
    "metadata_well_map",
    # item 631: the Measure RAM guard switch
    "ram_guard",
    "object_filters",
    "psf_measurement_source",
    "mask_src", "test_src", "test_mask_src", "save_path", "channel_axis",
    "min_train_masks", "max_train_images", "nimg_per_epoch", "nimg_test_per_epoch",
    "scale_range", "save_every", "save_each",
    "hp_vacuole_table", "hp_vacuole_prefix", "hp_reference_table",
    "hp_reference_prefix", "hp_marker_channels", "hp_marker_thresholds",
    "hp_parasite_table", "hp_parasite_parent", "hp_count_column",
    "image_qc_mode", "image_qc_channels", "image_qc_min_focus",
    "image_qc_max_saturation", "image_qc_saturation_level", "image_qc_max_nonfinite",
    # NEW SETTINGS, not a regrouping (item 559, 2026-09-27): the learned
    # image-quality classifier, appended to the Image Quality category.
    "image_qc_classifier", "image_qc_classifier_model",
    "image_qc_classifier_labels", "image_qc_classifier_threshold",
    # NEW SETTINGS, not a regrouping (item 564, 2026-09-28): the generative
    # counterfactuals, appended to the Activation Maps category.
    "counterfactuals", "counterfactual_crops", "counterfactual_epochs",
    # item 564 (2026-10-03): the per-condition counterfactual target.
    "counterfactual_condition",
    # item 564 (2026-10-03): the chosen counterfactual target.
    "counterfactual_target",
    # item 564 (d050bc6d4, 2026-10-04): the diffusion counterfactual generator.
    "counterfactual_generator",
    # F564 structure objective and inversion strength, published 2026-10-15.
    "counterfactual_strength", "counterfactual_structure_weight",
    # F564 verified local checkpoint reuse (9bfaea5901).
    "counterfactual_checkpoint", "counterfactual_checkpoint_sha256",
    "minimum_object_size",
    "plaque_well_resize", "plaque_well_resize_side", "plaque_well_resize_max_factor",
    "plaque_pixels_per_um", "plaque_formation_hours", "plaque_estimate_growth",
    "plaque_growth_reference_um", "plaque_growth_reference_hours",
    "replication_method", "tta_enabled", "tta_rotations", "tta_horizontal_flip",
    "tta_vertical_flip", "tta_aggregation", "tta_min_agreement", "tta_max_std",
    "psf_operation", "psf_source", "psf_path", "psf_image_sampling_um",
    "psf_kernel_sampling_um", "psf_fwhm_um", "psf_iterations",
    # 509, 2026-09-25: the objective missing PSF calibration is inferred from.
    "psf_objective",
    # 508, 2026-09-25: the Make Masks enhancement chain as Mask settings.
    "enhance_background", "enhance_background_radius", "enhance_background_scale",
    "enhance_denoise", "enhance_denoise_strength",
    "enhance_percentile_clip", "enhance_percentile_low", "enhance_percentile_high",
    "enhance_gamma", "enhance_log", "enhance_log_gain", "enhance_sqrt",
    "enhance_clahe", "enhance_clahe_tile", "enhance_clahe_clip", "enhance_equalize",
    "enhance_sharpen", "enhance_sharpen_radius", "enhance_sharpen_amount",
    # 468, 2026-09-21: Plaque Assay's Plaque/Figure mode and the Figure
    # mode's detector, text reading and review switch.
    "plaque_mode", "figure_detector", "figure_imgsz", "figure_confidence",
    "figure_read_text", "confirm_annotations",
    # 426, 2026-09-21: the weights Cellpose training starts from.
    "base_model",
    # 468, 2026-09-21: Figure mode's text-detection knobs.
    "text_reach_above", "text_reach_left", "text_reach_below", "text_use_above", "text_use_left", "text_use_below", "text_panel_reach", "text_min_confidence", "text_ignore", "text_order", "text_separator", "text_reread", "text_reread_scale",
    # 503, 2026-09-25: the legacy Cellpose 3 settings group.
    "cellpose3_add_nucleus_channel", "cellpose3_size_model",
    "cellpose3_resample", "cellpose3_augment", "cellpose3_percentile_low",
    "cellpose3_percentile_high",
    # Feature 418: absolute object-mean intensity bounds in each own channel.
    # Numbered organelle slots use the existing dynamic registry expansion.
    "cell_min_intensity", "cell_max_intensity",
    "nucleus_min_intensity", "nucleus_max_intensity",
    "pathogen_min_intensity", "pathogen_max_intensity",
    "organelle_min_intensity", "organelle_max_intensity",
    # 364, 2026-09-12: three organelle preprocessing settings that
    # `spacr/io.py` had READ since the per-channel loop was written and
    # nothing declared, so organelle was the only object channel whose
    # background could not be removed.
    "remove_background_organelle", "organelle_background",
    "organelle_signal_to_noise",
    # THE OTHER HALF OF A RENAME, and it appears here rather than only in
    # KEYS_RETIRED because a rename is a key leaving AND a key arriving.
    # `controls` -> `nontargeting_control_grnas`, 2026-09-10, the last of
    # instruction 364's seven. Nothing about the panel changed: the same
    # control sits in the same category with the same tooltip, under a
    # name that says what it holds.
    "nontargeting_control_grnas",
    # ---- the bystander split, instruction 388 ---------------------------
    # NEW SETTINGS RATHER THAN A REGROUPING, and they arrive together
    # because neither is usable alone: the flag decides whether the column
    # family is written and the reach decides what it says. Both sit in
    # Measurements beside `spatial_measurements`, which answers the same
    # kind of question about the same objects.
    "bystander_measurements",
    "bystander_reach_in_diameters",
    # ---- optical pooled screening, folded onto Align & Stitch ----------
    # They arrived together from `spacr.ops_settings.OPS_CATEGORIES`
    # and were declared as one block rather than reasoned about one at a
    # time: they were a whole module's settings, not a regrouping of
    # existing ones. When the old OPS engine was deleted (372) the
    # 53 only it read left the map with it; these 5 and
    # `ops_gpu` below are what `spacr.ops_engine.run_ops` reads.
    #
    # `plate` is NOT here, and that is the point of the list. OPS shares it
    # with the rest of spaCR and it keeps its existing home; listing a
    # setting under two headings is not a display preference, because Tk
    # renders each copy and Qt drops all but the first.
    "cellpose_diameter", "ops_sbs_nucleus_model", "dst_root", "genotype_source",
    "n_workers",
    # `ops_gpu` arrived after the other 57, on 2026-09-09: OPS shipped with
    # no hardware control at all, and both its GPU-capable steps -- the tile
    # registration's FFTs and the Cellpose outlines -- were deciding for
    # themselves. It is `ops_gpu` and not `gpu` because Image UMAP already
    # owns `gpu` with a different meaning.
    "ops_gpu",
    # Eight more on 2026-09-19, and they are the module constants 372 said
    # were "measured on this plate" being made settable. `run_ops` reads
    # each of them and falls back to the measured value when the box is
    # empty, so the shipped behaviour is unchanged and another acquisition
    # no longer needs the package edited: `phenotype_source` is A4's input,
    # `ops_library` the guide CSV that was a keyword of `run_ops` only,
    # `ops_base_channels`, `ops_read_threshold`, `ops_raster_overlap`,
    # `ops_window_overlap` and `ops_footprint` the five numbers, and
    # `ops_store_reads` whether the ops_reads table is written.
    "phenotype_source", "ops_library", "ops_base_channels",
    "ops_read_threshold", "ops_raster_overlap", "ops_window_overlap",
    "ops_footprint", "ops_store_reads",
    # `ops_spot_detector`, native or the opt-in SpotNet (475, 2026-09-25).
    "ops_spot_detector",
    # The alpha OPS phenotype path and decode settings (items 752 and 789,
    # 2026-11-05): read assignment, channel registration, unmixing, the
    # phenotype segmentation and measurement, and per-gene statistics.
    "ops_bootstrap", "ops_cell_rule", "ops_channel_registration",
    "ops_control_prefix", "ops_crosstalk", "ops_design",
    "ops_merge_threshold", "ops_min_fraction", "ops_min_reads",
    "ops_mitotic_dna_z", "ops_ph_batch_size", "ops_ph_cell_channel",
    "ops_ph_cell_diameter", "ops_ph_cell_model", "ops_ph_channels",
    "ops_ph_downsample", "ops_ph_nucleus_diameter", "ops_ph_nucleus_model",
    "ops_ph_sites", "ops_ph_texture", "ops_read_mismatches",
    "ops_single_read_quality",
    # Flat-field corrected phenotype segmentation (schema 974, item 1035).
    "ops_ph_segment_flatfield",
    # The OPS aggregate options (items 851 and 858, 2026-11-07): the
    # calibrated gene null, the tested features, a swappable genotype
    # table, well-subset and interphase pooling, and the feature QC.
    "ops_pvalue_null", "ops_test_features", "ops_genotype_table",
    "ops_pool_wells", "ops_pool_interphase", "ops_feature_qc",
    # Core ownership, flat-field correction and Funk et al.'s features
    # (items 852, 853 and 857, 2026-11-07).
    "ops_ownership", "ops_flatfield", "ops_flatfield_maps",
    "ops_flatfield_fields", "ops_flatfield_field_list",
    "ops_ph_funk_features",
    # Zernike moments, failed-field and non-finite-row drops (860-862).
    "ops_ph_zernike", "ops_drop_failed_fields", "ops_drop_nonfinite_rows",
    # Phenotype run v2: merged/, tables, crops, second acquisition (871).
    "ops_merged_root",
    "ops_merged_flatfield",
    "ops_merged_dtype",
    "ops_merged_save_sbs",
    "ops_crop_per_guide",
    "ops_crop_size",
    "ops_crop_channels",
    "ops_crop_flatfield",
    "ops_crop_seed",
    "ops_crop_all_nt",
    "ops_crop_control_fraction",
    "ops_crop_masks",
    "ops_max_files_per_folder",
    "ops_ph_secondary_channels",
    "ops_ph_secondary_registration",
    "ops_ph_secondary_window",
    "ops_ph_secondary_fallback",
    # Second-acquisition acceptance by NCC (item 1212, schema 1164).
    "ops_ph_secondary_accept",
    "ops_ph_secondary_min_ncc",
    # Registration of every phenotype file (item 1212, schema 1165).
    "ops_ph_register_files",
    "ops_ph_register_target",
    "ops_ph_register_sources",
    "ops_ph_register_never",
    "ops_ph_register_riders",
    "ops_ph_reimage_measure",
    "ops_ph_register_bandpass_sigmas",
    "ops_ph_register_min_ncc_bandpass",
    # The edge estimator of nuclear/cytoplasmic file pairs (item 1212b, schema 1175).
    "ops_ph_register_estimators",
    "ops_ph_register_edge_sigmas",
    "ops_ph_register_min_ncc_edge",
    "ops_ph_register_max_spread_edge",
    # The shift of a rejected field and the well QC (item 1212c, schema 1176).
    "ops_ph_register_fallback",
    "ops_ph_register_neighbours",
    "ops_ph_register_min_accepted",
    "ops_ph_register_weak_ncc",
    "ops_ph_register_max_residual",
    # Rotation and scale of a second acquisition (item 1219, schema 1181).
    "ops_ph_register_linear",
    # The flat-field maps a run builds itself (item 1216, schema 1177).
    "ops_flatfield_build",
    "ops_flatfield_fields_per_well",
    # Final maps from all masks of the plate (item 1180, schema 1182).
    "ops_flatfield_final_map",
    "ops_flatfield_skip_wells",
    # The in-field warp of the phenotype files (item 1212, schema 1166).
    "ops_ph_secondary_warp",
    "ops_ph_secondary_warp_order",
    # Subpixel cycle registration (item 1214, schema 1168).
    "ops_cycle_subpixel",
    "ops_stitch_subpixel",
    "ops_stitch_robust_solve", "ops_read_edge_margin", "ops_cycle_interpolation",
    # The pixel fallback judged on its own FDR (item 1214, schema 1169) and
    # decodes without decoys declared (item 1214, schema 1170).
    "ops_decode_fdr_per_source",
    "ops_decoys_declared_off",
    # Declared damaged raw tiles (item 1214 lane 5, schema 1174).
    "ops_raw_exclusions_file",
    "ops_ph_measure_gpu",
    # Cross-field ownership of phenotype cells (874).
    "ops_cross_field_ownership",
    "ops_cross_field_metric",
    "ops_cross_field_min_overlap",
    "ops_cross_field_policy",
    # Seam ownership: nearest field centre (schema 963).
    "ops_cross_field_rule",
    # Seam owner: one linked centroid per cell (item 1026, schema 970).
    "ops_cross_field_owner_centroid",
    "ops_cross_field_radius_px",
    # OPS run report: counts against a published table (875).
    "ops_reference_counts",
    "ops_reference_counts_level",
    "ops_reference_shuffles",
    "ops_reference_seed",
    # Fields missing from the source are recorded once (872, B18).
    "ops_retry_missing",
    "ops_crop_flat_mean_one",
    # Phenotype run infrastructure, Part B (872).
    "ops_ph_acquisitions",
    "ops_ph_pipeline",
    "ops_ph_measure_workers",
    "ops_ph_stage_dir",
    "ops_ph_stage_ahead",
    "ops_ph_stage_threads",
    "ops_ph_segment_overlap",
    "gpu_fields_in_flight",
    "ops_decode_read_threads",
    "ops_etest_workers",
    "preload_threads",
    "ops_ph_measure_gpu_check",
    "ops_archive_root",
    "ops_archive_verify",
    "ops_archive_delete_local",
    "ops_gpu_admission",
    "ops_gpu_idle_checks",
    "ops_gpu_min_process_mib",
    "ops_gpu_vram_cap_gb",
    "ops_gpu_ignore_process_patterns",
    "ops_tables_integer_keys",
    "ops_tables_layout",
    "ops_storage",
    "ops_store_row_copy",
    "ops_stress_report",
    # TVN profiles for the OPS aggregate phase (item 854, 2026-11-07).
    "ops_profile_normalisation", "ops_tvn_mode", "ops_tvn_pca_sample",
    "ops_tvn_seed", "ops_tvn_components", "ops_tvn_whiten_epsilon",
    "ops_well_statistics",
    # Cluster benchmarks and consensus clustering (item 855, 2026-11-07).
    "ops_cluster_benchmark", "ops_benchmark_corum", "ops_benchmark_kegg",
    "ops_benchmark_string", "ops_reference_clusters", "ops_cluster_target",
    "ops_cluster_resolutions", "ops_cluster_seed", "ops_consensus_runs",
    # A trained mitotic classifier (item 856, 2026-11-07).
    "ops_mitotic_model",
    # Item 873: the decode rule (a) + S2 settings.
    "ops_decode_preset",
    "ops_registration_refine_px",
    "ops_spot_min_peak",
    "ops_spot_overrule_share",
    "ops_decode_library_calibration",
    "ops_calibration_passes",
    "ops_calibration_min_labels",
    "ops_decode_runner_up",
    "ops_runner_up_margin",
    "ops_decode_impute_missing_cycles",
    "ops_assign_by_cell_territory",
    "ops_tie",
    "ops_decode_quality_weighted",
    "ops_vote_weight_floor",
    "ops_decode_pixel_fallback",
    # The pixel fallback gated by the read vote (schema 964).
    "ops_pixel_read_gate",
    # The top-guide share a call needs and the neighbour reach (schema 966).
    "ops_min_top_share",
    "ops_read_neighbour_reach",
    # The spanning-children switch of the nucleus and cell ownership (schema 968).
    "ops_ph_spanning_merge",
    "spanning_merge",
    # The stock Cellpose-SAM weights of OPS segmentation (schema 975).
    "ops_cellpose_model",
    "ops_pixel_percentile",
    "ops_pixel_radius",
    "ops_pixel_min_pixels",
    "ops_pixel_min_fraction",
    "ops_pixel_quality",
    "ops_decoy_library_k",
    "ops_decoy_seed",
    "ops_guide_scaffolds",
    "ops_guide_upstream",
    "ops_decoy_max_run",
    "ops_decoy_multiplicity",
    "ops_ph_merged_export",
    "ops_fdr_scale",
    "ops_decode_skip_unplaced_sites",
    "ops_store_field_cache",
    "ops_store_values_raw",
    # Items N6 and N7 (schema 972): raw pre-pairing masks and the field
    # cache's spot floor.
    "ops_store_raw_masks", "ops_read_cache_floor",
    # Items 876 and 877: the false-call model and the genotype confidence.
    "ops_decode_qc",
    "ops_decode_qc_model",
    "ops_decode_qc_features",
    "ops_decode_qc_split",
    "ops_decode_qc_seed",
    "ops_decode_qc_max_calls",
    "ops_decode_qc_bleed_panel",
    "ops_decode_qc_depth_curve",
    "ops_genotype_confidence",
    "ops_confidence_model",
    "ops_confidence_calibration",
    "ops_confidence_bins",
    "ops_confidence_seed",
    "ops_confidence_min",
    # Item 878: the per-cell comparison with other pipelines' calls.
    "ops_compare_tables",
    "ops_compare_match_px",
    "ops_compare_fields",
    # Item 922: matching spaCR's cells to a reference pipeline's by mask overlap.
    "ops_compare_match", "ops_compare_reference_masks", "ops_compare_spacr_masks",
    "ops_compare_reference_objects", "ops_compare_iou", "ops_compare_reference_calls",
    "ops_compare_call_columns", "ops_compare_spacr_calls", "ops_compare_edge_policy",
    "ops_compare_mask_scale", "ops_compare_control_seed",
    # Gene-profile options of the aggregate phase (items 883, 887, 890, 891,
    # 902-907, 2026-11-09).
    "ops_aggregate_level", "ops_nt_rows", "ops_profile_weighting",
    "ops_guide_efficacy", "ops_guide_efficacy_iters",
    "ops_guide_efficacy_emax", "ops_profile_cell_cycle",
    "ops_profile_g1_sg2_split_log2", "ops_mitotic_source",
    "ops_penetrance", "ops_penetrance_folds", "ops_penetrance_nt_pool",
    "ops_penetrance_lambda", "ops_escapers", "ops_escaper_dbic",
    "ops_escaper_min_sep", "ops_phase_tests", "ops_phase_null",
    "ops_neighbour_effects", "ops_neighbour_receivers", "ops_neighbour_null_reps",
    "ops_neighbour_radius_px", "ops_neighbour_grid_px", "ops_neighbour_active",
    "ops_tvn_fit_cells",
    "ops_profile_shrinkage", "ops_profile_shrinkage_prior_df",
    "ops_profile_generic_axes", "ops_profile_essential_axis_min_rho",
    "ops_profile_similarity", "ops_guide_null_size",
    "ops_profile_responder_alpha", "ops_profile_space",
    "ops_fusion_blocks",
    # 2026-11-12: the image-based profiling families of spaCR's measurement
    # module (Measure and the OPS phenotype path) and the granularity
    # sieve's subsampling.
    "profile_features", "profile_granularity_subsample",
    "ops_ph_profile_features", "ops_ph_granularity_subsample",
    "cytoskeleton_channels", "ops_ph_cytoskeleton_channels",
    # Item 912: the nuclear-median DNA flat-field map (2026-11-10).
    "ops_flatfield_nuclear_channel", "ops_flatfield_nuclei",
    "ops_flatfield_dark", "ops_flatfield_nuclear_maps",
    "ops_flatfield_block_px", "ops_flatfield_fit", "ops_flatfield_sigma_px",
    "ops_flatfield_ridge", "ops_flatfield_floor", "ops_flatfield_centre_cells",
    "ops_flatfield_lookup", "ops_flatfield_map_grid",
    "ops_flatfield_centre_offset", "ops_flatfield_field_px",
    "ops_flatfield_min_objects",
    "ops_flatfield_holdout_fields", "ops_flatfield_holdout_n",
    "ops_flatfield_seed", "ops_flatfield_holdout_images",
    "ops_flatfield_holdout_masks", "ops_flatfield_compare_maps",
    "ops_flatfield_radial_edges", "ops_flatfield_bootstrap",
    "ops_flatfield_bootstrap_seed", "ops_flatfield_min_bin_cells",
    # Item 913: shared copairs / EFAAR scoring (2026-11-10).
    "ops_scoring_inputs", "ops_scoring_genes", "ops_scoring_null_size",
    "ops_scoring_min_complex", "ops_scoring_references",
    "ops_scoring_cluster_jitter", "ops_scoring_cluster_seeds",
    "ops_scoring_workers", "ops_scoring_figures",
    # Item 923: CORUM r, STRING AUPRC and the zero-TPM hit rule (2026-11-11).
    "ops_scoring_metrics", "ops_scoring_corum_file", "ops_scoring_string_file",
    "ops_scoring_string_thresholds", "ops_scoring_corum_coverage", "ops_scoring_pca_variance",
    "ops_scoring_benchmark_genes", "ops_scoring_benchmark_seed", "ops_hits_feature_p",
    "ops_hits_fdr", "ops_hits_expression_table", "ops_hits_cell_line", "ops_hits_compartments",
    "ops_hits_min_cells", "ops_hits_reference_list",
    # Item 914: cell-state profiles and the mitotic index test (2026-11-10).
    "ops_profile_cell_state", "ops_profile_gene_universe",
    "ops_mitotic_index_test", "ops_mitotic_index_min_cells",
    "ops_mitotic_index_reference",
    # Items 915-917 (2026-11-10): overlap report, Leiden sweep, E-test.
    "ops_report_read_stage",
    "ops_report_overlap_zones",
    "ops_report_edge_bin_px",
    "ops_report_external_cells",
    "ops_report_external_max_px",
    "ops_cluster_rows",
    "ops_cluster_graph",
    "ops_cluster_knn",
    "ops_cluster_sweep_resolutions",
    "ops_cluster_seeds",
    "ops_cluster_target_clusters",
    "ops_cluster_shuffles",
    "ops_cluster_reference_dir",
    "ops_cluster_gene_list",
    "ops_cluster_published",
    # Item 941 (2026-11-13): the slow profiling families that 'profiling'
    # left out, added back on request in Measure and in OPS.
    "profile_optional_families",
    "ops_ph_profile_optional_families",
    # Item 931 (2026-11-13): feathered blending of the OPS sequencing
    # mosaic (OPS stage 1, seam arm none:feather).
    "ops_compose_blend",
    # Item 932 (2026-11-13): the genotyping decode speed-up -- registration
    # precision and backend, and the optional per-field diagnostics.
    "ops_registration_precision",
    "ops_registration_backend",
    "ops_field_diagnostics",
    # Item 933 (2026-11-13): the nuclear-median estimator of the general
    # illumination correction (the OPS flat-field of item 912).
    "illumination_nuclear_channel",
    "illumination_nuclei",
    "illumination_dark_per_plate",
    "illumination_block_px",
    "illumination_fit",
    "illumination_sigma_px",
    "illumination_ridge",
    "illumination_floor",
    "illumination_centre_cells",
    "illumination_lookup",
    "illumination_map_grid",
    "illumination_centre_offset",
    "illumination_min_objects",
    "illumination_holdout_n",
    "illumination_seed",
    "illumination_validate",
    # Item 939 (2026-11-13): automatic per-well genotyping thresholds from
    # decoys (S2-it1 arm iii).
    "ops_decode_threshold_mode",
    "ops_decode_fdr_max",
    "ops_decode_auto_grid",
    "ops_decode_auto_ci",
    "ops_decode_auto_tune_fraction",
    "ops_decode_auto_seed",
    # Item 942 (2026-11-14): joint tuning of spot detection and calling,
    # and the spacer-prefix decode's decoys and per-well tuning.
    "ops_decode_auto_spot_grid",
    "ops_decode_auto_objective",
    "ops_decode_auto_f_beta",
    "ops_decode_auto_unreachable",
    "ops_prefix_decoy_k",
    "ops_prefix_min_read_quality",
    "ops_prefix_threshold_tuning",
    "ops_prefix_fdr_target_pct",
    "ops_prefix_tuning_grid",
    # Item 949 (2026-11-16): near-miss decoys and the shuffle calibration of
    # the FDR scale (spacer-prefix and OPS decode).
    "ops_prefix_nearmiss_decoy_k",
    "ops_prefix_fdr_calibration",
    "ops_decode_fdr_calibration",
    "ops_never_barcode_k", "ops_never_barcode_seed", "ops_never_barcode_sets",
    "ops_never_error_model",
    # Item 967 (2026-11-17): the spacer-prefix cell call ignores minority
    # stray barcodes.
    "ops_prefix_minority_min_reads",
    # Item 995 (2026-11-20): field centring, a per-well fit and an external
    # mitotic call for Measure's DNA-content cell-cycle fit, and its OPS
    # profile method.
    "cell_cycle_field_centre",
    "cell_cycle_field_min_cells",
    "cell_cycle_fit_group",
    "cell_cycle_mitotic_column",
    # Item 1097: the S/G2 gate rule of the DNA-content fit.
    "cell_cycle_s_g2_gate",
    "ops_profile_cell_cycle_method",
    # Item 988 (2026-11-18): distance-aware read weights, the neighbour-bleed
    # discount and the multi-guide table in the guide call.
    "ops_read_distance_weight",
    "ops_read_distance_decay_px",
    "ops_read_distance_interior_px",
    "ops_read_distance_min_weight",
    "ops_read_neighbour_discount",
    "ops_prefix_bleed_in_recipe",
    "ops_prefix_distance_weight",
    "ops_prefix_distance_decay_px",
    "ops_prefix_distance_interior_px",
    "ops_prefix_distance_min_weight",
    "ops_prefix_weighted_quality",
    "ops_prefix_weighted_min_share",
    "ops_prefix_nuclei_masks",
    "ops_keep_multi_guide_cells",
    "ops_multi_guide_min_reads",
    # Item 982 small-well guard (2026-11-18): a small well keeps the
    # read-quality floor instead of tuning it.
    "ops_prefix_tuning_min_sites",
    # Item 919 frame fix (2026-11-19): painting-frame labels onto the sequencing frame.
    "ops_prefix_masks_frame", "cpg_align_source", "cpg_align_table",
    # Item 998 (2026-11-20): painting images moved into the mask frame.
    "cpg_painting_frame_shift",
    # Item 955 (2026-11-16): the matched-FDR sweep of prefix decodes.
    "ops_fdr_sweep_targets",
    "ops_fdr_sweep_max_distance",
    "ops_fdr_sweep_min_reads",
    "ops_fdr_sweep_rules",
    "ops_fdr_sweep_quality_quantiles",
    "ops_fdr_sweep_bootstrap",
    "ops_fdr_sweep_seed",
    "ops_fdr_sweep_shuffle_seeds",
    "ops_fdr_sweep_inputs",
    # Item 960 (2026-11-17): the OPS parameter grid search on tiles.
    "ops_grid_search", "ops_grid_params", "ops_grid_tiles",
    "ops_grid_tile_mode", "ops_grid_n_tiles", "ops_grid_seed",
    "ops_grid_run_id",
    # Item 961 (2026-11-17): in situ sequencing modes of the prefix decode.
    "ops_insitu_preset", "ops_barcode_layout", "ops_barcode_layout_file",
    "ops_call_sort", "ops_read_compartment", "ops_recomb_min_quality",
    # Items 936 and 940 (2026-11-13): stitch reader threads and edge
    # workers, and the placement seed file.
    "ops_stitch_read_threads",
    "ops_stitch_edge_workers",
    "ops_placement_seed",
    "ops_placement_seed_mode",
    "ops_placement_seed_export",
    "ops_placement_seed_check_pixels",
    "ops_placement_seed_tolerance",
    "ops_ph_placement_seed",
    # Item 947 (2026-11-14): the one phenotype acquisition to read from a
    # folder that holds two sharing a channel.
    "ops_ph_use_acquisition",
    # Item 951 (2026-11-15): stitch, objects and decode on chosen
    # sequencing sites only.
    "ops_sites",
    # Item 953 (2026-11-15): published comparators keep their own control
    # rows in the Fisher background.
    "ops_cluster_published_controls",
    # Item 959 (2026-11-16): spaCR's own sweep rows count the run's control
    # rows in the same Fisher background.
    "ops_cluster_sweep_controls_background",
    # Item 952 (2026-11-15): the read mode of the barcode reads (log, raw,
    # or chosen per well from decoys).
    "ops_read_mode",
    # Item 958 (2026-11-16): the objects phase resumes per window.
    "ops_objects_resume", "ops_objects_keep_windows",
    "ops_objects_windows_dir",
    # Item 970 (2026-11-17): pathogen and organelle objects in the OPS
    # phenotype path, set as in Mask Generation.
    "ops_ph_pathogen_channel", "ops_ph_pathogen_model",
    "ops_ph_pathogen_diameter", "ops_ph_pathogen_min_area",
    "ops_ph_organelle_channel", "ops_ph_organelle_morphology",
    "ops_ph_organelle_method", "ops_ph_organelle_model",
    "ops_ph_organelle_diameter", "ops_ph_organelle_min_area",
    # Item 968 (2026-11-17): the OPS power simulation.
    "ops_power_sim", "ops_power_calibration_run", "ops_power_mode",
    "ops_power_grid", "ops_power_sim_seeds", "ops_power_effect_types",
    "ops_power_scorers", "ops_power_sim_workers",
    # Item 964 (2026-11-17): the feature-information screen phase.
    "ops_feature_screen_old",
    "ops_feature_screen_new",
    "ops_feature_screen_cells",
    "ops_feature_screen_id_columns",
    "ops_feature_screen_label",
    "ops_feature_screen_guide",
    "ops_feature_screen_families",
    "ops_feature_screen_permutations",
    "ops_feature_screen_perm_unit",
    "ops_feature_screen_seed",
    "ops_feature_screen_ridge",
    "ops_feature_screen_greedy_threshold",
    "ops_feature_screen_mlp",
    "ops_feature_screen_device",
    "ops_feature_screen_dst",
    # Item 962 (2026-11-16): the OPS merge route (tile hash, well stitch
    # or automatic fallback) and its thresholds.
    "ops_merge_strategy", "ops_merge_stitch_source",
    "ops_merge_stage_positions", "ops_merge_min_votes",
    "ops_merge_min_match_fraction", "ops_merge_fallback_share",
    # Item 973 (2026-11-17): Voyager3, the clusters' biological roles from
    # UniProt facts through the user's AI provider.
    "ops_voyager3_enabled", "ops_voyager3_clusters",
    "ops_voyager3_cluster_column", "ops_voyager3_cluster_ids",
    "ops_voyager3_organism", "ops_voyager3_context", "ops_voyager3_provider",
    "ops_voyager3_model", "ops_voyager3_timeout",
    "ops_voyager3_shuffle_control", "ops_voyager3_resume",
    "ops_voyager3_answers_dir",
    # Item 980 (2026-11-18): Voyager3's model-free enrichment method.
    "ops_voyager3_method", "ops_voyager3_reactome", "ops_voyager3_corum",
    "ops_voyager3_enrichment_fdr",
    # Item 934 (2026-11-13): the OPS measurement switches in Measure --
    # Funk et al.'s object features, the explicit Zernike switch and
    # channel-named columns under Measurements, and the CPU/GPU self-check
    # under "GPU Measurement α".
    "funk_object_features",
    "zernike",
    "channel_names",
    "measure_gpu_check",
    "measure_gpu_check_rtol",
    # Item 930 (2026-11-13): per-tile affine alignment of phenotype fields
    # to the sequencing nuclei (OPS stage 1, arm vii).
    "ops_align_model",
    "ops_align_tile_min_nuclei",
    "ops_align_match_radius",
    "ops_align_trim_passes",
    # Items 928 and 929 (2026-11-12): guide-bootstrap consensus clustering
    # and the calibrated cluster test of OPS stage 5.
    "ops_consensus_enabled",
    "ops_consensus_bootstraps",
    "ops_consensus_seed",
    "ops_consensus_draw_seed",
    "ops_consensus_knn",
    "ops_consensus_k",
    "ops_consensus_k_ratio",
    "ops_consensus_method",
    "ops_consensus_min_cooc",
    "ops_consensus_force_genes",
    "ops_consensus_min_stability",
    "ops_consensus_resolution",
    "ops_consensus_match_count",
    "ops_consensus_space",
    "ops_consensus_mode",
    "ops_consensus_pairs_search",
    "ops_consensus_workers",
    "ops_consensus_cells",
    "ops_consensus_view_columns",
    # Item 1123 (2026-12-01): the cluster_search phase, alpha, default off.
    "ops_cluster_search_enabled",
    "ops_cluster_search_inputs",
    "ops_cluster_search_methods",
    "ops_cluster_search_knn",
    "ops_cluster_search_resolutions",
    "ops_cluster_search_consensus",
    "ops_cluster_search_leaders",
    "ops_cluster_search_maps",
    "ops_cluster_search_references",
    "ops_cluster_search_compartments",
    "ops_cluster_search_max_largest",
    "ops_cluster_search_f1_keep",
    "ops_cluster_search_whiten_epsilon",
    "ops_cluster_search_max_genes",
    "ops_cluster_search_budget_minutes",
    "ops_cluster_search_workers",
    "ops_cluster_search_seed",
    "ops_cluster_search_apply",
    "ops_maxproj_enabled",
    "ops_maxproj_rows",
    "ops_maxproj_guides",
    "ops_maxproj_views",
    "ops_maxproj_pca_variance",
    "ops_maxproj_similarity",
    "ops_maxproj_bins",
    "ops_maxproj_calibration_permutations",
    "ops_maxproj_null_permutations",
    "ops_maxproj_seed",
    "ops_maxproj_graph",
    "ops_maxproj_knn",
    "ops_maxproj_edge_p",
    "ops_maxproj_resolutions",
    "ops_maxproj_leiden_seeds",
    "ops_maxproj_k",
    "ops_maxproj_consensus",
    "ops_maxproj_save_views",
    "ops_maxproj_workers",
    "ops_cell_cycle",
    "ops_cell_cycle_model_family",
    "ops_cell_cycle_tabular",
    "ops_cell_cycle_base_model",
    "ops_cell_cycle_finetune",
    "ops_cell_cycle_dna_channel",
    "ops_cell_cycle_mt_channel",
    "ops_cell_cycle_arrest_genes",
    "ops_cell_cycle_labels",
    "ops_cell_cycle_label_queue",
    "ops_cell_cycle_label_channels",
    "ops_cell_cycle_seed",
    "ops_flatfield_channel_fit",
    "ops_flatfield_nuclear_stains",
    "ops_flatfield_object_fields",
    "ops_consensus_guides",
    "ops_bench_replicates",
    "ops_bench_replicate_seed",
    "ops_bench_cluster_seed",
    "ops_bench_gate_copies",
    "ops_bench_gate_noise",
    "ops_bench_gate_alpha",
    "ops_bench_gate_limit",
    "ops_bench_margin_quantile",
    "ops_bench_gate_record",
    "ops_bench_gate_arm",
    "ops_bench_half",
    "ops_bench_null_permutations",
    "ops_etest",
    "ops_etest_cells",
    "ops_etest_metric",
    "ops_etest_reference_cells",
    "ops_etest_null",
    "ops_etest_holdout",
    "ops_etest_mode",
    "ops_etest_permutations",
    "ops_power_cells",
    "ops_power_seeds",
    "ops_power_retrieval",
    "ops_power_gene_list",
    "ops_power_reference_rows",
    # Items 919 and 920 (2026-11-11): cropped-site reader, spacer-prefix decode.
    "ops_layout", "cpg_root", "cpg_wells", "cpg_sites",
    "cpg_phenotype_channels", "cpg_sbs_cycles", "cpg_sbs_bases",
    "cpg_sbs_dapi", "cpg_sbs_resample", "cpg_missing", "cpg_md5",
    "ops_library_mode", "ops_library_sequence_col", "ops_library_gene_col",
    "ops_prefix_length", "ops_sbs_cycles", "ops_cycle_mask",
    "ops_prefix_collision", "ops_prefix_metric", "ops_prefix_max_distance",
    "ops_prefix_crosstalk", "ops_prefix_masks", "ops_quality_min_reads",
    "ops_prefix_quality_method",
    "ops_random_barcode_control", "ops_control_seed",
    # Item 918 (2026-11-11): the ops_profiles source of Image UMAP.
    "umap_source",
    "ops_umap_profiles",
    "ops_umap_guide_profiles",
    "ops_umap_guides",
    "ops_umap_graph",
    "ops_umap_knn",
    "ops_umap_resolution",
    "ops_umap_leiden_seed",
    "ops_umap_partition",
    "ops_umap_hierarchy_method",
    "ops_umap_hierarchy_levels",
    "ops_umap_label_sources",
    "ops_umap_reference_dir",
    "ops_umap_enrichment_test",
    "ops_umap_label_q",
    "ops_umap_cell_embedding",
    "ops_umap_crop_level",
    "ops_umap_cells_per_cluster",
    "ops_umap_crop_px",
    "ops_umap_crop_channels",
    "ops_umap_display_percentiles",
    "ops_umap_display_range",
    "ops_umap_min_cell_px",
    "ops_umap_stability_seeds",
    "ops_umap_shuffle_seed",
    "ops_umap_dst",
    # `window_length`, the new name for `expected_end` (364, 2026-09-09).
    "window_length",
    # and `min_observations_per_hit`, the new name for `min_n`.
    "min_observations_per_hit",
    # and `min_cells_per_well`, the new name for `min_cell_count`.
    "min_cells_per_well",
    # and the two halves of `control_wells` (357-Q6): the invasion assay's
    # stain baseline, and the wells Regression and sequencing drop before
    # fitting. One key meant both, with different defaults and no way to
    # set one without setting the other.
    "stain_baseline_wells", "analysis_excluded_wells",

    # ---- the plaque assay's models and its physical ruler --------------
    # `plaque_model` selects the segmenter, so it sits with `custom_model`
    # under Cellpose. The rest are filed under Plate Layout & Controls
    # rather than a new "Wells" section, deliberately: a new category needs
    # a curated SECTION_HINT in spacr/qt/screens/app_screen.py or it draws
    # the generic fallback tooltip, and well geometry IS plate layout.
    #
    # `plate_format` and `well_diameter_mm` are the ruler. A plaque area in
    # pixels is a property of the microscope; the well is a manufactured
    # object of known size in the same image, so dividing by its measured
    # diameter is what lets areas from two scopes be pooled at all.
    "plaque_model",
    "well_detection", "well_confidence", "well_pad",
    "plate_format", "well_diameter_mm",

    # ---- the regression input/model layout (instruction 342) -----------
    # A count table may arrive one row per (well, guide) or one guide per
    # column, and the shape handed to a fixed-effects estimator is a second,
    # separate choice. All three are read by `spacr.ml.perform_regression`.
    "independent_variable_layout", "model_data_layout",
    "wide_predictor_columns",

    # ---- added when Illumination was folded into Measure -------------
    # The flat-field correction is applied before any intensity feature is
    # computed, so it has to be settable on the measure run it changes.
    # These are the nine keys `spacr.illumination.illumination_settings`
    # owns beyond `src` and `channels`, which Measure already had; they are
    # filed under one "Illumination Correction" heading rather than the four
    # the Illumination screen splits them across.
    "illumination_correction", "illumination_model",
    "illumination_estimator", "illumination_degree", "illumination_dark",
    "illumination_per_plate", "illumination_max_fields",
    "illumination_qc", "illumination_on_missing",
    # ---- added 2026-08-23 -------------------------------------------
    # THE SPATIAL DISTANCES, asked for as "the spatial distances between
    # everything measurable within and between all objects captured".
    # `object_distances` is the switch; the other two add the parts that
    # cost real time -- per-channel intensity maxima, and the offset
    # between an object's centroid and its intensity centre.
    "object_distances", "object_distance_maxima", "object_distance_intensity",
    # The neighbourhood radius the spatial block counts in. It was read from
    # `settings.get` and declared nowhere, so the size of the neighbourhood
    # was reachable only by editing measure.py -- and the radius is baked
    # into the column name (`neighbors_within_50`), which makes it the one
    # spatial parameter a screen has to agree on.
    "spatial_neighbor_radius",
    # The upper bound each object filter was missing. `cell_min_size` had
    # no partner, so a segmentation that merged two cells into one blob
    # could only be filtered by hand afterwards.
    "cell_max_size", "nucleus_max_size", "pathogen_max_size",
    # `annotation_source` supersedes the `Toxoplasma` boolean: an organism
    # name, taxon id or accession instead of one hard-coded parasite.
    "annotation_source",
    # MEASURE THE CUT-OFF INSTEAD OF NAMING IT. `fraction_threshold` is a
    # number with no obvious right value; the control wells can answer it,
    # and this is the switch that asks them to. Offered rather than
    # defaulted, because turning it on changes which gRNAs survive in
    # every well of the screen.
    "calibrate_fraction_threshold",
    # WHAT THE INTERCEPT IS, and the number the fourth mode pins it at.
    # A fitted intercept is the response of a well with every predictor at
    # its reference level, which for a one-hot gene design is whichever
    # gene patsy dropped -- so the screen's usual question, "how far from
    # the controls", had no setting that asked it until these two.
    "intercept", "intercept_value",
    # How many mismatches a barcode may carry and still be counted, and the
    # plate held out of a regression fit so a hit list can be checked
    # against a plate the model never saw.
    "barcode_mismatches", "holdout_plate",
    # ---- added 2026-08-22 -------------------------------------------
    # Mixed precision. The training loop had no autocast and no gradient
    # scaler at all, so there was nothing for a setting to switch; the
    # `amp` key a caller could pass was dropped by check_settings before it
    # reached anything. It sits in Computer Vision Training beside
    # `gradient_accumulation`, which is the other way to fit a larger
    # effective batch into the same VRAM and the thing a user weighs it
    # against.
    "mixed_precision",
    # The training metrics of each epoch can come from the training
    # batches or from a second full pass, beside mixed_precision.
    "train_metrics_full_pass",
    # ---- added 2026-08-21 -------------------------------------------
    # 227/224: the control wells the mixed-ratio calibration is anchored on,
    # the contaminant exclusion, the permutation statistic, and the
    # renormalisation that follows the fraction threshold.
    "positive_control_wells", "negative_control_wells", "mixed_control_wells",
    "exclude_grnas", "grna_statistic", "normalise_fraction",
    # 210: optional outlier removal, one per object measure, all off by
    # default because they change which cells EXIST.
    "cell_area_outlier_mads", "nucleus_area_outlier_mads",
    "cell_intensity_outlier_mads", "nucleus_intensity_outlier_mads",
    # 230: where the training images come from, how the streamed ones are
    # chosen, and what each method reads.
    "image_source", "load_path_regex", "stream_method", "channel_arrays",
    "mask_array", "bounding_box",
    # The two readable front ends for choices that were previously side
    # effects of other keys: `inference` selects analysis_mode (and 'auto'
    # picks it from whether the design can support a simultaneous fit), and
    # `analysis_unit` spells out the per-well/per-cell switch that agg_type
    # used to make silently by being set to None.
    "inference", "analysis_unit", "paired_data",
    # Instruction 182, 2026-08-20 -- "for 182 i want both options to be
    # available". Which of the two defensible fixes for a link stacked on a
    # response transform a glm run should apply. It was not a setting before
    # because spaCR did neither, and the combination it did instead is not
    # defensible under either reading.
    "glm_transform_conflict",
    # `toxo` renamed to `Toxoplasma` on 2026-08-17 (instruction 133). The old
    # name is in KEYS_RETIRED below; this is the same control under the name
    # the maintainer asked for.
    "Toxoplasma",
    # Instruction 133 and 135, 2026-08-18. Two new backends' knobs
    # (group_lasso_lambda, rra_alpha, rra_permutations); the pair that decides
    # what the significance LINE is drawn at and whether it is raw or adjusted
    # p, which the plot could already choose and the run could not; and the
    # two count-table column names, which spacr/ml.py hardcoded and raised a
    # bare ValueError about.
    "group_lasso_lambda", "rra_alpha", "rra_permutations",
    "p_threshold_alpha", "p_threshold_kind",
    "count_grna_column", "count_value_column",
    # Instruction 143: whether plate row and column enter the model at all.
    # It defaults ON, by measurement -- on the TSG101 screen the 35 position
    # terms are jointly significant at p=6.7e-23 and dropping them loses 8.4
    # points of R2 and swaps named genes in and out of the hit list.
    "model_plate_position",
    # Instruction 141: WHO fits the model, as opposed to which model is
    # fitted. Defaults to statsmodels, because every existing result was
    # produced with it and a default that changes the numbers is not a
    # default.
    "regression_backend",
    # Plate-blocked marginal guide analysis added to the regression workflow.
    "analysis_mode", "guide_min_wells", "guide_primary_min_wells",
    "guide_permutations", "guide_permutation_seed",
    "guide_permutation_block", "guide_nuisance_columns",
    "guide_presence_threshold", "guide_permutation_batch_size",
    "guide_permutation_plot", "multiple_testing_method", "fdr_alpha",
    # The regression QC suite's on/off switch, under a "Regression:
    # Diagnostics" heading of its own -- "does this fit deserve to be
    # believed" is a different question from "what counts as a hit", and the
    # answer had no home in the six workflow groups. Read for every
    # regression_type, so it is deliberately outside REGRESSION_SETTINGS_USED
    # and is not policed by _reject_unused_settings.
    "regression_qc",
    # Image UMAP's reducer families and the one shared GPU execution switch.
    "gpu", "tsne_perplexity", "tsne_learning_rate",
    "tsne_early_exaggeration", "tsne_max_iter", "pca_whiten",
    "pca_svd_solver", "isomap_n_neighbors", "isomap_path_method",
    "spectral_affinity", "spectral_n_neighbors",
    # The one visible choice instruction 72 adds in front of the other 53.
    "organelle_type",
    # Instruction 71's two opt-in measurements. Both were added to the
    # measure defaults and to NO group, so they fell into the trailing
    # "Other" bucket -- which is not a heading anyone chose, it is the
    # absence of one. They now sit in Measurements beside
    # calculate_correlation, which is what they extend.
    "corrected_manders", "spatial_measurements",
    # The Classify overhaul: a crop source that says where images come from,
    # the on-demand settings it reveals, the path filter that replaced
    # png_type, and real normalisation choices.
    "crop_source", "path_string", "extract_channels", "object_array",
    "coordinate_columns", "crop_shape", "normalization",
    "normalization_scope",
    "balance_to_smallest",
    # The filesystem-facing class folder names are deliberately separate
    # from the semantic `classes` rules and belong beside them in the UI.
    "class_folder_names",
    # The declared channel mapping that replaced png_dims (INVARIANTS 13).
    "png_channel_mapping",
    # The measurement training basis, shared by Classify (CV) and (ML).
    "measurement_rules",
    "cross_validation_enabled",
    "generate_full_dataset",
    "early_stopping_patience",
    "focal_alpha",
    "focal_gamma",
    "label_smoothing",
    "logit_adjust_tau",
    "n_top_examples",
    "random_seed",
    "tar_path",
    "write_random_annotation_column",
    "leakage_audit_train_test",
    "leakage_hash_content",
    "leakage_require_identity",
    # The legacy size-proxy settings remain grouped explicitly even though the
    # visible Replication module now runs the parasites-per-vacuole assay.
    "class_column", "group_by_class", "um_per_px",
    "min_area_bin", "max_area", "max_bins",
    # Count-based replication assay.
    "vacuole_key", "vacuole_link_distance", "vacuole_link_factor",
    "parasite_count_column", "max_parasites_per_vacuole",
    "require_host_cell", "non_power_of_two_warn",
    "batch_fields", "fill_na", "pipeline_style", "plateID",
    "save_original_images",
    # Landed alongside the regroup: the fail-loud policy (spacr.errors) and
    # the on-demand crop source (spacr.crops).
    "strict_errors", "max_failure_rate", "crop_source",
    # and general UMAP row exclusions, replacing lab-specific c1/c2/c3
    # controls in the settings UI.
    "exclude_rows",
    # and the active-learning queue (spacr.active_learning).
    "queue_by_uncertainty", "queue_measure", "queue_diversity",
    "queue_limit", "annotation_counts",
    # and opt-in resume (spacr.resume).
    "resume", "resume_checkpoint",
    # and the attribution methods + their analyses (spacr.attribution).
    "smoothgrad_samples", "smoothgrad_sigma", "occlusion_window",
    "occlusion_stride", "ig_steps", "ig_baseline", "attribution_steps",
    "attribution_baseline", "sanity_check", "object_type",
    # and the two-colour invasion assay (submodules.analyze_invasion).
    "parasite_table", "compartment", "outside_channel",
    "total_channel", "intensity_statistic", "background_correction",
    "outside_threshold_method", "outside_threshold", "control_wells",
    "control_quantile", "min_control_objects", "min_objects_for_threshold",
    "min_objects_for_bimodality", "bimodality_cutoff", "threshold_agreement_tolerance",
    "threshold_sensitivity", "inflation_warn", "min_parasites_per_well",
    "min_parasite_area", "max_parasite_area", "min_total_intensity",
    "extracellular_class", "seed_wells_from_cells", "group_column",
    "level", "change_plate", "qc_plot_max_panels",
    # The 3D (Beta) z-axis controls (spacr.zstack), in their own panel.
    "z_stack", "z_segmentation_mode", "z_axis", "z_projection",
    "anisotropy", "voxel_size_z_um", "voxel_size_xy_um", "stitch_threshold",
    # and the 4D (Beta) time-axis controls on top of them (the t half of
    # spacr.zstack), in a separate panel. `z_axis` is shared with the 3D block
    # above and so is not repeated here.
    "t_stack", "t_axis_order", "t_axis", "frame_interval_s",
    "t_track_backend", "t_link_threshold", "t_max_displacement_px",
    "t_max_displacement_um", "t_project_for_tracking",
    # The per-object Cellpose model keys. core.py already read
    # cell_model_name and the Qt synthetic-settings fixture already wrote
    # nucleus_model_name, but no category, defaults block or expected_types
    # entry declared any of them -- so _get_object_settings could only
    # hard-code 'cpsam' and a checkpoint from Train Cellpose had nowhere to
    # be named. Filed with the rest of each object's segmentation knobs.
    "cell_model_name", "nucleus_model_name", "pathogen_model_name",
    # The four metadata_item_* keys set_generate_training_dataset_defaults
    # returns. They name the classes and the wells behind them for the CV
    # dataset builder and had no category at all, so the Classify (CV) dataset
    # settings printed them under "Other" -- four keys away from the
    # class_metadata they belong beside. Filed with "Training Classes".
    "metadata_item_1_name", "metadata_item_1_value",
    "metadata_item_2_name", "metadata_item_2_value",
    # Live PyTorch training telemetry and the Cellpose training resize.
    "tensorboard", "target_size",
    # Static and interactive Image UMAP presentation controls.
    "point_color", "point_alpha", "outline_width",
    "umap_canvas_width", "umap_sidebar_width",
    # Classify out-of-fold evaluation, nested validation and calibration.
    "classifier_evaluation", "nested_cv_inner_folds",
    # Leave-one-group-out folds by a plate-map column, and the plate map.
    "cv_group_column", "well_metadata_path",
    # Training without the held-out samples' batches.
    "cv_exclude_batch_column",
    # Per-well and per-treatment scores of the predictions.
    "prediction_treatment_column",
    "evaluation_calibration", "evaluation_bins",
    "evaluation_fail_on_leakage",
    # Shared correction before UMAP, ML screen analysis, and regression.
    "batch_correction", "batch_column", "batch_control_column",
    "batch_control_values", "batch_min_samples", "batch_missing_control",
    # and the two ComBat added afterwards: the covariate whose biology the
    # empirical-Bayes fit must protect, and the mean-only variant.
    "batch_covariate_column", "batch_combat_mean_only",
    # Four keys perform_regression indexes directly that had no default, no
    # expected_types entry and no category, so no panel could offer them and
    # get_perform_regression_default_settings could not produce a dict the
    # function would run on -- regression died on KeyError from Tk, Qt and the
    # CLI alike. (`verbose` and `control_wells`, the other two it was missing,
    # were already categorised under Advanced and Invasion Assay.)
    "score_column", "tolerance", "invert_dependent_variable", "y_lims",
    # -- keys a module merged in through `spacr.settings.register_defaults`
    #
    # These do not come from the regroup at all. `register_defaults(...,
    # categories=...)` folds a module's own categories into the shared map at
    # the moment that module is imported, which is the seam a new module is
    # supposed to use instead of editing the table. They therefore arrive
    # whenever something imports the module, and the count above cannot
    # predict them -- but listing them keeps the "growth is deliberate"
    # contract, because a key here still had to be declared somewhere.
    #
    # Power / Design (`spacr/qt/screens/power.py`), one heading of its own:
    "power_n_genes", "power_n_grnas_per_gene", "power_score_per",
    "power_cells_per_well", "power_wells_per_plate", "power_n_plates",
    "power_constructs_per_well", "power_background_positive_rate",
    "power_effect_fold", "power_hit_rate", "power_reads_per_well",
    "power_n_replicates", "power_detection_auroc", "power_seed",
    "power_backend",
    # AnnData Export (`spacr/anndata_export/__init__.py`):
    "anndata_out", "anndata_single_table", "anndata_nan_policy",
    "anndata_tables", "anndata_dtype", "anndata_row_limit",
    "anndata_compute_umap", "anndata_compression",
    "anndata_register_artifact",
    # 750, alpha: Public dataset fetcher (`spacr/public_datasets.py`), two
    # headings of its own: the source and destination, and the transfer.
    "dataset_archive", "dataset_accession", "dataset_manifest",
    "dataset_base_url", "dataset_dst", "dataset_include",
    "dataset_workers", "dataset_retries", "dataset_checksums",
    "dataset_check_only",
    # 751, alpha: Comparison with a published per-gene table
    # (`spacr/published_reference.py`), two headings of its own: the tables
    # and keys, and the agreement.
    "published_screen", "published_reference", "published_sheet",
    "published_level", "published_screen_key", "published_reference_key",
    "published_prefix_length", "published_counts", "published_values",
    "published_duplicates", "published_unmatched", "published_bootstrap",
    "published_shuffles", "published_seed", "published_dst",
    # 795, alpha: the leave-one-compound-out MoA benchmark
    # (`spacr/moa_benchmark.py`), two headings of its own: the tables and
    # columns, and the arms.
    "moa_profiles", "moa_labels", "moa_label_column", "moa_compound_column",
    "moa_treatment_columns", "moa_batch_column", "moa_controls", "moa_arms",
    "moa_replicates", "moa_shuffles", "moa_supervised_shuffles", "moa_seed",
    "moa_workers", "moa_dst",
    # 889, alpha: gene classes and the gene-class baseline
    # (`spacr/gene_classes.py`), two headings of its own.
    "gene_class_sources", "gene_class_gating", "gene_class_merge", "gene_class_merge_jaccard", "gene_class_kegg_filter", "gene_class_min_train", "gene_class_max_members", "gene_class_gated_from", "train_label_source", "train_gene_classes", "train_split", "train_split_group", "train_folds", "train_decoy_heads", "train_shuffle_control", "train_seed", "ml_model", "train_arch", "train_input_size", "train_balanced_sampling", "train_image_dataset", "train_crops", "train_crop_index", "train_genotype", "train_crop_scales", "train_classes", "train_protocol", "train_steps", "train_batch", "train_features", "train_feature_suffix", "train_exclude_sources", "gene_class_eval_min_cells", "gene_class_eval_boot", "gene_class_dst",
    # 897, alpha: the channel-adaptive architectures
    # (`spacr/architecture_training.py`), two headings of its own: the data
    # and the training.
    "train_arch", "train_level", "train_set_input", "train_set_cells", "train_set_tag",
    "train_set_normalisation", "train_set_pca_dims", "train_set_control", "train_set_max_cells",
    "train_protocol", "train_set_arms", "train_set_steps", "train_set_bag_batch",
    "train_set_bag_cells", "train_set_dim", "train_set_depth", "train_set_lr",
    "train_set_weight_decay", "train_set_instance_weight", "train_set_shuffle_control",
    "train_set_seed", "train_set_threads", "train_set_folds", "train_set_dst",
    "train_cell_crops", "train_cell_table", "train_cell_label_column", "train_cell_group_column",
    "train_cell_stains", "train_cell_test_fraction", "train_cell_size", "train_cell_vit_size",
    "train_cell_patch", "train_cell_epochs", "train_cell_batch", "train_cell_lr",
    "pretrain_method", "pretrain_epochs", "pretrain_mask_ratio", "train_labels_per_class",
    "eval_channel_subsets",
    # 893, alpha: a screen plate run from one settings file
    # (`spacr/screen_staging.py`), two headings of its own: staging, and
    # export and aggregate.
    "screen_phases", "import_source", "import_naming", "import_regex",
    "import_mode", "import_map", "import_wells", "mask_overrides",
    "measure_overrides", "export_parquet", "export_parquet_dir",
    "aggregate_levels", "aggregate_metadata", "aggregate_metadata_columns",
    "aggregate_control", "aggregate_control_percentiles",
    "aggregate_heterogeneity", "aggregate_dir", "record_timing",
    # 937, alpha: per-feature well aggregation of the screen pipeline.
    "aggregation_defaults", "aggregation_count_sum", "aggregation_report",
    # 896, alpha: crop shards, embeddings and well embedding profiles
    # (`spacr/embedding_profiles.py`), two headings of its own.
    "embedding_src", "embedding_cells", "embedding_wells", "crop_store",
    "crop_window", "crop_channels", "crop_cap_per_well", "crop_mask_flags",
    "crop_illumination", "crop_illumination_model", "crop_seed", "embedding_backbone",
    "embedding_channel_mode", "embedding_channel_scale", "embedding_input_normalisation", "embedding_weights",
    "embedding_masked", "embedding_batch_size", "embedding_aggregate", "embedding_control",
    "embedding_control_column", "embedding_umap", "umap_metric", "umap_neighbors",
    "umap_min_dist", "umap_seed", "umap_percentiles", "embedding_out",
    # 894, alpha: the MoA profiling evaluation (`spacr/moa_benchmark.py`),
    # two headings of its own: the tables and columns, and the methods.
    "moa_eval_profiles", "moa_eval_metadata", "moa_eval_metadata_columns", "moa_eval_labels",
    "moa_eval_label", "moa_eval_compound", "moa_eval_concentration", "moa_eval_batch",
    "moa_eval_batch_pattern", "moa_eval_control", "moa_eval_protocols", "moa_eval_methods",
    "moa_eval_feature_qc", "moa_eval_normalise", "moa_eval_percentiles", "moa_eval_exclude",
    "moa_eval_controls", "moa_eval_shuffles", "moa_eval_knn_shuffles", "moa_eval_replicates",
    "moa_eval_seeds", "moa_eval_per_moa", "moa_eval_workers", "moa_eval_dst",
    # 581, alpha: what the export writes (h5ad, Parquet tables, R loader)
    # and the folder the tables go to.
    "anndata_format", "anndata_tidy_dir",
    # 543, alpha: a vendor flat-field profile (Harmony XML, ZEN shading
    # reference) read in place of the estimated illumination field.
    "illumination_vendor_profile", "illumination_vendor_channel_map",
    # The robust and regularised regression fits: knobs that belong to one
    # estimator rather than to all of them.
    "l1_ratio", "quantile", "huber_t",
    "spline_knots", "spline_degree",
    "hinge_threshold", "hinge_n_boot",
    "lasso_n_boot", "lasso_selection_threshold",
    # HOW MANY ORGANELLE SLOTS the run has. The slots stopped being a fixed
    # four: their keys are generated from this number, so it is the one
    # organelle setting that belongs to no slot and it leads the heading
    # whose size it decides.
    "number_of_organelles",
    # ---- 2026-09-15, items 404/405 ------------------------------------
    # A NEW SETTING, not a regrouping: `segmentation_backend` picks what
    # `generate_cellpose_masks_sam` builds -- 'cellpose' (default),
    # 'dinocell' or 'samcell'. It sits in General beside the per-object
    # channel and mask-dimension keys it applies to, rather than under
    # Cell/Nucleus/Pathogen, because one value serves all three objects.
    "segmentation_backend",
    # A NEW SETTING PAIR, not a regrouping: Make Masks splits its fields
    # across two or more GPUs when `mask_parallel` is on, on the GPUs named
    # by `mask_gpu_indices` (blank means every visible one). Both sit in Mask's
    # Runtime & Reliability group beside `n_jobs` and `batch_size`.
    "mask_parallel", "mask_gpu_indices",
    # NEW SETTINGS, not a regrouping (items 801 and 802, 2026-11-07): how
    # many mask workers share each GPU, beside mask_parallel, and the
    # preprocess-only switch that prepares segmentation illumination for a
    # later masks-only run, under Mask's "Illumination Correction α".
    "mask_workers_per_gpu", "illumination_for_later_masks",
    # NEW SETTINGS, not a regrouping (item 987b, 2026-11-19): the Cellpose
    # network number format and tile batch, beside mask_workers_per_gpu.
    "mask_inference_precision", "mask_eval_batch_size",
    # NEW SETTING, not a regrouping (item 1047): the opt-in deterministic GPU mode.
    "gpu_deterministic",
    "mask_eval_batch_cap", "mask_batch_seed", "gpu_vram_budget_gb",
    # NEW SETTINGS, not a regrouping (TASK X, settings version 948,
    # 2026-11-20): the per-path Cellpose tile batches of OPS phenotype, OPS
    # sequencing and Spatial Mask Generation, beside each path's diameter.
    "ops_ph_tile_batch", "ops_sbs_tile_batch", "spatial_tile_batch",
    # NEW SETTING, not a regrouping (item 1036, settings version 973): the
    # expected diameter of the OPS sequencing nuclei.
    "ops_sbs_cellpose_diameter",
    # NEW SETTING, not a regrouping (item 1039, settings version 978): the
    # phenotype nucleus segmentation factor, beside ops_ph_downsample.
    "ops_ph_nucleus_downsample",
    # NEW SETTING, not a regrouping (item 1044, settings version 980): which
    # nucleus a fallback pixel votes for, beside ops_pixel_radius.
    "ops_pixel_ownership",
    # NEW SETTING, not a regrouping (item 1044b, settings version 980): the
    # footprint the fallback pixels are assigned at.
    "ops_pixel_footprint",
    # NEW SETTING, not a regrouping (item 1045, settings version 982): the
    # owner copy of a seam cell takes the physical cell's SBS link.
    "ops_owner_link_inherit",
    # NEW SETTING, not a regrouping (item 1139e, no schema row: it never
    # changes the owners): label fields the ownership reads ahead.
    "ops_label_prefetch",
    # NEW SETTING, not a regrouping (item 1139g/h decision c, no schema row:
    # its default None demotes nothing): the clip cut of a seam rescue.
    "ops_rescue_max_clipped",
    # NEW SETTING, not a regrouping (item 1173, settings version 1161): the
    # criterion the automatic guide-level whitening epsilon is tuned on.
    "ops_profile_guide_tvn_tuning",
    # NEW SETTING, not a regrouping (item 1174, no schema row: its default
    # 0.99 is the value the code had hard-coded): the profile PCA variance.
    "ops_profile_pca_variance",
    # NEW SETTING, not a regrouping (item 1205, no schema row: its default
    # None keeps the variance rule the code had): the profile PCA count.
    "ops_profile_pca_components",
    # NEW SETTINGS, not a regrouping (item 1204 step 2, 2026-12-10, no schema
    # row: embedder 'none' embeds nothing): the per-cell embedding of OPS and
    # Measure under their own "Per-cell embedding α" heading; embedder_evaluate
    # is OPS only.
    "embedder", "embedder_variant", "embedder_weights", "embedder_weights_sha256",
    "embedder_channels", "embedder_stains", "embedder_precision",
    "embedder_batch_size", "embedder_device", "embedder_evaluate",
    # NEW SETTING, not a regrouping (item 1177, no schema row: its default
    # None weights nothing): feature-family weights for reproducibility.
    "ops_profile_feature_weights",
    # NEW SETTINGS, not a regrouping (item 1183, no schema row: the selection
    # is off by default): the optional label-free feature selection.
    "ops_profile_feature_selection",
    "ops_profile_feature_selection_min_agreement",
    "ops_profile_feature_selection_max_correlation",
    # NEW SETTINGS, not a regrouping (item 1181, settings version 1158): the
    # clipped fraction that flags a rescue rescue_biased, and whether biased
    # rescues go into the profiles (off; files stamped before keep them).
    "ops_rescue_bias_threshold", "ops_profile_include_biased_rescues",
    # NEW SETTING, not a regrouping (item 1209, 2026-12-10, no schema row:
    # its default 0 keeps the whole-copy rule the code had): the field-edge
    # margin a whole copy must keep.
    "ops_cross_field_whole_margin_px",
    "ops_failed_field_links",
    # NEW SETTINGS, not a regrouping (item 541, 2026-09-26): Measure's
    # confluency switch, its source, channel, texture window and monolayer
    # QC cut, under their own "Confluency α" heading.
    "confluency", "confluency_source", "confluency_channel",
    "confluency_window", "confluency_qc_threshold",
    # NEW SETTINGS, not a regrouping (item 538, 2026-09-26): spectral
    # unmixing's switch, its single-stain control wells and background
    # percentile, under a "Spectral Unmixing α" heading in Mask,
    # Timelapse and Measure.
    "unmix", "unmix_controls", "unmix_background_percentile",
    "unmix_calibration", "unmix_pixel_size_um", "unmix_per_plate", "unmix_matrix_file",
    "unmix_partition_plates", "unmix_plate_calibrations",
    # NEW SETTINGS, not a regrouping (item 557, 2026-09-27): Noise2Void
    # denoising's switch, its model folder and training epochs, under a
    # "Self-Supervised Denoising α" heading in Mask and Timelapse.
    "n2v_denoise", "n2v_model", "n2v_epochs",
    # A NEW SETTING, not a regrouping (item 791, 2026-11-03): Measure's
    # feature QC removes the columns it flags only when feature_qc_drop is
    # on. It joins the "Profiling α" heading, whose profiles it cleans.
    "feature_qc_drop",
    # NEW SETTINGS, not a regrouping (item 769, 2026-11-07): Measure's
    # one-row-per-cell export of cell, cytoplasm and nucleus, and which
    # nucleus a multi-nucleus cell gets. They join "Profiling α" beside
    # feature_qc_drop, which also cleans the export.
    "per_cell_export", "per_cell_nucleus",
    # NEW SETTINGS, not a regrouping (item 547, 2026-09-26): image-based
    # profiling at the end of Measure -- the switch, plate map, treatment
    # and control, normalisation, feature selection and its correlation
    # cut, phenotype label and further plates -- under their own
    # "Profiling α" heading.
    "profiling", "profiling_metadata", "profiling_treatment_column",
    "profiling_negative_control", "profiling_normalization",
    "profiling_feature_selection", "profiling_correlation_threshold",
    "profiling_na_cutoff", "profiling_outlier_cutoff", "profiling_min_variance",
    "profiling_phenotype_column", "profiling_databases",
    # NEW SETTINGS, not a regrouping (item 535, 2026-09-26): Measure's
    # cell-cycle phase call -- the switch, the method, the DNA channel, the
    # gates, the mitotic cut, FUCCI, the training labels, a trained model
    # and the torch epochs -- under their own "Cell Cycle α" heading.
    "cell_cycle", "cell_cycle_method", "cell_cycle_channel",
    "cell_cycle_gates", "cell_cycle_mitotic_ratio",
    "cell_cycle_fucci_channels", "cell_cycle_labels", "cell_cycle_model",
    "cell_cycle_epochs",
    # A NEW SETTING, not a regrouping (item 539, 2026-09-26): photobleaching
    # correction of a timelapse run's intensities, under its own
    # "Bleach Correction α" heading.
    "bleach_correction",
    # A NEW SETTING, not a regrouping (item 566, 2026-09-27): per-object
    # measurement on a CUDA GPU, under its own "GPU Measurement α"
    # heading.
    "measure_gpu",
    # NEW SETTINGS, not a regrouping (item 803): the GPU memory governor's
    # ceiling, margin and adaptive-batch switch on Mask, Measure, Timelapse
    # and Classify, under their own "GPU Memory α" heading.
    "gpu_memory_fraction", "gpu_memory_margin_gb", "gpu_adaptive_batch",
    "gpu_fallback_policy",
    # A NEW SETTING, not a regrouping (item 685, 2026-10-10): the alpha vvvv
    # export of Mask Generation and Measure, filed with the object crops
    # and shown under Visualization & Diagnostics on Mask and Crop Output
    # on Measure.
    "export_vvvv",
    # NEW SETTINGS, not a regrouping (item 576, 2026-09-28): a DuckDB,
    # Parquet or PostgreSQL copy of the measurements, under their own
    # "Measurement Backend α" heading.
    "measurement_backend", "measurement_backend_target",
    # A NEW SETTING GROUP, not a regrouping (item 537, 2026-09-27): lineage
    # trees from the tracker's division links, appended to the Timelapse
    # category and shown under "Lineage Trees α" on the Timelapse app.
    "timelapse_lineage", "timelapse_lineage_color_by",
    "timelapse_lineage_max_distance",
    # NEW SETTING, not a regrouping (item 537, 2026-10-03): the minimum
    # division interval in hours, under the same "Lineage Trees α" heading.
    "timelapse_lineage_min_division_h",
    # NEW SETTINGS, not a regrouping (item 537, 2026-10-11): edge-entry,
    # vacuole-count and bud rules for inferred divisions, same heading.
    "timelapse_lineage_edge_entry", "timelapse_lineage_vacuole_count",
    "timelapse_lineage_bud_guard", "timelapse_lineage_bud_threshold",
    # A NEW SETTING GROUP, not a regrouping (item 771, 2026-11-07): the
    # division-aligned analysis of the tracks, appended to the Timelapse
    # category and shown under "Division Analysis α" on the Timelapse app.
    "timelapse_division_analysis", "timelapse_division_mode",
    "timelapse_division_window", "timelapse_division_size_tolerance",
    # Item 866 (2026-11-09): the "divides within N frames" predictor, same
    # heading.
    "timelapse_division_prediction", "timelapse_division_prediction_frames",
    "timelapse_division_prediction_model", "timelapse_division_prediction_folds",
    # A NEW SETTING GROUP, not a regrouping (item 567, 2026-09-27): event
    # detection on tracks, appended to the Timelapse category and shown under
    # "Event Detection α" on the Timelapse app.
    "timelapse_events", "timelapse_events_annotations",
    "timelapse_events_model", "timelapse_events_window",
    "timelapse_events_threshold", "timelapse_events_conditions",
    # Item 567 (2026-10-07): explicit VideoMAE encoder, local checkpoint,
    # ordered channels and device, under the same Event Detection heading.
    "timelapse_events_encoder", "timelapse_events_video_checkpoint",
    "timelapse_events_video_channels", "timelapse_events_video_device",
    # NEW SETTINGS, not a regrouping (item 536, 2026-09-26): Measure's
    # scratch-wound closure switch, its source, channel, texture window,
    # frame interval and well-to-condition map, under their own "Wound
    # Closure (Alpha)" heading.
    "wound_closure", "wound_source", "wound_channel", "wound_window",
    "wound_hours_per_frame", "wound_conditions",
    # NEW SETTING, not a regrouping (item 536, 2026-10-01): the hand-set
    # wound cut, under the same "Wound Closure α" heading.
    "wound_threshold",
    # NEW SETTINGS, not a regrouping (item 580, 2026-09-27): Measure's
    # cross-plate intensity calibration from beads or reference wells -- the
    # switch, the reference wells, the statistic and the camera offset --
    # under their own "Intensity Calibration α" heading.
    "intensity_calibration", "intensity_calibration_wells",
    "intensity_calibration_reference_plate",
    "intensity_calibration_statistic", "intensity_calibration_offset",
    # F580 acquisition sessions and external reference images (b1aa37fd02).
    "intensity_calibration_sessions", "intensity_calibration_session_column",
    "intensity_calibration_beads", "intensity_calibration_reference_session",
    # NEW SETTINGS, not a regrouping (item 583, 2026-09-27): Measure's
    # plate map filled from sample records by plate barcode -- the records
    # table or LIMS address, the plate barcodes, the barcode column and the
    # token's environment variable -- under their own "Plate Barcode
    # Linkage (Alpha)" heading.
    "plate_barcode_source", "plate_barcodes", "plate_barcode_column",
    "plate_barcode_token_env",
    # NEW SETTINGS, not a regrouping (item 571, 2026-09-26): Measure's
    # time-to-event analysis of tracked objects -- the switch, the object
    # table, the event mode, its column, threshold and persistence, the
    # clock's origin, the shortest track, the frame interval, the grouping,
    # the named conditions, the reference and the Cox covariates -- under
    # their own "Time To Event α" heading.
    "time_to_event", "time_to_event_object", "time_to_event_mode",
    "time_to_event_column", "time_to_event_threshold",
    "time_to_event_persist", "time_to_event_origin",
    "time_to_event_min_frames", "time_to_event_hours_per_frame",
    "time_to_event_group", "time_to_event_conditions",
    "time_to_event_reference", "time_to_event_covariates",
    # NEW SETTINGS, not a regrouping (item 540, 2026-09-26): Measure's
    # live/dead call -- the switch, the dead and live stain channels, manual
    # thresholds, the negative and positive control wells and a plate map
    # for dose-response -- under their own "Viability α" heading.
    "viability", "viability_dead_channel", "viability_live_channel",
    "viability_thresholds", "viability_negative_wells",
    "viability_positive_wells", "viability_plate_map",
    # A NEW SETTING, not a regrouping (item 546, 2026-09-27): a CellProfiler
    # pipeline run on Measure's fields, under "CellProfiler α".
    "cellprofiler_pipeline",
    # A NEW SETTING GROUP, not a regrouping: Make Masks can keep watching
    # `src` and analyse each field as it arrives (`watch_folder`), with the
    # pipeline, Measure settings file, settle time, poll interval and idle
    # stop beside it in Mask's Workflow & Test Run group.
    "watch_folder", "watch_pipeline", "watch_normalization_pool",
    "watch_measure_settings",
    "watch_classify_settings",
    "watch_settle_seconds", "watch_poll_seconds", "watch_idle_minutes",
    # A NEW SETTING GROUP, not a regrouping: a folder watch can send the
    # objects it finds back to the microscope (`microscope_feedback`), with
    # the driver, simulated image folder, field positions, pixel-to-stage
    # transform, event table, query, cap and timelapse beside the watch keys.
    "microscope_feedback", "microscope_driver", "microscope_simulated_folder",
    "microscope_positions", "microscope_stage_transform",
    "microscope_event_table", "microscope_event_query",
    "microscope_max_events", "microscope_timepoints",
    "microscope_interval_seconds",
    # A NEW SETTING GROUP, not a regrouping: `src` of Make Masks and Measure
    # may name cloud storage. Where credentials come from, the cache folder,
    # the OME-Zarr wells, fields and level to fetch, and where results are
    # copied back sit beside `src` in Input & Metadata / Input & Experiment.
    "cloud_anonymous", "cloud_profile", "cloud_endpoint", "cloud_cache",
    "cloud_wells", "cloud_fields", "cloud_level", "cloud_results",
    # NEW SETTINGS, not a regrouping (item 542, 2026-09-27): Plaque Assay's
    # colony-counting switch, the dilution and plated volume that turn a
    # count into CFU/mL, the too-many and too-few flags, and the polarity,
    # threshold and minimum area of the colony segmentation, under their own
    # "Colony Counting α" heading.
    "colony_counting", "colony_dilution", "colony_plated_volume_ul",
    "colony_too_many", "colony_too_few", "colony_polarity",
    "colony_threshold", "colony_min_area_px",
    # NEW SETTING, not a regrouping (item 542, 2026-09-30): the colony
    # detector checkpoint that replaces thresholding, under the same
    # "Colony Counting α" heading.
    "colony_detector",
    # NEW SETTINGS, not a regrouping (item 578, 2026-09-27): Make Masks'
    # segmentation-robustness report switch, its sample size and crop, the
    # diameter factors, flow and cell-probability thresholds and enhancement
    # it tries, and the tolerance beyond which a setting is fragile, under
    # their own "Segmentation Robustness α" heading.
    "robustness_report", "robustness_fields", "robustness_crop",
    "robustness_diameter_factors", "robustness_flow_thresholds",
    "robustness_cellprob_thresholds", "robustness_enhancement",
    "robustness_tolerance",
    # NEW SETTINGS, not a regrouping (item 470, 2026-10-03): the alpha
    # real / not-real object classifier Make Masks applies after detection
    # and its threshold, under "Object filtration" beside object_filters.
    "real_object_classifier", "real_object_threshold",
    # NEW SETTINGS, not a regrouping (F534, 1c822e519, declared here
    # 2026-10-11): the Spatial Mask Generation and Spatial Map Barcodes
    # engines' keys from spacr.ops_settings, under their own "Spatial ..."
    # headings on the OPS window.
    "spatial_source", "spatial_platform", "spatial_dst", "spatial_sample",
    "spatial_level", "spatial_window", "spatial_window_unit",
    "spatial_tile_size", "spatial_tile_overlap", "spatial_segmenter",
    "spatial_stain", "spatial_cellpose_model", "spatial_diameter",
    "spatial_cell_expansion_um", "spatial_gpu", "spatial_masks_dir",
    "spatial_bin_um", "spatial_min_qv", "spatial_objects",
    "spatial_pathogen_genes", "spatial_min_pathogen_transcripts",
    "spatial_gene", "spatial_anndata",
    # NEW SETTING, not a regrouping (item 696, 2026-10-26): "Calculate
    # diameters", directly under magnification in General.
    "calculate_diameters",
    # NEW SETTINGS, not a regrouping (item 790, 2026-11-07, alpha): Measure's
    # import of another tool's label images.
    "label_import", "label_import_images", "label_import_image_regex",
    "label_import_channels", "cell_label_folder", "nucleus_label_folder",
    "pathogen_label_folder", "cell_label_regex", "nucleus_label_regex",
    "pathogen_label_regex",
    # NEW SETTINGS, not a regrouping (item 986, schema 949, alpha): the OPS
    # phenotype field and crop formats.
    "ops_ph_image_format", "ops_crop_image_format",
    # NEW SETTING, not a regrouping (item 1007, 2026-11-21, alpha): the
    # OME-Zarr version of the OPS phenotype plate stores.
    "ome_zarr_ngff_version",
    # NEW SETTING (1007 lane C, 2026-11-21): stored registration metadata.
    "ome_zarr_store_registration",
    "ome_zarr_upgrade_link",
    # 1197b: the OPS feature QC also flags a near-zero control spread (MAD below
    # 1e-9 times the median), in the feature QC card.
    "ops_feature_qc_relative_mad",
})

#: Categorised keys with no default and no ``expected_types`` entry. All six
#: are legacy keys kept so old settings CSVs still load (several say so in
#: their own tooltip). Nothing may be added here -- a new entry means a
#: category is advertising a setting that does not exist.
#: Keys that are CATEGORISED but have no default -- ghosts the panel still
#: offers. `highlight` and `offset` left this set on 2026-08-12: they are not
#: ghosts any more, they are RETIRED (see KEYS_RETIRED), which is a different
#: thing. A ghost is still on screen; a retired key is not.
LEGACY_KEYS_WITHOUT_A_DEFAULT = frozenset({
    # `highlight`, `offset`, `nucleus_loc` and `signal_direction` left this
    # set on 2026-08-12. They are not ghosts any more, they are RETIRED (see
    # KEYS_RETIRED), which is a different thing: a ghost is still on screen
    # and still wants a default one day, a retired key is gone. All four were
    # verified uncategorised before being moved.
    "other", "plate",
})

#: ``settings_type`` -> defaults factory, mirroring both dispatchers:
#: ``gui_core.setup_settings_panel`` and
#: ``qt.screens.settings_model.resolve_default_settings``. Imported by name
#: rather than through the Qt module so this file stays headless.
GUI_MODULE_DEFAULTS = {
    "mask": "set_default_settings_preprocess_generate_masks",
    "timelapse": "get_timelapse_settings",
    "motility": "get_automated_motility_assay_default_settings",
    "measure": "get_measure_crop_settings",
    "classify": "deep_spacr_defaults",
    "umap": "set_default_umap_image_settings",
    "train_cellpose": "get_train_cellpose_default_settings",
    "ml_analyze": "set_default_analyze_screen",
    "cellpose_masks": "get_identify_masks_finetune_default_settings",
    "cellpose_all": "get_check_cellpose_models_default_settings",
    "map_barcodes": "set_default_generate_barecode_mapping",
    "regression": "get_perform_regression_default_settings",
    "recruitment": "get_analyze_recruitment_default_settings",
    "activation": "get_default_generate_activation_map_settings",
    "analyze_plaques": "get_analyze_plaque_settings",
}

#: The organelle channel/mask-plane assignments stay in "General" with their
#: cell / nucleus / pathogen siblings. Two of them are also the trigger that
#: reveals the "Organelle" category (see ``category_integer_dependencies``), so
#: moving them into it would hide the controls that reveal it.
ORGANELLE_KEYS_KEPT_IN_GENERAL = frozenset({
    "organelle_channel", "organelle_mask_dim", "organelle_chann_dim",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _all_categorised_keys():
    """Every key listed in the map, WITH duplicates, in declaration order."""
    return [k for keys in S.categories.values() for k in keys]


def _defaults_for(app_key):
    """Fresh defaults dict for a GUI module, exactly as its panel builds it."""
    return getattr(S, GUI_MODULE_DEFAULTS[app_key])({})


def _every_default_key():
    """Union of every key any ``set_default_*``/``get_*`` factory produces."""
    keys = set()
    for name in dir(S):
        fn = getattr(S, name)
        if not callable(fn):
            continue
        if not name.startswith(("set_default", "set_generate", "set_annotate",
                                "set_graph", "set_interperate", "set_analyze",
                                "get_", "deep_spacr_defaults")):
            continue
        try:
            out = fn({})
        except Exception:
            continue
        if isinstance(out, dict):
            keys |= set(out)
    return keys


def _declared_category_names():
    """Category names as WRITTEN in settings.py, duplicates included.

    A dict literal silently keeps only the last value for a repeated key, so
    reading ``S.categories`` cannot detect a name typed twice -- the source has
    to be parsed.
    """
    src = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "categories" not in targets or not isinstance(node.value, ast.Dict):
            continue
        return [k.value for k in node.value.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)]
    raise AssertionError("no `categories = {...}` literal found in settings.py")


# ---------------------------------------------------------------------------
# 1. Nothing falls out of the map
# ---------------------------------------------------------------------------

def test_no_previously_categorised_key_is_lost():
    """A key dropping out of the map silently ungroups it in both GUIs.

    Retiring a setting is the one legitimate way out. A key in
    :data:`spacr.settings.DEAD_SETTINGS` is meant to disappear from the
    panel — it stays declared only so an old CSV can be told what to use
    instead — so requiring it to keep a category would force retired
    settings to go on being offered.
    """
    lost = sorted(KEYS_BEFORE_REGROUP
                  - set(_all_categorised_keys())
                  - KEYS_RETIRED)
    assert not lost, (
        f"{len(lost)} setting(s) fell out of spacr.settings.categories and are "
        f"no longer grouped in the settings panel: {lost}. If a key was "
        f"retired on purpose, add it to DEAD_SETTINGS so an old settings CSV "
        f"is told what replaced it."
    )


def test_every_added_key_is_declared():
    """Growth of the map is deliberate, not accidental.

    Containment, not equality. ``register_defaults(..., categories=...)``
    folds a module's own categories into the shared map at the moment that
    module is imported — that is the seam a new module is meant to use
    instead of editing the table — so which of them are present depends on
    what the process has imported by now. Under equality the test failed in
    both directions at once: unimported modules' keys were "listed but
    absent" and imported ones were "present but unlisted", and which it
    reported depended on test ordering.

    The direction worth keeping is the one the failure message describes: a
    key may not appear in the map without being declared here. A listed key
    that this process has not imported costs nothing.
    """
    added = set(_all_categorised_keys()) - KEYS_BEFORE_REGROUP
    undeclared = sorted(
        added - set(KEYS_ADDED_BY_REGROUP) - set(S.DYNAMIC_ORGANELLE_SETTINGS)
        - set(S.SLOT_BACKGROUND_SWITCHES))
    assert not undeclared, (
        "categories gained keys that KEYS_ADDED_BY_REGROUP does not list: "
        f"{undeclared}"
    )


# ---------------------------------------------------------------------------
# 2. One key, one category
# ---------------------------------------------------------------------------

def test_no_key_appears_in_two_categories():
    listed = _all_categorised_keys()
    seen, duplicated = set(), {}
    for cat, keys in S.categories.items():
        for key in keys:
            if key in seen:
                duplicated.setdefault(key, []).append(cat)
            seen.add(key)
    assert not duplicated, (
        f"settings listed under more than one category: {duplicated}. Tk "
        "renders each copy separately and Qt drops all but the first."
    )
    assert len(listed) == len(set(listed))


def test_no_category_is_empty():
    empty = [cat for cat, keys in S.categories.items() if not keys]
    assert not empty, f"empty categories render as blank headings: {empty}"


def test_no_category_name_is_declared_twice():
    declared = _declared_category_names()
    duplicated = sorted({n for n in declared if declared.count(n) > 1})
    assert not duplicated, (
        f"category name(s) typed twice in the dict literal: {duplicated}. The "
        "later entry silently replaces the earlier one and its settings vanish."
    )
    # Categories a module CONTRIBUTED at import are not in the literal and
    # must not be expected there. Power/Design registers "Power analysis"
    # through `register_defaults`, so this comparison was order-dependent:
    # it passed alone and failed after any test that imported that screen.
    # Two more sources of live categories that are not in the literal:
    # modules registering through `register_defaults`, and instruction 73's
    # regroup, which creates its family headings from the keys it moves.
    derived = S.REGISTERED_CATEGORIES | {n for n, *_rest in S._ADVANCED_FAMILIES}
    assert set(declared) == set(S.categories) - derived


# ---------------------------------------------------------------------------
# 3. Every categorised key is a real setting
# ---------------------------------------------------------------------------

def test_every_categorised_key_is_a_real_setting():
    """A category listing a key nothing defines is a dead entry."""
    known = set(S.expected_types) | _every_default_key()
    ghosts = sorted(set(_all_categorised_keys())
                    - known - LEGACY_KEYS_WITHOUT_A_DEFAULT)
    assert not ghosts, (
        "categories list settings that have neither an expected_types entry "
        f"nor a default: {ghosts}"
    )


def test_the_legacy_ghost_list_has_not_grown():
    known = set(S.expected_types) | _every_default_key()
    still_ghosts = {k for k in LEGACY_KEYS_WITHOUT_A_DEFAULT if k not in known}
    assert still_ghosts <= LEGACY_KEYS_WITHOUT_A_DEFAULT
    assert set(_all_categorised_keys()) >= still_ghosts


# ---------------------------------------------------------------------------
# 4. Every setting a module offers has a category (the reverse direction)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("app_key", sorted(GUI_MODULE_DEFAULTS))
def test_every_setting_a_module_offers_has_a_category(app_key):
    """An uncategorised key is ungrouped, and lands in the trailing "Other"
    section. Every module's panel must be fully grouped.

    HIDDEN KEYS ARE NOT OFFERED. A key in `_APP_HIDDEN_KEYS` gets no
    widget, so it cannot appear in "Other" and it needs no category -- and
    requiring one forces a superseded setting to keep a place on the panel
    it was removed from. `Toxoplasma` is the case: `annotation_source`
    replaced it, the boolean is still read out of old settings files, and
    it is drawn nowhere.
    """
    from spacr.qt.screens.settings_model import _APP_HIDDEN_KEYS

    categorised = set(_all_categorised_keys())
    hidden = _APP_HIDDEN_KEYS.get(app_key, frozenset())
    offered = set(_defaults_for(app_key)) - set(hidden)
    orphans = sorted(offered - categorised)
    assert not orphans, (
        f"the {app_key!r} settings panel offers ungrouped settings: {orphans}"
    )


# ---------------------------------------------------------------------------
# 5. The organelle settings live under TWO headings, basic and advanced
# ---------------------------------------------------------------------------
# There used to be exactly one, holding FIFTY-THREE settings: the most
# over-configured object class in the tool, and a biologist who knew they were
# imaging lysosomes had to scroll past organelle_ridge_sigmas to find the
# channel. Instruction 72 split it -- six basic, forty-eight advanced.
#
# `test_exactly_one_organelle_category` pinned the old shape and is rewritten,
# not deleted. What it was really protecting is protected below and more
# strictly: every organelle key must be in exactly ONE of the two, and no key
# may fall out of both, which is the failure the original was aimed at.

ORGANELLE_CATEGORIES = ("Organelle", "Organelle advanced")


def test_the_organelle_headings_are_the_two_expected_ones():
    organelle_cats = [c for c in S.categories if "organelle" in c.lower()]
    assert organelle_cats == list(ORGANELLE_CATEGORIES), (
        f"expected {list(ORGANELLE_CATEGORIES)}, found {organelle_cats}"
    )


def test_no_organelle_key_is_in_both_headings():
    basic = set(S.categories["Organelle"])
    advanced = set(S.categories["Organelle advanced"])
    both = sorted(basic & advanced)
    assert not both, f"listed under both headings, so Tk renders it twice: {both}"


def test_the_basic_heading_is_short_enough_to_be_the_point():
    """The deliverable is a NUMBER: 53 settings became 3 per slot.

    A split that left thirty settings under the first heading would satisfy
    every other test here and none of the request.

    Counted PER SLOT rather than against the whole heading, because the
    heading is generated for every slot `number_of_organelles` can name and
    a panel shows only the slots the count reaches. The number a user is
    faced with is one slot's, which is what this measures; the count itself
    is the heading's one shared row.
    """
    from spacr.organelle_types import organelle_role_of

    per_slot = [key for key in S.categories["Organelle"]
                if organelle_role_of(key) == "organelle"]
    assert len(per_slot) <= 3, per_slot
    shared = [key for key in S.categories["Organelle"]
              if organelle_role_of(key) is None]
    assert shared == ["number_of_organelles"], shared
    assert S.categories["Organelle"], "the basic heading emptied entirely"


def test_the_one_visible_choice_is_in_the_basic_heading():
    assert "organelle_type" in S.categories["Organelle"]


#: Headings instruction 73 pulls the shared families into. An organelle key
#: may legitimately live here instead of under an Organelle heading -- the
#: whole point of that regroup is that `organelle_min_area` and
#: `cell_min_size` are one decision, not two.
#:
#: Read off `CATEGORY_PARENTS` rather than listed again: that table is what
#: says which headings are advanced families, including the shared object
#: filters and per-object image preprocessing.
ADVANCED_FAMILY_HEADINGS = tuple(S.CATEGORY_PARENTS)


def _organelle_homes():
    homes = set(S.categories["Organelle"]) | set(
        S.categories["Organelle advanced"])
    for heading in ADVANCED_FAMILY_HEADINGS:
        homes |= set(S.categories.get(heading, ()))
    return homes


def test_the_two_headings_hold_every_organelle_key():
    organelle = _organelle_homes()
    stray = sorted(k for k in _all_categorised_keys()
                   if k.startswith("organelle_")
                   and k not in organelle
                   and k not in ORGANELLE_KEYS_KEPT_IN_GENERAL)
    assert not stray, f"organelle settings filed outside every heading: {stray}"
    assert ORGANELLE_KEYS_KEPT_IN_GENERAL <= set(S.categories["General"])


def test_the_headings_cover_every_organelle_default():
    """Every key ``_set_organelle_defaults`` fills is offered somewhere.

    MOVED, NOT HIDDEN. A setting that leaves the panel while staying in the
    settings dict is how a run gets a value nobody can see -- this project
    has eleven phantom settings from exactly that (instruction 61) -- so the
    advanced half being off the first screen must not mean off the panel.
    """
    defaults = set(S._set_organelle_defaults({}))
    from spacr.object_roles import ORGANELLE_ROLES
    general = set(ORGANELLE_KEYS_KEPT_IN_GENERAL) | {
        f'{role}_channel' for role in ORGANELLE_ROLES[1:]}
    missing = sorted(defaults - _organelle_homes() - general)
    assert not missing, f"organelle defaults with no place in the panel: {missing}"


# ---------------------------------------------------------------------------
# 6. Triggers: every conditional category still exists under its own name
# ---------------------------------------------------------------------------

def test_every_dependency_map_names_a_real_category():
    """A trigger pointing at a renamed category silently stops working."""
    referenced = set()
    for cats in S.category_dependencies.values():
        referenced |= set(cats)
    for cats in S.category_integer_dependencies.values():
        referenced |= set(cats)
    for value_map in S.category_value_dependencies.values():
        for cats in value_map.values():
            referenced |= set(cats)
    unknown = sorted(referenced - set(S.categories))
    assert not unknown, (
        f"dependency maps gate categories that do not exist: {unknown}"
    )


def test_the_organelle_trigger_reveals_both_organelle_categories():
    """BOTH, not just the first.

    Splitting the category would otherwise leave "Organelle advanced"
    showing on a run that does no organelle segmentation at all -- the
    trigger has to reveal everything it gates.

    The trigger spans every slot `number_of_organelles` can name, not a
    fixed four: a channel set on any slot is what the two headings are
    gated on, and a slot missing from the trigger would be a slot whose
    channel revealed nothing.
    """
    from spacr.organelle_types import ALL_ORGANELLE_ROLES
    trigger = tuple(key for role in ALL_ORGANELLE_ROLES
                    for key in (f"{role}_channel", f"{role}_mask_dim"))
    assert S.category_integer_dependencies[trigger] == [
        "Organelle", "Organelle advanced"]


def test_organelle_method_no_longer_gates_a_category():
    """gui_core blocks the categories of every NON-matching option, so a
    category listed under two options can never be shown. With one merged
    'Organelle' heading there is nothing left for this map to gate."""
    assert S.category_value_dependencies["organelle_method"] == {}


def test_no_category_is_gated_by_two_values_of_the_same_setting():
    """``gui_core._get_visible_categories`` blocks the categories of every
    option that does not equal the current value. A category listed under two
    or more options of the same setting is therefore blocked by whichever one
    is not selected -- i.e. it can never be shown, whatever the user picks.
    This is exactly what hid the old shared 'Organelle' heading."""
    unreachable = {}
    for value_key, value_map in S.category_value_dependencies.items():
        counts = {}
        for cats in value_map.values():
            for cat in cats:
                counts[cat] = counts.get(cat, 0) + 1
        doomed = sorted(c for c, n in counts.items() if n > 1)
        if doomed:
            unreachable[value_key] = doomed
    assert not unreachable, (
        "these categories are gated by more than one value of the same "
        f"setting and can never be shown: {unreachable}"
    )


def test_trigger_settings_live_outside_the_category_they_reveal():
    """Otherwise unticking the trigger hides the control that turns it back on."""
    offenders = []
    for bool_key, cats in S.category_dependencies.items():
        for cat in cats:
            if bool_key in S.categories.get(cat, []):
                offenders.append((bool_key, cat))
    for key_tuple, cats in S.category_integer_dependencies.items():
        for key in key_tuple:
            for cat in cats:
                if key in S.categories.get(cat, []):
                    offenders.append((key, cat))
    # `motility_analysis` is the one known offender: it is the first entry of
    # `motility_settings`, which is also the "Motility (beta)" category, so in
    # Tk it hides itself when off. It is left alone because moving it out of
    # `motility_settings` would also pull it out of
    # settings_model.timelapse_and_motility_keys(), which is what keeps the
    # motility knobs off the Mask panel.
    known = [("motility_analysis", "Motility (beta)")]
    assert sorted(set(offenders) - set(known)) == []


@pytest.mark.parametrize("name", [
    # Referenced as string literals outside settings.py; renaming one without
    # updating its consumer silently breaks the show/hide behaviour.
    "General",                    # gui tests + `timelapse` lives here
    "Cellpose",                   # settings_model._APP_HIDDEN_CATEGORIES['classify']
    "Timelapse",                  # category_dependencies + _APP_HIDDEN_CATEGORIES
    "Motility (beta)",            # category_dependencies + _APP_HIDDEN_CATEGORIES
    "Motility Advanced (beta)",   # category_dependencies + _APP_HIDDEN_CATEGORIES
    "Cell", "Nucleus", "Pathogen", "Organelle",  # category_integer_dependencies
])
def test_category_names_referenced_elsewhere_still_exist(name):
    assert name in S.categories


def test_qt_hidden_category_names_all_resolve():
    """Read the real strings out of the Qt bridge rather than restating them."""
    src = pathlib.Path(S.__file__).parent / "qt" / "screens" / "settings_model.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    hidden = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_APP_HIDDEN_CATEGORIES":
            for value in node.value.values:
                for elt in value.elts:
                    hidden.add(elt.value)
    assert hidden, "could not read _APP_HIDDEN_CATEGORIES from settings_model.py"
    assert hidden <= set(S.categories), (
        f"Qt hides categories that no longer exist: {sorted(hidden - set(S.categories))}"
    )


def test_timelapse_and_motility_categories_are_the_shared_lists():
    """The Qt bridge derives its key sets from these list objects by identity."""
    assert S.categories["Timelapse"] is S.timelapse_settings
    assert S.categories["Motility (beta)"] is S.motility_settings
    assert S.categories["Motility Advanced (beta)"] is S.motility_advanced_settings


# ---------------------------------------------------------------------------
# 7. Ordering guarantees relied on elsewhere
# ---------------------------------------------------------------------------

def test_paths_is_the_first_category():
    """utils.pretty_print_settings walks the map in order; 'src' first reads
    best, and a test in test_cov_utils_settings_mp.py takes the first entry."""
    assert next(iter(S.categories)) == "Paths"
    assert S.categories["Paths"][0] == "src"


def test_category_keys_list_matches_the_map():
    assert S.category_keys == list(S.categories)


# ---------------------------------------------------------------------------
# 8. The Qt hover hints are keyed on the category names
# ---------------------------------------------------------------------------
#
# qt/screens/app_screen.py renders each category as a Section and looks its
# hover tooltip up in SECTION_HINTS by ``title.upper().strip()``, falling back
# to a generic "Settings that control <title>." when there is no entry. That
# fallback is silent: a renamed, merged or newly-added category loses its
# curated blurb with no error and no test failure. These two tests close the
# loop in both directions.
#
# They were xfail(strict=True) when SECTION_HINTS carried "CROP", "MEASURE"
# and "CLASSIFY" -- names that had never been category names -- and had no
# entry for Cellpose, Measurements or Segmentation QC. It is in line now, and
# they are ordinary passing tests that keep it that way.

def _section_hints():
    pytest.importorskip("PySide6")
    from spacr.qt.screens.app_screen import SECTION_HINTS
    return SECTION_HINTS


def test_every_category_has_a_qt_section_hint():
    hints = _section_hints()
    missing = sorted(c for c in S.categories if c.upper().strip() not in hints)
    assert not missing, (
        "these settings sections show the generic fallback tooltip instead of "
        f"a curated one: {missing}"
    )


def test_every_qt_section_hint_names_a_real_category():
    hints = _section_hints()
    known = {c.upper().strip() for c in S.categories}
    # Power contributes its legacy/defaults category lazily rather than at
    # settings-module import. Discover that registered category through the
    # public registration seam so its live section hint is not mistaken for
    # an orphan merely because this test ran before the Power screen opened.
    from spacr.qt.screens import power as power_screen
    power_screen.register_settings()
    # 750: the public dataset fetcher registers its two headings on import.
    import spacr.public_datasets  # noqa: F401
    # 751: the published-reference comparison registers its two headings.
    import spacr.published_reference  # noqa: F401
    # 795: the MoA benchmark registers its two headings.
    import spacr.moa_benchmark  # noqa: F401
    # 889: gene classes register their two headings.
    import spacr.gene_classes  # noqa: F401
    # 897: the architecture training registers its two headings.
    import spacr.architecture_training  # noqa: F401
    # 893: the screen staging registers its two headings.
    import spacr.screen_staging  # noqa: F401
    # 896: the embedding profiles register their two headings.
    import spacr.embedding_profiles  # noqa: F401
    # 884-886: the gene graph, protein knowledge and gene function register
    # their headings.
    import spacr.gene_function  # noqa: F401
    import spacr.gene_graph  # noqa: F401
    import spacr.gene_knowledge  # noqa: F401
    known.update(c.upper().strip() for c in S.REGISTERED_CATEGORIES)
    # Qt may make app-scoped relocations without changing the category map
    # shared with the legacy UI (Measure's Filter settings is one).
    # Classify is the reason this list has to be exhaustive rather than
    # representative: nine of its ten categories exist only in
    # `_APP_CATEGORY_SPECS`-style Qt regroups and appear nowhere in
    # `S.categories`, so leaving it out reported all nine as dead.
    from spacr.qt.screens.settings_model import categories_for_app

    # A MODULE THAT REGISTERS ITS OWN CATEGORY HAS TO HAVE REGISTERED IT.
    # `power.register_settings` merges "Power analysis" into `S.categories`
    # -- the single heading it groups all fifteen of its keys under, and the
    # one its blurb describes. In the running application the screen does
    # that on import; in a test process that never touched the module, the
    # category simply does not exist yet and its live blurb reads as dead.
    #
    # Registering it here asks the question the test means to ask: is this
    # blurb reachable, rather than has this process happened to import the
    # module that makes it so.
    try:
        from spacr.qt.screens.power import register_settings as _register_power
        _register_power()
    except Exception:                                    # noqa: BLE001
        pass

    for app_key in (
        "measure", "external_masks", "map_barcodes", "umap", "ml_analyze", "mask",
        "timelapse", "motility", "regression", "activation", "replication",
        # `classify_merged` was MISSING, and its absence cost two live
        # tooltips: they were deleted as unreachable on 2026-08-12 because
        # no app in this list rendered them. It renders both.
        "classify", "classify_merged", "train_cellpose", "cellpose_masks",
        "analyze_plaques", "recruitment", "invasion", "host_pathogen",
        # Curated layouts of their own whose headings exist nowhere else.
        # Barcode QC and Illumination register settings that are in no
        # shared category at all, and Power draws its own screen; leaving
        # any of the four out reports all of their blurbs as dead.
            "barcode_qc", "illumination", "anndata_export", "power",
            "explain_cv", "investigate_hit",
    ):
        known.update(
            c.upper().strip()
            for c in categories_for_app(app_key, S.categories)
        )
    # The umbrella headings are synthesised by `build_sections` when it nests
    # the advanced families, so they appear on no module's category map and
    # would read as dead blurbs without this.
    known.update(p.upper().strip() for p in S.CATEGORY_PARENTS.values())
    # Items 591-593: umbrellas one module declares for itself.
    from spacr.qt.screens.settings_model import _APP_CATEGORY_PARENTS
    known.update(p.upper().strip() for parents in
                 _APP_CATEGORY_PARENTS.values() for p in parents.values())
    # Item 591, 2026-09-28: an alpha heading ("CLOUD α") falls back to the
    # blurb of its plain name, so that name is live through it.
    # Item 592: Mask generation's per-object table has its own heading,
    # drawn by AppScreen rather than by a category.
    known.add("PER-OBJECT SETTINGS")
    mark = "\u0391"
    known.update(k[:-len(mark)].strip() for k in list(known)
                 if k.endswith(mark))
    dead = sorted(set(hints) - known)
    assert not dead, (
        f"SECTION_HINTS entries that match no settings section: {dead}"
    )


# ---------------------------------------------------------------------------
# 9. The regroup: no module renders an "Other" section, and the settings the
#    user called out are where they belong
# ---------------------------------------------------------------------------
#
# "Other" is what Qt calls the trailing bucket for keys in no category, and
# what utils.pretty_print_settings calls the same leftovers. It is not a
# heading anyone chose -- it is the absence of one.

def _rendered_sections(app_key):
    """(title, keys) per section, exactly as SettingsWidgets.build_sections
    would bucket them -- including the trailing "Other"."""
    pytest.importorskip("PySide6")
    from spacr.qt.screens.settings_model import (
        _APP_HIDDEN_CATEGORIES, _APP_HIDDEN_KEYS, categories_for_app,
        resolve_default_settings,
    )
    defaults = resolve_default_settings(app_key)
    hidden = _APP_HIDDEN_CATEGORIES.get(app_key, set())
    # Hidden KEYS as well as hidden categories. This mirror dropped only the
    # categories, so it reported an "Other" section for every module with a
    # hidden key -- `timelapse`, whose own module forces it True and does not
    # offer it -- while the real screen showed nothing of the kind. Measured:
    # SettingsWidgets("timelapse").build_sections() has no "Other", because a
    # hidden key gets no widget and the trailing section is built from
    # `self._widgets`. See INVARIANTS 6: hidden is not the same as absent,
    # and a mirror that models one and not the other fails on the difference.
    hidden_keys = _APP_HIDDEN_KEYS.get(app_key, frozenset())
    defaults = {k: v for k, v in defaults.items() if k not in hidden_keys}
    used, sections = set(), []
    for name, keys in categories_for_app(app_key, S.categories).items():
        if name in hidden:
            continue
        rows = [k for k in keys if k in defaults and k not in used]
        used.update(rows)
        if rows:
            sections.append((name, rows))
    leftover = [k for k in defaults if k not in used]
    if leftover:
        sections.append(("Other", leftover))
    return sections


@pytest.mark.parametrize(
    ("app_key", "expected"),
    [
        # "Labels & Classes", not "Data & Controls": renamed deliberately to
        # match Classify (CV)'s group of the same purpose. The two modules
        # did the same job under different words, so a settings CSV was not
        # portable between them and neither was a user's understanding.
        ("ml_analyze", [
            "Labels & Classes", "Feature Preparation",
            "Plate & Batch Correction",
            "Classifier & Validation", "Feature Selection & Importance",
            "Held-out Evaluation α",
            # "Output & Database" went with `save_to_db` on 2026-09-09
            # (357-Q4): that section held one setting, nothing read it, and
            # a heading with nothing under it is worse than no heading.
            "Plots & Heatmaps",
            "Runtime & Reliability",
        ]),
            ("mask", [
                # Item 591, 2026-09-28: Cloud is alpha; illumination
                # correction, the PSF (as Image Deconvolution) and the
                # enhancement chain are alpha sub-categories that
                # `build_sections` nests under Image Preprocessing.
                "Input & Metadata", "Cloud α", "Workflow & Test Run", "Image Preprocessing",
                # Item 596, 2026-09-29: unmixing runs on the raw field, so it
                # is the first sub-category of Image Preprocessing.
                "Spectral Unmixing α",
                "Illumination Correction α",
                # Item 557: Noise2Void denoises before the PSF and the chain.
                "Self-Supervised Denoising α",
                "Image Deconvolution α",
                "Image Enhancement α",
                'Image Quality',
                "Cell Segmentation", "Nucleus Segmentation",
            "Pathogen Segmentation", "Organelle Segmentation",
            "Organelle Segmentation (advanced)",
            # 503, 2026-09-25: the legacy Cellpose 3 settings, shown only
            # once an object's model setting names a Cellpose 3 model.
            "Cellpose 3",
            # Mask keeps the two shared filters in its per-object alpha group.
            "Object filtration α",
            # Item 910 (2026-11-10): cells grown from nuclei without a cell stain.
            "Cells From Nuclei α",
            "Quality Control",
            # Item 578, 2026-09-27: the robustness report re-segments after
            # the masks and their QC exist.
            "Segmentation Robustness α",
            "GPU Memory α",
            "Volumetric Processing (Beta)",
            # Item 592, 2026-09-28: Output & Storage and Runtime &
            # Reliability merged into Quality Control, which also holds the
            # robustness report as a nested alpha sub-category.
            "Time Axes & Tracking (Beta)", "Visualization & Diagnostics",
            "Additional Settings",
        ]),
        # "Illumination Correction" joined the Measure panel when the
        # illumination settings were folded into the measure defaults. The
        # correction rewrites the pixels every intensity feature is computed
        # from, so it is set on the run it affects; before, `measure`'s
        # defaults held none of its keys and
        # `prepare_illumination_correction` returned None on every GUI run.
        # It sits after the channel mapping and before the features for the
        # same reason: that is the order the run executes them in.
        # Item 595, 2026-09-28: the maintainer's regroup. Cloud nests under
        # Input & Experiment; the corrections nest under Image
        # Preprocessing, the assays under Features, and Runtime,
        # Profiling and the backend under Postprocessing
        # (_APP_CATEGORY_PARENTS). This is the flat order they are drawn
        # in; Image Enhancement offers no measure key, so it is not drawn.
        ("measure", [
            "Input & Experiment", "Cloud α", "Label Image Import α",
            "Mask & Channel Mapping",
            "Bleach Correction α", "Spectral Unmixing α",
            "Image Deconvolution (PSF)", "Illumination Correction",
            "Intensity Calibration α", "Plate Barcode Linkage α",
            "Features",
            # Item 898 (2026-11-10): vacuoles grouped inside Measure.
            "Vacuoles α",
            "Confluency α", "Cell Cycle α",
            "Wound Closure α", "Viability α",
            "CellProfiler α", "GPU Measurement α",
            "Time To Event α", "Lineage Trees α",
            "Object Filtering", "Crop Output", "3D Calibration (Beta)",
            "Runtime & Reliability", "GPU Memory α", "Profiling α",
            # Item 1204 step 2 (2026-12-10): the per-cell embedding runs
            # after the measurements, beside the profiles.
            "Per-cell embedding α",
            "Measurement Backend α",
        ]),
            ("timelapse", [
                "Input & Metadata", "Acquisition & Axes", "Image Preprocessing",
                # Item 596, 2026-09-29: unmixing runs on the raw field, so it
                # is the first sub-category of Image Preprocessing.
                "Spectral Unmixing α",
                # Item 591, 2026-09-28: as on Mask generation.
                "Illumination Correction α",
                # Item 557: Noise2Void denoises before the PSF and the chain.
                "Self-Supervised Denoising α",
                "Image Deconvolution α",
                "Image Enhancement α",
                'Image Quality',
                "Cell Segmentation", "Nucleus Segmentation",
            "Pathogen Segmentation", "Organelle Segmentation",
            "Organelle Segmentation (advanced)",
            # 503, 2026-09-25: the legacy Cellpose 3 settings, shown only
            # once an object's model setting names a Cellpose 3 model.
            "Cellpose 3",
            # The two advanced families, in the order the layout writes
            # them. They nest under one "Advanced settings" umbrella in
            # `build_sections`; this mirror is the FLAT category map, which
            # is where they are declared.
            "Image Preprocessing (per object)",
            "Object Filtration (all objects)",
            "Quality Control", "Tracking Setup", "Tracking Backends",
            # Item 537, 2026-09-27: lineage trees are built from the tracks
            # the backends above produce.
            "Lineage Trees α",
            # Item 771, 2026-11-07: divisions in those tracks are aligned
            # and compared with matched controls.
            "Division Analysis α",
            # Item 567, 2026-09-27: events are detected on the same tracks.
            "Event Detection α",
            "Visualization & Diagnostics", "Output & Storage",
            "Runtime & Reliability", "GPU Memory α",
        ]),
        ("motility", [
            "Objects & Channels", "Spatial & Temporal Calibration",
            "Motion Filtering", "Infection Classification",
            "XGBoost Infection Model", "Infection Clustering",
            "Embedding Search", "Motility Plots & QC",
            "Runtime & Reliability",
        ]),
        ("regression", [
            "Input Tables",
            # "Controls & Plate Design" + "Quality Filters" merged here on
            # 2026-08-17 (instruction 135): controls and filters are one
            # question -- which rows reach the model -- and they were two
            # sections with the response, the estimator and the hit-calling
            # rules between them.
            "Controls & Filters",
            "Plate & Batch Correction",
            # The response is asked for before the model, and the permutation
            # test's settings are one section instead of being split across
            # the model, the estimator knobs and the hit-calling rules.
            "Response",
            # "Significance & Hit Calling" merged in on the same day: which
            # correction, at what level, above which effect size IS how the
            # model's output becomes a claim.
            "Model & Inference",
            # Added when the robust and regularised fits brought knobs that
            # belong to one estimator rather than to all of them. Until they
            # were named, they landed in "Additional Settings" — the bucket
            # this whole test exists to keep empty.
            "Estimator Tuning",
            # "Regression Plots" and "Runtime & Reliability" were DELETED on
            # 2026-08-18 with instruction 135. The plot settings stopped being
            # settings -- the QC suite and the permutation plot are always on,
            # the log axes always off, and the limits are chosen automatically
            # and changed on the plot. Runtime & Reliability is how the whole
            # application behaves, not a regression setting, so it moved to
            # the general preferences.
            "Permutation Test",
        ]),
        ("activation", [
            "Model & Data", "Attribution Method", "Attribution Validation",
            "Map Display", "Map Quantification",
            # item 564 (2026-09-28): alpha-only heading, hidden with the gate.
            "Counterfactuals", "Output & Runtime",
        ]),
        ("replication", [
            "Replication Method", "Assay Inputs", "Size Proxy (Legacy)",
            "Vacuole Assignment", "Condition Metadata",
            "Object Filtering", "Quality Filters", "Replication Scoring",
            "Panels & Figures", "Panel QC", "Assay Output",
            "Runtime & Reliability",
        ]),
    ],
)
def test_requested_modules_use_workflow_ordered_categories(app_key, expected):
    """Every module-specific map is ordered and accounts for each key once."""
    sections = _rendered_sections(app_key)
    assert [name for name, _keys in sections] == expected
    rendered_keys = [key for _name, keys in sections for key in keys]
    from spacr.qt.screens.settings_model import (
        _APP_HIDDEN_KEYS, resolve_default_settings,
    )
    assert rendered_keys == list(dict.fromkeys(rendered_keys))
    # Every key is rendered exactly once EXCEPT the deliberately hidden ones.
    # Hidden is not absent (INVARIANTS 6): the key stays in the settings dict
    # at the value the module forces -- `timelapse` is True for the Timelapse
    # module -- and simply gets no control. Comparing against the unfiltered
    # defaults demands that a hidden key be rendered, which is the opposite
    # of what hiding it means.
    expected_keys = set(resolve_default_settings(app_key)).difference(
        _APP_HIDDEN_KEYS.get(app_key, frozenset()))
    assert set(rendered_keys) == expected_keys
    if app_key == "mask":
        assert dict(sections)["Additional Settings"] == [
            key for key in S.categories[S.PER_OBJECT_PREPROCESSING] if key in expected_keys]


@pytest.mark.parametrize("app_key", sorted(GUI_MODULE_DEFAULTS))
def test_no_module_renders_an_other_section(app_key):
    sections = dict(_rendered_sections(app_key))
    assert "Other" not in sections, (
        f"{app_key} shows an ungrouped 'Other' section holding "
        f"{sections['Other']}"
    )


def test_cellpose_and_classifier_custom_model_paths_are_distinct():
    """The shared-looking names have different consumers and value types."""
    assert "custom_model" not in S.categories["Computer Vision Model"]
    assert "model_name" in S.categories["Computer Vision Model"]
    assert "custom_model" in S.categories["Cellpose"]
    assert "model_name" not in S.categories["Cellpose"]
    assert S.expected_types["custom_model"] == (str, type(None))
    assert S.expected_types["custom_model_path"] is str


def test_the_cv_dataset_class_keys_are_grouped_with_the_dataset():
    """The four metadata_item_* keys name the classes and the wells behind
    them; they printed under "Other", away from class_metadata."""
    training = S.categories["Training Classes"]
    for key in ("metadata_item_1_name", "metadata_item_1_value",
                "metadata_item_2_name", "metadata_item_2_value"):
        assert key in training, key
    assert "class_metadata" in training
    # `metadata_type_by` was here and is RETIRED (instruction 229): it named
    # the column a class is defined by, which is the Classes editor's own
    # column field. What replaced it is `classes`, and that is grouped here
    # too -- so the grouping this test protects is intact.
    assert "classes" in training


def test_dataset_shaping_settings_are_not_filed_as_advanced():
    """normalize scales every image; nuclei_limit / pathogen_limit decide
    which rows exist at all. None of the three is a tuning knob."""
    advanced = set(S.categories["Advanced"])
    assert "normalize" not in advanced
    assert "nuclei_limit" not in advanced
    assert "pathogen_limit" not in advanced
    assert "normalize" in S.categories["General"]
    assert {"nuclei_limit", "pathogen_limit"} <= set(S.categories["Measurements"])


def test_the_replication_module_shows_no_invasion_heading():
    """compartment / group_column / level / change_plate are shared by both
    assays, so filing them under "Invasion Assay" made the Replication panel
    render a heading for an assay it does not run."""
    titles = [t for t, _ in _rendered_sections("replication")]
    assert "Invasion Assay" not in titles, titles


def test_the_measure_module_shows_no_segmentation_headings():
    """The per-object minimum sizes are measurement filters that only
    measure_crop sets; under Cell / Nucleus / Pathogen they gave Measure three
    headings holding one or two size fields and no segmentation."""
    titles = [t for t, _ in _rendered_sections("measure")]
    for gone in ("Cell", "Nucleus", "Pathogen"):
        assert gone not in titles, titles
    measurements = set(S.categories["Measurements"])
    assert {"cell_min_size", "nucleus_min_size", "pathogen_min_size",
            "cytoplasm_min_size", "merge_edge_pathogen_cells"} <= measurements


# ---------------------------------------------------------------------------
# 12. The regroup is presentation only (instruction 73, item 3)
# ---------------------------------------------------------------------------
# "Moving a key between GUI categories must not change its name or its
# meaning -- the category is presentation. A test should assert that the set
# of keys a module offers is unchanged by the regroup, because that is the
# failure that would silently drop a setting from a run."

def test_the_regroup_does_not_change_which_keys_a_module_offers():
    """Every key a module offers is still categorised somewhere.

    This is the failure worth excluding: a settings CSV names KEYS, not
    headings, so a file written before the regroup must load and mean
    exactly what it meant. A key that fell out of every category during the
    move would be silently dropped from the panel while remaining in the
    settings dict -- the phantom-setting failure mode this project already
    has eleven of.
    """
    from spacr.qt.screens.settings_model import _APP_HIDDEN_KEYS

    categorised = set(_all_categorised_keys())
    for app_key in GUI_MODULE_DEFAULTS:
        # A HIDDEN KEY IS NOT OFFERED, so losing its category loses nothing:
        # it draws no widget either way, and it is still in the settings
        # dict, which is what this test exists to protect.
        hidden = _APP_HIDDEN_KEYS.get(app_key, frozenset())
        offered = set(_defaults_for(app_key)) - set(hidden)
        lost = sorted(offered - categorised - ORGANELLE_KEYS_KEPT_IN_GENERAL)
        assert not lost, f"{app_key!r} offers uncategorised settings: {lost}"


def test_the_regrouped_families_hold_only_keys_that_existed_before():
    """The regroup MOVES keys; it must not invent them."""
    known = set(S.expected_types) | _every_default_key()
    for heading in ADVANCED_FAMILY_HEADINGS:
        for key in S.categories.get(heading, ()):
            assert key in known, (heading, key)


def test_a_family_heading_groups_by_object_so_it_reads_as_one_decision():
    """`cell_min_size` and `nucleus_min_size` are one decision applied twice.

    Ordering by object is what makes that visible in a FLAT panel, which is
    the only kind this settings screen has -- `build_sections` returns one
    header and its rows, with no third level to nest a per-object
    sub-section under.
    """
    members = S.categories["Object filtration"]
    seen_objects = []
    for key in members:
        obj = key.split("_", 1)[0]
        if obj not in seen_objects:
            seen_objects.append(obj)
    # Each object's keys must be contiguous: an object may not reappear
    # after another one has started.
    order = [key.split("_", 1)[0] for key in members]
    collapsed = [o for i, o in enumerate(order) if i == 0 or order[i - 1] != o]
    assert collapsed == seen_objects, collapsed


def test_the_per_object_headings_actually_shrank():
    """The deliverable is a NUMBER, and it is recorded in instruction 73."""
    assert len(S.categories["Cell"]) <= 10
    assert len(S.categories["Nucleus"]) <= 10
    assert len(S.categories["Pathogen"]) <= 10


def test_measurements_keeps_the_sizes_an_earlier_decision_gave_it():
    """Not everything shared should move.

    The per-object minimum sizes are measurement filters that only
    measure_crop sets. Pulling them into a shared filtration heading would
    put Measure's three near-empty segmentation headings back by another
    route, which is exactly what filing them under Measurements fixed.
    """
    measurements = set(S.categories["Measurements"])
    assert {"cell_min_size", "nucleus_min_size", "pathogen_min_size",
            "cytoplasm_min_size"} <= measurements
    for heading in ADVANCED_FAMILY_HEADINGS:
        assert not (set(S.categories.get(heading, ())) & measurements), heading
