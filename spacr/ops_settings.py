"""Types, categories and help for every optical-pooled-screening setting.

Each setting is registered with its type, tooltip and category when it is
added. A setting with no type cannot be validated, a setting with no tooltip
has no help text, and a setting in no category does not appear in the panel.

Tooltips describe the setting's effect on the result rather than repeating
its name. For example, "The number of features" repeats the label, whereas
"More features find more overlap and cost time and memory; below about 2000
a sparse field stops matching" states the effect of raising or lowering it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .measurement_schema import CURRENT_FEATURE_DEFINITIONS
from .ops_flatfield import FLAT_MIN_OBJECTS

#: The default of every setting :func:`spacr.ops_engine.run_ops` reads, and
#: of nothing else. A key the engine does not read has no place in its panel:
#: it would be a control that changes nothing.
#:
#: THE FOUR MEASURED NUMBERS REPEAT A CONSTANT IN :mod:`spacr.ops_engine`,
#: which is where each is recorded with the measurement that produced it.
#: They are repeated rather than imported because importing the engine here
#: would pull numpy, scipy and the whole OPS stack into every settings
#: registration, including the GUI's; the two copies are held equal by
#: tests/test_every_ops_setting_is_declared.py.
#: The measured columns no profile is made from (item 1296): steps 11 to 16 of
#: the granularity spectrum, of every channel and compartment. The default of
#: ``ops_profile_left_out_features`` and what the ``coarse_granularity`` step
#: of Measure's ``profiling_feature_selection`` leaves out.
PROFILE_LEFT_OUT_FEATURES: Tuple[str, ...] = ("*_granularity_1[1-6]",)

OPS_DEFAULTS: Dict[str, object] = {
    "genotype_source": None,
    "phenotype_source": None,
    "dst_root": None,
    "plate": "",
    "ops_gpu": True,
    "n_workers": 26,
    "ops_sbs_nucleus_model": "cpsam",
    "ops_cellpose_model": "cpsam_v2",
    "ops_sbs_cellpose_diameter": None,
    "ops_sbs_tile_batch": 0,
    "ops_library": None,
    "ops_base_channels": "CY3,A594,CY5,CY7",
    "ops_read_threshold": 315.0,
    "ops_read_mode": None,
    "ops_raster_overlap": 213,
    "ops_window_overlap": 96,
    "ops_compose_blend": "feather",
    "ops_tile_origin": "paste",
    "ops_stitch_read_threads": 4,
    "ops_stitch_edge_workers": 1,
    "ops_stitch_subpixel": True,
    "ops_stitch_robust_solve": False,
    "ops_placement_seed": None,
    "ops_placement_seed_mode": "subset",
    "ops_placement_seed_export": True,
    "ops_placement_seed_check_pixels": False,
    "ops_placement_seed_tolerance": 2.0,
    "ops_ph_placement_seed": None,
    "ops_sites": None,
    "ops_phases": None,
    "ops_require_versions": None,
    "ops_objects_resume": True,
    "ops_objects_keep_windows": False,
    "ops_reuse_unprovenanced_objects": False,
    "ops_replay_cellpose_weights": None,
    "ops_replay_old_settings": False,
    "ops_objects_windows_dir": None,
    "ops_store_raw_masks": True,
    "ops_footprint": 3.0,
    "ops_store_reads": False,
    "ops_spot_detector": "native",
    "ops_cell_rule": "mapped",
    "ops_crosstalk": "argmax_median",
    "ops_channel_registration": "spots_refine",
    "ops_cycle_subpixel": "per_plane",
    "ops_cycle_interpolation": "linear",
    "ops_read_edge_margin": "valid_pixels",
    "ops_registration_precision": "float32",
    "ops_registration_backend": "gpu",
    "ops_field_diagnostics": False,
    "ops_read_mismatches": 0,
    "ops_min_reads": None,
    "ops_min_fraction": 0.6,
    "ops_min_top_share": 0.9,
    "ops_call_rule": "top_share",
    "ops_single_read_quality": 0.06,
    "ops_ph_channels": "DAPI,GFP,A594,AF750",
    "ops_ph_image_format": "ome-zarr",
    "ops_ph_merged_export": False,
    "ome_zarr_ngff_version": "0.6",
    "ome_zarr_store_registration": False,
    "ome_zarr_upgrade_link": True,
    "ops_ph_cell_channel": "AF750",
    "ops_ph_nucleus_model": "cpsam",
    "ops_ph_cell_model": "cpsam",
    "ops_ph_nucleus_diameter": None,
    "ops_ph_cell_diameter": None,
    "ops_ph_downsample": 1,
    "ops_ph_nucleus_downsample": "same",
    "ops_ph_spanning_merge": "best_parent",
    "ops_ph_segment_flatfield": True,
    "ops_ph_tile_batch": 0,
    "batch_size": "auto_vram",
    "mask_eval_batch_size": "auto_vram",
    "mask_eval_batch_cap": 32,
    "mask_batch_seed": 42,
    "gpu_vram_budget_gb": None,
    "randomize": True,
    "mask_inference_precision": "auto",
    "gpu_deterministic": False,
    "gpu_memory_margin_gb": 1.5,
    "ops_ph_sites": None,
    "ops_ph_texture": True,
    "ops_ph_pathogen_channel": None,
    "ops_ph_pathogen_model": "cpsam",
    "ops_ph_pathogen_diameter": None,
    "ops_ph_pathogen_min_area": 0,
    "ops_ph_organelle_channel": None,
    "ops_ph_organelle_morphology": "spots",
    "ops_ph_organelle_method": "otsu",
    "ops_ph_organelle_model": "cpsam",
    "ops_ph_organelle_diameter": None,
    "ops_ph_organelle_min_area": 10,
    "ops_feature_screen_old": None,
    "ops_feature_screen_new": None,
    "ops_feature_screen_cells": None,
    "ops_feature_screen_id_columns": None,
    "ops_feature_screen_label": 'gene',
    "ops_feature_screen_guide": 'sgRNA',
    "ops_feature_screen_families": None,
    "ops_feature_screen_permutations": 500,
    "ops_feature_screen_perm_unit": 'guide',
    "ops_feature_screen_seed": 0,
    "ops_feature_screen_ridge": 1e-06,
    "ops_feature_screen_greedy_threshold": 0.0,
    "ops_feature_screen_mlp": False,
    "ops_feature_screen_device": 'auto',
    "ops_feature_screen_dst": None,
    "ops_merge_threshold": 4.0,
    "ops_merge_strategy": "current",
    "ops_merge_stitch_source": "metadata",
    "ops_merge_stage_positions": None,
    "ops_merge_min_votes": 4,
    "ops_merge_min_match_fraction": 0.51,
    "ops_merge_fallback_share": 0.05,
    "ops_design": None,
    "ops_control_prefix": "nontargeting",
    "ops_bootstrap": 0,
    "ops_pvalue_null": "calibrated",
    "ops_test_features": None,
    "ops_mitotic_dna_z": 3.0,
    "ops_mitotic_rule": "dna_area",
    "ops_mitotic_term_z": None,
    "ops_genotype_table": None,
    "ops_pool_wells": None,
    "ops_pool_interphase": False,
    "ops_feature_qc": True,
    "ops_feature_qc_relative_mad": True,
    "ops_ownership": "closer_match",
    "ops_align_model": "tile_affine",
    "ops_align_tile_min_nuclei": 200,
    "ops_align_match_radius": 3.0,
    "ops_align_trim_passes": 3,
    "ops_flatfield": "exact",
    "ops_flatfield_maps": None,
    "ops_flatfield_build": "auto",
    "ops_flatfield_fields_per_well": "all",
    "ops_flatfield_final_map": "sample",
    "ops_flatfield_skip_wells": None,
    "ops_flatfield_fields": 204,
    "ops_flatfield_channel_fit": None,
    "ops_flatfield_nuclear_stains": ['A594'],
    "ops_flatfield_object_fields": 'all',
    "ops_flatfield_field_list": None,
    "ops_flatfield_nuclear_channel": None,
    "ops_flatfield_nuclei": None,
    "ops_flatfield_dark": None,
    "ops_flatfield_nuclear_maps": None,
    "ops_flatfield_block_px": 16,
    "ops_flatfield_fit": "local_quadratic_log",
    "ops_flatfield_sigma_px": 32.0,
    "ops_flatfield_ridge": None,
    "ops_flatfield_floor": 0.10,
    "ops_flatfield_centre_cells": 18,
    "ops_flatfield_lookup": None,
    "ops_flatfield_map_grid": None,
    "ops_flatfield_centre_offset": 8.0,
    "ops_flatfield_field_px": None,
    "ops_flatfield_min_objects": FLAT_MIN_OBJECTS,
    "ops_flatfield_holdout_fields": None,
    "ops_flatfield_holdout_n": 24,
    "ops_flatfield_seed": 0,
    "ops_flatfield_holdout_images": None,
    "ops_flatfield_holdout_masks": None,
    "ops_flatfield_compare_maps": None,
    "ops_flatfield_radial_edges": [0, 500, 1000, 1400, 1600, 1800, 1900, 2000, 2100],
    "ops_flatfield_bootstrap": 2000,
    "ops_flatfield_bootstrap_seed": 20261109,
    "ops_flatfield_min_bin_cells": 100,
    "ops_ph_funk_features": False,
    "ops_ph_zernike": False,
    "ops_ph_profile_features": None,
    "ops_ph_cytoskeleton_channels": None,
    "ops_ph_profile_optional_families": None,
    "ops_ph_granularity_subsample": 1.0,
    "ops_ph_granularity_prefilter": "none",
    "ops_ph_profile_outside_rule": "object",
    "ops_ph_feature_definitions": CURRENT_FEATURE_DEFINITIONS,
    "pixel_size_um": None,
    "foci_tophat_radius_um": 1.0625,
    "foci_sigma_um": 0.31875,
    "foci_tophat_radius_px": None,
    "foci_sigma_px": None,
    "foci_threshold": 6.0,
    "ops_ph_nucleus_fragment_merge": "off",
    "ops_ph_nucleus_fragment_max_gap_px": 2.0,
    "ops_ph_nucleus_fragment_min_solidity": 0.94,
    "ops_ph_nucleus_fragment_max_dip": None,
    "ops_ph_nucleus_fragment_min_contact_px": 0.0,
    "ops_ph_nucleus_fragment_max_valley_dip": 0.30,
    "ops_ph_nucleus_fragment_max_area_rel": None,
    "ops_ph_cellless_nuclei": "drop",
    "ops_ph_cellless_nucleus_max_distance_px": 5.0,
    "ops_ph_cellless_grow_min_nucleus_px": 200.0,
    "ops_ph_extra_nuclei": "drop_exclude",
    "ops_ph_merge_small_nuclei_px": 0.0,
    "ops_ph_shared_cell_split": "off",
    "ops_ph_shared_cell_split_min_nucleus_px": 200.0,
    "ops_drop_failed_fields": False,
    "ops_failed_field_links": "keep",
    "ops_drop_nonfinite_rows": False,
    "ops_profile_normalisation": "robust_z",
    "ops_tvn_engine": "profiles",
    "ops_tvn_mode": "streamed",
    "ops_tvn_pca_sample": 100000,
    "ops_tvn_seed": 0,
    "ops_tvn_components": None,
    "ops_tvn_whiten_epsilon": 3.0,
    "ops_well_statistics": "two_pass",
    "ops_cluster_benchmark": False,
    "ops_benchmark_corum": None,
    "ops_benchmark_kegg": None,
    "ops_benchmark_string": None,
    "ops_reference_clusters": None,
    "ops_cluster_resolutions": "5,10,12,15,16,17,18,20,22",
    "ops_cluster_seed": 42,
    "ops_consensus_runs": 0,
    "ops_mitotic_model": None,
    "ops_merged_root": None,
    "ops_seal_store": False,
    "ops_merged_flatfield": True,
    "ops_merged_dtype": 'uint16',
    "ops_merged_save_sbs": False,
    "ops_crop_per_guide": None,
    "ops_crop_size": None,
    "ops_crop_image_format": "ome-zarr",
    "ops_crop_channels": None,
    "ops_crop_flatfield": True,
    "ops_crop_seed": 0,
    "ops_crop_all_nt": True,
    "ops_crop_control_fraction": 0.01,
    "ops_crop_masks": True,
    "embedder": "none",
    "embedder_variant": "",
    "embedder_weights": "",
    "embedder_weights_sha256": "",
    "embedder_channels": "",
    "embedder_stains": "",
    "embedder_precision": "float32",
    "embedder_batch_size": 64,
    "embedder_device": "",
    "embedder_evaluate": False,
    "crop_margin_px": 0,
    "crop_zero_outside": False,
    "save_png": False,
    "ops_max_files_per_folder": 10000,
    "ops_ph_secondary_channels": None,
    "ops_ph_secondary_window": 1024,
    "ops_ph_secondary_min_ncc": 0.8,
    "ops_ph_register_files": 'ncc',
    "ops_ph_register_target": 'DAPI',
    "ops_ph_register_sources": None,
    "ops_ph_register_never": ['AF750'],
    "ops_ph_register_riders": {'AF750': 'A594'},
    "ops_ph_reimage_measure": [],
    "ops_ph_register_bandpass_sigmas": [1.0, 8.0],
    "ops_ph_register_min_ncc_bandpass": 0.5,
    "ops_ph_register_estimators": ['bandpass', 'edge'],
    "ops_ph_register_edge_sigmas": [2.0, 16.0],
    "ops_ph_register_min_ncc_edge": 0.08,
    "ops_ph_register_max_spread_edge": 3.0,
    "ops_ph_register_fallback": 'local_median',
    "ops_ph_register_neighbours": 2,
    "ops_ph_register_weak_ncc": 0.25,
    "ops_ph_register_min_accepted": 0.9,
    "ops_ph_register_max_residual": 2.0,
    "ops_ph_register_linear": 'field',
    "ops_ph_secondary_warp": 'affine',
    "ops_ph_secondary_warp_order": 1,
    "ops_ph_min_channel_coverage": 1.0,
    "ops_ph_shifted_pixels": 'recorded',
    "ops_ph_measure_gpu": False,
    "ops_cross_field_ownership": True,
    "ops_cross_field_metric": 'centroid',
    "ops_cross_field_min_overlap": 0.5,
    "ops_cross_field_policy": 'owner_only',
    "ops_cross_field_rule": 'nearest_centre',
    "ops_cross_field_owner_centroid": 'nucleus_linked',
    "ops_label_prefetch": 2,
    "ops_rescue_max_clipped": None,
    "ops_rescue_bias_threshold": 0.041,
    "ops_profile_include_biased_rescues": False,
    "ops_owner_link_inherit": 'inherit_nn',
    "ops_cross_field_radius_px": 24.0,
    "ops_cross_field_whole_margin_px": 0,
    "ops_reference_counts": None,
    "ops_reference_counts_level": 'sbs',
    "ops_reference_shuffles": 1000,
    "ops_reference_seed": 0,
    "ops_retry_missing": False,
    "ops_max_failed_field_share": 0.01,
    "ops_raw_exclusions_file": "",
    "ops_crop_flat_mean_one": False,
    "ops_decode_preset": "rule_a_s2",
    "ops_registration_refine_px": 3,
    "ops_spot_min_peak": 20.0,
    "ops_spot_overrule_share": 0.5,
    "ops_decode_library_calibration": True,
    "ops_calibration_passes": 2,
    "ops_calibration_min_labels": 30,
    "ops_decode_runner_up": True,
    "ops_runner_up_margin": 0.1,
    "ops_decode_impute_missing_cycles": True,
    "ops_assign_by_cell_territory": True,
    "ops_tie": 1.0,
    "ops_decode_quality_weighted": True,
    "ops_vote_weight_floor": 0.05,
    "ops_read_distance_weight": "off",
    "ops_read_distance_decay_px": 4.0,
    "ops_read_distance_interior_px": 0.0,
    "ops_read_distance_min_weight": 0.05,
    "ops_read_neighbour_discount": 0.25,
    "ops_read_neighbour_reach": 10.0,
    "ops_sbs_cell_method": "off",
    "ops_sbs_cell_model": "cpsam",
    "ops_sbs_cell_threshold": None,
    "ops_read_assignment": "nucleus_reach",
    "ops_nucleus_first_bleed_curve": "fit",
    "ops_nucleus_first_max_bleed": 0.5,
    "ops_nucleus_first_min_reads": 1.0,
    "ops_ring_owner": False,
    "ops_ring_margin_px": 2.0,
    "ops_ring_min_px": 3.0,
    "ops_ring_max_px": 7.0,
    "ops_ring_max_reads": 2,
    "ops_ring_require_cell_label": True,
    "ops_ring_core_empty": True,
    "ops_ring_bleed_gate": False,
    "ops_genotype_auto": False,
    "ops_err_decoy": True,
    "ops_err_split": True,
    "ops_err_silver": True,
    "ops_auto_reps": 2000,
    "ops_auto_seed": 1,
    "ops_auto_min_silver": 100,
    "ops_decode_pixel_fallback": True,
    "ops_pixel_read_gate": True,
    "ops_pixel_percentile": 97.0,
    "ops_pixel_radius": 10.0,
    "ops_pixel_ownership": "read_rule",
    "ops_pixel_footprint": 5.0,
    "ops_pixel_min_pixels": 2,
    "ops_pixel_min_fraction": 0.6,
    "ops_pixel_quality": 0.1,
    "ops_decoy_library_k": 4,
    "ops_decoy_seed": 1,
    "ops_guide_scaffolds": [
        "GTTTTAGAGCTAGAAATAGCAAGTTAAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC",
        "GTTTAAGAGCTATGCTGGAAACAGCATAGCAAGTTTAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC",
        "GTTTCAGAGCTATGCTGGAAACAGCATAGCAAGTTGAAATAAGGCTAGTCCGTTATCAACTTGAAAAAGTGGCACCGAGTCGGTGC"],
    "ops_guide_upstream": "GGCTTTATATATCTTGTGGAAAGGACGAAACACCG",
    "ops_decoy_max_run": 4,
    "ops_decoy_multiplicity": "built",
    "ops_decoys_declared_off": False,
    "ops_fdr_scale": "auto",
    "ops_decode_threshold_mode": "auto",
    "ops_decode_fdr_max": 0.1,
    "ops_decode_fdr_per_source": True,
    "ops_decode_auto_grid": None,
    "ops_decode_auto_ci": True,
    "ops_decode_auto_tune_fraction": 0.5,
    "ops_decode_auto_seed": 0,
    "ops_decode_auto_spot_grid": [],
    "ops_decode_auto_objective": "recall_at_fdr",
    "ops_decode_auto_f_beta": 1.0,
    "ops_decode_auto_unreachable": "lowest_fdr",
    "ops_decode_target_fdr": None,
    "ops_decode_dataset_rule": "beat_reference",
    "ops_brieflow_yield": None,
    "ops_brieflow_split_read": None,
    "ops_decode_target_fdr_reference": None,
    "ops_brieflow_fair_fdr": None,
    "ops_decode_split_guard": 0.1,
    "ops_decode_dataset_weights": None,
    "ops_decode_fdr_calibration": "never",
    "ops_never_barcode_k": 4,
    "ops_never_barcode_seed": 1,
    "ops_never_barcode_sets": "n1_n2",
    "ops_never_error_model": "distance_2",
    "ops_decode_skip_unplaced_sites": True,
    "ops_store_field_cache": False,
    "ops_sbs_store_pixels": "both",
    "ops_decode_revote": False,
    "ops_store_values_raw": False,
    "ops_read_cache_floor": 100.0,
    "ops_decode_qc": False,
    "ops_decode_qc_model": "xgboost",
    "ops_decode_qc_features": None,
    "ops_decode_qc_seed": 0,
    "ops_decode_qc_max_calls": 20000,
    "ops_decode_qc_bleed_panel": False,
    "ops_decode_qc_depth_curve": False,
    "ops_genotype_confidence": False,
    "ops_confidence_model": "hist_gbm",
    "ops_confidence_calibration": "target_decoy",
    "ops_confidence_bins": 10,
    "ops_confidence_seed": 20261107,
    "ops_confidence_min": None,
    "ops_compare_tables": None,
    "ops_compare_match_px": 4.0,
    "ops_compare_fields": None,
    "ops_compare_match": "centroid",
    "ops_compare_reference_masks": None,
    "ops_compare_spacr_masks": None,
    "ops_compare_reference_objects": ["Cells", "Nuclei"],
    "ops_compare_iou": 0.5,
    "ops_compare_reference_calls": None,
    "ops_compare_call_columns": None,
    "ops_compare_spacr_calls": None,
    "ops_compare_edge_policy": "exclude",
    "ops_compare_mask_scale": None,
    "ops_compare_control_seed": 0,
    "ops_aggregate_level": "guides",
    "ops_nt_rows": None,
    "ops_profile_weighting": None,
    "ops_guide_efficacy": None,
    "ops_guide_efficacy_iters": 20,
    "ops_guide_efficacy_emax": 1.0,
    "ops_profile_cell_cycle": None,
    "ops_profile_g1_sg2_split_log2": 0.3,
    "ops_profile_cell_cycle_method": "",
    "cell_cycle_s_g2_gate": "local_g2",
    "ops_mitotic_source": "rule",
    "ops_cell_cycle": None,
    "ops_cell_cycle_model_family": 'tabular',
    "ops_cell_cycle_tabular": 'hgb',
    "ops_cell_cycle_base_model": '',
    "ops_cell_cycle_finetune": 'screen',
    "ops_cell_cycle_dna_channel": None,
    "ops_cell_cycle_mt_channel": None,
    "ops_cell_cycle_arrest_genes": 'default',
    "ops_cell_cycle_labels": '',
    "ops_cell_cycle_label_queue": 0,
    "ops_cell_cycle_label_channels": None,
    "ops_cell_cycle_seed": 0,
    "ops_tvn_fit_cells": "pooled",
    "ops_penetrance": "off",
    "ops_penetrance_folds": 5,
    "ops_penetrance_nt_pool": 20000,
    "ops_penetrance_lambda": 0.5,
    "ops_escaper_dbic": 10.0,
    "ops_escaper_min_sep": 2.0,
    "ops_phase_tests": False,
    "ops_phase_null": "targeting",
    "ops_neighbour_effects": False,
    "ops_neighbour_receivers": "inactive",
    "ops_neighbour_null_reps": 5,
    "ops_neighbour_radius_px": 50,
    "ops_neighbour_grid_px": 2,
    "ops_neighbour_active": None,
    "ops_profile_shrinkage": None,
    "ops_profile_shrinkage_prior_df": 4.0,
    "ops_profile_generic_axes": None,
    "ops_profile_essential_axis_min_rho": 0.3,
    "ops_profile_similarity": None,
    "ops_guide_null_size": 200000,
    "ops_profile_responder_alpha": 0.05,
    "ops_profile_space": None,
    "ops_fusion_blocks": None,
    "ops_profile_cells": None,
    "ops_profile_wells": None,
    "ops_profile_run": "",
    "ops_profile_recipe": "cell_tvn_nt",
    "ops_profile_impute": "median",
    "ops_profile_outlier_filter": "off",
    "ops_profile_pca_sample": "pooled_seed0",
    "ops_profile_pca_variance": 0.99,
    "ops_profile_pca_components": None,
    "ops_profile_feature_weights": None,
    "ops_profile_left_out_features": list(PROFILE_LEFT_OUT_FEATURES),
    "ops_profile_feature_selection": False,
    "ops_profile_feature_selection_min_agreement": 0.2,
    "ops_profile_feature_selection_max_correlation": 0.9,
    "ops_profile_nt_grouping": "pooled",
    "ops_profile_aggregation": "cell_to_gene_trim",
    "ops_profile_guide_tvn": False,
    "ops_profile_guide_tvn_whiten_epsilon": "auto",
    "ops_profile_guide_tvn_tuning": "guide_replicates",
    "ops_profile_min_cells": 10,
    "ops_profile_nuisance": [],
    "ops_profile_nuisance_fit": "controls",
    "ops_profile_phase_filter": None,
    "ops_profile_out_of_core": False,
    "ops_profile_scratch_dir": None,
    "ops_profile_clean_memory_gb": 8.0,
    "ops_profile_clean_scope": "well",
    "ops_profile_active_filter": None,
    "ops_profile_cell_state": None,
    "ops_profile_gene_universe": None,
    "ops_mitotic_index_test": False,
    "ops_mitotic_index_min_cells": 50,
    "ops_mitotic_index_reference": None,
    "ops_reference_dir": None,
    "ops_scoring_inputs": None,
    "ops_scoring_genes": None,
    "ops_scoring_null_size": 10000,
    "ops_scoring_min_complex": 3,
    "ops_scoring_references": ["CORUM@REPORT", "STRING>=0.7@REPORT"],
    "ops_scoring_cluster_jitter": 1e-3,
    "ops_scoring_cluster_seeds": [0, 1, 2],
    "ops_scoring_figures": True,
    "ops_scoring_metrics": None,
    "ops_scoring_corum_file": None,
    "ops_scoring_string_file": None,
    "ops_scoring_string_thresholds": [0.4, 0.7, 0.9],
    "ops_scoring_corum_coverage": 0.333,
    "ops_scoring_pca_variance": 0.9,
    "ops_scoring_benchmark_genes": "all",
    "ops_scoring_benchmark_seed": 0,
    "ops_hits_feature_p": 0.001,
    "ops_hits_fdr": [0.05, 0.01],
    "ops_hits_expression_table": None,
    "ops_hits_cell_line": None,
    "ops_hits_compartments": "periscope",
    "ops_hits_min_cells": 20,
    "ops_hits_reference_list": None,
    "ops_eval_references": ["CORUM", "STRING>=0.7", "STRING>=0.4", "KEGG", "BioGRID"],
    "ops_eval_split": "all",
    "ops_eval_null_size": 5000,
    "ops_eval_heldout_folds": 5,
    "ops_eval_decoys": 10,
    "ops_eval_time_split": False,
    "ops_eval_covariates": None,
    "ops_deterministic_blas": True,
    "ops_blas_threads": 2,
    "ops_ph_acquisitions": None,
    "ops_ph_use_acquisition": None,
    "ops_ph_pipeline": False,
    "ops_ph_measure_workers": None,
    "ops_ph_stage_dir": None,
    "ops_ph_stage_ahead": 48,
    "ops_ph_stage_threads": 4,
    "ops_ph_segment_overlap": True,
    "gpu_fields_in_flight": "auto",
    "ops_ph_measure_gpu_check": True,
    "ops_archive_root": None,
    "ops_archive_verify": 'md5',
    "ops_archive_delete_local": False,
    "ops_gpu_admission": False,
    "ops_gpu_idle_checks": 6,
    "ops_gpu_min_process_mib": 500,
    "ops_gpu_vram_cap_gb": None,
    "ops_gpu_ignore_process_patterns": None,
    "ops_tables_integer_keys": False,
    "ops_tables_layout": 'compartments',
    "ops_store_row_copy": False,
    "ops_stress_report": False,
    "ops_modules_runs": 100,
    "ops_modules_precomputed_embedding": False,
    "ops_modules_profiles": None,
    "ops_modules_driver_profiles": None,
    "ops_eval_mitocarta": None,
    "ops_eval_external_modules": None,
    "ops_eval_arms": None,
    "ops_report_read_stage": False,
    "ops_report_overlap_zones": False,
    "ops_report_edge_bin_px": 100,
    "ops_report_external_cells": None,
    "ops_report_external_max_px": 8.0,
    "ops_cluster_rows": None,
    "ops_cluster_graph": ['phate', 'knn'],
    "ops_cluster_knn": 12,
    "ops_cluster_sweep_resolutions": None,
    "ops_cluster_seeds": [42, 1, 2],
    "ops_cluster_target_clusters": 227,
    "ops_cluster_shuffles": 1,
    "ops_cluster_gene_list": None,
    "ops_cluster_published": None,
    "ops_cluster_published_controls": True,
    "ops_cluster_sweep_controls_background": False,
    "ops_consensus_bootstraps": 20,
    "ops_consensus_seed": 100,
    "ops_consensus_draw_seed": 8000,
    "ops_consensus_knn": 10,
    "ops_consensus_k": None,
    "ops_consensus_k_ratio": [209, 2647],
    "ops_consensus_method": 'average',
    "ops_consensus_min_cooc": 0.0,
    "ops_consensus_force_genes": True,
    "ops_consensus_min_stability": 0.5,
    "ops_consensus_resolution": None,
    "ops_consensus_match_count": True,
    "ops_consensus_guides": None,
    "ops_consensus_space": 'hybrid',
    "ops_consensus_mode": 'profile',
    "ops_consensus_pairs_search": 'fast',
    "ops_consensus_cells": None,
    "ops_consensus_view_columns": 50,
    "ops_bench_replicates": 20,
    "ops_bench_replicate_seed": 7000,
    "ops_bench_cluster_seed": 100,
    "ops_bench_gate_copies": 40,
    "ops_bench_gate_noise": 1.7e-3,
    "ops_bench_gate_alpha": 0.05,
    "ops_bench_gate_limit": 0.05,
    "ops_bench_margin_quantile": 0.95,
    "ops_bench_gate_record": None,
    "ops_bench_gate_arm": 'consensus',
    "ops_bench_half": 1,
    "ops_bench_null_permutations": 1000,
    "ops_maxproj_rows": None,
    "ops_maxproj_guides": None,
    "ops_maxproj_views": None,
    "ops_maxproj_pca_variance": 0.99,
    "ops_maxproj_similarity": 'cosine',
    "ops_maxproj_bins": 3,
    "ops_maxproj_calibration_permutations": 50,
    "ops_maxproj_null_permutations": 200,
    "ops_maxproj_seed": 20261119,
    "ops_maxproj_graph": 'knn',
    "ops_maxproj_knn": 10,
    "ops_maxproj_edge_p": 0.05,
    "ops_maxproj_resolutions": None,
    "ops_maxproj_leiden_seeds": [42, 1, 2],
    "ops_maxproj_k": None,
    "ops_maxproj_consensus": False,
    "ops_maxproj_save_views": True,
    "ops_voyager3_clusters": None,
    "ops_voyager3_cluster_column": "cluster",
    "ops_voyager3_cluster_ids": None,
    "ops_voyager3_organism": "human",
    "ops_voyager3_context": "",
    "ops_voyager3_provider": "",
    "ops_voyager3_model": "",
    "ops_voyager3_timeout": 300,
    "ops_voyager3_shuffle_control": False,
    "ops_voyager3_resume": True,
    "ops_voyager3_answers_dir": None,
    "ops_voyager3_method": "ai",
    "ops_voyager3_reactome": None,
    "ops_voyager3_corum": None,
    "ops_voyager3_enrichment_fdr": 0.05,
    "ops_etest": False,
    "ops_etest_cells": None,
    "ops_etest_metric": 'both',
    "ops_etest_reference_cells": 2000,
    "ops_etest_null": 1000,
    "ops_etest_holdout": 500,
    "ops_etest_mode": 'guide_null',
    "ops_etest_permutations": 1000,
    "ops_decode_read_threads": 4,
    "ops_power_cells": [10, 25, 50, 100, 200, 500, None],
    "ops_power_seeds": [0, 1, 2],
    "ops_power_retrieval": False,
    "ops_power_gene_list": None,
    "ops_power_reference_rows": None,
    "ops_power_calibration_run": None,
    "ops_power_mode": "empirical",
    "ops_power_grid": None,
    "ops_power_sim_seeds": [0, 1, 2],
    "ops_power_effect_types": ["mean", "variance", "subpopulation"],
    "ops_power_scorers": ["etest", "clustering", "information"],
    "ops_layout": "tiles",
    "cpg_root": None,
    "cpg_wells": None,
    "cpg_sites": None,
    "cpg_phenotype_channels": ["CorrDNA", "CorrPhalloidin", "CorrMito", "CorrER", "CorrWGA"],
    "cpg_sbs_cycles": 12,
    "cpg_sbs_bases": ["G", "T", "A", "C"],
    "cpg_sbs_dapi": "Cycle01_DAPI",
    "cpg_sbs_resample": "none",
    "cpg_missing": "error",
    "cpg_md5": False,
    "cpg_align_source": "periscope_logged",
    "cpg_align_table": None,
    "ops_library_mode": "barcode",
    "ops_library_sequence_col": "sgRNA",
    "ops_library_gene_col": "gene_symbol",
    "ops_prefix_length": 10,
    "ops_sbs_cycles": 12,
    "ops_cycle_mask": [],
    "ops_prefix_collision": "exclude",
    "ops_prefix_metric": "hamming",
    "ops_prefix_max_distance": 1,
    "ops_prefix_crosstalk": "none",
    "ops_prefix_masks": None,
    "ops_quality_min_reads": 2,
    "ops_prefix_quality_method": "spacr",
    "ops_random_barcode_control": True,
    "ops_control_seed": 0,
    "ops_prefix_decoy_k": 4,
    "ops_prefix_min_read_quality": 0.0,
    "ops_prefix_threshold_tuning": "per_well_decoy",
    "ops_prefix_fdr_target_pct": 1.0,
    "ops_prefix_tuning_grid": None,
    "ops_prefix_nearmiss_decoy_k": 0,
    "ops_prefix_fdr_calibration": "never",
    "ops_prefix_minority_min_reads": 3,
    "ops_prefix_bleed_in_recipe": False,
    "ops_prefix_distance_weight": "off",
    "ops_prefix_distance_decay_px": 8.0,
    "ops_prefix_distance_interior_px": 0.0,
    "ops_prefix_distance_min_weight": 0.05,
    "ops_prefix_weighted_quality": True,
    "ops_prefix_weighted_min_share": 0.6,
    "ops_prefix_nuclei_masks": None,
    "ops_prefix_masks_frame": "sbs",
    "ops_keep_multi_guide_cells": False,
    "ops_multi_guide_min_reads": 2,
    "ops_prefix_tuning_min_sites": 0,
    "ops_fdr_sweep_targets": [0.5, 1.0, 2.0, 5.0],
    "ops_fdr_sweep_max_distance": [0, 1],
    "ops_fdr_sweep_min_reads": [1, 2, 3],
    "ops_fdr_sweep_rules": ["maxcount", "purity50", "purity100"],
    "ops_fdr_sweep_quality_quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "ops_fdr_sweep_bootstrap": 2000,
    "ops_fdr_sweep_seed": 0,
    "ops_fdr_sweep_shuffle_seeds": [0, 1, 2],
    "ops_fdr_sweep_inputs": None,
    "ops_grid_search": False,
    "ops_grid_params": None,
    "ops_grid_tiles": None,
    "ops_grid_tile_mode": None,
    "ops_grid_n_tiles": None,
    "ops_grid_seed": None,
    "ops_grid_run_id": None,
    "ops_barcode_layout": None,
    "ops_barcode_layout_file": None,
    "ops_call_sort": None,
    "ops_read_compartment": None,
    "ops_recomb_min_quality": None,
    "ops_insitu_preset": None,
    "ops_cluster_search_inputs": ["whitened", "pca99", "rescaled_whitened", "top50"],
    "ops_cluster_search_methods": ["leiden", "leiden_cpm", "louvain", "infomap", "hdbscan", "brieflow_phate"],
    "ops_cluster_search_knn": [10, 15, 30],
    "ops_cluster_search_resolutions": None,
    "ops_cluster_search_consensus": 5,
    "ops_cluster_search_leaders": 6,
    "ops_cluster_search_maps": ["phate", "umap", "densmap", "pacmap", "trimap", "mde"],
    "ops_cluster_search_references": ["CORUM", "STRING>=0.7", "KEGG"],
    "ops_cluster_search_compartments": None,
    "ops_cluster_search_max_largest": 0.10,
    "ops_cluster_search_f1_keep": 0.97,
    "ops_cluster_search_whiten_epsilon": "auto",
    "ops_cluster_search_max_genes": 20000,
    "ops_cluster_search_budget_minutes": 60,
    "ops_cluster_search_seed": 0,
    "ops_cluster_search_apply": False,
}

#: The Measure setting each OPS phenotype measurement setting stands for
#: (item 934). The OPS phenotype path measures through spacr.measure's own
#: functions; ``spacr.ops_sample._measurement_settings`` builds its Measure
#: settings through this map, and a Measure run with the mapped settings and
#: ``homogeneity_distances=[2, 4, 8]`` writes the OPS columns with the same
#: values.
OPS_TO_MEASURE_KEYS: Dict[str, str] = {
    "ops_ph_texture": "homogeneity",
    "ops_ph_funk_features": "funk_object_features",
    "ops_ph_zernike": "zernike",
    "ops_ph_measure_gpu": "measure_gpu",
    "ops_ph_measure_gpu_check": "measure_gpu_check",
    "ops_ph_channels": "channel_names",
    "ops_ph_profile_features": "profile_features",
    "ops_ph_cytoskeleton_channels": "cytoskeleton_channels",
    "ops_ph_profile_optional_families": "profile_optional_families",
    "ops_ph_granularity_subsample": "profile_granularity_subsample",
    "ops_ph_granularity_prefilter": "profile_granularity_prefilter",
    "ops_ph_profile_outside_rule": "profile_outside_rule",
    "ops_ph_feature_definitions": "feature_definitions",
}

#: The ``ops_ph_profile_features`` list of the final Funk runs (item 1008):
#: the B2 set without granularity, Gabor, the slow colocalisation families
#: and ``spatial`` (the same columns as ``neighbours``), with the fast Otsu
#: colocalisation family and the old-spaCR blocks of
#: :data:`spacr.measure.MEASURE_BLOCK_FAMILIES`. The runs pass the list
#: itself, with ``ops_ph_texture``, ``ops_ph_funk_features`` and
#: ``ops_ph_zernike`` on, so a family that adds no information to the
#: clustering of known pairs and complexes is dropped by deleting its name.
#: No code path reads it; it is the list for the documentation and the tests.
#: A new run leaves ``cytoskeleton`` out: with feature definitions 2 it is an
#: alpha block that marks bright ridges and is not a filament length (item
#: 1252); ``filaments`` finds the lines with a ridge filter (item 1264).
FINAL_RUN_FAMILIES_1008: Tuple[str, ...] = (
    "edge_intensity", "intensity_moments", "radial_distribution",
    "shape_extended", "texture_haralick", "texture_pftas", "texture_lbp",
    "periphery", "outside", "neighbours", "colocalisation_otsu",
    "coloc_block", "legacy_radial", "cytoskeleton",
)

#: The type each setting may hold, for :func:`spacr.settings.check_settings`.
#:
#: ``None`` is admissible for every path-like and every "work it out" default,
#: which is why those carry a tuple including ``type(None)``.
OPS_TYPES: Dict[str, object] = {
    "batch_size": (int, str),
    "mask_eval_batch_size": (int, str),
    "mask_eval_batch_cap": int,
    "mask_batch_seed": int,
    "gpu_vram_budget_gb": (float, int, type(None)),
    "randomize": bool,
    "dst_root": (str, type(None)),
    "genotype_source": (str, type(None)),
    "phenotype_source": (str, type(None)),
    "plate": str,
    "ops_sbs_nucleus_model": str,
    "ops_cellpose_model": str,
    "ops_sbs_cellpose_diameter": (float, int, type(None)),
    "ops_sbs_tile_batch": (int, type(None)),
    "n_workers": int,
    "ops_gpu": bool,
    "ops_library": (str, type(None)),
    "ops_base_channels": str,
    "ops_read_threshold": (float, int),
    "ops_read_mode": (str, type(None)),
    "ops_raster_overlap": int,
    "ops_window_overlap": int,
    "ops_compose_blend": str,
    "ops_tile_origin": str,
    "ops_stitch_read_threads": int,
    "ops_stitch_edge_workers": int,
    "ops_stitch_subpixel": bool,
    "ops_stitch_robust_solve": bool,
    "ops_placement_seed": (str, type(None)),
    "ops_placement_seed_mode": str,
    "ops_placement_seed_export": bool,
    "ops_placement_seed_check_pixels": bool,
    "ops_placement_seed_tolerance": (float, int),
    "ops_ph_placement_seed": (str, type(None)),
    "ops_sites": (str, list, int, type(None)),
    "ops_phases": (str, list, type(None)),
    "ops_require_versions": (dict, type(None)),
    "ops_objects_resume": bool,
    "ops_objects_keep_windows": bool,
    "ops_reuse_unprovenanced_objects": bool,
    "ops_replay_cellpose_weights": (str, type(None)),
    "ops_replay_old_settings": bool,
    "ops_store_raw_masks": bool,
    "ops_objects_windows_dir": (str, type(None)),
    "ops_footprint": (float, int),
    "ops_store_reads": bool,
    "ops_spot_detector": str,
    "ops_cell_rule": str,
    "ops_crosstalk": str,
    "ops_channel_registration": str,
    "ops_cycle_subpixel": str,
    "ops_cycle_interpolation": str,
    "ops_read_edge_margin": str,
    "ops_registration_precision": str,
    "ops_registration_backend": str,
    "ops_field_diagnostics": bool,
    "ops_read_mismatches": int,
    "ops_min_reads": (int, type(None)),
    "ops_min_fraction": (float, int),
    "ops_min_top_share": (float, int),
    "ops_call_rule": str,
    "ops_single_read_quality": (float, int),
    "ops_ph_channels": str,
    "ops_ph_image_format": str,
    "ops_ph_merged_export": bool,
    "ome_zarr_ngff_version": str,
    "ome_zarr_store_registration": bool,
    "ome_zarr_upgrade_link": bool,
    "ops_ph_cell_channel": str,
    "ops_ph_nucleus_model": str,
    "ops_ph_cell_model": str,
    "ops_ph_nucleus_diameter": (float, int, type(None)),
    "ops_ph_cell_diameter": (float, int, type(None)),
    "ops_ph_downsample": int,
    "ops_ph_nucleus_downsample": (int, str),
    "ops_ph_spanning_merge": str,
    "ops_ph_segment_flatfield": bool,
    "ops_ph_tile_batch": (int, type(None)),
    "ops_ph_sites": (str, list, int, type(None)),
    "ops_ph_texture": bool,
    "ops_ph_pathogen_channel": (str, type(None)),
    "ops_ph_pathogen_model": str,
    "ops_ph_pathogen_diameter": (float, int, type(None)),
    "ops_ph_pathogen_min_area": int,
    "ops_ph_organelle_channel": (str, type(None)),
    "ops_ph_organelle_morphology": str,
    "ops_ph_organelle_method": str,
    "ops_ph_organelle_model": str,
    "ops_ph_organelle_diameter": (float, int, type(None)),
    "ops_ph_organelle_min_area": int,
    "ops_feature_screen_old": (str, type(None)),
    "ops_feature_screen_new": (str, type(None)),
    "ops_feature_screen_cells": (str, type(None)),
    "ops_feature_screen_id_columns": (str, type(None)),
    "ops_feature_screen_label": str,
    "ops_feature_screen_guide": str,
    "ops_feature_screen_families": (str, dict, type(None)),
    "ops_feature_screen_permutations": int,
    "ops_feature_screen_perm_unit": str,
    "ops_feature_screen_seed": int,
    "ops_feature_screen_ridge": (float, int),
    "ops_feature_screen_greedy_threshold": (float, int),
    "ops_feature_screen_mlp": bool,
    "ops_feature_screen_device": str,
    "ops_feature_screen_dst": (str, type(None)),
    "ops_merge_threshold": (float, int),
    "ops_merge_strategy": str,
    "ops_merge_stitch_source": str,
    "ops_merge_stage_positions": (str, type(None)),
    "ops_merge_min_votes": int,
    "ops_merge_min_match_fraction": (float, int),
    "ops_merge_fallback_share": (float, int),
    "ops_design": (str, type(None)),
    "ops_control_prefix": str,
    "ops_bootstrap": int,
    "ops_pvalue_null": str,
    "ops_test_features": (str, type(None)),
    "ops_mitotic_dna_z": (float, int),
    "ops_mitotic_rule": str,
    "ops_mitotic_term_z": (dict, str, type(None)),
    "ops_genotype_table": (str, type(None)),
    "ops_pool_wells": (str, type(None)),
    "ops_pool_interphase": bool,
    "ops_feature_qc": bool,
    "ops_feature_qc_relative_mad": bool,
    "ops_ownership": str,
    "ops_align_model": str,
    "ops_align_tile_min_nuclei": int,
    "ops_align_match_radius": (float, int),
    "ops_align_trim_passes": int,
    "ops_flatfield": str,
    "ops_flatfield_maps": (str, type(None)),
    "ops_flatfield_build": str,
    "ops_flatfield_fields_per_well": (int, str),
    "ops_flatfield_final_map": str,
    "ops_flatfield_skip_wells": (list, str, type(None)),
    "ops_flatfield_fields": int,
    "ops_flatfield_channel_fit": (dict, str, type(None)),
    "ops_flatfield_nuclear_stains": (list, str, type(None)),
    "ops_flatfield_object_fields": (str, int),
    "ops_flatfield_field_list": (str, type(None)),
    "ops_flatfield_nuclear_channel": (str, type(None)),
    "ops_flatfield_nuclei": (str, dict, type(None)),
    "ops_flatfield_dark": (int, float, dict, type(None)),
    "ops_flatfield_nuclear_maps": (str, type(None)),
    "ops_flatfield_block_px": int,
    "ops_flatfield_fit": str,
    "ops_flatfield_sigma_px": float,
    "ops_flatfield_ridge": (float, type(None)),
    "ops_flatfield_floor": float,
    "ops_flatfield_centre_cells": int,
    "ops_flatfield_lookup": (str, type(None)),
    "ops_flatfield_map_grid": (str, type(None)),
    "ops_flatfield_centre_offset": float,
    "ops_flatfield_field_px": (int, type(None)),
    "ops_flatfield_min_objects": int,
    "ops_flatfield_holdout_fields": (str, list, dict, type(None)),
    "ops_flatfield_holdout_n": int,
    "ops_flatfield_seed": int,
    "ops_flatfield_holdout_images": (str, dict, type(None)),
    "ops_flatfield_holdout_masks": (str, dict, type(None)),
    "ops_flatfield_compare_maps": (dict, type(None)),
    "ops_flatfield_radial_edges": list,
    "ops_flatfield_bootstrap": int,
    "ops_flatfield_bootstrap_seed": int,
    "ops_flatfield_min_bin_cells": int,
    "ops_ph_funk_features": bool,
    "ops_ph_zernike": bool,
    "ops_ph_profile_features": (str, list, type(None)),
    "ops_ph_cytoskeleton_channels": (str, list, type(None)),
    "ops_ph_profile_optional_families": (bool, str, list, type(None)),
    "ops_ph_granularity_subsample": (float, int),
    "ops_ph_granularity_prefilter": str,
    "ops_ph_profile_outside_rule": str,
    "ops_ph_feature_definitions": int,
    "pixel_size_um": (float, int, type(None)),
    "foci_tophat_radius_um": (float, int),
    "foci_sigma_um": (float, int),
    "foci_tophat_radius_px": (int, type(None)),
    "foci_sigma_px": (float, int, type(None)),
    "foci_threshold": (float, int),
    "ops_ph_nucleus_fragment_merge": str,
    "ops_ph_nucleus_fragment_max_gap_px": (float, int),
    "ops_ph_nucleus_fragment_min_solidity": (float, int),
    "ops_ph_nucleus_fragment_max_dip": (float, int, type(None)),
    "ops_ph_nucleus_fragment_min_contact_px": (float, int),
    "ops_ph_nucleus_fragment_max_valley_dip": (float, int, type(None)),
    "ops_ph_nucleus_fragment_max_area_rel": (float, int, type(None)),
    "ops_ph_cellless_nuclei": str,
    "ops_ph_cellless_nucleus_max_distance_px": (float, int),
    "ops_ph_cellless_grow_min_nucleus_px": (float, int),
    "ops_ph_extra_nuclei": str,
    "ops_ph_merge_small_nuclei_px": (float, int),
    "ops_ph_shared_cell_split": str,
    "ops_ph_shared_cell_split_min_nucleus_px": (float, int),
    "ops_drop_failed_fields": bool,
    "ops_failed_field_links": str,
    "ops_drop_nonfinite_rows": bool,
    "ops_profile_normalisation": str,
    "ops_tvn_engine": str,
    "ops_tvn_mode": str,
    "ops_tvn_pca_sample": int,
    "ops_tvn_seed": int,
    "ops_tvn_components": (float, int, type(None)),
    "ops_tvn_whiten_epsilon": (float, int),
    "ops_well_statistics": str,
    "ops_cluster_benchmark": bool,
    "ops_benchmark_corum": (str, type(None)),
    "ops_benchmark_kegg": (str, type(None)),
    "ops_benchmark_string": (str, type(None)),
    "ops_reference_clusters": (str, type(None)),
    "ops_cluster_resolutions": str,
    "ops_cluster_seed": int,
    "ops_consensus_runs": int,
    "ops_mitotic_model": (str, type(None)),
    "ops_merged_root": (str, type(None)),
    "ops_seal_store": bool,
    "ops_merged_flatfield": bool,
    "ops_merged_dtype": str,
    "ops_merged_save_sbs": bool,
    "ops_crop_per_guide": (int, type(None)),
    "ops_crop_size": (int, type(None)),
    "ops_crop_image_format": str,
    "ops_crop_channels": (str, type(None)),
    "ops_crop_flatfield": bool,
    "ops_crop_seed": int,
    "ops_crop_all_nt": bool,
    "ops_crop_control_fraction": (float, int),
    "ops_crop_masks": bool,
    "embedder": str,
    "embedder_variant": str,
    "embedder_weights": str,
    "embedder_weights_sha256": str,
    "embedder_channels": (str, list),
    "embedder_stains": (str, list),
    "embedder_precision": str,
    "embedder_batch_size": int,
    "embedder_device": str,
    "embedder_evaluate": bool,
    "ops_max_files_per_folder": int,
    "ops_ph_secondary_channels": (str, type(None)),
    "ops_ph_secondary_window": int,
    "ops_ph_secondary_min_ncc": float,
    "ops_ph_register_files": str,
    "ops_ph_register_target": str,
    "ops_ph_register_sources": (dict, str, type(None)),
    "ops_ph_register_never": (list, str),
    "ops_ph_register_riders": (dict, str, type(None)),
    "ops_ph_reimage_measure": (list, str, type(None)),
    "ops_ph_register_bandpass_sigmas": (list, str),
    "ops_ph_register_min_ncc_bandpass": float,
    "ops_ph_register_estimators": (list, str),
    "ops_ph_register_edge_sigmas": (list, str),
    "ops_ph_register_min_ncc_edge": float,
    "ops_ph_register_max_spread_edge": float,
    "ops_ph_register_fallback": str,
    "ops_ph_register_neighbours": int,
    "ops_ph_register_weak_ncc": float,
    "ops_ph_register_min_accepted": float,
    "ops_ph_register_max_residual": float,
    "ops_ph_register_linear": str,
    "ops_ph_secondary_warp": str,
    "ops_ph_secondary_warp_order": int,
    "ops_ph_min_channel_coverage": (float, int, type(None)),
    "ops_ph_shifted_pixels": str,
    "ops_ph_measure_gpu": bool,
    "ops_cross_field_ownership": bool,
    "ops_cross_field_metric": str,
    "ops_cross_field_min_overlap": (float, int),
    "ops_cross_field_policy": str,
    "ops_cross_field_rule": str,
    "ops_cross_field_owner_centroid": str,
    "ops_label_prefetch": int,
    "ops_rescue_max_clipped": (float, int, type(None)),
    "ops_rescue_bias_threshold": (float, int),
    "ops_profile_include_biased_rescues": bool,
    "ops_owner_link_inherit": str,
    "ops_cross_field_radius_px": (float, int),
    "ops_cross_field_whole_margin_px": int,
    "ops_reference_counts": (str, type(None)),
    "ops_reference_counts_level": str,
    "ops_reference_shuffles": int,
    "ops_reference_seed": int,
    "ops_retry_missing": bool,
    "ops_max_failed_field_share": (int, float),
    "ops_raw_exclusions_file": (str, type(None)),
    "ops_crop_flat_mean_one": bool,
    "ops_decode_preset": str,
    "ops_registration_refine_px": int,
    "ops_spot_min_peak": (float, int),
    "ops_spot_overrule_share": (float, int),
    "ops_decode_library_calibration": bool,
    "ops_calibration_passes": int,
    "ops_calibration_min_labels": int,
    "ops_decode_runner_up": bool,
    "ops_runner_up_margin": (float, int),
    "ops_decode_impute_missing_cycles": bool,
    "ops_assign_by_cell_territory": bool,
    "ops_tie": (float, int),
    "ops_decode_quality_weighted": bool,
    "ops_vote_weight_floor": (float, int),
    "ops_read_distance_weight": str,
    "ops_read_distance_decay_px": (float, int),
    "ops_read_distance_interior_px": (float, int),
    "ops_read_distance_min_weight": (float, int),
    "ops_read_neighbour_discount": (float, int),
    "ops_read_neighbour_reach": (float, int, type(None)),
    "ops_sbs_cell_method": str,
    "ops_sbs_cell_model": str,
    "ops_sbs_cell_threshold": (float, int, type(None)),
    "ops_read_assignment": str,
    "ops_nucleus_first_bleed_curve": str,
    "ops_nucleus_first_max_bleed": (float, int),
    "ops_nucleus_first_min_reads": (float, int),
    "ops_ring_owner": bool,
    "ops_ring_margin_px": (float, int),
    "ops_ring_min_px": (float, int),
    "ops_ring_max_px": (float, int),
    "ops_ring_max_reads": int,
    "ops_ring_require_cell_label": bool,
    "ops_ring_core_empty": bool,
    "ops_ring_bleed_gate": bool,
    "ops_genotype_auto": bool,
    "ops_err_decoy": bool,
    "ops_err_split": bool,
    "ops_err_silver": bool,
    "ops_auto_reps": int,
    "ops_auto_seed": int,
    "ops_auto_min_silver": int,
    "ops_decode_pixel_fallback": bool,
    "ops_pixel_read_gate": bool,
    "ops_pixel_percentile": (float, int),
    "ops_pixel_radius": (float, int),
    "ops_pixel_ownership": str,
    "ops_pixel_footprint": (float, int, type(None)),
    "ops_pixel_min_pixels": int,
    "ops_pixel_min_fraction": (float, int),
    "ops_pixel_quality": (float, int),
    "ops_decoy_library_k": int,
    "ops_decoy_seed": int,
    "ops_guide_scaffolds": (list, str, type(None)),
    "ops_guide_upstream": str,
    "ops_decoy_max_run": int,
    "ops_decoy_multiplicity": str,
    "ops_decoys_declared_off": bool,
    "ops_fdr_scale": (str, float, int),
    "ops_decode_threshold_mode": str,
    "ops_decode_fdr_max": (float, int),
    "ops_decode_fdr_per_source": bool,
    "ops_decode_auto_grid": (dict, str, type(None)),
    "ops_decode_auto_ci": bool,
    "ops_decode_auto_tune_fraction": (float, int),
    "ops_decode_auto_seed": int,
    "ops_decode_auto_spot_grid": (list, str, type(None)),
    "ops_decode_auto_objective": str,
    "ops_decode_auto_f_beta": (float, int),
    "ops_decode_auto_unreachable": str,
    "ops_decode_target_fdr": (float, int, type(None)),
    "ops_decode_dataset_rule": str,
    "ops_brieflow_yield": (float, int, type(None)),
    "ops_brieflow_split_read": (float, int, type(None)),
    "ops_decode_target_fdr_reference": (str, type(None)),
    "ops_brieflow_fair_fdr": (float, int, type(None)),
    "ops_decode_split_guard": (float, int),
    "ops_decode_dataset_weights": (dict, str, type(None)),
    "ops_decode_fdr_calibration": str,
    "ops_never_barcode_k": int,
    "ops_never_barcode_seed": int,
    "ops_never_barcode_sets": str,
    "ops_never_error_model": str,
    "ops_decode_skip_unplaced_sites": bool,
    "ops_store_field_cache": bool,
    "ops_sbs_store_pixels": (str, bool),
    "ops_decode_revote": bool,
    "ops_store_values_raw": bool,
    "ops_read_cache_floor": (float, int),
    "ops_decode_qc": bool,
    "ops_decode_qc_model": str,
    "ops_decode_qc_features": (str, type(None)),
    "ops_decode_qc_seed": int,
    "ops_decode_qc_max_calls": int,
    "ops_decode_qc_bleed_panel": bool,
    "ops_decode_qc_depth_curve": bool,
    "ops_genotype_confidence": bool,
    "ops_confidence_model": str,
    "ops_confidence_calibration": str,
    "ops_confidence_bins": int,
    "ops_confidence_seed": int,
    "ops_confidence_min": (float, int, type(None)),
    "ops_compare_tables": (str, dict, type(None)),
    "ops_compare_match_px": (float, int),
    "ops_compare_fields": (str, list, type(None)),
    "ops_compare_match": str,
    "ops_compare_reference_masks": (str, type(None)),
    "ops_compare_spacr_masks": (str, type(None)),
    "ops_compare_reference_objects": list,
    "ops_compare_iou": (float, int),
    "ops_compare_reference_calls": (str, type(None)),
    "ops_compare_call_columns": (dict, str, type(None)),
    "ops_compare_spacr_calls": (str, type(None)),
    "ops_compare_edge_policy": str,
    "ops_compare_mask_scale": (int, type(None)),
    "ops_compare_control_seed": int,
    "ops_aggregate_level": str,
    "ops_nt_rows": (str, type(None)),
    "ops_profile_weighting": (str, type(None)),
    "ops_guide_efficacy": (str, type(None)),
    "ops_guide_efficacy_iters": int,
    "ops_guide_efficacy_emax": (float, int),
    "ops_profile_cell_cycle": (str, type(None)),
    "ops_profile_g1_sg2_split_log2": (float, int),
    "ops_profile_cell_cycle_method": str,
    "cell_cycle_s_g2_gate": str,
    "ops_mitotic_source": str,
    "ops_cell_cycle": (str, type(None)),
    "ops_cell_cycle_model_family": str,
    "ops_cell_cycle_tabular": str,
    "ops_cell_cycle_base_model": str,
    "ops_cell_cycle_finetune": str,
    "ops_cell_cycle_dna_channel": (str, type(None)),
    "ops_cell_cycle_mt_channel": (str, type(None)),
    "ops_cell_cycle_arrest_genes": (str, list, type(None)),
    "ops_cell_cycle_labels": str,
    "ops_cell_cycle_label_queue": int,
    "ops_cell_cycle_label_channels": (list, type(None)),
    "ops_cell_cycle_seed": int,
    "ops_tvn_fit_cells": str,
    "ops_penetrance": (str, bool),
    "ops_penetrance_folds": int,
    "ops_penetrance_nt_pool": int,
    "ops_penetrance_lambda": (float, int),
    "ops_escaper_dbic": (float, int),
    "ops_escaper_min_sep": (float, int),
    "ops_phase_tests": bool,
    "ops_phase_null": str,
    "ops_neighbour_effects": bool,
    "ops_neighbour_receivers": str,
    "ops_neighbour_null_reps": int,
    "ops_neighbour_radius_px": int,
    "ops_neighbour_grid_px": int,
    "ops_neighbour_active": (str, list, type(None)),
    "ops_profile_shrinkage": (str, type(None)),
    "ops_profile_shrinkage_prior_df": (float, int),
    "ops_profile_generic_axes": (str, list, type(None)),
    "ops_profile_essential_axis_min_rho": (float, int),
    "ops_profile_similarity": (str, type(None)),
    "ops_guide_null_size": int,
    "ops_profile_responder_alpha": (float, int),
    "ops_profile_space": (str, type(None)),
    "ops_fusion_blocks": (str, list, type(None)),
    "ops_profile_cells": (str, dict, type(None)),
    "ops_profile_wells": (list, str, type(None)),
    "ops_profile_run": str,
    "ops_profile_recipe": (dict, str, type(None)),
    "ops_profile_impute": str,
    "ops_profile_outlier_filter": str,
    "ops_profile_pca_sample": str,
    "ops_profile_pca_variance": (float, int),
    "ops_profile_pca_components": (type(None), int, float, str, list),
    "ops_profile_feature_weights": (dict, str, type(None)),
    "ops_profile_left_out_features": (list, str, type(None)),
    "ops_profile_feature_selection": bool,
    "ops_profile_feature_selection_min_agreement": (float, int),
    "ops_profile_feature_selection_max_correlation": (float, int),
    "ops_profile_nt_grouping": str,
    "ops_profile_aggregation": str,
    "ops_profile_guide_tvn": bool,
    "ops_profile_guide_tvn_whiten_epsilon": (str, float, int),
    "ops_profile_guide_tvn_tuning": str,
    "ops_profile_min_cells": int,
    "ops_profile_nuisance": (list, str, type(None)),
    "ops_profile_nuisance_fit": str,
    "ops_profile_phase_filter": (str, type(None)),
    "ops_profile_out_of_core": bool,
    "ops_profile_scratch_dir": (str, type(None)),
    "ops_profile_clean_memory_gb": (float, int, type(None)),
    "ops_profile_clean_scope": str,
    "ops_profile_active_filter": (dict, type(None)),
    "ops_profile_cell_state": (str, list, type(None)),
    "ops_profile_gene_universe": (str, list, type(None)),
    "ops_mitotic_index_test": bool,
    "ops_mitotic_index_min_cells": int,
    "ops_mitotic_index_reference": (str, type(None)),
    "ops_reference_dir": (str, list, type(None)),
    "ops_scoring_inputs": (dict, type(None)),
    "ops_scoring_genes": (str, list, type(None)),
    "ops_scoring_null_size": int,
    "ops_scoring_min_complex": int,
    "ops_scoring_references": list,
    "ops_scoring_cluster_jitter": float,
    "ops_scoring_cluster_seeds": list,
    "ops_scoring_figures": bool,
    "ops_scoring_metrics": (list, type(None)),
    "ops_scoring_corum_file": (str, type(None)),
    "ops_scoring_string_file": (str, type(None)),
    "ops_scoring_string_thresholds": list,
    "ops_scoring_corum_coverage": (float, int),
    "ops_scoring_pca_variance": (float, int, type(None)),
    "ops_scoring_benchmark_genes": (str, list),
    "ops_scoring_benchmark_seed": int,
    "ops_hits_feature_p": (float, int),
    "ops_hits_fdr": list,
    "ops_hits_expression_table": (str, type(None)),
    "ops_hits_cell_line": (str, type(None)),
    "ops_hits_compartments": (str, dict),
    "ops_hits_min_cells": int,
    "ops_hits_reference_list": (str, list, type(None)),
    "ops_eval_references": (list, str),
    "ops_eval_split": str,
    "ops_eval_null_size": int,
    "ops_eval_heldout_folds": int,
    "ops_eval_decoys": int,
    "ops_eval_time_split": bool,
    "ops_eval_covariates": (str, type(None)),
    "ops_deterministic_blas": bool,
    "ops_blas_threads": int,
    "ops_ph_acquisitions": (dict, str, type(None)),
    "ops_ph_use_acquisition": (str, type(None)),
    "ops_ph_pipeline": bool,
    "ops_ph_measure_workers": (int, type(None)),
    "ops_ph_stage_dir": (str, type(None)),
    "ops_ph_stage_ahead": int,
    "ops_ph_stage_threads": int,
    "ops_ph_segment_overlap": bool,
    "gpu_fields_in_flight": (int, str),
    "ops_ph_measure_gpu_check": bool,
    "ops_archive_root": (str, type(None)),
    "ops_archive_verify": str,
    "ops_archive_delete_local": bool,
    "ops_gpu_admission": bool,
    "ops_gpu_idle_checks": int,
    "ops_gpu_min_process_mib": (int, float),
    "ops_gpu_vram_cap_gb": (int, float, type(None)),
    "ops_gpu_ignore_process_patterns": (str, type(None)),
    "ops_tables_integer_keys": bool,
    "ops_tables_layout": str,
    "ops_store_row_copy": bool,
    "ops_stress_report": bool,
    "ops_modules_runs": int,
    "ops_modules_precomputed_embedding": bool,
    "ops_modules_profiles": (str, type(None)),
    "ops_modules_driver_profiles": (str, list, type(None)),
    "ops_eval_mitocarta": (str, type(None)),
    "ops_eval_external_modules": (str, type(None)),
    "ops_eval_arms": (str, list, type(None)),
    "ops_report_read_stage": bool,
    "ops_report_overlap_zones": bool,
    "ops_report_edge_bin_px": (int, float),
    "ops_report_external_cells": (str, type(None)),
    "ops_report_external_max_px": (float, int),
    "ops_cluster_rows": (str, type(None)),
    "ops_cluster_graph": (list, str),
    "ops_cluster_knn": int,
    "ops_cluster_sweep_resolutions": (dict, type(None)),
    "ops_cluster_seeds": (list, str),
    "ops_cluster_target_clusters": int,
    "ops_cluster_shuffles": int,
    "ops_cluster_gene_list": (str, type(None)),
    "ops_cluster_published": (list, str, type(None)),
    "ops_cluster_published_controls": bool,
    "ops_cluster_sweep_controls_background": bool,
    "ops_consensus_bootstraps": int,
    "ops_consensus_seed": int,
    "ops_consensus_draw_seed": int,
    "ops_consensus_knn": int,
    "ops_consensus_k": (int, type(None)),
    "ops_consensus_k_ratio": (list, tuple),
    "ops_consensus_method": str,
    "ops_consensus_min_cooc": (float, int),
    "ops_consensus_force_genes": bool,
    "ops_consensus_min_stability": (float, int),
    "ops_consensus_resolution": (float, int, str, type(None)),
    "ops_consensus_match_count": bool,
    "ops_consensus_guides": (str, type(None)),
    "ops_consensus_space": str,
    "ops_consensus_mode": str,
    "ops_consensus_pairs_search": str,
    "ops_consensus_cells": (str, list, type(None)),
    "ops_consensus_view_columns": int,
    "ops_bench_replicates": int,
    "ops_bench_replicate_seed": int,
    "ops_bench_cluster_seed": int,
    "ops_bench_gate_copies": int,
    "ops_bench_gate_noise": (float, int),
    "ops_bench_gate_alpha": (float, int),
    "ops_bench_gate_limit": (float, int),
    "ops_bench_margin_quantile": (float, int),
    "ops_bench_gate_record": (str, type(None)),
    "ops_bench_gate_arm": str,
    "ops_bench_half": (int, type(None)),
    "ops_bench_null_permutations": int,
    "ops_maxproj_rows": (str, type(None)),
    "ops_maxproj_guides": (str, type(None)),
    "ops_maxproj_views": (str, type(None)),
    "ops_maxproj_pca_variance": (float, int),
    "ops_maxproj_similarity": str,
    "ops_maxproj_bins": int,
    "ops_maxproj_calibration_permutations": int,
    "ops_maxproj_null_permutations": int,
    "ops_maxproj_seed": int,
    "ops_maxproj_graph": str,
    "ops_maxproj_knn": int,
    "ops_maxproj_edge_p": (float, int),
    "ops_maxproj_resolutions": (list, type(None)),
    "ops_maxproj_leiden_seeds": list,
    "ops_maxproj_k": (int, type(None)),
    "ops_maxproj_consensus": bool,
    "ops_maxproj_save_views": bool,
    "ops_voyager3_clusters": (str, type(None)),
    "ops_voyager3_cluster_column": str,
    "ops_voyager3_cluster_ids": (str, list, type(None)),
    "ops_voyager3_organism": (str, int),
    "ops_voyager3_context": str,
    "ops_voyager3_provider": str,
    "ops_voyager3_model": str,
    "ops_voyager3_timeout": (int, float),
    "ops_voyager3_shuffle_control": bool,
    "ops_voyager3_resume": bool,
    "ops_voyager3_answers_dir": (str, type(None)),
    "ops_voyager3_method": str,
    "ops_voyager3_reactome": (str, type(None)),
    "ops_voyager3_corum": (str, type(None)),
    "ops_voyager3_enrichment_fdr": (float, int),
    "ops_etest": bool,
    "ops_etest_cells": (str, type(None)),
    "ops_etest_metric": str,
    "ops_etest_reference_cells": int,
    "ops_etest_null": int,
    "ops_etest_holdout": int,
    "ops_etest_mode": str,
    "ops_etest_permutations": int,
    "ops_decode_read_threads": int,
    "ops_power_cells": (list, str),
    "ops_power_seeds": (list, str),
    "ops_power_retrieval": bool,
    "ops_power_gene_list": (str, type(None)),
    "ops_power_reference_rows": (str, type(None)),
    "ops_power_calibration_run": (str, type(None)),
    "ops_power_mode": str,
    "ops_power_grid": (dict, list, str, type(None)),
    "ops_power_sim_seeds": (list, str),
    "ops_power_effect_types": (list, str),
    "ops_power_scorers": (list, str),
    "ops_layout": str,
    "cpg_root": (str, type(None)),
    "cpg_wells": (list, str, type(None)),
    "cpg_sites": (list, str, int, type(None)),
    "cpg_phenotype_channels": (list, str),
    "cpg_sbs_cycles": int,
    "cpg_sbs_bases": (list, str),
    "cpg_sbs_dapi": (str, type(None)),
    "cpg_sbs_resample": str,
    "cpg_align_source": str,
    "cpg_align_table": (str, type(None)),
    "cpg_missing": str,
    "cpg_md5": bool,
    "ops_library_mode": str,
    "ops_library_sequence_col": str,
    "ops_library_gene_col": str,
    "ops_prefix_length": int,
    "ops_sbs_cycles": int,
    "ops_cycle_mask": (list, str),
    "ops_prefix_collision": str,
    "ops_prefix_metric": str,
    "ops_prefix_max_distance": int,
    "ops_prefix_crosstalk": str,
    "ops_prefix_masks": (str, type(None)),
    "ops_quality_min_reads": int,
    "ops_prefix_quality_method": str,
    "ops_random_barcode_control": bool,
    "ops_control_seed": int,
    "ops_prefix_decoy_k": int,
    "ops_prefix_min_read_quality": (float, int),
    "ops_prefix_threshold_tuning": str,
    "ops_prefix_fdr_target_pct": (float, int),
    "ops_prefix_tuning_grid": (dict, str, type(None)),
    "ops_prefix_nearmiss_decoy_k": int,
    "ops_prefix_fdr_calibration": str,
    "ops_prefix_minority_min_reads": int,
    "ops_prefix_bleed_in_recipe": bool,
    "ops_prefix_distance_weight": str,
    "ops_prefix_distance_decay_px": (float, int),
    "ops_prefix_distance_interior_px": (float, int),
    "ops_prefix_distance_min_weight": (float, int),
    "ops_prefix_weighted_quality": bool,
    "ops_prefix_weighted_min_share": (float, int),
    "ops_prefix_nuclei_masks": (str, type(None)),
    "ops_prefix_masks_frame": str,
    "ops_keep_multi_guide_cells": bool,
    "ops_multi_guide_min_reads": int,
    "ops_prefix_tuning_min_sites": int,
    "ops_fdr_sweep_targets": (list, str),
    "ops_fdr_sweep_max_distance": (list, str),
    "ops_fdr_sweep_min_reads": (list, str),
    "ops_fdr_sweep_rules": (list, str),
    "ops_fdr_sweep_quality_quantiles": (list, str),
    "ops_fdr_sweep_bootstrap": int,
    "ops_fdr_sweep_seed": int,
    "ops_fdr_sweep_shuffle_seeds": (list, str),
    "ops_fdr_sweep_inputs": (dict, str, type(None)),
    "ops_grid_search": bool,
    "ops_grid_params": (dict, str, type(None)),
    "ops_grid_tiles": (list, str, type(None)),
    "ops_grid_tile_mode": (str, type(None)),
    "ops_grid_n_tiles": (int, type(None)),
    "ops_grid_seed": (int, type(None)),
    "ops_grid_run_id": (str, type(None)),
    "ops_barcode_layout": (str, type(None)),
    "ops_barcode_layout_file": (str, type(None)),
    "ops_call_sort": (str, type(None)),
    "ops_read_compartment": (str, type(None)),
    "ops_recomb_min_quality": (float, int, type(None)),
    "ops_insitu_preset": (str, type(None)),
    "ops_cluster_search_inputs": (list, tuple),
    "ops_cluster_search_methods": (list, tuple),
    "ops_cluster_search_knn": (list, tuple),
    "ops_cluster_search_resolutions": (dict, type(None)),
    "ops_cluster_search_consensus": int,
    "ops_cluster_search_leaders": int,
    "ops_cluster_search_maps": (list, tuple),
    "ops_cluster_search_references": (list, tuple),
    "ops_cluster_search_compartments": (str, type(None)),
    "ops_cluster_search_max_largest": (float, int),
    "ops_cluster_search_f1_keep": (float, int),
    "ops_cluster_search_whiten_epsilon": (str, float, int),
    "ops_cluster_search_max_genes": int,
    "ops_cluster_search_budget_minutes": (float, int),
    "ops_cluster_search_seed": int,
    "ops_cluster_search_apply": bool,
}

#: Which panel section each setting appears under.
#:
#: A SETTING BELONGS TO EXACTLY ONE CATEGORY. Listing one twice is not a
#: display preference: Tk renders each copy separately and Qt drops all but
#: the first, so the second copy is either a duplicate control or an
#: invisible one depending on which toolkit is drawing.
#:
#: ITEM 969 (2026-11-17) SPLIT THE FOUR LARGE GROUPS. OPS decoding held 110
#: settings and OPS phenotype 277, so a reader scrolled past a hundred rows
#: to find one. Every category below holds at most twenty; the OPS headings
#: they sit under (``_APP_CATEGORY_PARENTS['ops']`` in
#: :mod:`spacr.qt.screens.settings_model`) follow Brieflow's stages --
#: preprocess and sbs (input, alignment, decoding), phenotype, merge,
#: aggregate and cluster -- with the scoring of profiles and clusters against
#: references as OPS evaluation.
#:
#: `plate` is shared with the rest of spaCR and is filed under the shared
#: Plate Layout & Controls, so it is NOT repeated here; that category nests
#: under OPS input on this panel and gains the guide design, the control
#: prefix and the genotype table, the OPS settings that say which guides and
#: genes are controls.
#:
#: The `ops_power_*` settings of the e-test power curve are OPS settings and
#: the etest phase still reads them, but the panel shows them in the Power
#: module's OPS power curve section; ``_APP_HIDDEN_KEYS['ops']`` in
#: :mod:`spacr.qt.screens.settings_model` hides them here.
#: The per-cell embedding settings OPS and Measure share (alpha, item 1204),
#: with their OPS defaults: :func:`spacr.embedder.run_embedding_step` reads
#: them, and ``embedder`` 'none' means no embedding step. Measure takes the
#: same defaults; ``embedder_evaluate`` is OPS only.
EMBEDDER_DEFAULTS: Dict[str, object] = {
    key: OPS_DEFAULTS[key] for key in (
        "embedder", "embedder_variant", "embedder_weights", "embedder_weights_sha256",
        "embedder_channels", "embedder_stains", "embedder_precision",
        "embedder_batch_size", "embedder_device")}

#: The settings of the ``foci`` profiling family that OPS and Measure share
#: (item 1252), with their defaults: :func:`spacr.measure._foci_options`. The
#: sizes are lengths in micrometres, turned into pixels with ``pixel_size_um``;
#: a size given in pixels wins. The default lengths are 5 and 1.5 pixels of
#: 0.2125 um.
FOCI_DEFAULTS: Dict[str, object] = {
    key: OPS_DEFAULTS[key] for key in (
        "foci_tophat_radius_um", "foci_sigma_um", "foci_tophat_radius_px",
        "foci_sigma_px", "foci_threshold")}

OPS_CATEGORIES: Dict[str, List[str]] = {
    "GPU Memory α": ["mask_eval_batch_cap", "mask_batch_seed", "gpu_vram_budget_gb",
                     "ops_gpu_vram_cap_gb"],
    "OPS input": [
        "dst_root", "genotype_source", "phenotype_source", "ops_library",
        "ops_layout", "ops_phases", "ops_require_versions",
        "ops_replay_old_settings",
        "ops_retry_missing", "ops_max_failed_field_share",
        "ops_raw_exclusions_file",
        "ops_feature_screen_old", "ops_feature_screen_new", "ops_feature_screen_cells",
    ],
    "Plate Layout & Controls": [
        "ops_design", "ops_control_prefix", "ops_genotype_table",
    ],
    "Cell Painting Gallery input": [
        "cpg_root", "cpg_wells", "cpg_sites", "cpg_phenotype_channels",
        "cpg_sbs_cycles", "cpg_sbs_bases", "cpg_sbs_dapi", "cpg_sbs_resample",
        "cpg_missing", "cpg_md5", "cpg_align_source", "cpg_align_table",
    ],
    "OPS performance": [
        "ops_gpu", "n_workers", "ops_deterministic_blas", "ops_blas_threads",
        "ops_ph_pipeline", "ops_ph_measure_workers", "ops_ph_measure_gpu",
        "ops_ph_measure_gpu_check", "ops_ph_stage_dir", "ops_ph_stage_ahead",
        "ops_ph_stage_threads", "ops_ph_segment_overlap", "gpu_fields_in_flight",
        "ops_gpu_admission",
        "ops_gpu_idle_checks",
        "ops_gpu_min_process_mib",
        "ops_gpu_ignore_process_patterns", "ops_stress_report",
        "ops_feature_screen_device", "ops_ph_granularity_subsample",
    ],
    "Archive": [
        "ops_archive_root", "ops_archive_verify", "ops_archive_delete_local",
    ],
    "Stitching": [
        "ops_raster_overlap", "ops_compose_blend", "ops_tile_origin",
        "ops_stitch_read_threads", "ops_stitch_edge_workers",
        "ops_stitch_subpixel", "ops_stitch_robust_solve", "ops_sites",
    ],
    "Placement seeds": [
        "ops_placement_seed", "ops_placement_seed_mode",
        "ops_placement_seed_export", "ops_placement_seed_check_pixels",
        "ops_placement_seed_tolerance", "ops_ph_placement_seed",
    ],
    "Nuclei segmentation": [
        "ops_sbs_nucleus_model", "ops_cellpose_model",
        "ops_sbs_cellpose_diameter", "ops_sbs_tile_batch",
        "ops_window_overlap", "ops_objects_resume", "ops_objects_keep_windows",
        "ops_objects_windows_dir", "ops_reuse_unprovenanced_objects",
        "ops_replay_cellpose_weights",
    ],
    "Spot detection & registration": [
        "ops_base_channels", "ops_read_threshold", "ops_decode_read_threads", "ops_spot_detector",
        "ops_spot_min_peak", "ops_spot_overrule_share",
        "ops_channel_registration", "ops_cycle_subpixel", "ops_cycle_interpolation",
        "ops_read_edge_margin",
        "ops_registration_precision",
        "ops_registration_backend", "ops_registration_refine_px",
        "ops_field_diagnostics", "ops_decode_skip_unplaced_sites",
        "ops_store_field_cache", "ops_store_values_raw", "ops_read_cache_floor",
        "ops_sbs_store_pixels",
        "ops_decode_revote",
    ],
    "Base calling": [
        "ops_decode_preset", "ops_read_mode", "ops_crosstalk",
        "ops_decode_library_calibration", "ops_calibration_passes",
        "ops_calibration_min_labels", "ops_store_reads",
        "ops_insitu_preset", "ops_barcode_layout", "ops_barcode_layout_file",
        "ops_call_sort", "ops_read_compartment", "ops_recomb_min_quality",
        "ops_decode_impute_missing_cycles",
    ],
    "Read assignment": [
        "ops_footprint", "ops_cell_rule", "ops_read_mismatches",
        "ops_min_reads", "ops_min_fraction", "ops_min_top_share", "ops_call_rule",
        "ops_single_read_quality",
        "ops_decode_runner_up", "ops_runner_up_margin",
        "ops_assign_by_cell_territory",
        "ops_tie", "ops_decode_quality_weighted", "ops_vote_weight_floor",
        "ops_read_distance_weight", "ops_read_distance_decay_px",
        "ops_read_distance_interior_px", "ops_read_distance_min_weight",
        "ops_read_neighbour_discount", "ops_read_neighbour_reach",
    ],
    "SBS cells α": [
        "ops_sbs_cell_method", "ops_sbs_cell_model", "ops_sbs_cell_threshold",
        "ops_read_assignment", "ops_nucleus_first_bleed_curve",
        "ops_nucleus_first_max_bleed", "ops_nucleus_first_min_reads",
    ],
    "Ring owner α": [
        "ops_ring_owner", "ops_ring_margin_px", "ops_ring_min_px", "ops_ring_max_px",
        "ops_ring_max_reads", "ops_ring_require_cell_label", "ops_ring_core_empty",
        "ops_ring_bleed_gate",
    ],
    "Auto genotyping α": [
        "ops_genotype_auto", "ops_err_decoy", "ops_err_split", "ops_err_silver",
        "ops_auto_reps", "ops_auto_seed", "ops_auto_min_silver",
    ],
    "Pixel fallback": [
        "ops_decode_pixel_fallback", "ops_pixel_read_gate",
        "ops_pixel_percentile", "ops_pixel_radius", "ops_pixel_ownership",
        "ops_pixel_footprint",
        "ops_pixel_min_pixels",
        "ops_pixel_min_fraction", "ops_pixel_quality",
    ],
    "Decoys & auto thresholds": [
        "ops_decoy_library_k", "ops_decoy_seed", "ops_decoys_declared_off",
        "ops_guide_scaffolds", "ops_guide_upstream", "ops_decoy_max_run",
        "ops_decoy_multiplicity",
        "ops_fdr_scale",
        "ops_decode_threshold_mode",
        "ops_decode_fdr_max", "ops_decode_fdr_per_source",
        "ops_decode_auto_ci", "ops_decode_auto_objective",
        "ops_decode_auto_f_beta", "ops_decode_auto_unreachable",
        "ops_decode_target_fdr", "ops_decode_dataset_rule",
        "ops_decode_target_fdr_reference",
        "ops_decode_split_guard",
        "ops_decode_dataset_weights",
    ],
    "Call quality & confidence": [
        "ops_brieflow_yield", "ops_brieflow_split_read", "ops_never_barcode_k", "ops_never_barcode_seed", "ops_never_barcode_sets",
        "ops_never_error_model",
        "ops_decode_qc", "ops_decode_qc_model", "ops_decode_qc_features",
        "ops_decode_qc_seed", "ops_decode_qc_max_calls",
        "ops_decode_qc_bleed_panel", "ops_decode_qc_depth_curve",
        "ops_decode_fdr_calibration", "ops_genotype_confidence", "ops_confidence_model",
        "ops_confidence_calibration", "ops_confidence_bins",
        "ops_confidence_seed", "ops_confidence_min",
    ],
    "Spacer-prefix library": [
        "ops_library_mode", "ops_library_sequence_col", "ops_library_gene_col",
        "ops_prefix_length", "ops_sbs_cycles", "ops_cycle_mask",
        "ops_prefix_collision", "ops_prefix_metric", "ops_prefix_max_distance",
        "ops_prefix_crosstalk", "ops_prefix_masks", "ops_quality_min_reads",
        "ops_prefix_minority_min_reads", "ops_prefix_bleed_in_recipe",
        "ops_prefix_quality_method",
        "ops_prefix_weighted_quality", "ops_prefix_weighted_min_share",
        "ops_keep_multi_guide_cells", "ops_multi_guide_min_reads",
        "ops_prefix_masks_frame",
    ],
    "Spacer-prefix FDR & tuning": [
        "ops_random_barcode_control", "ops_control_seed",
        "ops_prefix_decoy_k",
        "ops_prefix_min_read_quality", "ops_prefix_threshold_tuning",
        "ops_prefix_fdr_target_pct", "ops_prefix_tuning_grid",
        "ops_prefix_nearmiss_decoy_k", "ops_prefix_fdr_calibration",
        "ops_prefix_tuning_min_sites", "ops_prefix_distance_weight",
        "ops_prefix_distance_decay_px", "ops_prefix_distance_interior_px",
        "ops_prefix_distance_min_weight", "ops_prefix_nuclei_masks",
    ],
    "Prefix FDR sweep": [
        "ops_fdr_sweep_targets", "ops_fdr_sweep_max_distance",
        "ops_fdr_sweep_min_reads", "ops_fdr_sweep_rules",
        "ops_fdr_sweep_quality_quantiles", "ops_fdr_sweep_bootstrap",
        "ops_fdr_sweep_seed", "ops_fdr_sweep_shuffle_seeds",
        "ops_fdr_sweep_inputs",
    ],
    "Grid search": [
        "ops_grid_search", "ops_grid_params", "ops_grid_tiles",
        "ops_grid_tile_mode", "ops_grid_n_tiles", "ops_grid_seed",
        "ops_grid_run_id",
        "ops_decode_auto_grid", "ops_decode_auto_spot_grid",
        "ops_decode_auto_tune_fraction", "ops_decode_auto_seed",
    ],
    "Comparison with other pipelines": [
        "ops_brieflow_fair_fdr",
        "ops_compare_tables", "ops_compare_match_px", "ops_compare_fields",
        "ops_compare_match", "ops_compare_reference_masks",
        "ops_compare_spacr_masks", "ops_compare_reference_objects",
        "ops_compare_iou", "ops_compare_reference_calls",
        "ops_compare_call_columns", "ops_compare_spacr_calls",
        "ops_compare_edge_policy", "ops_compare_mask_scale",
        "ops_compare_control_seed",
    ],
    "Phenotype segmentation": [
        "ops_ph_channels", "ops_ph_image_format",
        "ops_ph_merged_export", "ome_zarr_ngff_version",
        "ops_ph_cell_channel", "ops_ph_nucleus_model",
        "ops_ph_cell_model", "ops_ph_nucleus_diameter",
        "ops_ph_cell_diameter", "ops_ph_downsample",
        "ops_ph_nucleus_downsample", "ops_ph_segment_flatfield",
        "ops_ph_spanning_merge", "ops_ph_tile_batch",
    ],
    "Additional phenotype objects": [
        "ops_ph_pathogen_channel", "ops_ph_pathogen_model",
        "ops_ph_pathogen_diameter", "ops_ph_pathogen_min_area",
        "ops_ph_organelle_channel", "ops_ph_organelle_morphology",
        "ops_ph_organelle_method", "ops_ph_organelle_model",
        "ops_ph_organelle_diameter", "ops_ph_organelle_min_area",
        "foci_tophat_radius_um", "foci_sigma_um",
        "foci_tophat_radius_px", "foci_sigma_px", "foci_threshold",
    ],
    "Nucleus pairing α": [
        "ops_ph_nucleus_fragment_merge",
        "ops_ph_nucleus_fragment_max_gap_px",
        "ops_ph_nucleus_fragment_min_solidity",
        "ops_ph_nucleus_fragment_max_dip",
        "ops_ph_nucleus_fragment_min_contact_px",
        "ops_ph_nucleus_fragment_max_valley_dip",
        "ops_ph_nucleus_fragment_max_area_rel",
        "ops_ph_cellless_nuclei",
        "ops_ph_cellless_nucleus_max_distance_px",
        "ops_ph_cellless_grow_min_nucleus_px",
        "ops_ph_extra_nuclei",
        "ops_ph_merge_small_nuclei_px",
        "ops_ph_shared_cell_split",
        "ops_ph_shared_cell_split_min_nucleus_px",
        "ops_store_raw_masks",
    ],
    "Phenotype acquisitions": [
        "ops_ph_sites",
        "ops_ph_acquisitions", "ops_ph_use_acquisition",
        "ops_ph_secondary_channels",
        "ops_ph_secondary_window",
        "ops_ph_secondary_min_ncc",
        "ops_ph_reimage_measure",
    ],
    "Phenotype file registration": [
        "ops_ph_register_files", "ops_ph_register_target",
        "ops_ph_register_sources", "ops_ph_register_never",
        "ops_ph_register_riders",
        "ops_ph_register_bandpass_sigmas", "ops_ph_register_min_ncc_bandpass",
        "ops_ph_register_estimators", "ops_ph_register_edge_sigmas",
        "ops_ph_register_min_ncc_edge", "ops_ph_register_max_spread_edge",
        "ops_ph_register_fallback", "ops_ph_register_neighbours",
        "ops_ph_register_weak_ncc", "ops_ph_register_min_accepted",
        "ops_ph_register_max_residual", "ops_ph_register_linear",
        "ops_ph_secondary_warp", "ops_ph_secondary_warp_order",
        "ops_ph_min_channel_coverage", "ops_ph_shifted_pixels",
    ],
    "Feature families": [
        "ops_ph_texture", "ops_ph_zernike", "ops_ph_funk_features",
        "ops_ph_profile_features", "ops_ph_profile_optional_families",
        "ops_ph_profile_outside_rule", "ops_ph_feature_definitions",
        "ops_ph_granularity_prefilter",
        "ops_feature_screen_id_columns", "ops_feature_screen_label",
        "ops_feature_screen_guide", "ops_feature_screen_families",
        "ops_feature_screen_permutations", "ops_feature_screen_perm_unit",
        "ops_feature_screen_seed", "ops_feature_screen_ridge",
        "ops_feature_screen_greedy_threshold", "ops_feature_screen_mlp",
        "ops_feature_screen_dst",
    ],
    "Cytoskeleton measurements": ["ops_ph_cytoskeleton_channels"],
    "Flat-field correction": [
        "ops_flatfield", "ops_flatfield_maps", "ops_flatfield_build",
        "ops_flatfield_fields", "ops_flatfield_fields_per_well",
        "ops_flatfield_final_map", "ops_flatfield_skip_wells",
        "ops_flatfield_channel_fit", "ops_flatfield_nuclear_stains",
        "ops_flatfield_object_fields",
        "ops_flatfield_field_list", "ops_flatfield_nuclear_channel",
        "ops_flatfield_nuclei", "ops_flatfield_dark",
        "ops_flatfield_nuclear_maps",
    ],
    "Flat-field map fit": [
        "ops_flatfield_block_px", "ops_flatfield_fit", "ops_flatfield_sigma_px",
        "ops_flatfield_ridge", "ops_flatfield_floor",
        "ops_flatfield_centre_cells", "ops_flatfield_lookup",
        "ops_flatfield_map_grid", "ops_flatfield_centre_offset",
        "ops_flatfield_field_px", "ops_flatfield_min_objects",
    ],
    "Flat-field validation": [
        "ops_flatfield_holdout_fields", "ops_flatfield_holdout_n",
        "ops_flatfield_seed", "ops_flatfield_holdout_images",
        "ops_flatfield_holdout_masks", "ops_flatfield_compare_maps",
        "ops_flatfield_radial_edges", "ops_flatfield_bootstrap",
        "ops_flatfield_bootstrap_seed", "ops_flatfield_min_bin_cells",
    ],
    "Merged images & tables": [
        "ops_merged_root", "ops_seal_store", "ops_merged_flatfield", "ops_merged_dtype",
        "ops_merged_save_sbs",
        "ops_tables_integer_keys", "ops_tables_layout",
        "ops_store_row_copy",
        "ome_zarr_store_registration", "ome_zarr_upgrade_link",
    ],
    "Single-cell crops": [
        "ops_crop_per_guide", "ops_crop_size", "ops_crop_image_format", "ops_crop_channels",
        "ops_crop_flatfield", "ops_crop_flat_mean_one", "ops_crop_seed",
        "ops_crop_all_nt", "ops_crop_control_fraction", "ops_crop_masks",
        "ops_max_files_per_folder",
    ],
    "Per-cell embedding α": [
        "embedder", "embedder_variant", "embedder_weights", "embedder_weights_sha256",
        "embedder_channels", "embedder_stains", "embedder_precision",
        "embedder_batch_size", "embedder_device", "embedder_evaluate",
    ],
    "Field alignment": [
        "ops_merge_threshold", "ops_merge_strategy", "ops_merge_stitch_source",
        "ops_merge_stage_positions", "ops_merge_min_votes",
        "ops_merge_min_match_fraction", "ops_merge_fallback_share",
        "ops_align_model", "ops_align_tile_min_nuclei",
        "ops_align_match_radius", "ops_align_trim_passes",
    ],
    "Cell ownership": [
        "ops_ownership", "ops_cross_field_ownership", "ops_cross_field_metric",
        "ops_cross_field_min_overlap", "ops_cross_field_policy",
        "ops_cross_field_rule", "ops_cross_field_owner_centroid",
        "ops_cross_field_radius_px", "ops_cross_field_whole_margin_px",
        "ops_owner_link_inherit",
        "ops_label_prefetch", "ops_rescue_max_clipped",
        "ops_rescue_bias_threshold", "ops_profile_include_biased_rescues",
        "ops_drop_failed_fields", "ops_failed_field_links",
    ],
    "Yield report": [
        "ops_reference_counts", "ops_reference_counts_level",
        "ops_reference_shuffles", "ops_reference_seed",
        "ops_report_read_stage", "ops_report_overlap_zones",
        "ops_report_edge_bin_px", "ops_report_external_cells",
        "ops_report_external_max_px",
    ],
    "Pooling & normalisation": [
        "ops_pool_wells", "ops_pool_interphase", "ops_drop_nonfinite_rows",
        "ops_feature_qc", "ops_feature_qc_relative_mad", "ops_profile_normalisation", "ops_aggregate_level",
        "ops_nt_rows", "ops_tvn_engine", "ops_tvn_mode", "ops_tvn_fit_cells",
        "ops_tvn_pca_sample", "ops_tvn_seed", "ops_tvn_components",
        "ops_tvn_whiten_epsilon", "ops_well_statistics",
    ],
    "Gene tests & hits": [
        "ops_bootstrap", "ops_pvalue_null", "ops_test_features",
        "ops_hits_feature_p", "ops_hits_fdr", "ops_hits_expression_table",
        "ops_hits_cell_line", "ops_hits_compartments", "ops_hits_min_cells",
        "ops_hits_reference_list",
    ],
    "Cell cycle & mitosis": [
        "ops_mitotic_dna_z", "ops_mitotic_rule", "ops_mitotic_term_z",
        "ops_mitotic_model", "ops_mitotic_source",
        "ops_profile_cell_cycle", "ops_profile_g1_sg2_split_log2",
        "ops_profile_cell_cycle_method", "ops_phase_tests", "ops_phase_null", "ops_mitotic_index_test",
        "ops_mitotic_index_min_cells", "ops_mitotic_index_reference",
    ],
    "Cell-cycle stages": [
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
    ],
    "Penetrance, escapers & neighbours": [
        "ops_penetrance", "ops_penetrance_folds", "ops_penetrance_nt_pool",
        "ops_penetrance_lambda", "ops_escaper_dbic",
        "ops_escaper_min_sep", "ops_neighbour_effects",
        "ops_neighbour_receivers", "ops_neighbour_null_reps",
        "ops_neighbour_radius_px", "ops_neighbour_grid_px",
        "ops_neighbour_active",
    ],
    "Profile weighting & shrinkage": [
        "ops_profile_weighting", "ops_guide_efficacy",
        "ops_guide_efficacy_iters", "ops_guide_efficacy_emax",
        "ops_profile_shrinkage", "ops_profile_shrinkage_prior_df",
        "ops_profile_generic_axes", "ops_profile_essential_axis_min_rho",
        "ops_profile_similarity", "ops_guide_null_size",
        "ops_profile_responder_alpha",
    ],
    "Profile run": [
        "ops_profile_cells", "ops_profile_wells", "ops_profile_run",
        "ops_profile_nt_grouping", "ops_profile_aggregation",
        "ops_profile_guide_tvn",
        "ops_profile_guide_tvn_whiten_epsilon", "ops_profile_guide_tvn_tuning", "ops_profile_min_cells",
        "ops_profile_nuisance", "ops_profile_nuisance_fit", "ops_profile_phase_filter",
        "ops_profile_active_filter", "ops_profile_cell_state",
        "ops_profile_gene_universe", "ops_profile_space", "ops_fusion_blocks",
    ],
    "Profile features & PCA": [
        "ops_profile_recipe", "ops_profile_impute", "ops_profile_outlier_filter",
        "ops_profile_pca_sample", "ops_profile_pca_variance", "ops_profile_pca_components",
        "ops_profile_feature_weights", "ops_profile_left_out_features",
        "ops_profile_feature_selection", "ops_profile_feature_selection_min_agreement",
        "ops_profile_feature_selection_max_correlation",
    ],
    "Profile run: large plates": [
        "ops_profile_out_of_core", "ops_profile_scratch_dir", "ops_profile_clean_scope",
        "ops_profile_clean_memory_gb",
    ],
    "Energy-distance test": [
        "ops_etest", "ops_etest_cells", "ops_etest_metric",
        "ops_etest_reference_cells", "ops_etest_null", "ops_etest_holdout",
        "ops_etest_mode", "ops_etest_permutations",
    ],
    "OPS power curve": [
        "ops_power_cells", "ops_power_seeds", "ops_power_retrieval",
        "ops_power_gene_list", "ops_power_reference_rows",
    ],
    "Power simulation": [
        "ops_power_calibration_run", "ops_power_mode",
        "ops_power_grid", "ops_power_sim_seeds", "ops_power_effect_types",
        "ops_power_scorers",
    ],
    "Cluster benchmark": [
        "ops_cluster_benchmark", "ops_benchmark_corum", "ops_benchmark_kegg",
        "ops_benchmark_string", "ops_reference_clusters",
        "ops_cluster_resolutions", "ops_cluster_seed",
        "ops_consensus_runs",
    ],
    "Resolution sweep": [
        "ops_cluster_rows", "ops_cluster_graph", "ops_cluster_knn",
        "ops_cluster_sweep_resolutions", "ops_cluster_seeds",
        "ops_cluster_target_clusters", "ops_cluster_shuffles",
        "ops_cluster_gene_list",
        "ops_cluster_published", "ops_cluster_published_controls",
        "ops_cluster_sweep_controls_background",
    ],
    "Consensus clustering": [
        "ops_consensus_bootstraps",
        "ops_consensus_seed", "ops_consensus_draw_seed", "ops_consensus_knn",
        "ops_consensus_k", "ops_consensus_k_ratio", "ops_consensus_method",
        "ops_consensus_min_cooc", "ops_consensus_force_genes",
        "ops_consensus_min_stability", "ops_consensus_match_count",
        "ops_consensus_resolution",
    ],
    "Consensus inputs": [
        "ops_consensus_guides", "ops_consensus_space", "ops_consensus_mode",
        "ops_consensus_pairs_search",
        "ops_consensus_cells", "ops_consensus_view_columns",
    ],
    "Cluster search": [
        "ops_cluster_search_inputs",
        "ops_cluster_search_methods", "ops_cluster_search_knn",
        "ops_cluster_search_resolutions", "ops_cluster_search_consensus",
        "ops_cluster_search_leaders", "ops_cluster_search_maps",
        "ops_cluster_search_references", "ops_cluster_search_compartments",
        "ops_cluster_search_max_largest", "ops_cluster_search_f1_keep",
        "ops_cluster_search_whiten_epsilon", "ops_cluster_search_max_genes",
        "ops_cluster_search_budget_minutes",
        "ops_cluster_search_seed", "ops_cluster_search_apply",
    ],
    "Calibrated cluster test": [
        "ops_bench_replicates", "ops_bench_replicate_seed",
        "ops_bench_cluster_seed", "ops_bench_gate_copies",
        "ops_bench_gate_noise", "ops_bench_gate_alpha", "ops_bench_gate_limit",
        "ops_bench_margin_quantile", "ops_bench_gate_record",
        "ops_bench_gate_arm", "ops_bench_half", "ops_bench_null_permutations",
    ],
    "Max-projection clustering": [
        "ops_maxproj_rows", "ops_maxproj_guides",
        "ops_maxproj_views", "ops_maxproj_pca_variance", "ops_maxproj_similarity",
        "ops_maxproj_bins",
        "ops_maxproj_calibration_permutations", "ops_maxproj_null_permutations",
        "ops_maxproj_seed", "ops_maxproj_graph", "ops_maxproj_knn",
        "ops_maxproj_edge_p", "ops_maxproj_resolutions", "ops_maxproj_leiden_seeds",
        "ops_maxproj_k", "ops_maxproj_consensus", "ops_maxproj_save_views",
    ],
    "Module atlas & MitoCarta": [
        "ops_modules_runs", "ops_modules_precomputed_embedding",
        "ops_modules_profiles", "ops_modules_driver_profiles",
        "ops_eval_mitocarta", "ops_eval_external_modules", "ops_eval_arms",
    ],
    "Voyager3 cluster annotation": [
        "ops_voyager3_clusters",
        "ops_voyager3_cluster_column", "ops_voyager3_cluster_ids",
        "ops_voyager3_organism", "ops_voyager3_context",
        "ops_voyager3_provider", "ops_voyager3_model", "ops_voyager3_timeout",
        "ops_voyager3_shuffle_control", "ops_voyager3_resume",
        "ops_voyager3_answers_dir",
        "ops_voyager3_method", "ops_voyager3_reactome", "ops_voyager3_corum",
        "ops_voyager3_enrichment_fdr",
    ],
    "Profile scoring": [
        "ops_scoring_inputs", "ops_scoring_genes", "ops_scoring_metrics",
        "ops_scoring_null_size", "ops_scoring_min_complex",
        "ops_scoring_references", "ops_scoring_cluster_jitter",
        "ops_scoring_cluster_seeds",
        "ops_scoring_figures",
    ],
    "Scoring references": [
        "ops_scoring_corum_file", "ops_scoring_string_file",
        "ops_scoring_string_thresholds", "ops_scoring_corum_coverage",
        "ops_scoring_pca_variance", "ops_scoring_benchmark_genes",
        "ops_scoring_benchmark_seed",
    ],
    "Reference evaluation": [
        "ops_eval_references", "ops_eval_split", "ops_eval_null_size",
        "ops_eval_heldout_folds", "ops_eval_decoys", "ops_eval_time_split",
        "ops_eval_covariates", "ops_reference_dir",
    ],
}

#: What each setting does to the RESULT.
#:
#: ONE KEY IS DELIBERATELY ABSENT -- `plate` -- because other modules already
#: document it. A second, differently-worded tooltip for a shared setting is
#: worse than none: the reader gets a different explanation depending on which
#: panel they are looking at, for the same key.
OPS_TOOLTIPS: Dict[str, str] = {
    "embedder":
        "(str) - The model that turns every cell crop into a vector once the "
        "crops are cut: none (no embedding), spacrem (spaCR's own channel ViT), "
        "subcell (SubCell, MIT licence), cell_dino (Cell-DINO; weights obtained from Meta under its non-commercial licence, never "
        "downloaded) or dinov3 (DINOv3, downloaded once after a licence "
        "notice). The vectors go to the store table embedding_<embedder> "
        "with the weights' SHA-256 and licence, ready for profiles alone or "
        "beside the measured features. Default 'none'. Alpha.",
    "embedder_variant":
        "(str) - Which version of the embedder: dinov3 vits16, vits16plus, "
        "vitb16, vitl16 or vithplus16 (empty is vitb16); subcell dna_protein, "
        "rybg, rbg or ybg (required); cell_dino the factory of the checkpoint, for example cell_dino_hpa_vitl16 (required); spacrem "
        "a trained encoder (a file in embedder_weights and its SHA-256; no stock spaCRem is "
        "published, so stock is refused). A larger model gives wider vectors and runs "
        "slower. Default empty. Alpha.",
    "embedder_weights":
        "(str) - A local weights file for the embedder. cell_dino and "
        "spacrem need one (a trained spaCRem file named without a folder is "
        "looked for in <project>/models/spacrem); dinov3 and the subcell rbg "
        "and ybg variants otherwise download their pinned copy. Empty uses "
        "the pinned download. Default empty. Alpha.",
    "embedder_weights_sha256":
        "(str) - The SHA-256 digest of embedder_weights, 64 hexadecimal "
        "characters. A file whose digest differs is refused before any cell "
        "is embedded, and the digest goes into the table's record. Needed "
        "with a local weights file. Default empty. Alpha.",
    "embedder_channels":
        "(str) - The crop channels the embedder reads, by index and in the "
        "model's stain order, for example 0, 1. Nothing is guessed: subcell "
        "dna_protein reads DNA then protein, rybg four channels, spacrem one "
        "per stain of its encoder. Empty feeds every channel, which only "
        "dinov3 accepts (each channel encoded alone, the vectors joined). "
        "Default empty. Alpha.",
    "embedder_stains":
        "(str) - The stain names of embedder_channels, in the same order, "
        "for example DNA, tubulin. They are recorded with the table so a "
        "reader knows what each channel was; they do not change the "
        "vectors. Default empty. Alpha.",
    "embedder_precision":
        "(str) - The arithmetic of the embedder's forward pass: float32, or "
        "bfloat16 or float16 on a GPU, which run faster and use less memory "
        "but give slightly different vectors. The stored vectors are "
        "float32 whatever is chosen. Default 'float32'. Alpha.",
    "embedder_batch_size":
        "(int) - Crops encoded per forward pass. Larger batches run faster "
        "on a GPU and need more of its memory; lower it when the GPU runs "
        "out of memory. It does not change the vectors. Default 64. Alpha.",
    "embedder_device":
        "(str) - The torch device the embedder runs on, for example cuda, "
        "cuda:1 or cpu. Empty uses spaCR's accelerator, the GPU when there "
        "is one. It does not change what is computed, only where. Default "
        "empty. Alpha.",
    "embedder_evaluate":
        "(bool) - After the embedding, profile the plate three ways from the "
        "same cells (measured features, embedding, both together) with the "
        "profile recipe and score each by how well genes find their "
        "partners in the first of ops_eval_references (ops_reference_dir). "
        "The gain of features plus embedding over features alone, with an "
        "interval over genes, goes to "
        "embeddings/embedding_<embedder>_evaluation.json in the store. Costs "
        "three profile runs. Default False. Alpha.",
    "ops_sbs_cellpose_diameter":
        "(float or None) - An expected nucleus diameter for the sequencing "
        "nuclei, in pixels of the full-resolution cycle DAPI, used for the "
        "stitched wells and the live spot preview. Off by default: on a "
        "whole well it adds only 0.2 % objects, mostly bright specks, and "
        "9, 11 and 13 pixels give the same result. "
        "None segments at native scale and resizes nothing. Files "
        "saved at schema 973 to 979 keep 11.0. Default None.",
    "ops_sbs_tile_batch":
        "(int) - How many 256-pixel tiles Cellpose passes through the "
        "network at once when it segments the sequencing nuclei of each "
        "stitched well and of the live spot preview. 0 uses "
        "the shared VRAM-aware mask_eval_batch_size (default auto_vram). "
        "The tile batch can move a few mask pixels, so "
        "set it to keep a run identical to an earlier one. Settings files "
        "from before this setting get 16, the value the sequencing path "
        "always used. Default 0.",
    "ops_sbs_nucleus_model":
        "(str) - Which Cellpose model segments the nuclei of each stitched "
        "sequencing well. 'cpsam' runs the stock weights ops_cellpose_model "
        "names; any other name or path, such as one chosen with Model "
        "zoo, is loaded as that model. Changing it changes which objects are "
        "found, and so which nuclei the reads are attributed to. Settings "
        "files that name cellpose_model still load into it. Default 'cpsam'.",
    "ops_cellpose_model":
        "(str) - Which stock Cellpose-SAM weights segment OPS phenotype nuclei "
        "and cells and sequencing nuclei when their model is 'cpsam'. "
        "'cpsam_v2' loads the cpsam_v2 file by its full path; 'cpsam_v1' loads "
        "the installed Cellpose default (cpsam, July 2025). Each file is "
        "checked by md5 first, and a missing or different file stops the run. "
        "Settings saved before schema 975 get 'replay': the weights the "
        "Cellpose version recorded in the destination loaded by default (4.0 "
        "and 4.1 'cpsam_v1', 4.2 on 'cpsam_v2'); a run with no recorded version"
        " is refused. Default 'cpsam_v2'.",
    "ops_replay_old_settings":
        "(bool) - Run settings stamped with an older settings schema than the "
        "current one. Off, such a file is refused with the keys whose defaults "
        "changed since its stamp; on, it runs exactly as it ran, with the "
        "defaults of its day. A file with no stamp or a current stamp is never "
        "affected. Default False.",
    "ops_replay_cellpose_weights":
        "(str or None) - 'cpsam_v1' or 'cpsam_v2': the stock weights an older "
        "settings file (ops_cellpose_model 'replay') is replayed with. Needed "
        "only when no earlier report or mask store of the destination "
        "recorded the Cellpose version; set it to the weights that run used "
        "(Cellpose 4.0 and 4.1 loaded 'cpsam_v1', 4.2 and later 'cpsam_v2'). "
        "Wins over a recorded version. Default None. Alpha.",
    "dst_root":
        "(str or None) - Where measurements.db and each well's "
        "ops_report.json are written. Empty writes them into the source "
        "folder, which mixes outputs with inputs. Default None.",
    "genotype_source":
        "(str or None) - The folder holding the low-magnification "
        "sequencing acquisition that carries the barcodes. Its subfolders "
        "are searched too, for tiles named like "
        "10X_c1_A1_DAPI-CY3-A594-CY5-CY7_Site-0.tif: magnification, cycle, "
        "well, channels and site. Every well found is stitched, segmented "
        "and decoded. Default None.",
    "n_workers":
        "(int) - How many parallel workers to use, in the image phases and in "
        "scoring, clustering, the E-test and the power simulation. More is "
        "faster until the "
        "disk becomes the limit; each worker holds its own data, so this "
        "multiplies memory, and a phase starts fewer when they would not "
        "fit. Default is 26.",
    "ops_base_channels":
        "(str) - Which channels carry the four bases, in the order G, T, A, "
        "C, separated by commas. These names are matched against the channel "
        "token in each tile's file name, so a run whose base channels are "
        "named differently is read by changing this rather than by renaming "
        "files. Exactly four are required: a shorter list decodes a shorter "
        "barcode than the library holds. Default 'CY3,A594,CY5,CY7'.",
    "ops_footprint":
        "(float) - How far beyond the boundary of a nucleus a read may lie "
        "and still be counted as a read of that nucleus, in pixels. Wider assigns "
        "more nuclei but starts giving a read to a neighbour: on plate A of "
        "Funk et al. 2022, 3 pixels with ops_min_top_share 0.9 and "
        "ops_pixel_read_gate called about 9 points fewer nuclei than 10 "
        "pixels and agreed with an independent second read of the same "
        "nucleus about 1.5 points more often, on two wells. Default 3; "
        "settings files saved before schema 966 keep 10.",
    "ops_library":
        "(str or None) - A CSV of guide barcodes, with the column holding "
        "them named prefix, barcode or sequence. Given one, each nucleus's "
        "called barcode is also matched to its closest guide, and the run "
        "reports how many spots match the library exactly, which measures "
        "decoding success. Empty still calls barcodes but cannot score them "
        "against a library. Default None.",
    "ops_raster_overlap":
        "(int) - How far neighbouring sequencing tiles overlap on the "
        "microscope's raster, in pixels. This is the acquisition's own "
        "setting, not a tuning knob: it tells the stitch where to look for "
        "a neighbour, and a value well away from the truth loses edges and "
        "leaves fields unplaced. Default 213, measured on the reference "
        "plate's 1,480 pixel tiles.",
    "ops_read_threshold":
        "(float) - How many times brighter than its surroundings a spot must be "
        "to be counted as a read. Lower finds more reads and more debris, "
        "which shows up as a falling library-match rate rather than as an "
        "error; higher loses real reads and leaves nuclei with too few to "
        "vote. Default 315, the reference run's own value for this plate.",
    "ops_store_reads":
        "(bool) - Write every read behind the barcodes into the ops_reads "
        "table: one row per read per cycle, with the base called, its "
        "margin and the four intensities it was called from. This is how a "
        "suspect barcode is traced back to its pixels. It is off by default "
        "because the table is large -- a full well of the reference plate is about "
        "thirty million rows -- so turn it on for a well or two rather than "
        "for a plate. Default False.",
    "ops_spot_detector":
        "(str) - Which detector finds the sequencing spots. 'native' is spaCR's own spot score, the one this pipeline was validated with. 'spotnet' is DeepCell's SpotNet, run in its own environment; its spots go through the same base calls and nucleus assignment, and ops_read_threshold no longer applies. SpotNet is licensed for NON-COMMERCIAL ACADEMIC USE ONLY, installs from the Model Zoo and needs a DeepCell token in ~/.spacr/deepcell_token. Default 'native'.",
    "ops_cell_rule":
        "(str) - How a nucleus's reads become its guide. 'mapped' matches "
        "every read to the guide library first and votes among the reads "
        "that matched, so one clean read is enough and a read with a wrong "
        "base is left out instead of splitting the vote. 'agree' is the "
        "earlier rule: at least two reads must agree on their raw called "
        "string before it is matched. On the Funk et al. 2022 plates "
        "'mapped' assigned about twice as many nuclei at a lower decoy "
        "match rate. Without a library the rule is 'agree'. "
        "Default 'mapped'.",
    "ops_channel_registration":
        "(str) - How each base channel is placed onto the reference cycle. "
        "'spots' registers the channel on its reads, with the cell "
        "background filtered away, wherever that disagrees with the "
        "background registration by more than 2 pixels; 'background' trusts "
        "the background alone, which left weak wells unshifted on plates that "
        "had drifted 10 to 25 pixels. 'spots_refine' also takes a believed "
        "spot answer within ops_registration_refine_px of the background "
        "answer, correcting small residual shifts. Default 'spots_refine'; "
        "ops_decode_preset 'none' and settings saved before schema 1171 "
        "keep 'spots'.",
    "ops_cycle_subpixel":
        "(str) - How each base channel is placed onto the reference cycle "
        "below one pixel. 'per_plane' measures every channel of every cycle "
        "on its own spots against the other cycles and moves it by linear "
        "interpolation; a channel with weak spots takes the shift of its "
        "summed cycle. 'cycle_channel' gives each cycle one shift and each "
        "channel one offset for all cycles. 'off' moves whole pixels, up to "
        "0.71 px off. On a PERISCOPE field the residual median was 0.59 px "
        "under 'off' and 0.02 px under 'per_plane'. Default 'per_plane'. "
        "Item 1214.",
    "ops_cycle_interpolation":
        "(str) - How a base channel is read between its pixels when "
        "ops_cycle_subpixel moves it by part of a pixel. 'linear' blends the "
        "four nearest pixels and lowers the measured spot strength by about "
        "12 %. 'cubic' uses a cubic spline, which keeps the strength and takes "
        "longer. On 8 fields of a Funk et al. 2022 well, 'cubic' matched 2.8 % "
        "more reads at ops_read_threshold 315, and 1.2 % more at an equal "
        "decoy rate. Default 'linear'. Item 1249.",
    "ops_read_edge_margin":
        "(str) - The width of the field border in which no read is called, "
        "where a registered channel can hold empty pixels. 'valid_pixels' "
        "gives each side its own width: a read is called where every cycle "
        "and channel has pixels, less the 6 px that the spot filters reach. "
        "'largest_shift' uses one width on all four sides, 5 px plus the "
        "largest single cycle or channel shift. ops_decode_revote keeps the border of the "
        "stored field caches. Default 'valid_pixels'; settings files saved "
        "before schema 1271 keep 'largest_shift'.",
    "ops_registration_precision":
        "(str) - The precision of the Fourier transforms that register the "
        "sequencing channels and cycles and, on the CPU, the stitch's tile "
        "pairs. 'float32' takes about half the "
        "time of 'float64' and, on 443 fields of the Funk et al. 2022 "
        "plates, gave the same shifts, reads and calls, and on well A1 of "
        "plates A to D the same stitch positions; 'float64' is the "
        "arithmetic used before, kept for an exact rerun of older results. "
        "Default 'float32'.",
    "ops_registration_backend":
        "(str) - Where those transforms run. 'gpu' batches each cycle's "
        "transforms on a CUDA card, with the same shifts and calls as "
        "'cpu' and about a third less time per field, and uses the CPU "
        "when there is no card, when ops_gpu is off, or when the decode "
        "runs in several workers (n_workers above 1). 'cpu' never uses the "
        "card. Default 'gpu'.",
    "ops_field_diagnostics":
        "(bool) - Also write each sequencing field's diagnostics to "
        "<well>/decode_diagnostics/: intensity percentiles and focus per "
        "cycle, DAPI focus, the spot filter's 99.9th percentile and every "
        "registration's shift and peak. No decode result reads them; they "
        "cost about a fifth of the field step. Default False.",
    "ops_crosstalk":
        "(str) - How the base caller undoes dye bleed-through between the "
        "four channels, after each cycle is put on a common scale. "
        "'argmax_median' fits one unmixing from the median of the spots each "
        "channel wins, the method brieflow uses; on the Funk et al. 2022 "
        "plates it raised the share of reads matching a guide exactly and "
        "lowered the decoy match rate. 'none' calls the brightest normalised "
        "channel as it stands, the earlier caller. 'median' and 'percentile' "
        "are two older unmixing fits kept for comparison. "
        "Default 'argmax_median'.",
    "ops_read_mismatches":
        "(int) - How many wrong bases one read may carry and still be "
        "matched to its guide under the 'mapped' rule; a read equally close "
        "to two guides is never matched. 0 keeps exact matches only, which "
        "on a library whose guides differ at two positions is what keeps "
        "wrong guides rare: allowing 1 raised the decoy match rate about "
        "twelve-fold for a few percent more nuclei. A cycle that was not "
        "read is an unknown base, not a mismatch. Default 0.",
    "ops_min_reads":
        "(int or None) - How many reads a nucleus needs before it may be "
        "assigned: library-matched reads under 'mapped', any reads under "
        "'agree'. Raising it trades nuclei for certainty. Empty takes the "
        "rule's own value, 1 for 'mapped' and 2 for 'agree'. Default None.",
    "ops_min_fraction":
        "(float) - The share of a nucleus's counted reads its guide must "
        "hold, with no tie for first. Lower assigns nuclei whose reads are "
        "split between two guides, which is where doublets and reads from a "
        "neighbour end up. Default 0.6.",
    "ops_min_top_share":
        "(float) - Under the decode rules, the share of the weighted read "
        "votes of a nucleus its top guide must hold for the nucleus to be called at "
        "all, by its reads or by the pixel fallback. Above ops_min_fraction "
        "it leaves nuclei with mixed reads uncalled, which raised agreement "
        "with an independent second read of the same nucleus. 0 is off. "
        "Default 0.9; settings files saved before schema 966 keep 0.",
    "ops_call_rule":
        "(str) - How the reads of a nucleus become a genotype call under the "
        "decode rules. 'top_share': the guide with the most weighted votes "
        "holds at least ops_min_fraction and ops_min_top_share of them. "
        "'more_reads': the guide with the most weighted votes has more reads "
        "than the second guide; equal numbers of reads give no call, and "
        "ops_min_fraction and ops_min_top_share are not read. Default "
        "'top_share'.",
    "ops_single_read_quality":
        "(float) - Under the 'mapped' rule, the base-call quality a nucleus "
        "needs when ONE library-matched read is all it has: that read's "
        "weakest cycle, as the margin between its brightest and second "
        "channel, 0 to 1. Nuclei with two or more agreeing reads are not "
        "affected. 0.03 halved the decoy matches on the Funk et al. 2022 "
        "plates for under half a percent of the nuclei; 0 admits every "
        "one-read nucleus. Default 0.06, the value of the decode-yield "
        "study; ops_decode_preset 'none' and settings saved before schema "
        "1171 keep 0.03.",
    "ops_compose_blend":
        "(str) - How overlapping sequencing tiles are blended into the "
        "stitched nuclear image that is segmented and that the phenotype "
        "fields are aligned to. 'feather' weights each tile by how far a "
        "pixel lies from that tile's edge, so tiles fade into each other "
        "and no brightness step is left where they meet; on Funk et al. "
        "2022 its seams scored like an unstitched tile. 'average' gives "
        "every tile the same weight, as before, and leaves a step at each "
        "tile edge. Default 'feather'.",
    "ops_tile_origin":
        "(str) - Whether the nuclei and the reads of a sequencing tile line "
        "up to the pixel. 'paste' moves a point between the well and a "
        "tile's own pixels by the whole pixel the stitched image pasted "
        "that tile at, the frame the nuclei were found in. 'float' uses the "
        "fraction of a pixel the stitch stored, which leaves nuclei and "
        "reads up to half a pixel apart on each axis, as before settings "
        "schema 971. Read by the decode, the tile-affine merge and the "
        "alignment preview. Default 'paste'.",
    "ops_stitch_read_threads":
        "(int) - How many threads read the well's nuclear tiles while the "
        "stitch places them. The tiles are read ahead in the order the "
        "stitch uses them, so reading from network storage overlaps with "
        "the registration; the positions are the same for any number. On "
        "Funk et al. 2022 plates A and B, 4 threads halved the stitch "
        "step's time (about 235 s to about 120 s per well) for about 30 "
        "extra CPU seconds per well. 1 reads one tile at a time, as before "
        "spaCR 1.5.1.8. Default 4.",
    "ops_stitch_edge_workers":
        "(int) - How many worker processes register the stitch's tile "
        "pairs. 1 registers them one after another. More registers them "
        "on the CPU in that many processes with the same positions; with 3 "
        "workers the placement of a Funk et al. 2022 well took about a "
        "third of the time at the same total CPU time. Workers start ten "
        "seconds apart, so this helps only wells whose placement takes "
        "longer than that. Default 1.",
    "ops_stitch_subpixel":
        "(bool) - Place the sequencing tiles from each tile pair's overlap, "
        "measured to a fraction of a pixel. The shift with the highest "
        "correlation of the overlapping pixels, within 2 px of the "
        "whole-pixel phase correlation, goes into the solve. On four seams "
        "of Funk et al. 2022 well A1 the measured seam residual fell from a "
        "median of 1.12 px to 0.05 px. False uses the whole-pixel shift, as "
        "settings files stamped before schema 1172 do. Default True. "
        "Item 1214.",
    "ops_stitch_robust_solve":
        "(bool) - Place the sequencing tiles without the influence of a tile "
        "pair whose measured shift disagrees by more than 2 px with the "
        "positions the other pairs give. Without such a pair the positions are "
        "identical to the plain solve. A wrong pair at a corner tile, which "
        "has two pairs, cannot be told from the other one and is not "
        "corrected. The stitch report lists the pairs as "
        "robust_rejected_edges. Default False. Item 1249.",
    "ops_placement_seed":
        "(str or None) - A placement file from an earlier full run: "
        "<plate>_<well>.ops_placement.json, a folder holding it, or that "
        "run's measurements.db. With it the stitch phase does not register "
        "or solve: each tile of this run is put where the file says, in the"
        " whole well's frame, so a run on a few fields composes the same "
        "windows as the full run. The file is checked against the plate, "
        "well, tiles, tile size and cycle first. A seeded run is not a "
        "replacement for a full run in a paper; its report says 'placement:"
        " seeded'. Empty solves as usual. Default None. Alpha.",
    "ops_placement_seed_mode":
        "(str) - 'subset' lets the run use any of the tiles the placement "
        "file lists; 'strict' needs exactly the file's tiles and also "
        "refuses source files that changed since the file was written. "
        "Default 'subset'. Alpha.",
    "ops_placement_seed_export":
        "(bool) - Write <plate>_<well>.ops_placement.json into the well's "
        "folder after every solved stitch, so a later run on part of the "
        "well can use ops_placement_seed. A few kilobytes per well. Off for "
        "settings files saved before spaCR 1.5.1.8. Default True. Alpha.",
    "ops_placement_seed_check_pixels":
        "(bool) - Also re-register up to six seams between this run's tiles "
        "and stop if any disagrees with the placement file by more than "
        "ops_placement_seed_tolerance. The positions are never changed. "
        "Default False. Alpha.",
    "ops_placement_seed_tolerance":
        "(float) - How many pixels a re-registered seam may differ from the "
        "placement file under ops_placement_seed_check_pixels. Default 2. "
        "Alpha.",
    "ops_ph_placement_seed":
        "(str or None) - A phenotype placement seed: a JSON file with the "
        "well's phenotype raster, scale and rotation from an earlier full "
        "run (schema spacr.ops_ph_placement_seed). With it the phenotype "
        "phase aligns no anchor fields: every field is placed from the "
        "file, moved onto this run's stitch by the sequencing tiles the "
        "file lists, so a run on a few fields at the well's rim can be "
        "placed. Its report says 'placement: seeded'. Empty aligns anchors "
        "as usual. Default None. Alpha.",
    "ops_read_mode":
        "(str) - How each spot's barcode is read. 'log' reads the -LoG-filtered "
        "pixels (3 x 3 maximum) and calls bases after per-cycle median "
        "normalisation. 'raw' reads the unfiltered pixels (maximum within 3 px) "
        "and calls the brightest channel as read (PERISCOPE's read). 'auto' "
        "picks 'log' or 'raw' per well from decoy calls; it needs "
        "ops_decode_threshold_mode 'auto' or ops_prefix_threshold_tuning "
        "'per_well_decoy'. Spots are found the same way in every mode. Empty: "
        "the spacer-prefix decode reads 'auto' while it tunes and 'log' "
        "otherwise; the OPS barcode decode reads 'log'. Default None. Alpha.",
    "ops_sites":
        "(str, list or None) - Run the stitch, objects and decode phases on "
        "these sequencing sites only, as '46,148,160-167'. The well's "
        "layout still comes from every file name in genotype_source, but "
        "only the listed tiles are read; listed neighbours are registered "
        "to each other and the rest are placed on the layout's grid, or by "
        "ops_placement_seed. Each nucleus belongs to the nearest placed "
        "tile. Empty runs every site. Default None.",
    "ops_require_versions":
        "(dict or None) - Package versions a run must be made with, such as "
        "{'cellpose': '4.2.1.1', 'torch': '2.13.0+cu130'}. Before the first "
        "field is processed, spaCR compares each with the installed version "
        "and refuses the run, naming each expected and found version, when "
        "any differs. The expected and found versions are kept in each "
        "well's provenance. Empty checks nothing. Default None.",
    "ops_phases":
        "(str, list or None) - The phases a run without its own phase list "
        "runs, in spaCR's order: stitch, phenotype, objects, sbs_cells, "
        "decode, ph_segment, ph_measure, ph_masks, merge, aggregate, then "
        "'profile', 'evaluate', 'etest', 'cluster_sweep' (with the guide-"
        "bootstrap consensus: 5 to 10 points higher co-clustering excess, "
        "takes as long again), 'cluster_sweep_only' (without it), "
        "'cluster_consensus', 'cluster_search', 'cluster_maxproj' and "
        "'voyager3'. 'power_sim' alone simulates screens. An unknown phase is"
        " refused. Empty runs stitch, phenotype, objects and decode. Default "
        "None. Alpha.",
    "ops_objects_resume":
        "(bool) - Keep each segmented window of the objects phase on disk "
        "as it finishes, so a run that stops part way through a well picks "
        "up where it stopped instead of segmenting every window again. A "
        "window is reused only when its tiles, their files and every "
        "setting that changes its segmentation (model, diameter, blend, "
        "spaCR version) are the same; anything else segments it again. The "
        "objects are numbered the same way either way, so a resumed well's "
        "tables equal an uninterrupted run's. Uses up to one well's window "
        "labels of extra disk during the phase. Default True.",
    "ops_objects_keep_windows":
        "(bool) - Keep the objects phase's window files after the well's "
        "objects are stored. Off deletes them once the well is done. "
        "Default False.",
    "ops_reuse_unprovenanced_objects":
        "(bool) - Let a run without the phase that makes a mask use the stored "
        "masks (SBS nuclei, SBS cells, phenotype nuclei and cells) of a well "
        "that never recorded which Cellpose weights and mask settings made "
        "them. Off refuses such a well, because its masks may come from other "
        "weights or settings than this run names; run the phase again "
        "instead. A well that recorded other weights or other mask settings "
        "is always refused. Default False. Alpha.",
    "ops_objects_windows_dir":
        "(str or None) - The folder that holds the objects phase's window "
        "files, one subfolder per well. Empty puts them in objects_windows "
        "beside measurements.db. Default None.",
    "ops_store_raw_masks":
        "(bool) - Keep the nucleus and cell masks as segmentation made them, "
        "before nuclei and cells are paired, so pairing and object "
        "numbering can be redone without segmenting again. Phenotype "
        "fields gain nuclei_raw and cells_raw labels in phenotype_masks; "
        "each sequencing window is kept in sbs_masks/<plate>.ome.zarr beside "
        "measurements.db. Adds about 3 GB per well on the Funk plates "
        "(2.3 MB per phenotype field, 0.4 MB per sequencing window). "
        "Default True since settings schema 1005 (item 1139: the seam "
        "rescue pairs a moved cell with the raw nucleus the pairing "
        "dropped); older files keep False.",
    "ops_window_overlap":
        "(int) - How far the segmentation windows overlap each other, in "
        "pixels. A nucleus is only numbered once if at least one window saw "
        "all of it, so this has to exceed the largest nucleus; when it does "
        "not, the run reports the objects no window saw whole and says by "
        "how much. Raising it costs time, because more of the well is "
        "segmented twice. Default 96.",
    "phenotype_source":
        "(str or None) - The folder holding the high-magnification "
        "phenotype acquisition of the same wells. Given one, the run aligns "
        "a few of its fields to the stitched sequencing well, fits the "
        "acquisition raster to those, and records where every phenotype "
        "field lands and which sequencing tile covers it. Empty skips that "
        "step and decodes the sequencing acquisition alone. Default None.",
    "ops_gpu":
        "(bool) - Let this run use the graphics card where spaCR finds a "
        "usable one: the tile registration's FFTs and the Cellpose outlines "
        "both have a GPU path, and both fall back to the CPU on their own if "
        "the card refuses. Turn it off when the card is busy with another "
        "job -- a shared GPU is the common case, and an out-of-memory in the "
        "middle of a plate costs more than the time the GPU saves. "
        "Default True.",
    "ops_ph_image_format":
        "(str) - Format for phenotype masks and merged field images. "
        "ome-zarr keeps the images of each field and its masks (labels nucleus, "
        "cell, ...) in the fov.ome.zarr of the run, laid out as Make Masks lays "
        "out its fields; npz keeps the legacy files. Saved settings from "
        "before schema 949 retain npz. Default ome-zarr. Alpha.",
    "ops_ph_merged_export":
        "(bool) - Also write the merged folder of field images from the "
        "fov.ome.zarr of the run, for tools that read it. Off by default, because "
        "the store already holds the same pixels. A well segmented before "
        "schema 1153 in the older per-well layout always writes the merged "
        "folder. Saved settings from before schema 1001 retain True. Alpha.",
    "ome_zarr_upgrade_link":
        "(bool) - How the OME-Zarr 0.5 to 0.6 converter (Convert, Upgrade "
        "OME-Zarr) puts the pixel chunks into the new store: True hard-links "
        "each chunk file, so the new store takes almost no space and is the "
        "same pixels; False copies them. Copies are made anyway where the "
        "disk refuses a link. Only the metadata is rewritten; chunk data is unchanged. Default True. Alpha.",
    "ome_zarr_ngff_version":
        "(str) - The OME-Zarr version of the phenotype plate stores, the "
        "merged field images and their masks, when ops_ph_image_format is "
        "ome-zarr. '0.6' (the default for new stores, as for every spaCR "
        "store) writes the version 0.6 metadata (named coordinate systems); "
        "'0.5' writes the same pixels with the older metadata, for tools that "
        "do not read 0.6 yet. spaCR reads 0.4 to 0.6. One store holds one "
        "version, so a store started in the other version is refused. The "
        "cell crop pools are not OME-Zarr images and do not change. "
        "Default 0.6. Alpha.",
    "ome_zarr_store_registration":
        "(bool) - Store the applied phenotype-to-SBS placement, secondary "
        "channel shifts and tile affine fits as named coordinate transformations "
        "in merged OME-Zarr field images. Requires ome_zarr_ngff_version 0.6. "
        "Pixels are unchanged; OPS sidecar tables remain the source of truth. "
        "Default False. Alpha.",
    "ops_ph_channels":
        "(str) - The phenotype channels in the order the cell table names "
        "them, separated by commas, matched against the channel tokens of the "
        "phenotype file names. Each becomes the channel part of its intensity "
        "columns, so nucleus_dapi_mean_intensity is DAPI. On the reference "
        "plate GFP is tubulin, A594 is gamma-H2AX and AF750 is phalloidin. "
        "Default 'DAPI,GFP,A594,AF750'. Alpha.",
    "ops_ph_cell_channel":
        "(str) - Which phenotype channel outlines the cells; DAPI is added as "
        "the second channel. A cytoskeletal stain that fills the cell gives "
        "whole cells, a membrane-only stain gives rims. Default 'AF750', "
        "phalloidin on the reference plate. Alpha.",
    "ops_ph_nucleus_model":
        "(str) - The Cellpose model that segments phenotype nuclei on DAPI. "
        "'cpsam' runs the stock weights ops_cellpose_model names; any other name "
        "is loaded as that model. Default 'cpsam'. Alpha.",
    "ops_ph_cell_model":
        "(str) - The Cellpose model that segments phenotype cells on the cell "
        "channel plus DAPI. The same name as the nucleus model loads the "
        "model once. Default 'cpsam'. Alpha.",
    "ops_ph_nucleus_diameter":
        "(float or None) - Expected nucleus diameter in full-resolution "
        "phenotype pixels. Set, the field is rescaled so it becomes the size "
        "the model expects; empty lets the model decide. Default None. Alpha.",
    "ops_ph_cell_diameter":
        "(float or None) - Expected cell diameter in full-resolution "
        "phenotype pixels, as for the nucleus diameter. Default None. Alpha.",
    "ops_ph_downsample":
        "(int) - Segment the phenotype cells on the field block-averaged by "
        "this factor, then scale the masks back up; the nuclei follow it while "
        "ops_ph_nucleus_downsample is 'same'. 1 is full resolution, with no "
        "resizing when the diameters are empty; 2 costs a quarter of the "
        "time, and settings files saved before schema 978 keep it; 4 is "
        "about the sequencing resolution. Diameters stay in full-resolution "
        "pixels, and measurement always uses the full-resolution pixels. "
        "Default 1. Alpha.",
    "ops_ph_nucleus_downsample":
        "(int or str) - Segment the phenotype nuclei on the field "
        "block-averaged by this factor instead of ops_ph_downsample, then "
        "scale the masks back up, so nuclei and cells can differ. 1 is full "
        "resolution, where a set nucleus diameter makes Cellpose rescale the "
        "field itself. 'same' uses ops_ph_downsample, as settings files "
        "saved before schema 978 do. Diameters stay in full-resolution "
        "pixels. Default 'same'. Alpha.",
    "ops_ph_spanning_merge":
        "(str) - How a nucleus that lies in several cells is paired. "
        "'best_parent': each nucleus goes to the cell it overlaps most; no "
        "cell is fused. 'merge': the old behaviour of schemas 959 to 975, "
        "kept to replay them: it fuses cells, even cells that hold their own "
        "nuclei, and erases the nucleus in the others at 90 percent. "
        "'merge_safe': never fuses cells with their own nucleus, merges only "
        "pieces without one, and counts the 90 percent over in-cell pixels. "
        "Default 'best_parent'. Alpha.",
    "ops_ph_segment_flatfield":
        "(bool) - Find more cells near the field edge: divide the DNA and cell "
        "channels by the plate's flat-field maps before segmenting. On LaC024E "
        "A1 this kept 62 of 78 edge nuclei that raw pixels lost. Uses the maps "
        "in ops_flatfield_maps or, when it is empty, maps the run builds first "
        "(ops_flatfield_build). With a maps folder that lacks a map the fields "
        "are segmented raw. Measurement is unchanged. Default True; settings files saved "
        "before schema 974 keep False.",
    "ops_ph_tile_batch":
        "(int) - How many 256-pixel tiles Cellpose passes through the "
        "network at once when it segments phenotype nuclei, cells, pathogens "
        "and organelles. 0 follows the shared VRAM-aware mask_eval_batch_size "
        "(default auto_vram). The tile batch can move "
        "a few mask pixels, so set it to keep a run identical to an earlier "
        "one. Settings files from before this setting get 8, the value the "
        "phenotype path always used. Default 0. Alpha.",
    "ops_ph_sites":
        "(str or None) - Restrict the phenotype phases to these sites, as "
        "'520-525,555'. Used for a pilot on part of a well; empty runs every "
        "placed field. Default None. Alpha.",
    "ops_feature_screen_old":
        '(str or None) - The per-cell table of the existing features for the ops_feature_screen phase, parquet or CSV, already normalised against the control cells (robust z or TVN). The screen measures what the new table adds beyond these columns. Default None. Alpha.',
    "ops_feature_screen_new":
        '(str or None) - The per-cell table of the candidate features, normalised the same way as the old table and joined to it on the cell ID columns. Every numeric column is screened on its own and in its families. Default None. Alpha.',
    "ops_feature_screen_cells":
        '(str or None) - A per-cell table with the gene, guide, well and site of each cell, when the feature tables do not carry them. Empty reads them from the old table. Default None. Alpha.',
    "ops_feature_screen_id_columns":
        "(str or None) - The columns that identify a cell in every table, comma separated, such as 'plate,well,site,label'. Empty uses those of plate, well, site and label that all the tables have. Default None. Alpha.",
    "ops_feature_screen_label":
        "(str) - The column naming each cell's gene. Every gene that starts with ops_control_prefix counts as one control gene. Default 'gene'. Alpha.",
    "ops_feature_screen_guide":
        "(str) - The column naming each cell's guide, used for the guide-replicated estimate: a cell is predicted by the other guides of its gene. Default 'sgRNA'. Alpha.",
    "ops_feature_screen_families":
        '(str, dict or None) - Families of new columns screened together as blocks: a dict, a JSON file of family to columns, or a CSV with column and family. The family all_new is always added. Empty tests single columns and all_new only. Default None. Alpha.',
    "ops_feature_screen_permutations":
        '(int) - How many times the gene labels are shuffled within each well for the null. The corrected estimate is the observed value minus the null mean. More permutations give a steadier null and take longer. Default 500. Alpha.',
    "ops_feature_screen_perm_unit":
        "(str) - What the null shuffles: 'guide' moves whole guides between genes within a well, so a guide's cells stay together; 'field' moves gene-by-field groups of cells; 'cell' shuffles single cells, which finds information in pure noise because a guide's cells share more than their gene. Default 'guide'. Alpha.",
    "ops_feature_screen_seed":
        '(int) - The seed of the permutations and of the guide null, so a rerun gives the same table. Default 0. Alpha.',
    "ops_feature_screen_ridge":
        '(float) - A small value added to the diagonal of every conditioning block, times the mean feature variance, so duplicate or constant columns do not break the screen. Larger values smooth more. Default 1e-6. Alpha.',
    "ops_feature_screen_greedy_threshold":
        '(float) - Greedy selection adds families, or columns, while the next one adds more than this many bits beyond the null mean and more than its own null spread. 0 stops at the null level. Default 0. Alpha.',
    "ops_feature_screen_mlp":
        '(bool) - Also train a small network to predict the gene from the old features and from old plus new, and report the held-out cross-entropy gain in nats, a lower bound on the added information that also sees nonlinear signal. Slower. Default False. Alpha.',
    "ops_feature_screen_device":
        "(str) - Where the screen runs: 'auto' uses the graphics card when there is one, 'cpu' the processor with the same maths, or a torch device such as 'cuda:0'. Results agree to rounding. Default 'auto'. Alpha.",
    "ops_feature_screen_dst":
        '(str or None) - The folder for feature_information.csv, its chart and its summary. Empty writes them to ops_feature_screen under dst_root. Default None. Alpha.',
    "ops_ph_texture":
        "(bool) - Add the GLCM homogeneity texture block to every channel of "
        "every compartment. It adds about ten percent to measurement time. "
        "Default True. Alpha.",
    "ops_ph_pathogen_channel":
        "(str or None) - The phenotype channel to find pathogens in, by its "
        "name in ops_ph_channels, as pathogen_channel is in Mask Generation. "
        "Set, each field's pathogens are segmented with Cellpose and every "
        "cell gains cell_pathogen_ columns: how many pathogens it holds, "
        "their area and share of the cell, their shape, and their mean "
        "intensity in each channel. They reach the gene profiles and "
        "clusters like the cell's own features. Empty finds none. Default "
        "None. Alpha.",
    "ops_ph_pathogen_model":
        "(str) - The Cellpose model that segments the pathogens: 'cpsam', a "
        "model from the model zoo or a model file, as pathogen_model is in "
        "Mask Generation. Default 'cpsam'. Alpha.",
    "ops_ph_pathogen_diameter":
        "(float or None) - Expected pathogen diameter in full-resolution "
        "phenotype pixels; empty lets the model decide. Pathogens are "
        "segmented at full resolution. Default None. Alpha.",
    "ops_ph_pathogen_min_area":
        "(int) - Pathogens smaller than this many pixels are dropped before "
        "they are counted and measured, which removes debris and noise "
        "specks; 0 keeps all. Default 0. Alpha.",
    "ops_ph_organelle_channel":
        "(str or None) - The phenotype channel to find organelles in, by its "
        "name in ops_ph_channels, as organelle_channel is in Mask "
        "Generation. Set, each field's organelles are segmented and every "
        "cell gains cell_organelle_ columns: how many it holds, their area "
        "and share of the cell, their shape, and their mean intensity in "
        "each channel. They reach the gene profiles and clusters. Empty "
        "finds none. Default None. Alpha.",
    "ops_ph_organelle_morphology":
        "(str) - What the organelles look like, as in Mask Generation: "
        "'spots' (vesicles, droplets), 'network' (mitochondria, ER), "
        "'irregular' (Golgi, lysosomes) or 'ring' (endosomes). Default "
        "'spots'. Alpha.",
    "ops_ph_organelle_method":
        "(str) - How the organelles are found, as in Mask Generation: "
        "'otsu' or 'adaptive' thresholds for every morphology, 'log' and "
        "'dog' for spots and rings, 'ridge' and 'hysteresis' for networks, "
        "or 'cellpose' with ops_ph_organelle_model. Default 'otsu'. Alpha.",
    "ops_ph_organelle_model":
        "(str) - The Cellpose model for the 'cellpose' organelle method: "
        "'cpsam', a model from the model zoo or a model file. Default "
        "'cpsam'. Alpha.",
    "ops_ph_organelle_diameter":
        "(float or None) - Expected organelle diameter in full-resolution "
        "phenotype pixels for the 'cellpose' method; empty lets the model "
        "decide. Default None. Alpha.",
    "ops_ph_organelle_min_area":
        "(int) - Organelles smaller than this many pixels are dropped. "
        "Default 10, as in Mask Generation. Alpha.",
    "ops_ph_zernike":
        "(bool) - Also measure the Zernike moments of degree 8 of the cell "
        "and the nucleus (zernike_0 to zernike_24, 50 columns), as spaCR's "
        "Measure does with mahotas. They describe the shape of each object "
        "and slow measurement. Needs spacr[zernike]. Default False. Alpha.",
    "ops_ph_profile_features":
        "(str, list or None) - Add the same per-object measurements as Measure to the nucleus, cell and cytoplasm. 'profiling' selects fast profiling families; ops_ph_profile_optional_families adds slow families. 'all' includes every profiling family, not the measurement blocks. Lists also accept coloc_block (Pearson, Manders and overlap), legacy_radial (six radial bins), cytoskeleton (bright ridges) and filaments (length and density of lines), both in ops_ph_cytoskeleton_channels, and foci (count, area share and contrast of spots). Empty measures exactly as before. Default None. Alpha.",
    "ops_ph_cytoskeleton_channels":
        "(str, list or None) - Image channel indices or names from ops_ph_channels for the cell-only cytoskeleton and filaments blocks in ops_ph_profile_features, which no preset selects. The cytoskeleton block marks pixels brighter than their surroundings: it misses most stress fibres and does not resolve single microtubules at 20X, so skeleton_length is not a filament length; filaments finds lines with a ridge filter. None measures every channel when one of the two is selected; otherwise this setting has no effect. Default None. Alpha.",
    "ops_ph_profile_optional_families":
        "(bool, str, list or None) - The slow families that 'profiling' in "
        "ops_ph_profile_features also measures, as Measure's "
        "profile_optional_families: texture_gabor, colocalisation, "
        "colocalisation_extra, colocalisation_costes and granularity. "
        "Together they cost several times the rest of 'profiling' "
        "(granularity alone about 58,900 CPU seconds per 100,000 cells). "
        "True or 'all' adds all five, which reproduces Brieflow's full set;"
        " names pick them one by one. Settings files saved before this "
        "setting keep texture_gabor, colocalisation and "
        "colocalisation_extra. Default None. Alpha.",
    "ops_ph_granularity_subsample":
        "(float) - Sieve the field scaled by this factor for the "
        "granularity family, as CellProfiler's image sample size. 0.25, "
        "CellProfiler's default, is about 16 times faster than 1.0, which "
        "sieves every pixel. Only read when granularity is measured. "
        "Default 1.0. Alpha.",
    "foci_tophat_radius_um":
        "(float) - Radius, in micrometres, of the disc of the white top-hat "
        "that the foci family of profile_features and ops_ph_profile_features "
        "applies first. Structures wider than the disc are removed. "
        "pixel_size_um turns it into whole pixels, at least 1. "
        "foci_tophat_radius_px, when set, is used instead. Read by Measure "
        "and OPS. Default 1.0625, which is 5 pixels of 0.2125 um. Alpha.",
    "foci_sigma_um":
        "(float) - Sigma, in micrometres, of the Laplacian of Gaussian of the "
        "foci family. Spots of about this sigma respond most; spots closer "
        "than about three sigma count as one. pixel_size_um turns it into "
        "pixels. foci_sigma_px, when set, is used instead. Read by Measure "
        "and OPS. Default 0.31875, which is 1.5 pixels of 0.2125 um. Alpha.",
    "foci_tophat_radius_px":
        "(int or None) - foci_tophat_radius_um in pixels, for images without "
        "a known pixel size. A set value is used instead of the length in "
        "micrometres and must be set again for another magnification. "
        "Default None. Alpha.",
    "foci_sigma_px":
        "(float or None) - foci_sigma_um in pixels, for images without a "
        "known pixel size. A set value is used instead of the length in "
        "micrometres and must be set again for another magnification. "
        "Default None. Alpha.",
    "foci_threshold":
        "(float) - Robust standard deviations (1.4826 times the median "
        "absolute deviation) by which a focus must exceed the median response "
        "of its own object. Higher values count fewer foci. The value has no "
        "unit, but the response depends on the top-hat radius and the "
        "sigma, so it must be checked again when they change or the "
        "magnification differs. Read by Measure and OPS. Default 6. Alpha.",
    "ops_ph_granularity_prefilter":
        "(str) - Subsampling of the field for the granularity family, as "
        "Measure's profile_granularity_prefilter. 'none' reads single "
        "points, as CellProfiler. 'smooth' averages the pixels between the "
        "points first. Only read when ops_ph_granularity_subsample is below "
        "1. Default 'none'. Alpha.",
    "ops_ph_feature_definitions":
        "(int) - Definitions of the phenotype features, as "
        "feature_definitions in Measure. 2: corrected entropy, mode, skeleton and "
        "homogeneity; the outside family writes the cytoplasm pixels at "
        "most 5 pixels inside the cell border (cytoplasm_..._inside_) in "
        "place of a cytoplasm outside ring. 1: the definitions before "
        "settings schema 1254. The value is written to every cell row; "
        "wells with different values are not aggregated together. Settings "
        "files saved before schema 1254 keep 1. Default 2. Alpha.",
    "ops_ph_profile_outside_rule":
        "(str) - Which pixels the ring of the outside profiling family "
        "keeps. 'object': the cell ring (and the cytoplasm ring of "
        "ops_ph_feature_definitions 1) keeps only background, the nucleus ring keeps the neighbouring nuclei too, as "
        "the outside ring of Measure, so a nucleus_..._outside_ column means "
        "the same in Measure and OPS. 'background': every ring keeps only "
        "pixels outside every object of its own mask, as before settings "
        "schema 965. Default 'object'. Alpha.",
    "ops_ph_nucleus_fragment_merge":
        "(str) - 'rule' merges the nucleus pieces inside one cell that "
        "look like one nucleus cut in two, so the nucleus features "
        "describe the whole nucleus. Pieces merge pair by pair, the most "
        "solid passing pair first, each re-tested against the merged "
        "nucleus; nothing joins by a chain. Pieces that fail are both "
        "kept and the cell is flagged binucleate. A merged nucleus keeps "
        "its lowest piece label. A second nucleus gets its own key, empty"
        " cell columns and its cell in cell_label; pieces are listed in "
        "ops_nucleus_fragments_<well>.parquet. 'off' pairs as before. "
        "Default 'off'. Alpha.",
    "ops_ph_nucleus_fragment_max_gap_px":
        "(float) - Wider lets ops_ph_nucleus_fragment_merge join pieces "
        "that do not touch, but starts joining two separate nuclei: the "
        "widest background gap, in pixels, between two pieces it may "
        "still join. 0 joins only touching pieces. Only read when "
        "ops_ph_nucleus_fragment_merge is 'rule'. Provisional (paper "
        "session, labels pending review). Default 2.0. Alpha.",
    "ops_ph_nucleus_fragment_min_solidity":
        "(float) - Lower joins more pairs, including two real nuclei side"
        " by side, which is what lowered the precision of the first "
        "build: the least solidity (area over the area of the convex "
        "hull) the union of two nucleus pieces needs for "
        "ops_ph_nucleus_fragment_merge to join them. The strongest single"
        " test on provisional labels (AUC 0.83). Only read when "
        "ops_ph_nucleus_fragment_merge is 'rule'. Provisional (paper "
        "session, labels pending review). Default 0.94. Alpha.",
    "ops_ph_nucleus_fragment_max_dip":
        "(float or None) - Set, it refuses two pieces with a dark line "
        "between them; higher joins more pairs: the deepest dip of the raw"
        " DAPI along the line joining the two piece centres, as 1 - "
        "lowest pixel / median of the pieces, for "
        "ops_ph_nucleus_fragment_merge to join them. The single-pixel "
        "minimum is noisy; the paper session retunes it. Only read when "
        "ops_ph_nucleus_fragment_merge is 'rule'. Default None (off). "
        "Alpha.",
    "ops_ph_nucleus_fragment_min_contact_px":
        "(float) - Higher refuses two pieces that touch only at a corner,"
        " as two neighbouring nuclei do, while a cut nucleus touches "
        "along the cut: the least number of pixels of the smaller piece "
        "touching the other (4-connected) for "
        "ops_ph_nucleus_fragment_merge to join them (AUC 0.80 on "
        "provisional labels). 0 turns the test off. Only read when "
        "ops_ph_nucleus_fragment_merge is 'rule'. Default 0 (off). Alpha.",
    "ops_ph_nucleus_fragment_max_valley_dip":
        "(float or None) - Set, it refuses two pieces with a darker band "
        "between them, less noisy than the raw dip: the DAPI is smoothed "
        "by a 3 x 3 mean and sampled once per pixel along the line "
        "joining the piece centres; valley = lowest sample / mean of the "
        "first 3 and last 3, and 1 - valley must be at most this value "
        "for ops_ph_nucleus_fragment_merge to join them (AUC 0.74). Only "
        "read when ops_ph_nucleus_fragment_merge is 'rule'. Default 0.30 "
        "(the paper evaluation value; None turns it off). Alpha.",
    "ops_ph_nucleus_fragment_max_area_rel":
        "(float or None) - Set, it refuses to merge two pieces whose "
        "union is too large for one nucleus: the most the combined area "
        "may be, as a multiple of the median nucleus area of the field, "
        "for ops_ph_nucleus_fragment_merge to join them. 2.5 is the tuned"
        " value, but it added nothing on the labelled sample. Only "
        "read when ops_ph_nucleus_fragment_merge is 'rule'. Default None "
        "(off). Alpha.",
    "ops_ph_cellless_nuclei":
        "(str) - 'nearest_cell' gives a nucleus outside every cell to the"
        " nearest cell within ops_ph_cellless_nucleus_max_distance_px: "
        "the cell grows over the nucleus and over the shortest line "
        "between them, so it stays one connected object, and the nucleus "
        "is genotyped and measured with it. 'nucleus_only' keeps it as a "
        "nucleus without a cell, keyed after the paired nuclei, with "
        "has_cell False and empty cell and cytoplasm columns. 'grow' "
        "draws a cell around a nucleus that has none, into free bright "
        "cell stain, at most a median cell radius. 'drop' pairs as before. Default 'drop'. Alpha.",
    "ops_ph_cellless_nucleus_max_distance_px":
        "(float) - Farther gives more nuclei a cell but can give one to "
        "the wrong cell: the farthest, in pixels, a nucleus outside every"
        " cell may lie from a cell for ops_ph_cellless_nuclei "
        "'nearest_cell' to give it to that cell; 1 is touching. Nuclei "
        "farther away stay without a cell. Only read when "
        "ops_ph_cellless_nuclei is 'nearest_cell'. Default 5.0. Alpha.",
    "ops_ph_cellless_grow_min_nucleus_px":
        "(float) - Smaller nuclei are left without a cell: the fewest pixels a nucleus outside every cell may have for ops_ph_cellless_nuclei 'grow' to draw a cell around it. Smaller ones are probably debris and are listed in the pairing record as too_small. Pixels are counted as for ops_ph_merge_small_nuclei_px. Only read when ops_ph_cellless_nuclei is 'grow'. Default 200. Alpha.",
    "ops_ph_shared_cell_split":
        "(str) - 'watershed' splits a cell with two or more nuclei of at "
        "least ops_ph_shared_cell_split_min_nucleus_px pixels, so each gets "
        "its own cell. 'evidence' keeps a cut only between distinct nuclei: a"
        " nucleus-stain valley between them, centroids at least the field "
        "median nuclear diameter apart, and a cut crossing no nucleus; "
        "otherwise the cell stays whole and is listed as "
        "binucleate_or_lobed_kept. 'evidence_cellprob' also needs the cell "
        "model's probability to dip at least 1 logit along the cut; a field "
        "paired from stored masks uses the stain alone. Default 'off'. Alpha.",
    "ops_ph_shared_cell_split_min_nucleus_px":
        "(float) - Smaller nuclei stay in the cell without a part of their own: the fewest pixels a nucleus needs for ops_ph_shared_cell_split to give it its own cell. Smaller ones are probably fragments and are listed in the pairing record as below_min_nucleus_px. Only read when ops_ph_shared_cell_split is not 'off'. Default 200. Alpha.",
    "ops_ph_extra_nuclei":
        "(str) - What happens to a cell with several nuclei. Every mode "
        "gives one row per cell and the number of nuclei in n_nuclei. "
        "'drop_exclude': the largest nucleus is measured; no nucleus counts "
        "as cytoplasm. 'merge': all nuclei are measured as one; none counts "
        "as cytoplasm. 'keep_all': as 'drop_exclude', and nucleus_ids and "
        "nucleus_area_total describe all nuclei. 'drop': the largest "
        "nucleus is measured; the pixels of the others count as cytoplasm "
        "and raise its nuclear stain. Default 'drop_exclude'; settings "
        "files saved before schema 1173 keep 'drop'. Alpha.",
    "ops_ph_merge_small_nuclei_px":
        "(float) - Larger merges bigger pieces: a nucleus smaller than "
        "this many pixels is merged into the touching nucleus of the "
        "same cell before pairing, so a fragment no longer becomes a "
        "cell of its own or is dropped. A piece touching no nucleus of "
        "its cell is kept. The large-site preset runs the same merge "
        "(before seeding, when cells grow from nuclei). Replayable from"
        " stored raw masks. 300 suits full-resolution masks. Default 0 "
        "(off). Alpha.",
    "ops_drop_failed_fields":
        "(bool) - Leave out the cells of fields that did not register. The "
        "merge phase compares each field's link rate with the rate an "
        "unrelated field would reach by chance; a field whose alignment "
        "re-solve failed and which links under three times chance, or which "
        "links under twice chance, is dropped from the aggregate and listed "
        "with its reason in dropped_fields_<plate>.csv. Default False. "
        "Alpha.",
    "ops_failed_field_links":
        "(str) - What a phenotype field whose alignment to the sequencing "
        "nuclei failed contributes. A field fails when its alignment "
        "re-solve failed and its link rate is below 3 times the chance rate, "
        "or when its link rate is below 2 times the chance rate. 'keep': its "
        "cells are linked to the nuclei within ops_merge_threshold of the "
        "predicted position and may own a cell. 'drop': its cells get no "
        "link and own no cell; a copy in another field can own it. "
        "The merge report lists the fields, counts and reasons under "
        "failed_alignment. Not applied with ops_layout 'cpg_cropped'. "
        "Default 'keep'. Alpha.",
    "ops_drop_nonfinite_rows":
        "(bool) - Leave out cells with more than 1 % of their features "
        "missing or infinite, as Brieflow does. The aggregate report says "
        "how many cells this drops. Default False. Alpha.",
    "ops_ph_funk_features":
        "(bool) - Also measure Funk et al. 2022's features: the mass "
        "displacement of every channel and the correlation of every channel "
        "pair in the nucleus and the cell, and the form factor of both, as "
        "their OpticalPooledScreens code defines them. Adds about 30 "
        "columns. Default False. Alpha.",
    "ops_flatfield":
        "(str) - Correct the uneven illumination of the phenotype fields. "
        "'none' measures the pixels as acquired. 'analytic' corrects the "
        "measured intensity features from each cell's mean flat-field gain "
        "(phase ph_masks), in about a minute per plate. 'exact' divides "
        "every pixel before measuring, so it needs the raw images again. "
        "Default 'exact'; settings files saved before item 1006 keep 'none'. "
        "Alpha.",
    "ops_profile_cell_state":
        "(str, list or None) - Which cells the profile phase profiles. "
        "'interphase_rule' drops the cells the stored DNA rule calls mitotic, "
        "as before. 'interphase_classifier' and 'mitotic_classifier' use the "
        "trained classifier of ops_mitotic_model; 'all' keeps every cell. A "
        "list runs the whole recipe once per state, writing "
        "genes_<state>.parquet, guides_<state>.parquet and metrics per state. "
        "Default None ('interphase_rule', interphase cells only; 'all' adds "
        "the mitotic cells, which changed no score in the 1167 comparison). "
        "Alpha.",
    "ops_profile_gene_universe":
        "(str, list or None) - Genes kept, in this order, before the profile "
        "weighting: a table with a gene column, a JSON list or a list. "
        "Control rows are always kept. Default None (every gene). Alpha.",
    "ops_mitotic_index_test":
        "(bool) - In the profile phase, call every genotyped cell with "
        "ops_mitotic_model and test each gene's share of mitotic cells "
        "against the pooled non-targeting cells (exact binomial, BH). "
        "Non-targeting guides are scored the same way as the control. "
        "Default False. Alpha.",
    "ops_mitotic_index_min_cells":
        "(int) - Genes with fewer cells are left out of the agreement with "
        "the published mitotic index. Default 50. Alpha.",
    "ops_mitotic_index_reference":
        "(str or None) - A published gene table with per-guide mitotic and "
        "interphase cell counts (sgRNA_<k>_mitotic_cells), such as Funk et "
        "al. 2022's; its per-gene index is compared by Spearman rho with a "
        "200-shuffle control. Default None. Alpha.",
    "ops_scoring_inputs":
        "(dict or None) - The analyses phase score compares, as {name: "
        "{'genes': gene profile table, 'guides': guide profile table, "
        "'clusters': gene-to-cluster table}}; give what each analysis has. "
        "Activity needs guides; consistency and EFAAR need a profile per "
        "gene or clusters. What cannot be scored is listed in scorable.csv. "
        "Default None. Alpha.",
    "ops_scoring_genes":
        "(str, list or None) - The genes every analysis is scored on, as a "
        "table with a gene column or a list. Empty takes the genes all "
        "inputs share. Default None. Alpha.",
    "ops_scoring_null_size":
        "(int) - Permutations of the copairs null. Smaller is faster but "
        "cannot reach small p-values (the smallest is 1/(n+1)). Default "
        "10000. Alpha.",
    "ops_scoring_min_complex":
        "(int) - REPORT-half CORUM complexes with fewer shared genes are not "
        "scored. Higher keeps only large complexes, which are retrieved more readily but are fewer. Default 3. Alpha.",
    "ops_scoring_references":
        "(list) - Partner references of the per-gene retrieval mAP; each "
        "adds its own rows to every table. Use the REPORT halves so no "
        "tuning was done on the scored pairs. Default "
        "['CORUM@REPORT', 'STRING>=0.7@REPORT']. Alpha.",
    "ops_scoring_cluster_jitter":
        "(float) - Noise added to one-hot cluster rows for copairs so ties "
        "are broken at random; scores are averaged over the cluster seeds. "
        "EFAAR uses exact one-hot rows. Default 0.001. Alpha.",
    "ops_scoring_cluster_seeds":
        "(list) - Seeds of the cluster-row noise; the cluster scores are "
        "averaged over them, so more seeds give steadier cluster mAP at more "
        "run time. Default [0, 1, 2]. Alpha.",
    "ops_scoring_figures":
        "(bool) - Draw the profile and cluster figures (bars with jittered "
        "points and Holm-corrected tests). False writes the tables only. "
        "Default True. Alpha.",
    "ops_scoring_metrics":
        "(list or None) - What phase score computes. Empty runs activity, "
        "consistency and EFAAR (copairs and EFAAR, all three together). "
        "Add 'corum_within_r', 'string_auprc' or 'hits_mw_ztpm' for the "
        "PERISCOPE-style benchmarks; a list of only those skips copairs and "
        "EFAAR. Default None. Alpha.",
    "ops_scoring_corum_file":
        "(str or None) - The CORUM complex file (humanComplexes.txt) of "
        "corum_within_r; its hash is recorded with the results. Default "
        "None. Alpha.",
    "ops_scoring_string_file":
        "(str or None) - The STRING link table (protein1, protein2, "
        "combined_score) of string_auprc; its hash is recorded. Default "
        "None. Alpha.",
    "ops_scoring_string_thresholds":
        "(list) - STRING confidences; links at or above each are that "
        "threshold's true pairs. Higher thresholds keep fewer, surer links. "
        "Default [0.4, 0.7, 0.9]. Alpha.",
    "ops_scoring_corum_coverage":
        "(float) - A CORUM complex counts when more than this share of its "
        "subunits are scored genes, as in PERISCOPE. Default 0.333. Alpha.",
    "ops_scoring_pca_variance":
        "(float or None) - Gene profiles are reduced to the principal "
        "components closest to this share of variance before r and cosine "
        "are taken, as in PERISCOPE; empty uses the features. Default 0.9. "
        "Alpha.",
    "ops_scoring_benchmark_genes":
        "(str or list) - The genes of corum_within_r and string_auprc: "
        "'all' (the genes every input shares), 'hits' (each input's own "
        "hits at the strictest FDR level, the published rule), or a gene "
        "table or list. Default 'all'. Alpha.",
    "ops_scoring_benchmark_seed":
        "(int) - Seed of the random-pair and shuffled-label controls of the "
        "benchmarks; another seed draws other random pairs and labels, the "
        "observed rows do not change. Default 0. Alpha.",
    "ops_hits_feature_p":
        "(float) - A feature counts toward a gene's hit score when its "
        "Mann-Whitney p against the non-targeting rows is below this. "
        "Default 0.001. Alpha.",
    "ops_hits_fdr":
        "(list) - FDR levels of the zero-TPM null; each gives its own hit "
        "list. Default [0.05, 0.01]. Alpha.",
    "ops_hits_expression_table":
        "(str or None) - Expression table (Gene plus one column per cell "
        "line, DepMap log2(TPM+1)) or the expression summary JSON; genes at "
        "0 are the hit null. Needed for hits_mw_ztpm. Default None. Alpha.",
    "ops_hits_cell_line":
        "(str or None) - The expression table's column for the screened "
        "cell line, e.g. 'A549'; another line changes which genes count as "
        "unexpressed, so the null and every threshold change. Default None. "
        "Alpha.",
    "ops_hits_compartments":
        "(str or dict) - How features map to compartments for the "
        "compartment-specific hits: 'periscope' (Mito, ConA, WGA, DAPI, "
        "Phalloidin by name) or {compartment: name part}. Default "
        "'periscope'. Alpha.",
    "ops_hits_min_cells":
        "(int) - Genes with fewer cells are left out when the hits are "
        "compared with a published list. Default 20. Alpha.",
    "ops_hits_reference_list":
        "(str, list or None) - A published hit list to compare with, as a "
        "table path (path::sheet for a workbook sheet) or a list of them. "
        "Default None. Alpha.",
    "ops_flatfield_nuclear_channel":
        "(str or None) - The DNA channel the nuclear-median flat-field map "
        "corrects, as named in ops_ph_channels. Phases flat_nuclear and "
        "flat_validate need it. Default None. Alpha.",
    "ops_flatfield_nuclei":
        "(str, dict or None) - A per-nucleus table (well, site, label, "
        "nucleus_cy, nucleus_cx and the nuclear mean of the channel, no flat "
        "applied), a folder of them, or {plate: path}. Empty joins the run's "
        "own mask-pass and phenotype cell tables in dst_root. Default None. "
        "Alpha.",
    "ops_flatfield_dark":
        "(number, dict or None) - The camera offset b of the DNA channel, or "
        "{plate: offset}. It is subtracted before the fit and added back on "
        "correction. Empty takes the offset recorded in the "
        "ops_flatfield_maps folder; with neither the build refuses rather "
        "than use 0. Default None. Alpha.",
    "ops_flatfield_nuclear_maps":
        "(str or None) - Where the nuclear maps are written, one new folder "
        "per plate holding the map, its JSON record and the plate's other "
        "channel maps copied unchanged. Empty uses "
        "<dst_root>/flatfield_nuclear. Default None. Alpha.",
    "ops_flatfield_block_px":
        "(int) - Field pixels per map cell. Each cell takes the median of "
        "the nuclei whose centroid falls in it. Default 16. Alpha.",
    "ops_flatfield_fit":
        "(str) - How the cell medians become a smooth map. "
        "'local_quadratic_log' fits a weighted quadratic to the log of "
        "(median - offset) around every cell, which follows a steep corner "
        "fall. 'gaussian' and 'local_linear' smooth more and leave the "
        "corners too dim; they are kept for comparison. Default "
        "'local_quadratic_log'. Alpha.",
    "ops_flatfield_sigma_px":
        "(float) - Width, in field pixels, of the Gaussian weight of the "
        "local fit. Wider is smoother but cannot follow the corner fall. "
        "Default 32 (2 map cells). Alpha.",
    "ops_flatfield_ridge":
        "(float or None) - Added to each local fit's equations so empty "
        "corners stay solvable. Empty takes 1e-6 for the quadratic and 1e-9 "
        "for the plane. Default None. Alpha.",
    "ops_flatfield_floor":
        "(float) - The smallest map value, so no pixel is multiplied by more "
        "than 1/floor. Default 0.10. Alpha.",
    "ops_flatfield_centre_cells":
        "(int) - The edge, in map cells, of the central square the map is "
        "scaled to 1 on. Default 18. Alpha.",
    "ops_flatfield_lookup":
        "(str) - How the map is read at field pixels, recorded with it. "
        "'block_centre' puts each map cell at the centre of the block it "
        "was measured on. 'zoom_endpoints' stretches the map to the field "
        "edges, which places corner cells up to 8 px too far out; maps "
        "built before this option are read that way. Empty: "
        "'zoom_endpoints' for maps a run builds itself, else 'block_centre'. "
        "Default None. Alpha.",
    "ops_flatfield_map_grid":
        "(str) - Where the fit is evaluated. 'block_centre' at each cell's "
        "centre. 'lookup' at the positions the zoom lookup reads, which rebuilds identical reference maps. Empty: 'lookup' "
        "for maps a run builds itself, else 'block_centre'. Default None. "
        "Alpha.",
    "ops_flatfield_centre_offset":
        "(float) - Field-pixel offset of a block's centre from its first "
        "pixel: 8 is the convention the reference maps use, 7.5 the middle "
        "of a 16-pixel block. Default 8. Alpha.",
    "ops_flatfield_field_px":
        "(int or None) - Field size in pixels along each axis. Empty takes "
        "the image size for maps a run builds itself, else the largest "
        "nucleus centroid rounded up to whole blocks. Default "
        "None. Alpha.",
    "ops_flatfield_min_objects":
        "(int) - The objects a block of a map must rest on. A block with "
        "fewer takes the value of the nearest well-supported block instead of "
        "an extrapolated one, as in the corner of a field where few cells "
        "are found. Objects on one side of the block only count for less. The "
        "default is at least the count that gave +-5 % in every channel "
        "measured on two plates. A map from few "
        "fields needs less: a quarter of what the block would have in an "
        "evenly filled field. The map record lists the replaced blocks, and "
        "cells centred in one have flatfield_replaced set. 0 keeps every "
        f"block as fitted. Default {FLAT_MIN_OBJECTS}. Alpha.",
    "ops_flatfield_holdout_fields":
        "(str, list, dict or None) - Fields left out of the map and used to "
        "check it, as well:site, or {plate: list}. Empty draws "
        "ops_flatfield_holdout_n fields, the same number per well; maps a run "
        "builds itself draw them for the DNA map only. Default None. Alpha.",
    "ops_flatfield_holdout_n":
        "(int) - How many fields to hold out when none are listed, split "
        "evenly over the wells. More gives tighter radial intervals and "
        "leaves fewer nuclei to build from. Default 24. Alpha.",
    "ops_flatfield_seed":
        "(int) - Seed of the held-out field draw and of the fields per well "
        "of maps a run builds itself; another seed takes other fields and so "
        "builds a slightly different map. Default 0. Alpha.",
    "ops_flatfield_holdout_images":
        "(str, dict or None) - Folder, or {plate: folder}, of the held-out "
        "fields' raw images of the DNA channel, one *<well>_<site>.npy each, "
        "for the exact re-measure of phase flat_validate. Default None. "
        "Alpha.",
    "ops_flatfield_holdout_masks":
        "(str, dict or None) - The run folder holding "
        "<well>/phenotype_masks/site-<n>.npz of the held-out fields. Empty "
        "uses dst_root. Default None. Alpha.",
    "ops_flatfield_compare_maps":
        "(dict or None) - More maps to check beside the new and the earlier "
        "one, as {name: path to .npy}, read by zoom. Default None. Alpha.",
    "ops_flatfield_radial_edges":
        "(list) - Ring edges, in pixels from the field centre, of the "
        "held-out radial table. Default [0, 500, 1000, 1400, 1600, 1800, "
        "1900, 2000, 2100]. Alpha.",
    "ops_flatfield_bootstrap":
        "(int) - Bootstraps over held-out fields for the 95 % intervals of "
        "the radial table. 0 skips them. Default 2000. Alpha.",
    "ops_flatfield_bootstrap_seed":
        "(int) - Seed of the field bootstraps of the radial intervals; it "
        "moves the interval ends, not the medians. Default 20261109. Alpha.",
    "ops_flatfield_min_bin_cells":
        "(int) - Rings with fewer held-out nuclei are left out of the "
        "largest-deviation score. Default 100. Alpha.",
    "ops_flatfield_maps":
        "(str or None) - The folder holding the plate's flat-field maps, "
        "flat_info.json and one flat_*_<channel>.npy per channel. Empty "
        "uses the flatfield folder in dst_root, which the run fills "
        "(ops_flatfield_build). Maps are never overwritten. Default None. "
        "Alpha.",
    "ops_flatfield_build":
        "(str) - Who builds the flat-field maps when ops_flatfield_maps is "
        "empty. 'auto': a run that corrects segments a sample of uncorrected "
        "fields from every well of the plate, fits one map per channel on "
        "those objects, then segments and measures corrected images; later "
        "runs on the same dst_root use the maps. 'phases': only the named "
        "phases ph_flatfield and ph_flatfield_objects build maps, from the "
        "wells run. Default 'auto'; settings files saved before schema 1177 "
        "keep 'phases'. Alpha.",
    "ops_flatfield_fields_per_well":
        "(str or int) - The fields of each well that the maps a run builds "
        "itself are fitted on: 'all', or a number drawn with "
        "ops_flatfield_seed. With 'all' the first run segments every field "
        "of the plate twice: once uncorrected for the maps, once corrected. "
        "A number is faster and its maps are noisier: on PERISCOPE CP257A "
        "34 of 81 fields per well differed from all by 1 to 3 percent "
        "(median), in places by 9 to 24. Default 'all'. Alpha.",
    "ops_flatfield_final_map":
        "(str) - What the maps that correct the intensities are fitted on "
        "when a run builds its own. 'sample': the fields of "
        "ops_flatfield_fields_per_well; one set of maps corrects "
        "segmentation and intensities. 'all_masks': with a number there, "
        "the maps of that sample only correct segmentation, every well is "
        "segmented once, and the final maps are fitted on all placed, "
        "segmented fields. A run then ends after segmentation until every "
        "well of the plate is segmented. Default 'sample'. Alpha.",
    "ops_flatfield_skip_wells":
        "(list, str or None) - Wells left out of the fit of the flat-field "
        "maps a run builds itself, such as a well that failed, as a list or "
        "'B2, C1'. The maps record names them. A skipped well is still "
        "corrected with the maps of the other wells. Maps already fitted do "
        "not change. Default None. Alpha.",
    "ops_flatfield_fields":
        "(int) - How many random fields (seed 0) the ph_flatfield phase "
        "builds the maps from. Fewer fields leave cells in the median; 204 "
        "built the Funk et al. plate maps. Default 204. Alpha.",
    "ops_flatfield_channel_fit":
        "(dict, str or None) - The flat-field fit of each phenotype channel, "
        "as {channel: fit}: 'nuclear_median' (the median raw intensity of the "
        "nuclei in each map cell), 'cytoplasm_median' (of the cytoplasm, at "
        "the cell centre), 'pixel_median' (the smoothed pixel median of the "
        "drawn fields) or 'polynomial' (that median, 4th-order polynomial). "
        "A channel not named takes 'nuclear_median' if it is DNA or in "
        "ops_flatfield_nuclear_stains, else 'cytoplasm_median', the most "
        "accurate maps on Funk plate A, built by ph_flatfield_objects after "
        "segmentation. 'legacy' gives the earlier maps. Default None. Alpha.",
    "ops_flatfield_nuclear_stains":
        "(list or None) - Channels other than DNA that stain the nucleus, "
        "such as a nuclear antibody; their flat-field map is the nuclear "
        "median unless ops_flatfield_channel_fit names them. Names not among "
        "the phenotype channels are ignored. Default ['A594'], the gammaH2AX "
        "stain of Funk et al. Alpha.",
    "ops_flatfield_object_fields":
        "(str or int) - The fields the nuclear- and cytoplasm-median maps are "
        "built from: 'all', every segmented field of the wells run, or "
        "ops_flatfield_fields_per_well for maps a run builds itself; a number, that many drawn with seed 0; or a JSON file of [well, "
        "site] pairs. More fields put more objects in each map cell, at one "
        "image and mask read per field. Default 'all'. Alpha.",
    "ops_flatfield_field_list":
        "(str or None) - A JSON file of [well, site] pairs to build the "
        "maps from instead of a random draw, such as the fields.json an "
        "earlier build wrote, to rebuild the same maps. Default None. "
        "Alpha.",
    "ops_ownership":
        "(str) - Which copy of a cell imaged in two overlapping fields is "
        "kept. 'closer_match' keeps the closer sequencing match; it is "
        "often the copy cut by the field's edge. 'a1b' "
        "keeps the copy from the field in which the sequencing nucleus "
        "lies deepest, and 'a1' the one whose phenotype nucleus does. Both "
        "also leave out cells that touch a field's edge, which needs the "
        "ph_masks phase. 'a1' and 'a1b' are deprecated: the owner field of "
        "a cell is decided by ops_cross_field_ownership, and with it on "
        "'closer_match' only pairs each sequencing nucleus with one cell. "
        "Default 'closer_match'. Alpha.",
    "ops_align_model":
        "(str) - How the merge phase aligns each phenotype field to the "
        "sequencing nuclei. 'tile_affine' re-solves one scale, rotation and"
        " shift per field, then fits one affine per field and one per "
        "sequencing tile the field covers, and moves each nucleus with its "
        "tile's affine; it needs the tile positions of the 'stitch' phase. "
        "On Funk et al. 2022 plates A-D it put 97.0-97.5 % of nuclei within"
        " 2 px of their sequencing nucleus instead of 94.7-95.8 %. "
        "'similarity' stops after the first step, the default before spaCR "
        "1.5.1.8; settings files saved before then keep it. Default "
        "'tile_affine'.",
    "ops_align_tile_min_nuclei":
        "(int) - The fewest phenotype nuclei a field must have in one "
        "sequencing tile for that tile to get its own affine; fewer keep "
        "the field's affine. Used with ops_align_model 'tile_affine'. "
        "Default 200.",
    "ops_align_match_radius":
        "(float) - How close, in sequencing pixels, a moved phenotype "
        "nucleus and a sequencing nucleus must be to pair while the "
        "'tile_affine' model is fitted. Default 3.",
    "ops_align_trim_passes":
        "(int) - How many times the 'tile_affine' model pairs the nuclei, "
        "drops pairs further apart than 3 x their median (at least 0.5 px) "
        "and re-fits. Default 3.",
    "ops_merge_threshold":
        "(float) - How far, in sequencing pixels, a phenotype nucleus may "
        "land from a sequencing nucleus after alignment and still be called "
        "the same cell. Wider merges more cells and more wrong ones, which "
        "give a phenotype the wrong guide. Default 4, under half a 10X "
        "nucleus diameter. Alpha.",
    "ops_merge_strategy":
        "(str) - Where the merge phase gets each phenotype field's "
        "alignment from. 'current' uses the placement of the phenotype "
        "phase, as before. 'tile' matches each field's cell pattern to the "
        "sequencing cells under it. 'stitch' builds both well mosaics and "
        "aligns them once, for sparse wells whose fields have too few "
        "cells for a pattern. 'auto' runs 'tile' and switches a well to "
        "'stitch' when too many of its fields are weak. Each well's choice "
        "and reason go to merge_strategy_report.csv. Default 'current'. "
        "Alpha.",
    "ops_merge_stitch_source":
        "(str) - Where the 'stitch' route places the tiles. 'metadata' uses"
        " each tile's stage position, from the images or from "
        "ops_merge_stage_positions. 'registered' uses the stitch and "
        "phenotype phases' placements. Default 'metadata'. Alpha.",
    "ops_merge_stage_positions":
        "(str or None) - A table of stage positions for the 'stitch' route, "
        "for images that do not record them: CSV, TSV or parquet with "
        "well, modality ('sbs' or 'phenotype'), site, y and x in that "
        "acquisition's own pixels. Default None (read from the images). "
        "Alpha.",
    "ops_merge_min_votes":
        "(int) - The fewest agreeing triangles a field's pattern match "
        "needs; fewer makes the field weak in the 'tile' and 'auto' routes."
        " Default 4. Alpha.",
    "ops_merge_min_match_fraction":
        "(float) - The smallest share of a field's cells that must find a "
        "sequencing cell after the pattern match; less makes the field "
        "weak. Default 0.51. Alpha.",
    "ops_merge_fallback_share":
        "(float) - The 'auto' route switches a well to 'stitch' when more "
        "than this share of its fields are weak. Default 0.05. Alpha.",
    "ops_design":
        "(str or None) - The guide design table, with sgRNA and gene_symbol "
        "columns. The aggregate phase matches each decoded barcode prefix to "
        "its guide and gene through it; prefixes two genes share are "
        "dropped and counted. Default None. Alpha.",
    "ops_control_prefix":
        "(str) - Genes whose name starts with this are the non-targeting "
        "controls every feature is normalised against, well by well. "
        "Default 'nontargeting'. Alpha.",
    "ops_bootstrap":
        "(int) - Replicates for each gene's P value against "
        "non-targeting guides of the same sizes, with Benjamini-Hochberg "
        "FDR. 0 skips the test; 1000 resolves P values to about 0.001 and "
        "costs minutes per plate. Default 0. Alpha.",
    "ops_pvalue_null":
        "(str) - The null each gene is tested against. 'calibrated' adds "
        "the variance that non-targeting guide medians show beyond cell "
        "sampling, so non-targeting guides tested as genes are called hits "
        "about 5 percent of the time. 'cell_bootstrap' draws non-targeting "
        "cells only. It ignores that variance and calls too many hits: on "
        "one Funk et al. 2022 plate it called 4,053 of 5,049 genes. It is "
        "kept to rerun analyses made before spaCR 1.5.1.8. "
        "Default 'calibrated'. Alpha.",
    "ops_test_features":
        "(str or None) - The features each gene is tested on, as a "
        "comma-separated list of cell table columns. Empty tests the "
        "nuclear area, the nuclear DNA mean and integrated intensity, and "
        "the cell mean intensity of every other channel. Default None. "
        "Alpha.",
    "ops_genotype_table":
        "(str or None) - A table of guide calls that replaces the decode "
        "phase's calls, such as the calls of a later decode rule. It needs "
        "well, object_id and mapped_guide columns; a plate column, when "
        "present, keeps this plate's rows. Each sequencing nucleus may "
        "appear once. Empty uses the calls in measurements.db. "
        "Default None. Alpha.",
    "ops_pool_wells":
        "(str or None) - Pool only these wells, as 'A1,A2'. Each cell is "
        "still normalised against its own well, and the tables get a "
        "wells suffix so they do not replace the full ones. Empty pools "
        "every well run. Default None. Alpha.",
    "ops_pool_interphase":
        "(bool) - Summarise guides and genes from interphase cells only. "
        "Every cell is still normalised against its well's controls first, "
        "and the gene test then uses interphase control cells. The tables "
        "get an interphase suffix. Default False. Alpha.",
    "ops_feature_qc":
        "(bool) - Leave out the features whose robust z is undefined in "
        "every well, because their control cells have no spread. Such a "
        "column would be empty in both tables. Each one is listed with its "
        "reason in ops_feature_qc_<plate>.csv. Default True. Alpha.",
    "ops_feature_qc_relative_mad":
        "(bool) - With ops_feature_qc, also leave out a feature whose "
        "control spread is zero or below 1e-9 times the control median in "
        "every well. A column such as zernike_0, 1/pi plus summation noise, "
        "has a spread that is not exactly zero, so its robust z divides "
        "noise by noise. Default True; settings files saved before schema "
        "1162 keep False, the exact-zero rule. Item 1197b. Alpha.",
    "ops_profile_normalisation":
        "(str) - How guide and gene profiles are normalised. 'robust_z' "
        "scales every feature against its well's non-targeting cells. "
        "'tvn' also writes typical variation normalisation profiles, as "
        "Brieflow makes them: components in which the non-targeting cells "
        "of every well have the same spread in every direction. TVN "
        "profiles cluster better, but their components have no feature "
        "names, so the gene test still uses the robust z tables. "
        "Default 'robust_z'. Alpha.",
    "ops_tvn_engine":
        "(str) - The engine of the aggregate phase's TVN tables. "
        "'profiles' is spaCR's one TVN engine, the one the profile phase "
        "uses: the cells are cleaned over all wells together and go "
        "through the cell PCA and TVN of the profile recipe "
        "(ops_profile_recipe), so the tables equal the profile phase's for "
        "the same cells and settings. 'legacy' is the aggregate phase's "
        "own engine before settings schema 1157, kept only so older files "
        "and the legacy_median recipe give their old numbers; nothing new "
        "should use it. Files saved before schema 1157 keep 'legacy'. "
        "Default 'profiles'. Alpha.",
    "ops_tvn_mode":
        "(str) - Where the aggregate phase's TVN runs. 'streamed' keeps "
        "the wells and the cell embedding as files in "
        "ops_profile_scratch_dir (the system temporary folder when empty) "
        "and reads them a block of rows at a time, so it suits whole "
        "plates and pools of plates. 'in_memory' holds every cell at once. "
        "With ops_tvn_engine 'profiles' the two give the same tables; with "
        "'legacy' they differ in the PCA sample. Default 'streamed'. "
        "Alpha.",
    "ops_tvn_pca_sample":
        "(int) - The number of cells, drawn at random, that the PCA of TVN "
        "is fitted on. The whitening gives weak PCA directions full "
        "weight, so a different sample changes those directions and the "
        "gene similarities they carry. A larger sample makes them steadier "
        "and costs memory. Used by ops_tvn_engine 'legacy' only; the "
        "'profiles' engine takes its PCA sample from ops_profile_pca_sample. "
        "Default 100000. Alpha.",
    "ops_well_statistics":
        "(str) - How the per-well mean and standard deviation of every "
        "normalisation are computed: 'two_pass' (float64, the mean first and "
        "then the squared deviations from it, a feature with no spread "
        "scaled by 1) or 'legacy' (single-precision sums and a floored "
        "variance, as settings saved before schema 962 used). Settings saved "
        "before schema 962 retain 'legacy'. Default two_pass. Alpha.",
    "ops_tvn_seed":
        "(int) - The seed of the TVN PCA sample. Change it to see how much "
        "the profiles depend on the sample. ops_tvn_engine 'legacy' only "
        "(the 'profiles' engine draws with seed 0 and refuses another). "
        "Default 0. Alpha.",
    "ops_tvn_components":
        "(float, int or None) - Keep only the leading control directions "
        "of TVN: a whole number keeps that many, a fraction below 1 keeps "
        "the directions holding that share of the control variance. The "
        "dropped directions are the weak ones that the whitening would "
        "blow up. Empty keeps all of them, as Brieflow does. "
        "ops_tvn_engine 'legacy' only (the 'profiles' engine keeps every "
        "direction and refuses a value). Default None. Alpha.",
    "ops_tvn_whiten_epsilon":
        "(float) - Added to the control variance of every TVN direction "
        "before it is scaled to 1, so weak directions are shrunk instead of "
        "blown up and the profiles depend less on which cells the PCA saw. "
        "On one Funk et al. plate, 3 made the streamed and in-memory fits "
        "agree closely (gene similarity correlation 0.93 instead of "
        "0.81) with an unchanged STRING score. 0 is Brieflow's TVN exactly; "
        "use it to reproduce Brieflow or the plate A pilot. Default 3. Alpha.",
    "ops_cluster_benchmark":
        "(bool) - Cluster the gene profiles and score the clusters, as "
        "Funk et al. 2022 and Brieflow do: PHATE on the leading components, "
        "then Leiden at the resolution whose cluster count is closest to "
        "ops_cluster_target_clusters. Each clustering is scored by the share of "
        "clusters enriched for a CORUM complex or a KEGG pathway, by STRING "
        "precision and recall, and against shuffled-component and k-means "
        "controls. TVN profiles are used when they are made. Needs the "
        "three benchmark tables and the clustering extra: "
        "pip install \"spacr[clustering]\". Default False. Alpha.",
    "ops_benchmark_corum":
        "(str or None) - The CORUM complex table for the cluster benchmark, "
        "tab-separated with gene_name and group columns, as Brieflow ships "
        "it. spaCR does not include it. Default None. Alpha.",
    "ops_benchmark_kegg":
        "(str or None) - The KEGG pathway table for the cluster benchmark, "
        "tab-separated with gene_name and group columns. Default None. "
        "Alpha.",
    "ops_benchmark_string":
        "(str or None) - The STRING gene pair table for the cluster "
        "benchmark, tab-separated with gene_name and pair columns. It also "
        "scores profile similarity directly, as the area under the "
        "precision-recall curve of all gene pairs. Default None. Alpha.",
    "ops_reference_clusters":
        "(str or None) - A published clustering to compare with, such as "
        "Funk et al.'s gene table: a CSV, TSV or Excel file with a gene "
        "(or gene_symbol) column and a cluster (or interphase_cluster) "
        "column. It is scored by the same code and gives the adjusted Rand "
        "index. Default None. Alpha.",
    "ops_cluster_resolutions":
        "(str) - The Leiden resolutions tried, as '5,10,12'. A higher "
        "resolution splits the genes into more, smaller clusters; the one "
        "whose cluster count is closest to ops_cluster_target_clusters "
        "is reported first. Default '5,10,12,15,16,17,18,20,22'. Alpha.",
    "ops_cluster_seed":
        "(int) - The PHATE and Leiden seed. With the same seed and library "
        "versions the clusters are the same on every run. Default 42. "
        "Alpha.",
    "ops_consensus_runs":
        "(int) - Repeat the clustering this many times, each on 90 percent "
        "of the genes, with each gene's guides drawn again, its own seed "
        "and a resolution from a sweep. The runs give how often two genes "
        "share a cluster. 0 skips it; 100 takes about half an hour per "
        "plate. Default 0. Alpha.",
    "ops_profile_cells":
        "(str, dict or None) - The folder of stored per-well cell tables "
        "(raw_<well>.parquet with well, sgRNA, gene, mitotic and feature "
        "columns) that the profile phase turns into gene profiles without any "
        "image step, or {plate: folder} to pool several plates, each well a "
        "batch. Default None. Alpha.",
    "ops_profile_wells":
        "(list or None) - Profile only these wells of each plate's cell tables; "
        "empty takes every raw_<well>.parquet found. Leaving wells out changes "
        "the PCA sample and the TVN batches, so the profiles change too. "
        "Default None. Alpha.",
    "ops_profile_run":
        "(str) - The name of the profile run: its results go to "
        "<dst_root>/ops_profile/<name>. Empty uses the plate names. Default ''. "
        "Alpha.",
    "ops_profile_recipe":
        "(str, dict or None) - How cells become gene profiles, as a named "
        "recipe that sets the profile rows: 'cell_tvn_nt' (the default; "
        "pooled PCA, Brieflow-style TVN, trimmed mean of cells), "
        "'legacy_median' (the recipe before schema 1156) or "
        "'brieflow_aggregate' (Brieflow's whole recipe). A row set explicitly keeps its value. Empty means "
        "'cell_tvn_nt'; a dict of lof, impute, pca, agg, nt and tvn is the "
        "older form. See the settings-flow page. Default 'cell_tvn_nt'. Alpha.",
    "ops_profile_impute":
        "(str) - How gaps left after dropping gappy columns and cells are "
        "filled before the PCA: 'median' (the well's median) or 'knn' (five "
        "nearest neighbours, as Brieflow). Default median. Alpha.",
    "ops_profile_outlier_filter":
        "(str) - 'lof_1pct' drops the 1% of cells a local outlier factor "
        "finds on the mean channel intensities of each well, as Brieflow; "
        "'off' keeps every cell. Default off. Alpha.",
    "ops_profile_pca_sample":
        "(str) - Which cells the profile PCA is fitted on: 'per_well' (each "
        "well sampled in proportion, standardised on its own cells) or "
        "'pooled_seed0' (100,000 pooled cells drawn with seed 0, as "
        "Brieflow). Default pooled_seed0 (item 1166); settings files saved "
        "before schema 1156 keep per_well. Alpha.",
    "ops_profile_pca_variance":
        "(float) - The share of variance the per-cell PCA of the profiles "
        "keeps before TVN, between 0 and 1: lower keeps fewer components "
        "(faster, less detail), higher keeps more. Used by the profile "
        "phase and the aggregate phase's TVN tables; the legacy TVN engine "
        "keeps 0.99. Default 0.99. Alpha.",
    "ops_profile_pca_components":
        "(int, str, list or None) - How many components the per-cell PCA "
        "of the profiles keeps before TVN. Empty keeps the variance share "
        "of ops_profile_pca_variance. 126 keeps exactly 126; 'up to 126' "
        "keeps the variance share but at most 126; [64, 128, 256] keeps the "
        "count whose guides of one gene agree best; 'up to 64, 128, 256' "
        "tries the list only when the share needs more than 256. Fewer "
        "components help a wide embedding, whose small directions TVN "
        "would scale up to the weight of the large ones. The count and its "
        "variance go into the run record. Default None. Alpha.",
    "ops_profile_feature_weights":
        "(dict or None) - Weights for feature families, for reproducing a "
        "weighted profile only: {'cell_DAPI_': 0.5, 'nucleus_': 2} multiplies "
        "every column whose name starts with that prefix (the longest "
        "prefix wins; other columns keep 1) after the per-well scaling and "
        "before the PCA and TVN of the profile phase. 0 leaves a family "
        "out. A prefix that matches no column is refused. Default None "
        "(no weights; the profiles are unchanged). Alpha.",
    "ops_profile_left_out_features":
        "(list) - Measured columns that no profile is made from, as name "
        "patterns: * stands for any text and [1-6] for one character of a "
        "range. The per-cell tables keep the columns. Used by the aggregate "
        "phase (guide and gene tables, gene test, TVN, clustering), the "
        "profile phase and the fusion with an embedding. The default leaves "
        "out steps 11 to 16 of the granularity spectrum of every channel and "
        "compartment: they describe the field more than the cell. A step is "
        "one pixel of the sieved image, 1 / ops_ph_granularity_subsample "
        "pixels of the field, so another magnification or subsampling may "
        "need another limit. An empty list uses every column. Default "
        "['*_granularity_1[1-6]']. Item 1296. Alpha.",
    "ops_profile_feature_selection":
        "(bool) - Choose the features of the profile without any reference "
        "labels before the PCA: keep a feature when two halves of each "
        "gene's guides agree on it across genes (correlation at least "
        "ops_profile_feature_selection_min_agreement), then drop a feature "
        "that correlates above ops_profile_feature_selection_max_correlation "
        "with one already kept. The kept and dropped features are recorded "
        "in runtime.json. Default False (every feature is used; the "
        "profiles are unchanged). Alpha.",
    "ops_profile_feature_selection_min_agreement":
        "(float) - The guide-replicate agreement (Pearson correlation over "
        "genes of two halves of each gene's guides, -1 to 1) a feature needs "
        "to be kept by ops_profile_feature_selection. Default 0.2. Alpha.",
    "ops_profile_feature_selection_max_correlation":
        "(float) - The largest absolute correlation (over guide means, above "
        "0 and at most 1) a feature may have with a feature already kept by "
        "ops_profile_feature_selection; above it the feature is dropped as "
        "redundant. Default 0.9. Alpha.",
    "ops_profile_nt_grouping":
        "(str) - Control rows: 'pooled' (four non-targeting guides per "
        "pseudo-gene) or 'per_barcode' (every non-targeting guide its own "
        "row, as Brieflow). Default pooled. Alpha.",
    "ops_profile_aggregation":
        "(str) - How cells become a gene row: 'guide_then_gene' (median of "
        "the guide medians), 'cell_to_gene' (median of all of the gene's "
        "cells, as Brieflow) or 'cell_to_gene_trim' (their 10% trimmed "
        "mean). Default cell_to_gene_trim (item 1166: the recipe measured "
        "at parity with Brieflow); settings files saved before schema 1156 "
        "keep guide_then_gene. Alpha.",
    "ops_profile_guide_tvn":
        "(bool) - After the cell-level TVN and the aggregation, whiten the "
        "guide and gene profiles once more on the non-targeting GUIDE "
        "profiles, the same whitening the cluster search uses. With the "
        "'guide' aggregation a gene is then the median of its whitened "
        "guides. Off keeps the profiles as they are. Not part of "
        "Brieflow's recipe. Default False. Alpha.",
    "ops_profile_guide_tvn_whiten_epsilon":
        "(str or float) - Added to the control variances of the "
        "guide-level whitening (ops_profile_guide_tvn). 'auto' chooses it "
        "and the number of directions kept from data, on the criterion of "
        "ops_profile_guide_tvn_tuning (the least regularised setting as "
        "good as the best), and takes 3 with every direction when there is "
        "too little to choose on. A number keeps every direction and is "
        "used as given. Default 'auto'. Alpha.",
    "ops_profile_guide_tvn_tuning":
        "(str) - What 'auto' in ops_profile_guide_tvn_whiten_epsilon tunes "
        "the whitening on. 'guide_replicates' (default): how well two "
        "guides of the same gene agree, against a guide of another gene; "
        "no CORUM, STRING or other reference is read, so the profile "
        "metrics stay unbiased. 'known_pairs': the CORUM and STRING pairs "
        "the metrics later score, which inflates recall and co-clustering "
        "and warns; settings files saved before schema 1161 keep it so "
        "they reproduce. Item 1173. Alpha.",
    "ops_profile_min_cells":
        "(int) - Genes and pseudo-genes with this many cells or fewer are left "
        "out of the profile table and the metrics; raising it drops weakly "
        "sampled genes whose profiles are noisy. Default 10. Alpha.",
    "ops_profile_nuisance":
        "(list) - Per-cell nuisance sources regressed out of every feature "
        "before the profile PCA and TVN: any of cell_cycle (stage "
        "probabilities, posterior_S/G2, log2 DNA content; or its parts "
        "stage_probs and dna_content), mitotic_binary (interphase vs mitotic, "
        "mitotic cells kept), phase_onehot (S, G2, M against G1), size (log cell and "
        "nucleus area), density (neighbour count, log nearest-neighbour "
        "distance), position (squared distance from the field centre) and "
        "field (each field's mean removed). Empty leaves the profiles "
        "unchanged. Default []. Alpha.",
    "ops_profile_phase_filter":
        "(str or None) - Build the profiles only from the cells of one "
        "cell_cycle_stage (for example G1), taken after the cell-cycle phase "
        "has joined its stages to the cell table; a stratified profile, not a "
        "regression. Default None (all cells). Alpha.",
    "ops_profile_out_of_core":
        "(bool) - Profile a large plate without holding its features in "
        "memory: wells are kept as files in ops_profile_scratch_dir ('well' "
        "scope filters one well at a time; 'plate' streams row blocks and "
        "cleans column blocks), and PCA, TVN and trimmed means use one "
        "embedding file there. Profiles equal the in-memory run of the same "
        "ops_profile_clean_scope; memory drops to the PCA fit, control "
        "cells, labels and, for 'plate', the clean budget (2.2 million "
        "cells: about 7 to 10 GB instead of about 55 GB). Default False. "
        "Alpha.",
    "ops_profile_clean_scope":
        "(str) - Where the profile features are cleaned: 'well' filters and "
        "fills every well on its own cells (columns with 5 % or more missing "
        "dropped, cells with 1 % or more dropped, the well median filled "
        "in); 'plate' cleans all wells together (columns with 5 % or more "
        "missing over the plate dropped, the plate median filled in, "
        "constant columns dropped), the recipe of the plate A reanalysis. "
        "'plate' cannot run with knn impute, the outlier filter, a "
        "classifier cell state or nuisance covariates. The profiles of each "
        "choice are the same in memory and with ops_profile_out_of_core. "
        "Default 'well'. Alpha.",
    "ops_profile_clean_memory_gb":
        "(float or None) - The memory, in GB, the plate-wide clean of the "
        "profile features may use at once (the profile phase with "
        "ops_profile_clean_scope 'plate', and the aggregate phase's TVN "
        "tables): it cleans as many columns at a time as fit. The "
        "profiles are the same for any budget; a smaller one only takes "
        "more passes. Empty (None) uses half the free memory less 8 GB, "
        "which on a shared machine can be a lot. Default 8. Alpha.",
    "ops_profile_scratch_dir":
        "(str or None) - The folder ops_profile_out_of_core writes the "
        "filtered wells and the cell embedding to (new subfolders, deleted "
        "at the end); it needs room for cells x (features + PCs) x 4 bytes. "
        "Put it on a large local "
        "disk. None uses the system temporary folder. Default None. Alpha.",
    "ops_profile_nuisance_fit":
        "(str) - Which cells the nuisance slopes are fitted on: 'controls' "
        "(the non-targeting cells, so a gene effect is never removed) or "
        "'all'. Only used when ops_profile_nuisance is not empty. Default "
        "'controls'. Alpha.",
    "ops_profile_active_filter":
        "(dict or None) - Keep only active genes: {'hits_table': path, 'fdr': "
        "0.05} keeps the genes with any *_fdr column of the hits table below "
        "fdr, plus the controls. Retrieval then scores only genes with a "
        "phenotype. Default None. Alpha.",
    "ops_profile_shrinkage":
        "(str or None) - 'eb_nt' shrinks each gene profile toward the "
        "controls by how reliable its guides are: the control guides set "
        "the noise, each gene's own guide spread is pooled with it, and the "
        "profile is multiplied by tau2 / (tau2 + V / K) per dimension. Not "
        "stacked with ops_profile_weighting. The aggregate and profile "
        "phases both apply it. Default None. Alpha.",
    "ops_profile_weighting":
        "(str or None) - 'contrastive_wiener' weights the TVN gene profiles "
        "by how far each direction rises above guide noise: directions "
        "solving Sigma_genes v = lambda Sigma_NT v, the noise the Ledoit- "
        "Wolf covariance of the non-targeting guides, each weighted by "
        "max((lambda - 1) / lambda, 0). Refused when fewer than two "
        "directions rise above the noise, and not stacked with "
        "ops_profile_shrinkage. The aggregate and profile phases both "
        "apply it. Default None. Alpha.",
    "ops_profile_similarity":
        "(str or None) - How gene-gene similarity is written besides the "
        "gene tables: 'guide_level' (mean guide-guide cosine with a P value "
        "per pair from random guide sets), 'responder' or "
        "'sliced_wasserstein' (responder profiles, energy distance and a "
        "sliced Wasserstein embedding of each gene's cells). The profile "
        "phase's metrics always compare gene profiles by cosine. Default "
        "None. Alpha.",
    "ops_reference_dir":
        "(str, list or None) - The folder, or folders, holding the reference "
        "files the metrics score against: Brieflow's CORUM, KEGG and STRING "
        "benchmark tables and the prepared STRING, BioGRID and time-split pair "
        "tables (spacr.ops_reference). Default None. Alpha.",
    "ops_eval_references":
        "(list) - The references gene profiles are scored against: any of "
        "CORUM, STRING>=0.7, STRING>=0.4, KEGG and BioGRID. Each gene's "
        "partners must rank above its non-partners; more references give a "
        "fuller but slower evaluation. Default all five. Alpha.",
    "ops_eval_split":
        "(str) - 'select' or 'report' scores only that half of each reference, "
        "so settings chosen on one half are reported on the other; 'all' scores "
        "the whole references and both halves of CORUM, STRING>=0.7 and "
        "BioGRID. Default 'all'. Alpha.",
    "ops_eval_null_size":
        "(int) - Random rankings per list shape behind each gene's p value; the "
        "smallest p value is 1/(n+1). Larger is slower and resolves smaller p "
        "values. Default 5000. Alpha.",
    "ops_eval_heldout_folds":
        "(int) - Folds in which a CORUM complex's members are hidden and scored "
        "against the rest of the complex; more folds hide fewer members at a "
        "time. Default 5. Alpha.",
    "ops_eval_decoys":
        "(int) - Fitness-matched non-partners drawn per partner (and per hidden "
        "complex member) in the specificity metrics; a profile that only tracks "
        "cell fitness scores the random expectation against them. Default 10. "
        "Alpha.",
    "ops_eval_time_split":
        "(bool) - Also score the references known in 2022 and the gene pairs "
        "added since: tests whether the most similar unknown pairs of the screen turn up later. Needs the time-split tables in ops_reference_dir. Default False. "
        "Alpha.",
    "ops_eval_covariates":
        "(str or None) - A table with gene and cells_per_guide columns, the "
        "fitness that decoy partners are matched on; empty takes cells per "
        "guide from the run's own guide table. Default None. Alpha.",
    "ops_report_read_stage":
        "(bool) - Add the read stage to the report phase's yield funnel: "
        "sbs_nuclei, sbs_nuclei_with_read and its %, the owned sequencing "
        "nuclei whose territory holds at least one spot above the read "
        "threshold. The decode phase must have run with this on, so its field "
        "stats count them. Default False. Alpha.",
    "ops_report_overlap_zones":
        "(bool) - The report phase writes phenotype-genotype match rates in "
        "tile-overlap strips and cores: a cell is in a strip when its "
        "centroid maps inside another acquired field. Per segmented copy and, "
        "after the ph_ownership phase, per physical cell (matched when any "
        "copy is linked, zoned by its owner copy); also by distance to the "
        "field edge and per field. Default False. Alpha.",
    "ops_report_edge_bin_px":
        "(int) - The width in pixels of the field-edge distance bins of the "
        "overlap report (overlap_match_by_edge_distance.csv). Needs "
        "ops_report_overlap_zones. Default 100. Alpha.",
    "ops_report_external_cells":
        "(str or None) - Another pipeline's phenotype cells (field, label, y, "
        "x, matched; optional well) to compare on the same physical cells: "
        "each is assigned to the nearest spaCR copy in its field, and both "
        "pipelines' match rates per zone are reported with exact McNemar "
        "counts. Needs ops_report_overlap_zones and the ph_ownership table. "
        "Default None. Alpha.",
    "ops_report_external_max_px":
        "(float) - The largest distance in pixels between an external cell's "
        "centroid and the spaCR centroid it is assigned to; farther cells "
        "stay unassigned. Default 8.0. Alpha.",
    "ops_cluster_rows":
        "(str or None) - A table of ready gene-profile rows (gene plus "
        "numeric columns, used as given) for the cluster_sweep phase; empty "
        "clusters the profile phase's gene rows, embedded as the evaluate "
        "phase embeds them. Default None. Alpha.",
    "ops_cluster_graph":
        "(list) - The graphs the cluster_sweep phase clusters: 'phate', "
        "PHATE's symmetrised diffusion operator (10 cosine neighbours), "
        "and/or 'knn', a symmetric cosine k-nearest-neighbour graph. Default "
        "['phate', 'knn']. Alpha.",
    "ops_cluster_knn":
        "(int) - How many nearest neighbours each gene is linked to in the "
        "'knn' graph of the cluster_sweep phase. More neighbours give a "
        "denser graph and fewer, larger clusters at the same resolution; "
        "fewer split the genes into more, smaller clusters. Default 12. "
        "Alpha.",
    "ops_cluster_sweep_resolutions":
        "(dict or None) - Leiden resolutions per graph for the cluster_sweep "
        "phase, such as {'phate': [5, 12], 'knn': [1, 2]}; a graph not named "
        "takes its full grid (phate 1-40, knn 0.25-16). More resolutions draw "
        "more of the trade-off curve and take longer. Default None. Alpha.",
    "ops_cluster_seeds":
        "(list) - The PHATE and Leiden seeds of the cluster_sweep phase; the "
        "summary gives the mean, minimum and maximum over them. Default [42, "
        "1, 2]. Alpha.",
    "ops_cluster_target_clusters":
        "(int) - The cluster count at which clusterings are compared: the "
        "sweep summary flags the resolution whose mean count is nearest it, "
        "and ops_cluster_benchmark chooses its Leiden resolution for it. The "
        "share of clusters enriched depends on cluster size, so compare at "
        "the same count. Default 227 (Brieflow's interphase "
        "clusters). Alpha.",
    "ops_cluster_shuffles":
        "(int) - Shuffled-label controls per partition in the cluster_sweep "
        "phase: the scored genes' cluster labels permuted with cluster sizes "
        "kept. Default 1. Alpha.",
    "ops_cluster_gene_list":
        "(str or None) - A table with a gene column: the genes the "
        "cluster_sweep phase scores, so arms are compared on the same genes. "
        "Every row is still clustered. Empty scores every targeting row. "
        "Default None. Alpha.",
    "ops_cluster_published":
        "(list, str or None) - Published gene clusterings, such as "
        "Brieflow's or Funk et al.'s, scored in the cluster_sweep phase as "
        "comparators on the same genes, files, code and shuffled control: "
        "each a name, table and optional sheet, gene and cluster column, or "
        "the path of a JSON list of them. Their data is the authors', so the "
        "rows are marked data_matched False. Default None. Alpha.",
    "ops_cluster_published_controls":
        "(bool) - Keep each published comparator's own control rows "
        "(non-targeting guides) with their published clusters, in the Fisher "
        "background of its CORUM and KEGG shares only, as the publications "
        "scored them; they are never cluster members or STRING pairs. With "
        "them, Funk et al.'s published clusters score CORUM 24.3 % and KEGG "
        "13.5 %, as published. Settings files saved before item 953 rerun "
        "with False. Default True.",
    "ops_cluster_sweep_controls_background":
        "(bool) - Count the non-targeting control rows in the background of "
        "the CORUM and KEGG shares of the sweep rows, as comparator rows do. "
        "Off by default: the background is the targeting genes only. Alpha.",
    "ops_consensus_bootstraps":
        "(int) - Guide bootstraps (draws) the consensus clusters. Default "
        "20, a stability default, not an accuracy one: at 10, repeat runs "
        "moved benchmark scores by 1 to 2 points (up to 7). Each draw is one "
        "PHATE + Leiden run, so time grows in proportion. Settings files "
        "saved before schema 1159 keep 10.",
    "ops_consensus_seed":
        "(int) - The consensus clustering seed s: bootstrap b builds its "
        "PHATE graph and Leiden partition with seed s x 100 + b, and the "
        "final count matching uses s. Default 100.",
    "ops_consensus_draw_seed":
        "(int) - The guide-draw seed of the consensus: bootstrap b redraws "
        "the guides with seed d + b (d + 20 r + b in replicate r of the "
        "cluster_bench_test phase). Default 8000.",
    "ops_consensus_knn":
        "(int) - Nearest neighbours of the PHATE graph of every consensus "
        "bootstrap (cosine). Default 10, as Brieflow.",
    "ops_consensus_k":
        "(int or None) - The cluster count of every bootstrap and of the "
        "consensus partition, over the targeting genes. Empty matches "
        "Brieflow's cluster size: genes x ops_consensus_k_ratio. Default "
        "None.",
    "ops_consensus_k_ratio":
        "(list) - [clusters, genes] of the reference clustering whose "
        "cluster size ops_consensus_k matches when empty. Default [209, "
        "2647], Brieflow's interphase clusters of its active genes.",
    "ops_consensus_method":
        "(str) - How the co-clustering matrix is cut: 'average', average "
        "linkage on 1 - co-clustering cut at the target count (the benchmarked "
        "rule), or 'leiden', Leiden on the pairs above "
        "ops_consensus_min_cooc. Default 'average'.",
    "ops_consensus_min_cooc":
        "(float) - With ops_consensus_method 'leiden', only gene pairs that "
        "share a cluster in more than this share of bootstraps are linked. "
        "Default 0.0.",
    "ops_consensus_force_genes":
        "(bool) - Give every gene a cluster. False makes each gene whose "
        "mean co-clustering with its own cluster is below "
        "ops_consensus_min_stability its own singleton (unassigned). "
        "Benchmarks count unassigned genes as misses. Default True.",
    "ops_consensus_min_stability":
        "(float) - The stability below which a gene is left unassigned when "
        "ops_consensus_force_genes is off. Every gene's stability is written "
        "to consensus_partition.csv either way. Default 0.5.",
    "ops_consensus_resolution":
        "(float, 'auto' or None) - A fixed Leiden resolution for every "
        "consensus bootstrap (profile mode). Empty (default) bisects each "
        "bootstrap's own resolution to the target count. A number runs Leiden "
        "at that resolution with the usual seeds and skips the bisection; "
        "'auto' bisects once on the full, non-resampled profile (seed 42) "
        "and reuses that resolution for every bootstrap and replicate, as "
        "design D A1c. The runs table records resolution and "
        "resolution_mode ('fixed' or 'matched'). Pairs mode ignores it. "
        "Default None. Alpha.",
    "ops_consensus_match_count":
        "(bool) - Split or merge the consensus partition to exactly the "
        "target count when it is more than 10 % off (largest cluster split "
        "by cosine 2-means, smallest merged into its nearest centroid). "
        "Default True.",
    "ops_consensus_guides":
        "(str or None) - The guide rows of ops_cluster_rows (gene, n_cells "
        "and the same numeric columns), which the bootstraps redraw. Empty "
        "uses the profile phase's guide table. Default None.",
    "ops_consensus_space":
        "(str) - The space cluster_consensus and cluster_bench_test cluster "
        "the profile phase's own gene and guide tables in: 'hybrid' embeds "
        "them once at the gene level and moves every guide bootstrap within "
        "that space, as the published analysis does; 'refit' fits the "
        "embedding again on every bootstrap, as spaCR did before. Ready "
        "rows (ops_cluster_rows) are clustered as given either way. Default "
        "'hybrid'.",
    "ops_consensus_mode":
        "(str) - What each guide bootstrap clusters: 'profile', the gene "
        "profile with PHATE and Leiden; or 'pairs', the gene profile fused "
        "with interphase and mitosis profiles of the same guide draw "
        "(similarity network fusion), then PHATE and Leiden. 'pairs' keeps "
        "more known interacting gene pairs together and needs "
        "ops_consensus_cells. Default 'profile'.",
    "ops_consensus_pairs_search":
        "(str) - The cluster search of the 'pairs' mode: 'fast' searches "
        "the Leiden resolution once per run with short passes and fuses in "
        "single precision, about 10 times faster with the same accuracy on "
        "the test plates; 'exact' searches every bootstrap fully in double "
        "precision, as the published analysis. Default 'fast'.",
    "ops_consensus_cells":
        "(str, list or None) - The per-cell table (or tables) the 'pairs' "
        "mode builds its interphase and mitosis profiles from: one row per "
        "cell with gene, sgRNA, mitotic and the TVN columns PC_0, PC_1 and "
        "on. Default None.",
    "ops_voyager3_clusters":
        "(str or None) - The cluster table Voyager3 annotates: a gene column "
        "and the column ops_voyager3_cluster_column names. Empty reads "
        "results/ops_clusters/consensus_partition.csv of this run. Default "
        "None. Alpha.",
    "ops_voyager3_cluster_column":
        "(str) - The column of the cluster table that holds each gene's "
        "cluster, such as cluster or leiden_r10. Default 'cluster'. Alpha.",
    "ops_voyager3_cluster_ids":
        "(str, list or None) - Annotate only these clusters, such as 3,17,40. "
        "Empty annotates every cluster with at least two genes. Default "
        "None. Alpha.",
    "ops_voyager3_organism":
        "(str or int) - The organism whose UniProt entries Voyager3 reads, "
        "as a name (human, mouse) or a taxon id. Default 'human'. Alpha.",
    "ops_voyager3_context":
        "(str) - A sentence on the screen that every prompt includes: cell "
        "type, stains or markers, and the cell population, such as "
        "'HeLa cells, interphase, DNA and tubulin stains'. Empty says not "
        "given. Default ''. Alpha.",
    "ops_voyager3_provider":
        "(str) - The AI that answers: spacr_hosted (spaCR AI, free), or "
        "claude, codex or gemini, each run through its command-line tool and the account signed in to it. Empty uses the choice under Preferences > AI. The "
        "report names the provider and model, and says when the free "
        "provider answered with its smaller model. Default ''. Alpha.",
    "ops_voyager3_model":
        "(str) - The model name passed to that AI. Empty uses its default. "
        "The name is saved with the results. Default ''. Alpha.",
    "ops_voyager3_timeout":
        "(int or float) - Seconds one cluster's answer may take before it "
        "is stopped and asked once more. Default 300. Alpha.",
    "ops_voyager3_shuffle_control":
        "(bool) - Also annotate a control: the same cluster sizes with the "
        "genes shuffled across clusters (fixed seed), so a coherent role in "
        "a real cluster can be compared with how often one turns up by "
        "chance. Doubles the number of questions. Default False. Alpha.",
    "ops_voyager3_resume":
        "(bool) - Save each answer as it arrives and, on a rerun, reuse the "
        "saved answer of every question asked before, so an interrupted run "
        "goes on where it stopped and gives the same tables. Only questions "
        "with the same prompt, model and template version are reused; failed "
        "or timed-out calls are asked again. Off asks every cluster again. "
        "Default True. Alpha.",
    "ops_voyager3_answers_dir":
        "(str or None) - The folder that holds the saved answers, one file "
        "per question. Empty uses answers in results/ops_voyager3. Default "
        "None. Alpha.",
    "ops_voyager3_method":
        "(str) - How Voyager3 names a cluster's role. 'ai' asks the AI "
        "chosen under Preferences. 'enrichment' asks no AI: it tests every "
        "UniProt GO term and keyword, CORUM complex and Reactome pathway "
        "against the screen's genes (hypergeometric test, Benjamini-Hochberg "
        "FDR) and names the best term, with the same confidence words and "
        "tables, plus a table of every term tested. Default 'ai'. Alpha.",
    "ops_voyager3_reactome":
        "(str or None) - A Reactome pathway file (GMT, such as "
        "ReactomePathways.gmt) for the enrichment method. A copy is kept with its hash and date, so later runs work offline. Empty uses "
        "no Reactome. Default None. Alpha.",
    "ops_voyager3_corum":
        "(str or None) - A CORUM complex table (.txt or .zip) for the "
        "enrichment method; only human complexes are used. A copy is kept with its hash and date. Empty uses no CORUM. Default None. "
        "Alpha.",
    "ops_voyager3_enrichment_fdr":
        "(float) - The false discovery rate at or below which a term can "
        "name a cluster in the enrichment method; it also needs at least 3 "
        "of the cluster's genes and twice the screen's share. Default 0.05. "
        "Alpha.",
    "ops_consensus_view_columns":
        "(int) - How many TVN columns of ops_consensus_cells (PC_0 on) the "
        "interphase and mitosis profiles use. Default 50.",
    "ops_bench_replicates":
        "(int) - Paired replicates R of the calibrated cluster test: each a "
        "guide bootstrap plus its own clustering seed. 20 is the value whose "
        "calibration gate passed; another R needs a new gate "
        "(ops_bench_gate_copies) or ops_bench_gate_record. Default 20. "
        "",
    "ops_bench_replicate_seed":
        "(int) - Replicate r of the calibrated test draws its guides with "
        "seed s + r. Default 7000.",
    "ops_bench_cluster_seed":
        "(int) - Replicate r of the calibrated test clusters with seed c + "
        "r, the same in both arms so replicates are paired. Default 100. "
        "",
    "ops_bench_gate_copies":
        "(int) - Jitter copies of the calibration gate: each copy adds tiny "
        "row noise and is tested against the original, so every rejection "
        "is a false positive. 0 skips the gate and marks the test 'not "
        "gated'. Default 40.",
    "ops_bench_gate_noise":
        "(float) - The gate's row noise, relative to each row's norm. "
        "Changing it needs a new gate. Default 0.0017.",
    "ops_bench_gate_alpha":
        "(float) - The level of the calibrated test, of its gate and of the "
        "Holm-corrected calls. Default 0.05.",
    "ops_bench_gate_limit":
        "(float) - The largest false-positive share of the gate that passes "
        "(complexes and STRING pairs). Default 0.05.",
    "ops_bench_margin_quantile":
        "(float) - When the gate fails, an effect is called only if it also "
        "exceeds this quantile of the absolute jitter effects (the "
        "noise-floor margin). Default 0.95.",
    "ops_bench_gate_record":
        "(str or None) - A saved calibration_gate.csv to reuse instead of "
        "running the gate; it must match R, the jitter size, the gated "
        "arm and, for the consensus arm, ops_consensus_bootstraps (a record "
        "without draws counts as 10). Default None.",
    "ops_bench_gate_arm":
        "(str) - The clustering whose jitter copies are gated: 'consensus' "
        "or 'phate_leiden'. Gating the consensus checks the arm under test; "
        "gating PHATE + Leiden checks the comparator and is faster, since "
        "each copy then needs one clustering per replicate instead of one per "
        "bootstrap. Default 'consensus'.",
    "ops_bench_half":
        "(int) - The reference half the calibrated test scores: 0 for "
        "SELECT (used for choices) or 1 for REPORT (reported only); empty "
        "scores every STRING pair. Default 1.",
    "ops_bench_null_permutations":
        "(int) - Label permutations of the size-matched null, cluster sizes "
        "kept, that every metric is an excess over. At 200 the null's Monte "
        "Carlo error left shuffled-label controls about 0.2 points below "
        "zero on complexes; the first 200 of the 1000 are the same. Settings "
        "files saved before item 954 rerun with 200. Default 1000.",
    "ops_maxproj_rows":
        "(str or None) - The gene table the phase clusters, in named "
        "measurement columns with gene and n_cells. Empty uses the profile "
        "phase's own gene table. Default None. Alpha.",
    "ops_maxproj_guides":
        "(str or None) - The guide table the permutations rebuild gene rows "
        "from: guide, gene, n_cells and the gene table's columns. Empty uses "
        "the profile phase's own guide table. Default None. Alpha.",
    "ops_maxproj_views":
        "(str or None) - The views file: a JSON list of views, each with a "
        "name, a block and the columns it keeps. Every view is scored on its "
        "own and the pairs keep their strongest view. Its md5 is written to "
        "the summary. Required when the phase runs. Default None. Alpha.",
    "ops_maxproj_pca_variance":
        "(float) - The share of variance the PCA of each view keeps before it "
        "is whitened on the non-targeting genes. Default 0.99. Alpha.",
    "ops_maxproj_similarity":
        "(str) - The pair similarity inside each view: 'cosine', the cosine "
        "of the whitened rows; or 'shrunk', their inner product divided by "
        "the square root of the product of their squared norms, each plus the "
        "non-targeting genes' mean squared norm, so a gene no stronger than "
        "the controls stays near zero, which in a view of few "
        "columns finds thin phenotypes that cosine misses. Default 'cosine'. "
        "Alpha.",
    "ops_maxproj_bins":
        "(int) - Cell-count bins per gene; a pair is calibrated against the "
        "null pairs of the same two bins, so well-measured genes are not "
        "favoured. Default 3. Alpha.",
    "ops_maxproj_calibration_permutations":
        "(int) - Guide-label permutations that give every view its own null "
        "of pair similarities. Default 50. Alpha.",
    "ops_maxproj_null_permutations":
        "(int) - Joint permutations, one shuffle for every view, that give "
        "the null of the strongest pair score over the views, which each "
        "pair's p value is read from. Default 200. Alpha.",
    "ops_maxproj_seed":
        "(int) - The base seed: calibration permutation p uses seed + p and "
        "null permutation p uses seed + 100000 + p. Default 20261119. Alpha.",
    "ops_maxproj_graph":
        "(str) - The graph Leiden clusters: 'knn', each gene's strongest "
        "partners by p value, or 'phate', PHATE on the projected scores. "
        "Default 'knn'. Alpha.",
    "ops_maxproj_knn":
        "(int) - Partners per gene in the projected graph (and PHATE's "
        "neighbours). More partners join weaker pairs, so clusters grow and "
        "fewer genes stay alone; fewer keep only the strongest pairs. Default "
        "10. Alpha.",
    "ops_maxproj_edge_p":
        "(float) - A pair is an edge only below this p value of the max null; "
        "every gene keeps its best partner. Default 0.05. Alpha.",
    "ops_maxproj_resolutions":
        "(list or None) - The Leiden resolutions of the sweep. Empty uses 20 "
        "log-spaced values from 0.05 to 50. Default None. Alpha.",
    "ops_maxproj_leiden_seeds":
        "(list) - The Leiden seeds of the sweep; the first also seeds the "
        "partition matched to the target count. Default [42, 1, 2]. Alpha.",
    "ops_maxproj_k":
        "(int or None) - The target cluster count. Empty uses 209 clusters "
        "per 2,647 genes, as the consensus clustering does. Default None. "
        "Alpha.",
    "ops_maxproj_consensus":
        "(bool) - Also cluster ops_consensus_bootstraps guide bootstraps on "
        "the projected graph and keep their consensus partition. Default "
        "False. Alpha.",
    "ops_maxproj_save_views":
        "(bool) - Save every view's calibrated pair scores "
        "(per_view_scores.npz), the structure at each view. Default True. "
        "Alpha.",
    "ops_etest":
        "(bool) - Keep the per-cell aligned embedding when the profile phase "
        "runs (cells_E.npy and cells_meta.parquet in its folder), which the "
        "etest phase tests. Default False. Alpha.",
    "ops_etest_cells":
        "(str or None) - A folder holding cells_E.npy and cells_meta.parquet "
        "(gene_symbol_0, cell_barcode_0) for the etest phase; empty reads the "
        "profile run's own. Default None. Alpha.",
    "ops_etest_metric":
        "(str) - The E-distance the etest phase writes: 'euclidean' (energy "
        "distance), 'sqeuclidean' (scPerturb's default) or 'both'. Default "
        "'both'. Alpha.",
    "ops_etest_reference_cells":
        "(int) - The non-targeting cells drawn once as the reference every "
        "gene's E-distance is measured against. Default 2000. Alpha.",
    "ops_etest_null":
        "(int) - The non-targeting pseudo-genes, drawn from cells outside the "
        "reference at a gene's cell count, whose E-distances form the "
        "empirical null of the E-test. Default 1000. Alpha.",
    "ops_decode_read_threads":
        "(int) - Threads that read sequencing files: by the check before the "
        "run, and the tiles of one field while it is decoded. More keep the decode fed from slow storage; the calls are "
        "the same for any number. Default 4.",
    "ops_etest_holdout":
        "(int) - Further non-targeting pseudo-genes scored against the null: "
        "their share at p < 0.05 is the false-positive control. Default 500. "
        "Alpha.",
    "ops_etest_mode":
        "(str) - How each gene's E-test null is built. 'guide_null' compares "
        "each gene with pseudo-genes of distinct non-targeting guides holding "
        "the same cells per guide as the gene, so the null keeps "
        "guide-to-guide spread; reference, null and held-out control use "
        "separate guides. 'empirical_null' uses random non-targeting cells, "
        "ignores that spread and calls most genes at OPS depth without an "
        "effect (kept for comparison; older settings files keep it). "
        "'permutation' permutes each gene's cells with the reference "
        "(scPerturb's E-test, ops_etest_permutations times; slow). Default "
        "'guide_null'. Alpha.",
    "ops_etest_permutations":
        "(int) - Label permutations per gene when ops_etest_mode is "
        "'permutation'. More permutations reach smaller p-values (the "
        "smallest is 1 / (permutations + 1)) but take longer; fewer run "
        "faster with coarser p-values. Default 1000. Alpha.",
    "ops_power_cells":
        "(list) - The cells-per-gene caps of the power curve; None keeps "
        "every cell (scored once, its null drawn at the median cells per "
        "gene). Default [10, 25, 50, 100, 200, 500, None]. Alpha.",
    "ops_power_seeds":
        "(list) - The subsampling seeds of the power curve; each capped draw "
        "is repeated once per seed. Default [0, 1, 2]. Alpha.",
    "ops_power_retrieval":
        "(bool) - Also draw the retrieval power curve: at most n cells per "
        "gene and every control cell, guide and gene medians, the profile "
        "weighting set for the profile phase on top, then retrieval mAP and "
        "the top-10 partner rate on the REPORT halves of CORUM, STRING >= 0.7 "
        "and BioGRID over one gene list, with a shuffled-label control and "
        "paired tests against all cells. Default False. Alpha.",
    "ops_power_gene_list":
        "(str or None) - A table with a gene column: the retrieval power "
        "curve scores only these genes, and only those every draw keeps. "
        "Empty scores every targeting gene all draws keep. Default None. "
        "Alpha.",
    "ops_power_reference_rows":
        "(str or None) - Ready gene rows (an .npz with names and pcs, or a "
        "table of gene and numbers), such as a shipped profile, scored first "
        "in the retrieval power curve; every draw is then tested against it "
        "instead of against all cells. Default None. Alpha.",
    "ops_power_calibration_run":
        "(str or None) - The calibration JSON written by "
        "spacr.power_ops.calibrate_from_run, or a run folder with "
        "cells_meta.parquet and cells_E.npy to calibrate from on the fly. "
        "Every simulated cell count, call rate, error rate and phenotype "
        "spread comes from it. Default None. Alpha.",
    "ops_power_mode":
        "(str) - How simulated cells get their unperturbed phenotype: "
        "'empirical' resamples the run's non-targeting cells (their real "
        "shape), 'parametric' draws them from a fitted multivariate t with "
        "well and field offsets. Default 'empirical'. Alpha.",
    "ops_power_grid":
        "(dict, list or None) - The designs to simulate: design keys mapped "
        "to lists of values, such as {\"cells_per_gene\": [50, 200], "
        "\"effect_size\": [0.2, 0.5]}; a dict runs every combination and a "
        "list of dicts runs each sweep. A JSON file path also works. Empty "
        "sweeps cells per gene 10 to 1,000 against effect sizes 0.1 to 1 SD. "
        "Default None. Alpha.",
    "ops_power_sim_seeds":
        "(list) - The replicate seeds: every design is simulated once per "
        "seed, and the seeds fix every draw, so a rerun gives the same "
        "tables. Default [0, 1, 2]. Alpha.",
    "ops_power_effect_types":
        "(list) - The planted effect types swept when ops_power_grid names "
        "none: 'mean' (responding cells shift), 'variance' (they spread "
        "more) and 'subpopulation' (they move to a tighter new state). "
        "Default ['mean', 'variance', 'subpopulation']. Alpha.",
    "ops_power_scorers":
        "(list) - The analysis steps run on every simulated screen: 'etest' "
        "(per-gene E-tests against non-targeting cells), 'clustering' "
        "(profiles, PHATE and Leiden, and the planted complexes recovered; "
        "needs the clustering extra) and 'information' (the information a "
        "block of new features adds about genes). Default ['etest', "
        "'clustering', 'information']. Alpha.",
    "ops_deterministic_blas":
        "(bool) - Run the profile, atlas, flat-field and score phases with "
        "the BLAS and OpenMP libraries held at ops_blas_threads threads, so "
        "a re-run of the same settings file writes bit-identical profiles "
        "and metrics. Off leaves the thread count to the environment: faster "
        "on many cores, but the last digits of the PCA and TVN can then "
        "change from run to run. Default True. Alpha.",
    "ops_blas_threads":
        "(int) - How many threads the BLAS and OpenMP libraries get while "
        "ops_deterministic_blas holds them. The thread count changes the "
        "last digits of the single-precision PCA, which TVN with whitening "
        "epsilon 0 can enlarge, so a result is reproduced exactly only at "
        "the thread count it was made with: 2 reproduces the plate A Hybrid "
        "profile; files written before this setting ran with 1. Default 2. "
        "Alpha.",
    "ops_modules_runs":
        "(int) - How many resampled PHATE + Leiden runs the modules phase "
        "clusters the gene profiles in. Each run takes 90 % of the genes, "
        "resamples each gene's guides and has its own seed and resolution; "
        "how often a gene shares a cluster with a module's known core over "
        "these runs is one of the gates for a new module member. More runs "
        "give steadier co-membership and take longer. Default 100. Alpha.",
    "ops_modules_precomputed_embedding":
        "(bool) - Cluster the profile columns as they are in the modules "
        "phase, instead of standardising them and keeping the principal "
        "components that hold 99 % of the variance. Turn it on for weighted "
        "profiles, such as contrastive weighting, which standardising again "
        "would undo. Default False. Alpha.",
    "ops_modules_profiles":
        "(str or None) - The folder holding the genes.parquet and "
        "guides.parquet profile tables the modules phase clusters; its "
        "results go to a modules folder inside it. Empty takes the profile "
        "phase's folder, dst_root/ops_profile/<run>. Default None. Alpha.",
    "ops_modules_driver_profiles":
        "(str or None) - The robust z profile tables the modules phase reads "
        "each module's driving features from: a folder with genes.parquet "
        "and guides.parquet, or the two paths as a list. Empty uses the "
        "clustered profiles. Default None. Alpha.",
    "ops_eval_mitocarta":
        "(str or None) - The MitoCarta 3.0 table (Human.MitoCarta3.0.xls) "
        "the mitocarta phase scores clusterings against: which clusters are "
        "enriched for mitochondrial genes, and how well the profiles find the "
        "genes of the same sub-compartment (OXPHOS, mitoribosome, ATP "
        "synthase, membrane organisation). Default None. Alpha.",
    "ops_eval_external_modules":
        "(str or None) - A JSON file naming the published tables the "
        "mitocarta phase compares with: an external module table and the "
        "sub-modules to test for coherence in the consensus atlas, the "
        "published clusterings, and named clusters whose members and partner "
        "genes are followed. Default None. Alpha.",
    "ops_eval_arms":
        "(str, list or None) - The clusterings the mitocarta phase scores, "
        "in report order: a list, or a JSON file holding one, of entries with "
        "a label and any of a cluster assignment table, a profile file and a "
        "consensus atlas folder. Default None. Alpha.",
    "ops_mitotic_model":
        "(str or None) - A mitotic-cell classifier trained on labelled cells "
        "with spacr.ops_mitotic.train_mitotic_classifier. It calls "
        "mitotic cells when ops_mitotic_source is 'classifier', and serves "
        "ops_profile_cell_state and ops_mitotic_index_test. The "
        "file can run code when it is opened, so only models that were trained locally or are trusted should be used. Default None. Alpha.",
    "ops_mitotic_dna_z":
        "(float) - A cell is called mitotic when its nuclear mean DAPI "
        "intensity is this many robust standard deviations above its well's "
        "median and its nucleus is no larger than the median: condensed "
        "chromatin. Lower calls more cells mitotic. Default 3. Alpha.",
    "ops_mitotic_rule":
        "(str) - What the DNA rule of ops_mitotic_dna_z also asks of a "
        "mitotic nucleus: 'dna_area' (nothing more) or condensation terms "
        "joined by '+': 'texture' (evenly filled DNA), 'cv' (uniformly "
        "bright DNA), 'solidity' (a less convex nucleus) and 'halo' (DNA "
        "glowing past the nucleus mask), e.g. 'texture+cv'. Each term is a "
        "robust z against the well's cells, with the threshold of "
        "ops_mitotic_term_z. Default 'dna_area'. Alpha.",
    "ops_mitotic_term_z":
        "(dict, str or None) - The robust-z threshold of each term of "
        "ops_mitotic_rule, as a mapping or JSON text such as "
        "{\"texture\": 2.0}; a term not listed uses its built-in value "
        "(texture 2, cv -1, solidity -0.5, halo 2). Default None. Alpha.",
    "ops_seal_store":
        "(bool) - Store the measurement tables of a finished run inside "
        "measurements/spacr.duckdb, one file, instead of as Parquet parts. A "
        "project that is sealed already is sealed again at the end of every "
        "run, also with this off; spacr store unseal ends that. Default "
        "False. Alpha.",
    "ops_merged_root":
        "(str or None) - Folder the ph_merged phase writes merged/ (one "
        "compressed array file per phenotype field: channels, nucleus, cell "
        "and cytoplasm masks, ownership flags) and the ph_crops phase "
        "writes its crops to. Point it at network storage to keep the "
        "working database on local disk. Empty uses dst_root. Default None. "
        "Alpha.",
    "ops_merged_flatfield":
        "(bool) - Divide the channels the ph_merged phase stores by the "
        "plate's flat-field maps, as (I - b) / F + b, when the maps exist. "
        "Off stores the projected raw counts. Default True. Alpha.",
    "ops_merged_dtype":
        "(str) - How ph_merged stores the channels: 'uint16' rounds them "
        "back to camera counts and halves the disk use; 'float32' keeps the "
        "flat-field-corrected values unrounded. Default 'uint16'. Alpha.",
    "ops_merged_save_sbs":
        "(bool) - Reserved for also storing the sequencing stacks under "
        "merged/sbs; not built yet, so the phase only reports it. Default "
        "False. Alpha.",
    "ops_crop_per_guide":
        "(int or None) - How many cells of each targeting guide the "
        "ph_crops phase cuts per well, chosen at random with ops_crop_seed. "
        "Empty cuts every owned, linked cell. Default None. Alpha.",
    "ops_crop_image_format":
        "(str) - Format for phenotype cell crops. ome-zarr keeps native "
        "pixels and optional cell/nucleus masks in committed per-well "
        "pools; tiff-tar keeps the legacy TIFF tar archives. Saved settings from "
        "before schema 949 retain tiff-tar. Default ome-zarr. Alpha.",
    "ops_crop_size":
        "(int or None) - Empty (the default) saves each cell's bounding box "
        "at its own size, plus crop_margin_px. A number cuts a fixed square "
        "window of that side instead, centred on the cell mask's centroid, "
        "with the pixels outside the cell set to 0; crop_margin_px must then "
        "be 0, and each crop row records the size. Settings "
        "saved before schema 1163 keep their 96-pixel windows. Default None. "
        "Alpha.",
    "ops_crop_channels":
        "(str or None) - Which phenotype channels the crops hold, "
        "comma-separated, in that order. Empty keeps every channel of "
        "ops_ph_channels. Default None. Alpha.",
    "ops_crop_flatfield":
        "(bool) - Correct each field with the plate's flat-field maps "
        "before cutting its crops, so a cell at the corner of a field is as "
        "bright as the same cell at its centre. The crops stay raw "
        "otherwise: no per-crop stretch. Default True. Alpha.",
    "ops_crop_seed":
        "(int) - Seed of the random choice of cells per guide "
        "(ops_crop_per_guide). The same seed picks the same cells in every "
        "run. Default 0. Alpha.",
    "ops_crop_all_nt":
        "(bool) - With ops_crop_per_guide set, still cut every "
        "non-targeting cell, the control set crops are compared against. "
        "Default True. Alpha.",
    "ops_crop_control_fraction":
        "(float) - Also cut this share of all owned, whole cells, linked or "
        "not, chosen by a stable hash of plate, well, site and label so the "
        "choice does not depend on run order or genotype. 0 turns it off. "
        "Default 0.01. Alpha.",
    "ops_crop_masks":
        "(bool) - Store each crop's mask with it (1 = the cell, 2 = its "
        "nucleus) as a separate mask channel, so a reader can tell the "
        "cell from its neighbours in a bounding-box crop. Settings saved "
        "before schema 1163 keep False. Default True. Alpha.",
    "ops_max_files_per_folder":
        "(int) - Most crops one shard holds and most files one folder of "
        "the crop store holds; more go to the next shard or to a part-NNNN "
        "subfolder. Folders of millions of files take minutes to list on "
        "network storage. Default 10,000. Alpha.",
    "ops_ph_secondary_channels":
        "(str or None) - For a plate whose phenotype channels were imaged "
        "in two acquisitions, the channels the second one contributes, "
        "comma-separated (for example AF750). They are read from the second "
        "acquisition's files and moved by the registration shift; the other "
        "channels come only from the first. Do not name a channel that the "
        "first also holds in a stack: the whole stack then counts as the "
        "second acquisition. Empty: the channels only a later folder of "
        "ops_ph_acquisitions holds, if any. Default None. Alpha.",
    "ops_ph_secondary_window":
        "(int) - Side in pixels of the centre square the registration shift "
        "is measured on. Larger is slower and more robust in sparse fields. "
        "Default 1024. Alpha.",
    "ops_ph_secondary_min_ncc":
        "(float) - Smallest normalised cross-correlation, from 0 to 1, of "
        "the registration pair at a field's own shift for that shift to be "
        "kept under ops_ph_register_files 'shift_ncc'. On Funk plate B correct "
        "shifts give 0.96 to 0.99 and wrong ones 0.23 or less. Default 0.8. "
        "Also the threshold of one-stain file pairs under "
        "ops_ph_register_files 'ncc'. Alpha.",
    "ops_ph_register_files":
        "(str) - How the phenotype files of a field are aligned. 'ncc' "
        "registers every file to the one holding ops_ph_register_target, per "
        "field when the NCC passes, else by a per-well model; a well that "
        "fails the registration QC stops. 'none' stacks the files as "
        "acquired. The others move only ops_ph_secondary_channels by one "
        "whole-pixel shift per field: 'shift_ncc' keeps shifts that reach "
        "ops_ph_secondary_min_ncc, else a per-well model; "
        "'shift_running_median' replaces shifts over 12 px from the median of"
        " earlier fields; 'shift_running_median_no_fallback' keeps all. "
        "Default 'ncc'. Alpha.",
    "ops_ph_register_target":
        "(str) - The channel whose file every other phenotype file is "
        "registered to under ops_ph_register_files 'ncc'. Exactly one file "
        "of a field holds it. Default 'DAPI'. Alpha.",
    "ops_ph_register_sources":
        "(dict) - File token to the channel registered for that file, for "
        "example {\"A594\": \"A594\"}. The file's other channels take its "
        "transform. Unset: the first channel of the file not in "
        "ops_ph_register_never. Default None. Alpha.",
    "ops_ph_register_never":
        "(list) - Channels never used to register a file, because they show "
        "too little structure. A file holding only these takes the transform "
        "of another file of its acquisition (ops_ph_register_riders), or "
        "the run stops naming it. Default ['AF750']. Alpha.",
    "ops_ph_reimage_measure":
        "(list) - Channels measured from a re-image folder (the reimage "
        "entry of ops_ph_acquisitions) instead of from the earlier file that "
        "also holds them, for example ['GFP'] for the GFP re-image of Funk "
        "plates D, F and 025A. Either file is registered to the target file "
        "under ops_ph_register_files 'ncc'. A field without its re-image "
        "file is left out and listed. Default [] (the earlier, "
        "in-stack plane is measured). Alpha.",
    "ops_ph_register_riders":
        "(dict) - Channel of ops_ph_register_never to the channel whose file "
        "a file holding only such channels takes its transform from, within "
        "the same acquisition. AF750 shows no registrable structure on the "
        "Funk plates, so its own file takes the transform of the A594 file. "
        "A file with no such partner stops the run, naming the file. Default "
        "{'AF750': 'A594'}. Alpha.",
    "ops_ph_register_bandpass_sigmas":
        "(list) - The two Gaussian widths, in pixels, of the difference of "
        "Gaussians applied to both planes of a pair of two different stains "
        "before the phase correlation and the NCC. The small width removes "
        "pixel noise, the large one the illumination. Default [1.0, 8.0] "
        "(20X). Alpha.",
    "ops_ph_register_min_ncc_bandpass":
        "(float) - Smallest NCC, from 0 to 1, on band-passed planes of a "
        "pair of two different stains for a field to keep its own shift; "
        "other fields take the per-well model's. Band-passed NCC of two "
        "stains is lower than one-stain NCC. Funk CI crops: 0.66 to 0.80 at "
        "the correct shift, at most 0.33 at shifts 15 px or more away. "
        "Default 0.5. Alpha.",
    "ops_ph_register_estimators":
        "(list) - The estimators a pair of two different stains tries, in "
        "order, under ops_ph_register_files 'ncc'. 'bandpass' is always "
        "first. 'edge' is tried when band-pass fails its NCC and one side of "
        "the pair is the nuclear stain (DAPI): it compares the nuclear rim "
        "in DAPI with the rim of the nuclear hole in the sum of the "
        "cytoplasmic stains. A pair of one stain always uses phase "
        "correlation on the raw planes. The estimator kept is in the method "
        "column of ops_phenotype_registration. Default ['bandpass', 'edge']; "
        "settings saved before schema 1175 keep ['bandpass']. Item 1212b. "
        "Alpha.",
    "ops_ph_register_edge_sigmas":
        "(list) - The two Gaussian widths, in pixels, of the edge estimator: "
        "the gradient magnitude width and the width of the blur subtracted "
        "from it. Default [2.0, 16.0] (20X). Alpha.",
    "ops_ph_register_min_ncc_edge":
        "(float) - Smallest NCC, from 0 to 1, of the edge planes at the edge "
        "estimate for a field to keep its own shift. Edge-plane NCC is low "
        "even when the estimate is correct. PERISCOPE, 34 fields: 0.099 to 0.295 at the "
        "kept estimates, at most 0.058 at shifts 15 to 40 px away. Chosen on "
        "those 34 fields and not tested on a held-out set. Default 0.08. Alpha.",
    "ops_ph_register_max_spread_edge":
        "(float) - Largest distance, in pixels, of the edge estimate in any "
        "quarter of the registration window from the estimate on the whole "
        "window, for a field to keep its own edge estimate. A file offset is "
        "the same in every quarter. PERISCOPE: an unrelated "
        "field pair spreads over 300 px. Chosen on 34 PERISCOPE fields and "
        "not tested on a held-out set. Default 3.0 px. Alpha.",
    "ops_ph_register_fallback":
        "(str) - The shift of a field whose own estimate is rejected; an "
        "accepted field always keeps its own. 'local_median': the median "
        "shift of the accepted fields beside it in site order "
        "(ops_ph_register_neighbours), corrected for their distance when the "
        "well allows a fit. Without one, the field is left out, listed in "
        "ops_field_exclusions and counted in ops_max_failed_field_share. "
        "'model': a per-well model of shift against position; the well fails "
        "when its fields do not follow it. Default 'local_median'; settings saved before schema 1176 keep "
        "'model'. Item 1212c. Alpha.",
    "ops_ph_register_neighbours":
        "(int) - How far, in site numbers, an accepted field may lie from a "
        "rejected one to lend it its shift under ops_ph_register_fallback "
        "'local_median'. 2 means up to two fields before and two after. On "
        "one Funk well 1 to 10 predict a field equally well, and 1 left one "
        "field without a neighbour. "
        "Default 2. Alpha.",
    "ops_ph_register_weak_ncc":
        "(float) - Smallest band-pass NCC, from 0 to 1, at which a field "
        "under ops_ph_register_min_ncc_bandpass keeps its own shift, if edge "
        "failed too and the shift lies within 2 px of the one its neighbours "
        "give ('own_weak'). Used under ops_ph_register_fallback "
        "'local_median'. Stains of different fields reached 0.206 on 870 "
        "Funk pairs; right shifts on one Funk well went down to 0.28. "
        "Default 0.25. Alpha.",
    "ops_ph_register_min_accepted":
        "(float) - Smallest share, from 0 to 1, of a well's fields whose own "
        "shift must be accepted under ops_ph_register_fallback "
        "'local_median'. Below it the well stops before segmentation. "
        "Default 0.9. Alpha.",
    "ops_ph_register_max_residual":
        "(float) - Largest median distance, in pixels, between the shift of "
        "the accepted fields and the shift measured in the field corners, "
        "on pixels the first estimate does not use. Above it the well stops "
        "before segmentation. The stains and the estimator are the same, so "
        "it is not an independent method and cannot see a fixed offset "
        "between two stains. Not checked when the "
        "border outside ops_ph_secondary_window is under 128 px. Default 2.0 "
        "px. Alpha.",
    "ops_ph_register_linear":
        "(str) - Where the rotation and scale of a second acquisition come "
        "from. 'field': measured inside its fields, from the shifts of the "
        "four field corners, pooled over the well. They are applied only "
        "when enough fields have them and the halves of the well agree; "
        "otherwise the report gives the reason and the corner error left. "
        "'stage': taken from how the shift changes with field position, and "
        "not applied when over 5 % of the fields lie more than 3 px from that "
        "model. Files of one acquisition always use 'stage'. Default "
        "'field'; settings saved before schema 1181 keep 'stage'. Item "
        "1219. Alpha.",
    "ops_ph_secondary_warp":
        "(str) - How a phenotype file's transform in ops_phenotype_registration "
        "is applied when its channels are read. 'affine' resamples the file "
        "with the stored translation and linear part (rotation and scale "
        "across the field), at ops_ph_secondary_warp_order, after its "
        "flat-field correction in its own frame; output pixels that sample "
        "outside the file are 0 and lower the per-cell secondary_coverage. "
        "'translation' applies the translation only, rounded to whole pixels, "
        "as stamps before schema 1166 do. Stored images are not changed. "
        "Default 'affine'. Item 1212. Alpha.",
    "ops_ph_secondary_warp_order":
        "(int) - Interpolation order of the resampling that "
        "ops_ph_secondary_warp 'affine' applies to a registered file: 1 is "
        "bilinear (a weighted mean of the four nearest pixels), 0 takes the "
        "nearest pixel and leaves every value unchanged. Default 1. Item "
        "1212. Alpha.",
    "ops_ph_min_channel_coverage":
        "(float, 0 to 1, or None) - Smallest share of an object that a shifted "
        "channel must cover. The shift that aligns a channel leaves a rim "
        "without an image. Below the limit the features of that channel, "
        "alone or with another channel, are left empty for the cell, nucleus "
        "or cytoplasm; the cell, its genotype and its other channels stay. "
        "The features of the ring around an object are left empty when a "
        "pixel within its reach has no image. Default 1: every pixel needs "
        "an image. Below 1, and with None, pixels without an image are "
        "measured as 0. Item 1289. Alpha.",
    "ops_ph_shifted_pixels":
        "(str) - Which pixels the features and crops of a shifted channel are "
        "made from. 'recorded': each pixel is the nearest pixel of the "
        "image as it was recorded, so the channel lies at most half a pixel "
        "off along each axis, and frac_high90 and frac_low10 compare with the "
        "percentiles of the pixels that have an image. 'resampled': a shift "
        "by a fraction of a pixel mixes neighbouring pixels "
        "(ops_ph_secondary_warp_order), which changes fine texture by a "
        "different amount in each field. Masks are made from the resampled "
        "image with both values. Default 'recorded'. Item 1295. Alpha.",
    "ops_ph_measure_gpu":
        "(bool) - Measure the intensity and texture features on the CUDA "
        "card. It is faster; the values agree with the CPU measurement to "
        "float precision except skew and kurtosis, which can differ "
        "slightly. Default False. Alpha.",
    "ops_cross_field_ownership":
        "(bool) - Give every cell that overlapping phenotype fields both "
        "imaged exactly one owner field (phase ph_ownership, also run with "
        "the merge), and keep only that copy in the merge, the aggregate, "
        "the phenotype tables, merged/ and the crops. Off: every copy that "
        "does not touch its field edge counts, so a cell in the overlap of "
        "two fields counts twice. Default True (False before settings "
        "schema 963). Alpha.",
    "ops_cross_field_metric":
        "(str) - How the copies of one cell are found: 'centroid' pairs "
        "whole copies whose nucleus centroids, in stitched coordinates, are "
        "mutual nearest neighbours within ops_cross_field_radius_px, and "
        "needs no label images; 'overlap_fraction' compares the cell masks "
        "and divides the shared pixels by the smaller mask; 'iou' divides "
        "them by the union. Default 'centroid' ('overlap_fraction' before "
        "settings schema 963). Alpha.",
    "ops_cross_field_min_overlap":
        "(float) - Smallest score, in (0, 1], at which two masks of "
        "overlapping fields count as the same cell, for the mask metrics. "
        "Lower merges more neighbours into one cell; higher splits cut "
        "copies from their whole twin. Default 0.5. Alpha.",
    "ops_cross_field_radius_px":
        "(float) - Largest distance, in phenotype pixels, between the "
        "nucleus centroids of two whole copies of one cell once both are "
        "placed in the stitched well, for the 'centroid' metric. Copies "
        "are paired only when each is the nearest of the other, so the "
        "radius can exceed the registration residual. Default 24.0. "
        "Alpha.",
    "ops_cross_field_rule":
        "(str) - Which copy owns the cell: 'nearest_centre', the copy from "
        "the field whose centre is nearest the cell centroid among the "
        "fields that hold the cell whole, ties to the lower field; a cell "
        "cut by the edge of every field that holds it has no owner. "
        "'largest', the largest copy, whole or cut, is deprecated and "
        "reproduces runs made before settings schema 963. Default "
        "'nearest_centre'. Alpha.",
    "ops_cross_field_owner_centroid":
        "(str) - Which field owns a cell seen in two or more fields, for "
        "'nearest_centre'. 'nucleus_linked': the field whose centre is "
        "nearest the mean of the cell's nucleus copies not cut by their "
        "field edge (all copies when every nucleus is cut); else the nearest "
        "field with a whole copy; ties to the lowest field; a cell cut in "
        "every field is an unowned edge exclusion. 'linked' averages the "
        "whole-cell copies; 'linked_970' reproduces schema 970 to 1003; "
        "'per_copy' (each copy against its own field centre) runs before "
        "970. Default 'nucleus_linked'. Alpha.",
    "ops_label_prefetch":
        "(int) - How many phenotype fields the cross-field ownership "
        "(ph_ownership and spacr store reown-fields) reads ahead of the one "
        "it works on, each on its own thread, so a slow disk or NAS is read "
        "while it computes. Memory grows by about one field of label images "
        "per field read ahead. 0 reads one field at a time. It never changes "
        "the owners. Default 2, kept low so a shared NAS is not flooded. Alpha.",
    "ops_rescue_max_clipped":
        "(float or None) - The largest share of a rescued seam cell's moved "
        "mask that other cells of the nearest field may hold before the "
        "rescue is redone with the unclipped mask or, when that overlaps a "
        "cell the field owns, left missed ('clipped_rescue'). None (the "
        "default) demotes nothing: every rescue stays a rescue and its "
        "rescue_clipped_fraction is still recorded. 0.05 is the 20-cell "
        "pilot value of item 1139g, not yet validated. Alpha.",
    "ops_cross_field_whole_margin_px":
        "(int) - How many field pixels a cell copy must keep clear of its "
        "field's edge to count as whole, and so be able to own its cell. A "
        "segmentation often leaves the last row or column of a field "
        "unlabelled, so a cut edge sliver can stop 1 or 2 px short of the "
        "edge and still count as whole; 2 or 3 makes such a copy a cut one, "
        "and a whole copy in a neighbouring field owns the cell instead. "
        "The distance is cell_edge_distance_px of the mask pass and the "
        "ownership table. Default 0, the rule before it: only a copy that "
        "touches the edge is cut. Item 1209. Alpha.",
    "ops_rescue_bias_threshold":
        "(float) - The clipped fraction (rescue_clipped_fraction, 1 - rescued "
        "area / source area) above which a rescued seam cell is flagged "
        "rescue_biased: its clipped mask moves the core features more than "
        "measuring the same cell in another field does. The flag is written "
        "to the ownership table and the aggregate's cell table; it demotes "
        "nothing (that is ops_rescue_max_clipped). Default 0.041, PROVISIONAL: "
        "calibrated on one well only (tools/clipped_rescue_bias_1139g.py, "
        "95 % CI 0.036 to 0.047). Item 1181. Alpha.",
    "ops_profile_include_biased_rescues":
        "(bool) - Whether rescued seam cells flagged rescue_biased (see "
        "ops_rescue_bias_threshold) go into the guide and gene profiles "
        "(robust z, TVN, profile phase). Off by default: they keep their "
        "genotype calls and still count in n_cells and the mitotic counts, "
        "but no profile averages their features; n_cells_profiled counts the "
        "cells a profile uses, and a guide or gene with only biased rescues "
        "keeps a NaN row marked 'all_rescues_biased'. Settings files saved "
        "before schema 1158 include them, as they ran. The threshold is "
        "provisional. Item 1181. Alpha.",
    "ops_owner_link_inherit":
        "(str) - Which sequencing nucleus the owner copy of a cell gets. "
        "'inherit_nn': the nucleus any copy of the cell seen in two or "
        "more fields was linked to, so the owner carries the genotype and "
        "the other copies carry none; a cell with no link on any copy "
        "takes the nearest sequencing nucleus within 3 px that no other "
        "cell is linked to. 'inherit': the first part only. Copies linked "
        "to two different nuclei are reported as a conflict and left as "
        "the merge linked them. 'off': the link stays on the copy the "
        "merge gave it, as in settings files saved before schema 982. "
        "Default 'inherit_nn'. Alpha.",
    "ops_cross_field_policy":
        "(str) - What the aggregate does with the copies: 'owner_only' "
        "keeps the owner copy of each cell and nothing else; 'one_per_cell' "
        "keeps one genotyped row per physical cell, the owner when it was "
        "linked, else the largest linked copy; 'flag_only' writes the "
        "ownership table and changes nothing else. Default 'owner_only' "
        "('one_per_cell' before settings schema 963). Alpha.",
    "ops_reference_counts":
        "(str or None) - A published per-guide count table (columns guide, "
        "gene, count; CSV, TSV or Excel), for example Funk et al. 2022's "
        "supplementary counts. The report phase ranks spaCR's count of "
        "every guide and gene against it (Spearman's rho with a shuffled "
        "control). Empty skips the comparison. Default None. Alpha.",
    "ops_reference_counts_level":
        "(str) - Which spaCR counts the report compares with "
        "ops_reference_counts: 'sbs' counts decoded sequencing nuclei per "
        "guide, 'phenotype' the linked, owned cells the aggregate pooled; "
        "'sbs,phenotype' writes both. Each result names its level, so the "
        "two are never mixed. Default 'sbs'. Alpha.",
    "ops_reference_shuffles":
        "(int) - How many times the report permutes spaCR's counts across "
        "guides for the shuffled-label control of the rank correlation; it "
        "reports the 95th percentile of abs(rho). More is steadier and "
        "slower. Default 1000. Alpha.",
    "ops_reference_seed":
        "(int) - Seed of the shuffled-label control's permutations; the "
        "same seed gives the same control in every run. Default 0. Alpha.",
    "ops_retry_missing":
        "(bool) - Try again the phenotype fields an earlier run found missing "
        "or unreadable in the source (recorded in "
        "ops_missing_fields_<well>.parquet). Off, a resumed run skips them, "
        "so a well with fields absent from a public download still "
        "finishes. Default False. Alpha.",
    "ops_max_failed_field_share":
        "(float) - The share (0 to 1) of the fields of a well that a phase may "
        "leave out. A field counts when an image file could not be read (a "
        "truncated or damaged TIFF) or when it is in the raw files and missing "
        "in the output of the phase. A file is read twice, then the field is "
        "skipped and listed under failed_fields in ops_report.json. "
        "Fields that earlier runs left out "
        "and that are still unprocessed count too. The total is the fields of "
        "the well in the tile index, or the fields selected by ops_sites or "
        "ops_ph_sites. Above this share the well fails with the count, the "
        "total and the first paths. 0 allows none; 1 allows any number. "
        "Default 0.01 (1 %).",
    "ops_raw_exclusions_file":
        "(str) - CSV or JSON list of raw tiles known to be damaged, with columns "
        "plate, well, phase (sbs or phenotype), cycle, site, channel and reason. "
        "The field of each listed tile is left out of every phase that reads it, "
        "recorded with kind declared_source_damage, and not counted toward "
        "ops_max_failed_field_share. A row of this plate that matches no tile "
        "stops the run, naming the row. Empty: no list. Default ''.",
    "ops_crop_flat_mean_one":
        "(bool) - Scale each flat-field map to a mean of 1 over the field "
        "before the crops are corrected with it, as the plate A gene-class "
        "crops were cut; off divides by the maps as stored, as merged/ and "
        "the measurement do. Default False. Alpha.",
    "ops_decode_preset":
        "(str) - A named set of decode settings applied to every decode key "
        "this settings file leaves at its default. 'rule_a_s2' is the final "
        "rule of the decode-yield study: refined spot registration, "
        "library-calibrated base calls, territory attribution, "
        "quality-weighted votes, the runner-up one-mismatch rule, the pixel "
        "fallback and a decoy FDR report. On plate A of Funk et al. 2022 it "
        "assigned 74.4 % of nuclei at 0.065 false calls per 100. 'none' "
        "is the plain decode, the default before spaCR 1.5.1.8. Default "
        "'rule_a_s2'.",
    "ops_registration_refine_px":
        "(int) - Under ops_channel_registration 'spots_refine', a believed "
        "spot registration this many pixels or fewer from the background "
        "answer replaces it, so a small residual shift is corrected instead "
        "of kept. Larger lets the spots move more channels. Default 3.",
    "ops_spot_min_peak":
        "(float) - How far a spot registration's peak must stand above the "
        "mean of its correlation surface to be believed, under 'spots' and "
        "'spots_refine'. Higher trusts the spots on fewer channels; a field "
        "with no reads peaks at a few. Default 20.",
    "ops_spot_overrule_share":
        "(float) - The spots overrule a background registration only where "
        "the spot surface at the background's shift is below this share of "
        "the spot peak. Lower overrules less often. Default 0.5.",
    "ops_decode_library_calibration":
        "(bool) - Learn each cycle's four base axes from the reads the "
        "guide library names on their other cycles, then unmix every read "
        "of that cycle with them. It corrects channel drift a single "
        "unmixing cannot. Decoys are never used to learn the axes, so the "
        "decoy FDR stays an independent check. Default True; "
        "ops_decode_preset 'none' and settings saved before schema 1171 "
        "keep False.",
    "ops_calibration_passes":
        "(int) - How many times the library calibration re-labels the reads "
        "from its own last calls before the final call. More passes settle "
        "the axes further and cost time. Default 2.",
    "ops_calibration_min_labels":
        "(int) - The fewest labelled reads each base needs in a cycle for "
        "the library calibration to fit that cycle; a cycle with fewer "
        "keeps the plain unmixing. Default 30.",
    "ops_decode_runner_up":
        "(bool) - Let a read one base from a guide count for it when the "
        "mismatched cycle was an uncertain call whose second-brightest "
        "channel is the guide's base. It recovers reads lost to one weak "
        "cycle without accepting arbitrary one-mismatch matches. Default "
        "True; ops_decode_preset 'none' and settings saved before schema "
        "1171 keep False.",
    "ops_runner_up_margin":
        "(float) - The largest base-call margin, 0 to 1, a mismatched cycle "
        "may carry for the runner-up rule to accept it. Lower accepts fewer "
        "corrected reads. Default 0.1.",
    "ops_decode_impute_missing_cycles":
        "(bool) - Let a base from a cycle that could not be measured, "
        "written N, match any base of a guide, under the new decode rules. "
        "Off leaves every read with an N unmatched, which costs the reads "
        "of fields that lost a cycle. Default True.",
    "ops_assign_by_cell_territory":
        "(bool) - Give a read that lies almost equally close to two nuclei "
        "to the nearer one instead of to neither. More nuclei get reads; a "
        "read between two touching nuclei can land on the wrong one. "
        "Default True; ops_decode_preset 'none' and settings saved before "
        "schema 1171 keep False.",
    "ops_tie":
        "(float) - How close, in pixels, a read's two nearest nucleus "
        "boundaries may lie before the read is called ambiguous, under the "
        "new decode rules. Ambiguous reads are dropped unless "
        "ops_assign_by_cell_territory is on. Default 1.",
    "ops_decode_quality_weighted":
        "(bool) - Weight each read's vote by its base-call quality, so a "
        "clean read outvotes a doubtful one, instead of counting every read "
        "once. Default True; ops_decode_preset 'none' and settings saved "
        "before schema 1171 keep False.",
    "ops_vote_weight_floor":
        "(float) - Added to every quality weight, so a read of quality 0 "
        "still carries a small vote. Higher moves the weighting toward a "
        "plain count. Default 0.05.",
    "ops_read_distance_weight":
        "(str) - Weights each read's vote in the guide call by its distance "
        "to its nucleus. The distance is measured from the edge of the "
        "nucleus disc, and a read inside the disc has distance 0. 'off' "
        "keeps today's vote. 'decay' multiplies the read's weight by "
        "exp(-distance / ops_read_distance_decay_px), and 'distance_only' "
        "uses that term without the quality weight. A guide supported by "
        "one read then needs its quality times this term to reach "
        "ops_single_read_quality. It acts in the decode rules only, for "
        "example with ops_decode_preset 'rule_a_s2'. Default 'off'. Alpha.",
    "ops_read_distance_decay_px":
        "(float) - The decay length, in pixels, of ops_read_distance_weight. "
        "A read this far beyond the nucleus edge keeps about a third of its "
        "weight. Default 4. Alpha.",
    "ops_read_distance_interior_px":
        "(float) - Reads up to this distance, in pixels, from the nucleus edge "
        "keep their full weight under ops_read_distance_weight. Higher lets "
        "reads farther out count fully. Default 0. Alpha.",
    "ops_read_distance_min_weight":
        "(float) - The smallest distance term of ops_read_distance_weight, so "
        "a far read never counts as zero. Default 0.05. Alpha.",
    "ops_read_neighbour_discount":
        "(float) - Weighs down a minority guide when the same guide has the "
        "most reads in a neighbouring cell, with ties kept. Neighbours are "
        "nuclei whose discs come within ops_read_neighbour_reach, or touching "
        "cells in the spacer-prefix decode. 1 is off and 0 ignores flagged reads. "
        "The spacer-prefix decode uses the discount with 'weighted_majority'; "
        "under 'recipe_simple', ops_prefix_bleed_in_recipe enables ignoring "
        "flagged minority barcodes. A notice reports paths where the default "
        "cannot act. Default 0.25.",
    "ops_read_neighbour_reach":
        "(float or None) - Under the decode rules, how close two nucleus "
        "discs must come, in pixels, for ops_read_neighbour_discount to treat "
        "them as neighbours. It is apart from ops_footprint, so a narrow "
        "footprint still discounts reads bled from a nucleus farther away. "
        "Empty uses ops_footprint. Default 10; settings files saved before "
        "schema 966 keep empty.",
    "ops_sbs_cell_method":
        "(str) - Makes SBS cells, one grown from every SBS nucleus, in the "
        "decode or in the sbs_cells phase (a decode reuses the cells that "
        "phase stored when their weights and settings match), for comparing masks and so reads can be given to whole "
        "cells (ops_read_assignment 'cell_mask'). 'cellpose': the cell probability of Cellpose "
        "(ops_sbs_cell_model) on the base-channel proxy. 'watershed': the "
        "proxy above ops_sbs_cell_threshold. Masks go to sbs/fov.ome.zarr and "
        "the pairing to the ops_sbs_cells store table; a nucleus without a "
        "cell has has_cell False. 'off' makes none. Default 'off'. Alpha.",
    "ops_sbs_cell_model":
        "(str) - Changes the cells ops_sbs_cell_method 'cellpose' grows: the "
        "Cellpose model whose cell probability on the SBS base-channel proxy, "
        "with the nucleus stain as second channel, is the cell foreground. "
        "Each nucleus then grows its own cell inside it. Only read when "
        "ops_sbs_cell_method is 'cellpose'. Default 'cpsam'. Alpha.",
    "ops_sbs_cell_threshold":
        "(float or None) - Lower gives larger SBS cells that reach more reads "
        "but more background: the value of the SBS base-channel proxy (the "
        "median-subtracted mean of every base channel and cycle, smoothed by "
        "2 px) above which ops_sbs_cell_method 'watershed' counts a pixel as "
        "cell. Empty uses the Otsu threshold of each field. Only read with "
        "'watershed'. Default None. Alpha.",
    "ops_read_assignment":
        "(str) - Which nucleus a read or a fallback pixel belongs to. "
        "'nucleus_reach': the nearest nucleus within ops_footprint. "
        "'cell_mask': the nucleus of the SBS cell it lies in. "
        "'nucleus_first': nearest-nucleus calls stand and an uncalled "
        "nucleus takes the reads of its SBS cell through the bleed gate "
        "(ops_nucleus_first_*; manual thresholds or a re-decode from the "
        "field cache). The last two need ops_sbs_cell_method. On Funk plate "
        "A (6 wells) the silver k0 error was 1.57 % for 'nucleus_reach', "
        "3.53 % for 'nucleus_first' and 5.72 % for 'cell_mask'. Default "
        "'nucleus_reach'. Alpha.",
    "ops_nucleus_first_bleed_curve":
        "(str) - The bleed curve the 'nucleus_first' gate reads: how often a "
        "read names the guide of a neighbour nucleus, by its distance to that "
        "neighbour and its place in its own cell. 'fit': measured on the "
        "field cache of the run when the well is re-decoded from it. 'arm2': "
        "the curve the paper measured. Or the path of a stored curve "
        "(a bleed panel or bleed pair table, or a JSON curve). Only read "
        "under ops_read_assignment 'nucleus_first'. Default 'fit'. Alpha.",
    "ops_nucleus_first_max_bleed":
        "(float) - Lower refuses more cell-mask calls near a neighbour with "
        "the same guide: the largest share of the reads behind such a call "
        "that the bleed curve may give to that neighbour. Pixel calls keep "
        "the gate of ops_pixel_ownership. Only read under ops_read_assignment 'nucleus_first'. "
        "Default 0.5. Alpha.",
    "ops_nucleus_first_min_reads":
        "(float) - Higher needs more evidence for a cell-mask call: the reads "
        "naming its guide that must be left once the reads the bleed curve "
        "gives to a neighbour are taken off. Only read under "
        "ops_read_assignment 'nucleus_first'. Default 1. Alpha.",
    "ops_ring_owner":
        "(bool) - A nucleus with no core read may take up to "
        "ops_ring_max_reads exact reads from the ring around it (ops_ring_min_px "
        "to ops_ring_max_px) when the next nucleus is ops_ring_margin_px "
        "farther. Needs ops_read_assignment 'nucleus_reach' and, unless "
        "ops_ring_require_cell_label is False, the SBS cells. On Funk plate A "
        "(6 wells) it added about 5 % genotyped cells; their split-read "
        "error was 8.5 points higher, the whole-well silver k0 error rose "
        "from 1.57 % to 3.03 %, and the decoy FDR was unchanged. Settings "
        "saved from schema 998 to 1151 keep it on. Default False. Alpha.",
    "ops_ring_margin_px":
        "(float) - Higher admits fewer ring reads: how many pixels farther the next-nearest nucleus must be than the nucleus a ring "
        "read goes to. Default 2. Alpha.",
    "ops_ring_min_px":
        "(float) - The inner edge of the ring, in pixels beyond the nucleus "
        "boundary; reads up to it are the core. Default 3. Alpha.",
    "ops_ring_max_px":
        "(float) - The outer edge of the ring, in pixels beyond the nucleus "
        "boundary; farther reads are never admitted. Default 7. Alpha.",
    "ops_ring_max_reads":
        "(int) - The most admitted ring reads a nucleus may have; a nucleus "
        "with more is refused as a likely sink of neighbour reads. Default 2. Alpha.",
    "ops_ring_require_cell_label":
        "(bool) - Admit a ring read only when the SBS cell label at the read "
        "is its nucleus. Needs the SBS cells (ops_sbs_cell_method); without "
        "them the decode refuses. Default True. Alpha.",
    "ops_ring_core_empty":
        "(bool) - Give ring reads only to a nucleus with no exact read in its "
        "core. Default True. Alpha.",
    "ops_ring_bleed_gate":
        "(bool) - Also refuse a ring read whose guide is the read call of "
        "the next-nearest nucleus, a likely bleed read. Default False. Alpha.",
    "ops_genotype_auto":
        "(bool) - Capped auto-genotyping (item 1109). After the decode, vote "
        "the stored field caches again over the read quality floor, the top-"
        "share gate and the ring margin (the minority read floor on the prefix "
        "path), measure the decoy FDR, split-read disagreement and silver k0 "
        "error of each setting, and report the setting with the most single-"
        "gene yield whose every error is at or below the smaller of its knee "
        "and default errors. Nothing is applied: the choice, table and figure "
        "go to results/ops_auto_genotype. Turns on ops_store_field_cache. "
        "Default False. Alpha.",
    "ops_err_decoy":
        "(bool) - Auto-genotyping measures and caps the decoy FDR "
        "(100 x ops_fdr_scale / k x decoy / real calls). Default True. Alpha.",
    "ops_err_split":
        "(bool) - Auto-genotyping measures and caps the split-read disagreement "
        "(needs tile overlaps; absent on the spacer-prefix path). Default True. Alpha.",
    "ops_err_silver":
        "(bool) - Auto-genotyping measures the silver k0 error, the share of silver "
        "cells called as another guide once their own reads are taken away; it caps "
        "the choice only when its 95 % interval lies beyond the interval of the "
        "setting the other caps choose. Default True. Alpha.",
    "ops_auto_reps":
        "(int) - Bootstrap replicates behind the 95 % intervals of auto-"
        "genotyping, resampling fields. More replicates give steadier intervals"
        " and a longer run. Default 2000. Alpha.",
    "ops_auto_seed":
        "(int) - Seed of the auto-genotyping bootstrap. The same seed gives the"
        " same intervals and the same choice on a re-run; another seed shows "
        "how much they move. Default 1. Alpha.",
    "ops_auto_min_silver":
        "(int) - The fewest silver cells auto-genotyping needs to measure the silver "
        "k0 error; below it the error is skipped and the report says so. "
        "Default 100. Alpha.",
    "ops_prefix_bleed_in_recipe":
        "(bool) - Under ops_prefix_quality_method 'recipe_simple', ignore a "
        "minority barcode that has the most reads in a touching cell when "
        "ops_read_neighbour_discount is below 1. Tied top barcodes remain. "
        "This can rescue calls blocked by neighbour bleed. Default False. Alpha.",
    "ops_decode_pixel_fallback":
        "(bool) - For a nucleus no read assigned, call the brightest pixels "
        "near it like reads and assign the guide at least two of them name "
        "exactly. It recovers nuclei whose spots fell below the read "
        "threshold. Under ops_decode_threshold_mode 'auto' a well keeps these "
        "calls only when their own decoy FDR is at most ops_decode_fdr_max; "
        "otherwise they are left out and the decode report counts them. "
        "Default True; ops_decode_preset 'none' sets False, as do settings "
        "files saved before schema 1169.",
    "ops_pixel_read_gate":
        "(bool) - Let the pixel fallback assign only nuclei whose reads named "
        "no guide, or named the same guide alone. Off, it also assigns "
        "nuclei whose reads tied between guides or split below "
        "ops_min_fraction, where its calls agree with other pipelines far "
        "less often. Default True; settings files saved before schema 964 "
        "keep False.",
    "ops_pixel_percentile":
        "(float) - Which pixels the pixel fallback calls: those above this "
        "percentile of the field's read score. Lower calls more pixels, "
        "slower and noisier. Default 97.",
    "ops_pixel_radius":
        "(float) - The wider reach, in pixels beyond a nucleus boundary, that "
        "ops_pixel_ownership 'read_rule' checks a pixel call against: the "
        "pixels within it must name the same guide. Under 'nearest_nucleus' "
        "it is how far a fallback pixel may lie and still vote. How far one "
        "may lie otherwise is ops_pixel_footprint. Default 10.",
    "ops_pixel_ownership":
        "(str) - Which nucleus a fallback pixel votes for. 'read_rule': the one"
        " a read there would go to, at ops_pixel_footprint with the read "
        "neighbour discount, and no pixel call when a neighbour within "
        "ops_read_neighbour_reach has that guide as its read guide, a read-less"
        " neighbour holds as many of its pixels, or pixels within "
        "ops_pixel_radius name another guide, so one amplicon cluster never "
        "genotypes two cells. 'read_reach': the same without that gate. "
        "'nearest_nucleus': the nearest nucleus within ops_pixel_radius "
        "(settings saved before schema 981). Default 'read_rule'.",
    "ops_pixel_footprint":
        "(float or None) - Under ops_pixel_ownership 'read_rule' or "
        "'read_reach', how far beyond a nucleus boundary, in pixels, a "
        "fallback pixel may lie and still vote for it, at most 15; reads keep "
        "ops_footprint. Empty uses ops_footprint, as settings files saved "
        "before schema 981 do. Not read under 'nearest_nucleus'. Default 5.",
    "ops_pixel_min_pixels":
        "(int) - How many exactly matching pixels must name a guide before "
        "the pixel fallback assigns it. Pixels of one spot repeat its call, "
        "so this counts pixels, not reads. Default 2.",
    "ops_pixel_min_fraction":
        "(float) - The share of a nucleus's matched pixels its guide must "
        "hold, with no tie, for the pixel fallback to assign it. Default "
        "0.6.",
    "ops_pixel_quality":
        "(float) - The weakest pixel call, as its worst cycle's margin from "
        "0 to 1, that votes in the pixel fallback. Higher assigns fewer "
        "nuclei at a lower decoy rate. Under ops_decode_threshold_mode 'auto' "
        "the value is chosen from ops_decode_auto_grid instead. Default 0.1; "
        "ops_decode_preset 'none' sets 0.2, as do settings files saved from "
        "schema 983 to 1168.",
    "ops_decoy_library_k":
        "(int) - How many base-shuffled decoy barcodes per guide are "
        "matched alongside the library. A nucleus assigned a decoy is "
        "dropped and counted, which estimates how many real calls are "
        "false; each decode then writes decode_fdr_<well>.json and "
        "per-field stats under results/ops_decode. 0 matches no decoys, "
        "so the false-call rate cannot be measured, and a decode with 0 "
        "stops unless ops_decoys_declared_off is True. "
        "Automatic and dataset thresholds need 1 or more. The decoys are "
        "shuffled with ops_decoy_seed. Default 4 (0 before schema 996).",
    "ops_decoy_seed":
        "(int) - Seed of the decoys: the decoy barcodes of the barcode decode "
        "(ops_decoy_library_k) and the decoy prefixes of the spacer-prefix "
        "decode (ops_prefix_decoy_k). The same seed draws the same decoys. "
        "ops_prefix_decoy_seed is the older name of this setting. Before "
        "schema 1178 the barcode decode always used seed 1. Default 1.",
    "ops_guide_scaffolds":
        "(list) - The constant sequences that follow the spacer in the guide "
        "construct, as DNA from the first base after it. A decoy "
        "or never-barcode control is not used when it "
        "is one substitution or less from any stretch of ops_guide_upstream "
        "joined to one of these sequences: reads that miss the spacer "
        "match such decoys and raise the reported false-call rate. Barcodes under 8 bases are not compared. An empty list compares "
        "with ops_guide_upstream only. Default: "
        "the SpCas9 scaffold and two with the longer hairpin (GTTTAAGAGCTA, "
        "GTTTCAGAGCTA). Settings saved before schema 1267 replay an empty list.",
    "ops_guide_upstream":
        "(str) - The vector sequence that ends at the base before the spacer, as "
        "DNA. It is compared with the decoys as ops_guide_scaffolds is. Empty "
        "compares with the scaffolds only. Default: the last 35 bases of the "
        "human U6 promoter. Settings files saved before schema 1267 replay an "
        "empty value. Item 1267.",
    "ops_decoy_max_run":
        "(int) - The longest run of one letter a decoy barcode, near-miss decoy "
        "or never-barcode control may hold. Cycles without signal are read as "
        "one letter, so a decoy with a longer run collects calls from them. 0 "
        "allows any run. Default 4. Settings files saved before schema 1267 "
        "replay 0. Item 1267.",
    "ops_decoy_multiplicity":
        "(str) - The k of the false-call rate, 100 x decoy calls / (k x real "
        "calls). 'built' counts the decoys used per guide: those that could be "
        "built, without the ones ops_guide_scaffolds, ops_guide_upstream and "
        "ops_decoy_max_run leave out. 'asked' takes ops_decoy_library_k or "
        "ops_prefix_decoy_k, reduced by the share left out. The two differ when "
        "the library is dense: of 314,084 decoys asked for at 10 bases, 47,932 "
        "could be built. Default 'built'. Settings files saved before schema "
        "1267 replay 'asked'. Item 1267.",
    "ops_decoys_declared_off":
        "(bool) - Allow a decode with ops_decoy_library_k 0. Without decoys "
        "the false-call rate (FDR) of the calls cannot be measured, so the "
        "decode report has no FDR and the FDR gate fails when gates are "
        "enforced. Off, such a decode stops with a message naming both "
        "settings. Default False; settings files saved before schema 1170 "
        "keep True. Item 1214.",
    "ops_fdr_scale":
        "(str or float) - The one multiplier of the decoy FDR for both decode paths (item 1129). 'auto' (default) is 1.0: FDR = 100 x decoy calls / (k x real calls), k being the decoys per guide of the run's own decoy library, with no empirical constant. A number overrides it (a wrong real match is then scaled by it). It is the starting scale and fallback when calibration has too little evidence; 'none' calibration keeps it fixed. Values below 1 count as 1. Before schema 1003 the barcode decode used 1.268 and the prefix decode 1.0; older files replay those. Default auto.",
    "ops_decode_threshold_mode":
        "(str) - How the rule (a) decode's thresholds are set. 'manual' uses the entered values. 'auto' tunes them well by well from "
        "decoys: half of the well's fields try every setting of "
        "ops_decode_auto_grid (and of ops_decode_auto_spot_grid, if set), "
        "the one ops_decode_auto_objective picks is used for the whole well, "
        "and the other half reports its FDR. Auto acts only on the rule (a) "
        "decode (ops_decode_preset rule_a_s2, a library, decoys); otherwise "
        "the thresholds stay as entered. It writes "
        "results/ops_decode/decode_thresholds_<plate>.csv. 'manual' was "
        "the default before 1.5.1.8. Default 'auto'.",
    "ops_decode_fdr_max":
        "(float) - The highest decoy-estimated false calls per 100 real "
        "calls that auto thresholds may accept (0.1 means 0.1 %). Used with "
        "ops_decode_threshold_mode 'auto' and objective 'recall_at_fdr'. A "
        "well where no setting meets it gets the setting chosen by "
        "ops_decode_auto_unreachable and auto_met False in its report. "
        "Default 0.1.",
    "ops_decode_fdr_per_source":
        "(bool) - Under ops_decode_threshold_mode 'auto', judge the "
        "pixel-fallback calls against ops_decode_fdr_max on their own: at a "
        "setting where their decoy FDR bound is above it, they are left out "
        "and the setting is judged on the read calls. On Funk plate A well A1 "
        "the fallback stood at 1.06 per 100 against 0.046 for the read calls, "
        "while the pooled 0.053 passed. The decode report gives each source's "
        "FDR (fdr_by_source) and the calls left out (pixel_fallback). Default "
        "True; settings files saved before schema 1169 keep False. Item 1214.",
    "ops_decode_auto_grid":
        "(dict) - The values auto thresholds try, as "
        "{'ops_single_read_quality': [...], 'ops_pixel_quality': [...]}; a "
        "threshold left out keeps its entered value. Empty uses the BMC "
        "study's grid: single-read quality 0.06, 0.08, 0.10, 0.12, 0.15, "
        "0.20, 0.25, 0.30 and 0.40 by pixel quality 0.10, 0.15, 0.20, 0.30 "
        "and 0.40. Default empty.",
    "ops_decode_auto_ci":
        "(bool) - Judge each auto setting by the upper end of its FDR's 95 % "
        "interval (1,000 field resamples) rather than by the estimate, so a "
        "setting is accepted only when the FDR is very likely at or below "
        "ops_decode_fdr_max. Default True.",
    "ops_decode_auto_tune_fraction":
        "(float) - The share of a well's fields, drawn at random, that "
        "auto thresholds choose on; the other fields only report the "
        "chosen setting's FDR and genotyped share. Default 0.5.",
    "ops_decode_auto_seed":
        "(int) - The seed of the random split of each well's fields for "
        "auto thresholds; the same seed gives the same split and the same "
        "choice on a rerun. Default 0.",
    "ops_decode_auto_spot_grid":
        "(list) - The read thresholds (ops_read_threshold, the spot strength "
        "a read needs) that auto thresholds try together with the call "
        "thresholds, so spot detection is tuned with calling. Each field is "
        "read once down to the lowest value. Empty keeps ops_read_threshold "
        "as entered and tunes the calling only; a joint grid to try is 150, "
        "200, 250, 315 and 400. Default empty. Alpha.",
    "ops_decode_auto_objective":
        "(str) - What auto thresholds maximise, in the OPS decode and in the "
        "spacer-prefix decode. 'recall_at_fdr' genotypes the most cells with "
        "a decoy FDR at or below the target (ops_decode_fdr_max, or "
        "ops_prefix_fdr_target_pct). 'f_score' takes the highest F-score of "
        "precision (one minus the FDR) and recall (the share of cells "
        "genotyped), weighted by ops_decode_auto_f_beta. Default "
        "'recall_at_fdr'. Alpha.",
    "ops_decode_auto_f_beta":
        "(float) - The weight of recall against precision in the 'f_score' "
        "objective: 1 weighs them equally, below 1 favours precision (fewer "
        "false calls), above 1 favours recall (more cells). Default 1. "
        "Alpha.",
    "ops_decode_auto_unreachable":
        "(str) - What auto thresholds use when no setting meets the FDR "
        "target. 'lowest_fdr' takes the setting with the lowest FDR reached "
        "and reports it; 'strictest' takes the strictest setting, as "
        "settings saved before item 942 do. Either way the report says "
        "auto_met False. Default 'lowest_fdr'. Alpha.",
    "ops_decode_target_fdr":
        "(float) - Optional hard cap, in decoy-estimated false calls per 100 "
        "real calls, for the dataset tuner (ops_decode_threshold_mode "
        "'dataset', item 1033). Under ops_decode_dataset_rule 'knee' a setting "
        "over the cap leaves the frontier, and the choice is used only if its "
        "held-out FDR is at or below the cap; empty means no cap. Under "
        "'target_gain' it is the target, and empty takes ops_brieflow_fair_fdr "
        "under ops_decode_target_fdr_reference 'brieflow', otherwise 0.06. "
        "Default empty. Alpha.",
    "ops_decode_dataset_rule":
        "(str) - How the dataset tuner chooses. 'beat_reference': among "
        "settings not beaten on both cells and errors, the one with the most "
        "genotyped cells that beats the Brieflow reference (the ops_brieflow_* "
        "yield, FDR and split-read limits), leaving out any whose split-read "
        "disagreement rises beyond ops_decode_split_guard, if it still wins on "
        "the held-out half; else 'knee' decides. 'knee': stop before the first "
        "step whose added calls carry a significantly higher error rate. "
        "'target_gain' (settings before schema 987): the most cells under "
        "ops_decode_target_fdr. Default 'beat_reference'. Alpha.",
    "ops_brieflow_yield":
        "(float) - The reference yield of the Brieflow call rule on the same "
        "reads: the share of the nuclei with a cell that it genotypes with "
        "one guide, counted on the same footing as the genotyped calls of "
        "spaCR (one call per cell, library guides only, decoys not counted), "
        "such as 0.605 on plate A A1. Used with ops_decode_dataset_rule "
        "'beat_reference' together with ops_brieflow_fair_fdr. Default "
        "empty. Alpha.",
    "ops_brieflow_split_read":
        "(float) - Optional reference split-read disagreement of the "
        "Brieflow call rule, such as 0.0276. Not recommended: the split-read "
        "check is built from reads that reach into the nucleus and favours "
        "spaCR by construction, so it is not a fair cap for Brieflow. Leave "
        "it empty; the dataset tuner already keeps the split-read "
        "disagreement of its choice from rising over the entered thresholds "
        "(ops_decode_split_guard). When given, a setting must also be at or "
        "below it to beat the reference. Default empty. Alpha.",
    "ops_decode_target_fdr_reference":
        "(str) - 'brieflow' marks ops_brieflow_fair_fdr on the frontier "
        "figure of the dataset tuner and, under ops_decode_dataset_rule "
        "'target_gain' with an empty ops_decode_target_fdr, makes it the "
        "target. Empty uses 0.06 there. Default empty. Alpha.",
    "ops_brieflow_fair_fdr":
        "(float) - The fair decoy FDR of the Brieflow call rule on the same "
        "reads, in false calls per 100 real calls, such as 0.056 on plate A "
        "A1. It is drawn on the frontier figure of the dataset tuner when "
        "given. Default empty. Alpha.",
    "ops_decode_split_guard":
        "(float) - How many points the split-read disagreement (calls that "
        "disagree with an independent read of the nucleus in an overlapping "
        "tile) of a dataset-tuned setting may rise over the entered "
        "thresholds, judged by the upper end of its 95 % interval. Used with "
        "ops_decode_threshold_mode 'dataset'. Default 0.1. Alpha.",
    "ops_decode_dataset_weights":
        "(dict) - The weight of each error share in the dataset tuner, as "
        "{'split': 1.0, 'decoy': 1.0}: 'split' is the split-read disagreement "
        "above that of the cleanest calls, 'decoy' the decoy FDR. The "
        "estimated errors of a setting are its genotyped calls times the "
        "weighted shares. Weights fitted to a known error come from "
        "spacr.ops_decode.calibrate_error_weights. Empty uses split 1 and "
        "decoy 1 under ops_decode_dataset_rule 'knee' and 'beat_reference', split 1 and decoy 0 "
        "under 'target_gain'. Default empty. Alpha.",
    "ops_decode_fdr_calibration":
        "(str) - How rule (a) sets the FDR scale. 'never' measures error calls on substitution-built barcodes through the same read and pixel votes: distance-two controls set the scale and distance-one controls report a check. It can raise or lower the entered scale, down to 1. Manual thresholds stay fixed while calibration runs. 'none' keeps ops_fdr_scale; 'shuffle' only raises it from three shuffled libraries; 'never+shuffle' takes the larger control-based scale. Never methods need decoys and keep the entered scale when evidence is insufficient. Default 'never'.",
    'ops_never_barcode_k':
        '(int) - Maximum substitution-built controls per guide in each never-barcode set, shared by full-barcode and spacer-prefix calibration. Fewer may be accepted when sequence constraints leave no candidate; 0 leaves calibration without control evidence, so it keeps the entered scale. Default 4. Alpha.',
    'ops_never_barcode_seed':
        '(int) - Nonnegative random seed for never-barcode substitution controls in both decodes. The same library and seed reproduce the same independent control sets. Default 1. Alpha.',
    'ops_never_barcode_sets':
        "(str) - Never-barcode passes in both decodes: 'n1_n2' measures distance-one and distance-two controls; 'n2' skips the distance-one report pass. Distance-two controls set the scale. A library with distance-one guide pairs needs N1 evidence and otherwise keeps the entered scale. Default 'n1_n2'. Alpha.",
    "ops_never_error_model":
        "(str) - How the control calls of the never-barcode calibration give the expected "
        "wrong calls, in both decodes. 'distance_2' multiplies the call rate of the "
        "distance-two controls by the library guides two substitutions away. "
        "'shells_background' also counts guides three substitutions away and calls that do "
        "not depend on distance, from the decoy and distance-two calls. On "
        "simulated reads 'distance_2' was "
        "7 to 32 % low and 'shells_background' between 18 % low and 11 % high. The value "
        "changes fdr_cal_pct and the FDR scale, and can change calls under auto thresholds. "
        "Default 'distance_2'. Alpha.",
    "ops_decode_skip_unplaced_sites":
        "(bool) - Decode only the sites the stitch placed and list the "
        "others in the decode and FDR reports. Off stops the well with an "
        "error when a site was not placed. Default True.",
    "ops_sbs_store_pixels":
        "(str) - Where the sequencing pixels are kept. 'both': every SBS cycle "
        "and channel plane of each field is written to the SBS image store "
        "(sbs/fov.ome.zarr, or images/sbs.ome.zarr in the v2 layout), "
        "exactly as the tiles hold it, and the tiles stay. 'store': the tiles "
        "of a field are deleted once the well is decoded and the stored "
        "planes are checked; a later decode then needs them back. 'raw': the "
        "tiles only. Default 'both'.",
    "ops_store_field_cache":
        "(bool) - Under the new decode rules, write each field's decode "
        "evidence -- every spot, its intensities, its two nearest nuclei "
        "and the fallback pixels -- to one Zarr store, cache/decode.zarr "
        "(decode_cache.zarr in the v1 layout). The decode QC reads it. A "
        "field takes about 13 "
        "MB. Default False.",
    "ops_decode_revote":
        "(bool) - Call a decoded well again from its stored field caches "
        "(<well>/decode_cache, written with ops_store_field_cache) instead of "
        "its images: the decode phase reads each cache, applies the decode "
        "rules of these settings and writes the same genotype tables and "
        "reports. Use it to apply a new decode rule, such as ops_ring_owner, "
        "to finished wells. The SBS cells are read from the run store, not "
        "made. ops_report.json records the revote, its source cache, the "
        "settings digest and the code. Default False. Alpha.",
    "ops_store_values_raw":
        "(bool) - With ops_read_mode 'log' (the default), also store each "
        "spot's unfiltered read per cycle and channel (values_raw, the 'raw' "
        "read) in the field cache, so a later evaluation can use raw "
        "intensities. The calls are unchanged and any threshold mode works; "
        "'raw' and 'auto' store it already. About 0.7 GB more per well. "
        "Default False.",
    "ops_read_cache_floor":
        "(float) - The field cache keeps every spot at least this strong, so "
        "a read threshold down to this value can be tried later from the "
        "cache without decoding the images again. Lower keeps more spots "
        "and makes the cache larger; the read threshold itself is not "
        "changed. Used only when the field cache is written. Default 100.",
    "ops_decode_qc":
        "(bool) - After the decode, train a model of what makes a genotype "
        "call a decoy: gradient boosting on a permissive decode of the "
        "stored field evidence, held-out fields and decoys, a sequence-only "
        "control and chance. Writes model_metrics.csv, shap_mean_abs.csv, "
        "permutation_importance.csv and model.json to "
        "results/ops_decode_qc. Turns on ops_store_field_cache with the "
        "spot features. Default False. Alpha.",
    "ops_decode_qc_model":
        "(str) - The false-call model: 'xgboost', the model of the "
        "decode-yield study, needs the optional xgboost package (pip "
        "install xgboost); 'hist_gbm' is scikit-learn's histogram gradient "
        "boosting and needs nothing extra. Default 'xgboost'. Alpha.",
    "ops_decode_qc_features":
        "(str or None) - The false-call model's features, separated by "
        "commas. Empty takes every per-call feature of the evidence table: "
        "read counts, matches and mismatches, read quality, per-cycle "
        "margins, spot shape, background and position. Default None. Alpha.",
    "ops_decode_qc_seed":
        "(int) - The seed of the false-call model, its SHAP sample and its "
        "bootstrap intervals. The held-out field draw keeps the study's "
        "seed 7. Default 0. Alpha.",
    "ops_decode_qc_bleed_panel":
        "(bool) - After the decode, write the bleed panel of the stored field "
        "cache: among the reads of a cell that are not its top guide, the share"
        " carrying the top guide of the second-nearest nucleus, against a null "
        "of random nuclei over 30 px away (500 draws, ops_decode_qc_seed), by "
        "distance from that neighbour and position in the cell, for all pairs, "
        "without sisters (found by geometry) and for sisters alone. Writes the "
        "tables and a figure per well to results/ops_decode_qc. Turns on "
        "ops_store_field_cache. Reads no images. Default False. Alpha.",
    "ops_decode_qc_depth_curve":
        "(bool) - After the decode, write the depth-recovery curve of the "
        "stored field cache: cells with at least 5 reads of one guide within 3 "
        "px and none of another keep 0 to 4 of them (5 draws each, "
        "ops_decode_qc_seed) and are voted again under the rule of the run; the"
        " shares recovered, called as another guide and not called are reported"
        " per number of reads kept, against silver guides permuted between "
        "cells. Writes the tables and a figure per well to "
        "results/ops_decode_qc. Turns on ops_store_field_cache. Reads no "
        "images. Default False. Alpha.",
    "ops_decode_qc_max_calls":
        "(int) - How many held-out calls the SHAP ranking of the false-call "
        "model is taken over, drawn with ops_decode_qc_seed; 0 takes every "
        "held-out call, slower on a plate. Default 20000. Alpha.",
    "ops_genotype_confidence":
        "(bool) - After the decode, give every genotype call a calibrated "
        "probability of being correct, learnt from the decoy calls with "
        "five-fold cross-fitting by field, and add it to ops_barcodes as "
        "genotype_confidence. Writes confidence_reliability.csv and "
        "confidence_metrics.json (AUC, ECE, shuffled-label AUC) to "
        "results/ops_decode_qc. Needs ops_decoy_library_k above 0. Default "
        "False. Alpha.",
    "ops_confidence_model":
        "(str) - Which model's error becomes genotype_confidence: "
        "'hist_gbm' (gradient boosting), 'logistic', 'isotonic' (the "
        "logistic score recalibrated), 'strata' (the decoy rate of matched "
        "read-count strata) or 'auto' (the lowest held-out log-loss). All "
        "are fitted and reported. Default 'hist_gbm'. Alpha.",
    "ops_confidence_calibration":
        "(str) - How a model's decoy probability becomes the error of a "
        "real call: 'target_decoy' scales it by ops_fdr_scale over "
        "ops_decoy_library_k and by the odds of a real call, so the errors "
        "add up to the decoy-estimated false calls; 'none' reports one "
        "minus the decoy probability. Default 'target_decoy'. Alpha.",
    "ops_confidence_bins":
        "(int) - How many bins the reliability curve has; each bin expects "
        "the same number of decoy calls. Default 10. Alpha.",
    "ops_confidence_seed":
        "(int) - The seed of the confidence models' subsampling, the "
        "shuffled-label control and the boosting. The default is the seed "
        "of the reference run. Default 20261107. Alpha.",
    "ops_confidence_min":
        "(float or None) - Drop genotype calls whose genotype_confidence is "
        "below this from ops_barcodes, and report how many were dropped. "
        "Empty keeps every call. Default None. Alpha.",
    "ops_compare_tables":
        "(str or None) - Other pipelines' per-cell genotype calls to "
        "compare with spaCR's, as name=path pairs separated by commas or a "
        "JSON object. Each table has one row per cell with well, site, y "
        "and x in that site's sequencing tile and call (empty when "
        "uncalled). Setting it runs the compare_calls phase after the "
        "decode; results go to results/ops_compare. Default None. Alpha.",
    "ops_compare_match_px":
        "(float) - How far apart, in pixels, two pipelines' nuclei may lie "
        "and still be matched as one cell; matches are mutual nearest "
        "neighbours. Larger matches more cells and risks pairing "
        "neighbours. Default 4. Alpha.",
    "ops_compare_fields":
        "(str or None) - Which fields to compare, as well:site pairs "
        "separated by commas. Empty compares every site the external tables "
        "hold. Default None. Alpha.",
    "ops_compare_match":
        "(str) - How compare_calls pairs spaCR's cells with another "
        "pipeline's. 'centroid' pairs nuclei by centroid distance; "
        "'mask_overlap' matches spaCR's label masks to the reference's "
        "label masks by pixel overlap, which holds when segmentations differ "
        "in shape and cells touch, and runs compare_calls on its own. "
        "Default 'centroid'. Alpha.",
    "ops_compare_reference_masks":
        "(str or None) - Path template of the reference pipeline's label "
        "masks, with {plate}, {well}, {site} (or {tile}) and {object}, e.g. "
        ".../Plate_{plate}_Well_{well}_Site_{site}_{object}_Objects.tiff. "
        "Needed for 'mask_overlap'. Default None. Alpha.",
    "ops_compare_spacr_masks":
        "(str or None) - Path template of spaCR's label masks, as above; a "
        ".npz file is a spaCR phenotype mask file holding cells and nuclei. "
        "Empty uses {dst_root}/{well}/phenotype_masks/site-{site}.npz. "
        "Default None. Alpha.",
    "ops_compare_reference_objects":
        "(list) - The objects compared, as the reference names them "
        "({object} in the templates); Cells also carries the per-cell calls. "
        "Default ['Cells', 'Nuclei']. Alpha.",
    "ops_compare_iou":
        "(float) - The overlap (IoU) two objects need to count as the same "
        "cell for F1 and for carrying calls across. Higher demands closer "
        "outlines. Default 0.5. Alpha.",
    "ops_compare_reference_calls":
        "(str or None) - The reference pipeline's per-cell call table, such "
        "as PERISCOPE's single-cell metadata. Empty compares masks only. "
        "Default None. Alpha.",
    "ops_compare_call_columns":
        "(dict or None) - Which columns of the reference call table hold "
        "the site key, the cell's mask label, the barcode, the gene and the "
        "quality class. Empty uses PERISCOPE's column names. Default None. "
        "Alpha.",
    "ops_compare_spacr_calls":
        "(str or None) - spaCR's per-cell call table (well, site, label, "
        "sgRNA, gene), or 'reference' to compare the reference with itself "
        "as a control. Empty uses the ops_cells_<plate> store table in dst_root when "
        "it exists. Default None. Alpha.",
    "ops_compare_edge_policy":
        "(str) - 'exclude' leaves cells touching the image border out of "
        "the agreement counts (they are counted separately); 'keep' counts "
        "them. Default 'exclude'. Alpha.",
    "ops_compare_mask_scale":
        "(int or None) - Whole-number factor that enlarges spaCR's masks to "
        "the reference grid when the two differ in size; empty refuses masks "
        "of different sizes. Default None. Alpha.",
    "ops_compare_control_seed":
        "(int) - Seed of the control that shuffles reference calls among "
        "the cells of each site, which gives the agreement expected by "
        "chance. Default 0. Alpha.",
    "ops_aggregate_level":
        "(str) - How a gene profile is reduced from its cells. 'guides' "
        "takes the median of the gene's guide medians, so each guide counts "
        "once; 'cells' takes the median over all of the gene's cells, as "
        "Brieflow does, so a guide with more cells counts more. On Funk "
        "plate A 'cells' raised retrieval mAP from 0.060 to 0.064. Default "
        "'guides'. Alpha.",
    "ops_nt_rows":
        "(str or None) - How non-targeting guides appear in the gene "
        "tables. Empty keeps one row per control gene name; 'barcode' gives "
        "every non-targeting guide its own row, as Brieflow does; 'pseudo' "
        "groups them at random (seed 0) into pseudo-genes of four guides, "
        "processed exactly as genes, so they act as a null. Default None. "
        "Alpha.",
    "ops_guide_efficacy":
        "(str or None) - 'jacks_blend' fits each gene's guides in the "
        "weighted space as x_g = e_g m (the rank-1 guide model of JACKS, "
        "Allen et al. 2019), so a guide that knocks down poorly counts "
        "less, and blends that profile with the all-cell gene profile as "
        "unit vectors. Needs ops_profile_weighting. Default None. Alpha.",
    "ops_guide_efficacy_iters":
        "(int) - The most alternations of the guide-efficacy fit per gene; "
        "it also stops when no efficacy changes by more than 1e-6. Default "
        "20. Alpha.",
    "ops_guide_efficacy_emax":
        "(float) - The cap on a guide's efficacy before the gene's "
        "efficacies are rescaled so the best guide has 1. Default 1. Alpha.",
    "ops_profile_cell_cycle":
        "(str or None) - Resolve the TVN profiles by cell-cycle phase. "
        "Cells are G1 or S/G2 by integrated nuclear DNA, M by the mitotic "
        "call, and each phase is centred on the well's control cells of "
        "that phase. 'concat' joins [G1 | S/G2 | M]; 'G1', 'SG2' or 'M' "
        "keeps one phase. Default None. Alpha.",
    "ops_profile_g1_sg2_split_log2":
        "(float) - Interphase cells this many log2 units above their well's "
        "G1 peak of integrated nuclear DNA are S/G2, the rest G1. 0.30 is "
        "about 1.23 times G1 DNA, the dip of the control histogram on Funk "
        "plate A. Default 0.30. Alpha.",
    "ops_profile_cell_cycle_method":
        "(str) - How cells get their G1, S/G2 or M phase for cell-cycle "
        "profiles. Blank splits interphase cells at "
        "ops_profile_g1_sg2_split_log2 above their well's G1 peak. "
        "'measure_fc' uses Measure's DNA-content fit instead: every site is "
        "centred on its own G1 peak, one G1/S/G2 histogram is fitted per "
        "well on the non-mitotic cells, and the mitotic call gives M; S, G2 "
        "and >4N count as S/G2 and subG1 as G1. Default blank.",
    "ops_mitotic_source":
        "(str) - What calls a cell mitotic: 'rule', the DNA rule of "
        "ops_mitotic_dna_z; 'classifier', the trained model of "
        "ops_mitotic_model, which must then be set; or 'cell_cycle', the "
        "stage the ph_cell_cycle phase gave the cell. Default 'rule'. Alpha.",
    "ops_cell_cycle":
        "(str or None) - Call every cell's cell-cycle stage with a "
        "probability and a flag: None (off; the run is unchanged), 'DNA' (a "
        "DNA-stain model) or 'DNA+MT' (DNA and microtubule stains). G1, S and "
        "G2 come from the field-centred DNA-content fit; ops_mitotic_source "
        "'cell_cycle' takes the mitotic cells of profiles from these stages. "
        "Default None. Alpha.",
    "ops_cell_cycle_model_family":
        "(str) - The model family: 'tabular' runs on the cell tables. 'cnn' "
        "and 'transformer' are not available in this build; a run that asks "
        "for them uses the tabular learner and says so in its report. Default "
        "'tabular'. Alpha.",
    "ops_cell_cycle_tabular":
        "(str) - The tabular learner: 'hgb' (HistGradientBoosting) or "
        "'xgboost'. Changing it changes every stage call and probability, so "
        "a base model trained with one learner is refitted with the other "
        "when labels are given. Default 'hgb'. Alpha.",
    "ops_cell_cycle_base_model":
        "(str) - The base checkpoint folder the model starts from, written by "
        "spacr.ops_cell_cycle.save_cell_cycle_checkpoint. Empty uses the "
        "shipped base model; none is registered yet, so a run then needs "
        "ops_cell_cycle_labels. Default ''. Alpha.",
    "ops_cell_cycle_finetune":
        "(str) - How the user's labels refit the model: 'screen' (every "
        "plate's labels pooled; each plate's run adds its labelled cells to a "
        "pool kept beside the labels file), 'plate' (this plate's labels "
        "only) or 'none' (the base model as is). Without labels nothing is "
        "refitted. Default 'screen'. Alpha.",
    "ops_cell_cycle_dna_channel":
        "(str or None) - The DNA stain's channel name in the cell tables. "
        "Empty uses nucleus_channel. Default None. Alpha.",
    "ops_cell_cycle_mt_channel":
        "(str or None) - The microtubule (tubulin) stain's channel name; "
        "required for 'DNA+MT', where its cell and cytoplasm features join "
        "the DNA features the model reads. Default None. Alpha.",
    "ops_cell_cycle_arrest_genes":
        "(str, list or None) - Knockouts with a known mitotic arrest, for the "
        "knockout self-check when the library has 100 of their cells: "
        "'default' (21 spindle and APC/C genes), a list, or None to skip it. "
        "Default 'default'. Alpha.",
    "ops_cell_cycle_labels":
        "(str) - The user's labels: a CSV with plate, well, site, label and "
        "stage. With labels the model is refitted, their stages can become "
        "verified, and the shuffled-label check runs. Default ''. Alpha.",
    "ops_cell_cycle_label_queue":
        "(int) - How many cells the run queues for labelling, the most "
        "uncertain with every stage and plate represented. The queue goes to "
        "cell_cycle_labels/<plate> in the run folder; the Home job built from "
        "it opens the cells in Annotate, and its answers refit the model. 0 "
        "queues none; 100 is recommended. Default 0. Alpha.",
    "ops_cell_cycle_label_channels":
        "(list or None) - Up to two crop channel indices for stage labelling, starting at 0. "
        "Select DNA first and tubulin second, or select another stain with explicit display bounds. "
        "Panels show grey DNA, grey tubulin and their blue-DNA/green-tubulin overlay. "
        "Funk defaults use fixed raw DAPI and GFP bounds, a 96-pixel unmasked context window "
        "and the nucleus mask dilated by 30 pixels. None selects the first two crop channels. "
        "Default None. Alpha.",
    "ops_cell_cycle_seed":
        "(int) - The seed of every random draw of the option: folds, "
        "shuffles, the learner and the self-check permutations. Default 0. "
        "Alpha.",
    "ops_tvn_fit_cells":
        "(str) - The cells the aggregate phase fits TVN on: 'pooled' (every "
        "pooled cell) or 'interphase' (the interphase cells, the fit then "
        "applied to every pooled cell, so mitotic cells share the "
        "interphase space; with ops_tvn_engine 'profiles' the interphase "
        "control cells fit the TVN, with 'legacy' streamed TVN only). Use "
        "'interphase' with every "
        "cell pooled for cell-cycle profiles with an M block. Default "
        "'pooled'. Alpha.",
    "ops_penetrance":
        "(str) - 'on' estimates each gene's penetrance, the share of its cells "
        "with its phenotype: a classifier cross-fitted by field scores "
        "every cell against held-out control cells, Storey's estimator "
        "gives the share, with a field-bootstrap interval, beside control "
        "pseudo-genes and shuffled labels. 'escapers' also writes the genes "
        "whose cells split into responders and unaffected escapers: a "
        "control-plus-responder mixture beats a unimodal shift by "
        "ops_escaper_dbic and no simulated unimodal gene makes the same call. "
        "Needs TVN profiles. Default 'off'. Alpha.",
    "ops_penetrance_folds":
        "(int) - Fields are split into this many folds by name, and every "
        "cell is scored by a model trained on the other folds. Default 5. "
        "Alpha.",
    "ops_penetrance_nt_pool":
        "(int) - Control cells drawn once, in proportion to each well, as "
        "every gene's reference in the penetrance test. Default 20000. "
        "Alpha.",
    "ops_penetrance_lambda":
        "(float) - The control percentile below which only unaffected cells "
        "are assumed to fall in Storey's estimator; lower gives a less "
        "biased, noisier penetrance. Default 0.5. Alpha.",
    "ops_escaper_dbic":
        "(float) - The BIC margin by which the mixture must beat a unimodal "
        "shift for an escaper call. Default 10. Alpha.",
    "ops_escaper_min_sep":
        "(float) - The responder mode's least distance from the controls, "
        "in control standard deviations, for an escaper call. Default 2. "
        "Alpha.",
    "ops_phase_tests":
        "(bool) - Test every gene within each cell-cycle phase and pooled, "
        "and call genes that change cells in one phase only. Needs TVN "
        "profiles and the nuclear integrated DNA intensity. Default False. "
        "Alpha.",
    "ops_phase_null":
        "(str) - The null of the phase tests: 'targeting' (random sets of "
        "four targeting guides of four genes) or 'nt' (random sets of four "
        "control guides). Every targeting guide cuts DNA, so against "
        "controls almost every gene differs. Default 'targeting'. Alpha.",
    "ops_neighbour_effects":
        "(bool) - Test whether a knockout changes its unperturbed "
        "neighbours: each receiver cell's neighbours come from the cell "
        "masks, and exposed receivers are compared with receivers next to "
        "control cells, against shuffled and clone-preserving nulls. Writes "
        "results/ops_neighbours. Needs the ph_segment masks and the ph_masks "
        "centroids. Default False. Alpha.",
    "ops_neighbour_receivers":
        "(str) - Which cells can be receivers: 'inactive' (own gene a "
        "control or a gene without a phenotype of its own, from "
        "ops_neighbour_active) or 'nt' (control cells only, stricter, fewer "
        "cells). Default 'inactive'. Alpha.",
    "ops_neighbour_null_reps":
        "(int) - Replicates of each neighbour null, the within-field "
        "shuffle and the clone-preserving shuffle. More give steadier p "
        "values and take longer. Default 5. Alpha.",
    "ops_neighbour_radius_px":
        "(int) - A cell is a neighbour when its mask reaches within this "
        "many pixels of the receiver's nucleus centroid; receivers nearer the "
        "field edge are left out. Default 50. Alpha.",
    "ops_neighbour_grid_px":
        "(int) - The neighbourhood disk is sampled on this pixel grid; a "
        "neighbour touching it in a sliver narrower than the grid can be "
        "missed, and a finer grid is slower. Default 2. Alpha.",
    "ops_neighbour_active":
        "(str, list or None) - Tables with a gene column that say which "
        "genes have a phenotype of their own: any *_fdr column below 0.05 or "
        "below_corrected_p true. Their cells are never 'inactive' receivers. "
        "Default None. Alpha.",
    "ops_profile_shrinkage_prior_df":
        "(float) - The degrees of freedom of the control-guide noise "
        "estimate when it is pooled with a gene's own guide spread; higher "
        "trusts the controls more. Default 4. Alpha.",
    "ops_profile_generic_axes":
        "(str, list or None) - Remove generic axes from the gene profiles: "
        "any of log_cells_per_guide, shift_G1, shift_SG2, shift_M "
        "(regressed out across genes) and essential_axis (the fitness "
        "genes' main direction, removed only when it tracks fitness). "
        "Shifts need cell-cycle phases. Default None. Alpha.",
    "ops_profile_essential_axis_min_rho":
        "(float) - The essential axis is projected out only when the genes' "
        "scores on it correlate with log cells per guide by more than this "
        "absolute Spearman rho. Default 0.30. Alpha.",
    "ops_guide_null_size":
        "(int) - Random guide-set pairs per pair of guide counts in the "
        "guide-level null; P values resolve to 1 / (N + 1). Default 200000. "
        "Alpha.",
    "ops_profile_responder_alpha":
        "(float) - The share of held-out control cells a responder "
        "threshold lets through; the responder fraction is (flagged - "
        "alpha) / (1 - alpha). Default 0.05. Alpha.",
    "ops_profile_space":
        "(str or None) - Profile frozen single-cell embeddings as well: "
        "'embedding:<folder>' reads <folder>/embeddings.npy and "
        "index.parquet (row, well, site, label), joins them to the profiled "
        "interphase cells and writes TVN gene profiles of the embedding; "
        "'fusion:<folder>' also joins them with the measurement profile of "
        "the same cells, each block whitened and given equal weight. Empty "
        "or 'tvn' does neither. Default None. Alpha.",
    "ops_fusion_blocks":
        "(str, list or None) - The blocks of a fusion profile, in order: "
        "'meas' (the TVN measurement profile) and 'emb' (the embedding "
        "profile). Empty uses both, measurement first. Default None. Alpha.",
    "ops_ph_acquisitions":
        "(dict or None) - For a plate whose phenotype channels sit in more "
        "than one acquisition folder, each folder (relative to "
        "phenotype_source) and the channels taken from it, plus an optional "
        "register_on channel, for example {\"phenotype\": \"DAPI,GFP,A594\", "
        "\"phenotype_af750\": \"AF750\", \"register_on\": \"A594\"}; the first "
        "folder is the primary acquisition; an \"order\" list states the "
        "folder order (a run records it). Files of unlisted folders or "
        "channels are not read. The channels only a later folder holds become "
        "ops_ph_secondary_channels when that is empty. Empty: one "
        "acquisition. Default None. Alpha.",
    "ops_ph_use_acquisition":
        "(str or None) - For a phenotype_source that holds more than one "
        "acquisition carrying the same channel, the one acquisition to use: "
        "its folder under phenotype_source, or the channel set its file "
        "names carry, for example DAPI-GFP-A594 for "
        "20X_DAPI-GFP-A594_A1_A594_Site-0.tif. Only that acquisition's tiles "
        "are read. Empty: such a folder is refused with a message that names "
        "the acquisitions; a folder with one acquisition is read as before. "
        "Not together with ops_ph_acquisitions. Default None. Alpha.",
    "ops_ph_pipeline":
        "(bool) - Hand each phenotype field to the measurement workers as "
        "soon as its masks are saved, so the next field is segmented while "
        "this one is measured, instead of segmenting the whole well first. "
        "Masks and tables are the same. Default False. Alpha.",
    "ops_ph_measure_workers":
        "(int or None) - How many phenotype fields are measured at once. "
        "More workers finish a well sooner but hold more fields in memory; "
        "with ops_gpu_vram_cap_gb set, a GPU measurement gets fewer when the "
        "card is full. Empty uses n_workers. Default None. Alpha.",
    "ops_ph_stage_dir":
        "(str or None) - A local folder where each phenotype field's "
        "maximum projection is kept while the field is segmented and "
        "measured, so each raw file on network storage is read once; the "
        "copy is deleted when the field is done. Empty reads the raw files "
        "directly. Default None. Alpha.",
    "ops_ph_stage_ahead":
        "(int) - Most phenotype fields staged in ops_ph_stage_dir at once; "
        "the local space used is at most this many field projections. "
        "Default 48. Alpha.",
    "ops_ph_stage_threads":
        "(int) - How many phenotype files or fields are read at once: by the "
        "check before the run, ahead of ph_segment, and into "
        "ops_ph_stage_dir. More threads keep the run fed from slow storage "
        "but load the disk and network harder and hold more fields in "
        "memory. Default 4. Alpha.",
    "ops_ph_segment_overlap":
        "(bool) - On the GPU, keep the card busy during ph_segment: the next "
        "field is read ahead on a helper thread, the mask tracing of each "
        "Cellpose call runs on a second thread while the next network call "
        "starts, and pairing and writing the masks run on a third thread. "
        "The masks are those of the serial run (same calls, same options). "
        "Holds about two more fields in memory. On by default. Off segments "
        "one call after another; use it when memory is short.",
    "gpu_fields_in_flight":
        "(int or str) - How many phenotype fields (OPS ph_segment with "
        "ops_ph_segment_overlap) or resident batches (Make Masks) run on the "
        "GPU at once. 'auto' measures one and runs as many as fit in the "
        "free memory or the VRAM cap of the run, keeping 10 % of it and at "
        "least 1 GiB free, checked again before each one. A whole number "
        "runs that many. After an out-of-memory error the count is lowered "
        "and that one runs again. The masks are the same for any value. Make "
        "Masks runs one at a time on the CPU, with mask_workers_per_gpu "
        "above 1 and for timelapse or z/t stacks. Default 'auto'.",
    "ops_ph_measure_gpu_check":
        "(bool) - With ops_ph_measure_gpu on, measure the first field on "
        "the card and on the CPU before the run and report the columns that "
        "differ by more than 1e-4 (relative). The run goes on either way. "
        "Default True. Alpha.",
    "ops_archive_root":
        "(str or None) - After each well, copy its outputs to this archive "
        "folder (under the plate's name), verify the copy and write a "
        "WELL_DONE marker; PLATE_DONE follows when every well is copied. A "
        "resumed run skips wells whose copy is complete and copies a "
        "damaged one again. Empty: no archive copy. Default None. Alpha.",
    "ops_archive_verify":
        "(str) - How each archive copy is checked: 'md5' compares size and MD5 digest with the local file, 'size' the size only (faster, "
        "misses a corrupted copy of the right size). Default 'md5'. Alpha.",
    "ops_archive_delete_local":
        "(bool) - Delete a well's local files once its archive copy is "
        "verified and marked done. Later plate phases (aggregate, tables, "
        "crops) then cannot read them locally. Default False. Alpha.",
    "ops_gpu_admission":
        "(bool) - Wait for the GPU to be free before the run starts: "
        "ops_gpu_idle_checks samples in a row, 10 s apart, with 0 % "
        "utilisation and no running compute process above "
        "ops_gpu_min_process_mib (display and browser processes never "
        "count). START and FINISH go to ~/.spacr/gpu/log, and a STOP file "
        "in dst_root ends the wait or stops the run before the next well. "
        "Default False. Alpha.",
    "ops_gpu_idle_checks":
        "(int) - How many idle GPU samples in a row, ten seconds apart, "
        "ops_gpu_admission waits for before the run starts. Higher waits "
        "longer and is surer the card is free. Default 6. Alpha.",
    "ops_gpu_min_process_mib":
        "(float) - A GPU compute process using more card memory than this, "
        "in MiB, keeps ops_gpu_admission waiting. Default 500. Alpha.",
    "ops_gpu_vram_cap_gb":
        "(float or None) - With ops_gpu_admission and ops_ph_measure_gpu "
        "on, halve the measurement workers when the card's memory in use is "
        "above this many GB when measuring starts. Empty: no cap. Default "
        "None. Alpha.",
    "ops_gpu_ignore_process_patterns":
        "(str or None) - More processes ops_gpu_admission ignores, comma- "
        "separated, besides browsers, editors and display servers: a "
        "pattern starting with - is looked for in the command line, any "
        "other matches the executable's name (* is a wildcard). Default "
        "None. Alpha.",
    "ops_tables_integer_keys":
        "(bool) - Give every row of the ph_tables cell, nucleus and "
        "cytoplasm tables an integer cell_key that joins as prcfo "
        "does but faster. Default False. Alpha.",
    "ops_tables_layout":
        "(str) - 'compartments' writes the cell, nucleus and cytoplasm "
        "tables; 'wide' also writes cell_wide, one row per cell with all "
        "three compartments' features, which needs no join. Default "
        "'compartments'. Alpha.",
    "ops_store_row_copy":
        "(bool) - With ops_storage 'spacr_store', also keep each well's "
        "measurements a second time, one cell after another, so that "
        "looking up single cells with all their columns is fast. Costs "
        "about as much disk again as the cell tables. Default False. "
        "Alpha.",
    "ops_layout":
        "(str) - How the input folders are laid out. 'tiles' is the "
        "microscope's tile names, stitched and registered by the engine. "
        "'cpg_cropped' reads the Cell Painting Gallery's "
        "images_corrected_cropped layout (one TIFF per channel and site, "
        "already corrected and aligned) from cpg_root: no stitching and no "
        "registration; run phases cpg_index, cpg_merged and prefix_decode. "
        "Default 'tiles'. Alpha.",
    "cpg_root":
        "(str or None) - The images_corrected_cropped folder, or one "
        "<plate>_Well<N> folder inside it. The plate and well are taken from "
        "that folder name. Default None. Alpha.",
    "cpg_wells":
        "(list, str or None) - Which wells of cpg_root to read, as Well1, W1 "
        "or CP186A_Well1. Empty reads every well folder. Default None. Alpha.",
    "cpg_sites":
        "(list, str, int or None) - Which sites to read, as a list or a "
        "string such as '1-10,45'. Empty reads every site. Default None. "
        "Alpha.",
    "cpg_phenotype_channels":
        "(list) - The painting channel folders, in the order they are "
        "stacked into each site's phenotype array. The order is never taken "
        "from the folder listing. Default CorrDNA, CorrPhalloidin, CorrMito, "
        "CorrER, CorrWGA. Alpha.",
    "cpg_sbs_cycles":
        "(int) - How many sequencing cycles each site holds; every site must "
        "have Cycle01 to this cycle for every base. Default 12. Alpha.",
    "cpg_sbs_bases":
        "(list) - The base of each sequencing plane per cycle, in the order "
        "they are stacked; the decode calls the brightest plane by this "
        "order. Default G, T, A, C, the order of ops_base_channels. Alpha.",
    "cpg_sbs_dapi":
        "(str or None) - The sequencing nuclear channel, read on cycle 1 "
        "only. Empty skips it. Default 'Cycle01_DAPI'. Alpha.",
    "cpg_sbs_resample":
        "(str) - What to do when a site's sequencing grid differs from its "
        "painting grid. 'none' refuses, which keeps the pixels exactly as "
        "published; 'nearest' or 'linear' resizes the sequencing planes and "
        "records the factor. Default 'none'. Alpha.",
    "cpg_missing":
        "(str) - What to do when a site lacks a pinned channel or cycle. "
        "'error' stops and names every missing file; 'skip_site' leaves "
        "those sites out, and also nearly empty sites at the edge of the "
        "well and sites without an alignment record, and lists them in the "
        "table ops_cpg_missing. Default 'error'. "
        "Alpha.",
    "cpg_md5":
        "(bool) - Add each file's md5 to cpg_index.csv, which proves later "
        "that a run read the same bytes. Reading every file takes time on a "
        "network drive. Default False. Alpha.",
    "cpg_align_source":
        "(str) - Where a site's painting-to-sequencing shift comes from. "
        "'periscope_logged' reads it from the site's PERISCOPE Image.csv "
        "(Align_Yshift/Xshift_DAPI_Painting) or cpg_align_table; 'register' "
        "measures it by phase correlation of CorrDNA against Cycle01_DAPI. It"
        " moves masks drawn in the painting frame, and for masks in the "
        "sequencing frame (ops_prefix_masks_frame 'sbs') the images "
        "cpg_measure measures. A site without a record or an accepted "
        "registration is refused, never given a zero shift. Default "
        "'periscope_logged'. Alpha.",
    "cpg_align_table":
        "(str or None) - The PERISCOPE Image.csv of each site, as a path with "
        "{plate}, {well}, {well_number} and {site} fields. Empty finds it from "
        "cpg_root in the cpg0021 layout (workspace/analysis/<batch>/"
        "<plate>-Well<N>-<site>/Image.csv). Default None. Alpha.",
    "ops_library_mode":
        "(str) - What the library holds. 'barcode' is a separate barcode "
        "per guide, matched by the tile decode. 'spacer_prefix' reads the "
        "guide's own spacer (CROP-seq) and matches its first "
        "ops_prefix_length bases (phase prefix_decode). Default 'barcode'. "
        "Alpha.",
    "ops_library_sequence_col":
        "(str) - The library column holding each guide's spacer sequence "
        "for the spacer-prefix decode. Default 'sgRNA'. Alpha.",
    "ops_library_gene_col":
        "(str) - The library column holding each guide's gene for the "
        "spacer-prefix decode. It names the gene of every call, and a prefix "
        "shared by guides of different genes in this column is never called. "
        "Default 'gene_symbol'. Alpha.",
    "ops_prefix_length":
        "(int) - How many cycles of the spacer are matched, from cycle 1. "
        "Shorter prefixes collide more often between guides; PERISCOPE used "
        "10 for A549 and 12 for HeLa. Default 10. Alpha.",
    "ops_sbs_cycles":
        "(int) - How many sequencing cycles were imaged; the prefix may not "
        "be longer. Default 12. Alpha.",
    "ops_cycle_mask":
        "(list) - Cycles, counted from 1, that are not read (for example a "
        "failed cycle). They are removed from both the reads and the library "
        "prefixes, so the key is shorter accordingly. Default []. Alpha.",
    "ops_prefix_collision":
        "(str) - What to do with a prefix shared by several guides. Guides "
        "of different genes are never called. 'exclude' calls no shared "
        "prefix; 'gene_level' calls a prefix shared only by guides of one "
        "gene as that gene. Default 'exclude'. Alpha.",
    "ops_prefix_metric":
        "(str) - How a read that is not an exact prefix is corrected. "
        "'hamming' counts differing cycles; 'levenshtein' also corrects one "
        "skipped or extra base, as CellProfiler's CallBarcodes does. "
        "Default 'hamming'. Alpha.",
    "ops_prefix_max_distance":
        "(int) - The largest distance a read is corrected over; a read "
        "equally close to two prefixes is never assigned. 0 keeps exact "
        "matches only. Default 1. Alpha.",
    "ops_prefix_crosstalk":
        "(str) - Dye crosstalk compensation before the spacer-prefix calls. "
        "'none' calls the median-normalised channels as they are (the "
        "published crops are already compensated); 'per_cycle' fits one "
        "unmixing per cycle, 'global' one over all cycles. Default 'none'. "
        "Alpha.",
    "ops_prefix_masks":
        "(str or None) - The cell labels each read is assigned by: a path "
        "with {plate}, {well}, {well_id}, {well_number} and {site} fields to "
        "a TIFF, .npy or .npz label image per site. Empty uses each site's "
        "merged/ labels when they exist. Default None. Alpha.",
    "ops_quality_min_reads":
        "(int) - Spacer-prefix decode under ops_prefix_quality_method "
        "'spacr' only: the number of exact reads a single-barcode cell needs "
        "to be labelled perfect rather than good. It never changes which "
        "cells are genotyped, and 'recipe_simple' (PERISCOPE's rule, no read "
        "minimum) does not use it. Default 2. Alpha.",
    "ops_prefix_quality_method":
        "(str) - How each cell's quality class is set from its matched reads. "
        "'spacr' counts reads: perfect needs ops_quality_min_reads exact reads "
        "of one barcode, and a tie between barcodes is ambiguous. "
        "'recipe_simple' uses the 'simple' rules of the Broad pooled Cell "
        "Painting recipe that PERISCOPE used: one barcode with only exact reads "
        "is perfect, one barcode with a corrected read is good, and several "
        "barcodes are imperfect or bad; ops_quality_min_reads is then not used. "
        "'weighted_majority' calls the barcode holding most of the read "
        "weight (ops_prefix_weighted_min_share). Default 'spacr'. Alpha.",
    "ops_random_barcode_control":
        "(bool) - Also match every read against a shuffled whitelist of the "
        "same size and base composition, the rate a random library would "
        "reach. Default True. Alpha.",
    "ops_control_seed":
        "(int) - Seed of the shuffled-whitelist control. Another seed draws "
        "another shuffled whitelist, so the control's chance match rate moves "
        "a little while the real calls stay the same. Default 0. Alpha.",
    "ops_prefix_decoy_k":
        "(int) - How many decoy prefixes per library prefix the spacer-prefix "
        "decode matches together with the library: base-shuffled 12-mers at "
        "least two edits from every prefix. A read as close to a decoy as to "
        "a guide matches neither, and a cell whose top barcode is a decoy is "
        "counted, never genotyped, which gives each site, well and plate a "
        "decoy FDR (site_summary.csv, fdr_<plate>_<well>.json). 4 is "
        "recommended; 0 matches no decoys. Default 4. Alpha.",
    "ops_prefix_min_read_quality":
        "(float) - The weakest read the spacer-prefix decode calls cells "
        "from, as its worst cycle's margin between the two brightest bases. "
        "Weaker reads are dropped before the cell calls. 0 keeps every read. "
        "Default 0. Alpha.",
    "ops_prefix_threshold_tuning":
        "(str) - How the spacer-prefix decode sets its thresholds. 'none' uses the entered values. 'per_well_decoy' chooses them per well from "
        "decoy calls only: half of the well's sites try every combination of "
        "ops_prefix_tuning_grid (read threshold, read quality, mismatches), the "
        "combination ops_decode_auto_objective picks is used for the whole "
        "well, and the other half reports its FDR. Needs ops_prefix_decoy_k "
        "above 0. Writes threshold_tuning_<plate>_<well>.csv, .png and .json "
        "and one log line per well. Default 'per_well_decoy'. Alpha.",
    "ops_prefix_fdr_target_pct":
        "(float) - The highest decoy FDR, in %, that 'per_well_decoy' "
        "tuning may accept (1.0 means 1 %). Default 1.0. Alpha.",
    "ops_prefix_tuning_grid":
        "(dict) - The values 'per_well_decoy' tuning tries, as "
        "{'ops_read_threshold': [...], 'ops_prefix_min_read_quality': [...], "
        "'ops_prefix_max_distance': [...]}; a threshold left out keeps its "
        "entered value. Empty uses read thresholds 40, 60, 80, 100, 130 and "
        "160, read qualities 0, 0.05, 0.1, 0.15 and 0.25, and 1 or 0 "
        "mismatches. Default empty. Alpha.",
    "ops_prefix_nearmiss_decoy_k":
        "(int) - How many near-miss decoy prefixes per library prefix the "
        "spacer-prefix decode adds: prefixes one base from a library prefix "
        "and from no other key. Far decoys miss read errors that land one "
        "base from a guide; near-miss decoys catch them, and their calls are "
        "reported apart (cells_decoy_nearmiss and fdr_nearmiss_pct in "
        "site_summary.csv). Needs ops_prefix_decoy_k above 0. 0 adds none. "
        "Default 0.",
    "ops_prefix_fdr_calibration":
        "(str) - Set the spacer-prefix FDR scale. 'never' measures substitution-built controls through the production matcher and votes; distance-two controls set the scale and distance-one controls provide a check. Fixed thresholds stay fixed. 'none' keeps the earlier uncalibrated tables and reports no shuffles. 'shuffle' only raises the scale; 'never+shuffle' takes the larger control-based scale. Never and shuffle methods report shuffle rates. Without decoys, never methods keep the entered scale. Default 'never'.",
    "ops_prefix_minority_min_reads":
        "(int) - Lets a cell be called when a second barcode has only a few "
        "stray reads: in a cell, a barcode with fewer reads than this is "
        "ignored when another barcode has more. A tie still blocks the call, "
        "and a cell whose top barcode is a decoy is not genotyped. Matters for "
        "ops_prefix_quality_method 'recipe_simple', where one stray read "
        "otherwise makes the cell bad; site_summary.csv counts the rescued "
        "cells. 0 is off; set 0 with 'weighted_majority', since the two rules "
        "are alternatives. Default 3 (item 967); older settings files keep 0. "
        "Alpha.",
    "ops_prefix_distance_weight":
        "(str) - Under ops_prefix_quality_method 'weighted_majority', weights "
        "each read by its distance to the nucleus of its cell. The distance "
        "is 0 inside the nucleus. When the nearest nucleus belongs to another "
        "cell, the distance to the cell centre minus the median nucleus "
        "radius is used, and the read table flags it in nuc_gap_fallback. "
        "'off' uses no distance. 'decay' multiplies the read's weight by "
        "exp(-distance / ops_prefix_distance_decay_px). 'distance_only' uses "
        "that term without the quality weight. The distance needs "
        "ops_prefix_nuclei_masks. Default 'off'. Alpha.",
    "ops_prefix_distance_decay_px":
        "(float) - The decay length, in pixels of the sequencing frame, of "
        "ops_prefix_distance_weight. The per-well tuning can try several "
        "lengths with the key ops_prefix_distance_decay_px in "
        "ops_prefix_tuning_grid, where 0 means no distance weight. "
        "Default 8. Alpha.",
    "ops_prefix_distance_interior_px":
        "(float) - Reads up to this distance, in pixels, from the nucleus keep "
        "their full weight under ops_prefix_distance_weight. Higher lets reads "
        "farther out count fully. Default 0. Alpha.",
    "ops_prefix_distance_min_weight":
        "(float) - The smallest distance term of ops_prefix_distance_weight, "
        "so a far read never counts as zero. Default 0.05. Alpha.",
    "ops_prefix_weighted_quality":
        "(bool) - Under ops_prefix_quality_method 'weighted_majority', weights "
        "each read by its quality: min(1, quality) + 0.05, as in the OPS "
        "decode's quality vote. False counts every read as 1. Default True. "
        "Alpha.",
    "ops_prefix_weighted_min_share":
        "(float) - Under ops_prefix_quality_method 'weighted_majority', the "
        "share of a cell's read weight that its top barcode needs. The top "
        "barcode must also hold more weight than any other barcode. "
        "Default 0.6. Alpha.",
    "ops_prefix_masks_frame":
        "(str) - The frame of the ops_prefix_masks labels. 'sbs': already in "
        "the sequencing frame, as PERISCOPE's deposited masks are. 'painting': "
        "segmented on the painting crops (CorrDNA), as spaCR's large-site "
        "segmentation does; each site's labels (and ops_prefix_nuclei_masks) are "
        "moved onto the sequencing frame by its cpg_align_source shift before "
        "reads are assigned, and the shifts are written to "
        "label_frame_<plate>_<well>.csv. spaCR segmentation labels read as 'sbs' "
        "are refused. Default 'sbs'. Alpha.",
    "ops_prefix_nuclei_masks":
        "(str or None) - The nucleus labels that ops_prefix_distance_weight "
        "measures distances to. The value is a path with {plate}, {well}, "
        "{well_id}, {well_number} and {site} fields to a TIFF, .npy or .npz "
        "label image per site, in the frame of ops_prefix_masks. A nucleus "
        "must carry the label of its cell. Empty uses the nuclei of each "
        "site's merged/ file when it has them. Default None. Alpha.",
    "ops_keep_multi_guide_cells":
        "(bool) - Writes two extra tables per well in the spacer-prefix decode. "
        "guide_multiplicity_<plate>_<well>.csv gives the share of cells with "
        "0, 1, 2, 3 or 4 and more guides, and the share of two-guide cells "
        "whose second guide is a touching cell's top guide. "
        "multi_guide_cells_<plate>_<well>.csv lists the cells with two or "
        "more guides of ops_multi_guide_min_reads reads each, none of them "
        "from a neighbour. These cells never enter the single-guide "
        "profiles. Default False. Alpha.",
    "ops_multi_guide_min_reads":
        "(int) - The reads each guide needs before a cell counts as a "
        "multi-guide cell in the table of ops_keep_multi_guide_cells. Higher "
        "lists fewer cells, and a single stray read no longer makes a cell "
        "multi-guide. Default 2. Alpha.",
    "ops_prefix_tuning_min_sites":
        "(int) - Protects small wells from a too-strict read-quality floor. "
        "A well tuned by 'per_well_decoy' with fewer sites than this keeps "
        "the floor at 0.1; the run log names each such well. Below 4 sites "
        "the tuner has fewer than 2 tuning sites, does not tune and takes the "
        "strictest value of every setting, which lost a third of the cells "
        "on Funk A1. 4 is the tested value; 0 is off. Default 0.",
    "ops_fdr_sweep_targets":
        "(list) - The decoy FDR targets, in %, of the prefix_fdr_sweep phase. "
        "For each target, every method gets the configuration with the most "
        "genotyped cells at a pooled decoy FDR no higher than the target, so "
        "methods are compared at the same error rate; the lowest FDR every "
        "method reaches is added as a last target. Needs ops_prefix_decoy_k "
        "above 0. Default 0.5, 1, 2, 5.",
    "ops_fdr_sweep_max_distance":
        "(list) - The largest read distances the prefix_fdr_sweep phase "
        "tries: 0 keeps exact matches only, 1 also keeps reads corrected over "
        "one mismatch. Default 0, 1.",
    "ops_fdr_sweep_min_reads":
        "(list) - The fewest reads of a cell's top barcode that the "
        "prefix_fdr_sweep phase tries. Default 1, 2, 3.",
    "ops_fdr_sweep_rules":
        "(list) - The cell rules the prefix_fdr_sweep phase tries. "
        "'maxcount' calls the barcode with the most matched reads when no "
        "other barcode has as many; 'purity50' also needs at least half of "
        "the cell's matched reads on it; 'purity100' needs all of them on "
        "one barcode. Default maxcount, purity50, purity100.",
    "ops_fdr_sweep_quality_quantiles":
        "(list) - The read-quality cuts the prefix_fdr_sweep phase tries for "
        "a method whose reads carry a quality, as quantiles of that method's "
        "reads in cells; no cut is always tried too. Default 0.1 to 0.9 in "
        "steps of 0.1.",
    "ops_fdr_sweep_bootstrap":
        "(int) - Site-bootstrap resamples of the prefix_fdr_sweep phase's 95 % "
        "intervals: the genotyped share, the decoy FDR and the difference "
        "between methods. Default 2000.",
    "ops_fdr_sweep_seed":
        "(int) - Seed of the prefix_fdr_sweep phase's site bootstrap. The "
        "same seed gives the same 95 % intervals on the same reads; another "
        "seed draws other resampled sites, so the interval ends move "
        "slightly while the chosen configurations and counts stay the same. "
        "Default 0.",
    "ops_fdr_sweep_shuffle_seeds":
        "(list) - Seeds of the shuffled whitelists the prefix_fdr_sweep phase "
        "matches every read against. Each chosen configuration reports its "
        "barcode-shuffle call rate (shuffle-called cells per 100 cells), the "
        "mean over these seeds, next to its decoy FDR. Default 0, 1, 2. "
        "",
    "ops_fdr_sweep_inputs":
        "(dict) - The reads the prefix_fdr_sweep phase scores, as "
        "{'methods': {name: read file, glob or path with {site}}, 'cells': "
        "table of cells per site, 'sites': [...], 'selection_sites': [...]}. "
        "A method's reads need site, cell and read columns, and may have a "
        "quality column. With selection_sites the configurations are chosen "
        "on those sites and reported on the others. Empty scores this run's "
        "spaCR reads (results/ops_prefix/reads_*.parquet) over the cells "
        "that have reads. Default empty.",
    "ops_grid_search":
        "(bool) - Before a full spacer-prefix run, score a grid of spot and "
        "decode settings on a few representative tiles instead of decoding "
        "the plate. Each grid point reports, per tile and pooled, the spots, "
        "the read mapping rate, the cells assigned to a guide, the decoy FDR "
        "and the barcode-shuffle call rate, with its time. The table, a plot "
        "of yield against the shuffle rate and the Pareto front go to "
        "ops_grid_<run id>.csv beside the settings. Default False.",
    "ops_grid_params":
        "(str or dict) - The grid: each setting with the values to try, as "
        "ops_read_threshold=40,80,160; ops_read_mode=log,raw. It can vary "
        "ops_read_threshold, ops_read_mode, ops_prefix_min_read_quality, "
        "ops_prefix_max_distance, ops_quality_min_reads, ops_prefix_crosstalk, "
        "ops_call_sort (none is the decode's own rule) and "
        "ops_read_compartment; every other setting stays at the default "
        "point, which with per-well tuning is each well's own choice. Empty "
        "scores the default point alone. Default None.",
    "ops_grid_tiles":
        "(str or list) - The grid search's tiles, as plate:well:site, "
        "comma-separated (W1:29 or 29 when the layout has one plate or "
        "well). Applying a grid point saves the tiles it used here, so the "
        "grid can be run again on the same tiles. Empty picks them with "
        "ops_grid_tile_mode. Default None.",
    "ops_grid_tile_mode":
        "(str or None) - How the grid search picks its tiles: stratified "
        "(the wells in turn, a seeded random site of each), edge_centre "
        "(in each well, alternately the site furthest from and nearest to "
        "the well's centre) or user (the tiles in ops_grid_tiles). Empty "
        "is stratified. Default None.",
    "ops_grid_n_tiles":
        "(int or None) - How many tiles the grid search picks. More tiles "
        "give steadier pooled rates and take longer, since each tile's spots "
        "are found once and every grid point is scored on every tile. Empty "
        "picks 8. Default None.",
    "ops_grid_seed":
        "(int or None) - The random seed of the grid search's tile pick. "
        "Another seed picks other tiles, so the same grid can score "
        "differently; the same seed picks the same tiles on every rerun. "
        "Empty is 0. Default None.",
    "ops_grid_run_id":
        "(str or None) - The grid search run whose point was applied to "
        "these settings; written by Apply to settings, with the tiles and "
        "seed. Default None.",
    "ops_insitu_preset":
        "(str or None) - A named in situ sequencing setup for the spacer-prefix "
        "decode. t7 assigns reads to the nucleus, calls each cell by its "
        "brightest amplicon and accepts one read per cell, as validated for "
        "T7 chemistry; it fills only the keys left empty. Empty uses no "
        "preset. Default None. Alpha.",
    "ops_barcode_layout":
        "(str or None) - single reads one barcode per spot (the guide prefix). "
        "combinatorial reads several barcode segments in different cycles, as "
        "in PerturbView and Zombie screens, and calls each cell's construct "
        "from the combination (ops_barcode_layout_file); reads whose segments "
        "belong to different constructs are flagged as recombined and not "
        "used. Needs ops_prefix_threshold_tuning none. Empty is single. "
        "Default None. Alpha.",
    "ops_barcode_layout_file":
        "(str or None) - The combinatorial layout: a CSV or JSON with one row "
        "per segment: segment, start and end cycle, role (map, recomb or umi), "
        "the library column with its bases, and optionally max_distance and "
        "metric (hamming or levenshtein). The library needs those columns and "
        "the gene column. Default None. Alpha.",
    "ops_call_sort":
        "(str or None) - How a cell's barcodes are ranked: count (reads), "
        "quality (mean read quality) or peak (the brightest read's spot "
        "strength, for chemistries with one bright amplicon per cell). A tie "
        "leaves the cell ambiguous. Needs ops_prefix_quality_method spacr. "
        "Empty keeps the decode's own rule. Default None. Alpha.",
    "ops_read_compartment":
        "(str or None) - Which part of a cell a read must lie in to count: "
        "cell (anywhere), nucleus (only over the nucleus, for amplicons that "
        "stay there) or cytoplasm (outside it). Nucleus and cytoplasm need "
        "nucleus labels (ops_prefix_nuclei_masks). Empty is cell. Default "
        "None. Alpha.",
    "ops_recomb_min_quality":
        "(float or None) - The lowest call quality (the worst cycle's margin) "
        "a recomb segment needs to be checked against its construct, as "
        "Brieflow's recomb_q_thresh; a lower-quality segment is neither "
        "trusted nor flagged as recombined. Empty is 0. Default None. Alpha.",
    "ops_cluster_search_inputs":
        "(list) - The profile versions that are clustered: 'whitened' "
        "(the PCs whitened on the control rows, Brieflow's recipe), "
        "'rescaled_whitened' (every feature centred and scaled on the "
        "control rows before the PCA, then whitened), 'top50' (the "
        "first 50 whitened PCs), 'pca99' (the Brieflow rule: PCs keeping "
        "99 % of the variance, not whitened) and 'raw' (the profile "
        "columns centred and scaled on the control rows, no PCA). An "
        "unbuilt name is skipped and recorded. Default ['whitened', 'pca99', "
        "'rescaled_whitened', 'top50'] (ParaScape searches both the whitened and the unwhitened "
        "99 % PCA). Alpha.",
    "ops_cluster_search_methods":
        "(list) - The clustering methods tried: leiden, leiden_cpm, "
        "louvain, infomap, hdbscan, brieflow_phate (Leiden on the PHATE "
        "graph) and sbm (nested SBM, only when graph-tool is installed). A "
        "method whose package is missing is skipped and recorded, not an "
        "error. Default ['leiden', 'leiden_cpm', 'louvain', 'infomap', "
        "'hdbscan', 'brieflow_phate']. Alpha.",
    "ops_cluster_search_knn":
        "(list) - The sizes of the cosine nearest-neighbour graph the "
        "clusterings run on. Default [10, 15, 30]. Alpha.",
    "ops_cluster_search_resolutions":
        "(dict or None) - The resolutions tried per method, "
        "{method: [values]}. Empty uses the built-in grid (Leiden "
        "0.5 to 16, Leiden CPM 0.005 to 0.2, Louvain 1 to 8, Infomap Markov "
        "time 0.5 to 2). Default None. Alpha.",
    "ops_cluster_search_consensus":
        "(int) - How many seeds each leading set is clustered with before "
        "the runs are merged into one partition (genes that keep sharing a "
        "cluster stay together). Default 5. Alpha.",
    "ops_cluster_search_leaders":
        "(int) - How many of the best sets that pass the guard are re-run "
        "with the full multi-seed consensus; the default set and the "
        "Brieflow recipe always are. Default 6. Alpha.",
    "ops_cluster_search_maps":
        "(list) - The 2-D map methods tried: phate, umap, densmap, pacmap, "
        "trimap, mde. A map whose package is missing is skipped and "
        "recorded. The map that puts known partners closest wins. Default "
        "['phate', 'umap', 'densmap', 'pacmap', 'trimap', 'mde']. Alpha.",
    "ops_cluster_search_references":
        "(list) - The known-biology references the sets are scored on, by "
        "the names of ops_reference (CORUM, KEGG, STRING>=0.7, ...), read "
        "from ops_reference_dir. Half of each is used to choose, the "
        "other half is only reported. Default ['CORUM', 'STRING>=0.7', "
        "'KEGG']. Alpha.",
    "ops_cluster_search_compartments":
        "(str or None) - Optional table with a gene column and a "
        "compartment (or pathway) column; each class is scored as a known "
        "set. Default None. Alpha.",
    "ops_cluster_search_max_largest":
        "(float) - Guard: a set whose largest cluster holds more than this "
        "share of the genes cannot be chosen (merging everything raises the "
        "known-pair score). Default 0.10. Alpha.",
    "ops_cluster_search_f1_keep":
        "(float) - Guard: a set whose development F1 is below this share of "
        "the default set's cannot be chosen. Default 0.97. Alpha.",
    "ops_cluster_search_whiten_epsilon":
        "(str or float) - Added to the control variances when the gene "
        "profiles are whitened for the search; 0 is Brieflow. 'auto' tries "
        "0, 0.3, 1, 3 and 10 with 4 component caps and keeps the least "
        "regularised one that finds known partners (CORUM, STRING) on the "
        "development genes as well as the best does; the choice is saved in "
        "chosen.json and whitening_grid.csv. Not the cell-level "
        "ops_tvn_whiten_epsilon. Default 'auto' since settings schema 1006 "
        "(item 1141b); files stamped before keep 0.0. Alpha.",
    "ops_cluster_search_max_genes":
        "(int) - Above this many genes the search runs on a sample (genes "
        "with known partners first) and only the chosen set is re-run on all "
        "genes. Default 20000. Alpha.",
    "ops_cluster_search_budget_minutes":
        "(float) - Wall-clock budget: if the projected time is longer, "
        "extra seeds, the PHATE map grid, k 30, Louvain and the third input "
        "are dropped in that order and recorded as budget in the grid. "
        "Default 60. Alpha.",
    "ops_cluster_search_seed":
        "(int) - The seed every search seed derives from. The same seed repeats"
        " the same partitions, maps and choice; another seed shows how stable "
        "the choice is. Default 0. Alpha.",
    "ops_cluster_search_apply":
        "(bool) - Let the later cluster phases use the chosen method, graph "
        "size and resolution instead of their PHATE + Leiden default. Off "
        "until one real dataset shows the chosen set beats the default on "
        "held-out groups. Default False. Alpha.",
    "ops_stress_report":
        "(bool) - At the end of the run, time the store as the reference "
        "stress test did (database rows, queries for one field, one gene, "
        "the three-table join and a whole well, random crop reads) and "
        "write results/ops_stress/stress_test.csv. Same as naming the "
        "stress phase. Default False. Alpha.",
}

#: The blurb the module shows above its settings.
OPS_DESCRIPTION = (
    "Take each well of an optical pooled screen's sequencing acquisition "
    "from tiles to tables: stitch its nuclear tiles, segment and number its "
    "nuclei across the whole well, then decode each field's reads and assign "
    "a barcode to every nucleus whose reads agree. Given a phenotype folder "
    "it also records where each phenotype field lands on the stitched well. "
    "The tables are written to measurements.db. Reads are decoded from the "
    "images, not from FASTQ."
)


#: The settings version from which one OPS setting decides one thing (item
#: 1273). A file stamped below it is read by :func:`_fold_merged_ops_settings`
#: with the precedence its run had.
OPS_MERGE_VERSION = 1273

#: The record-only key that holds what an older file asked for and the
#: settings of today cannot say: ``{name: [value of the setting that stayed,
#: value of the old one]}``. An entry counts only while the setting that
#: stayed still has the value it had then, so a later edit always wins
#: (:func:`merged_override`).
MERGED_RECORD_KEY = "_meta_merged_ops"

#: Retired OPS setting -> (the setting that took it over, its default when it
#: was retired). The fold reads the old name; the panel, the command line
#: help and the documentation show the new one only.
MERGED_OPS_SETTINGS: Dict[str, Tuple[str, Any]] = {
    "ops_scoring_workers": ("n_workers", 4),
    "ops_cluster_search_workers": ("n_workers", 4),
    "ops_consensus_workers": ("n_workers", 1),
    "ops_maxproj_workers": ("n_workers", 1),
    "ops_etest_workers": ("n_workers", 0),
    "ops_power_sim_workers": ("n_workers", 1),
    "cpg_painting_frame_shift": ("cpg_align_source", "periscope_logged"),
    "ops_escapers": ("ops_penetrance", False),
    "ops_ph_shared_cell_split_cellprob": ("ops_ph_shared_cell_split", False),
    "ops_sbs_keep_raw": ("ops_sbs_store_pixels", True),
    "ops_storage": ("", "spacr_store"),
    "ops_decode_qc_split": ("", "field"),
    "ops_cluster_reference_dir": ("ops_reference_dir", None),
    "ops_cluster_target": ("ops_cluster_target_clusters", 251),
    "cellpose_diameter": ("ops_sbs_cellpose_diameter", None),
    "ops_consensus_enabled": ("ops_phases", True),
    "ops_cluster_search_enabled": ("ops_phases", False),
    "ops_maxproj_enabled": ("ops_phases", False),
    "ops_voyager3_enabled": ("ops_phases", False),
    "ops_power_sim": ("ops_phases", False),
    "ops_ph_secondary_registration": ("ops_ph_register_files", "none"),
    "ops_ph_secondary_accept": ("ops_ph_register_files", "ncc"),
    "ops_ph_secondary_fallback": ("ops_ph_register_files", "well_median"),
}


def _is_blank(value) -> bool:
    """Whether a stored setting value is empty."""
    return value is None or (isinstance(value, str) and not value.strip())


def _word(value) -> str:
    """A stored word setting in lower case, blank for an empty one."""
    return "" if value is None else str(value).strip().lower()


def merged_override(settings, name, kept):
    """The value an older run used where the setting ``kept`` cannot say it.

    :param settings: the settings mapping.
    :param name: the entry of :data:`MERGED_RECORD_KEY`.
    :param kept: the setting that stayed.
    :returns: the old value, or None when there is none or ``kept`` was
        changed since the file was read.
    """
    record = settings.get(MERGED_RECORD_KEY)
    if isinstance(record, str):
        import ast

        try:
            record = ast.literal_eval(record)
        except (ValueError, SyntaxError):
            return None
    entry = record.get(name) if isinstance(record, dict) else None
    if not entry:
        return None
    then, value = entry
    now = settings.get(kept, OPS_DEFAULTS.get(kept))
    if then != now and not (_is_blank(then) and _is_blank(now)):
        return None
    return value


def _keep_merged_override(settings, name, kept, value):
    """Record ``value`` for :func:`merged_override`."""
    record = dict(settings.get(MERGED_RECORD_KEY) or {})
    record[name] = [settings.get(kept, OPS_DEFAULTS.get(kept)), value]
    settings[MERGED_RECORD_KEY] = record


class _MergeFold:
    """One pass of :func:`_fold_merged_ops_settings` over one mapping.

    :param settings: the mapping, edited in place.
    :param old_run: True for a file stamped below :data:`OPS_MERGE_VERSION`:
        a key it lacks had the default of its day.
    :param quiet: True to log nothing.
    """

    def __init__(self, settings, old_run, quiet=False):
        """Note the retired settings that ``settings`` gives."""
        self.settings, self.old_run, self.quiet = settings, old_run, quiet
        self.given = {key: settings[key] for key in MERGED_OPS_SETTINGS if key in settings}
        self.changed = set()

    def take(self, *names):
        """The values of retired ``names``, removed; None when the group is not in play."""
        if not self.old_run and not any(name in self.given for name in names):
            return None
        for name in names:
            self.settings.pop(name, None)
        return [self.given.get(name, MERGED_OPS_SETTINGS[name][1]) for name in names]

    def set(self, key, value):
        """Store ``value`` under the setting that stayed."""
        if key not in self.settings or self.settings[key] != value:
            self.settings[key] = value
            self.changed.add(key)

    def say(self, name, text):
        """Log what became of ``name``; quiet for a value the file does not hold."""
        if not self.quiet and (name in self.given or name in self.settings):
            import logging

            logging.getLogger("spacr.ops_settings").warning("%s: %s", name, text)


def _merge_crop_size(fold):
    """``ops_crop_size`` decides alone; an older run cut the cell's box plus ``crop_margin_px`` whenever that was set."""
    s = fold.settings
    if not fold.old_run or _is_blank(s.get("ops_crop_size")):
        return
    margin = s.get("crop_margin_px", 0)
    if _is_blank(margin):
        return
    fold.say("ops_crop_size", f"{s['ops_crop_size']} had no effect in this run, because "
             f"crop_margin_px was {margin}: each crop was the cell's box plus that margin, and it "
             f"stays so. To cut fixed squares, set ops_crop_size again.")
    s["ops_crop_size"] = None


def _one_of(name, value, allowed):
    """``value`` as a word of ``allowed``; its first word when empty."""
    word = _word(value) or allowed[0]
    if word not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}; got {value!r}")
    return word


def _merge_registration(fold):
    """``ops_ph_register_files`` names the whole rule; three settings beside it acted only under ``'none'``."""
    names = ("ops_ph_secondary_registration", "ops_ph_secondary_accept",
             "ops_ph_secondary_fallback")
    values = fold.take(*names)
    if values is None:
        return
    mode = _one_of(names[0], values[0], ("none", "phase_correlation"))
    accept = _one_of(names[1], values[1] or "ncc", ("ncc", "running_median"))
    fallback = _one_of(names[2], values[2], ("well_median", "none"))
    asked = ("none" if mode == "none" else "shift_ncc" if accept == "ncc"
             else "shift_running_median" if fallback == "well_median"
             else "shift_running_median_no_fallback")
    rule = _word(fold.settings.get("ops_ph_register_files", OPS_DEFAULTS["ops_ph_register_files"]))
    if rule == "none":
        if asked != "none":
            fold.set("ops_ph_register_files", asked)
            fold.say(names[0], f"read as ops_ph_register_files={asked!r}, the one setting for it now.")
    elif rule.startswith("shift_"):
        if names[0] in fold.given and asked != rule:
            raise ValueError(f"ops_ph_register_files is {rule!r}, but {', '.join(names)} ask for "
                             f"{asked!r}. They are one setting; keep ops_ph_register_files and "
                             f"remove the others.")
    else:
        for name, value in zip(names, values):
            if _word(value) != MERGED_OPS_SETTINGS[name][1]:
                fold.say(name, f"{value!r} had no effect, because ops_ph_register_files is "
                         f"{rule!r}; it is left out.")


def _merge_mitotic(fold):
    """``ops_mitotic_source`` says who calls mitotic cells; a model used to win over ``'rule'``."""
    s = fold.settings
    if _is_blank(s.get("ops_mitotic_model")):
        return
    if not fold.old_run and not _is_blank(s.get("ops_mitotic_source")):
        return
    if _word(s.get("ops_mitotic_source")) in ("", "rule"):
        fold.set("ops_mitotic_source", "classifier")
        fold.say("ops_mitotic_source", "read as 'classifier', because ops_mitotic_model is set and "
                 "that is what this run used. Set it to 'rule' for the DNA rule.")


def ops_phase_names(settings):
    """The phases ``ops_phases`` names, as a tuple; empty when it names none.

    :param settings: read for ``ops_phases``: None, a list, or names joined
        by commas or semicolons.
    """
    value = settings.get("ops_phases")
    if isinstance(value, str):
        value = value.replace(";", ",").split(",")
    return tuple(str(part).strip() for part in (value or ()) if str(part).strip())


#: The phases after which an older ``ops_voyager3_enabled`` started Voyager3.
_VOYAGER3_AFTER = ("cluster_sweep", "cluster_sweep_only", "cluster_consensus", "cluster_bench_test")


def with_sweep_phases(settings, phases):
    """``phases`` with those that belong to ``cluster_sweep``.

    ``cluster_sweep`` includes the consensus clustering (item 1189) and
    ``cluster_sweep_only`` leaves it out. An older file that switched other
    phases on beside the sweep keeps them (:func:`merged_override`), also
    when the caller names the phases.

    :param settings: the settings mapping.
    :param phases: the phase names asked for.
    :returns: the names to run, ``cluster_sweep_only`` read as
        ``cluster_sweep``.
    """
    older = merged_override(settings, "sweep_phases", "ops_phases") or {"consensus": True, "also": []}
    out = ["cluster_sweep" if name == "cluster_sweep_only" else name for name in phases]
    if "cluster_sweep" in phases:
        out += ["cluster_consensus"] if older["consensus"] else []
        out += [name for name in older["also"] if name != "voyager3"]
    if "voyager3" in older["also"] and any(name in phases for name in _VOYAGER3_AFTER):
        out.append("voyager3")
    return list(dict.fromkeys(out))


def _merge_phase_switches(fold):
    """``ops_phases`` names every phase; four switches beside it started one after the sweep."""
    names = ("ops_consensus_enabled", "ops_cluster_search_enabled", "ops_maxproj_enabled",
             "ops_voyager3_enabled")
    values = fold.take(*names)
    if values is None:
        return
    from .settings import _legacy_switch_is_on

    consensus, search, maxproj, voyager3 = [_legacy_switch_is_on(value) for value in values]
    also = ["cluster_search"] * search + ["cluster_maxproj"] * maxproj + ["voyager3"] * voyager3
    phases = list(ops_phase_names(fold.settings))
    before = list(phases)
    if "cluster_sweep" in phases:
        if not consensus and "cluster_consensus" not in phases:
            phases[phases.index("cluster_sweep")] = "cluster_sweep_only"
        phases += [name for name in also if name != "voyager3" and name not in phases]
    if voyager3 and "voyager3" not in phases and any(name in phases for name in _VOYAGER3_AFTER):
        phases.append("voyager3")
    if phases != before:
        fold.set("ops_phases", phases)
        for name, on in zip(names, (consensus, search, maxproj, voyager3)):
            fold.say(name, f"{on}: ops_phases, the one setting for it now, is {', '.join(phases)}.")
    for name, on, phase in zip(names, (consensus, search, maxproj, voyager3),
                               ("cluster_consensus", "cluster_search", "cluster_maxproj", "voyager3")):
        if not on and phase in before and name in fold.given:
            fold.say(name, f"False did not stop {phase}, which ops_phases names; it stays named.")
    if also or not consensus:
        _keep_merged_override(fold.settings, "sweep_phases", "ops_phases",
                              {"consensus": consensus, "also": also})


def _merge_power_sim(fold):
    """``ops_phases`` ``'power_sim'`` runs the power simulation; the switch beside it did when no phase was named."""
    values = fold.take("ops_power_sim")
    if values is None:
        return
    from .settings import _legacy_switch_is_on

    if not _legacy_switch_is_on(values[0]):
        return
    named = ops_phase_names(fold.settings)
    if not named or named == ("stitch", "phenotype", "objects", "decode"):
        fold.set("ops_phases", ["power_sim"])
        fold.say("ops_power_sim", "read as ops_phases='power_sim', the one setting for it now.")
    elif named != ("power_sim",):
        fold.say("ops_power_sim", f"True had no effect, because ops_phases names {', '.join(named)}; "
                 f"it is left out.")


def _merge_pixel_reach(fold):
    """``ops_pixel_footprint`` is the reach of a fallback pixel; ``ops_pixel_radius`` used to cut it without a word.

    ``ops_pixel_radius`` stays: it is the wider reach of the pixel bleed gate
    and the reach under ``'nearest_nucleus'``.
    """
    s = fold.settings
    if not fold.old_run or _word(s.get("ops_pixel_ownership")) == "nearest_nucleus":
        return
    radius = s.get("ops_pixel_radius")
    radius = 10.0 if _is_blank(radius) else float(radius)
    footprint = s.get("ops_pixel_footprint", OPS_DEFAULTS["ops_pixel_footprint"])
    if _is_blank(footprint):
        _keep_merged_override(s, "pixel_cap", "ops_pixel_footprint", radius)
        return
    reach = min(float(footprint), radius, 15.0)
    if reach != float(footprint):
        fold.say("ops_pixel_footprint", f"{footprint} had no full effect in this run, because "
                 f"ops_pixel_radius was {radius:g}: a pixel voted up to {reach:g} px from a nucleus, "
                 f"and ops_pixel_footprint is now {reach:g}.")
        fold.set("ops_pixel_footprint", reach)


def _merge_sbs_diameter(fold):
    """``ops_sbs_cellpose_diameter`` is the sequencing nucleus diameter; a set ``cellpose_diameter`` won over it."""
    values = fold.take("cellpose_diameter")
    if values is None:
        return
    from .object import _eval_diameter

    old = _eval_diameter(values[0], "cellpose_diameter")
    if not old:
        return
    kept = fold.settings.get("ops_sbs_cellpose_diameter")
    now = _eval_diameter(kept, "ops_sbs_cellpose_diameter")
    if now and float(now) != float(old) and not fold.old_run:
        raise ValueError(f"ops_sbs_cellpose_diameter is {kept} and cellpose_diameter is {values[0]}. "
                         f"They are one setting, the nucleus diameter of the sequencing images; keep "
                         f"ops_sbs_cellpose_diameter and remove cellpose_diameter.")
    fold.set("ops_sbs_cellpose_diameter", float(old))
    fold.say("cellpose_diameter", f"{values[0]} is applied as ops_sbs_cellpose_diameter, the one setting "
             f"for it now" + (f"; it won over the {kept} there." if now and float(now) != float(old) else "."))


def _merge_reference_dir(fold):
    """``ops_reference_dir`` holds the references of every score; ``ops_cluster_reference_dir`` won for clusters."""
    values = fold.take("ops_cluster_reference_dir")
    if values is None or not values[0]:
        return
    old, kept = values[0], fold.settings.get("ops_reference_dir")
    if not kept:
        fold.set("ops_reference_dir", old)
        fold.say("ops_cluster_reference_dir", "is applied as ops_reference_dir, the one setting for it now; "
                 "the scoring phase, the E-test and the image map read it too.")
    elif kept != old and fold.old_run:
        _keep_merged_override(fold.settings, "cluster_reference_dir", "ops_reference_dir", old)
        fold.say("ops_cluster_reference_dir", f"{old} is kept for the clusters of this run beside "
                 f"ops_reference_dir {kept}; to use one folder, set ops_reference_dir again (it takes a "
                 f"list of folders).")
    elif kept != old:
        raise ValueError(f"ops_reference_dir is {kept!r} and ops_cluster_reference_dir is {old!r}. They are "
                         f"one setting; keep ops_reference_dir, which also takes a list of folders, and "
                         f"remove ops_cluster_reference_dir.")


def _merge_cluster_target(fold):
    """``ops_cluster_target_clusters`` is the cluster count clusterings are compared at, also in the benchmark."""
    values = fold.take("ops_cluster_target")
    if values is None:
        return
    s = fold.settings
    old = int(values[0] or 251)
    kept = int(s.get("ops_cluster_target_clusters") or OPS_DEFAULTS["ops_cluster_target_clusters"])
    if old == kept or not (fold.old_run or "ops_cluster_target" in fold.given):
        return
    if not s.get("ops_cluster_benchmark"):
        return
    _keep_merged_override(s, "benchmark_target", "ops_cluster_target_clusters", old)
    fold.say("ops_cluster_target", f"{old} is kept for the cluster benchmark of this run; the sweep uses "
             f"ops_cluster_target_clusters {kept}, the one setting for both now.")


def _one_word_of(settings, name, words, older) -> str:
    """The value of a word setting, checked.

    :param settings: the settings mapping.
    :param name: the setting.
    :param words: the values it takes, in the order the error names them.
    :param older: what an empty value and older True and False mean.
    :raises ValueError: for another value.
    """
    value = settings.get(name)
    word = _word(value)
    word = older.get(word, word)
    if word not in words:
        raise ValueError(f"{name} must be {', '.join(words[:-1])} or {words[-1]}; got {value!r}")
    return word


def penetrance_mode(settings) -> str:
    """``ops_penetrance``: ``'off'``, ``'on'`` or ``'escapers'``.

    :param settings: the settings mapping.
    :raises ValueError: for another value. True and False, as older settings
        hold it, are ``'on'`` and ``'off'``.
    """
    return _one_word_of(settings, "ops_penetrance", ("off", "on", "escapers"),
                        {"": "off", "true": "on", "false": "off"})


def sbs_pixel_mode(settings) -> str:
    """``ops_sbs_store_pixels``: ``'both'``, ``'store'`` or ``'raw'``.

    :param settings: the settings mapping.
    :raises ValueError: for another value. True and False, as older settings
        hold it, are ``'both'`` and ``'raw'``.
    """
    return _one_word_of(settings, "ops_sbs_store_pixels", ("both", "store", "raw"),
                        {"": "both", "true": "both", "false": "raw"})


def _merge_penetrance(fold):
    """``ops_penetrance`` ``'escapers'`` also writes the escapers; the switch beside it needed the fit."""
    values = fold.take("ops_escapers")
    if values is None:
        return
    from .settings import _legacy_switch_is_on

    mode = penetrance_mode(fold.settings)
    if _legacy_switch_is_on(values[0]):
        if mode == "off":
            raise ValueError("ops_escapers is on and ops_penetrance is off, but the escapers are read from "
                             "the penetrance fit. Set ops_penetrance to escapers, the one setting for both "
                             "now, or remove ops_escapers.")
        mode = "escapers"
        fold.say("ops_escapers", "read as ops_penetrance='escapers', the one setting for both now.")
    if "ops_penetrance" in fold.settings or mode != "off":
        fold.set("ops_penetrance", mode)


def _merge_split_cellprob(fold):
    """``ops_ph_shared_cell_split`` ``'evidence_cellprob'`` also asks the cell model; the switch counted under ``'evidence'``."""
    values = fold.take("ops_ph_shared_cell_split_cellprob")
    if values is None:
        return
    from .settings import _legacy_switch_is_on

    if not _legacy_switch_is_on(values[0]):
        return
    mode = _word(fold.settings.get("ops_ph_shared_cell_split")) or "off"
    if mode == "evidence":
        fold.set("ops_ph_shared_cell_split", "evidence_cellprob")
        fold.say("ops_ph_shared_cell_split_cellprob", "read as ops_ph_shared_cell_split='evidence_cellprob', "
                 "the one setting for both now.")
    elif mode != "evidence_cellprob":
        fold.say("ops_ph_shared_cell_split_cellprob", f"True had no effect, because ops_ph_shared_cell_split is "
                 f"{mode!r}; it is left out.")


def _merge_sbs_pixels(fold):
    """``ops_sbs_store_pixels`` says where the sequencing pixels stay: in the store, as tiles or both."""
    values = fold.take("ops_sbs_keep_raw")
    if values is None:
        return
    from .settings import _legacy_switch_is_on

    mode, keep = sbs_pixel_mode(fold.settings), _legacy_switch_is_on(values[0])
    if mode == "both" and not keep:
        mode = "store"
        fold.say("ops_sbs_keep_raw", "False is read as ops_sbs_store_pixels='store', the one setting for both now.")
    elif mode == "raw" and not keep:
        fold.say("ops_sbs_keep_raw", "False had no effect: tiles that are not in the store are never deleted.")
    elif mode == "store" and keep and "ops_sbs_keep_raw" in fold.given:
        raise ValueError("ops_sbs_store_pixels is 'store', which deletes the tiles once they are stored, and "
                         "ops_sbs_keep_raw is True, which keeps them. They are one setting; set "
                         "ops_sbs_store_pixels to both, store or raw and remove ops_sbs_keep_raw.")
    if "ops_sbs_store_pixels" in fold.settings or mode != "both":
        fold.set("ops_sbs_store_pixels", mode)


def _merge_single_choices(fold):
    """Two settings with one legal value each are gone; another value is still refused."""
    for name, allowed in (("ops_storage", ("", "spacr_store", "current")), ("ops_decode_qc_split", ("", "field"))):
        values = fold.take(name)
        if values is not None and _word(values[0]) not in allowed:
            raise ValueError(f"{name} is no longer a setting: {allowed[1]!r} is its only value; got {values[0]!r}")


def _merge_frame_shift(fold):
    """``cpg_align_source`` says where the painting-to-sequencing shift comes from, for masks and for images.

    Whether anything is moved follows from ``ops_prefix_masks_frame``.
    """
    name = "cpg_painting_frame_shift"
    values = fold.take(name)
    if values is None:
        return
    s = fold.settings
    shift = _word(values[0]) or "none"
    if shift not in ("periscope_logged", "register", "none"):
        raise ValueError(f"{name} must be one of ['periscope_logged', 'register', 'none']; got {values[0]!r}")
    source = _word(s.get("cpg_align_source", OPS_DEFAULTS["cpg_align_source"])) or "periscope_logged"
    if (_word(s.get("ops_prefix_masks_frame")) or "sbs") == "painting":
        if shift != "none" and name in fold.given:
            fold.say(name, f"{shift!r} is left out: masks in the painting frame need no shift of the images.")
    elif shift != source:
        _keep_merged_override(s, "painting_frame_shift", "cpg_align_source", shift)
        fold.say(name, f"{shift!r} is kept for the images of this run beside cpg_align_source {source!r}, the "
                 f"one setting for both now.")


def phase_workers(settings, phase) -> int:
    """How many workers an analysis phase may start: ``n_workers`` (item 1273).

    :param settings: the settings mapping.
    :param phase: ``'scoring'``, ``'cluster_search'``, ``'consensus'``,
        ``'maxproj'``, ``'etest'`` or ``'power_sim'``.
    :returns: at least 1; what a file from before item 1273 gave the phase
        while its ``n_workers`` is unchanged (0 there lets the E-test choose).
    """
    older = (merged_override(settings, "phase_workers", "n_workers") or {}).get(phase)
    if older is not None:
        return int(older)
    return max(1, int(ops_setting(settings, "n_workers")))


def _merge_phase_workers(fold):
    """``n_workers`` is the worker count of every phase; six analysis phases had a count of their own."""
    phases = ("scoring", "cluster_search", "consensus", "maxproj", "etest", "power_sim")
    names = [f"ops_{phase}_workers" for phase in phases]
    values = fold.take(*names)
    if values is None:
        return
    if fold.old_run:
        older = {phase: int(MERGED_OPS_SETTINGS[name][1] if _is_blank(value) else value)
                 for phase, name, value in zip(phases, names, values)}
    else:
        older = {phase: int(fold.given[name]) for phase, name in zip(phases, names)
                 if not _is_blank(fold.given.get(name))}
    older = {phase: count if count > 0 or phase == "etest" else MERGED_OPS_SETTINGS[f"ops_{phase}_workers"][1]
             for phase, count in older.items()}
    if not older:
        return
    _keep_merged_override(fold.settings, "phase_workers", "n_workers", older)
    for phase, name in zip(phases, names):
        if fold.given.get(name) not in (None, "", MERGED_OPS_SETTINGS[name][1]):
            fold.say(name, f"{fold.given[name]} is kept for this run; n_workers is the one setting for it now.")


#: The merges, in the order they are applied.
_OPS_MERGES = (_merge_crop_size, _merge_registration, _merge_mitotic, _merge_phase_switches,
               _merge_power_sim, _merge_pixel_reach, _merge_sbs_diameter,
               _merge_reference_dir, _merge_cluster_target, _merge_penetrance,
               _merge_split_cellprob, _merge_sbs_pixels, _merge_single_choices,
               _merge_frame_shift, _merge_phase_workers)


def _fold_merged_ops_settings(settings, version=None, quiet=False):
    """Read the retired OPS settings of :data:`MERGED_OPS_SETTINGS` as their run did (item 1273).

    Two settings used to decide one thing, and one of them won without a
    message. The winner's value goes to the setting that stayed, each with a
    log line. Runs after the defaults of an older version were filled in, so
    a key that is missing had the default of its day.

    :param settings: the mapping, edited in place.
    :param version: the settings version of the file, 0 for one without a
        stamp; None for a mapping that is not a file (its retired keys are
        still read).
    :param quiet: True to log nothing, for a record read many times.
    :returns: ``settings``.
    :raises ValueError: when a retired name and the setting that stayed ask
        for two different things and no older run says which one counted.
    """
    old_run = version is not None and int(version) < OPS_MERGE_VERSION
    if not old_run and not any(key in settings for key in (*MERGED_OPS_SETTINGS, "ops_mitotic_model")):
        return settings
    fold = _MergeFold(settings, old_run, quiet)
    for merge in _OPS_MERGES:
        merge(fold)
    from .settings import EXPLICIT_KEYS_KEY, _explicit_record

    legacy, keys = _explicit_record(settings)
    if keys and keys & set(fold.given):
        keys = (keys - set(fold.given)) | fold.changed
        settings[EXPLICIT_KEYS_KEY] = (["default_equals_unset", *sorted(keys)] if legacy
                                       else sorted(keys))
    return settings


def ops_defaults(settings=None):
    """The settings the OPS engine reads, with their defaults filled in.

    A settings file written before item 969 names the nuclei model
    ``cellpose_model``; it is moved to ``ops_sbs_nucleus_model`` first, so the
    default does not take its place. The settings of item 1273 that another one took over are read as
    their run did (:func:`_fold_merged_ops_settings`).

    :param settings: caller's settings, filled in with the defaults.
    :returns: the completed settings dict.
    """
    settings = settings if settings is not None else {}
    from .settings import _fold_renamed_settings

    _fold_renamed_settings(settings)
    from .settings import record_explicit_keys

    record_explicit_keys(settings)
    _fold_merged_ops_settings(settings)
    for key, value in OPS_DEFAULTS.items():
        settings.setdefault(key, value)
    return settings


def ops_setting(settings, key):
    """One setting's value, ``OPS_DEFAULTS[key]`` when it is unset.

    The one place a reader that may run without :func:`ops_defaults` having
    filled the dict (an internal helper called on its own) takes the default
    from, so no module carries a second default table. ``None`` and ``""``
    count as unset.

    :param settings: the settings mapping.
    :param key: a key of ``OPS_DEFAULTS``.
    :returns: the set value, or the declared default.
    """
    value = settings.get(key)
    return OPS_DEFAULTS[key] if value is None or value == "" else value


def register(replace: bool = False) -> bool:
    """Register the OPS defaults, types, categories and help.

    Idempotent by default: a module imported from both the GUI and a headless
    run registers twice, and that must not be an error.

    :param replace: overwrite an existing registration rather than declining.
    :returns: True when this call did the registering.
    """
    from .settings import has_registered_defaults, register_defaults

    if has_registered_defaults("ops") and not replace:
        return False
    register_defaults(
        "ops",
        ops_defaults,
        replace=True,
        expected_types=OPS_TYPES,
        tooltips=OPS_TOOLTIPS,
        categories=OPS_CATEGORIES,
        description=OPS_DESCRIPTION,
    )
    return True


SPATIAL_MASK_DEFAULTS: Dict[str, object] = {
    "spatial_source": None,
    "spatial_platform": "auto",
    "spatial_dst": None,
    "spatial_sample": "",
    "spatial_level": 0,
    "spatial_window": "",
    "spatial_window_unit": "um",
    "spatial_tile_size": 2048,
    "spatial_tile_overlap": 160,
    "spatial_segmenter": "cellpose",
    "spatial_stain": "auto",
    "spatial_cellpose_model": "cpsam",
    "spatial_diameter": None,
    "spatial_tile_batch": 0,
    "spatial_cell_expansion_um": 5.0,
    "spatial_gpu": False,
    "mask_image_format": "npy",
}

SPATIAL_MAP_DEFAULTS: Dict[str, object] = {
    "spatial_source": None,
    "spatial_platform": "auto",
    "spatial_masks_dir": None,
    "spatial_bin_um": 2,
    "spatial_min_qv": 20.0,
    "spatial_objects": "cell,nucleus",
    "spatial_pathogen_genes": "",
    "spatial_min_pathogen_transcripts": 1,
    "spatial_gene": "",
    "spatial_anndata": True,
}

SPATIAL_TYPES: Dict[str, object] = {
    "spatial_source": (str, type(None)),
    "spatial_platform": str,
    "spatial_dst": (str, type(None)),
    "spatial_sample": str,
    "spatial_level": int,
    "spatial_window": str,
    "spatial_window_unit": str,
    "spatial_tile_size": int,
    "spatial_tile_overlap": int,
    "spatial_segmenter": str,
    "spatial_stain": str,
    "spatial_cellpose_model": str,
    "spatial_diameter": (float, int, type(None)),
    "spatial_tile_batch": (int, type(None)),
    "spatial_cell_expansion_um": (float, int),
    "spatial_gpu": bool,
    "mask_image_format": str,
    "spatial_masks_dir": (str, type(None)),
    "spatial_bin_um": int,
    "spatial_min_qv": (float, int),
    "spatial_objects": str,
    "spatial_pathogen_genes": str,
    "spatial_min_pathogen_transcripts": int,
    "spatial_gene": str,
    "spatial_anndata": bool,
}

SPATIAL_MASK_CATEGORIES: Dict[str, List[str]] = {
    "Spatial input": [
        "spatial_source", "spatial_platform", "spatial_dst",
        "spatial_sample",
    ],
    "Spatial region & tiling": [
        "spatial_level", "spatial_window", "spatial_window_unit",
        "spatial_tile_size", "spatial_tile_overlap",
    ],
    "Spatial segmentation": [
        "spatial_segmenter", "spatial_stain", "spatial_cellpose_model",
        "spatial_diameter", "spatial_tile_batch", "spatial_cell_expansion_um",
        "spatial_gpu",
    ],
}

SPATIAL_MAP_CATEGORIES: Dict[str, List[str]] = {
    "Spatial input": [
        "spatial_source", "spatial_platform", "spatial_masks_dir",
    ],
    "Spatial mapping": [
        "spatial_bin_um", "spatial_min_qv", "spatial_objects",
        "spatial_gene", "spatial_anndata",
    ],
    "Spatial infection": [
        "spatial_pathogen_genes", "spatial_min_pathogen_transcripts",
    ],
}

SPATIAL_TOOLTIPS: Dict[str, str] = {
    "spatial_source":
        "(str or None) - The platform's output folder: a Xenium output "
        "bundle (transcripts.parquet, experiment.xenium and the morphology "
        "image) or a Space Ranger outs folder of a Visium HD run "
        "(binned_outputs/ and the full-resolution H&E or IF image beside "
        "it). Mask generation segments its image; barcode mapping reads its "
        "transcripts or bins. Default None.",
    "spatial_platform":
        "(str) - Which 10x platform wrote spatial_source: auto, xenium, "
        "visium_hd (Visium HD bins) or visium (standard spot-based Visium). "
        "auto reads it from the files present; set it only when a folder "
        "holds more than one layout. Default auto.",
    "spatial_dst":
        "(str or None) - Where the fields are written: merged/, stack/, "
        "masks/ and measurements/measurements.db with the spatial_fields "
        "and spatial_objects tables, the same layout Measure reads after "
        "Mask Generation. Point Measure's src at <spatial_dst>/merged and "
        "Spatial Map Barcodes' spatial_masks_dir at spatial_dst. Empty "
        "writes a spacr_spatial folder inside spatial_source. Default None.",
    "spatial_sample":
        "(str) - The plate name of the fields, the first part of every "
        "file name and measurement key, so a second slide measured into "
        "the same database stays apart. Empty uses the source folder's "
        "name. Default empty.",
    "spatial_level":
        "(int) - Which pyramid level of the slide image to segment and "
        "write: 0 is full resolution, each level up halves it. Level 1 of "
        "a Xenium morphology image (0.425 um per pixel) still resolves "
        "nuclei and segments four times faster. An image without that "
        "level is read at its coarsest one and the scale is recorded. "
        "Default 0.",
    "spatial_window":
        "(str) - Segment only this part of the slide: x, y, width and "
        "height, in spatial_window_unit. Only the image tiles under it are "
        "read. Empty segments the whole slide. Default empty.",
    "spatial_window_unit":
        "(str) - The unit of spatial_window: um (micrometres, through the "
        "image's pixel size) or px (pixels of the chosen level). "
        "Default um.",
    "spatial_tile_size":
        "(int) - Edge of each segmentation window and written field, in "
        "pixels. Larger windows mean fewer fields and seams but more memory "
        "per Cellpose call and larger arrays for Measure. Default 2048.",
    "spatial_tile_overlap":
        "(int) - How far neighbouring windows overlap, in pixels. An object "
        "is kept from a window that saw all of it, so this has to exceed "
        "the largest cell including spatial_cell_expansion_um; objects no "
        "window saw whole are counted in the report and dropped. Raising "
        "it costs time. Default 160.",
    "spatial_segmenter":
        "(str) - How nuclei are found: cellpose runs the Cellpose model in "
        "spatial_cellpose_model; threshold is an Otsu threshold with a "
        "distance-transform watershed, seconds instead of minutes on a CPU "
        "but it merges touching nuclei more often. Default cellpose.",
    "spatial_stain":
        "(str) - Which image the segmenter sees: auto takes the nuclear "
        "(DAPI) channel of a Xenium image and the haematoxylin of an H&E "
        "image; dapi takes the first channel; hematoxylin unmixes "
        "haematoxylin from RGB; rgb gives Cellpose the colour image "
        "itself. Default auto.",
    "spatial_cellpose_model":
        "(str) - The Cellpose model that segments the nuclei: cpsam is the "
        "installed Cellpose's default model, any other name or path is "
        "loaded as that model. Default cpsam.",
    "spatial_diameter":
        "(float or None) - Expected nucleus diameter in pixels of the "
        "chosen level. Given, each window is rescaled so that this "
        "diameter becomes the size Cellpose expects; empty segments at the "
        "image's own scale. Default None.",
    "spatial_tile_batch":
        "(int) - How many 256-pixel tiles Cellpose passes through the "
        "network at once when it segments the stain. 0 follows the shared "
        "VRAM-aware mask_eval_batch_size (default auto_vram). The tile batch can "
        "move a few mask pixels, so set it to keep a run identical to an "
        "earlier one. Settings files from before this setting get 16, the "
        "value Spatial Mask Generation always used. Default 0.",
    "spatial_cell_expansion_um":
        "(float) - How far each nucleus is grown into a cell, in "
        "micrometres, without crossing a neighbour (Xenium's own default is "
        "5). The grown objects are the cell masks; the nuclei are written "
        "as the nucleus masks with the same labels. 0 writes the nuclei as "
        "the cells. Default 5.",
    "spatial_gpu":
        "(bool) - Run Cellpose on the graphics card when spaCR finds a "
        "usable one. Off keeps the run on the CPU, which is slower but "
        "leaves a shared card alone. Default False.",
    "spatial_masks_dir":
        "(str or None) - The folder Spatial Mask Generation wrote (its "
        "spatial_dst): the fields in merged/ and their places on the slide "
        "in measurements.db. Every transcript or bin is placed in those "
        "fields and the per-cell counts are written into the same "
        "measurements.db, keyed by prcfo, so they join Measure's tables. "
        "Default None.",
    "spatial_bin_um":
        "(int) - Which Visium HD bins are read: 2, 8 or 16 micrometres. "
        "2 um bins are smaller than a cell and give the sharpest "
        "assignment; 8 and 16 um bins are shared out over the cells they "
        "cover by area. Ignored for Xenium. Default 2.",
    "spatial_min_qv":
        "(float) - The lowest Xenium transcript quality (Phred-scaled QV) "
        "kept. 20 is the threshold of Xenium's own cell-feature matrix; "
        "lower keeps more transcripts and more misreads. Ignored for "
        "Visium HD. Default 20.",
    "spatial_objects":
        "(str) - Which mask planes the reads are counted into, separated "
        "by commas: cell, nucleus, or both. Each gets an "
        "<object>_expression table in measurements.db. Default "
        "cell,nucleus.",
    "spatial_pathogen_genes":
        "(str) - The pathogen's own probes or genes, separated by commas; a "
        "name ending in * matches every gene starting with the rest "
        "(CHIKV*). A cell holding at least spatial_min_pathogen_transcripts "
        "of them is infected; they are left out of the host comparisons. "
        "Empty skips the infection analysis. Default empty.",
    "spatial_min_pathogen_transcripts":
        "(int) - How many pathogen transcripts (Visium HD: UMI shares) make "
        "a cell infected. Raising it from 1 removes cells that carry a "
        "stray viral read from a neighbour. Default 1.",
    "spatial_gene":
        "(str) - A gene whose transcripts or bins colour the overlay "
        "figure drawn over the field with the most cells. Empty draws them "
        "uncoloured. Default empty.",
    "spatial_anndata":
        "(bool) - Also write the per-cell counts as an .h5ad file with the "
        "slide coordinates in obsm['spatial'], for scanpy or squidpy; needs "
        "the anndata package. Default True.",
}

SPATIAL_MASK_DESCRIPTION = (
    "Segment a whole Xenium morphology or Visium HD H&E slide: the slide is "
    "cut into overlapping windows, only the image tiles under each window "
    "are read, nuclei are found and grown into cells, objects seen whole "
    "by more than one window are sewn into one, and every window is "
    "written as a field in merged/ with its masks, the layout Measure "
    "reads after Mask Generation. The fields' places on the slide go to "
    "measurements.db, for Spatial Map Barcodes."
)

SPATIAL_MAP_DESCRIPTION = (
    "Read every Xenium transcript or Visium HD bin, put it in the pixel "
    "frame of the fields Spatial Mask Generation wrote (Xenium micrometres "
    "through the morphology pixel size, Visium HD through the "
    "full-resolution image) and count it into the cell or nucleus it falls "
    "in. Per-cell expression tables are written into measurements.db keyed "
    "like Measure's, with infection calls from pathogen genes, "
    "infected-versus-uninfected tests and an overlay."
)


def spatial_mask_defaults(settings=None):
    """The settings the Spatial Mask Generation engine reads, filled in.

    :param settings: caller's settings, filled in with the defaults.
    :returns: the completed settings dict.
    """
    settings = settings if settings is not None else {}
    for key, value in SPATIAL_MASK_DEFAULTS.items():
        settings.setdefault(key, value)
    return settings


def spatial_map_defaults(settings=None):
    """The settings the Spatial Map Barcodes engine reads, filled in.

    :param settings: caller's settings, filled in with the defaults.
    :returns: the completed settings dict.
    """
    settings = settings if settings is not None else {}
    for key, value in SPATIAL_MAP_DEFAULTS.items():
        settings.setdefault(key, value)
    return settings


def register_spatial(replace: bool = False) -> bool:
    """Register both spatial submodules' defaults, types, categories and help.

    :param replace: overwrite existing registrations rather than declining.
    :returns: True when this call did the registering.
    """
    from .settings import has_registered_defaults, register_defaults
    from .settings import tooltips as shared_tooltips

    done = False
    for key, factory, keys, cats, text in (
            ("spatial_masks", spatial_mask_defaults, SPATIAL_MASK_DEFAULTS,
             SPATIAL_MASK_CATEGORIES, SPATIAL_MASK_DESCRIPTION),
            ("spatial_map", spatial_map_defaults, SPATIAL_MAP_DEFAULTS,
             SPATIAL_MAP_CATEGORIES, SPATIAL_MAP_DESCRIPTION)):
        if has_registered_defaults(key) and not replace:
            continue
        register_defaults(
            key, factory, replace=True,
            expected_types={k: SPATIAL_TYPES[k] for k in keys},
            tooltips={k: SPATIAL_TOOLTIPS[k] if k in SPATIAL_TOOLTIPS
                      else shared_tooltips[k] for k in keys},
            categories=cats, description=text)
        done = True
    return done


register()
register_spatial()
