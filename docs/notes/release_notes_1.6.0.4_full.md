## spaCR 1.6.0.4: full notes

These notes add the technical details to the [summary](release_notes_1.6.0.4.md). They list the changes since 1.6.0.3. The settings schema is 1273.

### Feature definitions 2

`feature_definitions` (Measure) and `ops_ph_feature_definitions` (OPS) are 2 for new settings. Files saved before schema 1254 replay 1. The number is written to every measured row in the column `feature_definitions`. Appending, merging, plate tables and training refuse rows of two definitions and name both numbers.

| Feature | Definitions 1 | Definitions 2 |
|---|---|---|
| `*_entropy_intensity`, `*_mode_intensity` | one grey level per distinct pixel value; on corrected images the entropy was the logarithm of the area | 8 grey levels between the 1st and 99th percentile of the object |
| `*_homogeneity_distance_*` | changed when an object was rotated | pixels of the object only, four directions, 32 grey levels |
| `*_skeleton_length`, `*_skeleton_branch_points` | nearly every pixel of the object passed the threshold | pixels brighter than the local mean of the object by the distance from its median to its 90th percentile; pieces under 8 pixels are left out; measured only when the family is named |
| `cytoplasm_*_outside_*` | a ring around the cytoplasm, with pixels of the nucleus | not written; `cytoplasm_*_inside_*` holds the cytoplasm pixels at most 5 pixels inside the cell border |

Cells rescued at OPS field seams are measured among all cells around them, with the channel shift of the field. This changes their neighbour and outside columns under both definitions.

A cell is not rescued when more than 1 % of its pixels lie where the nearest field has no image, for example in a black strip left by the registration of the images. The ownership table then gives `blank_in_nearest_field` in `rescue_failed`. To find affected cells in a finished project, look in `ops_phenotype_rescued_<well>.parquet` for rows whose mean intensities are 0 in every channel. To repair them, run `ph_ownership`, `merge`, the crops and the table phases again.

`spacr store recompute-features PROJECT --family NAME` replaces the columns of the named families, well by well. `--family changed` takes every family whose definition changed since the project was measured. Before anything is replaced it measures a sample of fields and compares the columns whose definition is unchanged; `--tolerance` sets the relative difference allowed, 0 by default. When the project holds columns that the new definitions no longer write, `--removed-columns keep` or `null` must be given. `--remove-column` with `--reason` takes further columns out. `--dry-run` prints the estimate, `--status` the finished recomputes and the tables and reports that are out of date, `--restore` puts the replaced values back.

### New genotypes for finished OPS wells

`spacr ops revote-genotypes RUN --plate PLATE --wells WELLS --rule RULE` compares and counts only, unless `--apply` is given. Without `--from-tiles` it votes again on the stored reads. With `--from-tiles` it decodes the sequencing tiles with the stored masks, which is needed for another read border. `--sequencing-source` names a folder that holds the tiles when the recorded one is gone. `--sample-fields` sets how many fields a dry run decodes; with `all` it decodes the whole well, and the same command goes on after a stop. The new calls replace the old ones only after the old settings gave the stored calls again.

### Settings

| Schema row | Setting | Value replayed for older files | Default now |
|---|---|---|---|
| 1254 | `feature_definitions`, `ops_ph_feature_definitions` | 1 | 2 |
| 1267 | `ops_guide_scaffolds` | empty list | three SpCas9 scaffolds |
| 1267 | `ops_guide_upstream` | empty | the end of the U6 promoter |
| 1267 | `ops_decoy_max_run` | 0 | 4 |
| 1267 | `ops_decoy_multiplicity` | `'asked'` | `'built'` |
| 1271 | `ops_read_edge_margin` | `'largest_shift'` | `'valid_pixels'` |

`timelapse_frame_limits` is blank by default and keeps every frame. A list of one index is read as blank.

| New setting | Default | What it does |
|---|---|---|
| `ops_call_rule` | `'top_share'` | `'more_reads'` calls the guide with more reads than the second one. |
| `ops_failed_field_links` | `'keep'` | `'drop'` gives the cells of a field whose alignment failed no link. |
| `ops_never_error_model` | `'distance_2'` | `'shells_background'` also counts guides three substitutions away and calls that do not depend on distance. |
| `ops_cycle_interpolation` | `'linear'` | `'cubic'` keeps the spot strength when a channel is moved by part of a pixel. |
| `ops_stitch_robust_solve` | off | Places tiles without the influence of a pair that disagrees by more than 2 pixels. |
| `profile_granularity_prefilter`, `ops_ph_granularity_prefilter` | `'none'` | `'smooth'` averages pixels before the field is subsampled. |
| `foci_tophat_radius_um`, `foci_sigma_um`, `foci_threshold` | 1.0625, 0.31875, 6 | Size and threshold of the foci family. `foci_tophat_radius_px` and `foci_sigma_px` give the sizes in pixels. |

| Joined setting | Setting that stays |
|---|---|
| `test_nr` | `test_images` |
| `FT`, `CP_probability` | `flow_threshold`, `CP_prob` |
| `save_original_images`, `delete_intermediate` | `keep_original_images` |
| `mask_parallel` | `mask_gpu_indices` |
| `batch_fields` | `batch_size` |
| `ultrack_max_distance` | `timelapse_displacement` |
| `organelle_remove_border` | `organelle_remove_border_objects` |
| `outlier_points` | `outlier_points_method`, with `'none'` |
| `representative_crops` | `representative_crops_n`, 0 writes none |
| `counterfactuals` | `counterfactual_crops`, 0 is off |
| `ops_scoring_workers`, `ops_consensus_workers`, `ops_maxproj_workers`, `ops_cluster_search_workers`, `ops_etest_workers`, `ops_power_sim_workers` | `n_workers` |
| `ops_consensus_enabled`, `ops_cluster_search_enabled`, `ops_maxproj_enabled`, `ops_voyager3_enabled`, `ops_power_sim` | `ops_phases` |
| `ops_ph_secondary_registration`, `ops_ph_secondary_accept`, `ops_ph_secondary_fallback` | `ops_ph_register_files` |
| `ops_escapers` | `ops_penetrance`, `'escapers'` |
| `ops_sbs_keep_raw` | `ops_sbs_store_pixels`, `'both'`, `'store'` or `'raw'` |
| `ops_ph_shared_cell_split_cellprob` | `ops_ph_shared_cell_split` |
| `ops_cluster_reference_dir`, `ops_cluster_target` | `ops_reference_dir`, `ops_cluster_target_clusters` |
| `cellpose_diameter` (OPS) | `ops_sbs_cellpose_diameter` |
| `cpg_painting_frame_shift` | `cpg_align_source` |

`max_failure_rate`, `shap_approximate`, `resnet_features`, `grayscale` and 16 Cellpose settings of Plaque had no effect and are gone, as are `save`, `filter`, `merge_pathogens` and `size_filter_inclusive` in Make Masks. `ops_storage` and `ops_decode_qc_split` had one value only.

### Records

- `ops_run_record.json` and the run journal hold the full commit, the changed program files and the number of unknown files (`code_state`, `spacr_code`). The mark `+dirty` is set when a tracked file or a Python file inside the package differs. Before, any unknown file set it; older records are compared by the older rule too.
- `flat_info.json` holds `offset_measured_on`: the wells and fields of the camera offset, the 0.1th percentile of their block means. Once the maps are built from objects, `n_fields`, `fields_by_well` and `wells_available` describe the maps. In a file without `offset_measured_on` these three describe the offset, and `built_from` the maps.
- A tile folder that is empty, incomplete or full of broken links no longer changes the channel shifts of fields whose images are in the project.
- The decode report lists what each sequencing cycle contributes and names a failed cycle.
