# Settings defaults that changed since 1.5.1.7 (draft for Einar to check)

Source: spacr/settings.py `DEFAULT_CHANGES` on origin/nightly (stamp `SETTINGS_SCHEMA_VERSION` 1000), `_DEFAULT_CHANGE_EARLIER`, new defaults read from ops_settings.py, settings.py, ops_large_sites.py and settings_spec.py, and docs/notes/release_notes_1.6.0.0.md.

How to read it: 1.5.1.7 carried no schema stamp, so every row (931 to 1000) is newer than the release. A file with no stamp replays the old value in the table. Most keys here are new since 1.5.1.7, so old means the behaviour 1.5.1.7 had, new means what a fresh file gets now. Rows 969, 972, 973, 985 and 1000 change no value and are left out. Where the ledger item is a dash, the row number is the only name the schema gives.


## OPS

| setting key | plain-language name | old default | new default | schema row | ledger item | what it changes for a user |
|---|---|---|---|---|---|---|
| `ops_compose_blend` | Blending of stitched sequencing tiles | average | feather | 931 | 931 | Stitched tile seams are smoothed instead of averaged. |
| `ops_registration_precision` | Number precision of image alignment | float64 | float32 | 932 | - | Alignment uses less memory and runs faster. |
| `ops_registration_backend` | Where image alignment runs | cpu | gpu | 932 | - | Alignment runs on the graphics card when there is one. |
| `ops_align_model` | Shape of the alignment between cycles | similarity | tile_affine | 933 | - | Each tile is aligned on its own, so local shifts are corrected. |
| `aggregation_defaults` | How each feature is summarised per well | legacy | per_feature | 934 | - | Each measurement gets its own summary rule and an extra per-well table is written. |
| `ops_placement_seed_export` | Save the tile placement seeds | False | True | 935 | - | The starting positions used to place tiles are saved with the run. |
| `ops_blas_threads` | Threads for matrix maths | 1 | 2 | 936 | - | Matrix calculations use two threads, so they run a little faster. |
| `ops_consensus_space` | Space where the gene consensus is built | refit | hybrid | 936 | - | Gene groups are built in a mixed space that is more stable. |
| `profile_optional_families, ops_ph_profile_optional_families` | Slow measurement families | texture_gabor, colocalisation, colocalisation_extra measured | None (not measured) | 937 | - | The three slow families of measurements are skipped unless you ask for them. |
| `seg_mask_vram_gb (large sites)` | Graphics memory for large-site masks (GB) | 0 | 6.0 | 938 | - | Large OPS sites are segmented in pieces sized to the graphics memory. |
| `ops_decode_auto_unreachable` | What to do when no threshold reaches the error target | strictest | lowest_fdr | 939 | - | If the error target cannot be met, the setting with the lowest error is taken. |
| `ops_decode_preset` | Guide-calling preset | none | rule_a_s2 | 940 | - | Guide calling starts from a tested set of rules, not from blank values. |
| `ops_decode_threshold_mode` | How call thresholds are chosen | manual | auto | 940 | - | Thresholds are chosen by the program, not typed in. |
| `ops_decode_auto_spot_grid` | Spot sizes tried by the automatic threshold | empty (939), then 150, 200, 250, 315, 400 (940), now empty | empty (chosen automatically) | 939, 940 | - | The spot sizes are chosen from the data. Net change since 1.5.1.7: none. |
| `ops_cluster_published_controls` | Keep the control rows of published clusterings | False | True | 941 | - | Published clusters keep their own control rows in comparisons. |
| `ops_bench_null_permutations` | Shuffles for the benchmark null | 200 | 1000 | 942 | - | Benchmark scores are compared with more shuffles, which is slower and steadier. |
| `seg_cells_from_nucleus_seeds (large sites)` | Grow cells from nucleus seeds | False | True | 943 | - | Cells at large sites are grown from nuclei, so each cell has a nucleus. |
| `seg_merge_small_nuclei_frac (large sites)` | Merge small nuclei fraction | 0.0 | 0.25 | 943 | - | Small nuclear fragments at large sites are merged into the neighbour. |
| `ops_read_mode` | Read scale in the prefix decode | log | None (chosen well by well) | 944 | - | The scale of the reads is picked for each well. |
| `ops_prefix_threshold_tuning` | Threshold tuning in the prefix decode | none | per_well_decoy | 944 | - | Each well gets its own threshold, set from decoy calls. |
| `ops_prefix_decoy_k` | Decoys in the prefix decode | 0 | 4 | 944 | - | Four decoys per guide give a measured false-call rate. |
| `ops_prefix_fdr_target_pct` | Error target of the prefix decode (percent) | 0.1 | 1.0 | 944 | - | The prefix decode accepts up to 1 percent false calls, not 0.1. |
| `ops_ph_tile_batch, ops_sbs_tile_batch, spatial_tile_batch` | Tiles per segmentation batch | 8, 16, 16 | 0 (automatic) | 948 | - | The batch size is chosen from the free graphics memory. |
| `ops_etest_mode` | Null for the E-test | empirical_null | guide_null | 946 | - | The E-test compares each gene with a null built from guides. |
| `ops_prefix_minority_min_reads` | Minimum reads for a minority call | 0 | 3 | 947 | - | A minority barcode needs at least 3 reads to count. |
| `ops_flatfield` | Flat-field correction of OPS images | none | exact | 952 | - | Uneven lighting is corrected, using the exact method. |
| `ops_flatfield_channel_fit` | Per-channel flat-field fit | legacy | None | 952 | - | No per-channel fit rule is applied unless you set one. |
| `ops_decode_fdr_calibration, ops_prefix_fdr_calibration` | Calibration of the error rate | none | never | 957 | - | Error rates are calibrated against never-used barcodes. |
| `ops_read_neighbour_discount` | Weight of reads from neighbouring cells | 1.0 | 0.25 | 959 | - | Reads that may come from a neighbour count a quarter as much. |
| `ops_feature_screen_permutations` | Shuffles in the feature screen | 0 | 500 | 960 | - | The feature screen now tests each feature against 500 shuffles. |
| `ops_feature_screen_ridge` | Smoothing in the feature screen | 0.0 | 1e-06 | 960 | - | A tiny smoothing term keeps the screen stable. |
| `ops_well_statistics` | Per-well statistics | legacy | two_pass | 962 | - | Well statistics are computed in two passes, which is more exact. |
| `ops_cross_field_ownership` | One owner field per cell | False | True | 963 | - | A cell seen in two overlapping fields is counted once. |
| `ops_cross_field_metric` | How the owner field is judged | overlap_fraction | centroid | 963 | - | The field whose centre is nearest wins. |
| `ops_cross_field_policy` | What happens to the other copies | one_per_cell | owner_only | 963 | - | Only the copy in the owner field is kept. |
| `ops_cross_field_rule` | Rule for picking the owner field | largest | nearest_centre | 963 | - | The owner is the field with the nearest centre. |
| `ops_pixel_read_gate` | Check pixel-only guide calls against reads | False | True | 964 | - | A guide call from pixels alone must agree with the sequencing reads. |
| `ops_min_top_share` | Minimum share of the top barcode | 0.0 | 0.9 | 966 | 1023 | A cell needs 90 percent of its reads on one barcode to be called. |
| `ops_footprint` | Read footprint (pixels) | 10.0 | 3.0 | 966 | 1023 | Reads are taken from a smaller area around each nucleus. |
| `ops_read_neighbour_reach` | Reach of the neighbour discount (pixels) | None | 10.0 | 966 | 1023 | Reads within 10 pixels of another nucleus are discounted. |
| `ops_cross_field_owner_centroid` | Centre used for the owner field | per_copy | linked | 970 | 1026 | All copies of a cell share one centre. |
| `ops_tile_origin` | Tile origin when pasting | float | paste | 971 | 1031 | Tiles are placed on whole pixels. |
| `ops_ph_segment_flatfield` | Segment on flat-field corrected DNA | False | True | 974 | - | Nuclei are found on the corrected image. |
| `ops_cellpose_model` | Cellpose weights for OPS | replay | cpsam_v2 | 975 | - | New runs use the cpsam_v2 weights. |
| `ops_ph_downsample` | Downsampling of phenotype images | 2 | 1 | 978 | 1039 | Phenotype images are segmented at full size. |
| `ops_pixel_ownership` | How pixel reads are assigned | nearest_nucleus | read_rule | 981 | 1044 | Pixel reads follow the same rule as the sequencing reads. |
| `ops_pixel_footprint` | Pixel assignment footprint (pixels) | None | 5.0 | 981 | 1044b | Pixel reads are assigned within 5 pixels. |
| `ops_owner_link_inherit` | Pass the sequencing link to the owner copy | off | inherit_nn | 982 | 1045 | The owner copy of a cell gets the genotype link. |
| `ops_pixel_quality` | Weakest pixel call that votes | 0.1 | 0.2 | 983 | 1049 | Weak pixel calls are ignored, so fewer false guide calls. |
| `ops_ph_nucleus_fragment_max_valley_dip, nucleus_fragment_max_valley_dip` | Valley dip limit for joining nucleus pieces | None | 0.30 | 967, 984 | 1024 | Only used when fragment merging is on, which it is not by default. |
| `ops_decode_target_fdr` | Error target for the dataset threshold | 0.1 | None (fair target is computed) | 986 | 1033b | The dataset tuner takes a fair target from the reference or 0.06. |
| `ops_decode_dataset_rule` | Rule of the dataset threshold | target_gain (987), knee (988) | beat_reference | 987, 988 | 1033c, 1033d | The tuner picks the point with the most cells that beats the reference. |
| `ops_ring_owner` | Use ring reads for nuclei with no core read | False | True | 998 | 1061f | Nuclei with an empty core can take reads from the ring around them. |
| `ops_decoy_library_k` | Decoys in the barcode library | 0 | 4 | 996 | 1098 | A decoy set is made, so the false-call rate can be measured. |
| `ops_storage` | Where OPS tables are stored | current (measurements.db) | spacr_store | 993 | 974, 0an | OPS tables go to the spaCR store. |
| `cell_cycle_s_g2_gate` | Cut between S and G2 phase | crossing | local_g2 | 997 | 1097 | Late S cells are no longer called G2 (plate A A1: S 22 to 14 percent, G2 3 to 14 percent). |

## Measure and Mask Generation

| setting key | plain-language name | old default | new default | schema row | ledger item | what it changes for a user |
|---|---|---|---|---|---|---|
| `cytoskeleton_object_support` | Keep cytoskeleton pixels inside the object | False | True | 958 | - | Skeleton counts only come from inside the object. |
| `size_filter_inclusive` | Size filter edge rule | False | True | 961 | - | Objects exactly at the size limit are kept. |
| `profile_outside_rule, ops_ph_profile_outside_rule` | What the outside ring may contain | background | object | 965 | - | Rings around objects use the object rule. |
| `spanning_merge` | Nucleus over several cells (Measure) | merge | best_parent | 976 | maintainer 2026-11-25 | The nucleus goes to the cell it overlaps most and no cells are joined. |
| `ops_ph_spanning_merge` | Nucleus over several cells (OPS) | best_parent (unstamped), merge (959-975) | best_parent | 976 | maintainer 2026-11-25 | No change since 1.5.1.7; flipped twice during development. |
| `ops_sbs_cellpose_diameter` | Cell diameter for sequencing images | None (below 973), 11.0 (973-979) | None | 980 | 1036 | No change since 1.5.1.7; 11.0 was tried and taken back. |
| `batch_size (Mask Generation)` | Images per batch | 50 (945), 0 (955) | auto_vram | 955 | - | Mask Generation picks the batch size from the free graphics memory. |
| `mask_eval_batch_size` | Batch size for mask evaluation | 0 | auto_vram | 955 | - | Mask evaluation picks its batch size from free graphics memory. |
| `randomize` | Shuffle before normalisation batches (OPS rule) | False | True | 955 | - | Only applies where the OPS tile batch key is set; Mask Generation was already True. |

## Store and file formats

| setting key | plain-language name | old default | new default | schema row | ledger item | what it changes for a user |
|---|---|---|---|---|---|---|
| `mask_image_format` | Format of saved masks | npy | ome-zarr | 949 | - | Masks go into fov.ome.zarr, not NPY files. |
| `crop_image_format` | Format of saved crops | png | ome-zarr | 949 | - | Crops go into the zarr store, not PNG files. |
| `crop_source, image_source` | Where crops and classifier images are read from | auto, load_images | ome-zarr | 949 | - | Crops are read from the zarr store. |
| `ops_ph_image_format` | Format of OPS phenotype images | npz | ome-zarr | 949 | - | Phenotype images go into the zarr store. |
| `ops_crop_image_format` | Format of OPS crops | tiff-tar | ome-zarr | 949 | - | OPS crops go into the zarr store. |
| `ome_zarr_ngff_version` | OME-Zarr version written | 0.5 (unstamped), 0.6 (960 to 989) | 0.6 | 990 | 1007 | New stores use OME-Zarr 0.6; pixels are the same. |
| `crop_store` | Where cell crops are kept | h5_shards | spacr_crops | 995 | - | Crops go to the shared crop.ome.zarr store. |

## GUI

No schema row changes a default that only the GUI reads. (The GUI shows the same defaults as the table above.)

## Other

No schema row falls outside the areas above.


## Rows that change no default since 1.5.1.7 (flipped twice)

Net effect since 1.5.1.7 is none, although the release notes list some of them as changes:

- `ops_sbs_cellpose_diameter` (rows 973 and 980): None, then 11.0 for files 973 to 979, then None again. The release notes say 11.0 to None; against 1.5.1.7 the default is None both times.
- `ops_ph_spanning_merge` (rows 959 earlier and 976): best_parent, then merge for 959 to 975, then best_parent. The release notes say merge to best_parent for both this setting and `spanning_merge`; only `spanning_merge` (Measure) truly changed.
- `ops_decode_auto_spot_grid` (rows 939 and 940): empty, then the five-value grid, then empty again. The release notes say the grid was 150, 200, 250, 315, 400 before; a file with no stamp replays empty.
- `ops_decode_dataset_rule` (rows 987 and 988): target_gain, knee, now beat_reference. Genuine change, but two steps.
- `batch_size` (rows 945 and 955): 50, then 0, now auto_vram in Mask Generation. Other modules still default to 50 or 64 as in 1.5.1.7.

## Mismatches between the release notes and DEFAULT_CHANGES

In DEFAULT_CHANGES but missing from the table "Settings defaults that changed since 1.5.1.7" in the 1.6.0.0 notes:

- Row 990 `ome_zarr_ngff_version` (0.5 to 0.6), row 993 `ops_storage` (current to spacr_store), row 995 `crop_store` (h5_shards to spacr_crops), row 997 `cell_cycle_s_g2_gate` (crossing to local_g2) and row 998 `ops_ring_owner` (False to True). Some are described in the text of the notes but not in the table.
- Row 984 also moves `nucleus_fragment_max_valley_dip` (None to 0.30), not only the `ops_ph_` twin that the notes list.

In the release notes but different from DEFAULT_CHANGES or the code:

- `ops_ring_owner`: the Known limitations section and the Planned section say it is off by default and that item 1061f has not landed. The code and row 998 say True. The notes need fixing.
- The notes say the settings stamp is schema 988; `SETTINGS_SCHEMA_VERSION` is 1000.
- `batch_size` 64: the notes give 64 for deep-learning modules and auto_vram in Mask Generation. The 64 default was already in 1.5.1.7 in the same place, so it is not a change; only Mask Generation changed.
- `randomize` False to True (row 955): the replay applies only where the OPS tile-batch key is read; Mask Generation already defaulted to True in 1.5.1.7.
- Rows 976 and 980: see the double-flip list above.
- The note for row 944 and 943 lists `ops_read_mode` None and the large-site keys; both match the code.

Worth a look: ops_decode.py holds internal rule dictionaries with `ops_pixel_quality` 0.1 and `ops_ring_owner` False (lines 72, 115, 496). These look like the frozen older rule, but they were not checked against the new defaults.
