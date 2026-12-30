Reproducibility manifests
=========================

Every pipeline launched from the spaCR application or ``spacr-run`` creates a
run folder below ``~/.spacr/runs``. Recording happens inside the pipeline
worker, so inspecting and hashing a large plate does not block the desktop
event loop.

Each folder contains:

``settings.json`` and ``settings.csv``
   The complete resolved settings used by the pipeline.

``manifest.json``
   A versioned, atomically written record of the module, timestamps, status,
   settings hash, declared seeds, available random-state metadata, spaCR and
   Git versions, recorded package versions, model/file records, warnings and
   an exception traceback when captured. NumPy state and Torch's initial seed
   are recorded only when those libraries are already loaded; file hashing is
   optional as described below.

``log.txt``
   The tail of the application log at completion.

``outputs/``
   Artifacts explicitly attached by pipeline code.

``environment/``
   ``requirements-lock.txt`` contains ``pip freeze`` output, or package
   name/version entries from installed-distribution metadata if pip cannot
   run. ``conda-explicit.txt`` is added only when a conda environment is
   detected and ``conda list --explicit`` succeeds. ``environment_lock`` names
   the files actually written and the environment digest. When the conda file
   is present, use ``conda create --name rerun --file conda-explicit.txt``
   followed by ``python -m pip install -r requirements-lock.txt``; otherwise
   install the requirements into a compatible Python environment.

   The lists are cached under ``~/.spacr/env_locks/<digest>`` and reused for
   the same digest. That digest includes the interpreter identity and recorded
   package versions; package metadata is cached within the process, so restart
   spaCR after changing installed packages to obtain a new snapshot. Failure
   to write a run's lockfiles is recorded under ``provenance_warnings`` and
   does not by itself stop the pipeline.

File provenance
---------------

Set ``hash_inputs=True`` to record input/output file hashes; hashing is off
by default and the manifest then reports ``input_hashing="skipped"``. Discovery
follows path-valued settings, including nested plate lists. Hashed file records
contain the full SHA-256, size, modification timestamp and referring setting
key. Directory walks skip linked entries, version-control folders, caches and
the run journal. Before/after inventories used to identify changed outputs
are limited to 200,000 files per root; truncation is reported in
``provenance_warnings``.

The aggregate ``input_tree_sha256`` and ``output_tree_sha256`` values hash the
recorded dictionaries, including their paths and metadata. Matching values
mean those records match; they do not prove complete file coverage when
hashing was skipped or provenance was incomplete. Check ``input_hashing``,
``provenance_warnings`` and the per-file records before comparing runs.

Crash and failure behavior
--------------------------

A ``running`` manifest is written before the pipeline starts. Normal context
exit attempts an atomic update with success, failure or cancellation status;
caught exceptions are re-raised after their traceback is captured. Forced
process termination or failure to write the final manifest can leave the
stored status as ``running``. Run History can display it as ``interrupted``
when its recorded owner is gone; this does not rewrite the stored manifest.
Provenance failures are logged, with recorded warnings retained under
``provenance_warnings`` when the manifest can be written.

Settings versions and changed defaults
--------------------------------------

Every settings file spaCR writes starts with ``spacr_settings_version``: the
run folder's ``settings.json`` and ``settings.csv``, the settings saved next to
a run, and the file Export settings writes. The number says which defaults the
settings were resolved under.

A file written before a release changed a default does not hold the changed
key, so it would run with the new default. When a settings file is read by
``spacr-run``, ``spacr repro``, the batch queue or Import settings, each key
whose default changed after the file's version, and that the file does not set,
gets the default it had then. A file without ``spacr_settings_version``, such
as a hand-written one, is read as the oldest version, and the log names every
old default it was given. A key the file sets always wins. To use today's
defaults, set those keys or add the current ``spacr_settings_version`` to the
file.

The changes are kept in one table, ``DEFAULT_CHANGES`` in
``spacr/settings.py``, keyed by the number of the item that changed the
default. A key is always above every earlier one, so an item that changes a
default after a higher-numbered item takes the next free number:

- 931: ``ops_compose_blend`` was ``'average'``; it is now ``'feather'``.
- 932: ``ops_registration_precision`` was ``'float64'`` and
  ``ops_registration_backend`` ``'cpu'``; they are now ``'float32'`` and
  ``'gpu'``.
- 933 (item 930's default switch): ``ops_align_model`` was
  ``'similarity'``; it is now ``'tile_affine'``.
- 934 (item 937): ``aggregation_defaults`` was ``'legacy'``; it is now
  ``'per_feature'``, so the screen pipeline also writes a well table in which
  every feature takes its own default.
- 935 (item 940's default switch): ``ops_placement_seed_export`` was
  ``False``; it is now ``True``.
- 936: ``ops_blas_threads`` was ``1`` and ``ops_consensus_space``
  ``'refit'``; they are now ``2`` and ``'hybrid'``.
- 937 (item 941): ``profile_optional_families`` and
  ``ops_ph_profile_optional_families`` were ``['texture_gabor',
  'colocalisation', 'colocalisation_extra']``, the slow families the
  ``'profiling'`` preset measured; they are now ``None``, so ``'profiling'``
  leaves Gabor, granularity and colocalisation out.
- 938 (item 945): ``seg_mask_vram_gb`` was ``0`` (the
  large-site mask step had no card-memory cap of its own); it is now ``6``.
- 939 (item 942): ``ops_decode_auto_spot_grid`` was ``[]`` and
  ``ops_decode_auto_unreachable`` ``'strictest'`` (item 939's auto mode
  tuned the calling thresholds only and fell back to the strictest setting);
  they are now ``[150.0, 200.0, 250.0, 315.0, 400.0]`` and ``'lowest_fdr'``.
- 940 (item 946): ``ops_decode_preset`` was ``'none'``,
  ``ops_decode_threshold_mode`` ``'manual'`` and ``ops_decode_auto_spot_grid``
  ``[150.0, 200.0, 250.0, 315.0, 400.0]``; they are now ``'rule_a_s2'``,
  ``'auto'`` and ``[]``, so a run decodes with rule (a) + S2 and per-well
  thresholds chosen from decoys.
- 941 (item 953): ``ops_cluster_published_controls`` was ``False`` (a
  published comparator's control rows were left out of its Fisher
  background); it is now ``True``, so the comparator is scored with its own
  control rows in the background, as the publication scored it.
- 942 (item 954): ``ops_bench_null_permutations`` was ``200``; it is now
  ``1000``. The first 200 permutations are the same.
- 943 (item 965): ``seg_cells_from_nucleus_seeds`` was ``False`` and
  ``seg_merge_small_nuclei_frac`` ``0.0``; they are now ``True`` and
  ``0.25``, so the large-site path (``ops_large_sites``) grows one cell
  from every nucleus after merging nucleus pieces smaller than a quarter of
  the site's median nucleus area into the nucleus they touch. Funk's
  phenotype path does not read either key.
- 944 (item 966): ``ops_read_mode`` was ``'log'``,
  ``ops_prefix_threshold_tuning`` ``'none'``, ``ops_prefix_decoy_k`` ``0``
  and ``ops_prefix_fdr_target_pct`` ``0.1``; they are now empty,
  ``'per_well_decoy'``, ``4`` and ``1.0``. The spacer-prefix decode reads an
  empty ``ops_read_mode`` as ``'auto'`` while it tunes, so each well chooses
  the log or raw read and its thresholds from decoy calls at a 1 % decoy FDR.
  The OPS barcode decode reads an empty ``ops_read_mode`` as ``'log'``, so
  Funk-style runs are unchanged.
- 947 (item 967): ``ops_prefix_minority_min_reads`` was ``0`` (off); it is
  now ``3``, so in the spacer-prefix decode a barcode with fewer than 3 reads
  in a cell is left out of the call when another barcode of the cell has more
  reads. Under ``ops_prefix_quality_method`` ``'spacr'`` no call changes; the
  cell table gains ``minority_ignored`` and ``minority_rescued``. The OPS
  barcode decode does not read the key.
- 948 (TASK X): ``ops_ph_tile_batch`` was ``8``, ``ops_sbs_tile_batch``
  ``16`` and ``spatial_tile_batch`` ``16``, the Cellpose tile batches the OPS
  phenotype, sequencing and Spatial Mask Generation paths always ran at; they
  are now ``0``, which uses the shared ``mask_eval_batch_size`` (one tile per
  field in the resident batch when that is 0). An old file's
  ``ops_ph_batch_size`` is renamed to ``ops_ph_tile_batch``, so it still sets
  only the phenotype path. 946 and 947 belong to other items.
- 949 (OME-Zarr defaults): new spatial Mask Generation field output and
  Measure field input and crop output use ``'ome-zarr'``. Older files retain ``mask_image_format='npy'``
  and ``crop_image_format='png'``. New OPS phenotype fields and crops use
  ``ops_ph_image_format='ome-zarr'`` and ``ops_crop_image_format='ome-zarr'``;
  older files retain ``'npz'`` and ``'tiff-tar'`` respectively. This does not
  change ``ops_storage``. New Annotate, Image UMAP and classification source
  settings select OME-Zarr; older files retain ``crop_source='auto'`` and
  ``image_source='load_images'`` when absent. An explicit older ``crop_source``
  alias supplies a missing ``image_source`` before that default is filled.
  Measure still needs retained merged filenames, headers and plane layout;
  unavailable or uncommitted native fields, time-series and ambiguous spatial
  identities use NPY. A committed native field with an incompatible shape,
  dtype or plane layout raises an error. Timelapse keeps the legacy NPY field
  path because the spatial HCS store has no time axis.
  Explicit source selections always win. Native classification datasets keep
  one ``crop_index.csv`` pointing to committed crops instead of exporting an
  image file per object; keep the source project with the dataset when moving it.
- 952 (item 1006): ``ops_flatfield`` was ``'none'``; it is now ``'exact'``, so
  an OPS phenotype run divides every pixel by the plate's flat-field maps
  before measuring and needs them (phases ``ph_flatfield`` and
  ``ph_flatfield_objects``, or a prebuilt ``ops_flatfield_maps`` folder).
  ``ops_flatfield_channel_fit`` was the earlier maps, ``'legacy'`` (the
  polynomial DNA map and pixel-median maps of the other channels); it is now
  the object median of every channel, nuclear for DNA and
  ``ops_flatfield_nuclear_stains``, cytoplasmic for the others. 949-951 belong
  to other items.

- 955 (item 1011): new Mask Generation and OPS runs use ``batch_size='auto_vram'``
  and ``mask_eval_batch_size='auto_vram'``. One shared plan measures GPU memory,
  including resident field arrays, resolves a tile batch up to 32, and splits
  fields evenly. CPU runs use at most 8 tiles and 50 fields per batch. Fields
  are shuffled with ``mask_batch_seed=42`` when ``randomize`` is true; stitched
  sequencing windows, Spatial Mask Generation and timelapse keep acquisition
  order. The earlier Mask shuffle was unseeded. The plan and run journal retain
  the seed, field order, batch sizes and resolved tile batch for resume and replay.
  A declared ``gpu_vram_budget_gb`` (or ``SPACR_GPU_VRAM_GB``) pins the budget
  across cards; without it, free GPU memory can change the resolved sizes.
  A 32-tile phenotype batch can need about 8 GB including resident fields.
  Only the cap, seed and budget controls require Show alpha features; the
  automatic behavior applies with alpha controls hidden. Files stamped before
  955 retain their historical field count and tile defaults: 0 for both keys
  since schema 945, and 50 fields before 945. Explicit values always win;
  pre-948 OPS files still retain their per-path tile batches of 8/16/16.
  Old OPS files that omit ``randomize`` keep acquisition order (False); Mask
  keeps its earlier True default, and an explicit choice always wins.
  Set ``batch_size=0`` or ``'whole'`` for the earlier batch estimate and
  ``mask_eval_batch_size=0`` for one tile per resident field.
- 957 (item 1014): ``ops_decode_fdr_calibration`` and
  ``ops_prefix_fdr_calibration`` were ``'none'``; new files use ``'never'``
  to measure the FDR scale from substitution-built control barcodes. Older
  files keep the entered fixed scale and their original decode tables.
  ``'none'`` keeps the earlier uncalibrated tables and reports no shuffles.
- 958 (item 1008): ``cytoskeleton_object_support`` is now ``True``.
  Measure no longer counts cytoskeleton skeleton pixels outside the object.
  Older Overview settings retain ``False`` and reproduce their whole-image
  fibre counts. New per-cell cytoskeleton measurements use the corrected
  object support and 24-pixel padded crops.

- 959 (item 1013): ``ops_read_neighbour_discount`` is now ``0.25``.
  Files stamped before 959 retain ``1.0`` (off), including files from
  schemas 957 and 958. The recipe-specific prefix bleed switch stays
  off by default until its separate acceptance is complete.
- 960 (OPS default table): ``run_ops`` now fills every OPS default itself, so
  a direct call of the Python function resolves the same values as the
  command line and the GUI (for example ``ops_decode_threshold_mode``
  ``'auto'``, ``randomize`` True). Files stamped before 960 keep
  ``ops_feature_screen_permutations`` 0 and ``ops_feature_screen_ridge`` 0.0;
  the other keys that differed already have rows (940, 944, 947, 955, 957).

- 961 (merge 4, one size filter): ``size_filter_inclusive`` is now ``True``.
  An object whose size equals the minimum or maximum is kept everywhere, as
  Measure and the Make Masks window already did. The legacy Make Masks
  post-Cellpose size filter (``filter=True``) and the plot filter dropped it.
  Files stamped before 961 retain ``False`` and reproduce their masks.

- 962 (merge 9b, one per-well centre-scale routine): ``ops_well_statistics``
  is now ``'two_pass'``. The TVN's per-well centre-scale of its PCA input and
  the embedding profiles' per-well mean and standard deviation share one
  routine (``spacr.ops_tvn.batch_mean_sd``): float64, the mean first and then
  the squared deviations from it, read in bounded chunks, and a feature
  with no spread scaled by 1. Files stamped before 962 retain ``'legacy'``
  (StandardScaler in the in-memory TVN; single-pass float32 sums with a
  variance floor of 1e-12 in the embedding profiles) and reproduce their
  earlier output. Numbers 960 and 961 belong to other merges.

- 964 (OPS decode audit, the pixel fallback): ``ops_pixel_read_gate`` is
  now ``True``. The pixel fallback assigns a nucleus only when its reads
  named no guide, or named the pixel guide alone; a read tie, a read vote
  split between two or more guides, or a lone read guide the pixels
  contradict leaves the nucleus uncalled. Files stamped before 964 retain
  ``False`` and reproduce their calls. The decoy FDR report of each well
  (``decode_fdr_<well>.json``) now counts the read calls and the
  pixel-fallback calls apart, each with its own FDR.

- 966 (item 1023, stricter genotype calls): ``ops_min_top_share`` is now
  ``0.9`` (was ``0.0``), ``ops_footprint`` ``3`` (was ``10``) and
  ``ops_read_neighbour_reach`` ``10`` (was empty, which follows
  ``ops_footprint``). A nucleus is called only when its top guide holds at
  least nine tenths of its weighted read votes, by its reads or by the pixel
  fallback; reads count within 3 pixels of the nucleus; the neighbour
  discount keeps its 10-pixel reach. Files stamped before 966 retain the old
  three values and reproduce their calls. ``decode_fdr_<well>.json`` now
  reports the split-read concordance of each well
  (``split_read_concordance``). Number 965 belongs to another item.

- 967 (item 1024, nucleus pairing, alpha): ``nucleus_fragment_merge`` and
  ``ops_ph_nucleus_fragment_merge`` (``'off'``) and ``cellless_nuclei`` and
  ``ops_ph_cellless_nuclei`` (``'drop'``) are new, with their thresholds.
  Both are off by default, so a run pairs nuclei with cells exactly as
  before; the row pins the off values for files stamped before 967, and
  the four fragment tests that are off unless set
  (``nucleus_fragment_min_contact_px`` 0, ``nucleus_fragment_max_dip``,
  ``nucleus_fragment_max_valley_dip``
  and ``nucleus_fragment_max_area_rel`` None, and their ``ops_ph_`` twins).


- 970 (item 1026, the seam owner centroid): ``ops_cross_field_owner_centroid``
  is now ``'linked'``. A cell imaged in overlapping fields gets one centroid,
  the mean of its whole copies in stitched coordinates, and is owned by the
  field whose centre is nearest that centroid; when that field holds no whole
  copy, the nearest field that does owns it, as before. Files stamped before
  970 retain ``'per_copy'`` (each copy's own centroid against its own field
  centre, so registration error between copies could pick a farther field)
  and reproduce their owners. Numbers 966 to 969 belong to other items.

- 1184 (item 1214, cells with several nuclei in Measure): ``extra_nuclei`` is
  ``'drop_exclude'``. Measure writes one nucleus row for a cell, that of the
  nucleus it overlaps most, and the count in ``n_nuclei`` of the cell table. The
  other nuclei are not part of the cytoplasm. Files stamped before 1184 keep
  ``'drop'``, one row for every nucleus.

- 1183 (item 1222): ``ops_ph_segment_overlap`` is True. The masks are those of
  the serial run. Files stamped before 1183 keep False.

- 1173 (item 1214): ``ops_ph_extra_nuclei`` is ``'drop_exclude'``: the pixels of
  the further nuclei of a cell are not part of its cytoplasm. Files stamped
  before 1173 keep ``'drop'``.

- 1172 (item 1214): ``ops_stitch_subpixel`` is True: the sequencing stitch
  measures the shift of each tile pair to a fraction of a pixel. Files stamped
  before 1172 keep False, whole pixels.

- 1174 (item 1214, lane 5, declared damaged raw tiles):
  ``ops_raw_exclusions_file`` names a CSV or JSON list
  of raw tiles known to be damaged; their fields are left out and not
  counted toward ``ops_max_failed_field_share``. Files stamped before 1174
  get ``''``, no list, the behaviour before.

- 1171 (item 1214, one default per decode setting; number to be confirmed
  at merge): ``ops_assign_by_cell_territory``,
  ``ops_decode_library_calibration``, ``ops_decode_quality_weighted`` and
  ``ops_decode_runner_up`` are True, ``ops_channel_registration`` is
  ``'spots_refine'`` and ``ops_single_read_quality`` 0.06, the values the
  default preset ``rule_a_s2`` applied; the preset reads them from the
  defaults. ``ops_decode_preset`` ``'none'`` keeps False, ``'spots'`` and
  0.03, as do files stamped before 1171.

- 1170 (item 1214, decodes without decoys; number to be confirmed at merge):
  ``ops_decoys_declared_off`` is False: a decode with
  ``ops_decoy_library_k`` 0 stops unless it is True. Files stamped before
  1170 get True and decode as they did, including files stamped before 996,
  which get k 0.

- 1169 (item 1214, one default for the pixel fallback; number to be
  confirmed at merge): ``ops_decode_pixel_fallback`` is True and
  ``ops_pixel_quality`` 0.1, the values the default preset ``rule_a_s2``
  applied (``ops_decode_preset`` ``'none'`` sets False and 0.2), and
  ``ops_decode_fdr_per_source`` is True: the auto thresholds
  leave the pixel-fallback calls out of a well where their own decoy FDR
  exceeds ``ops_decode_fdr_max``. Files stamped before 1169 keep False, 0.2
  and the pooled judgement; a file stamped before 985 that names the preset
  still takes the preset's values for the two keys when they hold the
  defaults of its day.

- 1296 (item 1296, granularity steps left out of the profiles):
  ``ops_profile_left_out_features`` is new and ``['*_granularity_1[1-6]']``:
  steps 11 to 16 of the granularity spectrum of every channel and compartment
  are not used for guide and gene tables, TVN profiles, clustering or the
  fusion with an embedding. ``profiling_feature_selection`` of Measure begins
  with ``'coarse_granularity'``, the same rule for its well profiles. The
  per-cell tables keep all 16 steps. In 1.36 million cells, 6 to 20 % of the
  variance of step 11 and 23 to 62 % of that of steps 12 to 14 lay between
  fields, steps 15 and 16 had no usable spread, and the values of one cell in
  two overlapping fields correlated at r 0.16 to 0.39. Files stamped before
  1296 get an empty list and the five earlier selection steps, and use every
  granularity step. A step is one pixel of the sieved image: with
  ``ops_ph_granularity_subsample`` or ``profile_granularity_subsample`` 0.25,
  step 3 removes structures of about 12 pixels of the field in radius, and
  step 11 of about 44. The patterns name step numbers and do not follow the
  subsampling or the magnification, so either may need another limit. The
  background subtracted before step 1 is an opening by a disc of 10 pixels of
  the sieved image, whatever the subsampling. A profile
  or model made earlier keeps the columns it was made with.
- 1295 (item 1295, the pixels of a shifted phenotype channel):
  ``ops_ph_shifted_pixels`` is new and ``'recorded'``. Features and crops of a
  shifted channel are made from the nearest recorded pixel, so the channel is
  at most half a pixel off along each axis against the others; this also holds
  for correlations between channels. ``frac_high90`` and ``frac_low10`` compare
  with the percentiles of the pixels that have an image. Files stamped before
  1295 get ``'resampled'``: a shift by a fraction of a pixel mixes neighbouring
  pixels, by a different amount in each field, which changes local binary
  patterns, granularity and other fine texture. Masks are made from the
  resampled image with both values, so they stay valid. Wells measured with
  both values are not pooled.
- 1289 (item 1289, the rim of a shifted phenotype channel):
  ``ops_ph_min_channel_coverage`` is new and ``1``. A cell, nucleus or
  cytoplasm with a pixel outside the image of a shifted channel has no value
  of that channel. Files stamped before 1289 keep ``None``, which measures the
  missing pixels as 0. ``spacr store empty-uncovered`` applies the rule to a
  finished project without measuring it again.
  Since 1.6.0.7 (item 1294) the radial distribution around a nucleus also
  needs the whole cell inside the image, and a local binary pattern the pixels
  within its radius beside the object. A project measured or corrected with
  1.6.0.6 gets this with another ``spacr store empty-uncovered``.
- 1271 (item 1271, barcode reads at the border of a field):
  ``ops_read_edge_margin`` is ``'valid_pixels'``: a read is called where every cycle and channel has pixels, less the reach of the
  spot filters (6 px), so each side of a field has its own border. Files
  stamped before 1271 keep ``'largest_shift'``, one border on all four sides,
  5 px plus the largest cycle or channel shift, and reproduce their calls.
  Calls at the border of a field change, and about 0.1 to 0.2 % of the calls
  further inside, because the reads of a field are normalised together.
  The spacer-prefix decode does not read the setting.

- 1168 (item 1214, subpixel cycle registration; number to be confirmed at
  merge): ``ops_cycle_subpixel`` is ``'per_plane'``: each base channel of
  each cycle is placed onto the reference cycle to a fraction of a pixel and
  moved by bilinear interpolation, and a channel with weak spots takes the
  shift of its summed cycle. Files stamped before 1168 keep ``'off'``:
  whole-pixel shifts, and a channel with weak spots keeps its background
  answer.
- 1176 (item 1212c, the shift of a rejected phenotype field):
  ``ops_ph_register_fallback`` is ``'local_median'``: a rejected field takes
  the median shift of the accepted fields within
  ``ops_ph_register_neighbours`` site numbers, corrected with the gradient of
  the per-well position model, and is left out of the phenotype without one.
  A band-pass estimate whose NCC reaches only ``ops_ph_register_weak_ncc``
  (0.25) is kept when it lies within 2 px of that shift: on one Funk well
  all 22 fields with NCC 0.28 to 0.50 were right, and unrelated fields reach
  0.206 on 1,278 pairs.
  The rotation and scale inside a field are measured from the accepted
  fields, and applied when those follow the model. Files stamped before 1176 keep ``'model'``, the
  per-well model of shift against position and its QC.

- 1175 (item 1212b, the edge estimator): ``ops_ph_register_estimators``
  is ``['bandpass', 'edge']``: a pair of a nuclear and a cytoplasmic
  phenotype file whose band-passed NCC fails is estimated on edge planes.
  Files stamped before 1175 keep ``['bandpass']``.

- 1273 (item 1273, one setting for each thing): the activation maps read
  ``ig_steps``, ``ig_baseline``, ``occlusion_window`` and
  ``occlusion_stride``. Before, the run used ``50``, ``'zero'``, ``8`` and
  ``4`` whatever the file held, so files stamped before 1273 keep those.
- 1181 (item 1219, rotation of a second phenotype acquisition):
  ``ops_ph_register_linear`` is ``'field'``: the rotation and scale of a
  second acquisition are measured inside its fields, from the shifts of the
  four field corners pooled over the well. Files stamped before 1181 keep
  ``'stage'``: they come from the change of the shift with field position, and
  are not applied when more than 5 % of the fields lie over 3 px from that
  model. A plate with one acquisition does not read the setting.
- 1253 (item 1253, cells rescued at field seams): no default changes.
  With ``ops_ph_profile_features`` naming ``neighbours`` or ``outside``, the
  ``*_neighbors_within_50``, ``*_nearest_neighbor_distance``,
  ``*_second_neighbor_distance``, ``*_percent_touching``,
  ``*_touching_neighbors``, ``*_outside_*`` and ``*_enclosed`` columns of a
  rescued cell are measured among all cells around it, including cells that
  only a neighbouring field holds. Runs before measured them among the
  rescued cells of the field only; the same settings do not replay that
  value. With ``ops_ph_register_files`` ``'none'`` a rescued cell is now
  measured with the whole-pixel shift of the second acquisition, as the
  other cells of the field are; before, its moved channels were read
  unshifted. ``schema_version`` 1253 in the ``ownership_stamp`` of
  ``ops_cross_field_<well>.parquet`` marks a well measured this way.
- 1254 (item 1252, corrected feature definitions): ``feature_definitions``
  (Measure and Overview) and ``ops_ph_feature_definitions`` (OPS) are 2. The
  entropy, mode intensity and homogeneity columns hold corrected values under
  the same names, and the cytoplasm has no outside ring columns. The skeleton
  columns are measured only when ``profile_features`` names ``cytoskeleton``.
  Files stamped before replay 1 and give the values they had. Rows measured
  with 2 carry ``feature_definitions``; rows of two definitions are not
  merged.
- 1267 (item 1267, decoys near the guide scaffold): decoys and never-barcode
  controls one substitution or less from the constant sequence around the
  spacer (``ops_guide_scaffolds``, ``ops_guide_upstream``), or with a run of
  more than ``ops_decoy_max_run`` equal letters, are not used, and the k of
  the false-call rate counts the decoys used (``ops_decoy_multiplicity``
  ``'built'``). The reported rate changes, and the calls where thresholds are
  chosen from decoys. Files stamped before replay ``[]``, an empty value, 0 and
  ``'asked'``: the same decoys, k and calls. Their report adds
  ``decoy_calls``, with the rate without the decoys the rule leaves out.
- 1273 (item 1273, one setting for each thing in OPS): no default changed.
  Settings that decided the same thing are one, and a file stamped before
  1273 is read with the precedence its run had. Each old name that is read is
  named in the log. ``ops_crop_size`` decides alone, where any
  ``crop_margin_px`` hid it. ``ops_ph_register_files`` took over
  ``ops_ph_secondary_registration``, ``_accept`` and ``_fallback``;
  ``ops_mitotic_source`` decides alone, where a set ``ops_mitotic_model`` won;
  ``ops_phases`` took over ``ops_consensus_enabled``,
  ``ops_cluster_search_enabled``, ``ops_maxproj_enabled``,
  ``ops_voyager3_enabled`` and ``ops_power_sim`` (``cluster_sweep`` includes the
  consensus, ``cluster_sweep_only`` does not); ``ops_pixel_footprint`` is no
  longer cut to ``ops_pixel_radius``; ``ops_sbs_cellpose_diameter`` took over
  ``cellpose_diameter``, ``ops_reference_dir`` ``ops_cluster_reference_dir``,
  ``ops_cluster_target_clusters`` ``ops_cluster_target``, ``ops_penetrance``
  ``ops_escapers``, ``ops_ph_shared_cell_split``
  ``ops_ph_shared_cell_split_cellprob``, ``ops_sbs_store_pixels``
  ``ops_sbs_keep_raw``, ``cpg_align_source`` ``cpg_painting_frame_shift`` and
  ``n_workers`` the six worker counts of the analysis phases. ``ops_storage``
  and ``ops_decode_qc_split`` had one value and are gone. What an old file
  asked for and the settings of today cannot say is kept in the record
  ``_meta_merged_ops`` until the setting beside it is changed.

- 1182 (item 1180): ``ops_flatfield_final_map`` ``'all_masks'`` fits the maps
  that correct the intensities on the masks of the whole plate. The plate is
  segmented once, with the maps of a sample of fields. ``flat_info.json``
  records both sets: ``built_from`` has the wells and fields of the final
  fit, the wells left out with their reason, and ``segmentation_map`` with
  the drawn fields, the seed and the md5 of the maps ``ph_segment`` used. The
  ``flatfield_map`` column of the cell tables names the maps the intensities
  were corrected with. The default ``'sample'`` is what files stamped before
  1182 do.

- 1179 (item 1179): a block of an object-based flat-field map that rests on
  too few objects takes the value of the nearest well-supported block
  (``ops_flatfield_min_objects`` and ``illumination_min_objects``, 600). The
  record of the map lists the blocks (``replaced_blocks``). A cell whose
  nucleus centre lies in one is kept, and ``flatfield_replaced`` is true in
  ``ops_phenotype_cells`` and in the ``cell`` table of the store, or in
  ``ops_maskpass`` with ``ops_flatfield`` ``'analytic'``. Files stamped
  before 1179 keep 0, every block as fitted. Maps read from a folder are not
  changed. A block with fewer objects in reach than the fit has coefficients
  (6) counts as unsupported, also where it holds none at all; a run that
  builds its own maps is refused only when the centre of the field lacks
  support or no block has enough.

- 1177 (item 1216): a run without ``ops_flatfield_maps`` builds its own
  flat-field maps (``ops_flatfield_build`` ``'auto'``) from every
  field of every well before it segments;
  ``ops_flatfield_map_grid`` and ``ops_flatfield_lookup`` are empty, which is
  ``'lookup'`` and ``'zoom_endpoints'`` for those maps. Files stamped before
  1177 keep ``'phases'`` (only ``ph_flatfield`` and
  ``ph_flatfield_objects`` build maps, when named) and ``'block_centre'``.

- 1166 (item 1212, the in-field warp): a phenotype file's transform in
  ``ops_phenotype_registration`` is applied with its linear part
  (``ops_ph_secondary_warp`` ``'affine'``, ``ops_ph_secondary_warp_order``
  1, bilinear) after the file's flat-field correction in its own frame.
  Files stamped before 1166 keep ``'translation'``: the translation only,
  rounded to whole pixels.

- 1165 (item 1212, registration of every phenotype file):
  ``ops_ph_register_files`` is ``'ncc'``: every file of a field is
  registered to the file holding ``ops_ph_register_target`` (DAPI), and the
  transforms are stored in ``ops_phenotype_registration``. Files stamped
  before 1165 keep ``'none'``: the files of one acquisition are stacked as
  acquired, and only a second acquisition is registered, by the rule of 1164.

- 1164 (item 1212, second-acquisition acceptance): ``ops_ph_secondary_accept``
  is ``'ncc'``: a field keeps its own second-acquisition shift when the
  normalised cross-correlation at that shift reaches
  ``ops_ph_secondary_min_ncc`` (0.8), and other fields take the shift of a
  per-well affine model. Files stamped before 1164 keep
  ``'running_median'``, the 12 px rule against the median of the earlier
  fields.

- 1163 (saved crops are the bounding box, 2026-12-10): an OPS crop
  (``ph_crops``, ``spacr crops``) is the cell's bounding box at its own size,
  ``crop_margin_px`` 0 and ``ops_crop_size`` None, with the cell mask stored
  beside it (``ops_crop_masks`` True). A fixed window is an opt-in
  (``ops_crop_size`` set and ``crop_margin_px`` empty), and every crop row
  records its ``geometry``. OPS files stamped before 1163 keep the 96-pixel
  window (``ops_crop_size`` 96, ``crop_margin_px`` None) and no mask;
  Measure files keep ``crop_margin_px`` 0.

- 1161 (item 1173, guide-level whitening tuning): ``ops_profile_guide_tvn_tuning``
  is ``'guide_replicates'``: ``ops_profile_guide_tvn_whiten_epsilon``
  ``'auto'`` is chosen on same-gene guide agreement, never on the CORUM and
  STRING pairs the profile metrics score. Files stamped before 1161 keep
  ``'known_pairs'`` (with a warning) and choose the epsilon they chose.

- 1160 (item 1189, consensus by default): ``ops_consensus_enabled`` is
  ``True``: a ``cluster_sweep`` also runs the guide-bootstrap consensus with
  k-tuned PHATE + Leiden draws (the single-run sweep scored 5 to 10 points
  lower co-clustering excess). Files stamped before 1160 keep ``False``, the
  single-run sweep, as they ran.

- 1159 (item 1182, consensus draws): ``ops_consensus_bootstraps`` is ``20``,
  a stability default with no accuracy claim (at 10, repeat runs moved
  benchmark scores by 1 to 2 points, up to 7). Files stamped before 1159 keep
  ``10``, as they ran.

- 1158 (item 1181, biased seam rescues): ``ops_profile_include_biased_rescues``
  is ``False``: rescued cells flagged ``rescue_biased`` (``rescue_clipped_fraction``
  above ``ops_rescue_bias_threshold``) are left out of the guide and gene
  profiles but kept in counts and genotype calls. Files stamped before 1158 keep
  ``True`` and profile every rescue, as they ran.

- 1157 (item 1166b, one TVN engine): ``ops_tvn_engine`` is ``'profiles'``:
  the OPS aggregate phase's TVN tables are built by
  ``spacr.ops_tvn.cells_to_profiles``, the engine of the profile phase, and
  equal its tables for the same cells and settings. Files stamped before 1157
  keep ``'legacy'``, the aggregate phase's own engine before, whose tables the
  one engine cannot reproduce; they replay byte for byte.

- 1156 (item 1166, the default gene-profile recipe): ``ops_profile_recipe`` is
  now ``'cell_tvn_nt'``: the cell-level PCA fitted on 100,000 pooled cells
  (``ops_profile_pca_sample`` ``'pooled_seed0'``), then TVN on the
  non-targeting cells of each well with no whitening epsilon, on spaCR's full
  feature set (interphase cells; a gene the 10 % trimmed mean of its cells,
  ``ops_profile_aggregation`` ``'cell_to_gene_trim'``). The
  OPS aggregate phase's TVN tables take the same epsilon. Files stamped before
  1156 keep ``'legacy_median'`` (an empty recipe they set is read as
  ``'legacy_median'`` too), ``'per_well'`` and ``'guide_then_gene'``, which give their profiles value
  for value.

- 1155 (item 1139h, the re-own writes the store; a format change, no default
  changes): ``spacr store reown-fields <run folder>`` (not ``--dry-run``)
  writes each well's store tables ``cell``, ``nucleus``, ``cytoplasm`` (and
  ``cell_wide``) again through the one store writer ``ph_tables`` uses, so
  every store reader sees the new owners and the rescued cells, and no longer
  the merged or excluded copies. Those tables, the ``merge`` links and the
  aggregate's ``ops_cells_<plate>`` carry the ownership provenance after their
  key columns: ``owner_status``, and for a rescued cell ``rescue_source_field``
  (INTEGER), ``rescue_source_label`` (uint32) and ``rescue_clipped_fraction``
  (float32). The per-copy ``ops_phenotype_cells_<well>.parquet`` is an
  internal input only, to be folded into item 1138's one-copy plan (1138d).
  A dry run writes nothing. The rescued cells' features go to the small
  ``ops_phenotype_rescued_<well>.parquet`` beside the per-copy table (which is
  no longer read whole or rewritten) and every reader of that table reads it
  after it; a non-dry re-own without the per-copy table or the mask pass
  raises before measuring anything.

- 1154 (item 1148, one key vocabulary in every store table; a format change,
  no default changes): ``object_key`` is the integer key of one object in
  every object table and in ``crop_index``; ``object_id`` is the integer OPS
  sequencing id wherever it occurs (``ops_object_id`` in the crop index
  before); the text crop key is ``crop_key`` (``object_id`` in the crop index
  and crop sets before); every table with ``fieldID`` also holds the INTEGER
  ``field``. A store written before reads under these names through the
  store read alias (nothing on disk is rewritten); the legacy
  ``ssCell_Crops`` view keeps its old shape. The store view
  ``cell_nucleus`` (``spacr.store.OBJECT_JOIN``) gives every cell with its
  nucleus and cytoplasm features in one row, joined 1:1 on ``plate``,
  ``field`` and ``object_key``: ``store.open(project).cell_nucleus()``.

- 1153 (item 1138, OPS masks inside the image field): the setting
  ``ops_ph_store_layout`` is retired. Every run keeps its phenotype masks as
  labels of the image field in ``fov.ome.zarr`` (``labels/nucleus``,
  ``labels/cell``, ``labels/nucleus_raw``, ``labels/cell_raw``), written by the
  Make Masks label writer. A file stamped before 1153 records the layout it
  asked for as the record-only ``_meta_ph_store_layout``; masks made in the
  ``'split'`` (``<well>/phenotype_masks``) or ``'plate'`` layout are still
  found and read where they are, field by field.

- 1152 (item 1152, the ring owner): ``ops_ring_owner`` is off, where it was
  on from 998. The sweep arm without ring ownership won on every error
  measure (figure D25); every other ring setting is unchanged (the margin
  stays 2 px). Files stamped 998 to 1151 keep the owner on and reproduce
  their calls.

- 1006 (item 1141b, the cluster-search whitening):
  ``ops_cluster_search_whiten_epsilon`` is ``'auto'``: the search tries
  whiten_epsilon 0, 0.3, 1, 3 and 10 with four component caps and keeps the
  least regularised setting whose known-partner AUROC on the development
  genes reaches the bootstrap interval of the best. The choice is written to
  ``chosen.json`` and ``whitening_grid.csv``. Files stamped before 1006 keep
  0.0.

- 1005 (item 1139, the seam rescue): ``ops_store_raw_masks`` is on, so a
  new run keeps ``nuclei_raw`` and ``cells_raw`` and a cell missed by its
  nearest field can be moved in and paired with the raw nucleus the pairing
  dropped there. Files stamped before 1005 keep the raw masks off.

- 1004 (items 1137 and 1137b, seam owner by the nucleus centre):
  ``ops_cross_field_owner_centroid`` is ``'nucleus_linked'``, the field whose
  centre is nearest the mean of the cell's uncut nucleus copies (all copies
  when every nucleus is cut) owns the cell. Distances equal to within
  1e-6 px go to the lowest field id, ``owner_fallback`` marks an owner that is
  a whole copy outside the nearest field, and ``owner_status`` gives every
  physical cell one status: ``'owned'``, or an edge exclusion whose copies are
  all cut, ``'cut_single'`` (one copy) or ``'cut_everywhere'`` (several),
  which no copy owns, as before. Files stamped before
  1004 read ``'linked'`` as ``'linked_970'`` and reproduce their owners.
  ``spacr store reown-fields <run folder> [--dry-run]`` rebuilds the
  ownership tables of a finished run from its stored copies.

- 971 (item 1031, the tile origin): ``ops_tile_origin`` is now ``'paste'``.
  The composite pastes each sequencing tile at a whole pixel, so the nuclei
  found on it, and the tile-affine transforms fitted to them, are in that
  rounded frame. The decode now moves nuclei into a tile, and reads back
  into the well, by that whole-pixel origin, and the tile-affine merge
  centres its tile groups on it. Files stamped before 971 retain
  ``'float'``, the stored fraction of a pixel (up to half a pixel off on
  each axis), and reproduce their calls. Numbers 966 to 970 belong to other
  items.

- 969 (item 1025, SBS cell segmentation, alpha): ``ops_sbs_cell_method``
  (``'off'``) is new, with ``ops_sbs_cell_model`` and
  ``ops_sbs_cell_threshold``. Off by default, so a run decodes exactly as
  before; the row pins the off value for files stamped before 969. Number 968
  belongs to another item. Item 1025 part 2 adds ``ops_read_assignment``
  (alpha, default ``'nucleus_reach'``, the rule before it, so it needs no
  row); ``'cell_mask'`` gives every read and fallback pixel to the SBS cell
  it lies in. Item 1052 adds the choice ``'nucleus_first'`` (alpha): every
  nucleus-reach call stands, and only an object the nucleus reach leaves
  uncalled takes the reads of its SBS cell, through a bleed gate whose
  curve (``ops_nucleus_first_bleed_curve``, ``ops_nucleus_first_max_bleed``,
  ``ops_nucleus_first_min_reads``) reads the distance to a neighbour that
  carries the guide. Item 1052b keeps the pixel calls of
  ``'nucleus_reach'`` byte for byte (the 1044b gate), and a cell with a
  pixel call takes no cell-mask call. The default is unchanged, so it needs
  no row.

- 972 (OPS storage for reruns, items N6 and N7): ``ops_store_raw_masks``
  (default ``False``) keeps the phenotype nucleus and cell masks before
  pairing as ``nuclei_raw`` and ``cells_raw`` labels, and each sequencing
  segmentation window in ``sbs_masks/<plate>.ome.zarr``, so pairing and
  object numbering can be redone without segmenting.
  ``ops_read_cache_floor`` (default ``100``) is the weakest spot the
  decode field cache keeps, until now a fixed 100. Files stamped before
  972 retain ``False`` and ``100`` and reproduce their outputs. Numbers
  966 to 971 belong to other merges.

- 976 (spanning-children merge off, maintainer decision 2026-11-25):
  ``ops_ph_spanning_merge`` (OPS) and ``spanning_merge`` (Measure, External
  Masks) now default to ``'best_parent'``, both through
  ``spacr.measure._assign_nuclei_to_cells``: a nucleus that lies in several
  cells goes to the cell it overlaps most and no cell is merged. The old
  ``'merge'`` (a nucleus with under 90 % in every cell merged those cells,
  even cells holding their own nuclei; at 90 % or more its pixels in the
  other cells were erased) is treated as a bug and kept only for replay. The
  time-lapse tables use the same kernel and now follow ``'best_parent'``
  too, with no setting of their own. Files stamped before 976 replay what
  they ran:

  - Measure and External Masks, every version below 976:
    ``spanning_merge = 'merge'``. Since 1.6.0.2 a file without a stamp takes
    ``'best_parent'``, and a run with ``'merge'`` prints the number of joined
    cells.
  - OPS, stamped below 959 or unstamped (the frozen A1 run, commit
    26bc722c15, schema 958): ``ops_ph_spanning_merge = 'best_parent'``,
    which reproduces that pairing exactly.
  - OPS, stamped 959 to 975: ``'merge'`` (OPS pairing merged from commit
    1612c53561, schema 959). A file stamped 959 before that commit landed
    (2026-11-22 to 2026-11-24) also gets ``'merge'``; set the key to
    replay it.

  Numbers 966 to 975 belong to other items.

- 978 (item 1039, phenotype segmentation at full resolution, maintainer
  decision 2026-11-25): ``ops_ph_downsample`` is now the cell factor and
  ``1`` (was ``2`` for nuclei and cells); the new
  ``ops_ph_nucleus_downsample`` is the nucleus factor, ``'same'`` by
  default (it follows ``ops_ph_downsample``), so nuclei are at ``1`` too.
  The nucleus and cell diameters stay empty, so nothing is resized. A set
  diameter is in full-resolution pixels at every factor. Files stamped
  before 978 get ``ops_ph_downsample`` ``2`` and
  ``ops_ph_nucleus_downsample`` ``'same'`` and reproduce their masks.
  Number 977 is reserved for another item.
- 979 (A3-BUG2, one outside region): no default changes. Measure's outside
  ring block (``<object>_channel_<i>_outside_<stat>``) now takes its ring
  from ``profile_outside_rule`` through
  ``spacr.measure._outside_ring_selections``, the function the ``outside``
  profiling family and the OPS phenotype path use, so the same rule gives
  the same outside pixels in Measure and OPS. Before, the block ignored the
  rule: under ``'background'`` Measure's nucleus ring kept the neighbouring
  nuclei and OPS's kept background only. A Measure file stamped before 979
  whose ``profile_outside_rule`` is ``'background'`` (set, or from the 965
  row) is read as ``'legacy'``, which replays the old split (block
  ``'object'``, family ``'background'``). ``ops_ph_profile_outside_rule``
  is unchanged, since OPS never ran the block, and refuses ``'legacy'``.
  Numbers 977 and 978 belong to other items.
- 980 (item 1036 taken back, maintainer decision 2026-11-25):
  ``ops_sbs_cellpose_diameter`` is ``None`` again by default, so the OPS
  sequencing nuclei are segmented at native scale and nothing is resized.
  On a whole well the diameter added 0.2 % objects, mostly bright specks,
  and 9, 11 and 13 pixels gave the same result. Files stamped 973 to 979
  get ``11.0`` and reproduce their objects; files stamped below 973 keep
  ``None``. The setting stays available.
- 981 (item 1044, pixel-fallback ownership): ``ops_pixel_ownership`` is
  ``'read_rule'``. A fallback pixel votes for the nucleus a read at that
  place would go to (``ops_footprint``, the tie and territory rule, the
  cell label under a cell mask; ``ops_pixel_radius`` only caps it), the
  read neighbour discount acts on the pixel tallies, and a pixel call is
  refused when its guide is the read guide of a neighbour within
  ``ops_read_neighbour_reach``, the pixel guide of a read-less neighbour
  with as many pixels, or not the guide the pixels within
  ``ops_pixel_radius`` call (so no pixel call the old rule would not
  make). ``'read_reach'`` keeps the assignment without that
  gate. Files stamped before 981 get ``'nearest_nucleus'``, the nearest
  nucleus within ``ops_pixel_radius``, and decode as before. Pixels are
  assigned at ``ops_pixel_footprint``, ``5`` px (item 1044b); reads keep
  ``ops_footprint``. Files stamped before 981 get ``ops_pixel_footprint``
  empty, so an older file that sets ``'read_rule'`` itself assigns its
  pixels at ``ops_footprint``.
- 982 (item 1045, owner copies inherit the SBS link):
  ``ops_owner_link_inherit`` is ``'inherit_nn'``. Once the cross-field
  ownership is decided, the owner copy of each physical cell (one
  component of ``ops_cross_field_<well>``) holds the SBS link one of its
  copies received, and its other copies hold none, in the merge and
  wherever the links are read. A physical cell with no link on any copy
  gives its owner copy, in the merge, the nearest SBS nucleus within
  3 px that no physical cell is linked to (shortest pairs first, each
  nucleus once). ``'inherit'`` does the first part only. Copies linked to
  two different SBS nuclei are listed in
  ``ops_owner_link_conflicts_<well>.parquet`` and left as the merge
  linked them. Files stamped before 982 get ``'off'`` and keep each link
  on the copy the merge gave it.
- 983 (item 1049, pixel-fallback quality): ``ops_pixel_quality`` is 0.2,
  the weakest pixel call, as its worst cycle's margin from 0 to 1, that
  votes in the pixel fallback. On plate A A1 it brings the decoy FDR to
  0.054 % for 0.18 points of single-gene yield. Files stamped before 983
  get 0.1 and keep their pixel calls.
- 984 (item 1024, fragment test defaults, alpha): the paper final
  evaluation sets ``nucleus_fragment_max_valley_dip`` (and its ``ops_ph_``
  twin) to 0.30; the gap (2 px), union solidity (0.94) and the off dip,
  contact and area tests were already the defaults. The feature stays off
  (``nucleus_fragment_merge`` ``'off'``), so no default output changes.
  Files stamped before 984 get None and keep their merges.
- 985 (item 1051, a value you set beats a preset): a value you set
  yourself always wins over ``ops_decode_preset`` (and the in situ
  ``t7`` preset), even when it equals the default; the preset fills only
  the keys you did not set. No default changes. Files stamped before 985
  carry ``_meta_explicit_keys`` = ``'default_equals_unset'`` and run as
  they did: a key at its default took the preset's value.
- 990 (item 1007, OME-Zarr 0.6 by default): ``ome_zarr_ngff_version`` is
  '0.6', so the OPS phenotype plate stores and merged field images are
  written as OME-Zarr 0.6, like every new spaCR store. The default changed
  during version 959 (2026-11-24), so files stamped 960 to 989 get '0.6'
  and files stamped 959 or lower get '0.5'. The pixels are the same; only
  the metadata differs. 989 was reserved for item 1061f, which took 998 in landing order.
- 996 (item 1098, decoys on by default): ``ops_decoy_library_k`` is 4, so a
  decode matches decoy barcodes and reports a false-call rate. Files stamped
  995 or lower get 0 and replay without decoys; they log a warning and
  record ``fdr_measurable`` false in ``decode_fdr_<well>.json``.

Public API
----------

Use :func:`spacr.run_journal.open_run` around a custom pipeline. Within the
context, :meth:`spacr.run_journal.Run.record_model` records a model path;
:meth:`spacr.run_journal.Run.record_input` and
:meth:`spacr.run_journal.Run.record_output` can add paths absent from settings
when ``hash_inputs=True``. Those two methods are no-ops when hashing is off.

.. code-block:: python

   from spacr.run_journal import open_run

   with open_run("my_assay", settings) as run:
       run.record_model("classifier", settings["model_path"])
       result = run_assay(settings)
       run.record_output(result)

``spacr-repro <run-folder>`` replays supported modules with the recorded
settings. The complete API is generated under :mod:`spacr.run_journal`.

Before replaying, use ``spacr-repro <run-folder> --dry`` to inspect the
recorded paths. Replay creates a new journal but reuses recorded output
destinations, so keep a copy of earlier results if needed. Successful
completion does not automatically verify that the new results match the
original run.

Resolved automatic parameters
-----------------------------

Settings schema 950 adds ``spacr_resolved_parameters`` without changing any
defaults. Spatial Mask Generation stores the exact normalization bounds of
each field and the diameter used for each field and object role. A saved
``None`` explicitly means native scale. The display summary may round a
diameter; replay uses the full saved value.

Load the completed run settings or its ``gen_mask_settings.csv`` or JSON
copy to reuse those values. The GUI retains the record through loading and
collecting settings. A selected field can reuse its original cohort bounds
without rerunning the percentile or diameter estimator. Source pixels,
channels, model weights and inference options must match. Missing fields,
changed settings and different padded input shapes are refused rather than
silently fitted again. To estimate again, load a fresh settings file without
the reserved record and select the existing automatic inputs.
Parallel checkpoints also verify these exact values before reusing completed
masks; missing or different records require a separate output folder.

Resolved PSF sampling and width, illumination and Noise2Void model paths,
and replication linkage distance are saved in their existing scalar settings.
Keep fitted model files available at the recorded paths. Each input folder
keeps its own resolved settings; one folder does not seed another with its
fitted model.
For a run over several folders, load the settings file beside the folder
to replay; the run snapshot holds the currently processed folder.

This replay contract covers the spatial shared Mask Generation helpers.
It does not establish byte identity for frozen OPS, time-lapse, native T/Z,
or calibrated partition workflows, or across model/runtime changes.

