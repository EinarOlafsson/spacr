## spaCR 1.6.0.2: full notes

Release 1.6.0.2 follows 1.6.0.1. Every module writes new projects in the six-folder layout (`images/`, `measurements/`, `settings/`, `logs/`, `reports/`, `cache/`), and classic Make Masks and Measure write no `.npy` file into such a project. Make Masks, Measure and Image import take over several rules that OPS already used (item D1 and the 1628 and 1629 ports): damaged fields are left out, illumination correction adds the dark level back, a cell with several nuclei gets one nucleus row, fixed-size crops are cut by the OPS cutter, and tiles are stitched by the shared stitch core. Plate runs of OPS that are made one well at a time now give the result of a run of every well (items 1238 to 1242). The settings schema is 1184 (one default changed).

### Summary

- **Saved settings files**: A file saved by 1.6.0.1 (stamp 1183) is refused until `ops_replay_old_settings` is True or `spacr_settings_version` is 1184.
- **Project layout**: New projects use the six-folder layout in every module. `output_layout` `v1` or the environment variable `SPACR_OUTPUT_LAYOUT` `v1` keeps the old layout.
- **No `.npy` output**: Classic Make Masks and Measure keep fields and masks in `images/fov.ome.zarr` only (item 1236).
- **Illumination correction**: `(observed - dark) / flat + dark`. A dark level other than 0 no longer lowers the background.
- **`extra_nuclei`**: The default is `'drop_exclude'` (schema 1184); the cell table gets `n_nuclei`.
- **Crop windows**: Fixed-size windows round the centre as OPS does; a half-pixel centre can move the window by 1 px.
- **Image import**: Tile positions come from one least-squares solve and overlaps use the OPS distance feather.
- **Damaged fields**: Make Masks and Measure leave the field out, record the reason and finish.
- **Object numbering**: Raster order of the first pixel; `uint32` above 65,535 objects.
- **Integer measurements**: Stored as nullable integers; `spacr store repair-types` converts older stores.
- **`mask_inference_precision`**: Default `auto`, unchanged; one reader for every module.
- **OPS**: SBS pixels are stored; plate runs one well at a time keep every well; the decode QC model is per well and per plate.
- **Known limitations**: see the end.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.2"
```

- Stores, projects and setting values of 1.6.0.1 are read without change.
- A settings file saved by 1.6.0.1 carries `spacr_settings_version` 1183. `spacr run`, the settings import of a module window and `run_ops` refuse it with `OldSettingsStampError` (a `SettingsError` on the command line), naming `extra_nuclei`. Two ways forward:
  - `ops_replay_old_settings` True: keys that the file does not set take the default of its era (`extra_nuclei` `'drop'`).
  - `spacr_settings_version` 1184: the file takes the current defaults.
- A project that already holds a spaCR store keeps its layout (`Layout.of`): `fov.ome.zarr`, `crop.ome.zarr`, `decode_cache.zarr`, `sbs_masks/`, `flatfield/`, `sbs/` or `results/` mark `v1`; an `images/` folder that holds a six-folder store name marks `v2`. A folder that holds none of these is new and gets `v2`, including a folder made before 1.6.0.0 (`stack/`, `masks/`, `merged/*.npy`, `measurements.db`). `merged_dir` and `reports_dir` keep a `merged/` or `results/` folder where one exists.
- `spacr store reorganize <project>` is a dry run: it prints the plan, the MD5 of each file and every destination that exists already. `--apply` moves the project in place, refuses with nothing moved when a destination exists, rewrites the store path columns in one transaction, rewrites the paths in the JSON records and writes `logs/reorganize/<UTC time>.json` with every moved file (source, target, MD5). A finished project is left unchanged and nothing is recorded. The lock file beside a root OPS run file moves with that file.
- Existing OPS run folders keep their layout; only new runs use `v2`.

### Settings and defaults

Only one default changed since 1.6.0.1. The table of 1.6.0.0 (`docs/notes/release_1600_defaults_table.md`) ends at stamp 1002 and does not list it.

| Schema row | Setting | Old default | New default |
|---|---|---|---|
| 1184 (item 1214b) | `extra_nuclei` (Measure) | `'drop'`: every nucleus has its own row, no column added | `'drop_exclude'`: one nucleus row per cell, the nucleus of largest overlap; `n_nuclei` on the cell row |

- Settings files stamped before 1184 replay `'drop'` (`_default_of_version`, `_fold_older_defaults`). A file that sets `extra_nuclei` keeps its value.
- `extra_nuclei` accepts `'drop_exclude'`, `'merge'`, `'keep_all'` and `'drop'` in Measure. The Measure form shows the four values as a list. The OPS pairing default in `_NUCLEUS_PAIRING_DEFAULTS` stays `'drop'`.

New settings and one change of meaning that are not default changes of an existing setting:

| Setting | Default | What it does |
|---|---|---|
| `gpu_fields_in_flight` (Make Masks) | `'auto'` | Resident Cellpose batches that run on the GPU at once. The setting exists since 1.6.0.1 for OPS `ph_segment`; Make Masks reads it now. |
| `output_layout` | `v2` for a new project | Layout of a new project: `v1` or `v2`. Not a form field. `SPACR_OUTPUT_LAYOUT` sets the default of every module; the settings file wins. |
| `keep_cache` | off | Keep `cache/` after a successful run of a `v2` project. |
| `ops_sbs_store_pixels` | True | Store every SBS cycle and channel plane in the SBS image store. |
| `ops_sbs_keep_raw` | True | Keep the SBS tiles after their planes are stored and checked. |

The tooltips of `mask_inference_precision`, `mask_image_format`, `test_mode`, `test_nr`, `png_size`, `extra_nuclei`, `gpu_fields_in_flight` and `illumination_dark` were rewritten for this release.

### New

#### Six-folder layout in every module (items 812, 1234, 1236)

- `images/` holds every pixel array as OME-Zarr: `fov.ome.zarr` (channels and masks as NGFF labels), `sbs.ome.zarr`, `crops.ome.zarr`, `illumination.ome.zarr`. `measurements/` holds `spacr.duckdb` and the tables, per-well OPS folders under `measurements/wells/<well>` and run files under `measurements/run/`. `settings/` and `logs/` hold the settings and the log of each run. `reports/` holds figures and exports (`results/` in the old layout); OPS exports go to `reports/ops/`. `cache/` holds working files.
- Working files of a `v2` run live under `cache/` (`project_layout.cache_dir`): the decode cache, the tile index, the flat-field build, the decode spill, the volumetric TIFF staging folder and the per-worker tars of `generate_dataset`. `project_layout.finish` removes `cache/` after a successful run, or keeps it with `keep_cache` or after a failure. Lock files stay beside the files they guard.
- `project_layout.start(project, settings)` fixes the layout before the first write; a project that holds a layout keeps it. `core.preprocess_generate_masks` and `run_ops` call it. A `v2` project is marked by `images/zarr.json`, an empty OME-Zarr group whose `spacr.layout` attribute is `v2`.
- At the end of a `v2` run the measurement tables are sealed into native tables of `spacr.duckdb` (`spacr.store_seal`). Readers attach the catalog read-only for one read, so an open reader does not block a later write. `register`, `patch_values` and the maintenance functions unseal first. Reading a sealed store leaves it sealed. Sealing builds each table one part at a time: part one with `CREATE TABLE AS`, later parts with `INSERT BY NAME`, each part checked with `EXCEPT ALL` both ways before the next. A synthetic store of 6 wells, 300,000 rows and 60 float32 columns per well, 2 tables, peaked at 3.65 GB before and 1.85 GB after; the sealed content is the same (item 1238).
- Each run copies its settings (`settings/<run>.csv` and `.json`) and its log (`logs/<run>.log`) into every `v2` project it writes. `open_run` also streams the full log into `run.log` of the run folder. `log.txt` (the 200-line tail) is unchanged.

#### Classic Make Masks and Measure write no `.npy` (item 1236, trains 1620 and 1621)

- Before, in a `v2` project the mask folder `images/labels/masks/<class>_mask_stack` mapped to the store `images/labels/fov.ome.zarr`, so every mask stage wrote `.npy` working files and the batch records went to `images/labels/masks`. `mask_image_format` `'npy'` or `'tiff'` wrote `stack/`, `masks/` and `merged/*.npy`, and the merge went to `<project>/merged`. Measure `test_mode` wrote `test/merged/*.npy` at the project root. Several previews and readers looked only at `<project>/merged`.
- `image_store._mask_folder_project` and `classic_project` map the mask folders to the project store. `image_store._merged_format` returns `'ome-zarr'` in a `v2` project, and the requested format otherwise; the merge (`io._load_and_concatenate_arrays`), Make Masks (`core._fields_in_project_store`, one printed line when it overrides `'npy'` or `'tiff'`) and External Masks use it. A `v2` merge that the store cannot hold is refused by `io._refuse_npy_merge_in_v2`. Measure `test_mode` writes its sample with `write_merged_fields` to `cache/measure_test/fov.ome.zarr`.
- Readers go through `merged_dir` and `merged_source`: `image_store.export_merged` (TIFF export reads the store), `crop_store._source_field_path`, `validate._resolve_measure_src`, `foreign`, `channel_sorting`, `stream_dataset._store_of`, `annotation_audit`, `annotation_dataset`, `qc_field_browser`, the mask-dimension checks of `app_screen` and `calibration_preview`, and the Measure, motility, home and host-pathogen previews (shared readers `_list_fields`, `_read_field`, `_field_header`). `merged_tiff/` and `.spacr-measure-run.lock` leave the project root.
- Native time volumes (`z_stack` with `t_stack`, axis order TZYX): the frames of one field are stored as one field of `images/fov.ome.zarr` with time and depth axes (image `t, c, z, y, x`, labels `t, z, y, x`), and each frame is read back under its own name. The first version of this change refused such a run at the merge ("Merge refused"); no released version did.
- Folder watching keeps time-lapse, z-stack and native volume fields in private staging folders that still use `stack/`, `masks/` and `merged/*.npy`. These staging folders are now `v1` projects (`core._watch_analyse_field`); as six-folder projects every such field failed with "Make Masks wrote no merged stack for this field".
- Tests: `tests/test_native_tzyx_batch_f548.py`, `tests/test_watch_native_z_t1_f548.py`.
- Tests: `tests/test_v2_classic_mask_measure_writes_no_npy.py` (six tests, all failed on the earlier nightly): `'ome-zarr'`, `'npy'` and `'tiff'` leave no `.npy` and give tables equal to a `v1` run.

#### Stage 2 and 5 of the layout (item 1234, train 1614)

- OPS decode writes every SBS cycle and channel plane into `images/sbs.ome.zarr` (`sbs/fov.ome.zarr` in `v1`) through `_sbs_store_fields`. SBS pixels and SBS cell masks keep each other in the store whichever is written second. `spacr convert sbs-to-zarr` stores a processed run.
- `spacr store reorganize` moves an old-layout project: renames, MD5 before and after, store path columns rewritten in one patch transaction, JSON record paths and crop cut records rewritten with the writer format kept, flat maps moved and not rebuilt. A path into the project that no rule maps is listed under `unmapped`, raises a `RuntimeWarning` and is printed. Crop cut checks run before anything moves. A reorganized `v1` OPS run equals a native `v2` run (`test_a_reorganized_v1_run_equals_a_native_v2_run`).

#### Store types

- `store_columns.INTEGER_MEASUREMENTS` declares the integer columns of every compartment (`*_euler_number` int8; `*_enclosed`, `*_touching_neighbors`, `*_neighbors_within_*` uint8). With the dtype map applied, such a column is stored as a nullable integer, from integers or from whole floats with NaN (NaN becomes NULL); a fractional or infinite value keeps the float path. Before, the column was an integer key column when every cell had a value and a float column when one cell had none, so one well could turn a whole table float. The Euler number starts signed: `cell_euler_number` and `nucleus_euler_number` are `int8`, not `uint8`.
- `spacr store repair-types <store> [--dry-run] [--json]` (`store.repair_integer_types`) brings an older store to these types. Dry run lists `CHANGE`, `REFUSE` and `SAME` lines with row and null counts and leaves a sealed store sealed. Apply: a refused column (a value that is not whole, or infinite) changes nothing and exits 1; otherwise the tables are unsealed, each part is cast exactly under the register lock, key parts are rebuilt from the main part, and one `spacr_runs` row `repair-integer-types-<time>` records the changes, all in one transaction; sealed tables are sealed again, also after a failure.
- `store._stored_overflow` widens every stored numeric column that a new part does not fit (float16 and float32 ranges, rounding over 1 % of SD, integer ranges) in every registered part of the table, in the same transaction, and writes the widened columns to `spacr_runs.widened` (item 1201i). Before, only float16 was widened, and a stored integer column that a new well exceeded refused the whole register.

#### Other new commands and settings

- `spacr crops --rebuild` reports chosen cells whose field has no stored image or mask (`uncut_cells`, `uncut_fields` in the well report, only when nonzero) and exits 1 (item 1238).
- Documentation: the command-line reference page (`docs/source/command_line.rst`, item 1235) and the Help search index for the symbols added since 1.6.0.0.
- `README_PYPI.rst` (item 1233): 51 lines and about 1.7 KB with sections spaCR, Install, Quick start and Documentation and source. `setup.py` `long_description_for` returns it; it ships in the sdist. The converted GitHub README stays covered by its tests. The limits are 4096 bytes and 80 lines; every image, target and link is an absolute https URL. Facts checked for 1.6.0.2: Python 3.11 or newer (`requires-python` `>=3.11,<3.16`), the extras `zarr` and `omero`, the commands `spacr` and `spacr-run`. Tests: `tests/test_pypi_short_readme.py`, `tests/test_pypi_readme_layout_survives_the_renderer.py`, `tests/test_pypi_readme_images.py` (26 passed).

### Results that change in Make Masks, Measure and Image import

The maintainer rule of 2026-12-16 applies: where OPS and another module do the same operation, the OPS code is the one implementation, and the other module takes its result even when its output changes. Each entry below states the affected module, the change and the way back. OPS output does not change with these entries.

#### Illumination correction (D1, train 1628 port 3)

- Affected: Measure with `illumination_correction`, Make Masks preprocessing (including `illumination_for_later_masks`) and crop windows for embedding profiles (`embedding_profiles.write_crop_shard`).
- Before: `(observed - dark) * (1 / flat)`. The dark level was subtracted and not added back, so a non-zero `illumination_dark` lowered every corrected pixel by that level and set the background to 0. Only the nuclear channel of a `nuclear_median` model had the level added back.
- Now: `IlluminationField.correct_field` and `correct_window` call `ops_flatfield.correct_field`, `(observed - dark) / flat + dark`, for every channel. The same map gives the same float32 pixels in OPS and the classic modules. With `illumination_dark` 0 (the default) values change only by float32 rounding (division in place of multiplication by `1 / flat`).
- The estimate bins with the OPS block means (`ops_flatfield.field_blocks`, float32) and the `'smooth'` estimator reads its map at every pixel with `ops_flatfield.flat_to_field` (`'block_centre'`). A re-estimated model can differ in the last float32 digits. The polynomial trimmed fit, the mean-1 normalisation and the floor are unchanged. Vendor flat-field profiles (Harmony, shading references) take the same correction; a vendor spatial background is still subtracted and not added back. `validate_illumination` keeps `1 / flat` on relative profiles.
- A pixel far below the dark level (below `dark * (1 - flat)`) can still be negative; an unsigned dtype clips it to 0, counts it and reports it.
- Way back: none. The earlier result was wrong for a dark level other than 0. Tests: `tests/test_illumination_one_implementation_1628.py`.

#### Cells with several nuclei in Measure (item 1214b, G8)

- Affected: Measure when `cell_mask_dim` and `nucleus_mask_dim` are set.
- `_cell_nuclei` gives each cell its nucleus (largest overlap, ties to the lowest label) and its further nuclei. `ops_sample._pair_nuclei_with_cells` and `measure._apply_extra_nuclei` both call it; the OPS pairing gives the same masks as before.
- `'drop_exclude'` (new default): every nucleus stays in the nucleus mask, so no nucleus counts as cytoplasm (Measure never had that error). The further nuclei get no row in the nucleus morphology, intensity and summary tables. The cell table gets `n_nuclei` (int32, nuclei per cell before any is dropped; 0 for a cell without a nucleus), the OPS column.
- `'merge'`: the further nuclei take the label of the cell nucleus, so the union is measured as one nucleus; shape features describe the union. `n_nuclei` as above.
- `'keep_all'` and `'drop'` are unchanged; `'drop'` adds no column.
- Way back: `extra_nuclei` `'drop'`, or replay a settings file stamped before 1184.
- Tests: `tests/test_measure_g8_extra_nuclei_1214b.py` (failed before the change). Two tests changed on purpose: `test_ops_binucleate_cytoplasm_1214` (Measure accepts the OPS modes) and `test_keep_all_nuclei_1029` (default `drop_exclude`).

#### Fixed-size crop windows (item 1187f, train 1629 port 1)

- Affected: Measure PNG crops (`png_size`), region arrays, `extract_crop` and the plot preview, `CropGeometry` `box='window'` with `centre='centroid'` (used by `embedding_profiles` `crop_window`), and the window geometry of `crop_store.cut_objects` and `cut_array`.
- `spacr.crops.object_window` and `spacr.crops.cut_object_crop` hold the code that `ops_engine._ph_fixed_window` and `_ph_cut` had; those are thin calls now. `crop_store._window_centre` applies the same rounding to the other cutters: the centroid is taken in a frame that starts `max(height, width)` px before the box of the object and rounded half to even there.
- Effect: where the centroid is a half-pixel tie and the frame starts on an odd row or column, the window moves by 1 px. On the 266 reference crops of item 1076, 4 moved (`tests/data/crops_1076/crops_1076_ex.npz` was rebuilt). Bounding-box crops, region arrays and OPS crops are unchanged.
- Way back: none. Tests: `tests/test_measure_ops_crop_cutter_1187f.py`.

#### Image import stitching (item 936b, train 1629 port 3)

- Affected: `spacr.image_stitch` (Image import). Align & Stitch is unchanged; its default engine already used the stitch core, and its `core` engine stays opt-in.
- Placement: `_mosaic_by_correlation` solved displacements by a walk from the first tile. It now solves them with `stitch_core.solve_positions` (gauge `'lowest_site'`, the OPS solve), then moves each connected group of tiles (`align._components`) so its first tile sits at its grid position at the average step. A disagreement around a loop of tiles is spread over its edges. Positions are rounded to whole pixels, half to even. A tile that no believed pair reaches lands at its grid position, as before. The gauge `'anchor'` was tried and refused: it put consistent integer shifts on half pixels and rounding broke tile spacings by 1 px.
- Blend: `stitch_tiles` weighs each tile by `stitch_core.feather_weights` `mode='distance'` (distance to the tile edge plus one), the OPS composer feather, in place of an equal-weight average. The blend applies to every mosaic, also one placed from stage positions. `_score_overlap` uses `stitch_core._ncc` (same formula). `_sliding_ncc` stays, because phase correlation fails at a 6 % overlap.
- Pixels covered by one tile keep their values.
- Way back: none. Tests: `tests/test_image_stitch_on_stitch_core_936b.py`.

#### Damaged fields (item 1214 lane 5, train 1628 port 2)

- Affected: Make Masks and Measure.
- `ops_engine._guarded_field_read` moved to `spacr.raw_integrity.guarded_read` (the name stays in `ops_engine` as an alias). `raw_integrity.raw_exclusions` builds the preflight list with the same `check_raw_files(deep="outliers")` call that OPS uses. Kinds: partial marker, size outlier, unreadable, bad header, zero tail. All-zero files and saturated tiles are not dropped, as in OPS.
- Make Masks: `core.preprocess_generate_masks` no longer stops when the raw check finds a damaged file (`require_intact_raw` is not called). The ingest (`io._read_raw_planes`, both the store path and the classic loop) reads every raw file through `checked_raw_read` under `guarded_read` (one retry, then a record). A left-out, unreadable, bad-header or zero-tail file leaves its whole field out.
- Measure: a merged field that cannot be read is left out through `_read_field_or_leave_out`; a `ConfigurationError` still stops the run.
- Record: `Run.left_out_fields` (`phase`, `site`, `path`, `reason`; at most 5,000) goes to `manifest.json` as `left_out_fields`, to the QC summary line and to the run report. Left-out fields are not `RunLedger` failures, so a run that left fields out finishes as a success.
- Open: the OPS gate `ops_max_failed_field_share` (1 %) is not applied; any number of fields can be left out. Tests: `tests/test_damaged_tiles_left_out_1214.py`.

#### Make Masks on the OPS fields-in-flight runner (item 1226, train 1628 port 1)

- `gpu_fields_in_flight` is read by `fields_in_flight_setting` and run by `FieldsInFlight`, the code of OPS `ph_segment`. Each resident batch Cellpose call runs on a helper thread; filtering, saving and progress stay in batch order on the main thread. One batch runs at a time on a CPU, with `mask_workers_per_gpu` above 1, and for timelapse and z or t stacks. Masks do not change. Test: `tests/test_make_masks_fields_in_flight_1226.py`.

#### One implementation per operation, results that change (item D1, trains 1613 and 1615)

- Sequential relabel: owner `ops_large_sites.relabel_raster`. `utils._relabel_sequential` and `zstack.relabel_volume` call it. Objects are numbered in raster order of their first pixel (Make Masks filters and union-find merges, z-stack labels). The mask is `uint16` while N fits and `uint32` above 65,535 objects; the former mapping wrapped there.
- Percentile stretch: owner `ops_large_sites.normalize_site` (Cellpose `normalize99`, 1 to 99 %, not clipped, float32). Organelle spot (LoG, DoG), network ridge and ring segmentation call it, and `object._normalize_01` is deleted. Masks change: on the test fixtures lipid droplets are 13 px each instead of 17 to 21 px, and ridge masks differ by a few pixels.
- Settings CSV: owner `cli._load_settings_csv` with `cli._parse_csv_value`. A setting declared as text keeps its text (`ome_zarr_ngff_version` 0.6 stays `'0.6'`); the cells `None` and `NA` stay text, as `spacr run` read them (the GUI read them as `None`); scientific notation is a float everywhere. Run journals and the model zoo hold typed values.
- Profiling: `sp_stats._normalize_profiles` `mad_robustize` uses the factor 1.4826 (was 1.482602...); z values change by about 1.5e-6 relative. `robust_z_scores` and `mad` keep the full constant.
- Device cache release: `accelerator.empty_cache` checks the backend at each call; a CPU run no longer calls `torch.cuda.empty_cache()`.
- Align & Stitch (legacy engine): strip shifts come from `ops_register.phase_correlate` (whitened and plain, new option `whiten=False` for the plain one), refined with `overlap_shift` when `upsample` is above 1, with the NCC check kept. Offsets can differ from the earlier `skimage` answers by a fraction of a pixel.
- `plot.volcano_plot`: a table path with a suffix that names no table format (for example `.dat`) raises `spacr.tabular.TabularFormatError`; `.txt` is still sniffed.
- `spacr.checkpoint.file_hash` is the one file digest (a folder is hashed by relative path, a zero byte and the bytes, in sorted order). `spacr.ops_reference.file_md5`, `spacr.cpg_cropped.file_md5`, `spacr.ops_run_infra.file_md5` and `spacr.gene_classes.file_md5` are deprecated aliases: they warn (`DeprecationWarning`) and give the same digests.
- `image_store._store_spacr_attrs`: a store whose `zarr.json` has `"attributes": null` reads as having no spaCR attributes (`{}`) in place of raising `AttributeError`.
- The Control chart, Feature explorer, Outliers, PCA, Tabulate and Trellis screens log "could not list tables" through the `spacr.qt.screens.graph_builder` logger.
- Kept apart, with the reason in item D1: label stitching in space, time and z; binary against label hole filling; byte formatters; version readers. OPS registration (`_ph_pair_shift`, the `_st` fallback) and `_st_gray` are unchanged because the OPS choice would change OPS output.
- Tests: `tests/test_no_duplicate_functions.py`, `tests/test_no_caller_of_a_removed_name.py`, `tests/test_one_implementation_dedup_d1.py`, `tests/test_one_implementation_dedup_d1_decisions.py`, `tests/qt/test_one_implementation_dedup_d1_qt.py`.

#### `mask_inference_precision` (items 987 and 1612)

- Values: `auto`, `bf16`, `fp32`. `auto` is bfloat16 weights on a CUDA GPU and float32 on a CPU (a Mac that accepts bfloat16 and has 16 GB or more also takes float32). The default is unchanged, and the four mask settings digests are unchanged.
- One reader: `accelerator.cellpose_precision` validates the value and `accelerator.apply_precision` applies it. `cellpose_kwargs(settings)` takes the run settings. Make Masks, OPS, plaque, timelapse, training and testing, Annotate and the model comparison build `CellposeModel` from it; before, several of these ignored the setting. The Cellpose 3 and Omnipose libraries have no bfloat16 weights and are not routed.
- Decision (maintainer, 2026-12-24): the default stays `auto`. Identity test on three full 5500 x 5500 fields with `cpsam_v2`: matched-object IoU 5th percentile 0.994 (nuclei) and 0.986 to 0.988 (cells); object counts within 0.2 %; bfloat16 runs 7 to 35 % faster and holds about 0.5 GB less peak VRAM. The two formats do not give identical masks, and a resumed run refuses to mix them. The tooltip and the System requirements page state these numbers.
- Test: `tests/test_cellpose_one_precision_1612.py`.

### OPS

Items 1238 to 1242 and the items before them follow the review of plate runs that are made one well at a time. In each case the test runs one well at a time against all wells at once.

#### Item 1238: small OPS items

- `tools/check_rescued_measured.py` counts owner copies of the cross-field table that have no `cell` row, edge-cut copies excluded, with and without `merge` (`owners_unmeasured`, `owners_unmeasured_before`). A nonzero count is a problem.
- `spacr crops --rebuild` reports chosen cells whose field has no stored image or mask and exits 1 (see New).
- Sealing is built part by part (see New).
- Decode no longer writes `ops_read_neighbour_discount_applied` into the settings record. `run_journal._record_run_output` stores it in `manifest.json` under `recorded_outputs`, and `run_journal.recorded_output` reads it and falls back to the old settings key. The key stays in `RECORD_ONLY_SETTINGS`.
- The OPS v2 fixture run (through `ph_crops`, sealed) gives the same parquet, zarr and sealed tables before and after these four changes; only timings and temporary paths differ in the run reports.

#### Item 1239: plate fits and reports with one well at a time

- `ph_cell_cycle` (`ops_cell_cycle._plate_wells`): classifies its wells again together with every well of the plate already in `ops_cell_cycle`; the plate checks and the collapsed stages are those of the whole plate.
- `aggregate` (`ops_engine._ph_plate_wells_to_pool`): the plate-named guide, gene, cell and funnel tables pool every merged well of the plate that has a cell table. `ops_pool_wells` still writes `_wells-` tables. The report lists added wells under `wells_from_earlier_runs`.
- Genotype confidence (`ops_decode._confidence_wells`, `_with_confidence`): fitted on the wells of the run and every well of the plate scored before. A scored well without `calls_<well>.parquet` is refused. Calls below `ops_confidence_min` are kept in `results/ops_decode_qc/barcodes_below_confidence_<plate>.parquet` and put back before the next fit.
- Ownership (`ops_engine._ph_check_cross_field_table`, `_ph_unlisted_copies`): a table made with other `ops_cross_field_*` settings, or one that lacks measured copies, is made again before the merge, in place of being kept with a warning. `_ph_linked_unmeasured` also counts a linked, measured copy that the table does not list.
- `ph_segment`: a field that is segmented again loses its earlier per-field cell part (`phenotype_cells/site-<n>.parquet`) and is measured from the new masks. Before, the old rows were kept and joined by label to the new masks.
- `ph_crops`: `CROPS_DONE.json` records `selection_sha256` (site, label, reason and `object_id` of every chosen cell). A resume needs the same selection; an older record is compared by its `crop_index` rows. A well whose cells, ownership or links changed since the cut is cut again.
- Reports: revote refuses an `ops_report.json` it cannot read; the float guard pools the SD of two cell parts (`store._pooled_spread`); `object_key` is written for whole-number float or nullable site and label, and a warning names a table written without it; a report that cannot be read is kept as `<name>.unreadable-<UTC time>`; the digest check names fields measured without a registration digest.

#### Item 1240: checked copies and atomic phase records

- A cropped-layout site that fails the painting shift check is stored with `transform_source` `'cpg_cropped_well_median'` (`ops_engine._PH_UNCHECKED_PLACEMENT`). Ownership (`ph_ownership`, `reown-fields`) prefers a copy in a checked field under both owner rules: while a checked copy can own the cell, unchecked copies take no part in its centroid, and an unchecked field is never the nearest field. A cell whose only copies lie on unchecked fields is kept, owned by the best of them, with `placed_at_well_median` True in the ownership table and `owner_status` `'owned'`. The ownership report gains `unchecked_placement_fields`, `owners_moved_off_unchecked_placement` and `cells_owned_at_well_median`. A well without such sites gives the same tables, and its report holds the three keys with empty or zero values.
- The phase records `ops_aggregate_<plate>.json`, `ops_ph_cell_cycle_<plate>.json`, `decode_qc_<plate>.json`, `compare_calls_<plate>.json`, `ops_flatfield_<plate>.json` and `ops_flatfield_objects_<plate>.json` go through `_write_phase_json` and `checkpoint._atomic_json`: temporary file in the same folder, flush, fsync, `os.replace`, then fsync of the folder. The bytes are those of the plain writer.

#### Item 1241: refused sites searched around the neighbour shift

- `check_painting_shift` takes `prior`. A site that would be refused is searched within `SHIFT_ANCHOR_REACH_PX` (64 px) of the prior on band-passed (`ops_engine._ph_bandpass`, sigma 1 and 4 px) and clipped (1st to 99th percentile) planes (`anchored_shift_search`). It is used (check `'anchored'`) when the peak NCC reaches 0.2, the peak is 4 times the best NCC 24 px or more away, the peak is not on the search border, covers 5 % of the field and holds on 75 % of the readable 4 x 4 blocks. `cpg_full.Prepared.well_shifts` gives the prior: the median checked shift of up to 8 crops around the site, else the well median. Anchored sites do not lend their shift.
- A site still refused is placed at that prior (source `'neighbour_median'` or `'well_median'`); its reason names the anchored outcome. The placement report lists `painting_shift_anchored`, `painting_shift_refused_reason` and `painting_shift_refused_source` when they are not empty. `label_frame_<plate>_<well>.csv` gains `prior_dy`, `prior_dx` and `anchor_*` columns for anchored sites.
- Output changes only in wells with a site that the earlier check refused.

#### Item 1242: false-call model per well and for the whole plate

- With `ops_decode_qc` on, every well of the run gets its own model, fitted on its own fields, in `results/ops_decode_qc/false_call/<plate>/wells/<well>/` (`model_metrics.csv`, `model.json`, `shap_mean_abs.csv`, `permutation_importance.csv`, `false_call_cells.parquet`, `fitted_on.json`). The plate model goes to `.../<plate>/plate/` and is fitted on the field caches of every well the plate has, in well and site order, so a plate run one well at a time ends with the files of a run of all wells. The plate wells come from the sequencing tile index of `genotype_source` (cropped layouts: the cropped index); without tiles, from `ops_barcodes` and the run.
- While a well of the plate lacks a usable cache no plate model is written: the wells and reasons are printed, logged and reported (`false_call_model.plate_wells_missing`), and a plate folder from an earlier, other set of wells is moved to `plate.superseded-<UTC time>`. The fixed-name files of earlier versions in `results/ops_decode_qc/` are moved to `<name>.superseded-<UTC time>` at the next QC run.
- A well without a cache, with a cache written with `ops_decode_qc` off (no spot features), or with a cache that lacks sites that `ops_barcodes` has calls for, is refused by name before anything is written. `false_call_cells.parquet` starts with `plate`, `well` and `site`. The report adds `wells`, `plate`, `plate_wells`, `plate_wells_source`, `plate_wells_missing` and `superseded`.
- A QC-only run of a finished plate uses the existing route: phases `["decode_qc"]`, `ops_decode_qc` True, `ops_genotype_confidence` True and `ops_genotype_auto` False.
- Same fault, not changed: `confidence_reliability.csv`, `confidence_metrics.json`, `confidence_strata.csv` and `confidence_calls.parquet` have no plate in their names, so two plates of one run folder overwrite each other.
- Output with `ops_decode_qc` off is unchanged. Test: `tests/test_ops_false_call_per_well_1242.py` (all six fail on the earlier nightly).

#### Earlier items of this release

- Item 1228: one writer, `ops_engine._write_well_report`, merges every `ops_report.json` write under the report lock. A plate phase that reads a well report before the well finishes no longer replaces its provenance. `provenance_log.jsonl` in the well folder records each change of a role record.
- Item 1229: the logged painting shift of the cropped layout is checked against the images (`cpg_cropped.check_painting_shift`): normalised cross-correlation of at least 0.4 (`SHIFT_MIN_NCC`) on the own crop, else the measured shift, else a search over the 3 x 3 crops around the site. A site that no shift fits is refused, placed at the well median and not decoded. Every sequencing crop under a painting field is read (`crop_grid`, `window_pieces`, `load_sbs_window`), so a cell is called once and cells that no crop covers are counted (`cells_uncovered`, `cells_without_sequencing`). `cpg_full.place_stitch` places each site at its true crop-grid position and `_ph_rescue_nearest` refuses a rescue unless the whole moved mask lies inside the target field. `site_summary.csv`, `cells_per_guide.csv` and `cells_per_gene.csv` merge per well. The rescue provenance columns may be all null on a rewrite (`store.NULLABLE_COLUMNS`).
- Item 1230: `ops_run_infra.well_outputs` lists the `v2` run tables, so a moved well keeps its cross-field, placement and rescue tables; `ops_field_placements_<well>.parquet` records the field image shape.
- Item 1231: `ops_engine._write_plate_report` reads the per-plate record again under a lock and replaces only the entries of the wells of the run, in `ops_ph_tables`, `ops_ph_crops`, `ops_store`, `ops_report`, `ops_embedding` and `ops_stress` records and in the stress-test table.
- Item 1232: `_check_objects_weights` does not hold `sbs_nuclei` to a record on the cropped layout with `prefix_decode`, because `prefix_decode` makes them; it checks `ph_nuclei` and `ph_cells`, and writes `mask_provenance_waived` to the well report.
- Item 1606: the `v2` `phenotype_rescue` folder is created before the rescue table is written.
- Item 1121c: gene-level same-gene agreement and the silver wrong-gene rule for the prefix decode (`prefix_cell_recall`, `same_gene_agreement`, `silver_wrong_gene` and related functions in `ops_decode`).
- The OPS live view test checks that every live graph is a pyqtgraph plot with mouse zoom and click and that the live code imports no matplotlib (item 1227).

### Fixed

- Measure object keys are parsed once per field and object part (52,000 against 35,000 rows per second); the join-key order is pinned by a test (items 810 and 811).
- `analyze_recruitment` reads only the columns it uses (item 821).
- `compare_reported` writes a per-figure plaque effect table with log2 effects, wells and a bootstrap interval (item 846).
- Crop-ring leader lines never cross (item 918).
- A model zoo picker dialog drops its draw slices when it closes; live GUI rescaling drops a listener whose Qt widget is deleted; several tests wait for slow hosted runners (item 43).
- `store` unseal rebuilds a part column stored as Arrow null; a table written empty stays a table after sealing.

### Documentation and tests

- The tutorials describe only the current layout and defaults (item 1618). The settings flow page is regenerated for the new settings.
- The runtime catalogs of the nine shipped languages (sv, de, es, zh_CN, pt, hi, ko, is, fr) were brought up to date with the English text, about 800 sources per language (item 1237). The reviewed translations of the API blocks new in this cycle and of rewritten tooltips are pinned in nine languages.
- Test-suite work: pairs of tests that differed only in their inputs are parametrized, two tests are dropped, the Qt fixtures are shared, and three audit batches are recorded in the ledger. The PCA responsiveness test checks the fit thread, not a wall-clock budget. Hosted test counts are updated.
- Release checks: the minimum-dependency job runs in six file shards; the compatibility matrix runs `twine check --strict`; the macOS installer smoke test accepts the `mps` backend when the runner exposes Metal.

### Known issues

An external review reported these. Fixes are planned for the next release. Items marked "not checked" were not confirmed in the code for this release. Classic Measure and the OPS phenotype path share the measurement code of `spacr.measure`, so an item that names Measure also applies to OPS unless it says otherwise.

1. **Two processes on one project**: Do not let two spaCR processes write to the same project at the same time. In rare cases the measurements or barcodes of one well can be lost without an error in the run that wrote them, or a well can be written without guide assignments. Run them one after the other; a fix is planned for the next release. Cause: `store._register_locked` takes in the waiting parts of every process, so when one process fails to register, `store._rollback_pending` also deletes the unregistered parts of the other; and `ops_engine._ph_link_genotypes` returns no genotype, without an error, when the calls of the well are not in the store at that moment.
2. **OPS projects in classic analysis steps**: On an OPS project, Classify with tabular machine learning, Image UMAP with its default settings, and the Retrain and "Like this" actions of Annotate do not work yet. They stop with an error, because they expect the tables of a classic project. Checked on a sealed OPS store: it has no `pathogen` and no `png_list` table, and its `cell`, `nucleus` and `cytoplasm` tables have no `prcf` column. `io._read_and_merge_data` stops with "Table not found in database: pathogen", `io._read_and_join_tables` with a missing `prcf`, and `active_learning.round_features` needs `png_list`. The same readers serve other classic steps, such as recruitment.
3. **`entropy_intensity` and `mode_intensity`** (Measure and OPS): The kernel counts distinct pixel values. On corrected float images nearly every value is distinct, so `entropy_intensity` follows the object area and `mode_intensity` is often the minimum. Do not use these two columns on float or corrected images.
4. **Skeleton columns** (`skeleton_length`, `skeleton_branch_points`; the cytoskeleton family of Measure and OPS): The local threshold is the local mean minus a positive offset, so nearly the whole object can count as filament. Do not interpret these columns until the fix.
5. **OPS, cells rescued at field seams**: Neighbour columns and `*_outside` columns of a rescued cell are measured from the rescue label image, which holds rescued cells only, so they see no other cells. Not checked in detail. Do not compare these columns between rescued and other cells.
6. **`cytoplasm_*_outside_*`** (Measure and OPS): The ring of the cytoplasm keeps only pixels of label 0 in the cytoplasm mask, and the nucleus of the same cell is label 0 there, so it counts as background. Do not use these columns as a background-only measure.
7. **`homogeneity_distance_*`** (Measure and OPS): The matrix is built on the bounding box with the empty background included and with horizontal pixel pairs only, so values change when an object is rotated. Use for comparison of objects of one orientation only.
8. **Granularity at `profile_granularity_subsample` 0.25**: Values follow the CellProfiler method, and the small scales are unstable at this subsample. Not checked against CellProfiler. Use 1.0 for small scales.
9. **Hu moments of very small or fragmented rescued nuclei**: Values can be extreme. The code replaces degenerate cases by a fixed rule, but the range of the remainder was not checked. Filter such rows by area.
10. **`puncta_count`**: It counts 8-connected groups of pixels above the median plus 3 times 1.4826 times the MAD of the object. It is not a count of foci. Treat it as a count of bright regions.
11. **OPS, phenotype fields with failed fine alignment**: Not checked in the code. Such a field may still be linked and genotyped. Check the per-field alignment before use.
12. **OPS, published label images and second-round planes**: Not checked in the code. The label images may lack the rescued cells, and the second-round planes may lack the registration shift used for the measurements. Measure from the store, not from the exported labels.
13. **OPS, calibrated false discovery rate**: Not checked in the code. Wrong calls three or more bases away may be left out, so the rate can be somewhat low. Treat it as a lower bound.
14. **File dialogs**: Many dialogs do not list `spacr.duckdb` (the Database Browser dialog does). Choose "All files" or type the path.

### Known limitations

- `gpu_fields_in_flight` in Make Masks is tested on simulated cards. A real run with more than one batch at once has not been made. OPS `ph_segment` has the same limit as in 1.6.0.1.
- Make Masks and Measure leave out any number of damaged fields; the OPS gate `ops_max_failed_field_share` is not applied to them.
- Make Masks with `metadata_type` `auto` and a `custom_regex` converts the raw files first and stops at a damaged file instead of leaving its field out. The run ends as incomplete and names the file. Remove or replace the file and run again.
- `output_layout` has no field in the settings window, and the settings check lists it as an unknown key.
- No setting restores the earlier illumination correction, crop window rounding, stitching, object numbering or organelle masks.
- Translations of the API reference are not complete, and the video tutorials are not recorded again for this release. New text appears in English where a translation is missing.
