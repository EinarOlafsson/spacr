## spaCR 1.6.0.2

Release 1.6.0.2 gives every new project the six-folder layout and stops Make Masks and Measure from writing `.npy` files into it. It brings several fixes found in OPS to Make Masks, Measure and Image import: damaged fields are left out, illumination correction adds the dark level back, cells with several nuclei get one nucleus row, crops and stitching follow the OPS code. It also fixes OPS runs that were made one well at a time. Settings files saved by 1.6.0.1 need one edit before they run (see below).

This is a summary. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.2/docs/notes/release_notes_1.6.0.2_full.md) describe every change, the files and the tests.

### Check first

Each entry names who is affected, what differs and how to keep the old behaviour.

- **Saved settings files**: A file saved by 1.6.0.1 is refused until its stamp is updated.
  - Affected: a file with `spacr_settings_version` 1183 that is run with `spacr run`, imported in a module window, or used for an OPS run. The schema is now 1184.
  - Differs: the run stops with a message that names `extra_nuclei`, the one default that changed.
  - Old behaviour: set `ops_replay_old_settings` to True. The file then runs with the defaults it was saved with (`extra_nuclei` `'drop'`). To take the new default, set `spacr_settings_version` to 1184.
- **Project layout**: New projects use the six-folder layout.
  - Affected: every module (Make Masks, Measure, Classify, OPS and the rest) when the project folder holds no spaCR store yet. Scripts that read `fov.ome.zarr`, `results/` or `merged/` at the project root are affected.
  - Differs: the project holds `images/` (`fov.ome.zarr`, `sbs.ome.zarr`, `crops.ome.zarr`, `illumination.ome.zarr`), `measurements/` (`spacr.duckdb` and the tables), `settings/` (the settings of each run), `logs/` (the log of each run), `reports/` (figures and exports, in place of `results/`) and `cache/` (working files). `cache/` is removed after a successful run unless `keep_cache` is on. The measurement tables are sealed into `spacr.duckdb` when a run ends.
  - Existing projects keep their layout. A folder that holds `fov.ome.zarr`, `crop.ome.zarr`, `decode_cache.zarr`, `sbs/`, `sbs_masks/`, `flatfield/` or `results/` is read as before. A folder from before 1.6.0.0 that holds none of these (only `stack/`, `masks/`, `merged/` and `measurements.db`) counts as new and gets `images/`; its `merged/` and `results/` folders are still used where they exist.
  - Old behaviour: set `output_layout` to `v1` in the settings file, or set the environment variable `SPACR_OUTPUT_LAYOUT` to `v1`. The settings file wins over the variable. The settings window has no field for `output_layout`, and the settings check lists it as an unknown key. `spacr store reorganize <project>` prints the plan that moves an existing project to the new layout; it moves nothing without `--apply`.
- **No `.npy` output**: Make Masks and Measure write no `.npy` file into a six-folder project.
  - Affected: runs with `mask_image_format` `'npy'` or `'tiff'`, and Measure runs with `test_mode` on.
  - Differs: the fields and masks stay in `images/fov.ome.zarr`. `'npy'` and `'tiff'` run as `'ome-zarr'` and print one line; `'tiff'` also exports TIFF copies to `reports/merged_tiff/`. `test_mode` samples fields into `cache/measure_test/fov.ome.zarr`. A merge that the store cannot hold is refused instead of written as `.npy`.
  - Native time volumes (time and depth axes) are stored in `images/fov.ome.zarr` too, one field with time and depth axes. Folder watching keeps `.npy` files only in the private staging folders of time-lapse, z-stack and volume fields.
  - Old behaviour: use a project in the old layout (`output_layout` `v1`) with `mask_image_format` `'npy'`.
- **Illumination correction**: The correction adds the dark level back.
  - Affected: Measure, Make Masks preprocessing and crop windows for embedding profiles, with `illumination_correction` on and `illumination_dark` other than 0. With 0, the default, values change only by float32 rounding.
  - Differs: the correction was `(observed - dark) / flat`. It is now `(observed - dark) / flat + dark`, as in OPS, so the background keeps its level. Before, every corrected pixel was lowered by the dark level and the background was 0. Re-estimated models can differ in the last float32 digits.
  - Old behaviour: none. The earlier result was wrong when the dark level was not 0.
- **Cells with several nuclei**: Measure gives a cell one nucleus row.
  - Affected: Measure with `cell_mask_dim` and `nucleus_mask_dim` set, on cells that hold more than one nucleus.
  - Differs: `extra_nuclei` is `'drop_exclude'` by default (schema 1184). A cell keeps the nucleus it overlaps most; its other nuclei get no row in the nucleus morphology, intensity and summary tables. The cell table gets the column `n_nuclei` (nuclei per cell before any is dropped). Cytoplasm values do not change, because every nucleus stays out of the cytoplasm. Nucleus counts and nucleus-level means change on plates with binucleate cells.
  - Old behaviour: set `extra_nuclei` to `'drop'` (one row per nucleus, no new column). A settings file saved before 1.6.0.2 keeps `'drop'` when it is run with `ops_replay_old_settings`.
- **Fixed-size crops**: Measure cuts them on the OPS window.
  - Affected: PNG crops (`png_size`), `extract_crop` and window crops for embedding profiles.
  - Differs: when the centre of an object is a half pixel, the window can sit 1 pixel from where it was. On 266 reference crops, 4 moved. Bounding-box crops, region arrays and OPS crops do not change.
  - Old behaviour: none.
- **Image import stitching**: Image import stitches with the shared stitch code.
  - Affected: Image import of tiles that are placed by correlation (no stage positions), and the blend of every mosaic.
  - Differs: tile positions are solved from all measured tile pairs at once, so a tile can sit a pixel or two from where it was when the pairs disagree. Overlaps use the OPS distance feather in place of a plain average, so overlap pixel values change. Pixels covered by one tile do not change.
  - Old behaviour: none. No setting restores the plain average.
- **Damaged fields**: Damaged or unreadable fields are left out and the run continues.
  - Affected: Make Masks and Measure on image folders that hold damaged, partly downloaded or unreadable files.
  - Differs: Make Masks stopped before the run when the raw check found a damaged file, and Measure counted an unreadable field as a failure. Both now leave the whole field out and write the file and the reason to the run record (`left_out_fields` in `manifest.json`) and to the run report. The run finishes as a success. There is no limit on the share of fields left out; check the report.
  - Old behaviour: none.
- **Object numbering**: Objects are numbered in raster order.
  - Affected: Make Masks size and object filters, merges of touching objects, and z-stack labels.
  - Differs: ids 1 to N follow the first pixel of each object in raster order, not the old ids. Above 65,535 objects the mask is `uint32`; before, the ids wrapped. Organelle spot, network and ring masks stretch intensities with the OPS percentiles, so those masks change (test lipid droplets: 13 px, before 17 to 21 px).
  - Old behaviour: none.
- **Integer measurements**: Measurement tables store them as integers.
  - Affected: stores that hold `*_euler_number`, `*_enclosed`, `*_touching_neighbors` or `*_neighbors_within_*` columns.
  - Differs: a missing value is NULL in an integer column, as before it made the column float. `*_euler_number` starts as `int8`. Older stores read as before. `spacr store repair-types <store> --dry-run` lists the columns that would change; without `--dry-run` it rewrites them.
  - Old behaviour: leave older stores as they are.
- **SBS pixels**: OPS runs write them to the SBS image store.
  - Affected: OPS runs that decode sequencing cycles.
  - Differs: `ops_sbs_store_pixels` (default on) stores every SBS cycle and channel plane in the SBS image store, `images/sbs.ome.zarr` (`sbs/fov.ome.zarr` in the old layout). `ops_sbs_keep_raw` (default on) keeps the raw tiles. This needs more disk.
  - Old behaviour: set `ops_sbs_store_pixels` to False.
- **`mask_inference_precision`**: The default is unchanged.
  - Affected: runs that set `bf16` or `fp32`, and every user of `auto`.
  - Differs: the default is still `auto`: bfloat16 weights on a CUDA GPU, float32 on a CPU. The decision was kept after a comparison on three full fields: matched-object overlap 5th percentile 0.994 (nuclei) and 0.986 to 0.988 (cells), object counts within 0.2 %, bfloat16 7 to 35 % faster. The two formats do not give identical masks, and a resumed run refuses to mix them. The setting is now read in one place, so training, testing, Annotate, timelapse and model comparison follow it as Make Masks and OPS did.
  - Old behaviour: `auto` changes nothing.
- **OPS plate runs made one well at a time**: Results change.
  - Affected: OPS plates run one well, or a few wells, at a time.
  - Differs: the result now equals a run of every well at once for the cell-cycle classes and checks, the plate-named aggregate tables, the genotype confidence, the ownership table, crops that are resumed, and the false-call model of the decode QC. Details are in the list under Fixed.
  - Old behaviour: none. The earlier results kept only the last well in these files.

### Upgrading

Upgrade an existing Python environment with:

```bash
python -m pip install --upgrade "spacr==1.6.0.2"
```

Desktop installers are listed under **Assets** below.

- Projects, stores and settings values of 1.6.0.1 are read without change. Settings files need the stamp edit above.
- A project in the old layout stays in it. Moving it is optional: run `spacr store reorganize <project>` to see the plan, then add `--apply`. The move is recorded in `logs/reorganize/<UTC time>.json`, and a destination that exists already stops it before anything moves.

### New

- **Six-folder layout for every module**: `images/`, `measurements/`, `settings/`, `logs/`, `reports/` and `cache/`. Each run copies its settings and its log into `settings/` and `logs/`. The full log of a run is also written to `run.log` in the run folder.
- **`spacr store reorganize <project> --apply`**: Moves a project in the old layout into the six folders, in place. The default is a dry run.
- **`spacr store repair-types <store>`**: Brings integer measurements of an older store to the type that 1.6.0.2 writes.
- **`spacr convert sbs-to-zarr`**: Stores the SBS pixels of a processed OPS run in the SBS image store.
- **`gpu_fields_in_flight` in Make Masks**: Default `'auto'`. Make Masks runs resident Cellpose batches on the GPU with the OPS runner, as many at once as fit in free GPU memory. Masks do not change. With `mask_workers_per_gpu` above 1, on a CPU, and for timelapse and z or t stacks, one batch runs at a time. Set `gpu_fields_in_flight` to 1 for the earlier one-at-a-time run.
- **Command-line reference page** in the documentation, and API reference entries for the symbols added since 1.6.0.0.
- **Short PyPI page**: The package page is a short description with install, quick start and links. The full README stays on the repository page.

### Improved

- **Make Masks, Measure and Image import follow OPS**: raw-file checks, illumination correction, crop windows, nucleus pairing and stitching use the OPS code, so the same operation gives the same result in each module.
- **Measure** parses the object keys of each field once (52,000 against 35,000 rows per second in a test).
- **`analyze_recruitment`** reads only the columns it uses, and the measurement readers take a column selection.
- **Sealing a store** builds each table one part at a time and checks each part before the next. Peak memory on a synthetic store fell from 3.65 GB to 1.85 GB; the sealed content is the same.
- **Settings CSV files** are read by one reader. A setting declared as text keeps its text (`ome_zarr_ngff_version` 0.6 stays `'0.6'`), and `1e-7` reads as a float.
- **Align & Stitch (legacy engine)** takes strip shifts from the OPS phase correlation; offsets can differ from earlier ones by a fraction of a pixel.
- **Profiling** `mad_robustize` uses the factor 1.4826; z values change by about 1.5e-6 relative.
- **Per-figure plaque effect table** in `compare_reported` with log2 effects, wells and a bootstrap interval; crop-ring leader lines no longer cross.
- **Translations**: the runtime catalogs of the nine languages follow the English text of this release, with the exceptions listed under Known limitations.

### Fixed

- **OPS, plates run one well at a time**: cell-cycle classification covers every well of the plate; the plate-named aggregate tables pool every merged well of the plate; the genotype confidence is fitted on every scored well of the plate and refuses a scored well without call evidence; an ownership table made with other settings, or without measured copies, is made again; a phenotype field that is segmented again is measured again; resumed crops are cut again when the cells, ownership or links changed; the per-plate records (`ops_ph_tables`, `ops_ph_crops`, `ops_store`, `ops_report`, `ops_embedding`, `ops_stress`) keep every well; a plate-level phase keeps the provenance of a finished well.
- **OPS decode QC** (`ops_decode_qc` on): each well gets its own false-call model under `results/ops_decode_qc/false_call/<plate>/wells/<well>/`, and the plate model is written only when every well of the plate has a usable field cache. The fixed-name files of earlier runs are renamed `<name>.superseded-<UTC time>`. With `ops_decode_qc` off nothing changes.
- **OPS cropped layout** (`ops_layout` `cpg_cropped`): the logged painting shift is checked against the images; fields are placed at their true crop positions and every sequencing crop under a field is read. A site that fails the check is searched around the shift of its checked neighbours, and a cell with a copy in a checked field is owned there. Sites that still fail are placed at the neighbour median, flagged and not decoded.
- **Moved wells** keep their rescue provenance and field geometry in the six-folder layout.
- **Phase records** (`ops_aggregate_<plate>.json` and the other plate records) are written atomically.
- **Neighbour discount flags** are kept in `manifest.json` (`recorded_outputs`), not in the settings record, so a re-run does not look like a settings change.
- **`spacr crops --rebuild`** names chosen cells whose field has no stored image or mask and exits with status 1.
- **`tools/check_rescued_measured.py`** counts owner cells without a cell row also when they are absent from `merge`.
- **The store** widens any stored numeric column that a new well does not fit, for the whole table, instead of stopping the register; reading a sealed store leaves it sealed.
- **`cpg_cropped` objects check** no longer refuses objects that `prefix_decode` makes.
- **Per-plate files written once per well** (`site_summary.csv`, `cells_per_guide.csv`, `cells_per_gene.csv`) keep every well; `cells_per_guide.csv` and `cells_per_gene.csv` gain plate and well columns.

### Known issues

An external review reported these. Fixes are planned for the next release. Items marked "not checked" were not confirmed in the code for this release. Classic Measure and the OPS phenotype path share the measurement code of `spacr.measure`, so an item that names Measure also applies to OPS unless it says otherwise.

1. **Two processes on one project**: Do not let two spaCR processes write to the same project at the same time. In rare cases the measurements or barcodes of one well can be lost without an error in the run that wrote them, or a well can be written without guide assignments. Run them one after the other; a fix is planned for the next release.
2. **OPS projects in classic analysis steps**: On an OPS project, Classify with tabular machine learning, Image UMAP with its default settings, and the Retrain and "Like this" actions of Annotate do not work yet. They stop with an error, because they expect the tables of a classic project.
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

- Make Masks `gpu_fields_in_flight` is tested on simulated cards. A real run with more than one batch at once has not been made.
- The OPS gate `ops_max_failed_field_share` is not applied to Make Masks and Measure; any number of fields can be left out.
- Make Masks with `metadata_type` `auto` and a `custom_regex` stops at a damaged file instead of leaving its field out. It names the file; remove or replace it and run again.
- Translations of the API reference and the video tutorials are not complete for this release. New text appears in English where a translation is missing.
