## spaCR 1.6.0.2

Release 1.6.0.2 gives every new project the six-folder layout and keeps images and masks in OME-Zarr stores instead of `.npy` files. Make Masks, Measure and Image import use the OPS code for raw-file checks, illumination correction, crops, nucleus pairing and stitching. Many problems are fixed.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.2/docs/notes/release_notes_1.6.0.2_full.md) have the technical details of what changed.

### Required actions

- **Settings files saved by 1.6.0.1**: They are refused until the defaults are chosen. Set `ops_replay_old_settings` to True to keep the old ones, or `spacr_settings_version` to 1184 to take the new ones.
- **Scripts that read project files**: New projects have no `results/`, `merged/` or `fov.ome.zarr` at the project root. Read `reports/` and `images/fov.ome.zarr`, or set `output_layout` to `v1`.

### Changed behaviour

- **Project layout**: New projects have the folders `images/`, `measurements/`, `settings/`, `logs/`, `reports/` and `cache/`. Existing projects keep their layout. Set `output_layout` or the environment variable `SPACR_OUTPUT_LAYOUT` to `v1` for the old one.
- **Image format**: In the new layout `mask_image_format` `'npy'` and `'tiff'` run as `'ome-zarr'`. `'tiff'` also exports TIFF copies to `reports/merged_tiff/`.
- **Illumination correction**: The dark level is added back after the correction. This changes values only when `illumination_dark` is not 0.
- **Cells with several nuclei**: `extra_nuclei` is `'drop_exclude'` by default. Measure gives a cell one nucleus row, for the nucleus it overlaps most, and writes the count in `n_nuclei`. Set `'drop'` for one row per nucleus.
- **Fixed-size crops**: The window follows the OPS rule and can sit 1 pixel from where it was.
- **Image import**: Tile positions are solved from all tile pairs at once, and overlaps are blended by distance to the tile edge.
- **Damaged fields**: Make Masks and Measure leave a damaged field out, list it in the run report and continue.
- **Object numbering**: Make Masks numbers objects in raster order. Masks with more than 65,535 objects are `uint32`.
- **Organelle masks**: Spot, network and ring masks stretch intensities with the OPS percentiles, so they change.
- **Integer measurements**: Counts are stored as integers, with NULL for a missing value.
- **SBS pixels**: OPS runs also store the sequencing images in an OME-Zarr store, which needs more disk. Set `ops_sbs_store_pixels` to False to turn it off.

### New

- `spacr store reorganize <project>` shows how an old project moves to the new layout. Add `--apply` to move it.
- `spacr store repair-types <store>` converts the counts of an older store to integers.
- `spacr convert sbs-to-zarr` stores the sequencing images of a finished OPS run.
- `gpu_fields_in_flight` in Make Masks runs several batches on the GPU at once. The default is `'auto'`; the masks do not change.
- The documentation has a command-line reference page.
- `compare_reported` writes a table of the plaque effect per figure.

### Improved

- Measure, `analyze_recruitment` and store sealing are faster or use less memory.
- Settings files are read by one reader, which keeps text settings as text.
- Align & Stitch (legacy engine) takes strip shifts from the OPS phase correlation.
- The menus and help texts of the nine languages follow the English text.

### Fixed

#### OPS

- Fixed a problem where a plate run one well at a time kept only its last well in the plate tables, reports and checks.
- Fixed a problem where the genotype confidence of a plate was fitted on the wells of the last run only.
- Fixed a problem where cell-cycle classes depended on which wells were run together.
- Fixed a problem where the false-call model of the decode QC was overwritten by the next well.
- Fixed a problem where resumed crops were kept after their cells, ownership or links had changed.
- Fixed a problem where a phenotype field was not measured again after it was segmented again.
- Fixed a problem where an ownership table made with other settings was reused.
- Fixed a problem where fields of cropped sites were placed by a logged shift that did not match the images.
- Fixed a problem where a cell was taken from an unchecked field although a checked field held a copy.
- Fixed a problem where moved wells lost their rescue records.
- Fixed a problem where `spacr crops --rebuild` skipped cells without a stored image and reported success.
- Fixed a problem where the plate rows of the cell-cycle checks were lost with pandas 3.

#### Make Masks

- Fixed a problem where damaged raw files stopped the whole run.
- Fixed a problem where object numbers wrapped above 65,535 objects.

#### Measure

- Fixed a problem where illumination correction lowered every pixel by the dark level.
- Fixed a problem where the per-cell export stopped when a cell had several nuclei and `extra_nuclei` was `'keep_all'`.

#### Measurement store

- Fixed a problem where a new well with larger numbers than the stored ones stopped the write.
- Fixed a problem where reading a sealed store unsealed it.

#### Application

- Fixed a problem where closing the model picker while it was drawing gave an error.

### Known issues

- Two spaCR processes that write to the same project at the same time can lose the measurements or guide assignments of a well. Run them one after the other.
- On OPS projects, Classify with tabular machine learning, Image UMAP with its default settings, and Retrain and "Like this" in Annotate stop with an error.
- `entropy_intensity` and `mode_intensity` are not meaningful on corrected images.
- The skeleton columns (`skeleton_length`, `skeleton_branch_points`) count nearly the whole object as filament.
- Neighbour and `*_outside` columns of cells rescued at field seams do not see the other cells.
- `cytoplasm_*_outside_*` includes pixels of the nucleus.
- `homogeneity_distance_*` changes when an object is rotated.
- Granularity at `profile_granularity_subsample` 0.25 is unstable at small scales.
- Hu moments of very small nuclei can be extreme.
- `puncta_count` counts bright regions, not foci.
- OPS phenotype fields with a failed fine alignment may still be linked to barcodes.
- Exported OPS label images may lack the rescued cells.
- The calibrated OPS false discovery rate can be too low.
- Many file dialogs do not list `spacr.duckdb`. Choose "All files" or type the path.

### Known limitations

- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- Make Masks with `metadata_type` `auto` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show the earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.2"
```

Desktop installers are listed under **Assets** below.
