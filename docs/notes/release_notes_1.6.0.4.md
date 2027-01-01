# spaCR 1.6.0.4 Release Notes

Released on 2026-12-28.

spaCR 1.6.0.4 is a feature release that corrects the definition of several measured features and can measure them again in finished projects. Finished wells of the pooled screen module (OPS) can get new genotypes without being segmented or measured again. Image UMAP, Classify and Annotate now work on OPS projects. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.4/docs/notes/release_notes_1.6.0.4_full.md) hold the technical details, with a table of every joined and removed setting.

This release supports Python versions 3.11-3.15.

## Highlights

- Corrected definitions of entropy, mode, homogeneity and the skeleton features
- `spacr store recompute-features` measures named features of a finished project again
- `spacr ops revote-genotypes` gives finished OPS wells new genotypes
- Image UMAP, Classify, Annotate and class proportions read OPS projects
- New feature family for bright spots, `foci`

## Compatibility notes

### New definitions of several features

`feature_definitions` (Measure) and `ops_ph_feature_definitions` (OPS) are now 2 for new settings. Settings files saved by an earlier version keep 1. The definitions changed as follows:

- `*_entropy_intensity` and `*_mode_intensity` are now computed from 8 grey levels between the 1st and 99th percentile of the object. Previously every distinct pixel value was a level, so that on corrected images the entropy followed the size of the object.
- `*_homogeneity_distance_*` is now measured on the pixels of the object in four directions, at 32 grey levels. Previously it changed when an object was rotated.
- `*_skeleton_length` and `*_skeleton_branch_points` now mark bright ridges, and are measured only when the family is named. Previously they counted nearly every pixel of the object.
- `cytoplasm_*_outside_*` is no longer written. `cytoplasm_*_inside_*` holds a ring 5 pixels wide inside the cell border.

Rows with old and new definitions are not merged or put into one plate table. Projects measured with an earlier version are brought up to date with:

    spacr store recompute-features PROJECT --family changed

### Cells rescued at OPS field seams are measured among all cells around them

This changes the neighbour and `*_outside_*` columns of these cells under both definitions.

### OPS reads closer to the field edge are used

`ops_read_edge_margin` now defaults to `'valid_pixels'`: reads are used wherever every cycle and channel has pixels. Set it to `'largest_shift'` for the previous border.

### OPS decoy barcodes that resemble the guide scaffold are not used

The defaults of `ops_guide_scaffolds`, `ops_guide_upstream`, `ops_decoy_max_run` and `ops_decoy_multiplicity` changed. Before wells are added to a plate that was decoded with an earlier version, either the settings file of the plate is kept, or the finished wells get new genotypes with `spacr ops revote-genotypes`.

### `ph_crops` of earlier versions on wells without raw files

With an earlier version, the phase `ph_crops` can remove the stored channel shifts of an OPS well whose raw files were deleted, without an error. Use `spacr crops`, or this version.

### Joined and removed settings

Pairs of settings with one job are now one setting, for example `outlier_points_method`, `representative_crops_n`, `counterfactual_crops`, `ops_phases` and `ops_mitotic_source`. Settings that nothing read are removed, for example `max_failure_rate` and the Cellpose settings of Plaque. Older settings files are read as before. A script that names a joined setting gets an error with the name of the setting that replaces it.

## New features

### New command `spacr store recompute-features`

`spacr store recompute-features PROJECT --family NAME` measures named features of a finished project again from its stored images and masks. It first reproduces the stored values, then replaces only the named features. It can also add or remove columns. `--dry-run` prints an estimate and `--restore` puts the replaced values back.

### New command `spacr ops revote-genotypes`

`spacr ops revote-genotypes RUN` gives finished OPS wells new genotypes from their stored reads. With `--from-tiles` it decodes the sequencing images again. Without `--apply` it only reports the calls gained and lost and the false-call rate of the added calls.

### New feature family `foci`

`foci` gives the number, area share and contrast of bright spots per object. Its sizes are set in micrometres.

### OPS projects in Image UMAP, Classify, Annotate and class proportions

These modules now read the tables and crops of an OPS project.

### New setting `ops_call_rule`

`ops_call_rule='more_reads'` also accepts a guide that has more reads than any other in the cell but no clear majority. It is off by default.

### New setting `ops_failed_field_links`

With `ops_failed_field_links='drop'`, phenotype fields whose alignment failed link no cells to barcodes. The default is `'keep'`. The merge now writes the link rate and the genotype rate of every field.

### New options for the decode, the stitch and granularity

`ops_cycle_interpolation='cubic'`, `ops_never_error_model='shells_background'` and `ops_stitch_robust_solve` are off by default. `profile_granularity_prefilter='smooth'` makes granularity stable at small scales.

## Improvements

- `spacr store publish-fields` now adds the rescued cells and the channel shifts to the exported label images of a finished OPS project.
- The decode now reports what each sequencing cycle contributes and names a failed cycle.
- The channel registration now stops and keeps the stored shifts when it cannot read a file.
- Run records now mark the code version as changed only when program files were changed, and name these files.
- The flat-field record of an OPS run now names the fields of the maps and the fields of the camera offset separately.

## Performance improvements

- Performance improvement in the check of raw files in OPS and Make Masks, which now checks several files at a time and opens each file once.
- Runs under a memory limit now use more workers, because file cache counts as free memory.

## Bug fixes

### OPS

- Bug in the seam rescue where a cell could be rescued twice, so that its measured copy was cut.
- Bug in the seam rescue where a cell was moved into a part of the neighbouring field without an image, and measured as 0. It now stays with the field that imaged it.
- Bug in the channel registration replacing the stored shifts and reporting success when no file could be read.
- Bug in cropped plates where a site was placed but not decoded, without a message.
- Bug in OPS runs removing the report of phases they did not run.

### Projects and stores

- Bug in the project store losing rows when two processes wrote to one project at the same time.
- Bug in the project store reading a locked or damaged store as an empty one.
- Bug in the message about a damaged file where a long path was cut.

## Known issues

- Granularity at `profile_granularity_subsample=0.25` is unstable at small scales. Set `profile_granularity_prefilter='smooth'`.
- `puncta_count` counts bright regions. Use `foci` for spots.
- Hu moments of very small nuclei can be extreme.
- OPS phenotype fields with a failed alignment are still linked to barcodes by default. Set `ops_failed_field_links='drop'`.
- The calibrated OPS false discovery rate can be too low. In simulations `ops_never_error_model='shells_background'` was closer.
- `complex_cluster_bootstrap` gives P values that are too small and intervals that are too narrow when complexes share genes. Use `per_query_cluster_test` on split clusters.
- btrack leaves objects without a track out of the masks. The run prints how many.
- Object numbers above 65,535 in one field can repeat when Make Masks splits or merges objects.
- A crop set keeps its labels in one column, whatever annotation column is set. A second annotator overwrites the labels of the first.
- After an edit in the Database Browser the original table shows the measured value again. The edited value is in the table with the ending `_labeled`.
- Crops of a movie that are read from the images carry the same key at every time point.
- Make Masks stops with 'Merge refused' in a new project when images are sorted into channel folders (`1/`, `2/`) under names that are not `<plate>_<well>_<field>`. Rename the files. No image is deleted.
- Make Masks with `metadata_type='auto'` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- `spacr store recompute-features` and `spacr ops revote-genotypes` need free disk space for the old values until the run is finished.
- `spacr store reorganize --apply` is switched off. An old project keeps working in its old layout.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show an earlier version.

## Installation

spaCR 1.6.0.4 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.4"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
