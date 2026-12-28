## spaCR 1.6.0.4

Release 1.6.0.4 corrects the definition of several measured features, and can measure them again in finished projects. OPS runs use sequencing reads closer to the field edge by default, and finished OPS wells can get new genotypes without being segmented or measured again. Image UMAP, Classify, Annotate and class proportions work on OPS projects. Many settings that did the same thing were joined, and settings without an effect were removed.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.4/docs/notes/release_notes_1.6.0.4_full.md) have the technical details of what changed.

### Required actions

- **Projects measured with 1.6.0.3 or earlier**: New measurements use new feature definitions. Rows with old and new definitions are not merged or put into one plate table. Settings files saved by an earlier version keep the old definitions (`feature_definitions` 1, OPS: `ops_ph_feature_definitions` 1). For the new ones set it to 2, and bring older projects up to date with `spacr store recompute-features`.
- **OPS wells added to a plate decoded with an earlier version**: The defaults for the read border and for decoys have changed. Keep the settings file of the plate, or give the finished wells new genotypes with `spacr ops revote-genotypes`.
- **OPS wells whose raw files were deleted**: With earlier versions, do not run the phase `ph_crops` on them. It can remove the stored channel shifts without an error. Use `spacr crops`, or this version.
- **Scripts that set joined or removed settings**: Older settings files are read as before. A script that names a joined setting gets a message with the name of the setting that took over; a removed one is named with the reason.

### Changed behaviour

- These changes apply with `feature_definitions` 2, the default for new settings.
- **Entropy and mode**: They are computed from 8 grey levels between the 1st and 99th percentile of the object. On corrected images the old entropy followed the size of the object.
- **Homogeneity**: It is measured on the pixels of the object in four directions, at 32 grey levels.
- **Skeleton**: The columns are measured only when they are named, and mark bright ridges. The old ones counted nearly every pixel.
- **Cytoplasm**: The cytoplasm has no ring outside the cell any more. It has a ring 5 pixels wide inside the cell border (`*_inside_*`).
- **Cells at field seams (OPS)**: Rescued cells are measured among all cells around them.
- **Read border (OPS)**: `ops_read_edge_margin` is `valid_pixels`. Reads are used wherever every cycle and channel has pixels. `largest_shift` gives the old border.
- **Decoys (OPS)**: Decoy barcodes that resemble the guide scaffold are not used.
- **Settings**: Pairs of settings with one job are now one setting, for example `outlier_points_method`, `representative_crops_n`, `counterfactual_crops`, `ops_phases` and `ops_mitotic_source`. Settings that nothing read are gone, for example `max_failure_rate` and the Cellpose settings of Plaque.
- **Channel registration (OPS)**: A registration that cannot read a file stops and keeps the stored shifts.

### New

- `spacr store recompute-features <project> --family <names>` measures named features of a finished project again from its stored images and masks. It first reproduces the stored values, replaces only the named features, can add or remove columns, and can be undone with `--restore`.
- `spacr ops revote-genotypes <run>` gives finished OPS wells new genotypes. With `--from-tiles` it decodes the sequencing images again. A dry run shows the calls gained and lost and the false-call rate of the added calls.
- `ops_call_rule` `'more_reads'` is a second rule for calling guides, off by default: it also accepts a guide that has more reads than any other in the cell but no clear majority.
- Image UMAP, Classify, Annotate and class proportions read OPS projects.
- A new feature family, foci, gives the number, area share and contrast of bright spots per object. The sizes are in micrometres.
- With `ops_failed_field_links` `'drop'`, phenotype fields whose alignment failed link no cells to barcodes (off by default), and the merge writes link and genotype rates per field.
- The exported label images of finished OPS projects get their rescued cells and channel shifts with `spacr store publish-fields`.
- The decode reports what each sequencing cycle contributes and names a failed cycle.
- Options for the decode and the stitch, off by default: `ops_cycle_interpolation` `'cubic'`, `ops_never_error_model` `'shells_background'` and `ops_stitch_robust_solve`. `profile_granularity_prefilter` `'smooth'` makes granularity stable at small scales.

### Improved

- OPS runs and Make Masks check raw files several at a time and open each file once. This saves time on network drives.
- File cache counts as free memory, so a run under a memory limit uses more workers.
- The code version in run records is marked as changed only when program files were changed. The record names these files.
- The flat-field record of an OPS run names the fields of the maps and the fields of the camera offset separately.

### Fixed

- Fixed a problem where two processes that wrote to one project at the same time could lose rows.
- Fixed a problem where a locked or damaged store was read as an empty one.
- Fixed a problem where a cell at a field seam could be rescued twice, so that its measured copy was cut.
- Fixed a problem where a cell at a field seam was moved into a part of the neighbouring field without an image, and measured as 0. It now stays with the field that imaged it.
- Fixed a problem where a channel registration without readable files replaced the stored shifts and ended with success.
- Fixed a problem where a site of a cropped plate was placed but not decoded, without a message.
- Fixed a problem where OPS runs removed the report of phases they did not run.
- Fixed a problem where the message about a damaged file with a long path was cut.


### Known issues

- Granularity at `profile_granularity_subsample` 0.25 is unstable at small scales. Set `profile_granularity_prefilter` to `smooth`.
- `puncta_count` counts bright regions, not foci. Use the foci family.
- Hu moments of very small nuclei can be extreme.
- OPS phenotype fields with a failed alignment are still linked to barcodes by default. Set `ops_failed_field_links` to `drop`.
- The calibrated OPS false discovery rate can be too low. In simulations `ops_never_error_model` `shells_background` was closer.
- The test for complexes (`complex_cluster_bootstrap`) gives P values that are too small and intervals that are too narrow when complexes share genes. Use `per_query_cluster_test` on split clusters.
- btrack leaves objects without a track out of the masks. The run prints how many.
- Object numbers above 65,535 in one field can repeat when Make Masks splits or merges objects.
- A crop set keeps its labels in one column, whatever annotation column is set. A second annotator overwrites the labels of the first.
- After an edit in the Database Browser the original table shows the measured value again. The edited value is in the table with the ending `_labeled`.
- Crops of a movie that are read from the images carry the same key at every time point.
- In a new project, Make Masks stops with 'Merge refused' before the segmentation when images are sorted into channel folders (`1/`, `2/`) under names that are not `<plate>_<well>_<field>`. Rename the files. No image is deleted.

### Known limitations

- `spacr store recompute-features` and `revote-genotypes` need free disk space for the old values until the run is finished.
- `spacr store reorganize --apply` is switched off: it refuses and changes nothing. An old project keeps working in its old layout.
- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- Make Masks with `metadata_type` `auto` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show an earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.4"
```

Desktop installers are listed under **Assets** below.
