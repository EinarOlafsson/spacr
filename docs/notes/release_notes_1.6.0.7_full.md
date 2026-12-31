## spaCR 1.6.0.7: full notes

These notes add the technical details to the [summary](release_notes_1.6.0.7.md). They list the changes since 1.6.0.6. The settings schema is 1296.

### Pixels of a shifted channel

A phenotype file that is registered to another one is moved by its shift. A shift that is not a whole number of pixels was applied with bilinear interpolation, a weighted mean of neighbouring pixels. The weights follow from the fraction of the shift, which differs between fields. In one field with 1,027 cells, a shift of 0.5 px moved the mean of the finest local binary patterns by up to 3.9 standard deviations of the cells. Mean, median and summed intensity moved by less than 0.03.

- `ops_ph_shifted_pixels` is `recorded` by default: each pixel is the nearest pixel of the recorded image. The channel lies at most half a pixel off along each axis. This also holds for correlations between channels.
- The masks are made from the resampled image with both values. Existing masks stay valid.
- `frac_high90` and `frac_low10` compare with the percentiles of the pixels that have an image.
- Rescued cells follow the rule of their well. New crops follow the setting. Stored crops and merged stacks do not change.
- A well with a shifted channel records the rule as `shifted_pixels` in `part_options.json`. Plates without a shifted channel keep their values and records.
- Settings files from before schema 1295 get `resampled`.

### Columns that read beside their object

With `ops_ph_min_channel_coverage` 1:

| Columns | Empty when |
|---|---|
| `nucleus_rad_dist_<channel>_bin_*` | the cell of the nucleus has a pixel without an image |
| `*_<channel>_lbp_r1_*` | a pixel within 1 px of the object has no image |
| `*_<channel>_lbp_r2_*` | a pixel within 2 px of the object has no image |

Gabor, granularity and foci read further than the object. Their values near the rim of a shifted channel are not emptied.

### Granularity in profiles

Granularity steps 11 to 16 vary more between fields than between cells. In a well with 1.36 million cells, 23 to 62 % of the variance of steps 12 to 14 lay between fields. `ops_profile_left_out_features` leaves them out of the aggregate tables, the TVN profiles, the clustering and the fusion with embeddings. In Measure, the step `coarse_granularity` of `profiling_feature_selection` does the same. A step is one pixel of the subsampled image, so another magnification or subsampling can need another list. Settings files from before schema 1296 keep all steps.

### Fields that are missing in the output

- For each phase, the fields in the raw data are compared with the fields in the output. A missing field is listed under `failed_fields` in `ops_report.json` with its reason.
- A sequencing field that the stitch cannot place in the reference cycle is registered to its placed neighbours in another cycle. `ops_geometry` then has the columns `anchor_cycle`, `nuclear_cycle`, `nuclear_dy` and `nuclear_dx`.
- When only the reference cycle has a nuclear stain, such a field is decoded for the nuclei that neighbouring fields image too.

### Finished wells without raw images

`ph_measure`, `ph_ownership`, `ph_merged` and `ph_crops` take images, masks, shifts and flat-field maps from the project when every field is stored there. A run of these phases with other registration settings no longer registers the files of a finished well again. `ph_segment` and the flat-field phases need the raw images.

A run that names a well without images ends with exit code 1. A run of the whole plate leaves such a well out and lists it in the report. `spacr crops` ends with 2 when a well given in `--wells` is skipped.

### Cells at field seams

- Copies of a cell group that are outlined as one object in two fields, and are linked to each other, own nothing. Before, one of them stayed owner beside the cells it covers. `spacr store reown-fields RUN --settings FILE --dry-run` counts the owners that change in a finished project.
- A rescued cell is measured with every option its well recorded. With other flat-field maps than those of the measurement, the rescue stops with an error.
- A field that is segmented again gets a new mask pass.
- Rescued cells of a field are placed one after the other and keep the pixels that are still free. A cell without a free pixel gets no row. `rescue_failed` is `not_measured`, and the cell stays with its owner in the other field. In 1.6.0.6, `ph_ownership` stopped at such a cell when `neighbours` or `outside` was measured.

### OPS live preview

Each tab calls the functions of the run. The graphs show the value under the pointer, and the stitched image is read again from the tiles when it is enlarged.

### Filaments

`filaments` writes `cell_<channel>_filament_length`, `cell_<channel>_filament_density` and `cell_<channel>_filament_branch_points`. It finds lines with a Sato filter at 1, 1.5 and 2 px. Faint and dense fibres are missed. All sizes are in pixels, so values of two magnifications are not comparable. It has not been compared with traced fibres.

### Decoy report

The report gives the number of guides that meet the rule that leaves decoys out (`guides_under_rule`).

### A busy store connection

A project store is one DuckDB file. Two threads of one process that opened, read or closed it at the same moment could get an error that the connection is in use. A read and a close now wait until the connection is free. In a test with many threads, the error came about once in 1,000 to 4,000 rounds before the change, and not in 8,595 rounds after it.
