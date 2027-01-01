# spaCR 1.6.0.7 Release Notes

Released on 2026-12-31.

spaCR 1.6.0.7 is a patch release that changes how the pooled screen module (OPS) measures a channel that was shifted to fit the others, and fixes bugs discovered after the 1.6.0.6 release. The later phases of a finished OPS well no longer need its raw images. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.7/docs/notes/release_notes_1.6.0.7_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Compatibility notes

### A shifted channel is measured on its recorded pixels

Previously a phenotype channel that was shifted by a fraction of a pixel was resampled before it was measured. Resampling mixes neighbouring pixels by an amount that differs between fields, which changed local binary patterns, granularity and other fine texture. Each pixel is now the nearest recorded pixel. Set `ops_ph_shifted_pixels='resampled'` for the previous behaviour. Settings files saved by an earlier version keep it.

Wells measured with the two rules are not pooled: `aggregate` and the TVN profiles refuse them and name the wells. To pool them, run `ph_measure` and the later phases again on the older wells. Existing masks stay valid. Projects without a shifted channel are not affected.

### Radial distribution and local binary patterns are empty at the rim of a shifted channel

`nucleus_rad_dist_*` and `*_lbp_*` columns of a shifted channel used pixels that have no image. They are now empty for these cells. In a project that was measured or corrected with 1.6.0.6, the values are emptied with:

    spacr store empty-uncovered PROJECT --apply

### Profiles leave out granularity steps 11 to 16

Granularity steps 11 to 16 vary more between fields than between cells. The aggregate tables, the TVN profiles and the clustering no longer use them. The per-cell tables keep them. Set `ops_profile_left_out_features` to an empty list to use all steps. Settings files saved by an earlier version use all steps.

### Missing fields count as failed fields

Fields that were placed nowhere, or that gave no output, now count toward `ops_max_failed_field_share` (default 0.01). An OPS run can therefore end with an error where an earlier version ended without one. The tables and the report are written before the error.

## New features

### New setting `ops_ph_shifted_pixels` (alpha)

`ops_ph_shifted_pixels` selects the pixels from which the features and crops of a shifted channel are made: `'recorded'` (default) or `'resampled'`.

### New setting `ops_profile_left_out_features` (alpha)

`ops_profile_left_out_features` lists columns that no profile uses. In Measure, the step `coarse_granularity` of `profiling_feature_selection` does the same.

### New feature family `filaments` (alpha)

The block `filaments` in `profile_features` and `ops_ph_profile_features` measures the length, the density and the branch points of lines in a cell with a ridge filter. It is off by default. Faint and dense fibres are missed, and all sizes are in pixels, so values of two magnifications are not comparable.

### Sequencing fields can be placed on another cycle (alpha)

A sequencing field whose reference cycle cannot be used is now registered to its neighbours in another cycle. The report names the field and the cycle.

## Improvements

### The later phases of a finished OPS well no longer need its raw images

`ph_measure`, `ph_ownership`, `ph_merged` and `ph_crops` take images, masks, shifts and flat-field maps from the project when every field is stored there. `ph_segment` and the flat-field phases still need the raw images.

### Other improvements

- Embeddings are now written in parts. A stopped run continues where it stopped, and its memory use no longer grows with the number of vectors.
- `failed_fields` in `ops_report.json` now lists every field that is missing in the output, with the reason.
- `spacr store empty-uncovered` now accepts `--workers`.
- The Timelapse live preview now offers the same models as the Mask live preview. A saved setting that names an older model is shown.

## Performance improvements

- Performance improvement in the registration of phenotype files, which now reads several fields at once (`ops_ph_stage_threads`, default 4).

## Bug fixes

### OPS

- Bug in `ph_ownership` raising `ValueError: 'x' must be finite` when `neighbours` or `outside` was measured and a rescued cell was covered completely by other rescued cells. No stored value was wrong.
- Bug in `ph_ownership` giving more than one owner to a cell that was outlined together with another cell in two overlapping fields.
- Bug in the flat-field phases where a stopped sample of a plate with two acquisitions could not be continued.
- Bug in the phenotype registration where a well with one unreadable file was registered again by every later phase.
- Bug in OPS runs leaving out a well that was named in the run but had no images, without an error.
- Bug in the OPS live preview showing other numbers than a run, and raising an error with the test data.

### Projects and stores

- Bug in the project store raising an error when one thread opened, read or closed it while another thread used the same connection.
- Bug in several file dialogs and readers using an old `measurements.db` although the project has a current store.

### Classify

- Bug in the saliency and Grad-CAM grids with `normalize=True` being empty for an even channel and losing the fractions of integer images.

## Known issues

- Gabor, granularity and foci read further than the object. Their values near the rim of a shifted channel are not emptied.
- The API reference is not fully translated, and the video tutorials show an earlier version.

## Installation

spaCR 1.6.0.7 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.7"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
