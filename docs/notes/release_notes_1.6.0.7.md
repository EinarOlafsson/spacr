## spaCR 1.6.0.7

Release 1.6.0.7 changes how the pooled screen module (OPS) measures a channel that was shifted to fit the others, and leaves the coarse granularity steps out of the profiles. A finished well no longer needs its raw images for later steps. Sequencing fields that could not be placed are listed in the report.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.7/docs/notes/release_notes_1.6.0.7_full.md) have the technical details of what changed.

### Required actions

- Wells with a shifted phenotype channel that were measured with an earlier version are not pooled with wells measured with this version. To pool them, run `ph_measure` and the later phases again on the older wells, or set `ops_ph_shifted_pixels` to `resampled` for the new ones. The existing masks can be used.
- An OPS project with a shifted channel that was measured or corrected with 1.6.0.6 keeps some values made with pixels that have no image. `spacr store empty-uncovered PROJECT --apply` empties them.
- An OPS run can end with an error where an earlier version ended without one: fields that were placed nowhere or gave no output now count toward `ops_max_failed_field_share` (default 0.01). The tables and the report are written before the error.

Settings files of earlier versions keep the earlier behaviour of the settings named here.

### New

- The setting `ops_ph_shifted_pixels` says which pixels the features and crops of a shifted channel are made from. The default `recorded` takes the nearest recorded pixel. `resampled` is the behaviour of earlier versions. (alpha)
- The setting `ops_profile_left_out_features` lists columns that no profile uses. The default leaves out granularity steps 11 to 16. The per-cell tables keep them. (alpha)
- The block `filaments` in `profile_features` and `ops_ph_profile_features` measures the length, density and branch points of lines in a cell with a ridge filter. It is off by default. (alpha)
- A sequencing field whose reference cycle cannot be used is placed on another cycle. The report names the field and the cycle. (alpha)
- `spacr store empty-uncovered` has the option `--workers`.

### Fixed

- Fixed a problem where a shift by a fraction of a pixel mixed neighbouring pixels of a phenotype channel. The mixing differed between fields and changed local binary patterns, granularity and other fine texture.
- Fixed a problem where the radial distribution around the nucleus and the local binary patterns of a shifted channel were made with pixels that have no image.
- Fixed a problem where a field that was missing in the output of an OPS run was named only in the log.
- Fixed a problem where a cell outlined together with another one in two overlapping fields could have more than one owner.
- Fixed a problem where `ph_ownership` stopped with the error "'x' must be finite" when `neighbours` or `outside` was measured and other cells covered a rescued cell completely. No stored value was wrong.
- Fixed a problem where a stopped flat-field sample of a plate with two acquisitions could not go on.
- Fixed a problem where opening, reading or closing a project store sometimes stopped with an error because another thread was still using the same connection.
- Fixed a problem where `ph_measure`, `ph_merged`, `ph_crops` and `ph_ownership` needed the raw image folder of a finished well.
- Fixed a problem where a well that was named in the run but had no images was left out without an error.
- Fixed a problem where the tabs of the OPS live preview gave other numbers than a run, or stopped with the test data.
- Fixed a problem where several file dialogs and readers took an old `measurements.db` although the project has a current store.
- Fixed a problem where saliency and Grad-CAM grids with `normalize=True` were empty for an even channel and lost the fractions of integer images.

### Improved

- The registration of the phenotype files reads several fields at once (`ops_ph_stage_threads`, default 4). A well with one unreadable file is not registered again by every later phase.
- Embeddings are written in parts. A stopped run goes on where it stopped, and its memory use no longer grows with the number of vectors.
- The Timelapse live preview offers the same models as the Mask live preview. A saved setting that names an older model is shown.
- `aggregate` and the TVN profiles refuse wells of which only some were measured on the recorded pixels of a shifted channel. The message names the wells.
