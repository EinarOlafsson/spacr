# spaCR 1.6.0.0 Release Notes

Released on 2026-12-15.

spaCR 1.6.0.0 is a feature release that changes how a project is stored on disk, counts each cell of a pooled screen (OPS) once, and runs Measure in about one quarter of the time of 1.5.1.7. Projects and settings files from earlier versions are still read. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.0/docs/notes/release_notes_1.6.0.0_full.md) describe every change and list each changed default with its old and new value.

This release supports Python versions 3.11-3.15.

## Highlights

- Images and masks in one OME-Zarr store, measurements in Parquet tables with a DuckDB catalog
- Measure runs about four times as fast
- Each OPS cell belongs to one field and is counted once
- New command `spacr store` to convert, compare and export measurements
- Image-based profiling features in Measure and OPS
- Support for pandas 3

## Compatibility notes

### Radial distribution columns of earlier versions are wrong

In all versions up to 1.5.1.7, the columns `<object>_rad_dist_channel_<c>_bin_0` to `_bin_5` of nuclei, pathogens and organelles could hold the values of other objects. `radial_dist` is on by default in Measure. Projects that use these columns have to be measured again, and the analyses and classifiers built on them repeated. No other measurement is affected.

### New files in a project

- Images of every field, all channels and every mask are now in `fov.ome.zarr`. Original images are kept unchanged in `orig/`.
- Measurements are now in `measurements/`, one Parquet file per table and well, with the catalog `measurements/spacr.duckdb`.
- `measurements.db` and `merged/*.npy` are no longer written. Scripts that read them need changes. `spacr store export` writes the tables to SQLite, CSV or Parquet.

Old projects open as before. Converting one is optional; the old file is kept:

    spacr store migrate PROJECT
    spacr store verify PROJECT

Old image folders (`stack/`, `masks/`, `merged/*.npy`) are still read. They have no converter.

### OPS results change

Several OPS defaults are new. A run with the settings file of 1.5.1.7 keeps the old defaults and repeats the old result. Newly saved settings files use the new defaults.

### Custom cell classifiers have to be trained again

Models that were trained with the custom classifier before 1.6.0.0 raise an error when they are loaded.

### Crops keep the intensities of the source images

Previously Measure stretched every crop to its own brightest and darkest pixels. Crops now keep the intensities and the bit depth of the images. Set `crop_intensity='stretch'` for the previous behaviour.

### Plaque Assay uses the model `toxoplasma_plaque_v9`

Counts and sizes change. Set `plaque_model='toxoplasma_plaque_v6'` to repeat an earlier run.

### Python 3.11 is the oldest supported version

Support for older versions of Python has been dropped.

## New features

### New command `spacr store`

`spacr store` migrates, verifies, compares, compacts and exports stored measurements, and opens the catalog in the DuckDB shell.

### New command `spacr check-raw`

`spacr check-raw` finds damaged and incomplete image files. In an OPS run, a field with a damaged image file is now skipped and listed, and the run continues.

### Image-based profiling features

`profile_features` (Measure) and `ops_ph_profile_features` (OPS) add families of image-based profiling features.

### OPS gene profiles and clustering

Gene profiles are normalised to the non-targeting controls. Consensus clustering comes with a calibrated test for clusters.

### OPS flat-field maps without supplied maps

A run without supplied maps now builds its own flat-field maps from the measured nuclei and cytoplasm. With `ops_flatfield_final_map='all_masks'` (off by default), the plate is segmented only once for this.

### Job queue

The Batch Runner is now the Job queue, which accepts new jobs while it runs.

### Alpha features

The run dashboard, cell embeddings, the division analysis for time-lapse and many OPS options are marked alpha in the full notes. They can still change.

## Improvements

- Each OPS cell now belongs to the one field whose centre is nearest to it. Previously a cell in the overlap of two fields was counted in both.
- An OPS call made from pixels alone is now accepted only when the sequencing reads of that nucleus name no guide or the same guide.
- Stitched and aligned OPS images no longer have brightness steps at the tile edges, and the channels of each sequencing cycle are aligned to a fraction of a pixel.
- A new classifier now stores how its crops were prepared. Testing it on crops that were prepared differently is refused.
- Every parallel step now takes its number of processes or threads from a setting, and the memory guard respects the RAM limit of a job.
- spaCR now supports pandas 3 besides pandas 2.

## Performance improvements

- Performance improvement in Measure: one field takes 331 s instead of 1,332 s on one thread.
- Performance improvement in the segmentation of OPS phenotype images, which is about 1.4 times as fast on the GPU.
- Performance improvement in the OPS decode from the first bases of the spacer: about 14 s per site with four workers instead of 130 s.
- Reduced memory use of the OPS phenotype measurement and of writing the tables of large wells.

## Bug fixes

### Measure

- Bug in the radial distribution of nuclei, pathogens and organelles being assigned to the wrong object (see the compatibility notes).
- Bug in corrected intensities above 65,504 being stored as infinity. `spacr store repair-inf` repairs stores that hold such values.
- Bug in corrected intensities being clipped and rounded, and in the texture of small objects being empty.
- Bug in skewness, kurtosis and correlation of objects without any variation returning a value that depended on rounding. They are now empty.

### OPS

- Bug in the phenotype measurement where files and second acquisitions that are shifted or rotated against each other were not aligned first.
- Bug in the presets replacing a setting that was chosen by the user.

## Known issues

- `ops_cycle_subpixel` has no effect on OPS data in the Cell Painting Gallery cropped layout (`ops_layout='cpg_cropped'`, alpha). The cycles of these images are used as published.
- Time-lapse projects keep the older NPY field files.
- `spacr store migrate` converts measurements only, not images, and has no button in the app.
- Translations and video tutorials are not updated for this release. New text appears in English.

## Installation

spaCR 1.6.0.0 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.0"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
