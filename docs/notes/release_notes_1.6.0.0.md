## spaCR 1.6.0.0

Release 1.6.0.0 changes how a project is stored on disk, counts each cell of an optical pooled screen (OPS) once, and runs Measure in about one quarter of the 1.5.1.7 run time. Projects and settings files from earlier versions are still read.

This is a summary. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.0/docs/notes/release_notes_1.6.0.0_full.md) describe every change and list each changed default with its old and new value.

### Check first

- **Radial columns must be measured again**: In all versions up to 1.5.1.7, the columns `<object>_rad_dist_channel_<c>_bin_0` to `_bin_5` of nuclei, pathogens and organelles could hold the values of other objects. `radial_dist` is on by default in Measure. Measure the project again with 1.6.0.0, then repeat the analyses and classifiers that used these columns. No other measurement is affected by this fault.
- **Custom cell classifiers must be retrained**: Models trained with the custom classifier before 1.6.0.0 are refused when they are loaded, with a message.
- **`measurements.db` is no longer written**: Scripts that read it, or the `merged/*.npy` files, need changes. `spacr store export` writes the tables to SQLite, CSV or Parquet.
- **OPS results change**: Several OPS defaults are new. For an exact repeat of a 1.5.1.7 run, use its settings file; it keeps the old defaults.
- Python 3.11 or newer is required.

### Upgrading

Upgrade an existing Python environment with:

```bash
python -m pip install --upgrade "spacr==1.6.0.0"
```

Desktop installers are listed under **Assets** below.

| What | Where in a new project |
|---|---|
| Images of every field, all channels, and every mask | `fov.ome.zarr` |
| Original images, unchanged | `orig/` |
| Measurement tables, one Parquet file per table and well | `measurements/` |
| Catalog of the tables | `measurements/spacr.duckdb` |

- **Old projects** open as before. Conversion is optional: `spacr store migrate <project>` copies an old `measurements.db` into the new store and keeps the old file, and `spacr store verify <project>` checks the result.
- **Old image folders** (`stack/`, `masks/`, `merged/*.npy`) are still read. There is no converter; the new layout needs a new Mask Generation run on the original images.
- **Old settings files** run with the defaults of the version that wrote them. Newly saved files use the new defaults.

### New

- **Job queue**: The Batch Runner is now the Job queue, which accepts new jobs while it runs.
- **`spacr store` command**: It migrates, verifies, compares, compacts and exports stored measurements, and opens the catalog in the DuckDB shell.
- **Raw image check**: `spacr check-raw` finds damaged and incomplete image files. In an OPS run, a field whose image file is damaged is skipped and listed, and the run continues.
- **Raw crops**: Measure keeps the intensities and bit depth of the source images in its crops. Earlier versions stretched every crop to its own brightest and darkest pixels. `crop_intensity='stretch'` restores that.
- **Classifier inputs are recorded**: A new model stores how its crops were prepared, and testing it on crops prepared differently is refused.
- **Image-based profiling measurements** in Measure and OPS (`profile_features`, `ops_ph_profile_features`).
- **OPS gene profiles and clustering**: Profiles are normalised to the non-targeting controls, and consensus clustering comes with a calibrated cluster test.
- **OPS illumination maps**: Without supplied maps, a run builds its own flat-field maps from the measured nuclei and cytoplasm. With `ops_flatfield_final_map` set to `'all_masks'` (off by default), the plate is segmented only once for this.
- **pandas 3** is supported, besides pandas 2.
- **Alpha features**: The run dashboard, cell embeddings, the division analysis for time-lapse and many OPS options are marked alpha in the full notes. They can still change.

### Improved

- **Speed**: One field in Measure takes 331 s instead of 1,332 s on one thread. OPS segments phenotype images about 1.4 times as fast on the GPU, and the decode that calls guides from the first bases of the spacer takes about 14 s per site with four workers, instead of 130 s.
- **Memory**: The OPS phenotype measurement no longer stalls the computer under memory pressure, and large wells no longer run out of memory when their tables are written.
- **Number of workers**: Every parallel step takes its number of processes or threads from a setting, and the memory guard respects the RAM limit of a job.
- **Each OPS cell is counted once**: Neighbouring fields overlap. A cell now belongs to the one field whose centre is nearest to it.
- **OPS guide calls**: A call made from pixels alone is accepted only when the sequencing reads of that nucleus name no guide or the same guide.
- **OPS images**: Stitched and aligned images no longer have brightness steps at the tile edges, and the channels of each sequencing cycle are aligned to a fraction of a pixel.
- **Plaque Assay** uses the new model `toxoplasma_plaque_v9`. Counts and sizes change; `plaque_model='toxoplasma_plaque_v6'` repeats an earlier run.

### Fixed

- Radial features of nuclei, pathogens and organelles are assigned to the right object (see Check first).
- Corrected intensities above 65,504 are no longer stored as infinity. `spacr store repair-inf` repairs stores that hold such values.
- Corrected intensities are no longer clipped or rounded, and small objects get a texture value instead of an empty one.
- Objects without any variation now get an empty value for skewness, kurtosis and correlation, because these are undefined. Before, the value depended on rounding.
- OPS phenotype files and second acquisitions that are shifted or rotated against each other are aligned before they are measured.
- A setting chosen by the user is no longer replaced by a preset.

### Known limitations

- `ops_cycle_subpixel` has no effect on OPS data in the Cell Painting Gallery cropped layout (`ops_layout='cpg_cropped'`, alpha). The cycles of these images are used as published.
- Time-lapse projects keep the older NPY field files.
- `spacr store migrate` converts measurements only, not images, and has no button in the app.
- Translations and video tutorials are not updated for this release. New text appears in English.
