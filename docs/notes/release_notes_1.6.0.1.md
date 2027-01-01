# spaCR 1.6.0.1 Release Notes

Released on 2026-12-21.

spaCR 1.6.0.1 is a patch release that fixes bugs discovered after the 1.6.0.0 release, among them tables that were read only in part, cells of the pooled screen module (OPS) that were linked to a barcode but not measured, and the installers and containers of 1.6.0.0. The measurement store and the settings files of 1.6.0.0 are unchanged. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.1/docs/notes/release_notes_1.6.0.1_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Compatibility notes

### `pipeline_style='v2'` is no longer accepted

The experimental Make Masks engine that wrote `.npy` stacks is now named `'streaming_experimental'`. A settings file with `pipeline_style='v2'` raises an error that names the new value.

### Crops of a resumed OPS run can be missing

In 1.6.0.0 a resumed OPS run could skip cutting the crops of a well while their `crop_index` rows were kept, so that Annotate and the Database Browser could not open them. The crops are made again from the stored labels and images with:

    spacr crops RUN --wells WELL --rebuild

### OPS runs made with 1.6.0.0 can lack a few cells

A rescued seam cell whose mask reached the field edge was linked to a barcode but had no row in the `cell`, `nucleus` and `cytoplasm` tables. In one well 2 of 1,191,016 cells were missing. `tools/check_rescued_measured.py` lists them on a copy of the run. Running the phases `ph_measure`, `merge` and `ph_tables` again adds them.

### External masks and the FEATURES button write `fov.ome.zarr`

Previously they wrote `stack/`, `masks/` and `merged/*.npy`. Set `mask_image_format='npy'` for the old folders.

## New features

### New option `spacr crops --rebuild`

`spacr crops PROJECT --rebuild` makes the crops of a finished plate again from its labels and images without running another phase.

### New setting `gpu_fields_in_flight`

With `ops_ph_segment_overlap` on, `ph_segment` now runs as many phenotype fields on the GPU at once as fit. `gpu_fields_in_flight='auto'` (default) measures the first field and fits the rest into the free memory. After an out-of-memory error it runs fewer fields and repeats the field. The masks do not change. Set it to 1 for one field at a time.

### New command `spacr store reorganize --dry-run`

It prints the plan that moves a project into the folder layout of the next release, and moves nothing.

### New tool `tools/check_rescued_measured.py`

It runs the measure, merge and table phases of one well on a copy of an OPS run and compares the two stores value by value. The original run is not changed.

## Improvements

- Measure, Annotate, Classify, UMAP and the Graph builder now run from end to end on OME-Zarr crops and the measurement store. Classify CV trains on the Annotate labels of OME-Zarr crops, and UMAP no longer needs `png_list`.
- Measure and Make Masks now save the illumination model as `illumination/illumination_model.zarr`. `.npz` models are still read.
- Make Masks workers that share a GPU now split the VRAM grant of the job (`SCHED_VRAM_GB`). Previously each worker took the full grant.
- Saved TorchScript models, such as MitoNet, now load on PyTorch versions without a public `torch.jit.load`.

## Bug fixes

### OPS

- Bug in `ph_measure` leaving out a rescued seam cell whose mask reached the edge of its new field. The store now refuses a run in which a linked cell has no measured row.
- Bug in `ph_crops` skipping a well on resume although its crop files, source record and `crop_index` rows did not agree.
- Bug in `ph_ownership` stopping with "owned by a field other than the nearest with no recorded reason" when the joined centre of a seam cell lay in a third field.

### Measure and Make Masks

- Bug in Measure with `timelapse_objects='nucleus'` writing `.npy` files into a project that uses `fov.ome.zarr`.
- Bug in the import of external masks writing `artifacts.db` inside `fov.ome.zarr`.

### Projects and stores

- Bug in `store._table_frame` returning only the first stored part of a table that was written well by well. Classify, UMAP, Annotate, the training crop list and the object counts saw one well only. OPS results are not affected.

### Packaging

- Bug in the desktop app where every Measure run failed, because the app was built without pyarrow. It now includes pyarrow, duckdb, zarr and numcodecs.
- Bug in the Debian package, which could not be built when the system Python was older than 3.11.
- Bug in the container smoke test and the startup benchmark reading `measurements.db`, which 1.6.0.0 no longer writes.

## Known issues

- `gpu_fields_in_flight` has been tested on simulated cards of 8 to 48 GB. On real runs with less than about 20 GB of free GPU memory, `'auto'` ran one field at a time.
- Translations and video tutorials are not updated for this release. New text appears in English.

## Installation

spaCR 1.6.0.1 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.1"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
