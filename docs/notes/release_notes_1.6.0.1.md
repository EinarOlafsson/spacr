## spaCR 1.6.0.1

Release 1.6.0.1 measures OPS seam cells that 1.6.0.0 linked to a barcode but left out of the measurement tables, runs several OPS phenotype fields on the GPU at once, makes the analysis chain from Measure to Classify, UMAP and the Graph builder work on OME-Zarr crops and the measurement store, fixes tables that were read as their first part and the crops of resumed OPS runs, and fixes the installers and containers of 1.6.0.0. The measurement store and the settings files of 1.6.0.0 are unchanged, except that `pipeline_style` 'v2' is refused.

This is a summary. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.1/docs/notes/release_notes_1.6.0.1_full.md) describe every change.

### Check first

- **`pipeline_style` 'v2' is refused**: The experimental Make Masks engine that wrote `.npy` stacks is renamed `'streaming_experimental'`. A settings file with `pipeline_style` 'v2' stops with a message that names the new value. The default engine writes `fov.ome.zarr` and the measurement store, as in 1.6.0.0.
- **OPS crops of a resumed run can be missing**: In 1.6.0.0 a resumed OPS run could skip cutting the crops of a well while its `crop_index` rows were kept, so Annotate and the Database Browser could not open them. `spacr crops <run> --wells <well> --rebuild` recreates the crops from the stored labels and images.
- **OPS runs made with 1.6.0.0 can lack a few cells**: A rescued seam cell whose mask reached the field edge was linked to a barcode but had no row in the `cell`, `nucleus` and `cytoplasm` tables. On a real well, 2 of 1,191,016 cells were missing. `tools/check_rescued_measured.py` checks an existing run on a copy and lists the cells that a new measurement adds.

### Upgrading

Upgrade an existing Python environment with:

```bash
python -m pip install --upgrade "spacr==1.6.0.1"
```

Desktop installers are listed under **Assets** below.

### New

- **`spacr crops <project> --rebuild`**: Recreates the crops of a finished plate from its labels and images without running another phase. It follows fields stored behind symbolic links.
- **`spacr store reorganize <project> --dry-run`**: Prints the plan that moves a project into the folder layout of 1.6.0.2 (`images/`, `measurements/`, `settings/`, `logs/`, `reports/`, `cache/`), with the MD5 of each file. It moves nothing; the move itself comes with 1.6.0.2.
- **Several phenotype fields on the GPU at once**: With `ops_ph_segment_overlap` on, `ph_segment` runs as many phenotype fields on the GPU at once as fit. The new setting `gpu_fields_in_flight` is 'auto' by default: it measures the first field and fits the rest in the free memory or the VRAM cap of the run, keeping 10 % and at least 1 GiB free. After an out-of-memory error it runs fewer fields and retries the field. The masks do not change.
- **`tools/check_rescued_measured.py`**: Runs the measure, merge and table phases of one well on a copy of an OPS run and compares the store of the copy with the original, row by row and value by value. The original run is not changed.

### Improved

- **Analysis chain on the default formats**: Measure, Annotate, Classify (CV and ML), UMAP and the Graph builder run end to end on OME-Zarr crops and the measurement store. Classify CV now trains on the Annotate labels of OME-Zarr crops, the ML and CV score merge joins OME-Zarr crops, and UMAP no longer needs `png_list`.
- **Illumination model**: Measure and Make Masks save the illumination model as `illumination/illumination_model.zarr`. `.npz` models are still read; `.npz` is written only when that file name is given.
- **External masks and the FEATURES button** write `fov.ome.zarr` instead of `stack/`, `masks/` and `merged/*.npy`. `mask_image_format='npy'` keeps the old folders.
- **Make Masks on a shared GPU**: Make Masks workers that share a GPU split the VRAM grant of the job (`SCHED_VRAM_GB`) and keep the same buffer. Before, each worker took the full grant. Without a grant nothing changes.

### Fixed

- **Tables stored in several parts were read as their first part**: `store._table_frame` returned only the first stored part of a table written well by well. The wide-table join (Classify, UMAP, Annotate), the training crop list, object counts, the original-file-name map and the merge-tables column sample saw only one well. No OPS phase used this reader, so OPS results do not change.
- **Resumed OPS crops**: A resumed `ph_crops` now skips a well only when its crop files, its crop source record and its `crop_index` rows agree; otherwise it cuts the well again.
- **Measure with `timelapse_objects='nucleus'`** no longer writes `.npy` files into a project that uses `fov.ome.zarr`.
- **External-mask import** writes `artifacts.db` in the project folder, not inside `fov.ome.zarr`.
- **OPS rescued seam cells are measured**: A rescued seam cell whose mask reached the edge of its new field was owned and linked to a barcode but never measured, so it was absent from the `cell`, `nucleus` and `cytoplasm` tables. It is now measured. The store refuses to write a run in which a linked cell has no measured row. On a real well, 2 cells of 1,191,016 were added and no other value changed.
- **Frozen desktop app**: The 1.6.0.0 app was built without pyarrow, and every Measure run failed. The app now includes pyarrow, duckdb, zarr and numcodecs.
- **Debian package**: The package builds with CPython 3.12 when the system Python is older than 3.11.
- **Container and installer checks**: The container smoke test and the startup benchmark read the measurement store instead of `measurements.db`, which 1.6.0.0 no longer writes.
- **README**: The website badge is removed. The repository page links the website.
- **Newer PyTorch**: Saved TorchScript models load through one spaCR loader, so MitoNet and other TorchScript models still load on PyTorch versions that no longer offer `torch.jit.load` and `torch.jit.script` publicly.
- **OPS seam cells**: A seam cell whose two copies are joined, but whose joined centre lies in a third field, is no longer marked relinked. It goes to the seam rescue like any other missed cell, so the phenotype step no longer stops on such a well with "owned by a field other than the nearest with no recorded reason". Every other cell is owned as before.

### Known limitations

- `gpu_fields_in_flight` is tested on simulated cards of 8 to 48 GB. A real run with more than one field at once needs about 20 GB of free GPU memory and has not been made yet. On real runs with less memory, 'auto' ran one field at a time.
- Translations and video tutorials are not updated for this release. New text appears in English.
