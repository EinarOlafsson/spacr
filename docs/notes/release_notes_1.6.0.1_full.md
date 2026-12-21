## spaCR 1.6.0.1: full notes

Release 1.6.0.1 follows 1.6.0.0. It measures OPS seam cells that 1.6.0.0 linked to a barcode but left out of the measurement tables, runs several OPS phenotype fields on the GPU at once (item 1226), lets Make Masks workers on one GPU share the VRAM grant of the job, and fixes the desktop app, the Debian package and the container checks of 1.6.0.0. The storage format, the settings files and the defaults of 1.6.0.0 are unchanged, except for the new setting `gpu_fields_in_flight`.

### Summary

- **`pipeline_style` 'v2' is refused**: The experimental Make Masks engine that wrote `.npy` stacks is renamed `'streaming_experimental'`. A settings file with `pipeline_style` 'v2' stops with a message that names the new value. The default engine writes `fov.ome.zarr` and the measurement store, as in 1.6.0.0.
- **OPS crops of a resumed run can be missing**: In 1.6.0.0 a resumed OPS run could skip cutting the crops of a well while its `crop_index` rows were kept, so Annotate and the Database Browser could not open them. `spacr crops <run> --wells <well> --rebuild` recreates the crops from the stored labels and images.
- **OPS runs made with 1.6.0.0 can lack a few cells**: A rescued seam cell whose mask reached the field edge was linked to a barcode but had no row in the `cell`, `nucleus` and `cytoplasm` tables. On a real well, 2 of 1,191,016 cells were missing. `tools/check_rescued_measured.py` checks an existing run on a copy and lists the cells that a new measurement adds.
- **OPS measurement tables**: Rescued seam cells whose mask reaches the field edge are measured. The store refuses a run in which a linked cell has no measured row.
- **OPS phenotype segmentation**: `ph_segment` runs as many fields on the GPU at once as fit (`gpu_fields_in_flight`, 'auto' by default). The masks do not change.
- **Make Masks**: Workers that share a GPU split the VRAM grant of the job.
- **Packaging**: The frozen app includes pyarrow, duckdb, zarr and numcodecs. The Debian package builds with CPython 3.12 on systems with an older Python. The container smoke test and the startup benchmark read the measurement store.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.1"
```

- Projects, stores and settings files written by 1.6.0.0 are read without change.
- A settings file without `gpu_fields_in_flight` runs with 'auto'. `gpu_fields_in_flight=1` runs one field at a time, as 1.6.0.0 did.
- OPS runs made with 1.6.0.0 can lack a few rescued seam cells in the `cell`, `nucleus` and `cytoplasm` tables (see Fixed). `tools/check_rescued_measured.py` finds them on a copy of the run. Running the phases `ph_measure`, `merge` and `ph_tables` again with 1.6.0.1 adds them.

### New

- **`spacr crops <project> --rebuild`**: Recreates the crops of a finished plate from its labels and images without running another phase. It follows fields stored behind symbolic links.
- **`spacr store reorganize <project> --dry-run`**: Prints the plan that moves a project into the folder layout of 1.6.0.2 (`images/`, `measurements/`, `settings/`, `logs/`, `reports/`, `cache/`), with the MD5 of each file. It moves nothing; the move itself comes with 1.6.0.2.
#### Several phenotype fields on the GPU at once (item 1226)

- With `ops_ph_segment_overlap` on, `ph_segment` runs as many phenotype fields on the GPU at once as fit. The new setting `gpu_fields_in_flight` is 'auto' by default: it measures the first field and fits the rest in the free memory or the VRAM cap of the run, keeping 10 % and at least 1 GiB free. After an out-of-memory error it runs fewer fields and retries the field. The masks do not change.
- `gpu_fields_in_flight` is in the category "OPS performance". It takes 'auto' or a whole number of at least 1. Any other value stops the run before segmentation starts.
- 'auto': the first field of a well runs alone. The need of one field is the rise of the peak GPU memory of the process over that field, above the memory the model holds alone (reserved memory, and at least 1.5 times the allocated memory).
- Usable memory is the smaller of the free memory of the card and the rest of the process cap, less a buffer. The buffer is 10 % of the card, or of the cap when the cap is smaller, and at least 1 GiB. The number of fields is the usable memory divided by the need of one field, at least 1, and counts the fields already running.
- The process cap is the smallest of `gpu_vram_budget_gb` (or `SPACR_GPU_VRAM_GB`), `gpu_memory_fraction` of the card, and `SCHED_VRAM_GB` (the VRAM that the job queue granted). The process never reserves more than its cap. Memory held in the allocator cache counts as free room, not as held memory.
- The number is read again before each field, so a job that starts or ends on the same card changes it.
- A whole number runs that many fields at once. In both cases the RAM guard can lower the number.
- Each field runs the same calls as before at the same tile batch (`mask_eval_batch_size` and `ops_ph_tile_batch` do not change). Fields are written, reported and measured in field order.
- Out of memory: a field that fails while other fields run is run again alone after them, and the number is lowered by one for the rest of the well. One log line reports it the first time. A field that fails alone fails as before.
- `ops_report.json` records `ph_segment.fields_in_flight`: the setting, the need of one field in GiB, the most fields run at once, and whether the number was lowered.
- Tests: simulated cards of 8, 16, 24 and 48 GB give 3, 6, 10 and 21 fields of 2 GiB. A 48 GB card capped at 8 GB (by budget, environment variable, fraction or queue grant) gives 3. Two other jobs on a 24 GB card give 1. A simulated out-of-memory error lowers the number, and the run completes in order. 'auto', 1 and 2 give byte-equal masks on a synthetic run.
- Real runs (CP186A, well W1, 6 sites, phase `ph_segment`): the nuclei and cell masks were equal for all 6 fields in all 10 runs with 1, 'auto' capped at 1, and 'auto'. With a 10 GB grant, 'auto' ran 49.1 and 54.1 fields per hour, against 34.2 and 47.5 for 1. With a 6 GB grant both ran about 34 to 38 fields per hour. One field with the overlap takes the process to a peak of 9.89 GiB reserved, so 'auto' ran one field at a time in these runs, and the differences in fields per hour are variation between runs, not a gain from 'auto'.

#### `tools/check_rescued_measured.py`

- Copies an OPS run folder to `--copy-to` and never runs in place. It refuses a destination that exists or lies inside the run folder. `--share NAME` links a top-level entry that the phases only read, such as a large `fov.ome.zarr`, instead of copying it.
- Runs `--phases` (default `ph_measure,merge,ph_tables`) on the copy for `--well` only, with the settings of the run (`--settings`, else the settings that the store recorded for the well).
- Compares the store tables `cell`, `nucleus`, `cytoplasm`, `cell_wide` and `merge` of the copy and the original, keyed by field and object label: rows only in the copy, rows only in the original, and every column of the common rows value by value (Arrow equality, so float bits and nulls count).
- Checks on the copy that every owner copy that `merge` links has a `cell` row. With `--expect SITE:LABEL,...` it checks that these cells are measured.
- Exit status 0 when the check holds, every expected cell is measured, the only rows added are expected or rescued cells, no row is lost and every common value is equal; 1 otherwise. `--report` writes a JSON report.

### Improved

- **Analysis chain on the default formats**: Measure, Annotate, Classify (CV and ML), UMAP and the Graph builder run end to end on OME-Zarr crops and the measurement store. Classify CV now trains on the Annotate labels of OME-Zarr crops, the ML and CV score merge joins OME-Zarr crops, and UMAP no longer needs `png_list`.
- **Illumination model**: Measure and Make Masks save the illumination model as `illumination/illumination_model.zarr`. `.npz` models are still read; `.npz` is written only when that file name is given.
- **External masks and the FEATURES button** write `fov.ome.zarr` instead of `stack/`, `masks/` and `merged/*.npy`. `mask_image_format='npy'` keeps the old folders.
- **Make Masks on a shared GPU (item 1226)**: Make Masks workers that share a GPU (`mask_workers_per_gpu`) split the VRAM grant of the job (`SCHED_VRAM_GB`) and keep the same buffer as `gpu_fields_in_flight` (10 %, at least 1 GiB). The number of workers on one GPU is at most the grant less the buffer, divided by 5 GB, and each worker receives its share of the grant as `SCHED_VRAM_GB`. Before, each worker took the full grant. Without a grant nothing changes. The grant is read in one place (`spacr._gpu_governor._granted_bytes`), which the process cap of `gpu_fields_in_flight` also uses.
- **Tracing**: The tracer of item 1069 creates its thread and CUDA streams under a lock, so several fields can pass it work at once.
- **GPU memory governor**: While several fields share the card, the governor does not learn new needs from the process-wide peak counters. An old peak from an earlier field is reset before the need of a field is measured.

### Fixed

- **Tables stored in several parts were read as their first part**: `store._table_frame` returned only the first stored part of a table written well by well. The wide-table join (Classify, UMAP, Annotate), the training crop list, object counts, the original-file-name map and the merge-tables column sample saw only one well. No OPS phase used this reader, so OPS results do not change.
- **Resumed OPS crops**: A resumed `ph_crops` now skips a well only when its crop files, its crop source record and its `crop_index` rows agree; otherwise it cuts the well again.
- **Measure with `timelapse_objects='nucleus'`** no longer writes `.npy` files into a project that uses `fov.ome.zarr`.
- **External-mask import** writes `artifacts.db` in the project folder, not inside `fov.ome.zarr`.
- **Container and installer checks**: The container smoke test and the startup benchmark read the measurement store instead of `measurements.db`, which 1.6.0.0 no longer writes.
- **OPS rescued seam cells are measured**: A rescued seam cell whose mask reached the edge of its new field was owned and linked to a barcode but never measured, so it was absent from the `cell`, `nucleus` and `cytoplasm` tables. It is now measured. The store refuses to write a run in which a linked cell has no measured row. On a real well, 2 cells of 1,191,016 were added and no other value changed.
  - Cause: a seam cell rescued into its nearest field can reach the last pixel row of that field (`cell_edge_distance_px` 0) although its whole moved mask lies inside the field. The mask pass then flagged it as touching the field edge, and the ownership step removed it as an edge cell after `ops_merge` had linked it.
  - A rescued row (`rescue_source_field` set) is no longer removed at the field edge. Every other row is unchanged.
  - With the cross-field table, each well checks before it is written that every owner copy linked by `ops_merge` has a measured row, and stops otherwise. Owner copies that are not rescued and are cut at their field edge on purpose are counted as `linked_cut_at_field_edge`.
- **Frozen desktop app**: The 1.6.0.0 app was built without pyarrow, which the build listed as not needed, and every Measure run failed with "the spaCR store needs pyarrow". The measurement store loads pyarrow, duckdb, zarr and numcodecs by name at run time, so the build did not find them. The app now includes all four.
- **Debian package**: spaCR 1.6 requires Python 3.11 or newer, and Ubuntu 22.04, on which the package is built, has Python 3.10. The build uses the system Python when it is 3.11 or newer, and otherwise a managed CPython 3.12 installed with uv. The package keeps the Ubuntu 22.04 and Debian 12 floor.
- **Container smoke test**: The test read `measurements.db`, which 1.6.0.0 no longer writes. It now reads the measurement store.
- **Installer acceptance checks**: The startup benchmark recorded `measurements.db` as the database path, and the acceptance workflows then found no file. It now records the store catalog `spacr.duckdb` when `measurements.db` does not exist.
- **Newer PyTorch**: Saved TorchScript models load through one spaCR loader, so MitoNet and other TorchScript models still load on PyTorch versions that no longer offer `torch.jit.load` and `torch.jit.script` publicly.
- **OPS seam cells**: A seam cell whose two copies are joined, but whose joined centre lies in a third field, is no longer marked relinked. It goes to the seam rescue like any other missed cell, so the phenotype step no longer stops on such a well with "owned by a field other than the nearest with no recorded reason". Every other cell is owned as before.

### Documentation

- README: the website badge is removed. The repository page links the website.
- The settings flow page is regenerated. It lists `gpu_fields_in_flight`, `ops_cross_field_ownership` and `ops_cross_field_policy` with their consumers.
- The installer archive page lists the 1.6.0.0 installers.
- The test of the live installer page accepts a site that misses only the newest published release while the next release is pending.
- `spacr/training_basis.py` is fully covered by tests again.

### Known limitations

- `gpu_fields_in_flight` is tested on simulated cards of 8 to 48 GB. A real run with more than one field at once needs about 20 GB of free GPU memory and has not been made yet. On real runs with less memory, 'auto' ran one field at a time.
- Make Masks does not yet run several resident batches at once with an 'auto' default, and its tile batch budget does not yet read the VRAM grant.
- Translations and video tutorials are not updated for this release. New text appears in English.
