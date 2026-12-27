## spaCR 1.6.0.3: full notes

Release 1.6.0.3 contains the same program as 1.6.0.2, which is on PyPI only. These notes list the changes since 1.6.0.1 and add the technical details to the [summary](release_notes_1.6.0.3.md). The settings schema is 1184.

### Required actions

- **Settings files saved by 1.6.0.1**: They are refused until the defaults are chosen. Set `ops_replay_old_settings` to True to keep the old ones, or `spacr_settings_version` to 1184 to take the new ones.
- **Scripts that read project files**: New projects of Make Masks and OPS have no `merged/` or `fov.ome.zarr` at the project root, and most results are in `reports/`. Some figures and the results of Host-Pathogen Analysis still go to `results/`. Read the images from `images/fov.ome.zarr`, or set `output_layout` to `v1`.
- **Joined cells**: Projects measured with versions 1.3.5 to 1.5.1.7 can contain joined cells. Measure them again with `spanning_merge` set to `best_parent` to keep the cells apart. Where less than 90 % of a nucleus lay in one cell, Measure joined the cells it touched. The joined cell keeps the lowest cell number and the others are missing. How many cells are affected depends on the treatment. Earlier versions were not checked. A run with `spanning_merge` `merge` now says so at the start and prints the number of joined cells. A settings file without a version stamp takes `best_parent`; it took `merge` before.
- **OPS cell numbers**: In OPS projects of 1.6.0.0 and 1.6.0.1, `object_key` is not unique from well E12 on. Run the phase `ph_tables` again before joining tables on it. The number was rounded to a multiple of 2 from well E12, of 4 from J24 and of 8 from T48. `parent_cell_key` has the same fault. Measurements, guides and genes are on the right rows, and `object_id` and `prcfo` are exact. The phase needs the files `ops_phenotype_cells`; it writes the keys again and measures nothing. Joins on a shared number now stop with an error that names this phase. Labels and predictions stored by `object_key` in these wells must be made again; annotations of crops are not affected.
- **Measure runs that were stopped and resumed, or run more than once, with 1.6.0.0 or 1.6.0.1**: Measure again with `resume` off. Such a project can hold object rows twice, fields without crops, or tables and crops of an earlier run. Two rows with the same `prcfo` in the cell table of a project without movies are a sign. Rows written before 1.6.0.2 carry no record of their image files, so a resume cannot tell whether a mask changed since.
- **Projects converted with `spacr migrate` in 1.6.0.1**: Run `spacr migrate` again, and keep `measurements.db` until then. The conversion took only object tables with a `prcfo` column and left out their `plateID`; the other tables and the annotations then no longer showed. The second run writes what is missing from the kept `measurements.db`.
- **Movies segmented again in 1.6.0.0 or 1.6.0.1 after a frame was added or repaired**: The stored series can hold only that frame. Run Make Masks on the raw images again.
- **Movies with gaps**: Run Motility again. A gap is a missing file, or a frame in which a track was not found. The step over it counted as one frame, so the speed was too high, and the displacement limit removed such tracks.
- **Calcium summaries**: Run them again when they cover several plates or movies of different length. Wells of the same name on different plates were pooled, and one threshold for transient tracks was used for all fields.
- **Scores of control cells**: Do not compare the scores in the results of the feature-based classifier with those of earlier versions when cross-validation is on. The scores of control cells now come from a model that had not seen the cell; they were too high before. `data_usage` is `test` for these cells. The Mahalanobis similarity to the controls now uses scaled features for the cells as well as for the spread, so it is not comparable either.
- **Image classifiers trained with 1.6.0.1 or earlier**: Check the class order when the classes were not in alphabetical order. Train the model again when spaCR prints that its class weights were in the wrong order. The class names were saved in alphabetical order whatever order the labels had, so the names of two classes could be swapped in score tables. The order used in training is read from `settings.csv` or the model card beside the model, with a warning. Without such a record the file is read as it is. Score tables written before are not changed.
- **Held-out plates**: Train again when `holdout_plate` was used together with cross-validation, or with the image classifier. The plate was part of the training data. The image classifier now makes its test set from the plate, and training stops when `train/` holds crops of it.
- **Classify without control names**: The positive class is now always the highest label value. Compare the direction of the scores before using them together with an older run. Text labels are sorted, and the last one is positive. With more than two label values, the lowest is negative and the highest positive. The choice depended on the order of the rows before, so the scores can point the other way.

### Changed behaviour

- **Project layout**: New projects of Make Masks and OPS have the folders `images/`, `measurements/`, `settings/`, `logs/`, `reports/` and `cache/`. Existing projects keep their layout. Set `output_layout` or the environment variable `SPACR_OUTPUT_LAYOUT` to `v1` for the old one.
- **Image format**: In the new layout `mask_image_format` `'npy'` and `'tiff'` run as `'ome-zarr'`. `'tiff'` also exports TIFF copies to `reports/merged_tiff/`.
- **Illumination correction**: The dark level is added back after the correction. This changes values only when `illumination_dark` is not 0.
- **Cells with several nuclei**: `extra_nuclei` is `'drop_exclude'` by default. Measure gives a cell one nucleus row, for the nucleus it overlaps most, and writes the count in `n_nuclei`. Set `'drop'` for one row per nucleus.
- **Fixed-size crops**: The window follows the OPS rule and can sit 1 pixel from where it was.
- **Image import**: Tile positions are solved from all tile pairs at once, and overlaps are blended by distance to the tile edge.
- **Damaged fields**: Make Masks and Measure leave a damaged field out, list it in the run report and continue.
- **Object numbering**: Make Masks numbers objects in raster order.
- **Organelle masks**: Spot, network and ring masks stretch intensities with the OPS percentiles, so they change.
- **Integer measurements**: Counts are stored as integers, with NULL for a missing value.
- **SBS pixels**: OPS runs also store the sequencing images in an OME-Zarr store, which needs more disk. Set `ops_sbs_store_pixels` to False to turn it off.
- **Cross-validation in Classify**: One setting, `cross_validation_enabled`, turns it on. Older files that name `cross_validation` still work. The defaults are unchanged: on in the separate feature-based module, off in the combined Classify and in the image classifier. A file that names only `cross_validation` True now turns it on in the combined Classify; it had no effect there before.

### Settings

One default changed since 1.6.0.1. Older rows are in `release_notes_1.6.0.0_full.md`.

| Schema row | Setting | Old default | New default |
|---|---|---|---|
| 1184 | `extra_nuclei` (Measure) | `'drop'`: one row per nucleus | `'drop_exclude'`: one nucleus row per cell, and `n_nuclei` in the cell table |

`extra_nuclei` accepts `'drop_exclude'`, `'merge'`, `'keep_all'` and `'drop'` in Measure. `'merge'` measures the nuclei of a cell as one.

| New setting | Default | What it does |
|---|---|---|
| `gpu_fields_in_flight` (Make Masks) | `'auto'` | Cellpose batches on the GPU at once. One at a time on a CPU, with `mask_workers_per_gpu` above 1, and for time-lapse and z or t stacks. |
| `output_layout` | `v2` for a new project | `v1` or `v2`. The settings file wins over `SPACR_OUTPUT_LAYOUT`. |
| `keep_cache` | off | Keeps `cache/` after a successful run. |
| `ops_sbs_store_pixels` | True | Stores every sequencing cycle and channel in the SBS image store. |
| `ops_sbs_keep_raw` | True | Keeps the raw sequencing tiles after they are stored. |

`mask_inference_precision` keeps its default `auto`: bfloat16 on a CUDA GPU, float32 on a CPU. Training, testing, Annotate, time-lapse and model comparison now follow the setting too.

### Project layout

- `images/` holds `fov.ome.zarr` (channels, with the masks as labels), `sbs.ome.zarr`, `crops.ome.zarr` and `illumination.ome.zarr`.
- `measurements/` holds `spacr.duckdb`, the tables, `wells/<well>` and `run/`.
- `settings/` and `logs/` hold the settings and the log of each run. `reports/` replaces `results/`. `cache/` holds working files and is removed after a successful run.
- A folder with `fov.ome.zarr`, `crop.ome.zarr`, `decode_cache.zarr`, `sbs/`, `sbs_masks/`, `flatfield/` or `results/` at its root keeps the old layout. A folder from before 1.6.0.0 that holds none of these counts as new.
- Native time volumes are stored as one field with the axes `t, c, z, y, x`. Folder watching keeps `.npy` files only in the private staging folders of time-lapse, z-stack and volume fields.
- `spacr store reorganize <project>` lists the plan of a move with the MD5 of each file and the destinations that exist already. `--apply` is switched off in this version.

### Details of the changed behaviour

- **Illumination correction**: `(observed - dark) / flat + dark` for every channel, through `spacr.ops_flatfield.correct_field`. A spatial background of a vendor profile is still subtracted and not added back.
- **Cells with several nuclei**: The nucleus with the largest overlap belongs to the cell; a tie goes to the lowest label. The further nuclei stay out of the cytoplasm.
- **Fixed-size crops**: `spacr.crops.object_window` and `spacr.crops.cut_object_crop` cut every Measure and OPS crop. Bounding-box crops and region arrays do not change.
- **Image import**: `spacr.stitch_core.solve_positions` places the tiles and `feather_weights` blends the overlaps. Pixels covered by one tile keep their values.
- **Damaged fields**: Partly downloaded files, files of unusual size, unreadable files, damaged headers and planes that end in zeros are left out with the whole field. `manifest.json` lists them under `left_out_fields`.
- **Object numbering**: `spacr.ops_large_sites.relabel_raster` numbers objects by their first pixel.
- **Organelle masks**: `spacr.ops_large_sites.normalize_site` stretches intensities from the 1st to the 99th percentile.
- **Integer measurements**: `*_euler_number` is `int8`; `*_enclosed`, `*_touching_neighbors` and `*_neighbors_within_*` are `uint8`. `spacr store repair-types <store> --dry-run` lists what would change.
- **Settings CSV files**: A text setting keeps its text, and scientific notation is read as a number. `None` and `NA` mean that a setting has no value, unless the word is one of its choices.
- **Volcano plots**: A table with an unknown file suffix is refused. `.txt` files are still recognised.
- **Deprecated names**: `file_md5` in `ops_reference`, `cpg_cropped`, `ops_run_infra` and `gene_classes`. Use `spacr.checkpoint.file_hash`.

### Details of OPS plate runs

- Cell-cycle checks, plate tables, genotype confidence and ownership use every finished well of the plate, also when a run names one well. `ops_pool_wells` still writes its own `_wells-` tables.
- Calls below `ops_confidence_min` are kept in `results/ops_decode_qc/barcodes_below_confidence_<plate>.parquet`.
- The decode QC writes a model per well in `false_call/<plate>/wells/<well>/`, and a plate model in `false_call/<plate>/plate/` when every well of the plate has decode data. Files of earlier runs are renamed `<name>.superseded-<UTC time>`.
- In the cropped layout a site needs a painting shift that matches the images. Otherwise the shift is searched around the shift of its neighbours. A site that still fails is placed at the neighbour median and not decoded; `placed_at_well_median` marks its cells.
- `label_frame_<plate>_<well>.csv` has the columns `prior_dy`, `prior_dx` and `anchor_*` for the searched sites.
- `site_summary.csv`, `cells_per_guide.csv` and `cells_per_gene.csv` hold every well.

### New

- `spacr store reorganize <project>` shows how an old project would move to the new layout. It only shows the plan.
- `spacr store repair-types <store>` converts the counts of an older store to integers.
- `spacr convert sbs-to-zarr <project>` stores the sequencing images of a finished OPS run.
- `gpu_fields_in_flight` in Make Masks runs several batches on the GPU at once. The default is `'auto'`; the masks do not change.
- The documentation has a command-line reference page.
- The table of `compare_reported` now has the log2 effects, a 95 % interval and the number of wells.
- `ops_seal_store` keeps the tables of a finished OPS run in one file. It is off by default. `spacr store unseal <project>` puts the tables back. Sealing and unsealing need free disk space of about the size of `spacr.duckdb`. A store that is sealed already is sealed again at the end of every run.

### Improved

- `analyze_recruitment` is faster, and Measure builds its object numbers faster.
- Settings files are read by one reader, which keeps text settings as text.
- Align & Stitch (legacy engine) takes strip shifts from the OPS phase correlation.
- The menus and help texts of the nine languages follow the English text.

### Fixed

Versions before 1.6.0.2 are affected. Where the first affected version is known, it is given.

#### OPS

- Fixed a problem where a plate run one well at a time kept only its last well in the plate tables, reports and checks.
- Fixed a problem where the genotype confidence of a plate was fitted on the wells of the last run only.
- Fixed a problem where cell-cycle classes depended on which wells were run together.
- Fixed a problem where the false-call model of the decode QC was overwritten by the next well.
- Fixed a problem where neighbouring cells shared one cell number (`object_key`) in wells from E12 on. See Required actions.
- Fixed a problem where resumed crops were kept after their cells, ownership or links had changed.
- Fixed a problem where a phenotype field was not measured again after it was segmented again.
- Fixed a problem where an ownership table made with other settings was reused.
- Fixed a problem where fields of cropped sites were placed by a logged shift that did not match the images.
- Fixed a problem where a cell was taken from an unchecked field although a checked field held a copy.
- Fixed a problem where moved wells lost their rescue records.
- Fixed a problem where `spacr crops --rebuild` left out wells or cells and still reported success. The command now ends with an error and names them.
- Fixed a problem where the plate rows of the cell-cycle checks were lost with pandas 3.
- Fixed a problem where the cell-cycle phase deleted the rows of a well that had been moved, when another well was run.
- Fixed a problem where the decode cache was deleted after each run in the new layout, so checks over the whole plate could not use wells that were run one at a time.
- Fixed a problem where stopping a run while it stored the sequencing images lost the sequencing masks of that field.
- Fixed a problem where `spacr crops` reported success although some cells got no crop.
- Fixed a problem where running only some sites of a cropped-site plate placed them at wrong positions in the well.
- Fixed a problem where the plate tables left out a finished well without a cell table and did not say so.
- Fixed a problem where one of two wells that were run at the same time could stop while it read the record of the flat-field maps.

#### Make Masks

- Fixed a problem where damaged raw files stopped the whole run.
- Fixed a problem where the setting `fields` was ignored and every field was segmented. The other fields now stay as they are. Normalisation still uses the whole batch, so the masks equal those of a full run.
- Fixed a problem where a mask type left from an earlier run removed fields from the results. It needed `keep_intermediate` in the earlier run. Every field without that mask was left out of the merge.
- Fixed a problem where a field without a mask was left out without a message. It is now listed as failed.
- Fixed a problem where `organelle_mask_within_cells` had no effect. Organelles were segmented over the whole field.
- Fixed a problem where a run with an unreadable raw image ended as complete. It now ends as RUN INCOMPLETE.
- Fixed a problem where a field that lacked an early channel was measured with the stains shifted. The next stain was segmented and measured under the name of the missing one. Such a field now fails and is named.
- Fixed a problem where a second run merged fewer channels than the first. `channels` was extended to all acquired channels in the first run only.
- Fixed a problem where an interrupted run was finished with masks of other settings. The settings of each mask type are now kept in `mask_role_settings.json`; masks of other settings are made again after an interruption.
- Fixed a problem where `consolidate` overwrote images that got the same name. The run now stops before any image is copied.
- Fixed a problem where `custom_regex` without a slice kept only the first slice of a stack. With `metadata_type` `auto`. The slices are now projected.
- Fixed a problem where the mask editor overwrote a curation file it could not read. The file is kept as `<name>.unread`.
- Fixed a problem where Cellpose fine-tuning wrote masks of the target size when `resize` was off and both target sizes were set.
- Fixed a problem where the raw images of a field that was left out were deleted at the end of a run with `keep_original_images` off.
- Fixed a problem where every folder in the source folder with only digits in its name was deleted at the end of a run (versions 1.4.9.7 to 1.6.0.1).
  - The folder was deleted with everything in it, for example `1`, `01` or `20240611`, also with `keep_original_images` on. From 1.4.9.7 to 1.5.1.4 `keep_original_images` was off by default, so a default run also deleted `orig/`.
  - The pixels of merged fields are still in `merged/` or `fov.ome.zarr`. Original files, single z slices of projected images, fields that were not merged and other files in the folder are not.
  - The deletion was the last step of a completed run, also with `preprocess` off, and with `masks` off when merged fields existed. A run that stopped earlier deleted nothing. Runs with `keep_intermediate` on deleted nothing.
  - The run printed `cleanup: removed ... (kept merged/)` with the folder names.
  - Folders named `1`, `2`, `3` or `01`, `02`, `03` are read as one folder per channel, so they can hold the only raw images. Channels not listed in `channels` are not in the merged fields.
  - Symbolic links with such names, and the files behind them, were not deleted.
  - Now such a folder is removed only when `keep_original_images` is off, `orig/` holds no raw images, and every file in the folder belongs to a merged field that can be read back.
- Fixed a problem where a repeated run with `keep_original_images` off did not add new or repaired fields, or stored a field that lacked a channel as complete.
- Fixed a problem where one field without its last channel stopped the whole run.

#### Measure

- Fixed a problem where illumination correction lowered every pixel by the dark level. Only with `illumination_dark` above 0.
- Fixed a problem where resuming a project with `fov.ome.zarr` measured nothing. The run printed that every field was already measured.
- Fixed a problem where a resumed run wrote rows twice or left fields without crops.
- Fixed a problem where changed masks were not measured again on resume. Each field now records the size and time of its files in `measure_fields`.
- Fixed a problem where fields added before a resume were scaled differently from the rest of the plate. With intensity rescaling. The plate is now measured with one factor.
- Fixed a problem where a second run kept tables or crops of the first. For example the vacuole, confluency, cell-cycle, wound, viability and CellProfiler tables, and crops of a well without objects.
- Fixed a problem where one pathogen that touched several cells lost the whole field. The pathogen now belongs to the cell it overlaps most and is measured once.
- Fixed a problem where success was reported although fields had failed. The end of a run now lists failed, damaged, excluded and empty fields apart.
- Fixed a problem where viability, wound closure and the CellProfiler export found no fields in new projects. They looked for `.npy` files.
- Fixed a problem where keeping all nuclei of a cell refused every field. With `extra_nuclei` `keep_all` or another nucleus pairing option.
- Fixed a problem where the per-cell export stopped when a cell had several nuclei and `extra_nuclei` was `keep_all`.
- Fixed a problem where tracking by nucleus wrote rescaled intensities into the merged files. The merged files now receive only the new cell numbers.
- Fixed a problem where plates of the same name in different folders were mixed. The later plate is renamed, for example `plate1-2`.
- Fixed a problem where a cell joined through a shared pathogen kept several nucleus rows and a summed nucleus area.

#### Timelapse

- Fixed a problem where Trackastra, the default tracker, and Ultrack stopped with an error. Versions 1.4.9.8 to 1.6.0.1.
- Fixed a problem where track numbers were used twice after an interruption. A series with masks for only some frames is now segmented and tracked whole.
- Fixed a problem where speeds were too high for tracks with a gap. See Required actions.
- Fixed a problem where Motility ignored `frame_interval_s` and `pixel_size_um`.
- Fixed a problem where Motility reused stored measurements after the images or channels had changed. `<table>_source.json` beside the database records them. A table without that file is reused as before.
- Fixed a problem where objects under 50 pixels were removed from the first frame. With trackpy and IoU tracking.
- Fixed a problem where objects that Trackastra linked to nothing were erased. Each keeps a track of one frame.
- Fixed a problem where frames named t9, t10 were left out or put in the wrong order.
- Fixed a problem where one calcium threshold was used for movies of different length.
- Fixed a problem where calcium summaries mixed wells of different plates.
- Fixed a problem where one unreadable series or empty field stopped the fields after it.
- Fixed a problem where an organelle mask was read as the pathogen mask. In Motility, when there is no nucleus mask.
- Fixed a problem where a repaired or added frame replaced the frames of the series that were already stored.
- Fixed a problem where btrack without an internet connection was reported as not installed. btrack downloads its cell motion model on first use. The download now starts only when there is something to track, and the error names a failed download.

#### Classify

- Fixed a problem where the class names were swapped when the classes were not in alphabetical order. See Required actions.
- Fixed a problem where a held-out plate was used for training. See Required actions.
- Fixed a problem where a test could run with a model of other classes. It is now refused, also when the class order differs.
- Fixed a problem where the scores of control cells came from a model trained on those cells. Feature-based classifier with cross-validation. See Required actions.
- Fixed a problem where the similarity to the controls mixed two units. Mahalanobis similarity.
- Fixed a problem where controls stored as numbers were not found for the similarity.
- Fixed a problem where features were selected with the help of the test data. `prune_features`.
- Fixed a problem where colours left out in training were used again in scoring and activation maps.
- Fixed a problem where classes of several plates were combined by position instead of by name.
- Fixed a problem where one of two crops with the same name was lost from a training set. The second is kept as `dup2-<name>`.
- Fixed a problem where a second training set of the same day could overwrite the first. Tar files of a day now have different names.
- Fixed a problem where the scores of a second folder replaced those of the first. When both were scored with one model on one day.
- Fixed a problem where a new training run mixed its curves with those of an earlier run. Earlier tables move to `previous_curves-<time>/`.
- Fixed a problem where `remove_train` removed the training crops of two classes only.
- Fixed a problem where a compound could be in the training and the test part. NSC folds, for classes with more than four compounds.
- Fixed a problem where embedding profiles took wells of another plate or run. A table of two plates is refused.
- Fixed a problem where the positive class depended on the order of the rows when no controls were named. See Required actions.
- Fixed a problem where the held-out report of the feature-based classifier scored another model type than the trained one. It now lists the trained model first.
- Fixed a problem where the feature-based Classify ignored `test_size` without a message. It uses `test_split`, and the run prints the value.
- Fixed a problem where tabular Classify stopped when two folders held a plate of the same name.
- Fixed a problem where `None` or `NA` in a settings file was read as text on the command line, so that `holdout_plate,None` held out a plate named None.

#### Annotate and Database Browser

- Fixed a problem where a label could land on another crop when the page changed behind a question. The class and count questions keep the crops they were asked about.
- Fixed a problem where labels of a failed save were lost. They are kept and saved again, every 30 s when the database cannot be opened.
- Fixed a problem where labels were lost when another set, column or project was opened. Opening waits until they are saved.
- Fixed a problem where auto-annotate labelled every crop when the measurement did not exist. `>=` and `<=` now include the limit.
- Fixed a problem where two windows could undo labels of the same crop set.
- Fixed a problem where the last crop of a sorted or blinded crop set was missing.
- Fixed a problem where a label replaced by another window gave no message. The status line counts such labels, and labels whose crop is no longer in the table.
- Fixed a problem where rows with the same sort value were left out between pages of the Database Browser.
- Fixed a problem where the labelled tables of the Database Browser were empty. `<table>_labeled`, without a sort order.
- Fixed a problem where an edit was reported although no row had changed.
- Fixed a problem where a search for 01 in a text column found 1. `=` and `!=` compare text.
- Fixed a problem where adding a plate in Annotate or in the database list did not offer `spacr.duckdb`.

#### Plots and statistics

- Fixed a problem where the overall P value was shown as that of the first pair.
- Fixed a problem where an order that named only some groups gave a wrong test. The named groups are tested and the number of rows left out is printed.
- Fixed a problem where error bars were drawn on the wrong bars. When another group was empty.
- Fixed a problem where paired tests compared wrong pairs when a value was missing. Plates and wells are matched by name.
- Fixed a problem where Tukey tests gave no result when a value was missing.
- Fixed a problem where the interval of a paired comparison was that of the unpaired groups. It is now the interval of the differences.
- Fixed a problem where rows without a group were tested as a group.
- Fixed a problem where hiding an outlier hid other points too. `remove_outliers`.
- Fixed a problem where guides with equal scores were ranked by their order in the file.
- Fixed a problem where the intercept was listed as a hit. With a cut on the raw P value.
- Fixed a problem where the permutation test for genes listed guides. With `level` `gene`.
- Fixed a problem where the graph builder counted rows twice or did not draw them. Histograms with many colour levels or a missing colour value.
- Fixed a problem where one name in `keep_groups` did not filter.
- Fixed a problem where the chosen correction was not applied in the figure window. `Correct across pairs`.
- Fixed a problem where a regression file or call that named only `analysis_mode='regression'` ran the permutation test.
- Fixed a problem where `--set analysis_mode=...` was ignored when `inference` was not given.
- Fixed a problem where a paired test compared plates or wells by row order when none was in both groups.
- Fixed a problem where plate and screen terms were listed as hits of `lasso`, `elasticnet` and `group_lasso`.

#### Projects and stores

- Fixed a problem where `spacr migrate` left out tables and annotations. See Required actions. The new tables are removed again when the conversion fails.
- Fixed a problem where a project could stop with "View ... already exists". Projects of 1.6.0.0 and 1.6.0.1 with labels. The stored copy is now ignored.
- Fixed a problem where reading one project from several windows failed.
- Fixed a problem where a new well with larger numbers than the stored ones stopped the write.
- Fixed a problem where replication by size and class proportions stopped on new projects.
- Fixed a problem where the AnnData export stopped on new projects.
- Fixed a problem where figures of the regression and machine-learning modules made a `results/` folder in a new project, and later reports went there.

#### Application

- Fixed a problem where the release of 1.6.0.2 stopped after the upload to PyPI. A check looks for the commit of the release in the package description, and the shorter description of 1.6.0.2 did not contain it. The build now adds the commit to the description, and the same check also runs before the upload. The files of 1.6.0.2 on PyPI are those built from commit a330ebaba4.
- Fixed a problem where closing the model picker while it was drawing gave an error.

### Known issues

- Two spaCR processes that write to the same project at the same time can lose the measurements or guide assignments of a well. Run them one after the other.
- On OPS projects, Classify with tabular machine learning, Image UMAP with its default settings, and Retrain and "Like this" in Annotate stop with an error.
- `entropy_intensity` and `mode_intensity` are not meaningful on corrected images.
- The skeleton columns (`skeleton_length`, `skeleton_branch_points`) count nearly the whole object as filament.
- Neighbour and `*_outside` columns of cells rescued at field seams do not see the other cells.
- `cytoplasm_*_outside_*` includes pixels of the nucleus.
- `homogeneity_distance_*` changes when an object is rotated.
- Granularity at `profile_granularity_subsample` 0.25 is unstable at small scales.
- Hu moments of very small nuclei can be extreme.
- `puncta_count` counts bright regions, not foci.
- OPS phenotype fields with a failed fine alignment may still be linked to barcodes.
- Exported OPS label images may lack the rescued cells.
- The calibrated OPS false discovery rate can be too low.
- Many file dialogs do not list `spacr.duckdb`. Choose "All files" where it is offered, or type the path.
- The test for complexes (`complex_cluster_bootstrap`) gives P values that are too small and intervals that are too narrow when complexes share genes. Use `per_query_cluster_test` on split clusters. Call it with `scheme` `wild` and clusters of `query_clusters` with `rule` `split`. The default test of the complex endpoint (`cx`) is not changed.
- Decoy barcodes that are close to the guide scaffold can raise the reported OPS false-call rate. Seen in the PERISCOPE and Funk data. The calls themselves are not affected when the thresholds are set by hand.
- btrack leaves objects without a track out of the masks. The run prints how many.
- Object numbers above 65,535 in one field can repeat when Make Masks splits or merges objects.
- A crop set keeps its labels in one column, whatever annotation column is set. A second annotator overwrites the labels of the first.
- After an edit in the Database Browser the original table shows the measured value again. The edited value is in the table with the ending `_labeled`.
- Crops of a movie that are read from the images carry the same key at every time point.
- In a new project, Make Masks stops with 'Merge refused' before the segmentation when images are sorted into channel folders (`1/`, `2/`) under names that are not `<plate>_<well>_<field>`, for example `img1.tif`. Rename the files. With `output_layout` set to `v1` masks are made, but Measure cannot read such names. No image is deleted.

### Known limitations

- Moving an old project to the new layout is switched off: `spacr store reorganize --apply` refuses and changes nothing, because a move can lose sight of labels. The project keeps working in its old layout.
- `store_diff`, `find_inf` and `snapshot_parts` (`spacr store-diff`, `spacr store repair-inf`) put the tables of a sealed store back as Parquet files before they read it. The rows do not change. The next OPS run seals the store again.
- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- Make Masks with `metadata_type` `auto` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show the earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.3"
```

Desktop installers are listed on the release page.
