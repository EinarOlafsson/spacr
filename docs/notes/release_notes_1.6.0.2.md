## spaCR 1.6.0.2

Release 1.6.0.2 gives new projects of Make Masks and OPS the six-folder layout and keeps their images and masks in OME-Zarr stores instead of `.npy` files. Make Masks, Measure and Image import use the OPS code for raw-file checks, illumination correction, crops, nucleus pairing and stitching. Many problems are fixed.

The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.2/docs/notes/release_notes_1.6.0.2_full.md) have the technical details of what changed.

### Required actions

- **Raw images in folders named only with digits**: From 1.4.9.7 to 1.6.0.1, Make Masks deleted every folder directly inside the source folder whose name is only digits (for example `1`, `01` or `20240611`), with everything in it, at the end of a completed run, also with `keep_original_images` on. From 1.4.9.7 to 1.5.1.4 that setting was off by default, so a default run also deleted `orig/` with the raw images. The pixels of merged fields are still in `merged/` or `fov.ome.zarr`; original files, single z slices of projected images, fields that were not merged and other files are not. Update before running Make Masks again, and check older projects for missing folders.
- **Settings files saved by 1.6.0.1**: They are refused until the defaults are chosen. Set `ops_replay_old_settings` to True to keep the old ones, or `spacr_settings_version` to 1184 to take the new ones.
- **Scripts that read project files**: New projects of Make Masks and OPS have no `merged/` or `fov.ome.zarr` at the project root, and most results are in `reports/`. Some figures still go to `results/`. Read the images from `images/fov.ome.zarr`, or set `output_layout` to `v1`.
- **Joined cells**: Projects measured with versions 1.3.5 to 1.5.1.7 can contain joined cells. Measure them again with `spanning_merge` set to `best_parent` to keep the cells apart.
- **OPS cell numbers**: In OPS projects of 1.6.0.0 and 1.6.0.1, `object_key` is not unique from well E12 on. Run the phase `ph_tables` again before joining tables on it.
- **Measure runs that were stopped and resumed, or run more than once, with 1.6.0.0 or 1.6.0.1**: Measure again with `resume` off.
- **Projects converted with `spacr migrate` in 1.6.0.1**: Run `spacr migrate` again, and keep `measurements.db` until then.
- **Movies segmented again in 1.6.0.0 or 1.6.0.1 after a frame was added or repaired**: The stored series can hold only that frame. Run Make Masks on the raw images again.
- **Movies with gaps**: Run Motility again.
- **Calcium summaries**: Run them again when they cover several plates or movies of different length.
- **Scores of control cells**: Do not compare the scores in the results of the feature-based classifier with those of earlier versions when cross-validation is on.
- **Image classifiers trained with 1.6.0.1 or earlier**: Check the class order when the classes were not in alphabetical order. Train the model again when spaCR prints that its class weights were in the wrong order.
- **Held-out plates**: Train again when `holdout_plate` was used together with cross-validation, or with the image classifier.
- **Classify without control names**: The positive class is now always the highest label value. Compare the direction of the scores before using them together with an older run.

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
- **Cross-validation in Classify**: One setting, `cross_validation_enabled`, turns it on. Older files that name `cross_validation` still work. In the combined Classify that older name had no effect before.

### New

- `spacr store reorganize <project>` shows how an old project would move to the new layout. It only shows the plan.
- `spacr store repair-types <store>` converts the counts of an older store to integers.
- `spacr convert sbs-to-zarr <project>` stores the sequencing images of a finished OPS run.
- `gpu_fields_in_flight` in Make Masks runs several batches on the GPU at once. The default is `'auto'`; the masks do not change.
- The documentation has a command-line reference page.
- The table of `compare_reported` now has the log2 effects, a 95 % interval and the number of wells.
- `ops_seal_store` keeps the tables of a finished OPS run in one file. It is off by default. `spacr store unseal <project>` puts the tables back.

### Improved

- `analyze_recruitment` is faster, and Measure builds its object numbers faster.
- Settings files are read by one reader, which keeps text settings as text.
- Align & Stitch (legacy engine) takes strip shifts from the OPS phase correlation.
- The menus and help texts of the nine languages follow the English text.

### Fixed

#### OPS

- Fixed a problem where a plate run one well at a time kept only its last well in the plate tables, reports and checks.
- Fixed a problem where the genotype confidence of a plate was fitted on the wells of the last run only.
- Fixed a problem where cell-cycle classes depended on which wells were run together.
- Fixed a problem where the false-call model of the decode QC was overwritten by the next well.
- Fixed a problem where neighbouring cells shared one cell number (`object_key`) in wells from E12 on.
- Fixed a problem where resumed crops were kept after their cells, ownership or links had changed.
- Fixed a problem where a phenotype field was not measured again after it was segmented again.
- Fixed a problem where an ownership table made with other settings was reused.
- Fixed a problem where fields of cropped sites were placed by a logged shift that did not match the images.
- Fixed a problem where a cell was taken from an unchecked field although a checked field held a copy.
- Fixed a problem where moved wells lost their rescue records.
- Fixed a problem where `spacr crops --rebuild` left out wells and still reported success.
- Fixed a problem where the plate rows of the cell-cycle checks were lost with pandas 3.
- Fixed a problem where the cell-cycle phase deleted the rows of a well that had been moved, when another well was run.
- Fixed a problem where the decode cache was deleted after each run in the new layout, so checks over the whole plate could not use wells that were run one at a time.
- Fixed a problem where stopping a run while it stored the sequencing images lost the sequencing masks of that field.
- Fixed a problem where `spacr crops` reported success although some cells got no crop.
- Fixed a problem where running only some sites of a cropped-site plate placed them at wrong positions in the well.
- Fixed a problem where the plate tables left out a finished well without a cell table and did not say so.

#### Make Masks

- Fixed a problem where damaged raw files stopped the whole run.
- Fixed a problem where the setting `fields` was ignored and every field was segmented.
- Fixed a problem where a mask type left from an earlier run removed fields from the results.
- Fixed a problem where a field without a mask was left out without a message.
- Fixed a problem where `organelle_mask_within_cells` had no effect.
- Fixed a problem where a run with an unreadable raw image ended as complete.
- Fixed a problem where a field that lacked an early channel was measured with the stains shifted.
- Fixed a problem where a second run merged fewer channels than the first.
- Fixed a problem where an interrupted run was finished with masks of other settings.
- Fixed a problem where `consolidate` overwrote images that got the same name.
- Fixed a problem where `custom_regex` without a slice kept only the first slice of a stack.
- Fixed a problem where the mask editor overwrote a curation file it could not read.
- Fixed a problem where Cellpose fine-tuning wrote masks of the target size when `resize` was off and both target sizes were set.
- Fixed a problem where the raw images of a field that was left out were deleted at the end of a run with `keep_original_images` off.
- Fixed a problem where every folder with only digits in its name was deleted at the end of a run, although `keep_original_images` was on.
- Fixed a problem where a repeated run with `keep_original_images` off did not add new or repaired fields, or stored a field that lacked a channel as complete.
- Fixed a problem where one field without its last channel stopped the whole run.

#### Measure

- Fixed a problem where illumination correction lowered every pixel by the dark level.
- Fixed a problem where resuming a project with `fov.ome.zarr` measured nothing.
- Fixed a problem where a resumed run wrote rows twice or left fields without crops.
- Fixed a problem where changed masks were not measured again on resume.
- Fixed a problem where fields added before a resume were scaled differently from the rest of the plate.
- Fixed a problem where a second run kept tables or crops of the first.
- Fixed a problem where one pathogen that touched several cells lost the whole field.
- Fixed a problem where success was reported although fields had failed.
- Fixed a problem where viability, wound closure and the CellProfiler export found no fields in new projects.
- Fixed a problem where keeping all nuclei of a cell refused every field.
- Fixed a problem where the per-cell export stopped when a cell had several nuclei and `extra_nuclei` was `keep_all`.
- Fixed a problem where tracking by nucleus wrote rescaled intensities into the merged files.
- Fixed a problem where plates of the same name in different folders were mixed.
- Fixed a problem where a cell joined through a shared pathogen kept several nucleus rows and a summed nucleus area.

#### Timelapse

- Fixed a problem where Trackastra, the default tracker, and Ultrack stopped with an error.
- Fixed a problem where track numbers were used twice after an interruption.
- Fixed a problem where speeds were too high for tracks with a gap.
- Fixed a problem where Motility ignored `frame_interval_s` and `pixel_size_um`.
- Fixed a problem where Motility reused stored measurements after the images or channels had changed.
- Fixed a problem where objects under 50 pixels were removed from the first frame.
- Fixed a problem where objects that Trackastra linked to nothing were erased.
- Fixed a problem where frames named t9, t10 were left out or put in the wrong order.
- Fixed a problem where one calcium threshold was used for movies of different length.
- Fixed a problem where calcium summaries mixed wells of different plates.
- Fixed a problem where one unreadable series or empty field stopped the fields after it.
- Fixed a problem where an organelle mask was read as the pathogen mask.
- Fixed a problem where a repaired or added frame replaced the frames of the series that were already stored.

#### Classify

- Fixed a problem where the class names were swapped when the classes were not in alphabetical order.
- Fixed a problem where a held-out plate was used for training.
- Fixed a problem where a test could run with a model of other classes.
- Fixed a problem where the scores of control cells came from a model trained on those cells.
- Fixed a problem where the similarity to the controls mixed two units.
- Fixed a problem where controls stored as numbers were not found for the similarity.
- Fixed a problem where features were selected with the help of the test data.
- Fixed a problem where colours left out in training were used again in scoring and activation maps.
- Fixed a problem where classes of several plates were combined by position instead of by name.
- Fixed a problem where one of two crops with the same name was lost from a training set.
- Fixed a problem where a second training set of the same day could overwrite the first.
- Fixed a problem where the scores of a second folder replaced those of the first.
- Fixed a problem where a new training run mixed its curves with those of an earlier run.
- Fixed a problem where `remove_train` removed the training crops of two classes only.
- Fixed a problem where a compound could be in the training and the test part.
- Fixed a problem where embedding profiles took wells of another plate or run.
- Fixed a problem where the positive class depended on the order of the rows when no controls were named.
- Fixed a problem where the held-out report of the feature-based classifier scored another model type than the trained one. It now lists the trained model first.
- Fixed a problem where the feature-based Classify ignored `test_size` without a message. It uses `test_split`, and the run prints the value.
- Fixed a problem where tabular Classify stopped when two folders held a plate of the same name.
- Fixed a problem where `None` or `NA` in a settings file was read as text on the command line, so that `holdout_plate,None` held out a plate named None.

#### Annotate and Database Browser

- Fixed a problem where a label could land on another crop when the page changed behind a question.
- Fixed a problem where labels of a failed save were lost.
- Fixed a problem where labels were lost when another set, column or project was opened.
- Fixed a problem where auto-annotate labelled every crop when the measurement did not exist.
- Fixed a problem where two windows could undo labels of the same crop set.
- Fixed a problem where the last crop of a sorted or blinded crop set was missing.
- Fixed a problem where a label replaced by another window gave no message.
- Fixed a problem where rows with the same sort value were left out between pages of the Database Browser.
- Fixed a problem where the labelled tables of the Database Browser were empty.
- Fixed a problem where an edit was reported although no row had changed.
- Fixed a problem where a search for 01 in a text column found 1.
- Fixed a problem where adding a plate in Annotate or in the database list did not offer `spacr.duckdb`.

#### Plots and statistics

- Fixed a problem where the overall P value was shown as that of the first pair.
- Fixed a problem where an order that named only some groups gave a wrong test.
- Fixed a problem where error bars were drawn on the wrong bars.
- Fixed a problem where paired tests compared wrong pairs when a value was missing.
- Fixed a problem where Tukey tests gave no result when a value was missing.
- Fixed a problem where the interval of a paired comparison was that of the unpaired groups.
- Fixed a problem where rows without a group were tested as a group.
- Fixed a problem where hiding an outlier hid other points too.
- Fixed a problem where guides with equal scores were ranked by their order in the file.
- Fixed a problem where the intercept was listed as a hit.
- Fixed a problem where the permutation test for genes listed guides.
- Fixed a problem where the graph builder counted rows twice or did not draw them.
- Fixed a problem where one name in `keep_groups` did not filter.
- Fixed a problem where the chosen correction was not applied in the figure window.
- Fixed a problem where a regression file or call that named only `analysis_mode='regression'` ran the permutation test.
- Fixed a problem where `--set analysis_mode=...` was ignored when `inference` was not given.
- Fixed a problem where a paired test compared plates or wells by row order when none was in both groups.
- Fixed a problem where plate and screen terms were listed as hits of `lasso`, `elasticnet` and `group_lasso`.

#### Projects and stores

- Fixed a problem where `spacr migrate` left out tables and annotations.
- Fixed a problem where a project could stop with "View ... already exists".
- Fixed a problem where reading one project from several windows failed.
- Fixed a problem where a new well with larger numbers than the stored ones stopped the write.
- Fixed a problem where replication by size and class proportions stopped on new projects.
- Fixed a problem where the AnnData export stopped on new projects.
- Fixed a problem where figures of the regression and machine-learning modules made a `results/` folder in a new project, and later reports went there.

#### Application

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
- The test for complexes (`complex_cluster_bootstrap`) gives P values that are too small and intervals that are too narrow when complexes share genes. Use `per_query_cluster_test` on split clusters.
- Decoy barcodes that are close to the guide scaffold can raise the reported OPS false-call rate.
- btrack leaves objects without a track out of the masks. The run prints how many.
- Object numbers above 65,535 in one field can repeat when Make Masks splits or merges objects.
- A crop set keeps its labels in one column, whatever annotation column is set. A second annotator overwrites the labels of the first.
- After an edit in the Database Browser the original table shows the measured value again. The edited value is in the table with the ending `_labeled`.
- Crops of a movie that are read from the images carry the same key at every time point.
- In a new project, Make Masks stops with 'Merge refused' before the segmentation when images are sorted into channel folders (`1/`, `2/`) under names that are not `<plate>_<well>_<field>`, for example `img1.tif`. Rename the files. With `output_layout` set to `v1` masks are made, but Measure cannot read such names. No image is deleted.

### Known limitations

- Moving an old project to the new layout is switched off: `spacr store reorganize --apply` refuses and changes nothing, because a move can lose sight of labels. The project keeps working in its old layout.
- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- Make Masks with `metadata_type` `auto` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show the earlier version.

### Upgrading

```bash
python -m pip install --upgrade "spacr==1.6.0.2"
```

Desktop installers are listed under **Assets** below.
