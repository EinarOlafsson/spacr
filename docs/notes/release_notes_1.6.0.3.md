# spaCR 1.6.0.3 Release Notes

Released on 2026-12-27.

spaCR 1.6.0.3 is a feature release that gives new projects of Make Masks and the pooled screen module (OPS) a new folder layout, keeps their images and masks in OME-Zarr stores, and fixes more than 120 bugs. It contains the same program as 1.6.0.2. The release of 1.6.0.2 stopped after the upload to PyPI, so that version has no installers, no container images and no release page. The changes below are those since 1.6.0.1. The [full notes](https://github.com/EinarOlafsson/spacr/blob/v1.6.0.3/docs/notes/release_notes_1.6.0.3_full.md) hold the technical details.

This release supports Python versions 3.11-3.15.

## Highlights

- New projects of Make Masks and OPS have six folders: `images/`, `measurements/`, `settings/`, `logs/`, `reports/` and `cache/`
- Images and masks of these projects are in OME-Zarr stores, no longer in `.npy` files
- Make Masks, Measure and Image import share the OPS code for raw-file checks, illumination correction, crops, nucleus pairing and stitching
- More than 120 bug fixes

## Compatibility notes

### New folder layout of Make Masks and OPS projects

New projects have no `merged/` or `fov.ome.zarr` at the project root. Images are in `images/fov.ome.zarr`, and most results are in `reports/`. Some figures and the results of Host-Pathogen Analysis still go to `results/`. Existing projects keep their layout. Set `output_layout='v1'` or the environment variable `SPACR_OUTPUT_LAYOUT=v1` for the previous layout.

In the new layout `mask_image_format='npy'` and `'tiff'` run as `'ome-zarr'`. `'tiff'` also exports TIFF copies to `reports/merged_tiff/`.

### Settings files saved by 1.6.0.1 need a choice of defaults

They raise an error until the defaults are chosen. Set `ops_replay_old_settings=True` to keep the old defaults, or `spacr_settings_version=1184` to take the new ones.

### Joined cells in projects of 1.3.5 to 1.5.1.7

Projects measured with these versions can contain joined cells. Measuring them again with `spanning_merge='best_parent'` keeps the cells apart.

### `object_key` is not unique in OPS projects of 1.6.0.0 and 1.6.0.1

From well E12 on, neighbouring cells could share one `object_key`. Run the phase `ph_tables` again before tables are joined on it.

### Results of 1.6.0.0 and 1.6.0.1 that have to be made again

- Measure runs that were stopped and resumed, or run more than once: measure again with `resume` off.
- Projects converted with `spacr migrate` in 1.6.0.1: run `spacr migrate` again, and keep `measurements.db` until then.
- Movies segmented again after a frame was added or repaired: the stored series can hold only that frame. Run Make Masks on the raw images again.

### Results of Timelapse that change

- Motility of movies with gaps in the tracks: speeds were too high. Run Motility again.
- Calcium summaries of several plates, or of movies of different length: run them again.

### Results of Classify that change

- The positive class is now always the highest label value when no controls are named. Previously it depended on the order of the rows. The direction of the scores is compared before they are used together with an older run.
- The scores of control cells in the feature-based classifier are not comparable with those of earlier versions when cross-validation is on.
- Image classifiers trained with an earlier version could have swapped class names when the classes were not in alphabetical order. They are trained again when spaCR prints that the class weights were in the wrong order.
- Models trained with `holdout_plate` together with cross-validation, or with the image classifier, used the held-out plate. They have to be trained again.
- `cross_validation_enabled` is now the one setting that turns on cross-validation. Older files that name `cross_validation` still work. In the combined Classify that name had no effect before.

### One nucleus row per cell

`extra_nuclei` now defaults to `'drop_exclude'`. Measure gives a cell one nucleus row, for the nucleus it overlaps most, and writes the count in `n_nuclei`. Set `extra_nuclei='drop'` for one row per nucleus.

### Damaged fields are left out

Make Masks and Measure now leave a damaged field out, list it in the run report and continue. Previously the run stopped.

### Other changes in results and files

- Illumination correction now adds the dark level back. Values change only when `illumination_dark` is not 0.
- Spot, network and ring masks of organelles now stretch intensities with the OPS percentiles, so these masks change.
- Make Masks now numbers objects in raster order.
- Crops of a fixed size now follow the OPS rule and can sit 1 pixel from where they were.
- Image import now solves the tile positions from all tile pairs at once and blends overlaps by the distance to the tile edge.
- Counts are now stored as integers, with NULL for a missing value.
- OPS runs now also store the sequencing images in an OME-Zarr store, which needs more disk. Set `ops_sbs_store_pixels=False` to turn it off.

## New features

### New command `spacr store repair-types`

`spacr store repair-types STORE` converts the counts of an older store to integers.

### New command `spacr convert sbs-to-zarr`

`spacr convert sbs-to-zarr PROJECT` stores the sequencing images of a finished OPS run in an OME-Zarr store.

### New setting `ops_seal_store`

`ops_seal_store` keeps the tables of a finished OPS run in one file. It is off by default. `spacr store unseal PROJECT` puts the tables back.

### `gpu_fields_in_flight` in Make Masks

Make Masks now runs several batches on the GPU at once. The default is `'auto'`. The masks do not change.

## Improvements

- `compare_reported` now gives the log2 effects, a 95 % interval and the number of wells.
- `spacr store reorganize PROJECT` now shows how an old project would move to the new layout. It only shows the plan.
- Settings files are now read by one reader, which keeps text settings as text.
- Align & Stitch (legacy engine) now takes strip shifts from the OPS phase correlation.
- The documentation now has a command-line reference page.
- The menus and help texts of the nine languages now follow the English text.

## Performance improvements

- Performance improvement in `analyze_recruitment`.
- Performance improvement in Measure when object numbers are built.

## Bug fixes

### OPS

- Bug in the plate tables, reports and checks keeping only the last well of a plate that was run one well at a time.
- Bug in the plate tables leaving out a finished well without a cell table, without a message.
- Bug in the genotype confidence of a plate being fitted on the wells of the last run only.
- Bug in the decode QC where the false-call model was overwritten by the next well.
- Bug in `object_key` being shared by neighbouring cells in wells from E12 on.
- Bug in the cell-cycle classes depending on which wells were run together.
- Bug in the cell-cycle checks losing the plate rows with pandas 3.
- Bug in the cell-cycle phase deleting the rows of a well that had been moved, when another well was run.
- Bug in `ph_measure` where a phenotype field was not measured again after it was segmented again.
- Bug in `ph_ownership` reusing an ownership table that was made with other settings.
- Bug in `ph_ownership` taking a cell from an unchecked field although a checked field held a copy.
- Bug in moved wells losing their rescue records.
- Bug in `ph_crops` keeping crops on resume after their cells, ownership or links had changed.
- Bug in `spacr crops --rebuild` leaving out wells and still reporting success.
- Bug in `spacr crops` reporting success although some cells got no crop.
- Bug in cropped-site plates where fields were placed by a logged shift that did not match the images.
- Bug in cropped-site plates where a run of only some sites placed them at wrong positions in the well.
- Bug in the new layout where the decode cache was deleted after each run, so that checks over the whole plate could not use wells that were run one at a time.
- Bug in the storing of sequencing images where a stopped run lost the sequencing masks of the field.
- Bug in the flat-field maps where one of two wells that ran at the same time could stop while it read their record.

### Make Masks

- Bug in Make Masks deleting every folder in the source folder with only digits in its name at the end of a run (versions 1.4.9.7 to 1.6.0.1).
- Bug in Make Masks with `keep_original_images` off deleting the raw images of a field that was left out.
- Bug in Make Masks with `keep_original_images` off where a repeated run did not add new or repaired fields, or stored a field without one channel as complete.
- Bug in Make Masks where a damaged raw file, or one field without its last channel, stopped the whole run.
- Bug in Make Masks reporting a run with an unreadable raw image as complete.
- Bug in Make Masks leaving out a field without a mask, without a message.
- Bug in Make Masks ignoring the setting `fields` and segmenting every field.
- Bug in Make Masks where a mask type left from an earlier run removed fields from the results.
- Bug in Make Masks finishing an interrupted run with masks of other settings.
- Bug in Make Masks where a field without an early channel was measured with the stains shifted.
- Bug in Make Masks merging fewer channels in a second run than in the first.
- Bug in `organelle_mask_within_cells` having no effect.
- Bug in `consolidate` overwriting images that got the same name.
- Bug in `custom_regex` without a slice keeping only the first slice of a stack.
- Bug in the mask editor overwriting a curation file that it could not read.
- Bug in the Cellpose fine-tuning writing masks of the target size when `resize` was off and both target sizes were set.

### Measure

- Bug in the illumination correction lowering every pixel by the dark level.
- Bug in Measure measuring nothing when a project with `fov.ome.zarr` was resumed.
- Bug in Measure writing rows twice, or leaving fields without crops, when a run was resumed.
- Bug in Measure where changed masks were not measured again on resume.
- Bug in Measure scaling fields that were added before a resume differently from the rest of the plate.
- Bug in Measure keeping tables or crops of an earlier run.
- Bug in Measure losing the whole field when one pathogen touched several cells.
- Bug in Measure keeping several nucleus rows and a summed nucleus area for a cell that was joined through a shared pathogen.
- Bug in Measure refusing every field when all nuclei of a cell were kept.
- Bug in Measure reporting success although fields had failed.
- Bug in Measure mixing plates of the same name in different folders.
- Bug in the per-cell export stopping when a cell had several nuclei and `extra_nuclei='keep_all'`.
- Bug in viability, wound closure and the CellProfiler export finding no fields in new projects.
- Bug in the tracking by nucleus writing rescaled intensities into the merged files.

### Timelapse

- Bug in Trackastra, the default tracker, and in Ultrack raising an error.
- Bug in Trackastra where objects that were linked to nothing were erased.
- Bug in btrack being reported as not installed when there was no internet connection.
- Bug in the tracking using track numbers twice after an interruption.
- Bug in the tracking removing objects under 50 pixels from the first frame.
- Bug in Motility giving too high speeds for tracks with a gap.
- Bug in Motility ignoring `frame_interval_s` and `pixel_size_um`.
- Bug in Motility reusing stored measurements after the images or channels had changed.
- Bug in Motility reading an organelle mask as the pathogen mask.
- Bug in movies where frames named t9, t10 were left out or put in the wrong order.
- Bug in movies where a repaired or added frame replaced the frames that were already stored.
- Bug in movies where one unreadable series or empty field stopped the fields after it.
- Bug in the calcium analysis using one threshold for movies of different length.
- Bug in the calcium summaries mixing wells of different plates.

### Classify

- Bug in the image classifier swapping the class names when the classes were not in alphabetical order.
- Bug in `holdout_plate` where the held-out plate was used for training.
- Bug in the test of a classifier running with a model of other classes.
- Bug in the scores of control cells coming from a model that was trained on those cells.
- Bug in the feature selection using the test data.
- Bug in the split into training and test part where a compound could be in both.
- Bug in the similarity to the controls mixing two units.
- Bug in the similarity to the controls not finding controls that were stored as numbers.
- Bug in the positive class depending on the order of the rows when no controls were named.
- Bug in scoring and activation maps using colours that had been left out in training.
- Bug in combined plates where classes were matched by position instead of by name.
- Bug in training sets where one of two crops with the same name was lost.
- Bug in training sets where a second set of the same day could overwrite the first.
- Bug in `remove_train` removing the training crops of two classes only.
- Bug in the results where the scores of a second folder replaced those of the first.
- Bug in the training curves being mixed with those of an earlier run.
- Bug in embedding profiles taking wells of another plate or run.
- Bug in the held-out report of the feature-based classifier scoring another model type than the trained one. The report now lists the trained model first.
- Bug in the feature-based Classify ignoring `test_size` without a message. It uses `test_split`, and the run now prints the value.
- Bug in tabular Classify stopping when two folders held a plate of the same name.
- Bug in the command line reading `None` or `NA` in a settings file as text, so that `holdout_plate,None` held out a plate named None.

### Annotate and Database Browser

- Bug in Annotate where a label could land on another crop when the page changed behind a question.
- Bug in Annotate losing labels when a save failed, or when another set, column or project was opened.
- Bug in Annotate where two windows could undo labels of the same crop set.
- Bug in Annotate giving no message when a label was replaced by another window.
- Bug in Annotate missing the last crop of a sorted or blinded crop set.
- Bug in auto-annotate labelling every crop when the measurement did not exist.
- Bug in the Database Browser leaving out rows with the same sort value between pages.
- Bug in the Database Browser showing empty labelled tables.
- Bug in the Database Browser reporting an edit although no row had changed.
- Bug in the Database Browser where a search for 01 in a text column found 1.
- Bug in the plate dialogs of Annotate and the database list not offering `spacr.duckdb`.

### Plots and statistics

- Bug in the plots showing the overall P value as that of the first pair.
- Bug in the plots drawing error bars on the wrong bars.
- Bug in the plots giving a wrong test when an order named only some groups.
- Bug in the plots testing rows without a group as a group.
- Bug in the plots hiding other points together with an outlier.
- Bug in the figure window not applying the chosen correction.
- Bug in paired tests comparing wrong pairs when a value was missing.
- Bug in paired tests comparing plates or wells by row order when none was in both groups.
- Bug in paired comparisons giving the interval of the unpaired groups.
- Bug in Tukey tests giving no result when a value was missing.
- Bug in the graph builder counting rows twice or not drawing them.
- Bug in `keep_groups` not filtering when one name was given.
- Bug in the guide ranking where guides with equal scores were ranked by their order in the file.
- Bug in the regression listing the intercept as a hit.
- Bug in the regression listing plate and screen terms as hits of `lasso`, `elasticnet` and `group_lasso`.
- Bug in the permutation test for genes listing guides.
- Bug in `analysis_mode='regression'` running the permutation test when a file or call named only this setting.
- Bug in `--set analysis_mode=...` being ignored when `inference` was not given.

### Projects and stores

- Bug in `spacr migrate` leaving out tables and annotations.
- Bug in the project store raising "View ... already exists".
- Bug in the project store when one project was read from several windows.
- Bug in the project store stopping the write of a new well with larger numbers than the stored ones.
- Bug in replication by size and in class proportions stopping on new projects.
- Bug in the AnnData export stopping on new projects.
- Bug in the regression and machine-learning modules making a `results/` folder in a new project, to which later reports went.

### Application

- Bug in the model picker raising an error when it was closed while it was drawing.

### Packaging

- Bug in the release workflow where the release of 1.6.0.2 stopped after the upload to PyPI.

## Known issues

- Two spaCR processes that write to the same project at the same time can lose the measurements or guide assignments of a well. Run them one after the other.
- On OPS projects, Classify with tabular machine learning, Image UMAP with its default settings, and Retrain and "Like this" in Annotate raise an error.
- `entropy_intensity` and `mode_intensity` are not meaningful on corrected images.
- `skeleton_length` and `skeleton_branch_points` count nearly the whole object as filament.
- `homogeneity_distance_*` changes when an object is rotated.
- `cytoplasm_*_outside_*` includes pixels of the nucleus.
- Neighbour and `*_outside` columns of cells rescued at field seams do not see the other cells.
- Granularity at `profile_granularity_subsample=0.25` is unstable at small scales.
- Hu moments of very small nuclei can be extreme.
- `puncta_count` counts bright regions, not single spots.
- OPS phenotype fields with a failed fine alignment may still be linked to barcodes.
- Exported OPS label images may lack the rescued cells.
- The calibrated OPS false discovery rate can be too low.
- Decoy barcodes that are close to the guide scaffold can raise the reported OPS false-call rate.
- Many file dialogs do not list `spacr.duckdb`. Choose "All files" where it is offered, or type the path.
- `complex_cluster_bootstrap` gives P values that are too small and intervals that are too narrow when complexes share genes. Use `per_query_cluster_test` on split clusters.
- btrack leaves objects without a track out of the masks. The run prints how many.
- Object numbers above 65,535 in one field can repeat when Make Masks splits or merges objects.
- A crop set keeps its labels in one column, whatever annotation column is set. A second annotator overwrites the labels of the first.
- After an edit in the Database Browser the original table shows the measured value again. The edited value is in the table with the ending `_labeled`.
- Crops of a movie that are read from the images carry the same key at every time point.
- Make Masks stops with 'Merge refused' in a new project when images are sorted into channel folders (`1/`, `2/`) under names that are not `<plate>_<well>_<field>`, for example `img1.tif`. Rename the files. With `output_layout='v1'` masks are made, but Measure cannot read such names. No image is deleted.
- Make Masks with `metadata_type='auto'` and a `custom_regex` stops at a damaged file. Remove or replace the file and run again.
- Make Masks and Measure have no limit on the share of damaged fields that are left out.
- `gpu_fields_in_flight` in Make Masks has been tested on simulated cards only.
- `spacr store reorganize --apply` is switched off and changes nothing, because a move can lose sight of labels. The project keeps working in its old layout.
- The settings window has no field for `output_layout`, and the settings check lists it as an unknown key.
- The API reference is not fully translated, and the video tutorials show an earlier version.

## Installation

spaCR 1.6.0.3 can be installed from PyPI:

    python -m pip install --upgrade "spacr==1.6.0.3"

Installers for Windows, macOS and Linux are attached to this release. Issues can be reported on the [spaCR issue tracker](https://github.com/EinarOlafsson/spacr/issues).
