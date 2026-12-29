## spaCR 1.6.0.6: full notes

These notes add the technical details to the [summary](release_notes_1.6.0.6.md). They list the changes since 1.6.0.5. The settings schema is 1289.

### Pixels without an image at the rim of a shifted channel

A phenotype channel from a second acquisition is shifted to fit the first one. The shift leaves a rim without an image, which was measured as 0. It lowered the intensities of cells at the rim and changed their texture and correlation. In 13 wells of a pooled screen with 16.2 million cells about 0.2 % were concerned.

- A cell, nucleus or cytoplasm with a pixel outside the image of a shifted channel has no value of that channel, alone or paired with another one. Each object is asked apart, so the nucleus can keep values that the cell loses.
- The columns of the ring around an object (`_outside_`) are empty when a pixel within 5 px of the object has no image.
- No row and no column is added or removed. Integer columns with empty values are stored as nullable integers.
- `ops_ph_min_channel_coverage` below 1 allows part of the object to lie outside; its missing pixels are then measured as 0. `None` measures as before.
- Settings files from before schema 1289 get `None`. The option is recorded with the measurement (`part_options.json`), and a well is not continued with another value.

`spacr store empty-uncovered PROJECT [--min-coverage X] [--well W] [--apply | --restore]` works from the stored masks and shifts. The per-cell tables then hold the same values as a new measurement. In the final tables a column of the shifted channel can keep single precision where a new measurement would store half precision. When every well is done, the limit is written into the recorded run settings, so a later `recompute-features` keeps the values empty.

What later steps do with an empty value:

| Step | Empty value |
|---|---|
| Robust z, guide and gene medians, gene p values | left out for that feature; the cell still counts |
| Export | empty field |
| TVN profiles, classifier | the median of the feature |

`ops_drop_nonfinite_rows` (off by default) drops a cell with more than 1 % empty features.

### Wells with two rules

`aggregate` and the TVN profiles compare how the wells treated the rim and refuse a mixture, as they already refuse two feature definitions. The check leaves out wells without a shifted channel, and it is skipped when no pooled feature belongs to a shifted channel.

### Cells at field seams

- A rescue that runs again removes its per-field tables (`phenotype_rescue/site-<n>.parquet`) of fields into which it moves no cell any more. When no cell is left to rescue, the table of the rescued cells is removed too.
- `spacr store recompute-features` passes over such a table from an earlier version. A table that holds only some cells of the well is still refused.
- `ph_ownership` stops before it writes a table when a cell is rescued twice, or rescued and refused. Versions before 1.6.0.4 could write such a cell: `owner_status` was `rescued` and `rescue_failed` was filled in.

### Robust z with nullable columns

`gene_measurement_compare.robust_z_to_controls` turns nullable columns into float64 with NaN before it computes. A nullable column with an empty value gave a table of objects before, with a warning of pandas.

### Page on PyPI and README

The description of the package is built from `README.rst` when the package is built, with some sections left out.

The version on the cover picture was still 1.6.0.0. The picture is drawn again, and a test compares it with the version of the package.
