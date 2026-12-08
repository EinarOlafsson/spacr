# Item 1193: data spec for the plate B training well

What Home produces for the residual encoder (item 1193, signed 2026-12-07)
and carries to the WS (work station) by SSD (solid-state drive). Plate B
(LaC024B) is TRAINING; plate A (LaC024A) stays held out and is not part of
this delivery. Nothing here reads a gene, guide, barcode or control call to
choose, order or transform a cell.

Well: **LaC024B, A2** (864,236 genotyped cells, 0 missing tiles, as
recorded on Home). Training is label-free, so it takes **every owned cell
of the well, genotyped or not** (see section 3 for which table holds them).

## 1. What arrives on the SSD

```
1193_LaC024B_A2/
  MANIFEST.sha256              sha256 of every file below (sha256sum format, paths relative to this folder)
  manifest.json                counts, settings, spaCR commit, column counts, clean record summary
  train/                       the ONLY folder training code opens
    crops/                     the crop root (ops_merged_root) as spaCR wrote it
      crops.ome.zarr/plate=<P>/well=A2/cell/...   pools + CROPS_DONE.json
    crop_index.parquet         one row per crop, identity-free columns only
    features.parquet           one row per cell: join key, nuisance columns, ALL cleaned features
    feature_columns.txt        the cleaned feature column names, one per line, in file order
    excluded_feature_columns.txt   feature-like columns left out by the identity patterns (expected empty)
    clean_record.json          the record of spacr.ops_tvn.clean_cell_features
  eval_keys/                   EVALUATION ONLY; training code never opens it (enforced by a test)
    keys.parquet               object_key -> every identity column (gene, guide, barcode, control status...)
```

`<P>` is the plate name of the Home run (for example `20200202_6W-LaC024B`).

## 2. Crops

| Property | Value |
|---|---|
| Cells | every owned cell of A2 (`ops_crop_control_fraction = 1.0`, `ops_crop_per_guide = None`): no genotype is read to choose a cell |
| Size | 96 x 96 px square centred on the cell (`ops_crop_size = 96`, `crop_margin_px = None`) |
| Channels, in order | `DAPI, GFP, A594, AF750` (`ops_crop_channels`; the Funk phenotype channels of `ops_ph_channels`). Stains as the model names them (`spacr.channel_models.DATASET_STAINS["ops"]`): DNA, tubulin, gamma-H2AX, actin |
| dtype | uint16, raw camera counts after the run flat field (`ops_crop_flatfield = True`, as the phenotype features were measured; `ops_crop_flat_mean_one = False`) |
| Normalisation at cut time | none. Intensity mapping happens in training (`prepare_batch`) |
| Mask | stored (`ops_crop_masks = True`), uint8 cell and nucleus mask, so own-cell (neighbours zeroed) crops can be read with `spacr.crop_store.read_crops(..., context=False)` |
| Pixels written | yes (`save_png = True` with `ops_crop_image_format = "ome-zarr"`): pools, not streamed rows, because the WS has no `fov.ome.zarr` of plate B |
| Layout | `spacr.crops.cut_project_crops` (item 1187c) through `spacr.crop_store.CropPoolWriter`: `<crop root>/crops.ome.zarr/plate=<P>/well=A2/cell/`, 4,096 crops per pool shard, `CROPS_DONE.json` with the options |

**Crop index** (`train/crop_index.parquet`). The project crop-index rows of
A2 (`spacr.crop_store.CROP_COLUMNS` + `INDEX_EXTRA_COLUMNS` and the OPS record
keys), with the pool columns under their reader names (`crop_store`,
`crop_index`, not the store names `pool_store`, `pool_index`), so the rows go
straight into `spacr.crop_store.read_crops(<SSD>/train/crops, rows)`. Pool
paths are relative to the crop root. Dropped from this file and moved to
`eval_keys/keys.parquet`: `object_id` (the sequencing object, the door to the
barcode table), `reason` (`linked` or `random`: whether the cell linked to a
sequencing object) and every column matching the identity patterns (section 5).

**Join.** `object_key` (int64, `spacr.ops_run_infra.integer_cell_key(row,
column, site, label)`, the key every spaCR table joins on) joins the crop
index, `features.parquet` and `keys.parquet`. `crop_key` (text,
`<plate>_<row>_<column>_<site>_<label>` style, the OPS `prcfo`) is kept in the
crop index as a second, human-readable key.

## 3. Feature rows

**Source table.** The project store `cell` table of A2
(`spacr.ops_tvn.store_well_parts(project, "cell", ["A2"])`), which holds
every owned cell, genotyped or not. The 38 GB profile input table
(`ops_profile_cells`, the per-well table with `gene` and `sgRNA`) holds only
the 864,236 genotyped cells, because the profile loader requires those two
columns. If the store `cell` table of A2 is not on Home, the export reads
the 38 GB table instead and `manifest.json` says
`"cell_universe": "genotyped_only"`; otherwise it says `"all_owned"`.
Expected rows: about 1.3 M with all owned cells (LaC024E/F wells held
1.24-1.47 M nuclei), 864,236 with genotyped cells only.

**Streaming.** The table is never loaded whole. The export reads it with
`pyarrow` `iter_batches` (65,536 rows a batch, only the columns asked for),
writes the features as float32 to a `.npy` memory map on local scratch, runs
the clean on that memory map, and writes the Parquet files one row block at a
time through `spacr.tabular.write_parquet_batches`. Peak memory is the clean
budget (8 GB, `spacr.ops_tvn.CLEAN_MEMORY_DEFAULT_GB`) plus one batch.

**Columns of `train/features.parquet`:**

| Group | Columns | Type |
|---|---|---|
| Join key | `object_key` | int64 |
| Where | `plate`, `well`, `site`, `label` (the store tables hold `fieldID` and `object_label`: `site` is the store's integer field, `spacr.store._field_numbers` of `fieldID` (`'f3'` -> 3, the writer-derived `field`), `label` is `object_label`, item 1193g; the integers `object_key` is made of and the crop index's `site` and `label`, so `held_out_fields` and the `object_key` join agree) | string, string, int64, int64 |
| Position (nuisance, arm (a) and controls) | every column of the table whose name contains `centroid` (for example `nucleus_centroid_y`, `nucleus_centroid_x`, `cell_centroid_y`, `cell_centroid_x`) | float64 |
| Field size | `field_height`, `field_width` in pixels, constant per well, written in `manifest.json` (distance to the field edge is computed on the WS from them) | - |
| Focus | every column whose name contains `focus` (copied if the table has one; otherwise the WS computes a per-field DAPI focus from the crops, label-free) | float64 |
| Features | ALL cleaned feature columns, in `feature_columns.txt` order | float32 |

**Which features: ALL of them, after spaCR's standard clean.** The candidate
columns are `spacr.ops_tvn.store_feature_columns` of the store `cell`,
`nucleus` AND `cytoplasm` tables of A2 (item 1193e; `cell` alone gave 921
candidates where the profile path has about 2,700): the columns of
`spacr.ops_engine._ph_feature_columns` (compartment-prefixed `nucleus_`,
`cell_`, `cytoplasm_`, no centroid, bbox, coords, orientation, label or
cell-cycle call) whose Parquet type is floating. The `nucleus` and
`cytoplasm` rows are joined to the `cell` rows on `object_key` as the store's
`cell_nucleus` view joins them (each table adds only names `cell` lacks; the
first row of a key held twice; a cell without a row gets NaN, counted in
`manifest.json` `joined_tables`), streamed into the same memory map, so the
names are the profile path's names (the per-cell table carries the same
prefixed columns) and all columns are cleaned together. The nucleus
table's `nucleus_centroid_y` and `nucleus_centroid_x` join the position
columns. On the WS LaC024A A1 store (same four-channel panel as plate B,
`ws-seam-run/f243`) the three tables give 921 + 933 + 883 = 2,737
candidates, none an identity column; the A2 export should show the same
2,737 before the clean (`feature_candidates_per_table` in `manifest.json`).
**float32, and values it cannot hold (item 1193f).** The training file
stores the features as float32 (the table above). The store keeps most
feature columns as float16 and a few as float32 or float64 (on the LaC024A
store `cell_zernike_0` and `nucleus_zernike_0` are float64), and every float16
or float32 value fits float32, so float32 is kept: no float16 in the
training file, whose range (65,504) the features exceed. A finite float64
value beyond the float32 range (about 3.4e38) used to become an infinite
value in the cast (numpy "RuntimeWarning: overflow encountered in cast", the
warning of the Home A2 run) and then NaN, without a word. It is now written
as NaN directly, the profile path's result for it
(`stream_store_wells` casts to float32 and `nonfinite_to_nan` makes the
infinite value NaN), and reported: `manifest.json`
`out_of_float32_range` gives the column, the count and the largest absolute
value, and the export logs and prints them. With `--out-of-range refuse`
(`out_of_range="refuse"`) the export stops instead, naming them. Clipping to
the float32 maximum is not offered: the s13c clean takes the SD of a column
in float32, which a value at the float32 maximum makes infinite, so the
whole column would be dropped.
`--cell-table` (the genotyped-only fallback) already holds every
compartment and is read alone. Minus any identity column (section 5), they
go through **`spacr.ops_tvn.clean_cell_features(values, columns=...,
rule="s13c", max_nan=spacr.ops_tvn.CLEAN_MAX_NAN (0.05),
column_block="auto", memory_gb=8)`** over all cells of the well, with
infinite values first written as NaN (as the profile path does,
`nonfinite_to_nan=True`): a column with 5 % or more missing values is
dropped, other gaps take the column median, constant columns are dropped.
This is the clean of the plate-scope profile path
(`ops_profile_clean_scope = "plate"`, Paper's s13c script), which kept 2,701
columns on plate A in the s48 parity check; about 2,000-2,900 are expected
here. No hand-picked or pre-reduced subset: every column the clean keeps is
written, and its name is in `feature_columns.txt`. `clean_record.json` holds
`columns_in`, `columns_kept`, `dropped_missing`, `dropped_constant` and the
rule.

**The clean and every step of the export are label-free (checked
2026-12-07).** `clean_cell_features` takes only the feature matrices (no
labels, no metadata argument). It calls only label-free helpers:
`_paged`, `_phase`, `clean_column_width`, `_stack_columns`,
`numpy.nanmedian` and a per-column SD. Its rule `s13c` is: a column is
dropped when 5 % or more of ALL cells miss it, gaps take the median of ALL
cells, and a column is dropped when its SD over ALL cells is 0. No
non-targeting-referenced scaling, no control-based column filter and no
guide-level step is in it. The control- and guide-dependent steps of the
profile path come AFTER the clean, in `cells_to_profiles`: TVN on control
cells, `nt_pseudo_genes`, guide-level TVN and the feature selection of item
1183. The export does not call any of them. The export adds no
normalisation of its own: it writes infinite values as NaN and then runs
the clean. The standardisation and the per-block PCA of training are fitted on
all training cells (`spacr.architecture_training.FeaturePreprocessor`),
again without labels. A test
(`tests/test_residual_encoder_1193.py::test_export_training_features_do_not_depend_on_labels`)
exports the same synthetic cell table three times: with gene, guide,
barcode and control columns, with those columns shuffled, and without
them. It checks that `train/features.parquet` is identical in all three.
The one label-dependent choice that remains is which cells are in the
table. With the store `cell` table that is every owned cell. With the
genotyped-only fallback it is the cells with a barcode call (whether a
cell was called, never which gene), and `manifest.json` records it.

## 4. Evaluation keys (`eval_keys/keys.parquet`)

`object_key` plus every column of the source table that matches the identity
patterns (gene, guide or sgRNA, barcode and its quality and read counts,
mapped guide, control or nontargeting flags) and, from the crop index,
`object_id` and `reason`. Stored in its own folder. The training data loader
(`spacr.architecture_training.load_training_frame`) refuses any path under
`eval_keys/` or named `keys.parquet`, and refuses any frame holding an
identity column; a test checks both.

## 5. Identity patterns (excluded from everything under `train/`)

A column is an identity column (`spacr.architecture_training.identity_columns`,
item 1193d) when one of the WHOLE WORDS of its name is an identity word. The
name is split at `_`, `.`, `-`, `/` and spaces and at camel-case humps; each
piece is also kept whole (`sgRNA` gives `sgrna`) and neighbouring words are
also joined (`non_targeting` gives `nontargeting`). The words
(`IDENTITY_WORDS`):

```
gene(s) guide(s) sgrna(s) grna barcode(s) perturb perturbed perturbation(s)
control(s) nontargeting nt target(s) targeted targeting mapped library umi(s)
read(s) sequence(s) sequenced sequencing peak(s) fitness essential essentiality
```

plus `q` as the first word (`Q_min`, `IDENTITY_LEADING_WORDS`) and the known
columns matched whole (`IDENTITY_COLUMNS`): `gene`, `gene_symbol`,
`gene_symbol_0`, `gene_id`, `sgrna`, `sgrna_0`, `guide`, `barcode`,
`cell_barcode_0`, `is_control`, `control_type`, `nontargeting`, `object_id`,
`ops_object_id`, `reason`. A word INSIDE a word does not count: the
substring patterns used before item 1193d dropped the 36
`*_homogeneity_distance_{2,4,8}` texture features of the cell, nucleus and
cytoplasm tables ("gene" inside "homogeneity"); they are features and are
kept. `sbs_` names are kept too.

These are applied to the feature candidates too. No phenotype feature of
the spaCR OPS profile is expected to match (the profile features are
intensity, texture, shape and neighbour measurements of the phenotype
channels); any that does is left out and listed in
`excluded_feature_columns.txt`, and the count is in `manifest.json`.

## 6. Sizes

| File | Per cell | 1.3 M cells (all owned) | 864,236 cells (genotyped only) |
|---|---|---|---|
| crop pixels, 96 x 96 x 4 x uint16 | 73.7 KB | 96 GB | 64 GB |
| crop masks, 96 x 96 x uint8 | 9.2 KB | 12 GB | 8 GB |
| features, about 2,700 x float32 | 10.8 KB | 14 GB | 9.3 GB |
| crop index, keys, manifest | < 0.5 KB | < 1 GB | < 0.5 GB |
| **total, before compression** | | **about 123 GB** | **about 82 GB** |

The crop pools and the Parquet files are compressed, so the SSD copy is
smaller; the figures above are the upper bound. On the WS everything goes to
`/media/carruthers/mnt2/spacr/1193/` (mnt2 scratch, 2.7 TB free), not the NAS.

## 7. Commands Home runs

`$PROJECT` is the Home OPS run folder of plate B (`dst_root`), `$WORK` a
local scratch folder with 150 GB free, `$SSD` the mounted SSD. Steps 0 to 2
need the 1187d/1193c commit on nightly (`spacr relocate-record`, `spacr crops
--settings`, the export's `--crop-out`; pull first).

**Step 0: record the well move** (item 1187d). The Home well mover put the
A2 cell table and `A2/phenotype_masks` on the NAS; `fov.ome.zarr` and
`measurements/` stayed in `$PROJECT`. Record the move once, so every reader
of the cut finds the moved files (the first line is a dry run that prints
`$PROJECT/A2.relocated.json` and what it would hold):

```bash
python tools/backfill_relocation_records.py "$PROJECT" /nas_mnt/data/bmc_reanalysis/funk_plateB
python tools/backfill_relocation_records.py "$PROJECT" /nas_mnt/data/bmc_reanalysis/funk_plateB --apply
```

New moves call `spacr relocate-record "$PROJECT" --well A2 --root DST --mode
plate --files N --bytes B --verified-at T` themselves.

**Step 1: cut the crops** (every owned cell, pixels and masks, 96 px), as a
scratch cut under the delivery (`--out`, item 1187c), so the crops AND their
own crop index (`<out>/measurements`) are delivered together and the project
store is not written. The plate B run folder has no `ops_run_record.json`,
so the OPS settings of the run come from a settings file (JSON, YAML or CSV);
the cut refuses, naming the record and `--settings`, when neither exists.
Write `$WORK/1193_crop_settings.json` with the run's OPS settings plus:

```json
{"ops_crop_per_guide": null, "ops_crop_control_fraction": 1.0,
 "ops_crop_size": 96, "crop_margin_px": null,
 "ops_crop_channels": "DAPI,GFP,A594,AF750", "ops_crop_masks": true,
 "ops_crop_flatfield": true, "ops_crop_flat_mean_one": false,
 "ops_crop_image_format": "ome-zarr", "save_png": true}
```

then cut:

```bash
spacr crops "$PROJECT" --wells A2 --settings "$WORK/1193_crop_settings.json" \
    --out "$WORK/1193_LaC024B_A2/train/crops"
```

It prints `A2: <n> crops`; the well's `CROPS_DONE.json` records the
`cut_id` and `index_sha256` of the index it wrote.

**Step 2: export features, crop index, keys, manifest and checksums:**

```bash
python tools/export_1193_training_well.py "$PROJECT" "$WORK/1193_LaC024B_A2" \
    --well A2 --crop-out "$WORK/1193_LaC024B_A2/train/crops" \
    --scratch "$WORK/1193_scratch" --memory-gb 8 \
    --field-height <phenotype field height, px> --field-width <phenotype field width, px>
```

It reads the crop index of the cut itself (`--crop-out`, item 1193c), never
the project store's (which on Home still holds an older A2 cut), and refuses
unless that index is the one the cut recorded in `CROPS_DONE.json`. It
writes everything under `train/` and `eval_keys/` except the crops,
`manifest.json` (with `crop_cut`: `cut_id`, `index_sha256`) and
`MANIFEST.sha256`, and prints the cell counts (feature rows, crop rows,
joined rows) and the kept feature count. Add
`--cell-table <path to the 38 GB table>` only if the store `cell` table of A2
is missing (the genotyped-only fallback of section 3).

**Step 3: copy and verify:**

```bash
rsync -a "$WORK/1193_LaC024B_A2" "$SSD/"
(cd "$SSD/1193_LaC024B_A2" && sha256sum -c --quiet MANIFEST.sha256) && echo VERIFIED
```

The WS runs the same `sha256sum -c` after copying to mnt2.

## 8. What the WS checks on arrival

- `sha256sum -c MANIFEST.sha256` passes;
- `features.parquet` rows = `crop_index.parquet` rows = the `object_key`
  join, or the difference is listed in `manifest.json` (`unjoined_features`,
  `unjoined_crops`);
- no column under `train/` matches the identity patterns (the loader refuses
  otherwise);
- the column count equals the lines of `feature_columns.txt`.
