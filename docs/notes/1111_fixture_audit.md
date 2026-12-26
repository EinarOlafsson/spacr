# Item 1111: audit of the test fixtures in `tests/data`

Scope: the `tests/` fixtures of the repository and in-repo end-to-end references
only. Hugging Face datasets and tutorial example projects are listed in
`1111_external_datasets_audit.md` (audit only; nothing there was changed).

Base: nightly `c891474b91`. Every tracked file under `tests/data` is in one
of the classes below.

- **CONVERTED**: a processed or expected output, now in a spaCR format,
  written by the spaCR writers.
- **RAW, ingest**: an input a test reads to exercise an importer or reader.
  It stays in its original format, because the test is about that format.
- **KEEP, not image/table data**: settings, text, contract files, golden
  return values of functions, and source code. These are not images or
  measurement tables, so no OME-Zarr or store form applies.

## Converted

| Old file | New fixture | Writer | Test that reads it |
|---|---|---|---|
| `lineage_cil10524/bud_excerpt.npz` (imc1 uint16 8x48x48, labels int32 8x48x48, first_frame 2) | `lineage_cil10524/fov.ome.zarr`: OME-Zarr 0.6 plate `CIL10524`, field `A01`/1, image axes `t,y,x`, labels `labels/parasite` (`t,y,x`), `first_frame` as a `spacr` root attribute | `spacr.image_store.PlateWriter` (`store_path=`, `ngff_version="0.6"`) | `tests/test_lineage_division_rules_f537.py::test_cil_movie_bud_signal_is_high_in_a_budding_mother` (reads with `image_store.read_image` / `read_labels`) |
| `ops_e2e_l6/ops_objects.parquet` (5028 x 13) | table `ops_objects` of the spaCR store `ops_e2e_l6/` | `spacr.store.write_table` (`sort_by=()`, no narrowing) + `spacr.store.register` | `tests/test_ops_e2e_testdata.py` (`_reference_frame`, L6 era) |
| `ops_e2e_l6/ops_barcodes.parquet` (12256 x 11) | table `ops_barcodes` of the same store | same | same |
| `ops_e2e_l6/ops_phenotype_cells_A1.parquet` (490 x 411) | table `ops_phenotype_cells` of the same store | same | same |

The conversion is `tools/convert_test_fixtures_1111.py convert`. No new
conversion code was needed: it only calls `PlateWriter.write_field` and
`store.write_table`/`register`. `tools/build_ops_e2e_reference.py --l6` now
writes the L6 references into the store too (`_write_l6_table`), so a
rebuild keeps the new format.

The store is read with `store.open(..., verify="full")`. A git checkout
changes file mtimes but never the bytes, and the default quick check compares
mtimes, so the full check is used. It compares every file with its registered
sha256 instead.

**Identity proof.** `python tools/convert_test_fixtures_1111.py verify`
takes the old files from git (`c891474b91`) and reads the new fixtures through the
spaCR readers. It compares dtypes, shapes and every value of both arrays and
`first_frame`, and it compares all three tables column by column (dtype and
exact values, rows in their original order). Output on the branch:

```
ops_e2e_l6/ops_objects: 5028 rows x 13 columns compared
ops_e2e_l6/ops_barcodes: 12256 rows x 11 columns compared
ops_e2e_l6/ops_phenotype_cells: 490 rows x 411 columns compared
bud_excerpt: imc1 (8, 48, 48) uint16, labels (8, 48, 48) int32, first_frame 2 compared
6 fixtures checked against c891474b91: 0 differences
```

The one change is column order: the store puts its partition columns
`plate` and `well` last. Every comparison in `test_ops_e2e_testdata.py` goes
by column name.

**Re-pinning the e2e references.** The L6 references hold the same bytes of
data as before, as the proof above shows. Their counts in `PROVENANCE_l6.json`
(5028 / 12256 / 490) still hold, and `tests/test_fixture_formats_1111.py`
checks them offline. The opt-in OPS e2e runs (`SPACR_OPS_E2E_SEGMENT=1`,
`SPACR_OPS_E2E_FULL=1`, which take hours) were NOT run for this item. They
read the same values through the store, so no reference values had to be
re-pinned. Run them once on the next scheduled e2e pass to confirm the new
reader route end to end.

## Kept raw: ingest inputs (exception list)

| Fixture | Format | Test that needs the raw format | Why it stays raw |
|---|---|---|---|
| `watch_vendor_f548/zeiss_czi/two_scenes_tc.czi`, `two_scenes_tzc.czi` | Zeiss CZI | `test_watch_vendor_formats_f548.py`, `test_watch_vendor_voxel_f548.py`, `test_web_mask_vendor_uploads_n698.py`, `test_import_example_round_trip.py`, `qt/test_make_masks_shared_readers.py`, `qt/test_import_test_data_chooser.py`, `qt/test_import_demo_completion.py` | CZI reader, scenes, T/Z/C axes and voxel size |
| `watch_vendor_f548/leica_lif/PR2729_frameOrderCombinedScanTypes.lif` | Leica LIF | `test_watch_vendor_formats_f548.py`, `test_watch_vendor_voxel_f548.py`, `qt/test_make_masks_shared_readers.py` | LIF reader and frame order |
| `watch_vendor_f548/micromanager_2_0/Pos0/img_channel00{0,1}_position000_time00000000{0,1}_z000.tif` (4) | Micro-Manager 2.0 TIFF + names | `test_watch_vendor_formats_f548.py` | Micro-Manager file-name layout |
| `watch_vendor_f548/ome_companion/multifile.companion.ome` + `multifile-Z1..Z5.ome.tiff` (5) | OME-TIFF + companion OME-XML | `test_watch_vendor_formats_f548.py`, `test_cov_ci3_core_vendor_describe.py` | multi-file OME-TIFF reader |
| `watch_vendor_f548/ome_plate_companion/hcs.companion.ome` + `well-{A2,B1,B3,C2,C2-2}.ome.tiff` (5) | OME-TIFF HCS companion | `test_watch_vendor_formats_f548.py` | HCS plate companion reader |
| `708_t98g_division_crop/t000..t013.tif` (14) + `man_track000..013.tif` (14) + `lineage.csv` | Cell Tracking Challenge layout (TIFF frames, uint16 track-ID masks, lineage table) | `qt/test_708_time_real_t98g_division.py` | `tools/build_timelapse_example_datasets.py` ingests the published CTC layout; the test runs that builder |
| `yokogawa_cq1/*.xml` (4) | Yokogawa CQ1 metadata | `test_yokogawa.py`, `test_overview_cq1_metadata.py`, `test_originals_and_plates_0aj.py` | vendor metadata parser |
| `cellprofiler/example.cppipe` | CellProfiler pipeline | `test_cellprofiler_*` | external pipeline import |
| `vvvv/*.vl` (3) | vvvv gamma patches | `test_685_vvvv_*`, `test_mask_engine_divide_and_vvvv.py` | vvvv export and import |

This accounts for all 42 TIFF, 2 CZI and 1 LIF files: 14 vendor TIFF/OME-TIFF
plus 28 CTC TIFF.

## Kept: golden return values, references, settings and contracts

These are not processed images or project measurement tables. Each holds
the exact return value of a function, or the expected output of an analysis,
which a test compares with `check_exact` or byte equality. Putting them into
a project store would add a writer and reader between the function and its
golden value, and that layer would be under test too. So they stay as they
are.

| Fixture | What it is | Test |
|---|---|---|
| `crops_1076/crops_1076_{ex,syn,shard}.npz` + `golden_cases.py`, `shard_cases.py` | golden byte-equality return values of 12 crop callers (pixels, masks, boxes, PNG bytes, npy), keyed by caller/case/label. These are not one crop set: `crop.ome.zarr` would store only the `cut_crops` part, so the other callers would lose their reference | `test_crop_cutter_1076.py`, `test_crop_consumers_1076_ab.py`, `test_stream_dataset_1076_s3c.py`, `test_annotation_sets_1076_s3de.py`, `test_cropset_verdict_1099.py` |
| `one_decode_1108/*.pkl` (27) and `*.csv` (13) | frozen DataFrame/Series returns of the decode core (dtype-exact `assert_frame_equal`) | `test_one_decode_1108.py` |
| `lineage_cil10524/tracks.csv`, `division_labels.csv` | tracker CSV (the format the tracker writes and `_run_lineage_step` reads) and curated labels | `test_lineage_division_rules_f537.py` |
| `recruitment_eval_899/*.csv` | features CSV input of the ML eval route, settings, reference metrics | `test_recruitment_classifier_eval_899.py` |
| `ml_two_class_reference/*.csv` (5) | reference scores and metrics | `test_multiclass_ml_scores.py` |
| `division_onsets_901/*.csv` | per-frame effects and reference onsets | `test_division_onsets_901.py` |
| `vacuole_titration_898/*.csv` | reference values and plate map | `test_vacuole_replication_titration_898.py` |
| `plaque_growth/control_areas.csv`, `reference.json` | reference growth curve | `test_plaque_growth.py` |
| `a1_interphase_histograms_1097.csv` | reference histograms | `test_dna_gate_1097.py` |
| `real_measurement_columns.tsv` | column-name list of a real measurements.db | `test_feature_dict_search.py`, `real_schema_measurements_db.py` |
| `ops_pairs_948_fixture.json`, `ops_stage5_928_929_fixture.json`, `ops_placement_v1.json` | small JSON inputs and references | `test_ops_pairs_consensus_948.py`, `test_ops_consensus_bench_928_929.py`, `test_stitch_core_936_940.py` |
| `plaque_v6_reference_normalize.py`, `text_fit_known_offenders.json` | code reference, UI text list | `test_plaque_well_resize.py`, `test_746_no_text_is_cut_off_anywhere.py` |
| `release_contracts/` (200 JSON, 3 JSON.gz, 1 txt) | API and caption release contracts | the `*_api_hooks.py` and i18n tests |
| `ops_e2e_l6/PROVENANCE_l6.json`, `lineage_cil10524/PROVENANCE.txt`, licences and READMEs | provenance and licences | none (documentation) |

## Tests affected

| Test file | Nightly `c891474b91` | Branch |
|---|---|---|
| `tests/test_lineage_division_rules_f537.py` + `tests/test_ops_e2e_testdata.py` | 26 passed, 6 skipped | 26 passed, 6 skipped |
| `tests/test_fixture_formats_1111.py` (new) | n/a | 4 passed |

The 6 skips are the opt-in OPS e2e segment and full-tier runs, on both sides.
