# Item 1111: audit of the Hugging Face example datasets and tutorial example projects

AUDIT ONLY. Nothing on Hugging Face and no tutorial example project was
changed, uploaded or created for this list. Tutorials and translations are on
hold. Sizes are the `bytes` that `spacr/example_archives.py`
(`EXAMPLE_SETS`, nightly `c891474b91`) records for each archive. The
tutorial example projects are built from these same sets.

Conversion targets, as for the in-repo fixtures (`1111_fixture_audit.md`):
processed fields go to `fov.ome.zarr` (OME-Zarr 0.6, masks as labels)
through `spacr migrate` (`spacr.project_migrate.migrate_project`), tables go
to the spaCR store (`spacr store migrate`, `spacr.store.migrate_sqlite`), and
crops go to `crops.ome.zarr` through the crop conversion of
`spacr.ome_zarr_convert`. Raw vendor inputs stay raw where a tutorial or test
teaches ingest.

| Set (`key`) | Repo | Size | What it holds | Would convert | Stays raw |
|---|---|---|---|---|---|
| import | `spacr-example-import` | 284 MB | 2 wells x 2 fields x 3 channels in 22 formats and naming conventions | nothing | all of it: it exists to exercise ingest (formats and file names) |
| mask | `toxo_mito` | 400 MB | one raw toxo_mito plate + settings | nothing (input of Make Masks) | raw TIFF plate: the Mask tutorial starts from originals |
| measure | `spacr-example-measure` | 390 MB | 16 `merged/*.npy` fields over 4 wells, as a Mask run left them (`expands_npz`) | `merged/*.npy` -> `fov.ome.zarr` with labels (`spacr migrate`); the largest win | none |
| annotate | `spacr-example-annotate` | 280 MB | 2,341 single-cell PNG crops, `measurements.db`, 88 labels | `measurements.db` -> store; crops -> `crops.ome.zarr` (PNG view kept for legacy readers if Annotate still needs it) | none |
| replication | `spacr-example-replication` | 168 MB | 11,416 parasites, `measurements.db`, settings | `measurements.db` -> store | none |
| recruitment | `spacr-example-recruitment` | 147 MB | 12 control wells, `measurements.db`, settings | `measurements.db` -> store | none |
| host_pathogen | `spacr-example-host-pathogen` | 114 MB | 2 real fields (`merged/*.npy` + plane layout), `measurements.db` | merged -> `fov.ome.zarr`; db -> store | none |
| invasion | `spacr-example-invasion` | 107 MB | synthetic, segmented and measured: `measurements.db` (+ masks) | db -> store; masks -> labels in `fov.ome.zarr` | none |
| stitch | `spacr-example-stitch` | 197 MB | 3 x 3 overlapping 10X tiles (`tiles/*.tif`), manifest | nothing | raw tiles: the Align and Stitch input |
| ops | `spacr-example-ops` | 394 MB | 2 fields, 11 sequencing cycles (`sequencing/c*/*.tif`), library | nothing | raw cycles: the OPS ingest input |
| ops_e2e | `spacr-example-ops-e2e` (pinned `OPS_E2E_REVISION` b2e1b09f) | 194 MB core / 1.25 GB full | Funk 2022 A1 tiles + `reference/` parquet tables (pre-L6 era) | `reference/**/*.parquet` -> one store, like the in-repo L6 references; needs a NEW pinned revision and an identity proof like `tools/convert_test_fixtures_1111.py verify`; the pre-L6 reader in `tests/test_ops_e2e_testdata.py` (`_reference_frame`) would then read the store too | raw tiles (ingest) |
| dose | `spacr-example-dose` | 0.3 MB | LINCS plate CSV + results CSVs | nothing (well-level CSV results, not object tables) | n/a |
| control_chart | `spacr-example-control-chart` | 1.6 MB | 9,131 well rows CSV | nothing (well-level CSV) | n/a |
| hit | `spacr-example-hit` | 28 MB | 2,608 cells in 30 wells, `measurements.db`, `hit.json` | db -> store | none |
| reads | `spacr-example-reads` | 27 MB | first 100k reads of 8 FASTQ files | nothing | FASTQ: the Map Barcodes input |
| tem | `spacr-example-tem` | 32 MB | 10 TEM TIFF + ground-truth mask TIFF | ground-truth masks could go to `fov.ome.zarr` labels next to the images | the micrographs (Make Masks ingest of TEM TIFF) |
| fibsem | `spacr-example-fibsem` | 25 MB | 128 x 256 x 256 volume TIFF + 3-D labels TIFF | the same, with `z,y,x` labels | the volume (ingest) |
| timelapse_yeast | `spacr-example-timelapse-yeast` | 70 MB | frames + masks in every frame + lineage | masks -> `t,y,x` labels in `fov.ome.zarr` | frames, if the tutorial teaches timelapse import |
| timelapse_bacteria | `spacr-example-timelapse-bacteria` | 56 MB | as above | as above | as above |
| timelapse_mammalian | `spacr-example-timelapse-mammalian` | 78 MB | as above (built from the CTC layout that `tests/data/708_t98g_division_crop` crops) | as above | as above |

Training-data repos (`toxoplasma-plaque-dataset`,
`toxoplasma-plaque-well-detector-dataset`, `toxoplasma-pv-segmentation-dataset`
(and `-r7`), `live-cell-segmentation-dataset`, the three `cross-channel-*`
sets and `community_toxoplasma_datasets`) are image + mask pairs for model
training. Their sizes are not recorded in the repository. They would convert
to `fov.ome.zarr` with labels only once the trainers read that format. They
are outside the test and example scope of item 1111.

Rough total that would convert (example sets only): about 1.3 GB of processed
images, databases and crops (measure, annotate, replication, recruitment,
host_pathogen, invasion, hit), plus the masks of tem, fibsem and the three
timelapse sets (about 0.25 GB) and the ops_e2e references (a few MB).
