# Output-identity ratchet

Optical pooled screen (OPS) plates are run on one commit, the plate SHA. Every
later commit up to the release reproduces the outputs of that commit exactly,
so the release can be cited for plates run earlier. `tools/output_identity.py`
runs a small real-data fixture and compares its outputs with a recorded
reference.

## Commands

```
python tools/output_identity.py record --fixture DIR --out REF
python tools/output_identity.py check --fixture DIR --ref REF
```

Both run `python -m spacr.cli ops` with the fixture's `settings.json`.
`record` stores the outputs and the commit, and refuses a tree with
uncommitted changes in `spacr/`. `check` runs the fixture again, prints each
difference by table and column with its count and first rows, and exits with 0
(identical), 1 (different), 2 (the fixture, the reference or the run failed)
or 3 (the run is invalid, see "Tile batch"). `--run-dir` keeps the pipeline run. Without it, the logs and
settings of a failed run are copied to a folder that the error names.

The pipeline runs in two calls: the phases up to the masks, then every phase
of the settings. `check
--reuse-masks` starts from the masks in the reference and checks the phases
after segmentation. A change to segmentation, to image reading or composing,
to the mask stores or to a package version requires the check without
`--reuse-masks`. spaCR reuses a sequencing window only for the same spaCR
version, tile path and tile modification time, so a moved or copied fixture is
segmented again.

`tests/test_output_identity_ratchet.py` runs `check` when the fixture and the
reference exist, and skips otherwise. Their folders are set by
`SPACR_OUTPUT_IDENTITY_FIXTURE` and `SPACR_OUTPUT_IDENTITY_REF`; the defaults
are `A1_v2` and `ref_current` in
`/media/carruthers/mnt2/spacr/fixtures/output_identity`. The fixture and the
references are not in the git repository.

The reference is recorded and checked on a graphics card. On the CPU the masks
differ, and the check then reports thousands of differences that say nothing
about the code.

The current reference was recorded on 83af31eacd (version 1.6.0.6). It differs
from the one before in 219 values of two rescued cells: since item 1253 they
are measured among all cells around them. The list and the reason are in
`WHY_IT_DIFFERS.md` beside the reference, and the old reference is kept.

## Settings of an older schema

A landing that changes a default raises the settings schema. When the fixture's
`settings.json` is stamped with an older schema than the code, the run is made
with `ops_replay_old_settings` True, and the command prints the stamp and the
schema of the code. The check then tests that a settings file of the plate
version still gives the outputs of the plate version. `reference.json` stores
the stamp under `replayed_schema`; it is empty when nothing was replayed.

## Comparison

- Integers, strings and label images are equal. Floats are equal in every bit;
  NaN equals NaN in the same place. A changed column type is a difference.
- Rows are sorted on the keys in `KEYS` before they are compared. A table
  without an entry is sorted on all its columns.
- A table, column, row or array that is missing from the new run is a
  difference, and so is a new row.
- A table, column or array that only the new run has is an addition. The check
  lists additions and exits with 0: `identical, N additions`.
- Every column of every table in the run's spaCR store is compared, and every
  Parquet and CSV file beside the store (`file__<path>`). JSON reports are not
  compared, because they hold times and paths.
- Label images are stored whole, and so are the arrays of `decode_cache.zarr`:
  the reads, their intensities and owners, and the base calls. The default
  decode writes no `ops_reads` table. Other Zarr arrays are stored as shape,
  type and md5 in the table `zarr_arrays`.

## Tile batch

The masks depend on the number of tiles that pass through the network
together. `settings.json` fixes it with `mask_eval_batch_size` (8, as on the
plates). The GPU memory governor can run a call with fewer tiles when the card
is full. Both commands record the batch of every segmentation call under
`segmentation` in `reference.json`, with the batches that spaCR stores in
`provenance.tile_batch` of `ops_report.json` (item 1217) when they are there. When a call ran below the fixed batch or
fell back to the CPU, or when spaCR stopped because the fixed batch did not
fit, the result is `invalid, GPU was short of memory` with
exit code 3: no reference is written, and a check is neither a pass nor a
failure. The test skips with that message. The runs reserve GPU memory with
`sched run --vram 10`.

## Rule for landings

A difference blocks a landing unless the change is declared in its
feature record and the maintainer approves it. The reference is then recorded
again at the landed commit, with a note in `reference_notes.txt` beside the
references: the date, the commit, the tables and columns that changed, the
reason and the approval.

## Limits

- A reference holds for one environment. `reference.json` lists the CPU model,
  the thread count and the package versions, and `check` prints each one that
  changed. A difference after such a change is not evidence about the commit.
- `reference.json` also names the GPU and its driver. Masks from another GPU
  model, or from the CPU, can differ.
- The fixture does not exercise these paths, so a change in them is not seen:
  - edge registration and the fallback shift: both fields pass the band-pass
    estimate (NCC 0.62 and 0.66);
  - a field that the registration rejects;
  - a damaged raw tile and the fields it leaves out;
  - a channel imaged in two acquisitions;
  - flat-field maps built by the run. Two phenotype fields are too few, and the
    run stops with that message, so the fixture uses fixed maps. The map fit
    and its minimum-object rule are not covered.
- The phenotype fields are placed from a seed file, so the anchor alignment of
  the phenotype phase is not covered.
