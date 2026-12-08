"""Export the residual-encoder training files of one OPS well (item 1193, run on Home).

    python tools/export_1193_training_well.py PROJECT OUT --well A2 \
        --crop-out OUT/train/crops --scratch /local/scratch --memory-gb 8 \
        [--plate NAME] [--cell-table raw_A2.parquet] [--field-height H --field-width W]

Reads the well's cell table in batches (the project store ``cell`` table:
every owned cell, joined on ``object_key`` to the store's ``nucleus`` and
``cytoplasm`` tables of the well, item 1193e; or ``--cell-table``, the
genotyped-only fallback, which holds every compartment itself), cleans
ALL feature columns with ``spacr.ops_tvn.clean_cell_features`` (rule
``s13c``, label-free), and writes ``train/features.parquet``,
``train/crop_index.parquet``, ``train/feature_columns.txt``,
``eval_keys/keys.parquet``, ``manifest.json`` and ``MANIFEST.sha256`` under
OUT, as ``proposals/1193_data_spec.md`` specifies. Cut the crops first
(step 1 of the spec: ``spacr crops PROJECT --wells A2 --out OUT/train/crops``),
so the checksums cover them.

The crop index comes from the cut itself (item 1193c): ``--crop-out DIR``
reads it from ``DIR/measurements`` (the ``spacr crops --out`` layout), and a
``--crop-root`` holding that layout is read the same way; only otherwise is
the project store's index read. Whichever it is, it must be the index of the
crops under the crop root (the ``index_sha256`` of the well's
``CROPS_DONE.json``), or the export refuses, so the features are never
paired with the crops of an older cut. Unknown arguments are refused.
"""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    """Run the export; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", help="the OPS run folder (dst_root) of the plate")
    parser.add_argument("out", help="the delivery folder, for example WORK/1193_LaC024B_A2")
    parser.add_argument("--well", required=True, help="the training well, for example A2")
    parser.add_argument("--plate", default=None, help="the plate name (default: the store's)")
    crops = parser.add_mutually_exclusive_group()
    crops.add_argument("--crop-root", default=None,
                       help="the crop root written by step 1 (default: OUT/train/crops when it exists)")
    crops.add_argument("--crop-out", default=None,
                       help="the --out folder of a spacr crops cut: its crops and its own crop index")
    parser.add_argument("--scratch", required=True, help="local scratch for the memory maps")
    parser.add_argument("--memory-gb", type=float, default=8.0, help="the clean budget in GB")
    parser.add_argument("--cell-table", default=None,
                        help="read this Parquet cell table instead of the store's cell table (genotyped only)")
    parser.add_argument("--out-of-range", choices=("nan", "refuse"), default="nan",
                        help="a value beyond the float32 range: write it as NaN and report it (default), "
                             "or refuse the export")
    parser.add_argument("--field-height", type=int, default=None, help="phenotype field height in pixels")
    parser.add_argument("--field-width", type=int, default=None, help="phenotype field width in pixels")
    args = parser.parse_args(argv)

    from spacr import store as spacr_store
    from spacr.ops_tvn import store_well_parts
    from spacr.architecture_training import export_training_well, training_crop_index

    joined = {}
    if args.cell_table:
        if not os.path.isfile(args.cell_table):
            print(f"export_1193: no cell table at {args.cell_table}", file=sys.stderr)
            return 2
        parts, universe = [args.cell_table], "genotyped_only"
        plate = args.plate
    else:
        found = store_well_parts(spacr_store.locate(args.project), "cell", [args.well])
        if args.plate:
            found = {k: v for k, v in found.items() if k[0] == args.plate}
        if len(found) != 1:
            print(f"export_1193: {len(found)} plates hold well {args.well}; name one with --plate",
                  file=sys.stderr)
            return 2
        (plate, _well), parts = next(iter(found.items()))
        universe = "all_owned"
        for table in ("nucleus", "cytoplasm"):
            try:
                more = store_well_parts(spacr_store.locate(args.project), table, [args.well])
            except ValueError:
                print(f"export_1193: the store holds no {table} table of {args.well}; its features are "
                      f"not in the export", file=sys.stderr)
                continue
            joined[table] = more.get((plate, _well), [])
    if not plate:
        print("export_1193: name the plate with --plate", file=sys.stderr)
        return 2
    crop_root = args.crop_out or args.crop_root
    if crop_root is None and os.path.isdir(os.path.join(args.out, "train", "crops")):
        crop_root = os.path.join(args.out, "train", "crops")
    if crop_root and not os.path.abspath(crop_root).startswith(os.path.abspath(args.out) + os.sep):
        print("export_1193: the crop root must lie inside OUT, so the checksums cover it", file=sys.stderr)
        return 2
    try:
        crop_index, cut = training_crop_index(args.project, plate=plate, well=args.well,
                                              crop_root=None if args.crop_out else crop_root,
                                              crop_out=args.crop_out)
    except (spacr_store.StoreError, OSError, ValueError) as error:
        print(f"export_1193: {error}", file=sys.stderr)
        return 2
    if crop_index is None:
        print(f"export_1193: no crop root for {args.well}; writing features and keys only", file=sys.stderr)
    manifest = export_training_well(parts, args.out, plate=plate, well=args.well, scratch_dir=args.scratch,
                                    crop_index=crop_index, memory_gb=args.memory_gb,
                                    field_height=args.field_height, field_width=args.field_width,
                                    cell_universe=universe, crop_cut=cut, joined_parts=joined,
                                    out_of_range=args.out_of_range)
    print(f"{plate} {args.well}: {manifest['cells']} cells ({universe}), {manifest['features_kept']} of "
          f"{manifest['feature_candidates']} feature columns kept, {manifest['crop_rows']} crop rows, "
          f"unjoined features {manifest['unjoined_features']}, unjoined crops {manifest['unjoined_crops']}")
    for column, found in manifest["out_of_float32_range"].items():
        print(f"{column}: {found['count']} values beyond the float32 range (largest {found['max_abs']:.3g}) "
              f"written as NaN", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
