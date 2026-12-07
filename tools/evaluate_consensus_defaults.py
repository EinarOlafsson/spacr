"""Evaluate the consensus cluster count k and draws on held-out references (item 1178).

An evaluation only: it writes a report and NEVER changes a setting.

    python tools/evaluate_consensus_defaults.py --settings run_settings.json \
        --reference-dir /path/to/brieflow_references --out results/consensus_evaluation \
        [--genes genes.parquet --guides guides.parquet] [--complexes complexes.json] \
        [--ks 100,125,150,198] [--draws 10,20] [--repeats 3] [--split-seed 0]

``--settings`` is a JSON object of the run's settings (the ``ops_consensus_*``
keys, ``ops_cluster_rows`` / ``ops_consensus_guides`` or the profile tables via
``--genes`` / ``--guides``). The reference complexes come from
``--reference-dir`` (CORUM, ``spacr.ops_reference.reference_groups``) or
``--complexes`` (a JSON object ``{complex: [genes]}``). Writes
``consensus_evaluation.json`` and ``consensus_evaluation_grid.csv``.
"""
from __future__ import annotations

import argparse
import json
import sys


def _numbers(text):
    """A comma-separated list of integers, or None for an empty value."""
    return [int(v) for v in str(text).split(",") if v.strip()] or None


def main(argv=None):
    """Run the evaluation and write its report; returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--settings", required=True, help="JSON file of the run settings")
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--genes", help="the profile gene table (parquet or csv)")
    parser.add_argument("--guides", help="the profile guide table (parquet or csv)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-dir", help="folder of the Brieflow reference tables (CORUM complexes)")
    source.add_argument("--complexes", help="JSON file {complex: [genes]}")
    parser.add_argument("--ks", type=_numbers, default=None, help="cluster counts, comma-separated")
    parser.add_argument("--draws", type=_numbers, default=None, help="consensus draws, comma-separated")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=0.95)
    args = parser.parse_args(argv)

    from spacr import ops_clusters, ops_reference
    from spacr.tabular import read_table

    with open(args.settings, encoding="utf-8") as handle:
        settings = json.load(handle)
    genes = read_table(args.genes, canonicalise=False, report=None) if args.genes else None
    guides = read_table(args.guides, canonicalise=False, report=None) if args.guides else None
    if args.complexes:
        with open(args.complexes, encoding="utf-8") as handle:
            complexes = json.load(handle)
    else:
        complexes = ops_reference.reference_groups("CORUM", args.reference_dir)
    report = ops_clusters.evaluate_consensus_defaults(
        settings, genes, guides, complexes, ks=args.ks, draws=args.draws, repeats=args.repeats,
        split_seed=args.split_seed, resamples=args.resamples, ci=args.ci, report=print)
    paths = ops_clusters.write_consensus_evaluation(report, args.out)
    verdict = report["recommendation"]
    print(json.dumps({"default": report["default"], "best": report["best"], "change": verdict["change"],
                      "reason": verdict["reason"], "report": paths}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
