"""``spacr store``: check, fold, compare, export and migrate a project (item 0aj, S8).

``spacr store compact|verify|compare|export|ui|migrate`` are thin wrappers
over :mod:`spacr.store` and :mod:`spacr.image_store`; none holds logic of its
own, so the command line and the GUI run the same code.

``spacr store verify <project>`` (also ``spacr-store verify <project>``)
re-hashes every channel plane of ``<project>/fov.ome.zarr`` against the
sha256 recorded when it was written and, when the original images are still
in the project folder or ``orig/``, compares each stored plane with its
original, value, dtype and shape. It exits 0 only when every plane matches.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build the ``spacr store`` argument parser.

    :returns: the parser, with the compact, verify, compare, export, ui and migrate subcommands.
    """
    from .qt.i18n import tr

    parser = argparse.ArgumentParser(
        prog="spacr store",
        description=tr("Check a spaCR project's fov.ome.zarr image store."))
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser(
        "verify", help=tr("check every stored channel plane against its recorded "
                          "checksum and, when present, its original image"))
    verify.add_argument("project", help=tr("the project folder or its fov.ome.zarr"))
    verify.add_argument("--no-originals", action="store_true",
                        help=tr("check the recorded checksums only"))
    verify.add_argument("--json", action="store_true",
                        help=tr("print one machine-readable JSON document"))
    verify.add_argument("--full", action="store_true",
                        help=tr("rehash every catalogued table file, not only "
                                "its size and time"))
    compact = commands.add_parser(
        "compact", help=tr("fold the edit log of a store project into snapshots"))
    compact.add_argument("project", help=tr("the store project folder"))
    compact.add_argument("--json", action="store_true",
                         help=tr("print one machine-readable JSON document"))
    compare = commands.add_parser(
        "compare", help=tr("compare the tables of two store projects"))
    compare.add_argument("first", help=tr("the first project"))
    compare.add_argument("second", help=tr("the second project"))
    compare.add_argument("--table", action="append",
                         help=tr("compare only this table (repeatable)"))
    compare.add_argument("--json", action="store_true",
                         help=tr("print one machine-readable JSON document"))
    export = commands.add_parser(
        "export", help=tr("write tables to SQLite, CSV or Parquet"))
    export.add_argument("project", help=tr("the store project folder"))
    export.add_argument("target", help=tr("the file to write"))
    export.add_argument("--format", choices=("sqlite", "csv", "parquet"),
                        help=tr("file format; read from the target's suffix when omitted"))
    export.add_argument("--table", action="append",
                        help=tr("table to export (repeatable; CSV and Parquet take one)"))
    export.add_argument("--json", action="store_true",
                        help=tr("print one machine-readable JSON document"))
    ui = commands.add_parser(
        "ui", help=tr("open the project's DuckDB catalog in the duckdb shell"))
    ui.add_argument("project", help=tr("the store project folder"))
    ui.add_argument("--print", dest="show", action="store_true",
                    help=tr("only print the duckdb command"))
    migrate = commands.add_parser(
        "migrate", help=tr("convert a classic measurements.db into a store project"))
    migrate.add_argument("db", help=tr("the measurements.db, or the folder holding it"))
    migrate.add_argument("--json", action="store_true",
                         help=tr("print one machine-readable JSON document"))
    backfill = commands.add_parser(
        "backfill-mitotic",
        help="fill the null mitotic column of an OPS store's phenotype tables")
    backfill.add_argument("project", help="the store project or its run folder")
    backfill.add_argument("--dry-run", action="store_true",
                          help="count the rows that would be filled; write nothing")
    backfill.add_argument("--run-folder", default=None,
                          help="the run folder; the project's parent by default")
    backfill.add_argument("--db", default=None,
                          help="the run's OPS database; <run folder>/measurements.db by default")
    backfill.add_argument("--json", action="store_true",
                          help="print one machine-readable JSON document")
    recover = commands.add_parser(
        "recover-mitotic",
        help="put back the mitotic calls a rebuild nulled: restore unchanged "
             "cells from a backup store, call the rest against the backup "
             "well's scale (item 1211); a dry run unless --apply")
    recover.add_argument("project", help="the live store project or its run folder")
    recover.add_argument("--backup", default=None,
                         help="the pre-refill backup store, or a folder of its "
                              "files at their store paths (needed for --mode restore)")
    recover.add_argument("--wells", required=True,
                         help="the wells, comma separated, e.g. A1,A2")
    recover.add_argument("--plate", default=None,
                         help="the plate, when the store holds more than one")
    recover.add_argument("--mode", choices=("restore", "recompute"),
                         default="restore",
                         help="restore (default): backup calls for unchanged "
                              "cells, the backup scale for the rest; recompute: "
                              "every cell against the live well")
    recover.add_argument("--settings", default=None,
                         help="a JSON file of the run settings; the backup's, "
                              "then the live store's recorded ones by default")
    recover.add_argument("--scale", default=None,
                         help="an item 1207 ops_mitotic_scale_<well>.parquet, "
                              "checked against the rule and recorded")
    recover.add_argument("--allow-rule-mix", action="store_true",
                         help="let the plate hold backfills of different rules")
    how = recover.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true", default=True,
                     help="report only; the default")
    how.add_argument("--apply", action="store_true",
                     help="fill the null mitotic rows and record the backfill")
    recover.add_argument("--json", action="store_true",
                         help="print one machine-readable JSON document")
    reown = commands.add_parser(
        "reown-fields",
        help="name the cross-field owners of a finished OPS run again from "
             "its stored copies (no merge is rerun)")
    reown.add_argument("run_folder", help="the OPS run folder holding "
                                          "ops_cross_field_<well>.parquet")
    reown.add_argument("--well", action="append", default=None,
                       help="rebuild only this well (repeatable); every well by default")
    reown.add_argument("--db", default=None,
                       help="the run's OPS database; <run folder>/measurements.db by default")
    reown.add_argument("--centroid", default=None,
                       choices=("nucleus_linked", "linked", "linked_970", "per_copy"),
                       help="ops_cross_field_owner_centroid; today's default by default")
    reown.add_argument("--settings", default=None,
                       help="the run's OPS settings as a JSON file (channels, flat field, "
                            "measurement options) for the seam rescue (item 1139)")
    reown.add_argument("--phenotype-source", default=None,
                       help="the phenotype tile folder the rescue measures rescued cells from; "
                            "the settings file's phenotype_source by default")
    reown.add_argument("--workers", type=int, default=None,
                       help="rescue fields measured at once (item 1139h); the settings' "
                            "ops_ph_measure_workers or n_workers by default. Each worker "
                            "needs about 0.45 GB plus 55 bytes per field pixel (texture off) "
                            "beside the parent; a worker killed at a memory cap shows as "
                            "BrokenProcessPool")
    reown.add_argument("--dry-run", action="store_true",
                       help="count the owners that would change per well and the seam cells "
                            "that would be rescued (from the stored masks only); write nothing")
    reown.add_argument("--json", action="store_true",
                       help="print one machine-readable JSON document")
    publish = commands.add_parser(
        "publish-fields",
        help="add to the fov.ome.zarr of a finished OPS run what its tables were "
             "measured on: the labels cell_rescued and nucleus_rescued of the cells "
             "rescued at field seams, and the registration shift of each moved channel")
    publish.add_argument("run_folder", help="the OPS run folder")
    publish.add_argument("--well", action="append", default=None,
                         help="only this well (repeatable); every stored well by default")
    publish.add_argument("--settings", default=None,
                         help="the run's OPS settings as a JSON file; the recorded ones by default")
    publish.add_argument("--db", default=None,
                         help="the run's OPS database; the project's own by default")
    publish.add_argument("--dry-run", action="store_true",
                         help="count the fields that would change, and name each record "
                              "--clear-stale would remove; write nothing")
    publish.add_argument("--clear-stale", action="store_true",
                         help="also REMOVE the stored transform record of a field the run's "
                              "registration says nothing about. Off by default, because such a "
                              "field is one nothing is known about, not one known to be "
                              "unmoved. Each field removed is named; check with --dry-run first")
    publish.add_argument("--json", action="store_true",
                         help="print one machine-readable JSON document")
    repair = commands.add_parser(
        "repair-inf",
        help="measure again the cells a store holds as inf (a value too big "
             "for float16) and put the finite values in place")
    repair.add_argument("project", help="the store folder (<run>/measurements)")
    repair.add_argument("--dry-run", action="store_true",
                        help="count the inf values and the fields to measure, "
                             "and measure the first field into the work "
                             "folder to check the commit reproduces the "
                             "store; write nothing to the store")
    repair.add_argument("--code-sha", default=None,
                        help="the spaCR commit to measure with; by default the "
                             "one the store recorded for the run")
    repair.add_argument("--work", default=None,
                        help="the folder for the checkout, the measured fields "
                             "and the copies taken before; <store>.repair_inf "
                             "by default, kept so a stopped repair goes on")
    repair.add_argument("--repo", default=None,
                        help="the git checkout holding that commit; the one "
                             "spaCR runs from by default")
    repair.add_argument("--tolerance", type=float, default=0.0,
                        help="the relative difference allowed between a new "
                             "value and the stored one in the cell's other "
                             "columns; 0 (the default) asks the new value, "
                             "cast to the column's stored type, to equal it")
    repair.add_argument("--well", action="append", default=[],
                        help="scan and repair only this well, e.g. B3 "
                             "(repeatable); leaves wells still being "
                             "written alone")
    repair.add_argument("--keep-code", action="store_true",
                        help="keep the checkout of the commit afterwards")
    repair.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON document")
    families = commands.add_parser(
        "feature-families",
        help="list the feature families recompute-features takes and, for a "
             "project, the columns it stores of each")
    families.add_argument("project", nargs="?", default=None,
                          help="the project folder or its store")
    families.add_argument("--json", action="store_true",
                          help="print one machine-readable JSON document")
    recompute = commands.add_parser(
        "recompute-features",
        help="measure named feature families of a finished project again from "
             "its images and labels and replace only their columns")
    recompute.add_argument("project", help="the project folder or its store")
    recompute.add_argument("--family", action="append", default=[],
                           help="a family or group of feature-families "
                                "(repeatable, or comma separated); 'changed' is "
                                "every family whose definition changed since the "
                                "project was measured")
    recompute.add_argument("--well", action="append", default=[],
                           help="replace only this well, as stored, e.g. B3 or "
                                "r2c3 (repeatable); the recompute is complete "
                                "when every well is replaced")
    recompute.add_argument("--dry-run", action="store_true",
                           help="check the inputs, the disk and a sample of "
                                "fields and print the estimate; write nothing "
                                "to the store")
    recompute.add_argument("--workers", type=int, default=None,
                           help="fields measured at once; by default the "
                                "recorded ops_ph_measure_workers or n_workers "
                                "(OPS) or n_jobs (Measure)")
    recompute.add_argument("--sample", type=int, default=3,
                           help="fields measured in the check before anything "
                                "is replaced (default 3)")
    recompute.add_argument("--tolerance", type=float, default=0.0,
                           help="the relative difference allowed in columns "
                                "whose definition is unchanged; 0 (the "
                                "default) asks for equality in the stored type")
    recompute.add_argument("--removed-columns", choices=("keep", "null"), default=None,
                           help="for a change of definitions, the columns the "
                                "new ones no longer write: keep leaves their "
                                "stored values, null empties them; required "
                                "when the project holds such columns")
    recompute.add_argument("--remove-column", action="append", default=[],
                           help="a feature column or a pattern taken out of the "
                                "tables in the same replacement (repeatable); "
                                "needs --reason")
    recompute.add_argument("--reason", default="",
                           help="why the columns of --remove-column go; kept in "
                                "the store with the date")
    recompute.add_argument("--work", default=None,
                           help="the folder for the measured fields and the old "
                                "values; <store>.recompute by default")
    recompute.add_argument("--status", action="store_true",
                           help="print the recomputes the store records and the "
                                "tables and reports that are out of date")
    recompute.add_argument("--restore", action="store_true",
                           help="put back the values the last recompute replaced")
    recompute.add_argument("--json", action="store_true",
                           help="print one machine-readable JSON document")
    remove = commands.add_parser(
        "remove-columns",
        help="take named feature columns out of the tables of a finished "
             "project; the values are kept and can be put back; a dry run "
             "unless --apply")
    remove.add_argument("project", help="the project folder or its store")
    remove.add_argument("--column", action="append", default=[],
                        help="a column or a pattern such as "
                             "'cell_*_skeleton_length' (repeatable); only "
                             "measured features")
    remove.add_argument("--reason", default="",
                        help="why; kept in the store with the date")
    remove.add_argument("--well", action="append", default=[],
                        help="only this well (repeatable); the plate is pooled "
                             "again when every well is done")
    remove.add_argument("--apply", action="store_true",
                        help="take the columns out; without it nothing is written")
    remove.add_argument("--restore", action="store_true",
                        help="put back the columns the last removal took out")
    remove.add_argument("--work", default=None,
                        help="the folder for the kept columns; "
                             "<store>.recompute by default")
    remove.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON document")
    uncovered = commands.add_parser(
        "empty-uncovered",
        help="empty the features of a shifted phenotype channel for the cells, "
             "nuclei and cytoplasms that lie outside its image; the values are "
             "kept and can be put back; a dry run unless --apply")
    uncovered.add_argument("project", help="the project folder or its store")
    uncovered.add_argument("--min-coverage", type=float, default=1.0,
                           help="the smallest share of the object, above 0 up to "
                                "1, that the channel must cover (setting "
                                "ops_ph_min_channel_coverage)")
    uncovered.add_argument("--well", action="append", default=[],
                           help="only this well (repeatable)")
    uncovered.add_argument("--apply", action="store_true",
                           help="empty the values; without it they are only counted")
    uncovered.add_argument("--workers", type=int, default=None,
                           help="fields looked at once; by default the recorded "
                                "ops_ph_measure_workers or n_workers")
    uncovered.add_argument("--restore", action="store_true",
                           help="put back the values the last run emptied")
    uncovered.add_argument("--work", default=None,
                           help="the folder for the kept values; "
                                "<store>.recompute by default")
    uncovered.add_argument("--json", action="store_true",
                           help="print one machine-readable JSON document")
    registration = commands.add_parser(
        "check-registration",
        help="name the wells whose measurements were made from planes that were "
             "never registered (item 1323): registration was on and the well has "
             "no stored transforms, or they do not cover every measured field; "
             "nothing is written")
    registration.add_argument("project", help="the project (run) folder or its store")
    registration.add_argument("--well", action="append", default=[],
                              help="only this well (repeatable)")
    registration.add_argument("--json", action="store_true",
                              help="print one machine-readable JSON document")
    retype = commands.add_parser(
        "repair-types",
        help="store every integer measurement (e.g. cytoplasm_euler_number) "
             "as the current writer does: a nullable integer, also in the key "
             "table; a sealed store is unsealed and sealed again")
    retype.add_argument("project", help="the store folder (<run>/measurements)")
    retype.add_argument("--dry-run", action="store_true",
                        help="list the columns to change with their row and "
                             "null counts; write nothing")
    retype.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON document")
    unseal = commands.add_parser(
        "unseal",
        help="put the tables a sealed store keeps inside spacr.duckdb back as "
             "Parquet parts and keep the store unsealed after later runs")
    unseal.add_argument("project", help="the project (run) folder or its "
                                        "measurements folder")
    unseal.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON document")
    reorganize = commands.add_parser(
        "reorganize",
        help="print the plan that moves a project to the six-folder layout "
             "(images/, measurements/, settings/, logs/, reports/, cache/); "
             "moving is switched off in this version")
    reorganize.add_argument("project", help="the project (run) folder")
    mode = reorganize.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true",
                      help="print the full move plan with the MD5 of each file and "
                           "the destinations that exist already; move nothing "
                           "(the default)")
    mode.add_argument("--apply", action="store_true",
                      help="refused in this version, with nothing changed, because "
                           "a move can lose sight of labels")
    reorganize.add_argument("--no-checksums", action="store_true",
                            help="list the plan without hashing the files")
    reorganize.add_argument("--json", action="store_true",
                            help="print one machine-readable JSON document")
    return parser


def _reorganize(args) -> int:
    """``spacr store reorganize``: show the plan that moves a project to the
    ``v2`` layout; ``--apply`` is refused in this version
    (:func:`spacr.project_layout.reorganize`)."""
    from .project_layout import format_plan, reorganize

    try:
        if not args.apply:
            plan = reorganize(args.project, dry_run=True, md5=not args.no_checksums)
            lines = format_plan(plan["plan"]).splitlines() + [""] + [
                f"CONFLICT: {path} exists already" for path in plan["conflicts"]] + [
                f"UNMAPPED: {path} in {record}" for record, path in plan["unmapped"]] + [
                "dry run: nothing was moved; moving is switched off in this version"]
            return _emit(args, {"ok": True, "dry_run": True, "plan": plan["plan"],
                                "conflicts": plan["conflicts"],
                                "unmapped": plan["unmapped"]}, lines)
        done = reorganize(args.project, dry_run=False)
    except Exception as exc:
        return _fail(args, "reorganize", exc)
    lines = format_plan(done["plan"]).splitlines() + [
        "", f"moved {done['moved']} files; rewrote {len(done['patched'])} store parts"]
    if done.get("record"):
        lines.append(f"record: {done['record']}")
    return _emit(args, {"ok": True, "dry_run": False, **done}, lines)


def _unseal(args) -> int:
    """``spacr store unseal``: put the tables of a sealed store back as
    Parquet parts (:func:`spacr.store_seal._unseal_for_good`)."""
    from .store_seal import _unseal_for_good

    try:
        done = _unseal_for_good(args.project)
    except Exception as exc:
        return _fail(args, "unseal", exc)
    lines = [f"unsealed {len(done['unsealed'])} tables of {done['store']}"
             if done["unsealed"] else f"not sealed: {done['store']}"]
    return _emit(args, {"ok": True, **done}, lines)


def _repair_types(args) -> int:
    """``spacr store repair-types``: bring integer measurements to the current
    writer's type (:func:`spacr.store.repair_integer_types`); 1 when a column
    is refused."""
    from .store import repair_integer_types

    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = repair_integer_types(args.project, apply=not args.dry_run)
    except Exception as exc:
        return _fail(args, "repair-types", exc)
    lines = []
    for item in result["changes"]:
        keys = item["keys"] or "absent"
        lines.append(f"CHANGE {item['table']}.{item['column']}: "
                     f"{item['stored']} -> {item['target']}, key table "
                     f"{keys} -> {item['target']}; {item['rows']} rows, "
                     f"{item['nulls']} null, {item['wells']} well(s), "
                     f"values {item['min']}..{item['max']}")
    for item in result["refused"]:
        lines.append(f"REFUSE {item['table']}.{item['column']} "
                     f"({item['stored']}): {item['why']}")
    for item in result["unchanged"]:
        lines.append(f"SAME {item['table']}.{item['column']}: {item['stored']}")
    if result["refused"]:
        verb = "refused; nothing changed"
    elif result["applied"]:
        verb = f"changed (recorded as run {result['run_id']})"
    elif args.dry_run:
        verb = "would change (dry run; nothing written)"
    else:
        verb = "nothing to change"
    lines.append(f"{len(result['changes'])} column(s) {verb}; "
                 f"{len(result['refused'])} refused; "
                 f"{len(result['unchanged'])} already as the writer stores them"
                 + (f"; sealed again: {', '.join(result['sealed_again'])}"
                    if result["sealed_again"] else ""))
    _emit(args, {"ok": not result["refused"], "dry_run": args.dry_run,
                 **result}, lines)
    return 1 if result["refused"] else 0


def _emit(args, payload, lines) -> int:
    """Print ``payload`` as JSON or ``lines`` as text; exit 0."""
    if args.json:
        print(json.dumps(payload, indent=1, sort_keys=True, default=str))
    else:
        for line in lines:
            print(line)
    return 0


def _fail(args, label, exc) -> int:
    """Report a failed command; exit 1."""
    from .qt.i18n import tr

    if getattr(args, "json", False):
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
    else:
        print(tr("store {label} FAILED: {error}", label=label, error=exc),
              file=sys.stderr)
    return 1


def _run_other(args) -> int:
    """Run the subcommands other than ``verify``."""
    import os
    import shutil

    from . import store
    from .qt.i18n import tr

    command = args.command
    if command == "reorganize":
        return _reorganize(args)
    if command == "unseal":
        return _unseal(args)
    if command == "repair-types":
        return _repair_types(args)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            if command == "compact":
                result = store.compact(args.project)
            elif command == "compare":
                result = store.compare(args.first, args.second, tables=args.table)
            elif command == "export":
                fmt = args.format or os.path.splitext(args.target)[1].lstrip(".").lower()
                result = store.export(args.project, args.target, fmt=fmt,
                                      tables=(args.table[0] if args.table and len(args.table) == 1
                                              and fmt != "sqlite" else args.table))
            elif command == "migrate":
                result = store.migrate_sqlite(args.db)
            elif command == "backfill-mitotic":
                from .ops_engine import backfill_mitotic

                result = backfill_mitotic(args.project, dry_run=args.dry_run,
                                          destination=args.run_folder, db=args.db)
            elif command == "recover-mitotic":
                from .ops_engine import recover_mitotic

                given = None
                if args.settings:
                    with open(args.settings, encoding="utf-8") as handle:
                        given = json.load(handle)
                result = recover_mitotic(
                    args.project, args.backup,
                    wells=[w.strip() for w in args.wells.split(",") if w.strip()],
                    plate=args.plate, mode=args.mode, apply=args.apply,
                    settings=given, scale=args.scale,
                    allow_rule_mix=args.allow_rule_mix)
            elif command == "repair-inf":
                from .store_inf_repair import repair_inf

                result = repair_inf(args.project, dry_run=args.dry_run,
                                    code_sha=args.code_sha, work=args.work,
                                    repo=args.repo, tolerance=args.tolerance,
                                    keep_code=args.keep_code, wells=args.well)
            elif command == "feature-families":
                from .store_inf_repair import feature_families

                result = {"families": feature_families(args.project)}
            elif command == "remove-columns":
                from .store_inf_repair import remove_columns, restore_columns

                def tell(text):
                    """Print a progress line, on standard error beside a JSON document."""
                    print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

                if args.restore:
                    result = restore_columns(args.project, work=args.work, say=tell)
                else:
                    result = remove_columns(args.project, args.column, reason=args.reason,
                                            wells=args.well, apply=args.apply, work=args.work,
                                            say=tell)
            elif command == "empty-uncovered":
                from .store_inf_repair import _empty_uncovered, restore_columns

                def report(text):
                    """Print a progress line, on standard error beside a JSON document."""
                    print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

                if args.restore:
                    result = restore_columns(args.project, work=args.work, say=report)
                elif args.min_coverage is None:
                    raise ValueError("--min-coverage is needed")
                else:
                    result = _empty_uncovered(args.project, args.min_coverage, wells=args.well,
                                             apply=args.apply, work=args.work,
                                             workers=args.workers, say=report)
            elif command == "check-registration":
                from .store_inf_repair import registration_check

                def tell_wells(text):
                    """Print a progress line, on standard error beside a JSON document."""
                    print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

                result = registration_check(args.project, wells=args.well, say=tell_wells)
            elif command == "recompute-features":
                from .store_inf_repair import (recompute_families,
                                               recompute_status, restore_families)

                def progress(text):
                    """Print a progress line, on standard error beside a JSON document."""
                    print(text, file=sys.stderr if args.json else sys.stdout, flush=True)

                if args.status:
                    result = recompute_status(args.project)
                elif args.restore:
                    result = restore_families(args.project, work=args.work, say=progress)
                else:
                    result = recompute_families(
                        args.project, args.family, wells=args.well, dry_run=args.dry_run,
                        workers=args.workers, sample=args.sample,
                        tolerance=args.tolerance, work=args.work,
                        removed_columns=args.removed_columns, remove=args.remove_column,
                        reason=args.reason, say=progress)
            elif command == "reown-fields":
                from .ops_engine import reown_cross_field

                chosen = {}
                if args.settings:
                    with open(args.settings, encoding="utf-8") as handle:
                        chosen.update(json.load(handle))
                if args.centroid:
                    chosen["ops_cross_field_owner_centroid"] = args.centroid
                if args.phenotype_source:
                    chosen["phenotype_source"] = args.phenotype_source
                chosen = chosen or None
                result = reown_cross_field(args.run_folder, wells=args.well,
                                           db=args.db, settings=chosen,
                                           dry_run=args.dry_run,
                                           n_workers=args.workers)
            elif command == "publish-fields":
                from .ops_field_store import publish_field_metadata

                chosen = None
                if args.settings:
                    with open(args.settings, encoding="utf-8") as handle:
                        chosen = json.load(handle)
                result = publish_field_metadata(args.run_folder, wells=args.well,
                                                settings=chosen, db=args.db,
                                                dry_run=args.dry_run,
                                                clear_stale=args.clear_stale)
            else:
                path = os.path.join(store.locate(args.project), store.CATALOG)
                if not os.path.isfile(path):
                    raise store.StoreError(tr("{path} holds no {name}",
                                              path=args.project, name=store.CATALOG))
                result = {"command": ["duckdb", "-readonly", path]}
    except Exception as exc:
        return _fail(args, command, exc)
    if command == "compact":
        return _emit(args, result, [tr(
            "folded {journals} journal(s); {files} edit file(s) became snapshots of {rows} row(s)",
            journals=result["journals"], files=result["files"], rows=result["rows"])])
    if command == "export":
        return _emit(args, result, [tr("wrote {rows} row(s) to {path}",
                                       rows=result["rows"], path=result["path"])]
                     + [f"  {t}: {n}" for t, n in result["tables"].items()])
    if command == "migrate":
        lines = [tr("store project: {path}", path=result["project"])]
        lines += [f"  {t}: {c['source']} -> {c['store']} rows"
                  for t, c in result["tables"].items()]
        return _emit(args, result, lines + [tr("OK: every row count matches.")])
    if command == "publish-fields":
        verb = "would be written" if result["dry_run"] else "written"
        lines = []
        for w in result["wells"]:
            if w.get("refused"):
                # Item 1330: nothing of this well is published.
                lines.append(f"{w['plate']}/{w['well']}: NOT published: {w['refused']}")
                continue
            skipped = w["channels"].get("skipped") or 0
            lines.append(
                f"{w['plate']}/{w['well']}: {w['rescued']['cells']} rescued cells in "
                f"{w['rescued']['fields']} fields, labels {verb} in {w['rescued']['written']}, "
                f"unchanged in {w['rescued']['unchanged']}, removed from {w['rescued']['removed']}; "
                f"{w['channels']['moved']} of {w['channels']['fields']} fields have a moved "
                f"channel, shift {verb} in {w['channels']['written']}"
                + (f", {skipped} field(s) left alone for want of a read spec" if skipped else ""))
            cleared = w.get("cleared") or []
            if cleared:
                # Item 1334: --clear-stale says what it takes away, field by field.
                gone = "would be removed" if result["dry_run"] else "removed"
                lines.append(
                    f"{w['plate']}/{w['well']}: the stored transform record of field(s) "
                    f"{', '.join(str(site) for site in cleared)} {gone}, because this run's "
                    "registration says nothing about them")
        _emit(args, result, lines)
        return 1 if result.get("refused") else 0
    if command == "backfill-mitotic":
        verb = "would fill" if result["dry_run"] else "filled"
        lines = [f"{p['table']} {p['plate']}/{p['well']}: {verb} {p['filled']} of "
                 f"{p['null_before']} null rows of {p['rows']}; {p['disagree']} called rows "
                 f"disagree; mitotic fraction "
                 f"{'n/a' if p['fraction_after'] is None else format(p['fraction_after'], '.4f')}"
                 for p in result["parts"]]
        lines.append(f"{verb} {result['filled']} rows; {result['still_null']} "
                     f"still null; nothing else changed")
        return _emit(args, result, lines)
    if command == "recover-mitotic":
        from .ops_engine import recover_mitotic_lines

        _emit(args, result, recover_mitotic_lines(result))
        return 1 if result.get("refused") else 0
    if command == "reown-fields":
        verb = "would change" if result["dry_run"] else "changed"
        lines = []
        for p in result["wells"]:
            lines.append(f"{p['plate']}/{p['well']}: {verb} {p['owners_changed']} of "
                         f"{p['physical_cells']} owners; {p['cells_without_owner']} "
                         f"cells without an owner")
            lines.append(p["summary"])
            stored = p.get("store")
            if stored and stored.get("skipped"):
                lines.append(f"  store not written: {stored['skipped']}")
            elif stored:
                lines.append(f"  store: {stored['rows']} owned cells written to "
                             f"{', '.join(stored['tables'])} in {stored['store']}")
        lines.append(f"{verb} {result['owners_changed']} owners "
                     f"(rule {result['rule']}, centroid "
                     f"{result['owner_centroid']})"
                     + ("; nothing written" if result["dry_run"] else ""))
        if args.json:
            for p in result["wells"]:
                print(p["summary"], file=sys.stderr)
        return _emit(args, result, lines)
    if command == "repair-inf":
        return _repair_inf_report(args, result)
    if command == "feature-families":
        return _emit(args, result, _family_lines(result["families"], args.project))
    if command == "remove-columns":
        return _emit(args, result, _removal_lines(args, result))
    if command == "empty-uncovered":
        return _emit(args, result, _uncovered_lines(args, result))
    if command == "check-registration":
        _emit(args, result, _registration_lines(result))
        return 1 if result["affected"] else 0
    if command == "recompute-features":
        _emit(args, result, _recompute_lines(args, result))
        return 1 if (result.get("wells") and not args.restore
                     and result["wells"]["refused"]) else 0
    if command == "ui":
        text = " ".join(result["command"])
        if args.show or shutil.which("duckdb") is None:
            print(text)
            return 0
        import subprocess

        return subprocess.call(result["command"])
    return _compare_report(args, result)


def _registration_lines(result) -> list:
    """The lines of ``spacr store check-registration`` (item 1324).

    :param result: :func:`spacr.store_inf_repair.registration_check`.
    """
    words = {"no_rows": "nothing stored shows the measurements were registered",
             "masks_unregistered": "masks segmented without the transforms this run applies",
             "short_rows": "stored registration does not cover every measured field",
             "no_rows_unproven": "no rows, and nothing shows whether a field is one file",
             "no_digest": "nothing records what the fields were read with",
             "not_registered": "the run applies no stored transforms",
             "no_settings": "the store records no settings",
             "ok": "registered and recorded"}
    lines = [f"{result['project']}: {len(result['wells'])} well(s) looked at"]
    for state in ("no_rows", "short_rows", "masks_unregistered", "no_rows_unproven",
                  "no_digest", "not_registered", "no_settings", "ok"):
        if result["counts"].get(state):
            lines.append(f"  {state}: {result['counts'][state]} well(s), {words[state]}")
    for entry in result["wells"]:
        if entry["state"] in ("no_rows", "short_rows", "masks_unregistered",
                              "no_rows_unproven", "no_digest"):
            lines.append(f"{entry['plate']}/{entry['well']} [{entry['state']}] "
                         f"{entry['measured']} measured field(s): {entry['why']}")
    if result["affected"]:
        lines.append("Run ph_segment for these wells with phenotype_source pointed at their "
                     "tiles: that phase registers the files and stores the transforms, and the "
                     "measuring phases then read them. "
                     f"Affected: {', '.join(result['affected'])}")
    else:
        lines.append("No well was measured from planes that were never registered")
    return lines


def _family_lines(families, project) -> list:
    """The lines of ``spacr store feature-families``.

    :param families: :func:`spacr.store_inf_repair.feature_families`.
    :param project: the project asked for, or None.
    """
    lines = []
    for entry in families:
        text = f"{entry['family']}: {entry['what']}"
        if project is None:
            lines.append(text)
            continue
        if not entry["columns"]:
            lines.append(f"{text}; not in this project")
            continue
        lines.append(text + (f"; recomputed {entry['computed_at']}"
                             if entry["computed_at"] else ""))
        if entry["changed"]:
            lines.append(f"  definition changed since: {', '.join(entry['changed'])}")
        lines += [f"  {table}: {', '.join(columns)}"
                  for table, columns in entry["columns"].items()]
    return lines


def _removal_lines(args, result) -> list:
    """The lines of ``spacr store remove-columns``.

    :param args: the parsed arguments.
    :param result: what the called function returned.
    """
    lines = [f"{table}: {len(names)} column(s): {', '.join(names)}"
             for table, names in result["columns"].items()]
    if args.restore:
        return lines + [f"{result['run_id']}: {len(result['wells'])} well(s) put back"]
    lines += [f"holds such a column too, made from it: {name}" for name in result["derived"]]
    lines.append(f"disk: up to {result['disk']['total'] / 1e9:.2f} GB")
    lines.append(f"{result['run_id']}: {result['state']}; {len(result['wells']['done'])} well(s) "
                 f"done, {len(result['wells']['to_do'])} to do; {result['work']}")
    return lines + [f"out of date: {m['kind']} {m['name']}: {m['why']}" for m in result["outdated"]]


def _uncovered_lines(args, result) -> list:
    """The lines of ``spacr store empty-uncovered``.

    :param args: the parsed arguments.
    :param result: what the called function returned.
    """
    if args.restore:
        return [f"{result['run_id']}: {len(result['wells'])} well(s) put back"]
    lines = [f"channels: {', '.join(result['channels'])}; coverage below {result['min_coverage']:g}"]
    for well, objects in result["objects"].items():
        lines.append(f"{well}: " + (", ".join(f"{n} {name}" for name, n in objects.items())
                                    or "every object is covered"))
    lines.append(f"{result['run_id']}: {result['state']}; {len(result['wells']['done'])} well(s) "
                 f"done, {len(result['wells']['to_do'])} to do; {result['work']}")
    return lines + [f"out of date: {m['kind']} {m['name']}: {m['why']}" for m in result["outdated"]]


def _recompute_lines(args, result) -> list:
    """The lines of ``spacr store recompute-features``.

    :param args: the parsed arguments.
    :param result: what the called function returned.
    """
    marks = [f"out of date: {m['kind']} {m['name']}: {m['why']} ({m['families']})"
             for m in result["outdated"]] if result.get("outdated") else []
    if args.status:
        lines = [f"{r['run_id']}: {r['families']}: {r['state']}, {r['wells_done']} of "
                 f"{r['wells_total']} wells" for r in result["runs"]]
        lines += [f"{r['table_name']} {r['plate']}/{r['well']}: {len(json.loads(r['columns']))} "
                  f"column(s) taken out {r['removed_at']}: {r['reason']}"
                  for r in result["removed"]]
        lines += [f"{r['table_name']} {r['plate']}/{r['well']} {r['family']}: definition "
                  f"{r['definition_version']}, commit {r['code_sha']}, {r['computed_at']}"
                  for r in result["recomputed"]]
        return lines + marks or ["no recompute is recorded"]
    if args.restore:
        return [f"{result['run_id']}: {len(result['wells'])} well(s) put back"] + marks
    check = result.get("check") or {}
    lines = [f"check: {sum(1 for _c in check.get('compared', ()))} columns of "
             f"{len(check.get('fields', ()))} field(s) equal the stored values"]
    lines += [f"taken out of {table}: {len(names)} column(s): {', '.join(names)}"
              for table, names in result["removed"].items()]
    if result["added"]:
        lines.append(f"added: {len(result['added'])} column(s): {', '.join(result['added'])}")
    lines += [f"note: {n}" for n in result["notes"]]
    if result["changed_elsewhere"]:
        lines.append("note: the definition of "
                     f"{', '.join(result['changed_elsewhere'])} differs from the stored one "
                     "and is not recomputed by this call")
    lines += [f"changed rows {well} {table}: "
              + ", ".join(f"{family} {rows}" for family, rows in families.items())
              for well, tables in result.get("changed_rows", {}).items()
              for table, families in tables.items()]
    lines += [f"REFUSED {why}" for reasons in result["wells"]["refused"].values()
              for why in reasons[:5]]
    lines.append(f"{result['run_id']}: {result['state']}; {len(result['wells']['replaced'])} "
                 f"well(s) replaced, {len(result['wells']['refused'])} left, "
                 f"{len(result['wells']['to_do'])} to do; {result['work']}")
    return lines + marks


def _repair_inf_report(args, result) -> int:
    """Print what ``spacr-store repair-inf`` found and did; 1 when the store-diff found another change, the dry run's measure check failed or a field was refused."""

    def total(counts):
        """The inf values of :func:`spacr.store_inf_repair.inf_counts`."""
        return sum(n for columns in counts.values() for n in columns.values())

    lines = []
    for table, columns in result["inf_before"].items():
        for name, count in columns.items():
            after = result["inf_after"].get(table, {}).get(name, 0)
            lines.append(f"INF {table} {name}: {count} before, {after} after")
    if result["code_sha"]:
        lines.append(f"measured with commit {result['code_sha']}")
        lines.append("measure code differs from this checkout in: "
                     + ", ".join(result["code_differs"])
                     if result["code_differs"] else
                     "measure code is the same as this checkout's")
    lines += [f"note: {n}" for n in result["notes"]]
    for table, layouts in result.get("layouts", {}).items():
        for text, parts in layouts.items():
            lines.append(f"KEYS {table}: {text} ({parts} part(s) with inf)")
    for table, columns in result["widened"].items():
        for name, kind in columns.items():
            lines.append(f"WIDEN {table} {name} -> {kind} for the whole table")
    from .store import pending_conform_text

    for entry in result.get("pending_conform", []):
        lines.append("WARNING: " + pending_conform_text(entry)
                     + "; check-store fails until they match: run "
                     "spacr check-store <store> --dtype-drift --reference "
                     "<earlier store> --conform-others --apply once all wells "
                     "are finished")
    for cell in result["unreproduced"]:
        lines.append(f"LEFT {cell['table']} {cell['plate']}/{cell['well']} "
                     f"field {cell['site']} label {cell['label']}: {cell['why']}")
    for cell in result["still_inf"]:
        lines.append(f"STILL INF {cell['table']} {cell['plate']}/{cell['well']} "
                     f"field {cell['site']} label {cell['label']}: the images "
                     f"give inf too ({', '.join(cell['columns'])})")
    for cell in result["refused"]:
        lines.append(f"LEFT {cell['path']} row {cell['row']}: {cell['why']}")
    diff = result["diff"]
    if diff:
        lines.append(("store-diff: only the patched cells and widened columns "
                      "changed" if diff["ok"] else "store-diff FAILED: "
                      + "; ".join(diff["violations"][:5]))
                     + f" ({diff['parts']} part(s); {' '.join(diff['command'])})")
    check = result.get("measure_check")
    lines += _written_lines((check or {}).get("written") or result.get("written"))
    if check:
        field = check["field"]
        where = (f"{field['plate']}/{field['well']} "
                 f"{'rescue ' if field['rescued'] else ''}field {field['site']}")
        if check["ok"]:
            lines.append(f"MEASURE CHECK {where}: {check['reproduced']} of "
                         f"{check['cells']} cell(s) reproduce their stored "
                         f"values (measured in {check['folder']})")
        else:
            lines.append(f"MEASURE CHECK FAILED {where}: {check['why']}")
        if check.get("first"):
            lines += _mismatch_lines("MEASURE CHECK", check["first"])
        for cell in check["left"]:
            lines.append(f"MEASURE CHECK LEFT {cell['table']} label "
                         f"{cell['label']}: {cell['why']}")
        if check.get("rescued"):
            lines.append(f"MEASURE CHECK {where}: {check['rescued']} rescued "
                         "cell(s) of this site not checked (a field of their own)")
    for entry in result.get("refused_fields", []):
        lines.append(f"REFUSED {entry['plate']}/{entry['well']} "
                     f"{'rescue ' if entry['rescued'] else ''}field "
                     f"{entry['site']}: {entry['reproduced']} of "
                     f"{entry['cells']} cell(s) reproduce; nothing in this "
                     "field was patched")
        lines += _mismatch_lines("REFUSED", entry)
    verb = "would measure" if result["dry_run"] else "measured"
    lines.append(f"{total(result['inf_before'])} inf value(s) in "
                 f"{result['cells']} cell(s); {verb} {result['fields']} "
                 f"field(s); patched {len(result['patched'])} cell(s); "
                 f"{total(result['inf_after'])} inf value(s) left")
    _emit(args, result, lines)
    if (check and not check["ok"]) or result.get("refused_fields"):
        return 1
    return 0 if not diff or diff["ok"] else 1


def _mismatch_lines(head: str, entry) -> list:
    """The lines naming each column a refused field's first mismatching cell differs in.

    :param head: the line prefix (``REFUSED`` or ``MEASURE CHECK``).
    :param entry: a refused field of :func:`spacr.store_inf_repair.repair_inf`.
    :returns: one line for the cell, then one per differing column with the
        stored and measured values, their absolute difference and the
        largest absolute difference of that column in the field.
    """
    lines = [f"{head} first mismatch: {entry['table']} label {entry['label']}"
             f" ({entry['why'] or 'not in the new measurement'})"]
    for found in entry["diffs"]:
        lines.append(f"  {found['column']}: stored {found['stored']!r}, "
                     f"measured {found['measured']!r}, |diff| "
                     f"{found['diff']:.6g} (max |diff| in the field "
                     f"{entry['max_diff'].get(found['column'], found['diff']):.6g})"
                     + (f", compared as {found['dtype']} ({found['source']})"
                        if found.get("dtype") else ""))
    return lines


def _written_lines(written) -> list:
    """The lines saying at which written type the columns were compared (item 1201f).

    :param written: :func:`spacr.store_inf_repair._written_summary`, or None.
    :returns: one WRITTEN line per table and written type naming the
        columns now stored wider (with their source), one per table naming
        the columns whose written type is unknown.
    """
    if not written:
        return []
    lines = []
    for table, columns in written["narrower"].items():
        groups = {}
        for name, entry in columns.items():
            groups.setdefault((entry["written"], entry["now"], entry["source"]),
                              []).append(name)
        for (kind, now, source), names in sorted(groups.items()):
            lines.append(f"WRITTEN {table}: {len(names)} column(s) written as "
                         f"{kind}, stored as {now} now, compared as {kind} "
                         f"({source}): {', '.join(sorted(names)[:8])}"
                         + (", ..." if len(names) > 8 else ""))
    for table, names in written["unknown"].items():
        lines.append(f"WRITTEN {table}: written dtype unknown for "
                     f"{len(names)} column(s), compared at their current "
                     f"type: {', '.join(names[:8])}"
                     + (", ..." if len(names) > 8 else ""))
    return lines


def _compare_report(args, result) -> int:
    """Print :func:`spacr.store.compare`'s report; exit 0 only when equal."""
    from .qt.i18n import tr

    lines = [tr("only in the first project: {names}", names=", ".join(result["only_first"]))
             ] if result["only_first"] else []
    if result["only_second"]:
        lines.append(tr("only in the second project: {names}",
                        names=", ".join(result["only_second"])))
    for name, entry in result["tables"].items():
        lines.append(f"{name}: rows {entry['rows'][0]} / {entry['rows'][1]}"
                     f" {'OK' if entry['ok'] else 'DIFFERS'}")
        for column in entry["only_first"] + entry["only_second"]:
            lines.append(f"  column in one project only: {column}")
        for column, found in entry["columns"].items():
            if not found["ok"]:
                lines.append(f"  {column}: max diff {found['max_diff']}, tolerance "
                             f"{found['tolerance']:.3g}, {found['differing']} differing")
    lines.append(tr("OK: the projects agree.") if result["ok"]
                 else tr("FAILED: the projects differ."))
    _emit(args, dict(result), lines)
    return 0 if result["ok"] else 1


def _verify_catalog(args):
    """Check the table catalog of a store project; None when it holds none.

    A project with a catalog and no ``fov.ome.zarr`` is checked here alone;
    one with both is checked here first and its images after, by the caller.

    :returns: None to carry on with the image check, else the exit code.
    """
    import os

    from . import store
    from .qt.i18n import tr

    path = os.path.abspath(args.project)
    if not os.path.isfile(os.path.join(path, store.CATALOG)):
        return None
    try:
        held = store.open(path, verify="none")
        try:
            files = held.verify(full=args.full)
        finally:
            held.close()
    except Exception as exc:
        return _fail(args, "verify", exc)
    from .image_store import _merged_store_path

    images = os.path.isdir(str(_merged_store_path(path)))
    if args.json and not images:
        print(json.dumps({"ok": True, "catalog_files": files}))
    elif not args.json:
        print(tr("catalog files checked: {n}", n=files))
        if not images:
            print(tr("OK: every catalogued file matches."))
    return None if images else 0


def build_ops_parser() -> argparse.ArgumentParser:
    """Build the ``spacr ops`` argument parser (item 1143d).

    :returns: the parser, with the ``refill-fields``, ``complete-run`` and
        ``revote-genotypes`` subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="spacr ops", description="Commands on a finished OPS run folder.")
    commands = parser.add_subparsers(dest="command", required=True)
    refill = commands.add_parser(
        "refill-fields",
        help="run some fields of a finished well again with the run's recorded "
             "settings, and replace their rows")
    refill.add_argument("run_folder", help="the OPS run folder (dst_root) holding "
                                           "ops_run_record.json")
    refill.add_argument("--well", required=True, help="the well, as A1")
    refill.add_argument("--fields", default=None,
                        help="phenotype fields, as 12,57,60-62")
    refill.add_argument("--sbs-fields", default=None,
                        help="sequencing fields, as 3,8")
    refill.add_argument("--from-missing", action="store_true",
                        help="add the fields ops_missing_fields_<well>.parquet lists")
    refill.add_argument("--dry-run", action="store_true",
                        help="report per field (raw files, rows to add or replace, seams); "
                             "write nothing")
    refill.add_argument("--allow-code-mismatch", action="store_true",
                        help="run although the installed code is not the code the run "
                             "recorded; the refill record says so")
    refill.add_argument("--settings", default=None,
                        help="for a run folder without ops_run_record.json: the run's "
                             "settings as a JSON file")
    refill.add_argument("--code-stamp", default=None,
                        help="for such a folder: the spaCR commit the run was made with")
    refill.add_argument("--json", action="store_true",
                        help="print one machine-readable JSON document")
    complete = commands.add_parser(
        "complete-run",
        help="turn a finished cropped-site run of an earlier version into a complete "
             "spaCR project: images and masks in fov.ome.zarr, cells, calls and links in "
             "the store; nothing is segmented, measured or decoded again")
    complete.add_argument("settings", help="the run's settings file; dst_root is the run folder")
    complete.add_argument("--delete-old-masks", action="store_true",
                          help="delete each .npz mask file once its copy was read back and "
                               "found equal")
    complete.add_argument("--json", action="store_true",
                          help="print one machine-readable JSON document")
    from .ops_decode import CALL_RULES
    from .qt.i18n import tr

    revote = commands.add_parser(
        "revote-genotypes",
        help=tr("call the genotypes of finished wells again, from their stored field caches or "
                "with --from-tiles from their sequencing tiles, and replace what depends on "
                "them; a dry run unless --apply"))
    revote.add_argument("run_folder", help=tr("the OPS run folder (dst_root)"))
    revote.add_argument("--plate", required=True, help=tr("the plate the run recorded"))
    revote.add_argument("--wells", required=True,
                        help=tr("the wells, comma separated, e.g. A1,A2"))
    revote.add_argument("--rule", required=True, choices=CALL_RULES,
                        help=tr("the call rule to vote under (ops_call_rule)"))
    revote.add_argument("--from-tiles", action="store_true",
                        help=tr("decode the wells again from their sequencing tiles, with the "
                                "stored masks, and make the mitotic calls and the plate tables "
                                "again; needed for another --edge-margin. Wells of one plate may "
                                "run side by side, one command each"))
    revote.add_argument("--sequencing-source", default=None,
                        help=tr("with --from-tiles: the folder of the sequencing tiles, instead of "
                                "the recorded one; it may hold other wells and is only read"))
    revote.add_argument("--compare-backends", action="store_true",
                        help=tr("with --from-tiles, in a dry run: also compare with calls whose "
                                "registration ran on the other backend (card or CPU)"))
    revote.add_argument("--edge-margin", default=None,
                        choices=("valid_pixels", "largest_shift"),
                        help=tr("with --from-tiles: the read border, ops_read_edge_margin "
                                "(default: valid_pixels)"))
    revote.add_argument("--sample-fields", type=_field_count, default=0,
                        help=tr("with --from-tiles, in a dry run: decode this many fields of each "
                                "well, or 'all', and count what changes; after a stop the same "
                                "command goes on where it was"))
    revote.add_argument("--work-folder", default=None,
                        help=tr("with --sample-fields: where the decoded fields are kept until the "
                                "dry run is done (default: the temporary folder, TMPDIR)"))
    revote.add_argument("--workers", type=int, default=None,
                        help=tr("with --from-tiles: fields decoded at once (default: as recorded)"))
    revote.add_argument("--cpu", action="store_true",
                        help=tr("with --from-tiles: do not use the graphics card"))
    how = revote.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true", default=True,
                     help=tr("compare and count only; the default"))
    how.add_argument("--apply", action="store_true",
                     help=tr("back up and replace the genotype"))
    revote.add_argument("--settings", default=None,
                        help=tr("the run's settings as a JSON file, instead of the recorded ones"))
    revote.add_argument("--json", action="store_true",
                        help=tr("print one machine-readable JSON document"))
    return parser


def _field_count(text: str):
    """``--sample-fields``: a number of fields, or ``all``."""
    return "all" if text.strip().lower() == "all" else int(text)


def _ops_result(args) -> dict:
    """The result of the ``spacr ops`` subcommand of ``args``."""
    from .ops_run_infra import refill_fields, revote_genotypes

    if args.command == "complete-run":
        return _complete_run(args)
    if args.command == "revote-genotypes":
        given = [name for name, value in (
            ("--edge-margin", args.edge_margin), ("--sample-fields", args.sample_fields),
            ("--sequencing-source", args.sequencing_source),
            ("--compare-backends", args.compare_backends), ("--work-folder", args.work_folder),
            ("--workers", args.workers), ("--cpu", args.cpu)) if value]
        if given and not args.from_tiles:
            from .qt.i18n import tr

            raise ValueError(tr("{names} needs --from-tiles", names=", ".join(given)))
        return revote_genotypes(args.run_folder, plate=args.plate, wells=args.wells.split(","),
                                rule=args.rule, apply=args.apply, settings_path=args.settings,
                                from_tiles=args.from_tiles,
                                edge_margin=args.edge_margin or "valid_pixels",
                                fields=args.sample_fields, workers=args.workers,
                                gpu=False if args.cpu else None,
                                source=args.sequencing_source, across=args.compare_backends,
                                work=args.work_folder)
    return refill_fields(
        args.run_folder, args.well, fields=args.fields, sbs_fields=args.sbs_fields,
        from_missing=args.from_missing, dry_run=args.dry_run,
        allow_code_mismatch=args.allow_code_mismatch,
        settings_path=args.settings, code_stamp=args.code_stamp)


def _complete_run(args) -> dict:
    """Run ``spacr ops complete-run`` (item 1221): its masks, links and deleted files."""
    from .cpg_full import complete_cpg_run

    result = complete_cpg_run(args.settings, delete_old=args.delete_old_masks)
    return {"masks": result["masks"]["fields"], "deleted": result["deleted"],
            "links": {well: r["merge"]["links"] for well, r in result["run"]["wells"].items()}}


def _refill_lines(result) -> list:
    """The text report of a field refill or its dry run."""
    out = [f"well {result['well']}: {'dry run, nothing written' if result['dry_run'] else 'refilled'}"
           + (" (code differs from the run's; allowed)" if result["code_mismatch"] else "")]
    if result["record"]["reconstructed"]:
        out.append(f"  run record reconstructed: settings from {result['record']['settings']}, "
                   f"code stamp from {result['record']['code_stamp']}")
    for kind in ("phenotype", "sbs"):
        for field in result["inspect"][kind]:
            raw = ("raw files present and intact" if field["intact"] else
                   f"raw files absent {field['absent']} or damaged "
                   f"{[p['path'] for p in field['problems']]}")
            add = field["rows_to_add"]
            out.append(f"  {kind} field {field['field']}: {raw}; "
                       f"rows to add {'unknown until measured' if add is None else add}, "
                       f"to replace {field['rows_to_replace']}"
                       + ("; complete" if field["complete"] else ""))
    if result["inspect"]["seams"]:
        out.append("  seams to own again: " + ", ".join(
            f"{a}-{b}" for a, b in result["inspect"]["seams"]))
    for table, counts in (result.get("rows") or {}).items():
        out.append(f"  {table}: {counts['added']} added, {counts['replaced']} replaced, "
                   f"{counts['removed']} removed")
    return out


def ops_main(argv=None) -> int:
    """Run ``spacr ops``: ``refill-fields`` (item 1143d), ``complete-run`` (item 1221) or ``revote-genotypes`` (item 1272).

    See :func:`spacr.ops_run_infra.refill_fields`,
    :func:`spacr.cpg_full.complete_cpg_run` and
    :func:`spacr.ops_run_infra.revote_genotypes`.

    :param argv: the arguments after ``ops``; None reads the process arguments.
    :returns: 0 on success, 1 when the command failed.
    :raises SystemExit: status 2 for invalid arguments.
    """
    args = build_ops_parser().parse_args(argv)
    from .ops_run_infra import revote_lines

    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = _ops_result(args)
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        else:
            print(f"ops {args.command} FAILED: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"ok": True, **result}, indent=1, sort_keys=True, default=str))
    else:
        lines = ([f"{name}: {value}" for name, value in result.items()]
                 if args.command == "complete-run" else revote_lines(result)
                 if args.command == "revote-genotypes" else _refill_lines(result))
        for line in lines:
            print(line)
    return 0



def main(argv=None) -> int:
    """Run ``spacr store``.

    :param argv: the arguments after ``store``; None reads the process arguments.
    :returns: 0 when the command succeeded, 1 on any mismatch or error.
    :raises SystemExit: status 2 for invalid arguments.
    """
    from .image_store import verify_project
    from .qt.i18n import tr

    args = build_parser().parse_args(argv)
    if args.command != "verify":
        return _run_other(args)
    catalog = _verify_catalog(args)
    if catalog is not None:
        return catalog
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = verify_project(args.project, originals=not args.no_originals)
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        else:
            print(tr("store verify FAILED: {error}", error=exc), file=sys.stderr)
        return 1
    ok = not report["mismatches"]
    if args.json:
        print(json.dumps(dict(report, ok=ok), indent=1, sort_keys=True))
        return 0 if ok else 1
    print(tr("fields checked: {n}", n=report["fields"]))
    print(tr("planes checked against their recorded checksums: {n}", n=report["planes"]))
    print(tr("planes compared with their original images: {n}",
             n=report["originals_compared"]))
    for name in report["unrecorded"]:
        print(tr("no checksum recorded (written before checksums): {name}", name=name))
    for note in report["notes"]:
        print(tr("note: {note}", note=note))
    for problem in report["mismatches"]:
        print(tr("MISMATCH: {problem}", problem=problem))
    if ok:
        print(tr("OK: every stored channel plane matches."))
        return 0
    print(tr("FAILED: {n} mismatched plane(s).", n=len(report["mismatches"])))
    return 1


if __name__ == "__main__":
    sys.exit(main())
