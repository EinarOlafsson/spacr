"""Re-run measure, merge and tables on a COPY of an OPS run and diff the store.

Acceptance check for the rescued-edge-cell fix: a rescued seam cell whose
mask reaches its new field's edge (Home FINAL_A1, site 203, labels 1896 and
1897) was owned in ``ops_cross_field`` and linked in ``ops_merge`` but got
no row in the store ``cell``, ``nucleus`` and ``cytoplasm`` tables.

What it does:

1. copies the run folder to ``--copy-to`` (never runs anything in place;
   refuses a destination that exists or lies inside the run folder).
   ``--share NAME`` symlinks a top-level entry instead of copying it (only
   for entries the phases only read, such as a large ``fov.ome.zarr``);
2. runs ``--phases`` (default ``ph_measure,merge,ph_tables``) on the copy
   through :func:`spacr.ops_engine.run_ops`, for ``--well`` only, with the
   run's settings (``--settings`` file, else the settings the store
   recorded for the well's ``cell`` part) and ``dst_root`` set to the copy;
3. diffs every store table the well has (``cell``, ``nucleus``,
   ``cytoplasm``, ``cell_wide``, ``merge``) between the original and the
   copy, keyed by field and object label: the rows only in the copy, the
   rows only in the original, and every column of the common rows compared
   value for value (Arrow equality, so float bits and nulls count);
4. counts directly every owner copy of the cross-field table (not cut at
   its edge) without a ``cell`` row, linked or not (``owners_unmeasured``),
   and checks the store invariant on the copy: every owner copy (cross-field
   table) that ``merge`` links has a ``cell`` row, unless the mask pass
   cuts it at its field edge and it is not a rescued cell;
5. with ``--expect SITE:LABEL,...`` checks those cells are measured in the
   copy (and says whether the original had them).

Exit status 0 when the invariant holds, every expected cell is measured,
the only rows added are expected cells (or rescued owners when no
``--expect`` is given), no row was lost and every common value is
identical; 1 otherwise. A JSON report is written with ``--report``.

Home acceptance (A1, f203)::

    python tools/check_rescued_measured.py \\
        /mnt/wd4tb/scratch/final_A1_runs/45a81f08 --well A1 \\
        --copy-to /mnt/wd4tb/scratch/final_A1_runs/45a81f08_rescue_check \\
        --expect 203:1896,203:1897 --report rescue_check.json

RAM: one table of one well at a time, read a batch of columns at a time
(``--columns-per-batch``, default 64), plus what the phases need.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

KEY = ("fieldID", "object_label")
TABLES = ("cell", "nucleus", "cytoplasm", "cell_wide", "merge")


def parse_expect(text: Optional[str]) -> List[Tuple[int, int]]:
    """``"203:1896,203:1897"`` as ``[(203, 1896), (203, 1897)]``."""
    out = []
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        site, _, label = item.partition(":")
        if not label:
            raise SystemExit(f"--expect wants SITE:LABEL, got {item!r}")
        out.append((int(site), int(label)))
    return out


def copy_run(run: str, copy_to: str, share: Sequence[str] = ()) -> str:
    """Copy ``run`` to ``copy_to``; entries named in ``share`` are symlinked.

    :raises SystemExit: when ``copy_to`` exists, or lies inside ``run``.
    """
    run = os.path.realpath(run)
    target = os.path.realpath(copy_to)
    if os.path.exists(target):
        raise SystemExit(f"{target} exists; give a new folder for the copy")
    if target == run or target.startswith(run + os.sep):
        raise SystemExit(f"{target} lies inside the run folder {run}")
    missing = [s for s in share if not os.path.exists(os.path.join(run, s))]
    if missing:
        raise SystemExit(f"--share names entries the run lacks: {missing}")
    os.makedirs(target)
    for name in sorted(os.listdir(run)):
        source = os.path.join(run, name)
        dest = os.path.join(target, name)
        if name in share:
            os.symlink(source, dest)
        elif os.path.isdir(source) and not os.path.islink(source):
            shutil.copytree(source, dest, symlinks=True)
        else:
            shutil.copy2(source, dest, follow_symlinks=False)
    return target


def store_parts(run: str, well: str) -> Dict[str, str]:
    """``table -> absolute part path`` of one well, from the store catalog."""
    from spacr import store

    folder = os.path.join(run, "measurements")
    catalog = os.path.join(folder, store.CATALOG)
    if not os.path.isfile(catalog):
        raise SystemExit(f"no store catalog at {catalog}")
    conn = store._connect(catalog, read_only=True)
    try:
        rows = conn.execute(
            "SELECT table_name, path FROM spacr_files WHERE well = ? AND "
            "kind = 'parquet'", [str(well)]).fetchall()
    finally:
        conn.close()
    found: Dict[str, str] = {}
    for table, path in rows:
        if str(table) in TABLES:
            if str(table) in found:
                raise SystemExit(f"the store holds two {table} parts of well {well}")
            found[str(table)] = os.path.join(folder, str(path))
    return found


def recorded_settings(run: str, well: str) -> Dict[str, Any]:
    """The settings the store recorded for the run that wrote the well's ``cell`` part."""
    from spacr import store

    catalog = os.path.join(run, "measurements", store.CATALOG)
    conn = store._connect(catalog, read_only=True)
    try:
        row = conn.execute(
            "SELECT r.settings FROM spacr_files f JOIN spacr_runs r "
            "ON f.run_id = r.run_id WHERE f.well = ? AND f.table_name = 'cell' "
            "AND f.kind = 'parquet'", [str(well)]).fetchone()
    finally:
        conn.close()
    if not row or not row[0]:
        raise SystemExit("the store recorded no settings for the cell part; "
                         "pass --settings")
    return dict(json.loads(row[0]))


def rerun(copy: str, well: str, phases: Sequence[str],
          settings: Dict[str, Any]) -> Dict[str, Any]:
    """Run ``phases`` for ``well`` on the copy."""
    from spacr import ops_engine

    chosen = dict(settings)
    chosen.pop(getattr(ops_engine, "_PH_MITOTIC_STAMP_KEY", ""), None)
    chosen["dst_root"] = copy
    return ops_engine.run_ops(chosen, wells=[well], phases=list(phases))


def _key_of(table) -> List[Tuple[int, int]]:
    """``(field, object_label)`` of every row of an Arrow table."""
    if "fieldID" in table.column_names:
        fields = [int(str(f)[1:]) for f in table.column("fieldID").to_pylist()]
        labels = [int(v) for v in table.column("object_label").to_pylist()]
    else:
        fields = [int(v) for v in table.column("site").to_pylist()]
        labels = [int(v) for v in table.column("label").to_pylist()]
    return list(zip(fields, labels))


def diff_table(old_path: str, new_path: str, columns_per_batch: int = 64
               ) -> Dict[str, Any]:
    """Rows added, rows lost and differing columns of one table part."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    old_file, new_file = pq.ParquetFile(old_path), pq.ParquetFile(new_path)
    old_names = old_file.schema_arrow.names
    new_names = new_file.schema_arrow.names
    key_columns = (["fieldID", "object_label"] if "fieldID" in old_names
                   else ["site", "label"])
    old_keys = _key_of(old_file.read(columns=key_columns))
    new_keys = _key_of(new_file.read(columns=key_columns))
    if len(set(old_keys)) != len(old_keys) or len(set(new_keys)) != len(new_keys):
        raise SystemExit(f"repeated keys in {old_path} or {new_path}")
    old_at = {k: i for i, k in enumerate(old_keys)}
    new_at = {k: i for i, k in enumerate(new_keys)}
    common = sorted(set(old_at) & set(new_at))
    old_take = pa.array([old_at[k] for k in common], pa.int64())
    new_take = pa.array([new_at[k] for k in common], pa.int64())
    shared = [c for c in old_names if c in new_names]
    differing: Dict[str, int] = {}
    for start in range(0, len(shared), int(columns_per_batch)):
        batch = shared[start:start + int(columns_per_batch)]
        before = old_file.read(columns=batch).take(old_take)
        after = new_file.read(columns=batch).take(new_take)
        for name in batch:
            a, b = before.column(name), after.column(name)
            if a.type != b.type:
                differing[name] = -1
                continue
            if not a.equals(b):
                import pyarrow.compute as pc

                same = pc.fill_null(pc.equal(a, b), False)
                both_null = pc.and_(pc.is_null(a), pc.is_null(b))
                nan = (pc.and_(pc.is_nan(a), pc.is_nan(b))
                       if pa.types.is_floating(a.type) else None)
                ok = pc.or_(same, both_null)
                if nan is not None:
                    ok = pc.or_(ok, pc.fill_null(nan, False))
                bad = len(ok) - pc.sum(pc.cast(ok, pa.int64())).as_py()
                if bad:
                    differing[name] = int(bad)
        del before, after
    return {"rows_old": len(old_keys), "rows_new": len(new_keys),
            "added": sorted(set(new_at) - set(old_at)),
            "lost": sorted(set(old_at) - set(new_at)),
            "columns_only_old": [c for c in old_names if c not in new_names],
            "columns_only_new": [c for c in new_names if c not in old_names],
            "differing_columns": differing}


def linked_unmeasured(run: str, well: str, parts: Dict[str, str]) -> List[Tuple[int, int]]:
    """Owner copies ``merge`` links that have no ``cell`` row (the store invariant).

    An owner copy the mask pass cuts at its field edge (not a rescued one)
    is left out of the tables on purpose and not counted.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    from spacr import ops_engine

    if "merge" not in parts or "cell" not in parts:
        return []
    owners = ops_engine._ph_cross_field_owners(run, well)
    if owners is None:
        return []
    links = pq.read_table(parts["merge"], columns=["site", "label", "object_id"]
                          ).to_pandas().assign(well=well)
    cells = set(_key_of(pq.read_table(parts["cell"], columns=list(KEY))))
    measured = sorted(cells)
    missing = ops_engine._ph_linked_unmeasured(
        well, links, owners, [s for s, _ in measured], [l for _, l in measured],
        [True] * len(measured), edge_cut=ops_engine._ph_edge_cut_keys(run, well))
    return [(int(s), int(l)) for s, l in zip(missing["site"], missing["label"])] \
        if isinstance(missing, pd.DataFrame) else []


def owners_unmeasured(run: str, well: str, parts: Dict[str, str]) -> List[Tuple[int, int]]:
    """Owner copies of the cross-field table with no ``cell`` row, counted directly.

    Unlike :func:`linked_unmeasured` this does not need ``merge``: a cell
    absent from ``merge`` (not linked to a sequencing nucleus) is counted
    too. An owner copy the mask pass cuts at its field edge (not a rescued
    one) is left out of the tables on purpose and not counted.
    """
    import pyarrow.parquet as pq

    from spacr import ops_engine

    if "cell" not in parts:
        return []
    owners = ops_engine._ph_cross_field_owners(run, well)
    if owners is None or not len(owners):
        return []
    mine = owners[owners["is_owner"].astype(bool)]
    cut = ops_engine._ph_edge_cut_keys(run, well)
    cells = set(_key_of(pq.read_table(parts["cell"], columns=list(KEY))))
    wanted = {(int(s), int(l)) for s, l in zip(mine["site"], mine["label"])}
    return sorted(wanted - cells - set(cut))


def rescued_owners(run: str, well: str) -> set:
    """``(site, label)`` of every rescued owner copy of the cross-field table."""
    import pandas as pd

    from spacr import ops_engine

    table = pd.read_parquet(ops_engine._ph_cross_field_path(run, well),
                            columns=["site", "label", "is_owner", "owner_status"])
    mine = table[table["is_owner"].astype(bool)
                 & (table["owner_status"] == "rescued")]
    return set(zip(mine["site"].astype(int), mine["label"].astype(int)))


def compare(old_run: str, new_run: str, well: str,
            expect: Sequence[Tuple[int, int]] = (),
            columns_per_batch: int = 64) -> Dict[str, Any]:
    """The diff of the two runs' store tables of ``well`` and the checks; ``ok`` says if all pass."""
    old_parts = store_parts(old_run, well)
    new_parts = store_parts(new_run, well)
    report: Dict[str, Any] = {"well": well, "tables": {}}
    allowed = set(expect) if expect else rescued_owners(new_run, well)
    problems = []
    for table in TABLES:
        if table not in old_parts and table not in new_parts:
            continue
        if table not in old_parts or table not in new_parts:
            problems.append(f"{table}: present in only one store")
            continue
        found = diff_table(old_parts[table], new_parts[table], columns_per_batch)
        report["tables"][table] = found
        if found["lost"]:
            problems.append(f"{table}: {len(found['lost'])} rows lost")
        stray = [k for k in found["added"] if k not in allowed]
        if stray:
            problems.append(f"{table}: {len(stray)} unexpected added rows {stray[:10]}")
        if found["differing_columns"]:
            problems.append(f"{table}: values differ in "
                            f"{sorted(found['differing_columns'])[:20]}")
        if found["columns_only_old"] or found["columns_only_new"]:
            problems.append(f"{table}: column sets differ")
    unmeasured = linked_unmeasured(new_run, well, new_parts)
    report["linked_unmeasured"] = unmeasured
    report["linked_unmeasured_before"] = linked_unmeasured(old_run, well, old_parts)
    if unmeasured:
        problems.append(f"linked but unmeasured in the copy: {unmeasured[:10]}")
    direct = owners_unmeasured(new_run, well, new_parts)
    report["owners_unmeasured"] = direct
    report["owners_unmeasured_before"] = owners_unmeasured(old_run, well, old_parts)
    if direct:
        problems.append(f"owner cells without a cell row in the copy: {direct[:10]}")
    if expect and "cell" in new_parts:
        import pyarrow.parquet as pq

        now = set(_key_of(pq.read_table(new_parts["cell"], columns=list(KEY))))
        before = (set(_key_of(pq.read_table(old_parts["cell"], columns=list(KEY))))
                  if "cell" in old_parts else set())
        report["expected"] = [{"site": s, "label": l, "measured_now": (s, l) in now,
                               "measured_before": (s, l) in before}
                              for s, l in expect]
        absent = [k for k in expect if k not in now]
        if absent:
            problems.append(f"expected cells still not measured: {absent}")
    report["problems"] = problems
    report["ok"] = not problems
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line entry; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="the run folder (dst_root); never written")
    parser.add_argument("--well", required=True)
    parser.add_argument("--copy-to", required=True,
                        help="a new folder for the copy the phases run on")
    parser.add_argument("--phases", default="ph_measure,merge,ph_tables")
    parser.add_argument("--settings", default=None,
                        help="the run's settings file; else the store's record")
    parser.add_argument("--share", action="append", default=[],
                        help="a top-level entry to symlink, not copy (read-only inputs)")
    parser.add_argument("--expect", default=None, help="SITE:LABEL,... to be measured")
    parser.add_argument("--report", default=None, help="write the JSON report here")
    parser.add_argument("--columns-per-batch", type=int, default=64)
    parser.add_argument("--compare-only", action="store_true",
                        help="--copy-to already holds a re-run copy; only diff")
    args = parser.parse_args(argv)
    run = os.path.realpath(args.run)
    expect = parse_expect(args.expect)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    if args.compare_only:
        copy = os.path.realpath(args.copy_to)
    else:
        if args.settings:
            from spacr.cli import load_settings_file

            settings = load_settings_file(args.settings)
        else:
            settings = recorded_settings(run, args.well)
        copy = copy_run(run, args.copy_to, args.share)
        print(f"copied {run} -> {copy}; running {phases} for {args.well}",
              flush=True)
        rerun(copy, args.well, phases, settings)
    report = compare(run, copy, args.well, expect, args.columns_per_batch)
    text = json.dumps(report, indent=1, default=str)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            handle.write(text)
    for table, found in report["tables"].items():
        print(f"{table}: {found['rows_old']} -> {found['rows_new']} rows, "
              f"added {found['added'][:10]}, lost {len(found['lost'])}, "
              f"differing columns {len(found['differing_columns'])}")
    print(f"linked but unmeasured: before {len(report['linked_unmeasured_before'])}, "
          f"after {len(report['linked_unmeasured'])}")
    print(f"owner cells without a cell row: before "
          f"{len(report['owners_unmeasured_before'])}, "
          f"after {len(report['owners_unmeasured'])}")
    for item in report.get("expected", []):
        print(f"site {item['site']} label {item['label']}: measured before "
              f"{item['measured_before']}, now {item['measured_now']}")
    print("OK" if report["ok"] else "FAILED: " + "; ".join(report["problems"]))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
