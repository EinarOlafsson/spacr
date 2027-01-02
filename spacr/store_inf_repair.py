"""``spacr-store repair-inf``: measure again the values a float16 store turned into inf (item 1201).

Before item 1201 the store writer could keep an intensity statistic as
float16, whose largest value is 65,504; a brighter cell (a mitotic nucleus
after flat-field correction, up to 74,187 on the paper plates) was then
stored as +inf without a warning. :func:`repair_inf` finds those values,
measures the cells again from their masks and images, and puts the finite
values in place:

1. every registered part row holding +inf or -inf is found
   (:func:`spacr.store.find_inf`), and counted per table and column;
2. the code that measures them again is the commit that wrote the store
   (the ``code_sha`` the register stamps in ``spacr_runs``, or
   ``code_sha`` given here), checked out as a detached git worktree, so
   the new values match their neighbours; a store that records no commit
   is refused unless one is given;
3. each inf row is matched to its cell by the key columns its part
   holds, the layout read from the columns: Measure's ``field`` and
   ``object_label``, the OPS ``fieldID`` and ``object_label`` or ``site``
   and ``label``, else the integer ``object_key`` or the ``prcfo`` text
   key; a row of the OPS ``nucleus`` and ``cytoplasm`` tables is its
   cell's (``parent_cell_key``). A part whose key columns name different
   cells is refused whole, naming its table;
4. only the fields holding those cells are measured, by that commit's
   own phenotype measurement (``spacr.ops_engine._ph_measure_table``) in a
   separate Python process (:func:`remeasure_fields`, which this file
   holds and that process runs against the old code), each field's table
   kept in the work folder so an interrupted repair picks up where it
   stopped. A field's inputs are built the way that commit's own
   ``ph_measure`` phase built them: the engine helpers it has are used,
   and a helper added after it (``ENGINE_HELPERS``) is replaced by the
   path its phase took before the helper existed (item 1201d). A
   rescued cell whose commit has no seam rescue is left, with why;
5. a field is patched whole or not at all: every inf cell of it must
   reproduce the values the store holds in ALL its finite columns, the
   new value and the stored one cast to the dtype the column was WRITTEN
   with (:func:`_written_dtypes`, item 1201f) EQUAL
   (or within a relative ``tolerance`` when one is given); one cell that
   does not refuses the field, with the columns it differs in (item
   1201e). Only infinite values are replaced; a cell whose images give
   inf again stays as it is;
6. the parts are rewritten in one register transaction
   (:func:`spacr.store.patch_values`), a float16 column first widened to
   float32 for the whole table when a new value does not fit it;
7. the rewritten parts are compared with copies taken before
   (:func:`spacr.store.store_diff` with the patched cells and widened
   columns), which must show that nothing else changed.

Running it again finds no inf it can repair and changes nothing.

A dry run writes nothing to the store, but it does measure one field:
the first field holding inf cells (a field of cells that were not
rescued first) is measured again by the commit in the work folder, and
every one of its cells must reproduce all its stored finite columns, so a
commit that cannot measure the store is found before a repair is
applied (``measure_check`` in the report, item 1201d).
"""
from __future__ import annotations

import json
import os
import re
import logging
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: Where a failed cleanup of the work folder is reported (item 1335).
LOG = logging.getLogger("spacr.store_inf_repair")


import numpy as np

__all__ = ["repair_inf", "remeasure_fields", "inf_counts", "feature_families",
           "recompute_families", "restore_families", "recompute_status",
           "remove_columns", "restore_columns"]

#: The files whose code measures a phenotype field; a difference between
#: the commit used and the current checkout in any of them is reported.
MEASURE_FILES = ("spacr/measure.py", "spacr/ops_sample.py",
                 "spacr/ops_engine.py", "spacr/ops_flatfield.py",
                 "spacr/ops_field_store.py")

#: The bootstrap the measuring process runs: the old checkout first on the
#: path, then :func:`remeasure_fields` of this file, given the job file.
_BOOT = ("import runpy, sys; sys.path.insert(0, sys.argv[1]); "
         "runpy.run_path(sys.argv[2])['remeasure_fields'](sys.argv[3])")

#: The ``spacr.ops_engine`` helpers the measuring process can call, with
#: the item (and nightly date) that added each. A commit older than one of
#: them builds that input the way its ``ph_measure`` phase did before the
#: helper existed (item 1201d); the commit always does the measuring.
ENGINE_HELPERS = {
    "_ph_channels": "OPS phenotype path, 2026-11-05 (required)",
    "_ph_measure_table": "item 872, 2026-11-09 (required)",
    "_ph_secondary_by_site": "item 871, 2026-11-09",
    "_ph_flatfield_mode": "items 852/853/857, 2026-11-08",
    "_ph_flat_folder": "items 852/853/857, 2026-11-08",
    "_ph_secondary": "item 871, 2026-11-09",
    "_ph_acquisitions": "2026-11-09",
    "_ph_acquisition_index": "2026-11-09",
    "_index_tiles": "item 372, 2026-09-15",
    "_ph_object_roles": "item 970, 2026-11-17",
    "_ph_use_acquisition": "2026-11-14",
    "_ph_profile_features": "2026-11-12",
    "_ph_granularity_subsample": "2026-11-12",
    "_ph_mask_paths": "OME-Zarr masks, 2026-11-20",
    "_ph_pairing_options": "item 1024, 2026-11-25",
    "_ph_fragments_path": "item 1024, 2026-11-25",
    "_ph_outside_rule_option": "2026-11-25",
    "_cached_tile_index": "item 0ap, 2026-11-24",
    "_ph_store_source": "item 1077, 2026-11-29",
    "_ph_rescue_files": "item 1139, 2026-12-03",
    "_ph_measure_options": "item 1139, 2026-12-03",
    "_ph_measure_task": "item 1139, 2026-12-03",
    "_ph_rescue_path": "item 1139, 2026-12-03",
    "_ph_field_transforms": "item 1212, 2026-12-11",
    "_ph_field_reads": "item 1212, 2026-12-11",
    "_ph_apply_transform": "item 1212, 2026-12-11",
    "_ph_reads_warp": "item 1212, 2026-12-11",
    "_ph_lists_fragments": "item 1214, 2026-12-12",
}

#: The helpers without which no field can be measured by the commit.
_REQUIRED_HELPERS = ("_ph_channels", "_ph_measure_table")


def inf_counts(found: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    """``table -> {column: values holding inf}`` of :func:`spacr.store.find_inf`.

    :param found: the parts :func:`spacr.store.find_inf` returned.
    :returns: the counts, tables and columns sorted.
    """
    counts: Dict[str, Dict[str, int]] = {}
    for part in found:
        mine = counts.setdefault(part["table"], {})
        for name, rows in part["columns"].items():
            mine[name] = mine.get(name, 0) + len(rows)
    return {t: dict(sorted(c.items())) for t, c in sorted(counts.items())}


def _git(repo: str, *args: str, check: bool = True) -> str:
    """The stripped output of ``git -C repo args``.

    :raises spacr.store.StoreError: when ``check`` and git fails.
    """
    from .store import StoreError

    done = subprocess.run(["git", "-C", repo, *args], capture_output=True,
                          text=True, timeout=600)
    if check and done.returncode:
        raise StoreError(f"git {' '.join(args)} failed in {repo}: "
                         f"{done.stderr.strip()[-400:]}")
    return done.stdout.strip() if not done.returncode else ""


def _runs(project: str) -> Dict[str, Dict[str, Any]]:
    """``part path -> {"run_id", "code_sha", "settings"}`` from the store's catalog."""
    from .store import CATALOG, _connect

    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        columns = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE "
            "table_name = 'spacr_runs'").fetchall()}
        sha = "r.code_sha" if "code_sha" in columns else "NULL"
        rows = conn.execute(
            f"SELECT f.path, f.run_id, {sha}, r.settings FROM spacr_files f "
            "LEFT JOIN spacr_runs r ON f.run_id = r.run_id WHERE "
            "f.kind = 'parquet'").fetchall()
    finally:
        conn.close()
    return {path: {"run_id": run, "code_sha": code,
                   "settings": json.loads(settings) if settings else None}
            for path, run, code, settings in rows}


def _resolve_code(found, runs, code_sha: Optional[str]) -> Tuple[str, List[str]]:
    """The one commit that measures every part again, and notes about it.

    :raises spacr.store.StoreError: when a part's run records no commit and none is
        given, or the parts were written by different commits.
    """
    from .store import StoreError

    notes: List[str] = []
    if code_sha:
        return code_sha.replace("+dirty", ""), notes
    stamps = set()
    for part in found:
        run = runs.get(part["path"]) or {}
        stamp = run.get("code_sha")
        if not stamp:
            raise StoreError(
                f"the store does not record which spaCR commit wrote "
                f"{part['path']} (run {run.get('run_id')}); give "
                "--code-sha with the commit that run used, so the cells are "
                "measured by the same code as their neighbours")
        stamps.add(stamp)
    if len(stamps) > 1:
        raise StoreError(
            f"the parts holding inf were written by {len(stamps)} commits "
            f"({', '.join(sorted(stamps))}); repair one table or plate at a "
            "time, or give --code-sha")
    stamp = stamps.pop()
    if stamp.endswith("+dirty"):
        notes.append(f"the run was written from {stamp[:-6]} with "
                     "uncommitted edits; that commit measures again")
    return stamp.replace("+dirty", ""), notes


def _checkout(repo: str, sha: str, work: str) -> str:
    """A detached worktree of ``sha`` in ``work``, made once and reused.

    :raises spacr.store.StoreError: when ``repo`` does not hold the commit.
    """
    from .store import StoreError

    if subprocess.run(["git", "-C", repo, "cat-file", "-e",
                       f"{sha}^{{commit}}"], capture_output=True).returncode:
        raise StoreError(
            f"commit {sha} is not in {repo}; fetch it there first (git fetch "
            "origin), or give --repo with a checkout that holds it")
    full = _git(repo, "rev-parse", f"{sha}^{{commit}}")
    path = os.path.join(work, f"code-{full[:12]}")
    if os.path.isdir(path) and _git(path, "rev-parse", "HEAD",
                                    check=False) == full:
        return path
    if os.path.exists(path):
        _git(repo, "worktree", "remove", "--force", path, check=False)
        shutil.rmtree(path, ignore_errors=True)
    _git(repo, "worktree", "add", "--detach", path, full)
    return path


def _code_differs(repo: str, sha: str) -> List[str]:
    """The measure files that differ between ``sha`` and the current checkout's commit."""
    changed = _git(repo, "diff", "--name-only", sha, "HEAD", "--",
                   *MEASURE_FILES, check=False)
    return [line for line in changed.splitlines() if line]


#: The columns that can name a cell's field: Measure's integer ``field``
#: (which the store writer derives from ``fieldID`` since item 1148), the
#: OPS ``ph_tables`` text ``fieldID`` (``'f<n>'``) and the OPS ``site``.
_FIELD_KEYS = ("field", "fieldID", "site")

#: The columns that can name a cell's label in its field: Measure's and
#: ``ph_tables``' ``object_label``, the OPS ``label``.
_LABEL_KEYS = ("object_label", "label")

#: The integer cell key's bits below the field and below the well
#: (:func:`spacr.ops_run_infra.integer_cell_key`).
_LABEL_BITS, _FIELD_BITS = 20, 24


def _cell_key_parts(value, well: str) -> Optional[Tuple[int, int]]:
    """``(field, label)`` of an integer cell key of ``well``, or None when ``value`` is not one.

    The inverse of :func:`spacr.ops_run_infra.integer_cell_key`,
    ``((row * 100 + column) * 2**24 + field) * 2**20 + label``: the row
    and column it holds must be the well's.
    """
    from .schema import parse_well

    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < 0):
        return None
    value = int(value)
    try:
        row, column = parse_well(well, strict=True)
    except (ValueError, TypeError):
        return None
    if value >> (_LABEL_BITS + _FIELD_BITS) != int(row[1:]) * 100 + int(column[1:]):
        return None
    return ((value >> _LABEL_BITS) & (2 ** _FIELD_BITS - 1),
            value & (2 ** _LABEL_BITS - 1))


def _prcfo_parts(value, well: str) -> Optional[Tuple[int, int]]:
    """``(field, label)`` of a ``prcfo`` text key of ``well`` (``..._r1_c1_f3_o7``), or None when it is not one."""
    from .schema import parse_well

    found = re.search(r"_r(\d+)_c(\d+)_f(\d+)(?:_t\d+)?_o(\d+)$", str(value or ""))
    try:
        row, column = parse_well(well, strict=True)
    except (ValueError, TypeError):
        return None
    if not found or (int(found[1]), int(found[2])) != (int(row[1:]),
                                                         int(column[1:])):
        return None
    return int(found[3]), int(found[4])


def _key_number(name: str, value) -> Optional[int]:
    """The whole number a field or label key holds (``'f3'`` is 3 in ``fieldID``), or None."""
    if value is None:
        return None
    if name == "fieldID":
        found = re.fullmatch(r"[fF]?(\d+)", str(value).strip())
        return int(found[1]) if found else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if np.isfinite(number) and number == int(number) else None


def _key_layout(names: Sequence[str]) -> Dict[str, Any]:
    """Which columns of a part name each row's field and label: its key layout.

    Read from the part's columns, never from a table name:

    * ``measure``: ``field`` and ``object_label``, Measure's layout and
      every store table written since item 1148 (``fieldID`` and ``site``
      beside them must agree with them);
    * ``ops_fieldID``: ``fieldID`` (``'f<n>'``) and ``object_label``, the
      OPS ``ph_tables`` layout before item 1148 derived ``field``;
    * ``ops_site``: ``site`` and ``label``, the OPS cell keys;
    * ``object_key``: no field or label column, so the integer cell key
      (:func:`spacr.ops_run_infra.integer_cell_key`) is read back, its row
      and column checked against the well;
    * ``prcfo``: no field or label column and no ``object_key``, so the
      ``prcfo`` text key (``..._r1_c1_f3_o7``) is read back the same way.

    Every field column a part holds (and every label column) must give the
    same number in a row; a part where they disagree is ambiguous and is
    refused (``_resolve_cell``). A part with ``parent_cell_key`` (the
    OPS ``nucleus`` and ``cytoplasm`` tables) holds one row per cell, the
    cell's ``object_key`` there: the row is measured again as that cell.

    :param names: the part's column names.
    :returns: ``{"layout", "fields", "labels", "parent", "keys"}``:
        ``layout`` one of the names above or None when the part has no key
        to find a cell by; ``fields`` and ``labels`` the field and label
        columns it holds; ``parent`` whether it has ``parent_cell_key``;
        ``keys`` a description of the key columns used.
    """
    names = set(names)
    fields = [n for n in _FIELD_KEYS if n in names]
    labels = [n for n in _LABEL_KEYS if n in names]
    parent = "parent_cell_key" in names
    if fields and labels:
        layout = ("measure" if "field" in fields and "object_label" in labels
                  else "ops_fieldID" if "fieldID" in fields
                  and "object_label" in labels
                  else "ops_site" if "site" in fields and "label" in labels
                  else "mixed")
        used = f"{' = '.join(fields)} and {' = '.join(labels)}"
    elif "object_key" in names:
        layout, used = "object_key", "the integer object_key"
    elif "prcfo" in names:
        layout, used = "prcfo", "the prcfo text key"
    else:
        layout, used = None, "none"
    if layout and parent:
        used += ", each row its cell's (parent_cell_key)"
    return {"layout": layout, "fields": fields, "labels": labels,
            "parent": parent, "keys": used}


def _resolve_cell(keys: Mapping[str, Any], layout: Mapping[str, Any],
                  table: str, well: str) -> Tuple[Optional[Tuple[int, int]], str, bool]:
    """``((field, label), "", False)`` of one row's cell, or ``(None, why, ambiguous)``.

    :param keys: the row's key values (:func:`spacr.store.find_inf`).
    :param layout: ``_key_layout`` of its part.
    :param table: the table, named in the reason.
    :param well: the part's well, which an integer or text key must name.
    """
    if layout["layout"] is None:
        return None, (f"no field and object_label keys: table {table} holds "
                      f"none of {', '.join(_FIELD_KEYS)} with "
                      f"{' or '.join(_LABEL_KEYS)}, and no object_key or "
                      "prcfo"), False
    if layout["fields"] and layout["labels"]:
        found = []
        for names in (layout["fields"], layout["labels"]):
            values = {n: _key_number(n, keys.get(n)) for n in names}
            empty = [n for n, v in values.items() if v is None]
            if empty:
                return None, (f"table {table}: no whole number in "
                              f"{', '.join(empty)} ({keys.get(empty[0])!r})"), False
            if len(set(values.values())) > 1:
                return None, (f"ambiguous keys in table {table}: "
                              + " and ".join(f"{n} {keys.get(n)!r}"
                                             for n in names)
                              + " name different cells"), True
            found.append(next(iter(values.values())))
        cell = (found[0], found[1])
    else:
        name = layout["layout"]
        reader = _cell_key_parts if name == "object_key" else _prcfo_parts
        cell = reader(keys.get(name), well)
        if cell is None:
            return None, (f"no field and object_label keys: table {table} "
                          f"has no field or label column, and its {name} "
                          f"{keys.get(name)!r} is not a cell key of well "
                          f"{well}"), False
    if layout["parent"]:
        owner = _cell_key_parts(keys.get("parent_cell_key"), well)
        if owner is None or owner[0] != cell[0]:
            return None, (f"ambiguous keys in table {table}: parent_cell_key "
                          f"{keys.get('parent_cell_key')!r} is not a cell of "
                          f"field {cell[0]} of well {well}"), True
        cell = owner
    return cell, "", False


def _targets(found, project: str, layouts: Optional[Dict[str, Any]] = None):
    """The fields to measure again and, for each inf cell, where it is.

    Each part's key layout is read from its columns (``_key_layout``).
    A part whose keys are ambiguous (two field columns, or two label
    columns, naming different cells in a row) is refused whole.

    :param found: :func:`spacr.store.find_inf`.
    :param project: the store folder.
    :param layouts: filled, when given, with ``table -> {key layout
        description: parts}``.
    :returns: ``(fields, cells, refused)``: ``fields`` maps ``(plate,
        well, site, rescued)`` to the labels to measure; ``cells`` lists
        ``{"path", "table", "row", "site", "label", "rescued", "columns"}``;
        ``refused`` the rows whose cell the keys do not name, each with
        ``why``.
    """
    import pyarrow.parquet as pq

    fields: Dict[tuple, set] = {}
    cells: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    for part in found:
        layout = _key_layout(pq.read_schema(os.path.join(
            project, part["path"])).names)
        if layouts is not None:
            mine = layouts.setdefault(part["table"], {})
            text = f"{layout['layout'] or 'none'}: {layout['keys']}"
            mine[text] = mine.get(text, 0) + 1
        by_row: Dict[int, List[str]] = {}
        for name, rows in part["columns"].items():
            for row in rows:
                by_row.setdefault(int(row), []).append(name)
        here, out, ambiguous = [], [], None
        for row, names in sorted(by_row.items()):
            keys = part["keys"].get(row) or part["keys"].get(str(row)) or {}
            cell, why, unclear = _resolve_cell(keys, layout, part["table"],
                                               str(part["well"]))
            if unclear and ambiguous is None:
                ambiguous = f"{why} (row {row}); the part is refused whole"
            if cell is None:
                out.append({"path": part["path"], "table": part["table"],
                            "row": row, "why": why})
                continue
            here.append({"path": part["path"], "table": part["table"],
                         "plate": part["plate"], "well": part["well"],
                         "row": row, "site": cell[0], "label": cell[1],
                         "rescued": keys.get("rescue_source_field") is not None,
                         "columns": sorted(names)})
        if ambiguous is not None:
            refused += [{"path": part["path"], "table": part["table"],
                         "row": row, "why": ambiguous} for row in sorted(by_row)]
            continue
        refused += out
        for cell in here:
            key = (cell["plate"], cell["well"], cell["site"], cell["rescued"])
            fields.setdefault(key, set()).add(cell["label"])
            cells.append(cell)
    return fields, cells, refused


def _field_file(out: str, plate: str, well: str, site: int,
                rescued: bool) -> str:
    """Where the measuring process keeps one field's measured rows."""
    kind = "rescue" if rescued else "site"
    return os.path.join(out, str(plate), str(well), f"{kind}-{site}.parquet")


def _takes(function, count: int) -> bool:
    """Whether ``function`` accepts ``count`` positional arguments.

    :param function: a callable of the commit measured with.
    :param count: the number of positional arguments.
    """
    import inspect

    try:
        inspect.signature(function).bind(*([None] * count))
    except TypeError:
        return False
    except ValueError:
        return True
    return True


def _tile_index(engine, destination: str, root: str, scheme: str,
                chosen: Optional[str]):
    """The tile index of ``root`` the way the commit's run walked it.

    :param engine: the commit's ``spacr.ops_engine``.
    :param destination: the run folder.
    :param root: the phenotype folder.
    :param scheme: ``'uncycled'`` or ``'cycled'``.
    :param chosen: the acquisition chosen, or None.
    :returns: ``{well: {cycle: {site: files}}}``, empty when nothing is found.
    """
    cached = getattr(engine, "_cached_tile_index", None)
    if cached is not None:
        return (cached(destination, root, scheme, chosen) if _takes(cached, 4)
                else cached(destination, root, scheme))
    walk = getattr(engine, "_index_tiles", None)
    if walk is None:
        return {}
    return walk(root, scheme, chosen) if _takes(walk, 3) else walk(root, scheme)


def _tile_files(engine, settings: Mapping[str, Any], destination: str,
                well: str) -> Dict[int, Any]:
    """``{site: tile files}`` of one well, as the commit's ``ph_measure`` phase found them.

    The commit's ``_ph_rescue_files`` (item 1139) when it has it; before
    that, the phenotype index its run built (``_ph_acquisition_index`` for
    several acquisitions, else ``_cached_tile_index`` or ``_index_tiles``
    over the uncycled and then the cycled layout), the well's first cycle.

    :param engine: the commit's ``spacr.ops_engine``.
    :param settings: the run settings.
    :param destination: the run folder.
    :param well: the well.
    """
    if hasattr(engine, "_ph_rescue_files"):
        return engine._ph_rescue_files(settings, destination, well)
    root = settings.get("phenotype_source")
    if not root or not os.path.isdir(str(root)):
        return {}
    acquisitions = (engine._ph_acquisitions(settings)
                    if hasattr(engine, "_ph_acquisitions") else None)
    if acquisitions is not None:
        indexer = engine._ph_acquisition_index
        found = (indexer(str(root), acquisitions, destination)
                 if _takes(indexer, 3) else indexer(str(root), acquisitions))
        index = found[0] if isinstance(found, tuple) else found
    else:
        chosen = (engine._ph_use_acquisition(settings)
                  if hasattr(engine, "_ph_use_acquisition") else None)
        index = (_tile_index(engine, destination, str(root), "uncycled", chosen)
                 or _tile_index(engine, destination, str(root), "cycled",
                                chosen))
    per_well = (index or {}).get(well) or {}
    return dict(per_well.get(min(per_well), {})) if per_well else {}


def _files_not_stored(engine, settings: Mapping[str, Any], destination: str, plate: str,
                      well: str, plate_store: str, has, files: Mapping[int, Any]) -> Dict[int, Any]:
    """The tile files of the fields whose images are not in ``fov.ome.zarr`` (item 1283).

    A stored field is measured from the project, and its tiles only named the
    channels its recorded shifts belong to. A commit before item 1279 dropped
    the shift of a channel whose tile was gone, so a stored field gets no
    files: the recorded shifts name their channels themselves.

    :param has: the ``ENGINE_HELPERS`` the engine holds; without
        ``_ph_store_source`` the commit reads tiles only, and all are kept.
    :param files: ``{site: tile files}`` of the well (:func:`_tile_files`).
    """
    if "_ph_store_source" not in has or not plate_store:
        return dict(files)
    return {site: found for site, found in files.items() if not engine._ph_store_source(
        plate_store, plate, well, int(site),
        _mask_path(engine, settings, destination, plate, well, int(site), plate_store))}


def _measure_options(engine, settings: Mapping[str, Any],
                     secondary: bool, warp: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The ``ph_measure`` options of the commit: its ``_ph_measure_options``, or what its phase read before that helper.

    :param engine: the commit's ``spacr.ops_engine``.
    :param settings: the run settings.
    :param secondary: the well has a second acquisition.
    :param warp: the well's warp (``_ph_reads_warp``, item 1212), passed
        only to a commit that has it.
    """
    if hasattr(engine, "_ph_measure_options"):
        if warp and hasattr(engine, "_ph_reads_warp"):
            return dict(engine._ph_measure_options(settings, secondary, warp))
        return dict(engine._ph_measure_options(settings, secondary))

    def read(name: str, default):
        """The commit's ``name(settings)``, or ``default`` when it has no such helper."""
        helper = getattr(engine, name, None)
        return default if helper is None else helper(settings)

    return {
        "flatfield": None,
        "funk_features": bool(settings.get("ops_ph_funk_features", False)),
        "zernike": bool(settings.get("ops_ph_zernike", False)),
        "profile_features": read("_ph_profile_features", None),
        "cytoskeleton_channels": settings.get("ops_ph_cytoskeleton_channels"),
        "granularity_subsample": read("_ph_granularity_subsample", None),
        "measure_gpu": bool(settings.get("ops_ph_measure_gpu", False)),
        **read("_ph_outside_rule_option", {}),
        "secondary": read("_ph_secondary", None) if secondary else None}


def _measure_task(engine, settings: Mapping[str, Any],
                  options: Mapping[str, Any], **field: Any) -> Dict[str, Any]:
    """One field's ``ph_measure`` task: the commit's ``_ph_measure_task``, or the task its phase built before that helper.

    :param engine: the commit's ``spacr.ops_engine``.
    :param settings: the run settings, read for ``ops_ph_texture``.
    :param options: :func:`_measure_options`.
    :param field: ``site``, ``files``, ``channels``, ``mask_path``,
        ``cell_path``, ``store_source``, ``flat_folder``, ``secondary``,
        ``objects``, ``fragments_path`` and ``one_row_per_cell``.
    """
    if hasattr(engine, "_ph_measure_task"):
        return engine._ph_measure_task(settings, options, **field)
    return {"site": field["site"], "files": field["files"],
            "channels": field["channels"], "mask_path": field["mask_path"],
            "cell_path": field["cell_path"], **field["store_source"],
            "texture": bool(settings.get("ops_ph_texture", True)),
            "flat_folder": field["flat_folder"],
            "funk_features": options["funk_features"],
            "zernike": options["zernike"],
            "profile_features": options["profile_features"],
            "cytoskeleton_channels": options["cytoskeleton_channels"],
            "granularity_subsample": options["granularity_subsample"],
            "outside_rule": options.get("outside_rule"),
            "measure_gpu": options["measure_gpu"],
            "secondary": field["secondary"],
            "objects": field["objects"],
            **({"fragments_path": field["fragments_path"]}
               if field["fragments_path"] else {}),
            **({"one_row_per_cell": True} if field["one_row_per_cell"]
               else {})}


def _engine_well_dir(engine, destination: str, well: str) -> str:
    """The per-well folder of a run as ``engine`` places it: its own
    ``_well_dir`` (layout aware), or ``<destination>/<well>`` in an engine
    from before the project layout."""
    place = getattr(engine, "_well_dir", None)
    return place(destination, well) if place else os.path.join(destination, str(well))


def _part_options(run: str, well: str) -> str:
    """The record of the options a well's per-field cell tables were measured with."""
    from .project_layout import Layout

    return os.path.join(Layout.of(run).phenotype_cells(well), "part_options.json")


def _mask_path(engine, settings: Mapping[str, Any], destination: str,
               plate: str, well: str, site: int, plate_store: str) -> str:
    """The phenotype masks of one field, where the commit's ``ph_measure`` phase read them.

    Its ``_ph_mask_paths`` when it has it (with the mask folder when it
    takes one); a field it does not list is read from the plate store
    (``<run>/fov.ome.zarr``, :func:`spacr.image_store.field_key`) when that
    holds it, else from the NPZ ``phenotype_masks/site-<n>.npz``.

    :param engine: the commit's ``spacr.ops_engine``.
    :param settings: the run settings.
    :param destination: the run folder.
    :param plate: the plate.
    :param well: the well.
    :param site: the field.
    :param plate_store: the run's plate store.
    """
    paths = getattr(engine, "_ph_mask_paths", None)
    stored = {}
    if paths is not None:
        stored = (paths(destination, plate, well, settings, "phenotype_masks")
                  if _takes(paths, 5)
                  else paths(destination, plate, well, settings))
    if stored.get(site):
        return stored[site]
    try:
        from spacr.image_store import field_key
    except ImportError:
        field_key = None
    npz = os.path.join(_engine_well_dir(engine, destination, well), "phenotype_masks",
                       f"site-{site}.npz")
    if field_key is not None:
        in_store = os.path.join(plate_store, field_key(well, site))
        if os.path.exists(in_store) or not os.path.isfile(npz):
            return in_store
    return npz


def _warped_wells(db: str, settings: Mapping[str, Any], wells) -> List[str]:
    """``plate/well`` of the wells whose applied transforms have a linear part other than the identity (item 1212).

    Read with this checkout's reader (:func:`spacr.ops_engine._ph_field_transforms`)
    before the commit measures, so :func:`remeasure_fields` leaves those
    wells to a commit that warps.

    :param db: the run's measurements database.
    :param settings: the run settings.
    :param wells: ``(plate, well)`` pairs.
    """
    from . import ops_engine

    if not os.path.isfile(db) and not os.path.isdir(os.path.splitext(db)[0]):
        return []
    out = []
    for plate, well in sorted(wells):
        transforms = ops_engine._ph_field_transforms(db, plate, well, settings)
        if any(not ops_engine._ph_is_identity_m(t.get("m"))
               for site in transforms.values() for t in site.values()):
            out.append(f"{plate}/{well}")
    return out


def _left(target: str, why: str) -> None:
    """Record that a field was not measured, and why, beside where its table would be."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target + ".left.json", "w", encoding="utf-8") as handle:
        json.dump({"why": why}, handle)


def _stored_secondary_shifts(run_folder: str, plate: str,
                             wells: Sequence[str]) -> Dict[str, Dict[int, Optional[Tuple[int, int]]]]:
    """The second-acquisition shift each field of ``wells`` was stored with, read through the store.

    The ``ops_phenotype`` rows of the run hold ``secondary_dy`` and
    ``secondary_dx`` (item 871), the whole-pixel shift every reader of a
    field of a two-acquisition plate applies to the second acquisition.
    They are read with :func:`spacr.ops_store._read_rows`, which resolves
    the ``measurements.db`` pointer of the run to its store (or the
    SQLite file of an older run); the pointer itself need not exist (item 1201h).

    :param run_folder: the run folder the store belongs to.
    :param plate: the plate name.
    :param wells: the wells wanted.
    :returns: ``{well: {site: (dy, dx) or None}}``: None for a field whose
        stored shift is missing or not a finite number. A well without
        ``ops_phenotype`` rows, or rows without the shift columns, is
        absent.
    """
    from .ops_store import _read_rows
    from .ports import run_db_path

    found: Dict[str, Dict[int, Optional[Tuple[int, int]]]] = {}
    for well in wells:
        rows = _read_rows(run_db_path(run_folder), "ops_phenotype",
                          str(plate), [str(well)])
        if rows is None or rows.empty or "site" not in rows.columns:
            continue
        found[str(well)] = _shifts_of(rows)
    return found


def _shifts_of(rows) -> Dict[int, Optional[Tuple[int, int]]]:
    """``{site: (dy, dx) or None}`` of the ``ops_phenotype`` rows of one well (:func:`_stored_secondary_shifts`), parsed by ``ops_engine._ph_stored_shifts``."""
    from .ops_engine import _ph_stored_shifts

    return _ph_stored_shifts(rows)


def _secondary_by_site(spec: Optional[Mapping[str, Any]],
                       shifts: Mapping[Any, Any]) -> Dict[int, Dict[str, Any]]:
    """``site -> secondary`` of one well, the shape ``ops_engine._ph_secondary_by_site`` returns, from stored shifts.

    :param spec: ``ops_engine._ph_secondary(settings)`` of the commit; None
        for a plate of one acquisition.
    :param shifts: ``{site: (dy, dx) or None}`` of
        :func:`_stored_secondary_shifts` (site keys may be JSON text).
    :returns: ``{site: {"channels", "dy", "dx"}}`` for every site with a
        finite stored shift; empty when ``spec`` is None. A site without
        one is absent: it is not measured at (0, 0), as the engine's
        reader would.
    """
    if not spec:
        return {}
    return {int(site): {"channels": list(spec["channels"]),
                        "dy": int(shift[0]), "dx": int(shift[1])}
            for site, shift in shifts.items() if shift is not None}


def _record_field(path: str, key: str, value: Any) -> None:
    """Add ``key: value`` to the JSON record at ``path``, keeping earlier keys."""
    found: Dict[str, Any] = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
    found[key] = value
    temporary = f"{path}.tmp-{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(found, handle, indent=1, sort_keys=True, default=str)
    os.replace(temporary, path)


def _writer_dtypes(spacr_dir: str, columns: Sequence[str]) -> Tuple[Dict[str, str], str]:
    """The float type the commit's store writer started each column at: its dtype map, read in the measuring process.

    The commit's ``spacr/resources/data/store_dtypes.json`` names the type
    its writer chose for a measured float column, before the part's own
    values could move it up (a move the writer records in the part's
    ``promoted`` list, read by :func:`_written_records`). A commit that has
    ``spacr.store_columns.least_float`` (item 1201) starts an intensity
    statistic at float32 at least, as its writer did.

    :param spacr_dir: the commit's ``spacr`` folder.
    :param columns: the float columns wanted.
    :returns: ``({column: dtype}, source)``: the columns the map holds as
        floats, and a text naming where the types came from (empty when
        the commit has no map).
    """
    path = os.path.join(spacr_dir, "resources", "data", "store_dtypes.json")
    if not os.path.isfile(path):
        return {}, ""
    with open(path, encoding="utf-8") as handle:
        recorded = json.load(handle).get("columns") or {}
    try:
        from spacr.store_columns import least_float
    except ImportError:
        least_float = None
    ladder = ("float16", "float32", "float64")
    found: Dict[str, str] = {}
    for name in columns:
        entry = recorded.get(name) or {}
        if entry.get("kind") != "float" or entry.get("dtype") not in ladder:
            continue
        chosen = entry["dtype"]
        least = least_float(name) if least_float else None
        if least in ladder and ladder.index(least) > ladder.index(chosen):
            chosen = least
        found[name] = chosen
    source = ("the store_dtypes.json of the measuring commit"
              + (" with its least_float" if least_float else ""))
    return found, source


def remeasure_fields(job_path: str) -> None:
    """Measure the fields of a repair job with the spaCR on the path; the measuring process runs it.

    This runs in a separate Python process whose path starts with the
    checkout of the commit that wrote the store, so ``spacr`` here is that
    commit's code. Its phenotype measurement
    (``spacr.ops_engine._ph_measure_table``) measures every field, from a
    task built the way its ``ph_measure`` phase built one: each helper of
    ``ENGINE_HELPERS`` the commit has is called, and one it lacks (added
    after it) is replaced by the path the phase took before (item 1201d).
    A rescued field is measured only when the commit has the seam rescue
    (``_ph_rescue_path``, item 1139) and its rescue masks exist; otherwise
    ``<field>.left.json`` says why and its cells are left. A field whose
    table is already written is skipped, so a job interrupted part way
    goes on where it stopped. Measured on the CPU.

    A plate of two acquisitions (``_ph_secondary(settings)`` of the commit
    is set) is measured with the STORED shift of each field, read through the
    store in the calling process; whether the ``db`` pointer exists as a
    file plays no part (item 1201h). A field whose stored shift is missing
    or not finite is left, with ``no stored secondary shift`` and its site
    named; it is never measured at (0, 0). When ``_ph_secondary_by_site`` of a
    commit without ``_ph_field_reads`` reads a different shift for the
    field, the field is left too, with both shifts named. A commit with
    ``_ph_field_reads`` (item 1212) builds each field's read spec itself, a
    transform per file; a well in ``warped_wells`` is left to a commit
    that has ``_ph_apply_transform``.

    :param job_path: a JSON file: ``run_folder``, ``db`` (the run's
        :func:`spacr.ports.run_db_path`), ``plate_store``
        (:func:`spacr.ops_field_store.plate_store_path`), ``settings``,
        ``out``, ``secondary`` (``{"<plate>/<well>": {site: [dy, dx] or
        null}}``, :func:`_stored_secondary_shifts`), ``warped_wells``
        (:func:`_warped_wells`) and ``fields``, each
        ``{"plate", "well", "site", "labels", "rescued"}``. The rows of
        those labels for every entry go to
        ``<out>/<plate>/<well>/<site|rescue>-<n>.parquet``; ``spacr``'s
        location and the helpers the commit lacks go to
        ``<out>/code.json``; the measure options and the second-acquisition
        shift each entry was measured with go to ``<out>/options.json`` and
        ``<out>/secondary.json`` (keyed ``<plate>/<well>/<site|rescue>-<n>``).
    :raises SystemExit: when the commit has no ``_ph_channels`` or
        ``_ph_measure_table``, so it cannot measure a phenotype field.
    """
    import pandas as pd

    import spacr
    from spacr import ops_engine as engine
    from spacr.tabular import write_table

    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)
    out = job["out"]
    os.makedirs(out, exist_ok=True)
    missing = [name for name in ENGINE_HELPERS if not hasattr(engine, name)]
    here = os.path.dirname(os.path.abspath(spacr.__file__))
    writer, source = _writer_dtypes(here, job.get("columns") or ())
    with open(os.path.join(out, "code.json"), "w", encoding="utf-8") as handle:
        json.dump({"spacr": here, "missing": missing,
                   "writer_map": writer, "writer_map_source": source}, handle)
    lacking = [name for name in _REQUIRED_HELPERS if name in missing]
    if lacking:
        raise SystemExit(f"the spaCR at {spacr.__file__} has no "
                         f"ops_engine.{', '.join(lacking)}, so it cannot "
                         "measure a phenotype field")
    has = set(ENGINE_HELPERS) - set(missing)
    cache: Dict[str, Any] = {}
    for field in job["fields"]:
        plate, well = str(field["plate"]), str(field["well"])
        site, rescued = int(field["site"]), bool(field["rescued"])
        target = _field_file(out, plate, well, site, rescued)
        if os.path.isfile(target) or os.path.isfile(target + ".left.json"):
            continue
        task, options, shift, why = _field_task(engine, job, has, cache, plate, well,
                                                site, rescued, target + ".cells")
        if why:
            _left(target, why)
            continue
        name = f"{plate}/{well}/{'rescue' if rescued else 'site'}-{site}"
        _record_field(os.path.join(out, "options.json"), name, options)
        _record_field(os.path.join(out, "secondary.json"), name, shift)
        measured = engine._ph_measure_table(task)
        table = measured[0] if isinstance(measured, tuple) else measured
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if table is None:
            table = pd.DataFrame({"label": []})
        else:
            table = table[table["label"].astype(int).isin(
                [int(v) for v in field["labels"]])]
        temporary = f"{target}.tmp-{os.getpid()}.parquet"
        write_table(table, temporary, canonicalise=False)
        os.replace(temporary, target)


def _field_task(engine, job: Mapping[str, Any], has, cache: Dict[str, Any], plate: str,
                well: str, site: int, rescued: bool, cell_path: str, switches=None
                ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Any, str]:
    """One field's ``ph_measure`` task from the project's own inputs: ``(task, options, shift, why)``.

    The one place :func:`remeasure_fields` (item 1201) and
    :func:`recompute_families` (item 1255) build a field's inputs. A field
    whose inputs are not all there gives no task and the reason.

    :param engine: ``spacr.ops_engine`` of the commit that measures.
    :param job: ``run_folder``, ``db``, ``plate_store``, ``settings``,
        ``secondary`` and ``warped_wells`` as :func:`remeasure_fields` reads
        them; ``measure_gpu`` True measures on the card.
    :param has: the ``ENGINE_HELPERS`` the engine holds.
    :param cache: kept by the caller between fields: the tile files and read
        specs of each well.
    :param plate: the plate.
    :param well: the well.
    :param site: the field.
    :param rescued: the field's rescued cells, measured on their own masks.
    :param cell_path: the task's ``cell_path``.
    :param switches: ``switches(settings, options) -> (settings, options)``,
        which leaves out measurement blocks; None measures every one.
    :returns: the task or None, the measure options, the field's read spec
        of the second acquisition, and why there is no task (empty with one).
    """
    settings = job["settings"]
    destination, db = job["run_folder"], job["db"]
    plate_store = job["plate_store"]
    if rescued and "_ph_rescue_path" not in has:
        return None, {}, None, (
            "the commit has no seam rescue (ops_engine._ph_rescue_path, item 1139), "
            "so it cannot rebuild a rescued cell's masks")
    mask_path = (engine._ph_rescue_path(destination, well, site) if rescued
                 else _mask_path(engine, settings, destination, plate,
                                 well, site, plate_store))
    if rescued and not os.path.exists(mask_path):
        return None, {}, None, f"its rescue masks {mask_path} are not there"
    if ("files", well) not in cache:
        cache["files", well] = _files_not_stored(
            engine, settings, destination, plate, well, plate_store, has,
            _tile_files(engine, settings, destination, well))
    files = cache["files", well]
    if (not rescued and f"{plate}/{well}" in set(job.get("warped_wells") or ())
            and "_ph_apply_transform" not in has):
        return None, {}, None, (
            "the stored ops_phenotype_registration rows of this well "
            "hold a linear part other than the identity, and the "
            "commit has no warp (ops_engine._ph_apply_transform, item "
            "1212); a translation-only commit would measure the "
            "channels misregistered")
    spec = engine._ph_secondary(settings) if "_ph_secondary" in has else None
    secondary: Dict[int, Any] = {}
    if spec:
        stored = (job.get("secondary") or {}).get(f"{plate}/{well}") or {}
        secondary = _secondary_by_site(spec, stored)
        if not rescued and site not in secondary:
            return None, {}, None, (
                f"site {site} of {plate}/{well} has no stored "
                "secondary shift (secondary_dy and secondary_dx "
                "of its ops_phenotype row are missing or not "
                "finite), so its second acquisition "
                f"{', '.join(spec['channels'])} cannot be placed")
        if "_ph_field_reads" not in has and "_ph_secondary_by_site" in has:
            theirs = engine._ph_secondary_by_site(db, plate, well, settings)
            if (theirs and not rescued
                    and theirs.get(site) != secondary.get(site)):
                return None, {}, None, (
                    f"site {site} of {plate}/{well}: the "
                    "commit reads the secondary shift "
                    f"{theirs.get(site)}, the store holds "
                    f"{secondary.get(site)}")
    if "_ph_field_reads" in has:
        if ("reads", plate, well) not in cache:
            cache["reads", plate, well] = engine._ph_field_reads(
                db, plate, well, settings, files)
        secondary = cache["reads", plate, well]
    warp = (engine._ph_reads_warp(secondary, settings)
            if "_ph_reads_warp" in has else None)
    options = _measure_options(engine, settings, bool(secondary), warp)
    shift = secondary.get(site)
    if rescued:
        moved = options
        options = _measure_options(engine, settings, False)
        if "shifted_pixels" in moved:
            options["shifted_pixels"] = moved["shifted_pixels"]
        shift = None
        if hasattr(engine, "_ph_rescue_reads"):
            if ("rescue", plate, well) not in cache:
                cache["rescue", plate, well] = engine._ph_rescue_reads(
                    settings, destination, plate, well, files)
            shift = cache["rescue", plate, well].get(site)
    options["measure_gpu"] = bool(job.get("measure_gpu", False))
    if switches is not None:
        settings, options = switches(settings, options)
    flat_folder = (engine._ph_flat_folder(settings, destination)
                   if "_ph_flatfield_mode" in has
                   and engine._ph_flatfield_mode(settings) == "exact"
                   else None)
    pairing = (engine._ph_pairing_options(settings)
               if "_ph_pairing_options" in has else None)
    roles = (engine._ph_object_roles(settings)
             if "_ph_object_roles" in has else None)
    mask_dir = os.path.join(_engine_well_dir(engine, destination, well), "phenotype_masks")
    task = _measure_task(
        engine, settings, options, site=site, files=files.get(site),
        channels=engine._ph_channels(settings), mask_path=mask_path,
        cell_path=cell_path,
        store_source=(engine._ph_store_source(
            plate_store, plate, well, site,
            _mask_path(engine, settings, destination, plate, well, site, plate_store)
            if rescued else mask_path)
            if "_ph_store_source" in has else {}),
        flat_folder=flat_folder,
        secondary=shift,
        objects=None if rescued else roles,
        fragments_path=(engine._ph_fragments_path(mask_dir, site)
                        if (engine._ph_lists_fragments(pairing)
                            if "_ph_lists_fragments" in has else pairing)
                        and not rescued and "_ph_fragments_path" in has else None),
        one_row_per_cell=bool(not rescued and (pairing or {}).get(
            "extra_nuclei") == "keep_all"))
    if (rescued or job.get("context")) and hasattr(engine, "_ph_stored_context"):
        context = _field_context(engine, job, cache, plate, well, site, rescued)
        if context is not None:
            task["context"] = context
    # Item 1329: the stored planes are unregistered, so a field read from the
    # store needs the registration the settings apply.
    if task.get("store_field"):
        why, note = _recompute_registration(engine, db, destination, plate, well,
                                            int(site), settings, mask_dir, cache)
        if why:
            return None, options, shift, why
        if note:
            cache.setdefault("registration_notes", {}).setdefault(
                f"{plate}/{well}", {})[int(site)] = note
    return task, options, shift, ""


def _recompute_registration(engine, db: str, destination: str, plate: str, well: str,
                            site: int, settings: Mapping[str, Any],
                            mask_dir: str,
                            cache: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """Whether a field may be measured again from the stored planes, and what cannot be proved (item 1329).

    The planes of the plate store are stored UNREGISTERED: the shift of each
    file is applied on the way out, from the well's
    ``ops_phenotype_registration`` rows (item 1212). A recompute read them
    through :func:`spacr.ops_engine._ph_field_reads` with no check, so a well
    whose rows are absent or short was measured again unaligned. The guards
    that existed fail open in exactly the cases that matter: the comparison
    with the stored values agrees when the stored values were THEMSELVES made
    unregistered (the state of item 1323), the mask digest check does not fire
    when the masks carry no digest, and a newly added family has nothing to
    compare against.

    Rows absent or short refuse the field; where nothing can prove the
    registration either way, that is said and the work goes on, since
    ``spacr store check-registration`` (item 1324) already names such wells.

    :param engine: the checkout's ``spacr.ops_engine``.
    :param db: the run's measurements database.
    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param site: the field.
    :param settings: the run settings.
    :param mask_dir: the well's mask folder, for the registration digest.
    :param cache: the field cache, so the evidence of one well is gathered once.
    :returns: ``(why, note)``: ``why`` leaves the field out and refuses the
        well; ``note`` is recorded with the field and refuses nothing. Both
        empty when the registration is stored and recorded.
    """
    if not getattr(engine, "_ph_registration_applies", None):
        return "", ""  # a commit from before item 1323 cannot be asked
    if not engine._ph_registration_applies(settings):
        return "", ""
    table = engine._ph_registration_rows(db, plate, well)
    gone = engine._ph_excluded_sites(table) if table is not None else {}
    if int(site) in gone:
        return "", ""
    advice = ("so its planes cannot be measured again from the project; run ph_segment for the "
              "well with phenotype_source pointed at its tiles")
    # A question about ONE field, asked of a rule that judges a WELL: the gap is
    # given every field the well has rows for as "needed", so its baseline is the
    # well's own coverage, and this field is refused only if the gap puts it in
    # "short". Deciding the coverage here instead made its own, narrower rule and
    # refused a field legitimately short of a file (item 1333).
    coverage = [int(site)]
    if table is not None and not table.empty:
        coverage = sorted({int(s) for s in table["site"]} - set(gone) | {int(site)})
    evidence = None
    if (table is None or table.empty) and hasattr(engine, "_ph_pairs_evidence"):
        # Once per well: the evidence may list the tile folder, and a well has
        # up to 1,281 fields.
        key = ("pairs", plate, well)
        if cache is None or key not in cache:
            found = engine._ph_pairs_evidence(db, plate, well, settings, destination)
            if cache is not None:
                cache[key] = found
            evidence = found
        else:
            evidence = cache[key]
    extra = [] if evidence is None else [evidence]
    # An engine without the field inventory lookup (a checkout older than item
    # 1333) is asked exactly as before: the gap then models a complete field
    # from the fullest field of the well.
    if not hasattr(engine, "_ph_owed_lookup"):
        short, why, hold = engine._ph_registration_gap(table, coverage, settings, *extra)
    else:
        key = ("owed", plate, well)
        owed = (engine._ph_owed_lookup(settings, destination, well) if cache is None else
                cache.setdefault(key, engine._ph_owed_lookup(settings, destination, well)))
        missing = (engine._ph_missing_fields(destination, well)
                   if hasattr(engine, "_ph_missing_fields") else None)
        short, why, hold = engine._ph_registration_gap(table, coverage, settings, *extra,
                                                       recorded_missing=missing, owed=owed)
    # A well held back as a whole holds this field back too; a well whose only
    # short fields are OTHERS serves this one, and measuring it is right.
    if hold and (not short or int(site) in {int(s) for s in short}):
        return f"{plate}/{well} field {site}: {why}, {advice}", ""
    recorded = engine._ph_digests(mask_dir) if hasattr(engine, "_ph_digests") else {}
    if str(site) not in recorded:
        return "", (f"field {site} has no registration digest beside its masks, so what it was "
                    "segmented with is not recorded (item 1324 names such wells)")
    return "", (why or "")


def _field_context(engine, job: Mapping[str, Any], cache: Dict[str, Any], plate: str,
                   well: str, site: int, rescued: bool):
    """The cells around a field's rescued cells, read from the stored ownership table (item 1253).

    :returns: ``ops_engine._ph_stored_context`` of the field; None for a field
        without rescued cells or a run without the ownership table.
    """
    import pandas as pd

    if ("context", plate, well) not in cache:
        destination = job["run_folder"]
        path = engine._ph_cross_field_path(destination, well)
        found = None
        if os.path.isfile(path):
            stored = pd.read_parquet(path)
            placed = engine._well_rows(job["db"], "ops_phenotype", plate, well)
            transforms = engine._ph_stored_transforms(destination, well, stored, placed)
            found = (stored, engine._ph_mask_paths(destination, plate, well, job["settings"]),
                     transforms[0] if isinstance(transforms, tuple) else transforms)
        cache["context", plate, well] = found
    found = cache["context", plate, well]
    if found is None:
        return None
    stored, paths, transforms = found
    return engine._ph_stored_context(
        job["run_folder"], well, site, stored, paths, rescued=rescued,
        **({"transforms": transforms} if rescued else {}))


def _under_todays_ops_names(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The recorded OPS settings of a run with the names item 1273 retired read as the run did.

    A recompute measures with today's code, which reads today's names only.
    :func:`_measure` runs the commit that wrote the values and gets the
    settings as recorded.
    """
    from .ops_settings import OPS_MERGE_VERSION, _fold_merged_ops_settings
    from .settings import SETTINGS_VERSION_KEY, _settings_file_version

    version = (OPS_MERGE_VERSION - 1 if settings.get(SETTINGS_VERSION_KEY) is None
               else _settings_file_version(settings))
    return _fold_merged_ops_settings(dict(settings), version, quiet=True)


def _acquisitions_in_order(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The run settings with ``ops_ph_acquisitions`` given in acquisition order, for the measuring commit (item 1201h S1).

    The catalog stores the run settings with their keys sorted, so plate
    B, the ``A594-AF750`` acquisition comes before ``DAPI-GFP-A594``, and an
    engine that reads the key order as the acquisition order takes the
    wrong one as primary. The order is read here with the current
    ``ops_engine._ph_acquisitions`` (an explicit ``order``, else the key
    order checked against ``register_on`` and
    ``ops_ph_secondary_channels``), and the setting is rewritten as a plain
    mapping in that order, which an older commit reads the same way.

    :param settings: the run settings from the catalog.
    :returns: a copy; unchanged when the run has one acquisition.
    :raises spacr.store.StoreError: when the order cannot be recovered.
    """
    from .ops_engine import _ph_acquisitions
    from .store import StoreError

    out = dict(settings)
    if not out.get("ops_ph_acquisitions"):
        return out
    try:
        acquisitions = _ph_acquisitions(out)
    except ValueError as error:
        raise StoreError(f"the run settings of the store: {error}") from error
    value: Dict[str, Any] = {folder: ",".join(channels)
                             for folder, channels in acquisitions["folders"]}
    if acquisitions.get("register_on"):
        value["register_on"] = acquisitions["register_on"]
    out["ops_ph_acquisitions"] = value
    return out


def _measure(fields, runs, found, code: str, work: str, run_folder: str,
             out_name: str = "remeasured",
             columns: Sequence[str] = ()) -> Tuple[Dict[tuple, Any], Dict[str, Any]]:
    """Run :func:`remeasure_fields` against the checkout ``code``.

    :param fields: ``(plate, well, site, rescued) -> labels`` to measure.
    :param runs: :func:`_runs`.
    :param found: :func:`spacr.store.find_inf`, whose parts' run settings
        are used.
    :param code: the checkout of the commit.
    :param work: the work folder.
    :param run_folder: the run folder the store belongs to.
    :param out_name: the folder under ``work`` the measured fields go to.
    :param columns: the float columns of the inf parts, whose type the
        commit's writer started them at is read (:func:`_writer_dtypes`).
    :returns: ``(measured, code)``: ``measured`` maps each field to its
        table, or to the text saying why it was not measured; ``code`` is
        the measuring process's ``code.json``: ``missing`` (the
        ``ENGINE_HELPERS`` the commit lacks), ``writer_map`` and
        ``writer_map_source``.
    :raises spacr.store.StoreError: when the measuring process fails or imports another spaCR.
    """
    import pandas as pd

    from .measurement_schema import FIRST_FEATURE_DEFINITIONS
    from .store import StoreError

    settings = None
    for part in found:
        settings = (runs.get(part["path"]) or {}).get("settings")
        if settings:
            break
    if not settings:
        raise StoreError("the store records no run settings for the parts "
                         "holding inf, so their fields cannot be measured again")
    settings = _acquisitions_in_order(settings)
    settings.setdefault("ops_ph_feature_definitions",
                        FIRST_FEATURE_DEFINITIONS)
    out = os.path.join(work, out_name)
    from .ops_field_store import plate_store_path
    from .ports import run_db_path

    secondary: Dict[str, Any] = {}
    for plate in sorted({str(p) for p, _w, _s, _r in fields}):
        wells = sorted({str(w) for p, w, _s, _r in fields if str(p) == plate})
        for well, shifts in _stored_secondary_shifts(run_folder, plate,
                                                     wells).items():
            secondary[f"{plate}/{well}"] = {
                str(site): (list(shift) if shift is not None else None)
                for site, shift in sorted(shifts.items())}
    job = {"run_folder": run_folder, "db": run_db_path(run_folder),
           "secondary": secondary,
           "plate_store": plate_store_path(run_folder),
           "settings": settings, "out": out,
           "columns": sorted(columns),
           "fields": [{"plate": p, "well": w, "site": s, "rescued": r,
                       "labels": sorted(labels)}
                      for (p, w, s, r), labels in sorted(fields.items())],
           "warped_wells": _warped_wells(run_db_path(run_folder), settings,
                                         {(p, w) for p, w, _s, _r in fields})}
    os.makedirs(work, exist_ok=True)
    job_path = os.path.join(work, f"job-{out_name}.json"
                            if out_name != "remeasured" else "job.json")
    with open(job_path, "w", encoding="utf-8") as handle:
        json.dump(job, handle, indent=1, default=str)
    env = dict(os.environ, PYTHONPATH=code, OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    done = subprocess.run(
        [sys.executable, "-c", _BOOT, code, os.path.abspath(__file__),
         job_path], cwd=code, env=env, capture_output=True, text=True)
    if done.returncode:
        raise StoreError("measuring the fields again failed: "
                         + (done.stderr.strip()[-1500:] or done.stdout[-500:]))
    with open(os.path.join(out, "code.json"), encoding="utf-8") as handle:
        used = json.load(handle)
    if os.path.commonpath([os.path.realpath(used["spacr"]),
                           os.path.realpath(code)]) != os.path.realpath(code):
        raise StoreError(f"the measuring process imported spaCR from "
                         f"{used['spacr']}, not from the checkout {code}")
    measured: Dict[tuple, Any] = {}
    for key in fields:
        target = _field_file(out, *key)
        if os.path.isfile(target):
            measured[key] = pd.read_parquet(target)
        else:
            with open(target + ".left.json", encoding="utf-8") as handle:
                measured[key] = json.load(handle)["why"]
    return measured, used


def _stored_rows(path: str, rows: Sequence[int], columns: Sequence[str]):
    """The part rows ``rows`` (sorted) over ``columns``, reading only the row groups that hold them."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    part = pq.ParquetFile(path)
    wanted = np.asarray(sorted(rows), dtype=np.int64)
    pieces, start = [], 0
    for group in range(part.metadata.num_row_groups):
        size = part.metadata.row_group(group).num_rows
        here = wanted[(wanted >= start) & (wanted < start + size)]
        if here.size:
            block = part.read_row_group(group, columns=list(columns))
            pieces.append(block.take(pa.array(here - start)))
        start += size
    return pa.concat_tables(pieces) if pieces else None


def _reproduces(stored: float, value: float, kind: np.dtype,
                tolerance: float) -> Tuple[bool, float, float]:
    """Whether a new value reproduces a stored finite one, at the dtype the value was WRITTEN with.

    Both the new value and the stored one are cast to ``kind``, the type
    the column was written with (:func:`_written_dtypes`; a float16 column
    holds about 3 significant digits, float32 about 7): a column written as
    float16 and widened to float32 later still holds float16 values, so
    comparing at float32 would fail every cell (item 1201f). Then, with
    ``tolerance`` 0 (the default) the two must be EQUAL, the honest test,
    since the same code on the same pixels gives the same float after the
    same cast; with ``tolerance`` above 0, the difference may be at most
    ``tolerance`` times the stored value.

    :param stored: the stored finite value.
    :param value: the new measurement.
    :param kind: the dtype the column was written with.
    :param tolerance: the relative difference allowed; 0 for equality.
    :returns: ``(reproduced, measured cast, |measured cast - stored cast|)``.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        cast = float(np.asarray(value, dtype=kind))
        held = float(np.asarray(stored, dtype=kind))
        diff = abs(cast - held)
    if tolerance > 0:
        return bool(diff <= tolerance * abs(held)), cast, diff
    return bool(cast == held), cast, diff


def _cell_verdict(cell, table, stored, index: int, schema, floats,
                  tolerance: float,
                  written: Optional[Mapping[str, Tuple[str, str]]] = None
                  ) -> Dict[str, Any]:
    """One inf cell's check against its field's new measurement.

    :param cell: the cell (:func:`_targets`).
    :param table: its field's new table, or the text saying why the field
        was not measured.
    :param stored: the part's stored rows of the inf cells.
    :param index: the cell's row among ``stored``.
    :param schema: the part's schema.
    :param floats: the part's floating columns.
    :param tolerance: see :func:`_reproduces`.
    :param written: the part's ``column -> (written dtype, source)``
        (:func:`_written_dtypes`), the narrowest type a value of the column
        can have been written with; a stored value that is not exact in it
        was written wider, and is compared at the part's own type. A
        column it does not name is not compared (a column the store
        registry adds, not measured again); None compares every column at
        the part's own type.
    :returns: ``{"ok", "why", "new", "diffs", "checked"}`` (and
        ``"unmeasured": True`` for a field not measured): ``diffs`` lists
        every finite stored column the new value does not reproduce, each
        ``{"column", "stored", "measured", "diff", "dtype", "source"}``
        (``dtype`` the type compared at, ``source`` where it came from);
        ``checked`` maps each compared column to its ``|diff|``.
    """
    if isinstance(table, str):
        return {"ok": False, "unmeasured": True, "why": f"not measured again: {table}",
                "new": None, "diffs": [], "checked": {}}
    hit = (None if table is None else
           table[table["label"].astype(int) == cell["label"]])
    if hit is None or not len(hit):
        return {"ok": False, "why": "the cell was not found in its field's "
                                    "new measurement",
                "new": None, "diffs": [], "checked": {}}
    new = hit.iloc[0]
    diffs, checked = [], {}
    for name in [n for n in floats if n in hit.columns]:
        old = stored.column(name)[index].as_py()
        if old is None or not np.isfinite(old):
            continue
        if written is not None and name not in written:
            continue
        own = np.dtype(schema.field(name).type.to_pandas_dtype())
        kind, source = own, "the part's own type"
        if written and name in written:
            kind, source = np.dtype(written[name][0]), written[name][1]
            with np.errstate(over="ignore", invalid="ignore"):
                exact = float(np.asarray(old, dtype=kind)) == old
            if not exact:
                kind, source = own, (f"the part's own type: the stored value "
                                     f"is not exact in {kind.name}, so it was "
                                     f"not written as {kind.name}")
        same, cast, diff = _reproduces(old, float(new[name]), kind, tolerance)
        checked[name] = diff
        if not same:
            diffs.append({"column": name, "stored": old, "measured": cast,
                          "diff": diff, "dtype": kind.name, "source": source})
    why = (f"the new measurement differs from the stored value in "
           f"{len(diffs)} of {len(checked)} columns (first: "
           f"{diffs[0]['column']})" if diffs else "")
    return {"ok": not diffs, "why": why, "new": new, "diffs": diffs,
            "checked": checked}


def _check_and_plan(cells, measured, project: str, tolerance: float = 0.0,
                    refused_fields: Optional[List[Dict[str, Any]]] = None,
                    written: Optional[Mapping[str, Mapping[str, Tuple[str, str]]]] = None):
    """Which inf values to replace, after checking each field's new measurement against the store.

    A field is patched whole or not at all (item 1201e): every inf cell of
    the field must reproduce ALL of its finite stored columns
    (:func:`_reproduces` at the dtype it was written with). One cell that does
    not, or is missing from the new measurement, refuses the whole field:
    none of its cells is patched, each is left with why, and the field is
    added to ``refused_fields`` with the columns its first mismatching cell
    differs in. A field that was not measured (a text in ``measured``)
    leaves its cells with that reason and is not a refusal.

    :param cells: the inf cells of :func:`_targets`.
    :param measured: :func:`_measure`'s field tables; a field mapped to a
        text was not measured, and its cells are left with that reason.
    :param project: the store folder.
    :param tolerance: see :func:`_reproduces`; 0 asks for equality after
        the cast to the written dtype.
    :param written: ``part -> {column: (written dtype, source)}``
        (:func:`_written_dtypes`): each column is compared at the type it
        was written with; None compares at each part's own types.
    :param refused_fields: filled, when given, with one record per refused
        field: ``plate``, ``well``, ``site``, ``rescued``, ``cells`` (the
        inf cells checked), ``reproduced``, ``table`` and ``label`` of the
        first mismatching cell, ``why``, ``diffs`` (its differing columns,
        ``{"column", "stored", "measured", "diff"}``) and ``max_diff``
        (``column -> largest |diff|`` over the field's cells).
    :returns: ``(patches, widen, patched, unreproduced, still_inf)``:
        ``patches`` is part -> ``{column: (rows, values)}``; ``widen`` table
        -> ``{column: "float32"}`` for a float16 column a new value does
        not fit; ``patched`` the cells patched; the other two the cells
        left as they are, with why.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    verdicts: List[Tuple[Dict[str, Any], Dict[str, Any], Any]] = []
    by_part: Dict[str, List[Dict[str, Any]]] = {}
    for cell in cells:
        by_part.setdefault(cell["path"], []).append(cell)
    for rel, mine in sorted(by_part.items()):
        full = os.path.join(project, rel)
        schema = pq.read_schema(full)
        floats = [f.name for f in schema if pa.types.is_floating(f.type)]
        stored = _stored_rows(full, [c["row"] for c in mine], floats)
        order = sorted(c["row"] for c in mine)
        for cell in mine:
            table = measured.get((cell["plate"], cell["well"], cell["site"],
                                  cell["rescued"]))
            verdicts.append((cell, _cell_verdict(
                cell, table, stored, order.index(cell["row"]), schema,
                floats, tolerance, (written or {}).get(rel)), schema))
    by_field: Dict[tuple, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for cell, verdict, _schema in verdicts:
        by_field.setdefault((cell["plate"], cell["well"], cell["site"],
                             cell["rescued"]), []).append((cell, verdict))
    refused: Dict[tuple, Dict[str, Any]] = {}
    for key, members in sorted(by_field.items(), key=lambda k: str(k[0])):
        bad = [(c, v) for c, v in members
               if not v["ok"] and not v.get("unmeasured")]
        if not bad:
            continue
        first_cell, first = bad[0]
        largest: Dict[str, float] = {}
        for _cell, verdict in members:
            for name, diff in verdict["checked"].items():
                if not np.isnan(diff):
                    largest[name] = max(largest.get(name, 0.0), diff)
        refused[key] = {
            "plate": key[0], "well": key[1], "site": key[2],
            "rescued": key[3], "cells": len(members),
            "reproduced": sum(1 for _c, v in members if v["ok"]),
            "table": first_cell["table"], "label": first_cell["label"],
            "why": first["why"], "diffs": first["diffs"],
            "max_diff": {d["column"]: largest.get(d["column"], d["diff"])
                         for d in first["diffs"]}}
    if refused_fields is not None:
        refused_fields.extend(refused.values())
    patches: Dict[str, Dict[str, tuple]] = {}
    widen: Dict[str, Dict[str, str]] = {}
    patched, unreproduced, still_inf = [], [], []
    for cell, verdict, schema in verdicts:
        key = (cell["plate"], cell["well"], cell["site"], cell["rescued"])
        if not verdict["ok"]:
            unreproduced.append({**cell, "why": verdict["why"],
                                 "diffs": verdict["diffs"]})
            continue
        if key in refused:
            unreproduced.append({**cell, "why": (
                f"its field is refused: label {refused[key]['label']} of "
                f"table {refused[key]['table']} does not reproduce"),
                "diffs": [], "field_refused": True})
            continue
        new = verdict["new"]
        values = {n: float(new[n]) for n in cell["columns"] if n in new.index}
        fixed = {n: v for n, v in values.items() if np.isfinite(v)}
        if len(fixed) < len(cell["columns"]):
            still_inf.append({**cell, "columns": sorted(
                set(cell["columns"]) - set(fixed))})
        if not fixed:
            continue
        for name, value in fixed.items():
            rows, got = patches.setdefault(cell["path"], {}).setdefault(
                name, ([], []))
            rows.append(cell["row"])
            got.append(value)
            kind = np.dtype(schema.field(name).type.to_pandas_dtype())
            if abs(value) > float(np.finfo(kind).max):
                from .store import _float_holding

                widen.setdefault(cell["table"], {})[name] = \
                    _float_holding(kind.name, abs(value))
        patched.append({**cell, "columns": sorted(fixed)})
    return patches, widen, patched, unreproduced, still_inf


def _copy_before(project: str, work: str, paths: Sequence[str]) -> str:
    """Copies of ``paths`` under ``<work>/before``, at the same relative paths; an existing copy is kept."""
    before = os.path.join(work, "before")
    for rel in paths:
        target = os.path.join(before, rel)
        if os.path.isfile(target):
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(os.path.join(project, rel), target)
    return before


def _rewritten(project: str, patches, widen,
               wells: Sequence[str] = ()) -> List[str]:
    """The parts :func:`spacr.store.patch_values` will rewrite: the patched ones and those it widens (of ``wells`` only, when given)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import store
    from .store import _part_index

    out = set(patches)
    for rel, (table, _plate, well) in _part_index(project).items():
        kinds = widen.get(table) or {}
        if not kinds or not store._in_wells(well, wells):
            continue
        schema = pq.read_schema(os.path.join(project, rel))
        if any(n in schema.names and pa.types.is_floating(schema.field(n).type)
               and schema.field(n).type.bit_width < np.dtype(k).itemsize * 8
               for n, k in kinds.items()):
            out.add(rel)
    return sorted(out)


def _float_columns(project: str, paths: Sequence[str]) -> List[str]:
    """The floating columns of the parts ``paths``, sorted."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    names = set()
    for rel in paths:
        names |= {f.name for f in pq.read_schema(os.path.join(project, rel))
                  if pa.types.is_floating(f.type)}
    return sorted(names)


def _written_records(project: str) -> Dict[str, Dict[str, List[str]]]:
    """``part -> {column: [FROM dtypes]}`` of each part's ``promoted`` records.

    A record (catalog ``spacr_files.promoted``, a JSON list of
    ``{"column", "recorded", "stored", "reason"}``, no time) is written in
    two cases: the writer's dtype map started a column at ``recorded`` and
    the part's own values moved it up to ``stored`` before writing
    (:func:`spacr.store._stored_types`), or a writer that reopened the part
    to append rows (a refill, item 1195) widened a column the part already
    held as ``recorded`` to ``stored`` (``WellWriter._widen``, reason
    ``range``). In the second case the rows written before hold
    ``recorded`` values, so the FROM type is what they are compared at
    (item 1201g); ``stored`` is never the written type of those rows. A
    catalog without the column gives no records.
    """
    from .store import CATALOG, _connect

    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        columns = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE "
            "table_name = 'spacr_files'").fetchall()}
        if "promoted" not in columns:
            return {}
        rows = conn.execute("SELECT path, promoted FROM spacr_files WHERE "
                            "promoted IS NOT NULL").fetchall()
    finally:
        conn.close()
    found: Dict[str, Dict[str, List[str]]] = {}
    for path, text in rows:
        try:
            entries = json.loads(text) or []
        except ValueError:
            continue
        for entry in entries:
            if (isinstance(entry, dict) and entry.get("column")
                    and str(entry.get("recorded")) in _FLOATS):
                found.setdefault(path, {}).setdefault(
                    entry["column"], []).append(str(entry["recorded"]))
    return found


#: The float types, narrowest first.
_FLOATS = ("float16", "float32", "float64")


#: The text a column whose written type no record gives is reported with.
UNKNOWN_WRITTEN = "written dtype unknown"


def _written_dtypes(project: str, paths: Sequence[str], writer: Mapping[str, str],
                    writer_source: str, work: str,
                    measured: Optional[Sequence[str]] = None
                    ) -> Dict[str, Dict[str, Tuple[str, str]]]:
    """``part -> {column: (dtype, source)}``: the type each float column of each part was WRITTEN with (item 1201f).

    A column written as float16 and widened later (``check-store
    --dtype-drift --apply``, a register widening the table, a repair) is
    float32 now but holds float16 values; a measurement is compared with it
    at float16. Per part, the written type is the NARROWEST of (item
    1201g):

    * the measuring commit's own writer dtype map (:func:`_writer_dtypes`,
      read from that commit's checkout), the type its writer started the
      column at;
    * the FROM type (``recorded``) of every ``promoted`` record the part
      holds for the column (:func:`_written_records`), never its TO type:
      a reopened part widened on append holds its earlier rows at the FROM
      type;
    * the type a copy of the part, taken by an earlier repair before
      patching (``<work>/before/<part>``), held the column at, when
      narrower than the part holds it now;

    then capped at the part's own type. With none of them, the part's own
    type is used and reported as :data:`UNKNOWN_WRITTEN`. A column the
    store registry adds to a table (:func:`spacr.store_columns.added_columns`:
    ownership provenance such as ``rescue_clipped_fraction``, ``field``)
    and, when ``measured`` is given, a column the new measurement does not
    hold is not measured again: it is left out, so it is neither compared
    nor reported.

    The widening records the store keeps elsewhere (the pending conform
    table of item 1203b, the check-store WIDEN and KEEP lines) name only
    the type a column was widened TO, so they cannot say what it was
    written with. A column is only ever widened, so a written type is never
    wider than the part holds now, nor than an earlier repair's copy held
    it; a record naming a wider one gives way to that narrower type.

    :param project: the store folder.
    :param paths: the parts.
    :param writer: the commit's writer types.
    :param writer_source: where ``writer`` came from.
    :param work: the repair's work folder.
    :param measured: the columns the new measurement holds; None keeps
        every float column but the registry's.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .store import _part_index
    from .store_columns import added_columns

    records = _written_records(project)
    tables = {rel: entry[0] for rel, entry in _part_index(project).items()}
    wanted = None if measured is None else set(measured)
    found: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for rel in sorted(set(paths)):
        schema = pq.read_schema(os.path.join(project, rel))
        skip = set(added_columns(str(tables.get(rel, "")), schema.names))
        copy = os.path.join(work, "before", rel)
        before = pq.read_schema(copy) if os.path.isfile(copy) else None
        mine = found.setdefault(rel, {})
        for field in schema:
            if (not pa.types.is_floating(field.type) or field.name in skip
                    or (wanted is not None and field.name not in wanted)):
                continue
            now = np.dtype(field.type.to_pandas_dtype()).name
            offers: List[Tuple[str, str]] = []
            if field.name in writer:
                offers.append((writer[field.name], writer_source))
            for kind in records.get(rel, {}).get(field.name, []):
                offers.append((kind, f"the FROM type of the part's promoted "
                                     f"record ({kind})"))
            old = (before.field(field.name) if before is not None
                   and field.name in before.names else None)
            if (old is not None and pa.types.is_floating(old.type)
                    and _FLOATS.index(np.dtype(old.type.to_pandas_dtype()).name)
                    < _FLOATS.index(now)):
                offers.append((np.dtype(old.type.to_pandas_dtype()).name,
                               f"the copy taken before an earlier repair "
                               f"({copy})"))
            if not offers:
                mine[field.name] = (now, UNKNOWN_WRITTEN)
                continue
            kind, source = min(offers, key=lambda o: _FLOATS.index(o[0]))
            if _FLOATS.index(kind) > _FLOATS.index(now):
                kind, source = now, f"the part's own type ({source} names {kind})"
            mine[field.name] = (kind, source)
    return found


def _measured_columns(measured) -> List[str]:
    """Every column the new measurement of any field holds.

    :param measured: :func:`_measure`'s field tables (a text for a field
        not measured).
    """
    names = set()
    for table in measured.values():
        if not isinstance(table, str) and table is not None:
            names |= set(table.columns)
    return sorted(names)


def _written_summary(project: str, written) -> Dict[str, Any]:
    """What :func:`_written_dtypes` found, per table: the columns compared narrower than they are stored, and those of unknown written type.

    :returns: ``{"narrower": {table: {column: {"written", "now", "source",
        "parts"}}}, "unknown": {table: [columns]}, "sources": {source:
        part columns}}``.
    """
    import pyarrow.parquet as pq

    from .store import _part_index

    tables = {rel: entry[0] for rel, entry in _part_index(project).items()}
    narrower: Dict[str, Dict[str, Dict[str, Any]]] = {}
    unknown: Dict[str, set] = {}
    sources: Dict[str, int] = {}
    for rel, columns in sorted(written.items()):
        table = tables.get(rel, rel)
        schema = pq.read_schema(os.path.join(project, rel))
        for name, (kind, source) in columns.items():
            sources[source] = sources.get(source, 0) + 1
            now = np.dtype(schema.field(name).type.to_pandas_dtype()).name
            if source == UNKNOWN_WRITTEN:
                unknown.setdefault(table, set()).add(name)
            elif kind != now:
                entry = narrower.setdefault(table, {}).setdefault(
                    name, {"written": kind, "now": now, "source": source,
                           "parts": 0})
                entry["parts"] += 1
    return {"narrower": narrower,
            "unknown": {t: sorted(v) for t, v in sorted(unknown.items())},
            "sources": dict(sorted(sources.items()))}


def _record_written(folder: str, written) -> None:
    """Add the written type of each part column, and its source, to ``<folder>/code.json``."""
    path = os.path.join(folder, "code.json")
    with open(path, encoding="utf-8") as handle:
        code = json.load(handle)
    code["written"] = {rel: {n: {"dtype": k, "source": src}
                             for n, (k, src) in cols.items()}
                       for rel, cols in written.items()}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(code, handle, indent=1)


def _missing_notes(sha: str, missing: Sequence[str]) -> List[str]:
    """A note naming the ``ENGINE_HELPERS`` commit ``sha`` lacks, or none.

    :param sha: the commit measured with.
    :param missing: the helpers it lacks.
    """
    if not missing:
        return []
    return [f"commit {sha[:10]} predates ops_engine.{', '.join(missing)}; "
            "the field inputs were built the way its own ph_measure phase "
            "built them, and its own _ph_measure_table measured them"]


def _measure_check(fields, cells, runs, found, repo: str, sha: str,
                   work: str, project: str, tolerance: float,
                   keep_code: bool) -> Dict[str, Any]:
    """The dry run's measure check: one field measured again by the commit and compared with the store.

    The first field holding inf cells, a field of cells that were not
    rescued first, is measured by :func:`_measure` into
    ``<work>/dry_run`` (emptied first) and its cells are checked as the
    repair checks them (:func:`_check_and_plan`); the store is only read.
    The check passes only when EVERY inf cell of the field reproduces all
    its finite stored columns (item 1201e); rescued cells of the same
    site are a field of their own, counted in ``rescued`` and not checked.

    :param fields: :func:`_targets`' fields.
    :param cells: :func:`_targets`' cells.
    :param runs: :func:`_runs`.
    :param found: :func:`spacr.store.find_inf`.
    :param repo: the checkout holding the commit.
    :param sha: the commit.
    :param work: the work folder.
    :param project: the store folder.
    :param tolerance: see :func:`_reproduces`.
    :param keep_code: keep the commit's worktree afterwards.
    :returns: ``ok`` (every cell reproduced), ``why`` (when not ok),
        ``field`` (``plate``, ``well``, ``site``, ``rescued``), ``cells``,
        ``reproduced`` (the cells whose finite columns the new measurement
        reproduces), ``left`` (the others, each with ``why`` and
        ``diffs``), ``first`` (the refusal record of
        :func:`_check_and_plan` with the first mismatching cell's columns,
        or None), ``rescued`` (the rescued cells of the same site, not
        checked), ``missing`` (the ``ENGINE_HELPERS`` the commit lacks),
        ``written`` (:func:`_written_summary`; the per-part types with
        their sources go to ``<folder>/code.json``) and ``folder``.
    """
    from .store import StoreError

    key = min(fields, key=lambda k: (bool(k[3]), str(k[0]), str(k[1]),
                                     int(k[2])))
    mine = [c for c in cells if (c["plate"], c["well"], c["site"],
                                 c["rescued"]) == key]
    rescued = 0 if key[3] else sum(
        1 for c in cells if c["rescued"]
        and (c["plate"], c["well"], c["site"]) == key[:3])
    folder = os.path.join(work, "dry_run")
    check: Dict[str, Any] = {
        "ok": False, "why": "", "cells": len(mine), "reproduced": 0,
        "rescued": rescued, "first": None,
        "left": [], "missing": [], "folder": folder,
        "field": {"plate": key[0], "well": key[1], "site": int(key[2]),
                  "rescued": bool(key[3])}}
    shutil.rmtree(folder, ignore_errors=True)
    paths = sorted({c["path"] for c in mine})
    try:
        os.makedirs(work, exist_ok=True)
        code = _checkout(repo, sha, work)
        try:
            measured, used = _measure(
                {key: fields[key]}, runs, found, code, work,
                os.path.dirname(project), out_name="dry_run",
                columns=_float_columns(project, paths))
        finally:
            if not keep_code:
                _git(repo, "worktree", "remove", "--force", code, check=False)
    except StoreError as error:
        check["why"] = str(error)
        return check
    check["missing"] = list(used.get("missing", []))
    written = _written_dtypes(project, paths, used.get("writer_map") or {},
                              used.get("writer_map_source") or "", work,
                              measured=_measured_columns(measured))
    _record_written(folder, written)
    check["written"] = _written_summary(project, written)
    refused: List[Dict[str, Any]] = []
    unreproduced = _check_and_plan(mine, measured, project, tolerance,
                                   refused_fields=refused, written=written)[3]
    own = [c for c in unreproduced if not c.get("field_refused")]
    check["left"] = own
    check["reproduced"] = len(mine) - len(own)
    check["ok"] = not own
    if refused:
        check["first"] = refused[0]
    if not check["ok"]:
        check["why"] = (f"{check['reproduced']} of {len(mine)} cell(s) "
                        f"reproduce their stored values; first: {own[0]['why']}")
    return check


def repair_inf(store_path, *, dry_run: bool = False,
               code_sha: Optional[str] = None, work: Optional[str] = None,
               repo: Optional[str] = None, tolerance: float = 0.0,
               keep_code: bool = False,
               wells: Sequence[str] = ()) -> Dict[str, Any]:
    """Measure again the cells a store holds as inf and patch them in place (item 1201).

    See the module text for the steps. Safe to run again: a cell already
    repaired holds no inf, and a cell left as it was is reported again.

    :param store_path: the store folder (``<run>/measurements`` of an OPS
        run).
    :param dry_run: count and plan, and measure one field into the work
        folder to check the commit reproduces the store
        (``measure_check``); nothing is written to the store.
    :param code_sha: the commit to measure with, in place of the one the
        store recorded.
    :param work: the folder for the checkout, the measured fields, the
        copies taken before and the reports; ``<store>.repair_inf`` beside
        the store by default. Kept, so an interrupted repair goes on where
        it stopped.
    :param repo: the git checkout holding the commit; the one spaCR runs
        from by default.
    :param tolerance: 0 (the default) asks each new value, cast to its
        column's written dtype with the stored value, to EQUAL it; above 0,
        the relative difference allowed (:func:`_reproduces`).
    :param keep_code: keep the checkout after the repair.
    :param wells: scan and repair only the parts of these wells (spelled
        ``B3``, as in ``well=B3`` of a part path); every well when empty.
        The list of parts is snapshotted once at the start (item 1203).
    :returns: ``inf_before`` and ``inf_after`` (:func:`inf_counts`),
        ``cells``, ``fields``, ``code_sha``, ``code_differs`` (the measure
        files that differ from the current checkout), ``notes``,
        ``patched``, ``unreproduced``, ``still_inf``, ``refused``,
        ``refused_fields`` (the fields not patched at all because one of
        their cells did not reproduce, :func:`_check_and_plan`),
        ``written`` (the type each column was written with, compared at:
        :func:`_written_summary`; per part with its source in
        ``<work>/remeasured/code.json``),
        ``layouts`` (``table -> {key layout: parts}``, how each table's
        rows were matched to their cells), ``widened``, ``diff`` (the store-diff summary), ``work`` and
        ``dry_run``, ``pending_conform`` (the columns widened in ``wells``
        only while other wells hold them narrower, item 1203b), and for a
        dry run with inf cells ``measure_check`` (:func:`_measure_check`).
    :raises spacr.store.StoreError: when the folder holds no store, the store records
        no commit and none is given, the commit is not in the checkout, the
        measurement fails, or a part changed or disappeared after the
        snapshot (``store changed during scan: <part>``); no part changed
        after the snapshot is ever patched.
    """
    import spacr

    from . import store

    project = store._store_root(store_path)
    work = os.path.abspath(work or project.rstrip(os.sep) + ".repair_inf")
    snapshot = store.snapshot_parts(project, wells=wells)
    found = store.find_inf(project, wells=wells, snapshot=snapshot)
    report: Dict[str, Any] = {
        "store": project, "work": work, "dry_run": bool(dry_run),
        "inf_before": inf_counts(found), "inf_after": inf_counts(found),
        "cells": 0, "fields": 0, "code_sha": None, "code_differs": [],
        "notes": [], "patched": [], "unreproduced": [], "still_inf": [],
        "refused": [], "refused_fields": [], "layouts": {}, "widened": {},
        "written": None,
        "diff": None,
        "pending_conform": []}
    if not found:
        return report
    layouts: Dict[str, Any] = {}
    fields, cells, refused = _targets(found, project, layouts)
    report.update(cells=len(cells), fields=len(fields), refused=refused,
                  layouts=layouts)
    runs = _runs(project)
    sha, notes = _resolve_code(found, runs, code_sha)
    report["notes"] += notes
    repo = repo or os.path.dirname(os.path.dirname(os.path.abspath(
        spacr.__file__)))
    report["code_sha"] = sha
    report["code_differs"] = _code_differs(repo, sha)
    if not cells:
        return report
    if dry_run:
        report["measure_check"] = _measure_check(
            fields, cells, runs, found, repo, sha, work, project, tolerance,
            keep_code)
        report["notes"] += _missing_notes(sha, report["measure_check"]["missing"])
        return report
    os.makedirs(work, exist_ok=True)
    code = _checkout(repo, sha, work)
    paths = sorted({c["path"] for c in cells})
    try:
        measured, used = _measure(fields, runs, found, code, work,
                                  os.path.dirname(project),
                                  columns=_float_columns(project, paths))
    finally:
        if not keep_code:
            _git(repo, "worktree", "remove", "--force", code, check=False)
    report["notes"] += _missing_notes(sha, used.get("missing", []))
    written = _written_dtypes(project, paths, used.get("writer_map") or {},
                              used.get("writer_map_source") or "", work,
                              measured=_measured_columns(measured))
    _record_written(os.path.join(work, "remeasured"), written)
    report["written"] = _written_summary(project, written)
    store.check_parts(project, snapshot)
    try:
        patches, widen, patched, unreproduced, still_inf = _check_and_plan(
            cells, measured, project, tolerance,
            refused_fields=report["refused_fields"], written=written)
    except OSError:
        store.check_parts(project, snapshot)
        raise
    store.check_parts(project, snapshot)
    report.update(patched=patched, unreproduced=unreproduced,
                  still_inf=still_inf, widened=widen)
    if not patches:
        return report
    before = _copy_before(project, work, _rewritten(project, patches, widen, wells))
    plan = {"parts": {rel: {n: [int(r) for r in rows]
                            for n, (rows, _v) in cols.items()}
                      for rel, cols in patches.items()},
            "widened": {t: sorted(k) for t, k in widen.items()}}
    with open(os.path.join(work, "patched.json"), "w",
              encoding="utf-8") as handle:
        json.dump(plan, handle, indent=1)
    done = store.patch_values(project, patches, widen=widen,
                              snapshot=snapshot, wells=wells)
    report["pending_conform"] = done["pending_conform"]
    diff = store.store_diff(before, project, patched=plan)
    report["diff"] = {"ok": diff["ok"], "parts": len(diff["parts"]),
                      "violations": diff["violations"],
                      "command": ["spacr", "store-diff", before, project,
                                  "--patched",
                                  os.path.join(work, "patched.json")]}
    report["inf_after"] = inf_counts(store.find_inf(project, wells=wells))
    with open(os.path.join(work, "report.json"), "w",
              encoding="utf-8") as handle:
        json.dump(report, handle, indent=1, default=str)
    return report


def _family(columns: str, what: str, *needs: str) -> Dict[str, Any]:
    """One entry of :data:`FEATURE_FAMILIES`."""
    return {"columns": re.compile(columns), "what": what, "needs": needs}


#: The feature families a finished project can be recomputed for (item 1255),
#: name -> ``columns`` (the pattern a column name matches; a column belongs to
#: the first family that matches), ``what`` (one line for the listing) and
#: ``needs`` (the measuring blocks that write it beside the ones every field
#: is measured with: ``texture``, ``zernike``, ``funk`` or a name of
#: ``profile_features``).
FEATURE_FAMILIES: Dict[str, Dict[str, Any]] = {
    "object_summary": _family(
        r"^cell_(pathogen|organelle\w*?)_(?!channel_\d+_(?!mean_intensity|std_intensity))"
        r"|organelle_summary_", "per-cell summary of the pathogens and organelles"),
    "outside_ring": _family(
        r"(^|_)outside_(mean|percentile_\d+|\d+_percentile)$|(^|_)enclosed$",
        "intensity of the ring outside the object", "outside"),
    "inside_ring": _family(
        r"^cytoplasm_\w+_inside_(mean|percentile_\d+)$",
        "intensity of the cytoplasm at most 5 px inside the cell border", "outside"),
    "periphery_ring": _family(
        r"(^|_)periphery_(mean|percentile_\d+|\d+_percentile)$",
        "intensity of the ring inside the object edge", "periphery"),
    "skeleton": _family(r"(^|_)skeleton_(length|branch_points)$",
                        "length and branch points of the channel skeleton",
                        "cytoskeleton"),
    "filaments": _family(r"(^|_)filament_(length|density|branch_points)$",
                         "length, density and branch points of the lines a ridge filter finds",
                         "filaments"),
    "haralick": _family(r"_haralick_", "Haralick co-occurrence statistics",
                        "texture_haralick"),
    "pftas": _family(r"_pftas_\d+$", "threshold adjacency statistics", "texture_pftas"),
    "lbp": _family(r"_lbp_", "local binary patterns", "texture_lbp"),
    "gabor": _family(r"_gabor_", "Gabor filter responses", "texture_gabor"),
    "granularity": _family(r"_granularity_\d+$", "granularity spectrum", "granularity"),
    "homogeneity": _family(r"_homogeneity_distance_\d+$",
                           "grey-level co-occurrence homogeneity", "texture"),
    "puncta": _family(r"_puncta_", "count, area and overlap of puncta",
                      "colocalisation_extra"),
    "edge_intensity": _family(r"_(integrated|max|mean|min|std)_edge$",
                              "intensity of the object edge pixels", "edge_intensity"),
    "mass_displacement": _family(
        r"_mass_displacement$", "distance of the intensity centre from the centroid",
        "intensity_moments", "funk"),
    "weighted_hu": _family(r"_weighted_hu_", "intensity-weighted Hu moments",
                           "intensity_moments"),
    "hu_moments": _family(r"(^|_)hu_\d+$", "Hu moments of the mask", "shape_extended"),
    "zernike": _family(r"(^|_)zernike_\d+$", "Zernike moments of the mask", "zernike"),
    "radial_distribution": _family(
        r"_(frac_at_d|mean_frac|radial_cv)_\d+$", "intensity in concentric rings",
        "radial_distribution"),
    "legacy_radial": _family(r"(^|_)rad_dist_", "six-bin radial distribution",
                             "legacy_radial"),
    "correlation": _family(
        r"_Pearson_correlation$|_M[12]_correlation_|_manders_|_correlation_",
        "Pearson and Manders coefficients of channel pairs",
        "coloc_block", "colocalisation", "funk"),
    "colocalisation": _family(
        r"_(icq|k[12]|rwc[12]|spearman|nmi|costes_m[12]|otsu_\w+|raw_k[12]|raw_overlap"
        r"|lstsq_slope_\w+)$", "further colocalisation coefficients of channel pairs",
        "colocalisation", "colocalisation_extra", "colocalisation_costes",
        "colocalisation_otsu"),
    "neighbours": _family(
        r"(^|_)(neighbors_within_\d+|nearest_neighbor_distance|second_neighbor_distance"
        r"|percent_touching|touching_neighbors)$", "neighbouring objects of the same type",
        "neighbours"),
    "object_distances": _family(
        r"_to_own_boundary|(^|_)relative_radial_position$|(^|_)distance_to_field_edge$"
        r"|(^|_)(centre|surface)_to_|(^|_)intensity_centre_offset$|(^|_)maxima_",
        "distances to the own boundary, the field edge and other objects",
        "object_distances"),
    "nucleus_distance": _family(r"_distance_to_(nucleus|pathogen)$",
                                "distance of the intensity to the nucleus and pathogen",
                                "intensity_distance"),
    "intensity_mode": _family(r"_mode_intensity$", "histogram mode of the intensity"),
    "intensity_entropy": _family(r"_entropy_intensity$|_shannon_entropy$",
                                 "histogram entropy of the intensity"),
    "intensity_basic": _family(
        r"_(mean|max|min|integrated|std|median|range)_intensity$",
        "mean, extremes, sum, spread and median of the intensity"),
    "intensity_distribution": _family(
        r"_(skew|kurtosis|iqr|cv|gini)_intensity$|_frac_(high|low)\d+$",
        "shape of the intensity distribution"),
    "intensity_percentiles": _family(r"_percentile_\d+$", "intensity percentiles"),
    "weighted_centroid": _family(r"_centroid_weighted", "intensity-weighted centroid"),
    "blur": _family(r"_blur$", "variance of the Laplacian"),
    "shape_extended": _family(r"(^|_)(compactness|form_factor|(max|mean|median)_radius)$",
                              "compactness, form factor and radii",
                              "shape_extended", "funk"),
    "shape": _family(
        r"^[a-z]+\w*?_(area|area_filled|area_bbox|convex_area|major_axis_length"
        r"|minor_axis_length|eccentricity|solidity|extent|perimeter|euler_number"
        r"|equivalent_diameter_area|feret_diameter_max|volume_voxels|volume_um3)$",
        "size and shape of the mask"),
}

#: Names that stand for several families, or for another spelling of one.
FAMILY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "intensity_histogram": ("intensity_mode", "intensity_entropy"),
    "texture_homogeneity": ("homogeneity",), "outside": ("outside_ring",),
    "inside": ("inside_ring",),
    "periphery": ("periphery_ring",), "neighbors": ("neighbours",),
    "entropy": ("intensity_entropy",), "mode": ("intensity_mode",)}

#: The state tables of a recompute, in the store's catalog.
_RECOMPUTE_DDL = (
    "CREATE TABLE IF NOT EXISTS spacr_recompute_runs (run_id VARCHAR PRIMARY KEY, "
    "families VARCHAR, state VARCHAR, wells_done INTEGER, wells_total INTEGER, "
    "started_at VARCHAR, finished_at VARCHAR, work VARCHAR)",
    "CREATE TABLE IF NOT EXISTS spacr_recomputed (run_id VARCHAR, table_name VARCHAR, "
    "plate VARCHAR, well VARCHAR, family VARCHAR, columns VARCHAR, "
    "definition_version INTEGER, code_sha VARCHAR, spacr_version VARCHAR, "
    "image_source VARCHAR, label_source VARCHAR, flat_field VARCHAR, "
    "registration VARCHAR, rows BIGINT, changed_rows BIGINT, computed_at VARCHAR, state VARCHAR)",
    "CREATE TABLE IF NOT EXISTS spacr_outdated (run_id VARCHAR, kind VARCHAR, "
    "name VARCHAR, why VARCHAR, families VARCHAR, since VARCHAR, mtime_ns BIGINT)",
    "CREATE TABLE IF NOT EXISTS spacr_removed_columns (run_id VARCHAR, table_name VARCHAR, "
    "plate VARCHAR, well VARCHAR, columns VARCHAR, reason VARCHAR, rows BIGINT, "
    "code_sha VARCHAR, spacr_version VARCHAR, removed_at VARCHAR, state VARCHAR)")

#: The tables of a store no measured feature enters.
_NOT_DERIVED = re.compile(
    r"^(barcodes|geometry|merge|objects|sbs_cells|phenotype\w*|reads\w*|crop_index|image|fov|funnel_.*"
    r"|measure_fields|intensity_rescale|confluency|settings|settings_history|png_list|ssCell_Crops"
    r"|object_counts)$")


#: The settings that ask for one set of feature definitions, OPS and Measure.
_DEFINITION_SETTINGS = {"ops": "ops_ph_feature_definitions", "classic": "feature_definitions"}

#: The column that names the definitions a row was measured with (item 1252).
_DEFINITIONS = "feature_definitions"

#: The group of :func:`recompute_families` for every family whose definition
#: changed since the project was measured.
CHANGED_GROUP = "changed"


def _definition_patterns(kind: str) -> Dict[int, Sequence[str]]:
    """``number -> column patterns`` of ``spacr.measurement_schema.FEATURE_DEFINITION_<kind>``; empty when the code has none.

    :param kind: ``CHANGES``, the columns whose values a number changed, or
        ``REMOVED``, those it stopped writing.
    """
    from . import measurement_schema

    found = getattr(measurement_schema, f"FEATURE_DEFINITION_{kind}", None) or {}
    return {int(n): tuple(patterns) for n, patterns in found.items()}


def _current_definitions() -> int:
    """The number of the feature definitions the code measures with; 1 for code that has only the first."""
    return max([1, *_definition_patterns("CHANGES"), *_definition_patterns("REMOVED")])


def _touched_since(column: str, held: int, kind: str) -> bool:
    """Whether a definition after ``held`` changed (or removed) ``column``."""
    from fnmatch import fnmatchcase

    return any(number > held and any(fnmatchcase(str(column).lower(), p) for p in patterns)
               for number, patterns in _definition_patterns(kind).items())


def _held_definitions(parts: "_Parts") -> Dict[str, int]:
    """``plate/well -> definitions`` its rows were measured with; a row that names none has the first.

    A table without the column says nothing when another of its well has it.

    :raises spacr.store.StoreError: when a well holds rows of two definitions.
    """
    from .store import StoreError

    found: Dict[str, set] = {}
    for part in parts.parts:
        where = f"{part['plate']}/{part['well']}"
        named = _DEFINITIONS in part["schema"].names
        if not named and any(_DEFINITIONS in p["schema"].names
                             for p in parts.of(None, part["plate"], part["well"])):
            continue
        values = (parts.read(part, [_DEFINITIONS]).column(0).unique().to_pylist()
                  if named else [None])
        found.setdefault(where, set()).update(1 if v is None else int(v) for v in values)
    mixed = [f"{where} ({', '.join(map(str, sorted(v)))})" for where, v in found.items()
             if len(v) > 1]
    if mixed:
        raise StoreError("rows measured with two feature definitions are in one well: "
                         + ", ".join(mixed[:5]))
    return {where: next(iter(v), 1) for where, v in found.items()}


def _changed_families(parts: "_Parts", without: Sequence[str] = ()) -> List[str]:
    """The families a project holds, but for the columns ``without``, whose definition changed since it was measured."""
    lowest = min(_held_definitions(parts).values(), default=1)
    held = _family_columns(parts)
    return [n for n in FEATURE_FAMILIES if any(
        _touched_since(c, lowest, "CHANGES") for t in held for c in held[t].get(n, ())
        if c not in without)]


#: The first feature definitions that write a family, where that is not the first.
_FAMILY_SINCE = {"inside_ring": 2}


def _with_blocks(kind: str, settings: Mapping[str, Any], blocks: Sequence[str]) -> Dict[str, Any]:
    """The recorded settings with measuring blocks switched on that the project was measured without.

    :param kind: ``ops`` or ``classic``.
    :param settings: the settings of a run.
    :param blocks: names of the ``needs`` of :data:`FEATURE_FAMILIES`.
    :returns: a copy; equal to ``settings`` when every block was on.
    :raises spacr.store.StoreError: for a block this kind of project does not measure.
    """
    from .measure import (_ALWAYS_MEASURED, _BLOCK_SETTINGS, MEASURE_BLOCK_FAMILIES,
                          PROFILE_FEATURE_FAMILIES, PROFILE_FEATURE_NAMED,
                          profile_feature_families)
    from .store import StoreError

    prefix = "ops_ph_" if kind == "ops" else ""
    out = dict(settings)
    held = list(profile_feature_families(settings.get(f"{prefix}profile_features"),
                                         settings.get(f"{prefix}profile_optional_families")))
    chosen = list(held)
    for block in blocks:
        name = _BLOCK_SETTINGS[kind].get(block)
        if name:
            if not settings.get(name, kind == "ops" and block == "texture"):
                out[name] = True
        elif block in (*PROFILE_FEATURE_FAMILIES, *PROFILE_FEATURE_NAMED, *MEASURE_BLOCK_FAMILIES):
            if block not in held and not (kind == "classic" and block in _ALWAYS_MEASURED):
                chosen.append(block)
        else:
            raise StoreError(f"the measuring block {block} is not one this project's module can "
                             "switch on")
    if chosen != held:
        out[f"{prefix}profile_features"] = chosen
    return out


def _new_columns(job: Mapping[str, Any], reader, families: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """The columns of families a project was measured without, from one field measured with them on.

    :param job: the run's job.
    :param reader: its project reader.
    :param families: the families the project holds no column of.
    :returns: ``column -> {"table": the store table that gets it, "store": the
        Arrow type name there, "run": the one in the per-cell run tables}``.
        A float is stored as float32.
    :raises spacr.store.StoreError: when the field is not measured, or a family gives no column.
    """
    import pandas as pd

    from .store import StoreError

    plate, well = job["wells"][0]
    field = _sample([(plate, well, f) for f in reader.fields(plate, well)], 1)[0][2]
    needs = sorted({b for n in families for b in FEATURE_FAMILIES[n]["needs"]})
    tables, _sources, why = reader.measure(plate, well, field, needs, _target(job, plate, well),
                                           True)
    if why:
        raise StoreError(f"nothing was replaced; {plate}/{well} {field}: {why}")
    out: Dict[str, Dict[str, Any]] = {}
    for name, table in tables.items():
        for column in table.columns:
            kind = table[column].dtype
            if family_of(column) not in families or not pd.api.types.is_numeric_dtype(kind):
                continue
            where = str(column).split("_", 1)[0] if job["kind"] == "ops" else name
            if where not in {p["table_name"] for p in reader.parts.parts}:
                continue
            whole = ("bool" if pd.api.types.is_bool_dtype(kind) else
                     "int64" if pd.api.types.is_integer_dtype(kind) else "")
            out[str(column)] = {"table": where, "store": whole or "float", "run": whole or (
                "float" if str(kind).lower() == "float32" else "double")}
    without = [n for n in families if not any(family_of(c) == n for c in out)]
    if without:
        raise StoreError(f"this project holds no column of {', '.join(without)}, and measuring "
                         f"{plate}/{well} {field} with them on gives none")
    return out


def family_of(column: str) -> Optional[str]:
    """The feature family a measured column belongs to, or None.

    :param column: a column of an object table, e.g. ``cell_dapi_mode_intensity``.
    """
    for name, entry in FEATURE_FAMILIES.items():
        if entry["columns"].search(str(column)):
            return name
    return None


def _families_named(names: Sequence[str]) -> List[str]:
    """The family names ``names`` stand for, groups resolved, in registry order.

    :raises spacr.store.StoreError: for a name that is no family or group.
    """
    from .store import StoreError

    wanted = set()
    for raw in ([names] if isinstance(names, str) else names):
        for part in str(raw).split(","):
            name = re.sub(r"[\s-]+", "_", part.strip().lower())
            if not name:
                continue
            if name not in FEATURE_FAMILIES and name not in FAMILY_GROUPS:
                raise StoreError(
                    f"{part.strip()!r} is not a feature family; the families are "
                    f"{', '.join(FEATURE_FAMILIES)} and the groups "
                    f"{', '.join(FAMILY_GROUPS)}")
            wanted.update(FAMILY_GROUPS.get(name, (name,)))
    if not wanted:
        raise StoreError("no feature family was named")
    return [n for n in FEATURE_FAMILIES if n in wanted]


def feature_families(project=None) -> List[Dict[str, Any]]:
    """The feature families, with the columns a project stores of each.

    :param project: a project folder or its store; None lists the families
        without columns.
    :returns: one entry per family: ``family``, ``what`` and, with a project,
        ``columns`` (``table -> [columns]``, empty for a family the project
        does not hold), ``changed`` (the columns whose current definition is
        not the stored one) and ``computed_at`` (of its latest recompute, or
        None).
    """
    out: List[Dict[str, Any]] = [{"family": n, "what": e["what"]}
                                 for n, e in FEATURE_FAMILIES.items()]
    if project is None:
        return out
    parts = _Parts(_project_store(project))
    held = _family_columns(parts)
    recorded = _recorded_versions(parts.project)
    lowest = min(_held_definitions(parts).values(), default=1)
    changed = {c for names in held.values() for columns in names.values() for c in columns
               if _touched_since(c, lowest, "CHANGES")}
    for entry in out:
        name = entry["family"]
        entry["columns"] = {t: c[name] for t, c in held.items() if name in c}
        entry["changed"] = sorted(c for c in changed if family_of(c) == name)
        entry["computed_at"] = max((v[1] for k, v in recorded.items() if k[3] == name),
                                   default=None)
    return out


def _project_store(project) -> str:
    """The store folder of a project: the folder itself, or its ``measurements``."""
    from .store import CATALOG, StoreError, _store_root

    root = os.path.abspath(os.fspath(project))
    child = os.path.join(root, "measurements")
    found = _store_root(child if os.path.isfile(os.path.join(child, CATALOG)) else root)
    if not os.path.isfile(os.path.join(found, CATALOG)):
        raise StoreError(f"{found} holds no {CATALOG}; a feature recompute needs a store "
                         "project (spacr store migrate converts a measurements.db)")
    return found


class _Parts:
    """The parts of a store's object tables, sealed or not: who wrote them, their schema, their rows."""

    #: The object tables, in the order they are listed; the classic organelle
    #: roles and summaries follow by name.
    TABLES = re.compile(r"^(?!.*__(keys|rows)$)(cell|nucleus|cytoplasm|cell_wide|pathogen|organelle\w*"
                        r"|(cell|nucleus|pathogen|cytoplasm)_organelle_summary)$")

    def __init__(self, project: str):
        """Read the catalog of ``project``."""
        import base64

        import pyarrow as pa
        import pyarrow.parquet as pq

        from .store import CATALOG, _connect
        from .store_seal import SEALED_FILES, sealed_tables

        self.project = project
        self.catalog = os.path.join(project, CATALOG)
        self.parts: List[Dict[str, Any]] = []
        conn = _connect(self.catalog, read_only=True)
        try:
            self.sealed = set(sealed_tables(conn))
            names = [d[0] for d in conn.execute("SELECT * FROM spacr_files LIMIT 0").description]
            rows = [dict(zip(names, r)) for r in conn.execute(
                "SELECT * FROM spacr_files WHERE kind = 'parquet' ORDER BY path").fetchall()]
            self.everything = [dict(r, sealed=False) for r in rows]
            if self.sealed:
                for number, text, record in conn.execute(
                        f"SELECT part, schema_b64, record FROM {SEALED_FILES}").fetchall():
                    record = dict(json.loads(record), sealed=True, number=int(number))
                    if self.TABLES.match(record["table_name"]):
                        record["schema"] = pa.ipc.read_schema(
                            pa.py_buffer(base64.b64decode(text)))
                    self.everything.append(record)
        finally:
            conn.close()
        for part in self.everything:
            if self.TABLES.match(part["table_name"]):
                if "schema" not in part:
                    part["schema"] = pq.read_schema(os.path.join(project, part["path"]))
                self.parts.append(part)
        self.parts.sort(key=lambda p: (p["table_name"], str(p["plate"]), str(p["well"]),
                                       str(p["path"])))

    def of(self, table=None, plate=None, well=None) -> List[Dict[str, Any]]:
        """The object parts of a table, plate and well (each every one when None)."""
        return [p for p in self.parts
                if (table is None or p["table_name"] == table)
                and (plate is None or str(p["plate"]) == str(plate))
                and (well is None or str(p["well"]) == str(well))]

    def tables(self) -> List[str]:
        """The object tables."""
        return sorted({p["table_name"] for p in self.parts})

    def wells(self) -> List[Tuple[str, str]]:
        """``(plate, well)`` of every object part."""
        return sorted({(str(p["plate"]), str(p["well"])) for p in self.parts})

    def read(self, part: Mapping[str, Any], columns: Sequence[str],
             where: str = "", params: Sequence[Any] = ()):
        """Rows of one part over ``columns`` as an Arrow table, in part order."""
        from .store import _arrow_of, _connect, _ident, _literal
        from .store_seal import PART_COLUMN, ROW_COLUMN, native_name

        names = ", ".join(_ident(c) for c in columns)
        if part["sealed"]:
            conn = _connect(self.catalog, read_only=True)
            source = f"{_ident(native_name(part['table_name']))} WHERE {PART_COLUMN} = {part['number']}"
            order = ROW_COLUMN
        else:
            conn = _connect()
            path = os.path.join(self.project, part["path"])
            source = f"read_parquet({_literal(path)}, file_row_number = true) WHERE true"
            order = "file_row_number"
        try:
            return _arrow_of(conn, f"SELECT {names} FROM {source}"
                             f"{' AND ' + where if where else ''} ORDER BY {order}", list(params))
        finally:
            conn.close()


def _and_keys(tables) -> List[str]:
    """Tables and their key tables, which repeat the columns that are no float."""
    from .store import _keys_name

    return [name for table in tables for name in (table, _keys_name(table))]


def _numeric(kind) -> bool:
    """Whether an Arrow type holds numbers or flags."""
    import pyarrow as pa

    return (pa.types.is_floating(kind) or pa.types.is_integer(kind) or pa.types.is_boolean(kind))


def _family_columns(parts: "_Parts") -> Dict[str, Dict[str, List[str]]]:
    """``table -> {family: [columns]}`` of the numeric columns a store's object tables hold."""
    out: Dict[str, Dict[str, List[str]]] = {}
    for part in parts.parts:
        mine = out.setdefault(part["table_name"], {})
        for field in part["schema"]:
            name = family_of(field.name) if _numeric(field.type) else None
            if name and field.name not in mine.setdefault(name, []):
                mine[name].append(field.name)
    return out


def _recorded_versions(project: str) -> Dict[tuple, Tuple[int, str]]:
    """``(table, plate, well, family) -> (definition version, computed at)`` of the current recomputes; empty for a project without a store."""
    from .store import CATALOG, _connect

    if not os.path.isfile(os.path.join(project, CATALOG)):
        return {}
    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        rows = conn.execute(
            "SELECT table_name, plate, well, family, definition_version, computed_at FROM "
            "spacr_recomputed WHERE state = 'current'").fetchall()
    except Exception:
        return {}
    finally:
        conn.close()
    return {tuple(r[:4]): (int(r[4]), str(r[5])) for r in rows}


def _stat_digest(paths: Sequence[str]) -> str:
    """A sha256 over the name, size and time of files (their pixels are not read)."""
    import hashlib

    digest = hashlib.sha256()
    for path in sorted(paths):
        info = os.stat(path)
        digest.update(f"{os.path.basename(path)}:{info.st_size}:{info.st_mtime_ns};".encode())
    return digest.hexdigest()


def _array_digest(arrays: Mapping[str, Any]) -> str:
    """A sha256 over label images, by name, whatever integer type they are read in."""
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        digest.update(f"{name}:{array.shape};".encode())
        digest.update(np.ascontiguousarray(array.astype(np.uint32)).tobytes())
    return digest.hexdigest()


def _ops_keys(names: Sequence[str]) -> List[str]:
    """The columns that name a stored OPS cell: its field and label, else its ``object_key``.

    ``object_key`` holds the same two numbers and the well. It is read only
    where they are absent: a key above 2**53 (wells from E12 on, W1 to W6
    among them) was stored rounded to a multiple of 8 by
    ``ops_engine._ph_arrow_keys``, so up to 8 cells share one.
    """
    names = set(names)
    field = next((n for n in ("fieldID", "field") if n in names), None)
    return [field, "object_label"] if field and "object_label" in names else ["object_key"]


def _ops_cells(table) -> Tuple[np.ndarray, np.ndarray]:
    """``(site, label)`` of each row of an Arrow table holding :func:`_ops_keys`."""
    keys = _ops_keys(table.column_names)
    if len(keys) == 1:
        key = np.asarray(table.column("object_key")).astype(np.int64)
        return (key >> _LABEL_BITS) & (2 ** _FIELD_BITS - 1), key & (2 ** _LABEL_BITS - 1)
    fields = table.column(keys[0]).to_pandas()
    if keys[0] == "fieldID":
        fields = fields.astype(str).str[1:]
    return (fields.astype(np.int64).to_numpy(),
            np.asarray(table.column("object_label")).astype(np.int64))


class _ProjectFields:
    """A finished project being recomputed: its job, its store parts and the settings of its wells (item 1255)."""

    def __init__(self, job: Mapping[str, Any]):
        """:param job: the run's ``job.json``."""
        self.job = job
        self.run = job["run_folder"]
        self.parts = _Parts(job["project"])
        self.cache: Dict[str, Any] = {}
        self.notes: List[str] = []

    def settings(self, plate: str, well: str) -> Dict[str, Any]:
        """The recorded settings of one well."""
        return self.job["settings"][self.job["well_run"][f"{plate}/{well}"]]


class _OpsFields(_ProjectFields):
    """An OPS project: its fields, their stored rows and their measurement (item 1255)."""

    kind = "ops"
    keys = ("site", "label")

    def copies(self, plate: str, well: str) -> List[Tuple[str, str]]:
        """``(kind, path)`` of the well's run tables holding the features of every copy of a cell."""
        from . import ops_engine as engine

        found = engine._ph_cell_parts(self.run, well)
        return [(k, p) for k, p in zip(("cells", "rescued"), found)]

    def field_copies(self, well: str, name: str = "phenotype_cells") -> Dict[int, str]:
        """``site -> path`` of the well's per-field tables.

        A rescue table none of whose cells is in the well's run tables is left
        out: an earlier rescue wrote it, and the last one moved no cell into
        that field (item 1290). One that holds only some of them is kept, so
        the caller still refuses it.
        """
        from .well_relocation import resolve_well_path

        folder = resolve_well_path(self.run, well, os.path.join(
            _engine_well_dir(self._engine(), self.run, well), name))
        if not os.path.isdir(folder):
            return {}
        found = {int(m[1]): os.path.join(folder, n) for n in sorted(os.listdir(folder))
                 for m in [re.fullmatch(r"site-(\d+)\.parquet", n)] if m}
        tables = self.copies("", well) if found and name == "phenotype_rescue" else []
        if not tables:
            return found
        import pyarrow.parquet as pq

        keys = ["site", "label"]
        held = {key for _kind, path in tables for key in _site_labels(
            pq.read_table(path, columns=keys, filters=[("site", "in", list(found))]))}
        rows = {site: _site_labels(pq.read_table(path, columns=keys))
                for site, path in found.items()}
        return {site: path for site, path in found.items() if not rows[site] or held & rows[site]}

    @staticmethod
    def _engine():
        """``spacr.ops_engine``."""
        from . import ops_engine

        return ops_engine

    def index(self, plate: str, well: str):
        """``site, label, rescued`` of every stored cell of a well: its run tables, else its store rows."""
        import pandas as pd
        import pyarrow.parquet as pq

        if ("index", plate, well) in self.cache:
            return self.cache["index", plate, well]
        frames = []
        for kind, path in self.copies(plate, well):
            names = [n for n in ("site", "label", "rescue_source_field")
                     if n in pq.read_schema(path).names]
            frame = pq.read_table(path, columns=names).to_pandas()
            frame["rescued"] = (kind == "rescued")
            if "rescue_source_field" in frame:
                frame["rescued"] |= frame.pop("rescue_source_field").notna()
            frames.append(frame)
        if frames:
            out = pd.concat(frames, ignore_index=True)
        else:
            part = self.parts.of("cell", plate, well)[0]
            held = part["schema"].names
            table = self.parts.read(part, _ops_keys(held) + [
                n for n in ("rescue_source_field",) if n in held])
            out = table.to_pandas()
            out["site"], out["label"] = _ops_cells(table)
            out["rescued"] = (out["rescue_source_field"].notna()
                              if "rescue_source_field" in out else False)
        out = out[["site", "label", "rescued"]].astype(
            {"site": np.int64, "label": np.int64, "rescued": bool})
        self.cache["index", plate, well] = out
        return out

    def fields(self, plate: str, well: str) -> List[str]:
        """The fields to measure: ``site-<n>``, then ``rescue-<n>``."""
        index = self.index(plate, well)
        return [f"{'rescue' if r else 'site'}-{s}" for r, s in sorted(
            set(zip(index["rescued"].tolist(), index["site"].tolist())))]

    def check(self, plate: str, well: str, columns: Sequence[str]) -> List[str]:
        """Why a well cannot be measured with its recorded inputs; empty when it can."""
        engine = self._engine()
        out: List[str] = []
        settings = self.settings(plate, well)
        self._note_rounded_keys(plate, well)
        gone = self.missing_tables(plate, well)
        if gone:
            return gone
        if not settings.get("ops_ph_channels"):
            return [f"{plate}/{well}: the run settings the store records name no ops_ph_channels"]
        if settings.get("ops_ph_measure_gpu") and not _card():
            out.append(f"{plate}/{well}: it was measured on a GPU (ops_ph_measure_gpu) and "
                       "this process sees none")
        for field in self.fields(plate, well):
            try:
                why = self.build(plate, well, field)[3]
            except (OSError, ValueError, KeyError) as error:
                return [*out, f"{plate}/{well} {field}: {error}"]
            if why:
                out.append(f"{plate}/{well} {field}: {why}")
        marker = _part_options(self.run, well)
        if os.path.isfile(marker):
            with open(marker, encoding="utf-8") as handle:
                recorded = json.load(handle)
            first = next((f for f in self.fields(plate, well) if f.startswith("site-")), None)
            number = self.job["held"][f"{plate}/{well}"]
            now = dict(self.build(plate, well, first, None, number)[1]) if first else {}
            if engine._ph_object_roles(settings):
                now["objects"] = engine._ph_object_options(settings)
            if engine._ph_flatfield_mode(settings) == "exact":
                from .ops_flatfield import load_flat_maps

                try:
                    now["flatfield"] = load_flat_maps(engine._ph_flat_folder(
                        settings, self.run), engine._ph_channels(settings))[2]["md5"]
                except (OSError, ValueError, KeyError) as error:
                    out.append(f"{plate}/{well}: the flat-field maps: {error}")
            now = json.loads(json.dumps(now))
            differ = [n for n in sorted(set(now) | set(recorded))
                      if (now.get(n) or None) != (recorded.get(n) or None)]
            out += [f"{plate}/{well}: {n} is {now.get(n)!r} now and was {recorded.get(n)!r} "
                    f"when its fields were measured ({marker})" for n in differ]
        else:
            self.notes.append(f"{plate}/{well}: {marker} is not there, so the settings its fields "
                              "were measured with are taken from the store's run record only")
        if (any(f.startswith("rescue-") for f in self.fields(plate, well))
                and any(family_of(c) in ("neighbours", "outside_ring") for c in columns)
                and hasattr(engine, "_ph_stored_context")):
            path = engine._ph_cross_field_path(self.run, well)
            if not os.path.isfile(path):
                out.append(f"{plate}/{well}: it holds rescued cells and {path} is not there, so "
                           "the cells around them are not known; the neighbour and outside "
                           "columns cannot be measured")
        if any(f.startswith("rescue-") for f in self.fields(plate, well)):
            spec = engine._ph_secondary(settings)
            moved = [c for c in (spec or {}).get("channels") or ()
                     if any(f"_{str(c).lower()}_" in name for name in columns)]
            if moved:
                late = [f for f in self.fields(plate, well) if f.startswith("rescue-")
                        and not self.build(plate, well, f)[2]]
                if late:
                    out.append(
                        f"{plate}/{well}: {len(late)} field(s) hold rescued cells measured "
                        f"without the recorded shift of {', '.join(moved)} "
                        "(secondary_dy, secondary_dx); measure the rescued cells again "
                        "with it first, or name families of other channels only")
        return out

    def missing_tables(self, plate: str, well: str) -> List[str]:
        """The per-cell run tables of a well that should be there and are not; the plate tables are made from them."""
        import pyarrow.parquet as pq

        from .well_relocation import resolve_well_path

        engine = self._engine()
        cells = engine._ph_cells_path(self.run, well)
        if not self.copies(plate, well):
            return [f"{plate}/{well}: its per-cell table {cells} is not there"]
        rescued = engine._ph_rescued_path(self.run, well)
        if os.path.isfile(resolve_well_path(self.run, well, rescued)):
            return []
        owners = engine._ph_cross_field_path(self.run, well)
        count = 0
        if os.path.isfile(owners) and "rescue_source_field" in pq.read_schema(owners).names:
            held = pq.read_table(owners, columns=["owner_status", "is_owner"]).to_pandas()
            count = int((held["owner_status"].eq("rescued") & held["is_owner"].astype(bool)).sum())
        for _name, path in self.copies(plate, well) if count else ():
            if "rescue_source_field" in pq.read_schema(path).names and pq.read_table(
                    path, columns=["rescue_source_field"]).column(0).null_count < pq.read_metadata(
                        path).num_rows:
                return []
        return ([f"{plate}/{well}: {owners} lists {count} rescued cell(s) and their table "
                 f"{rescued} is not there"] if count else [])

    def _note_rounded_keys(self, plate: str, well: str) -> None:
        """Note a well whose stored ``object_key`` is not the key of its field and label."""
        from .ops_run_infra import integer_cell_key
        from .schema import parse_well

        for part in self.parts.of("cell", plate, well):
            keys = _ops_keys(part["schema"].names)
            if len(keys) == 1 or "object_key" not in part["schema"].names:
                continue
            table = self.parts.read(part, [*keys, "object_key"])
            row, column = parse_well(well, strict=True)
            wrong = int((np.asarray(table.column("object_key")).astype(np.int64)
                         != integer_cell_key(int(row[1:]), int(column[1:]),
                                             *_ops_cells(table))).sum())
            if wrong:
                self.notes.append(f"{plate}/{well}: object_key of {wrong} of {part['rows']} cells "
                                  "is not the key of their field and label; the rows are "
                                  "matched by field and label")

    def build(self, plate: str, well: str, field: str, switches=None,
              definitions: Optional[int] = None, new: bool = False):
        """:func:`_field_task` of one field, refused when an input is not there; ``new`` with the added blocks on."""
        from .project_layout import Layout

        engine = self._engine()
        kind, site = field.split("-")
        number = int(definitions or self.job["held"][f"{plate}/{well}"])
        settings = dict(self.settings(plate, well), **{_DEFINITION_SETTINGS["ops"]: number})
        if new:
            settings = _with_blocks("ops", settings, self.job["blocks"])
        job = dict(self.job, settings=settings, context=True,
                   measure_gpu=bool(settings.get("ops_ph_measure_gpu")))
        has = {n for n in ENGINE_HELPERS if hasattr(engine, n)}
        if ("files", well) not in self.cache and self.stored_images(plate, well, settings):
            self.cache["files", well] = {}
        task, options, shift, why = _field_task(engine, job, has, self.cache, plate, well,
                                                int(site), kind == "rescue", "", switches)
        if why:
            return None, options, shift, why
        if number > 1:
            options = dict(options, **{_DEFINITIONS: number})
            task = dict(task, **{_DEFINITIONS: number})
        spec = engine._ph_secondary(settings)
        if spec and kind == "site":
            moves = engine._ph_channel_map(shift)
            lost = [c for c in spec["channels"] if str(c).upper() not in moves]
            if lost:
                return None, options, shift, ("no registration shift is recorded for "
                                              + ", ".join(lost))
        if not os.path.exists(task["mask_path"]):
            return None, options, shift, f"its labels {task['mask_path']} are not there"
        if not task.get("store_field"):
            files = task.get("files") or {}
            gone = [p for p in files.values() if not os.path.exists(str(p))]
            if not files or gone:
                return None, options, shift, (
                    "its images are neither in fov.ome.zarr nor in phenotype_source "
                    f"({gone[0] if gone else settings.get('phenotype_source')})")
        if kind == "site":
            stored = engine._ph_digests(Layout.of(self.run).phenotype_masks(well)).get(site)
            now = engine._ph_transform_digest(shift) or "none"
            if stored is not None and stored != now:
                return None, options, shift, (
                    f"its labels were made with the registration digest {stored}, and the "
                    f"recorded transforms have digest {now}")
        return task, options, shift, ""

    def stored_images(self, plate: str, well: str, settings: Mapping[str, Any]) -> bool:
        """Whether ``fov.ome.zarr`` holds the images and labels of every field, so the tile folder is not listed."""
        engine = self._engine()
        paths = engine._ph_mask_paths(self.run, plate, well, settings)
        return all(paths.get(site) and engine._ph_store_source(
            self.job["plate_store"], plate, well, site, paths[site])
            for site in set(self.index(plate, well)["site"].tolist()))

    def switches(self, needs):
        """The :func:`_field_task` switches that leave out the blocks ``needs`` does not name."""
        if needs is None:
            return None

        def apply(settings, options):
            """``(settings, options)`` with only the needed blocks on."""
            settings = dict(settings, ops_ph_texture=bool(
                settings.get("ops_ph_texture", True)) and "texture" in needs)
            chosen = [n for n in options.get("profile_features") or () if n in needs]
            return settings, dict(options, profile_features=chosen or None,
                                  zernike=options["zernike"] and "zernike" in needs,
                                  funk_features=options["funk_features"] and "funk" in needs)
        return apply

    def measure(self, plate: str, well: str, field: str, needs, definitions: int,
                new: bool = False):
        """``({"cells": table}, sources, why)`` of one field, keyed by ``label``; ``new`` with the added blocks on."""
        engine = self._engine()
        task, _options, shift, why = self.build(plate, well, field, self.switches(needs),
                                                    definitions, new)
        if why:
            return {}, {}, why
        table, unreadable, _shape = engine._ph_measure_table(task)
        if table is None:
            return {}, {}, f"its images cannot be read: {unreadable}"
        from .ops_field_store import read_ph_masks

        names = ["nuclei", "cells", *(task.get("objects") or ())]
        labels = (read_ph_masks(task["mask_path"], names=names))
        sources = {"labels": {"path": task["mask_path"], "names": names,
                              "sha256": _array_digest(labels)},
                   "registration": engine._ph_transform_digest(shift)}
        note = (self.cache.get("registration_notes", {})
                .get(f"{plate}/{well}", {}).get(int(field.split("-")[1])))
        if note:
            sources["registration_unproven"] = note
        if task.get("store_field"):
            from pathlib import Path

            from .image_store import _image_entries

            entry = _image_entries(Path(task["store_field"]["store"]))[task["store_field"]["name"]]
            sources["images"] = {"path": task["store_field"]["store"], "key": entry.get("key"),
                                 "sha256": entry.get("plane_sha256")}
        else:
            paths = [str(p) for p in task["files"].values()]
            sources["images"] = {"path": os.path.dirname(paths[0]),
                                 "files_digest": _stat_digest(paths)}
        table = table.assign(site=int(field.split("-")[1])).reset_index(drop=True)
        return {"cells": table}, sources, ""

    def stored(self, plate: str, well: str, field: str):
        """``[(name, Arrow table with the keys, measured name, schema)]``: every stored copy of a field's rows."""
        import pyarrow.parquet as pq

        from .schema import parse_well

        kind, site = field.split("-")
        index = self.index(plate, well)
        labels = set(index.loc[(index["site"] == int(site))
                               & (index["rescued"] == (kind == "rescue")), "label"])
        out = []
        for name, path in self.copies(plate, well):
            part = self.field_copies(well).get(int(site)) if name == "cells" and kind == "site" else None
            table = pq.read_table(part or path, filters=None if part else [("site", "=", int(site))])
            out.append((name, table, table.schema))
        row, column = parse_well(well, strict=True)
        low = ((int(row[1:]) * 100 + int(column[1:])) * 2 ** _FIELD_BITS + int(site)) * 2 ** _LABEL_BITS
        for part in self.parts.of(None, plate, well):
            keys = _ops_keys(part["schema"].names)
            names = [f.name for f in part["schema"] if f.name in keys
                     or (_numeric(f.type) and family_of(f.name))]
            where, values = {
                "fieldID": ("fieldID = ?", [f"f{site}"]), "field": ("field = ?", [int(site)]),
                "object_key": ("object_key BETWEEN ? AND ?", [low, low + 2 ** _LABEL_BITS - 1]),
            }[keys[0]]
            table = self.parts.read(part, names, where, values)
            table = table.append_column("label", _arrow_ints(_ops_cells(table)[1]))
            out.append((part["table_name"], table.drop_columns(keys), part["schema"]))
        return [(n, _rows_in(t, labels), "cells", s) for n, t, s in out]


def _arrow_ints(values):
    """An int64 Arrow array."""
    import pyarrow as pa

    return pa.array(np.asarray(values, dtype=np.int64))


def _rows_in(table, labels):
    """The rows of ``table`` whose ``label`` is in ``labels``."""
    import pyarrow as pa

    mine = np.asarray(table.column("label")).astype(np.int64)
    return table.filter(pa.array(np.isin(mine, np.fromiter(labels, np.int64, len(labels)))))


def _card() -> bool:
    """Whether this process sees a CUDA card."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class _ClassicFields(_ProjectFields):
    """A project measured by Measure: its fields, their stored rows and their measurement (item 1255)."""

    kind = "classic"
    #: What ``object_key`` is made of; the summary tables hold no ``object_key``.
    keys = ("file_name", "object_label")

    def source(self) -> str:
        """The folder or store Measure reads the fields from."""
        if "source" not in self.cache:
            from .measure import _measure_merged_folder

            self.cache["source"] = _measure_merged_folder(self.run)
        return self.cache["source"]

    def fields(self, plate: str, well: str) -> List[str]:
        """The field files of a well: those Measure recorded as measured, and those its rows name."""
        from . import schema
        from .measurement_store import measured_fields

        if "fields" not in self.cache:
            found: Dict[tuple, set] = {}
            for name in measured_fields(self.job["project"]):
                stem = os.path.splitext(os.path.basename(name))[0]
                try:
                    where = schema.parse_field_stem(stem, timelapse=stem.count("_") >= 3)
                except Exception:
                    continue
                found.setdefault((str(where.plateID), f"{where.rowID}{where.columnID}"),
                                 set()).add(stem + ".npy")
            for part in self.parts.parts:
                if "file_name" in part["schema"].names:
                    for value in set(self.parts.read(part, ["file_name"]).column(0).to_pylist()):
                        found.setdefault((str(part["plate"]), str(part["well"])),
                                         set()).add(f"{value}.npy")
            self.cache["fields"] = found
        return sorted(self.cache["fields"].get((str(plate), str(well)), ()))

    def check(self, plate: str, well: str, columns: Sequence[str]) -> List[str]:
        """Why a well cannot be measured with its recorded inputs; empty when it can."""
        from .errors import ConfigurationError
        from .image_store import _list_fields
        from .psf_measurement import (SIGNATURE_KEY, measurement_psf_signature,
                                      prepare_measurement_psf)

        settings = self.settings(plate, well)
        where = f"{plate}/{well}"
        if not settings.get("channels"):
            return [f"{where}: the run settings the store records name no channels"]
        out = []
        if settings.get("timelapse_objects") == "nucleus" and settings.get("timelapse"):
            out.append(f"{where}: a time course tracked by nucleus writes its labels while it "
                       "is measured (timelapse_objects); it is not recomputed")
        if settings.get("measure_gpu") and not _card():
            out.append(f"{where}: it was measured on a GPU (measure_gpu) and this process "
                       "sees none")
        try:
            there = set(_list_fields(self.source()))
        except (ConfigurationError, OSError) as error:
            return out + [f"{where}: {error}"]
        gone = [f for f in self.fields(plate, well) if f not in there]
        if gone:
            out.append(f"{where}: {len(gone)} measured field(s) are not in {self.source()} "
                       f"({', '.join(gone[:3])})")
        now = measurement_psf_signature(prepare_measurement_psf(dict(settings, src=self.source())))
        if settings.get(SIGNATURE_KEY) not in (None, now):
            out.append(f"{where}: the point-spread correction is {now!r} now and was "
                       f"{settings[SIGNATURE_KEY]!r}")
        if settings.get("illumination_correction") and not self.flat(settings):
            out.append(f"{where}: it was measured with an illumination correction whose saved "
                       "model is not there (illumination_model)")
        return out

    def flat(self, settings: Mapping[str, Any]) -> Optional[str]:
        """The saved illumination model of the run, or None."""
        from .illumination import _model_folder, model_path_in

        path = str(settings.get("illumination_model") or "").strip() or model_path_in(
            _model_folder(self.run))
        return path if settings.get("illumination_correction") and os.path.exists(path) else None

    def switches(self, settings: Mapping[str, Any], needs) -> Dict[str, Any]:
        """The recorded settings with only the blocks ``needs`` names on (all of them when None)."""
        out = dict(settings)
        if needs is None:
            return out
        from .measure import profile_feature_families

        chosen = [n for n in profile_feature_families(
            settings.get("profile_features"), settings.get("profile_optional_families"))
            if n in needs]
        out.update(profile_features=chosen or None, profile_optional_families=None)
        for key, names in (("homogeneity", ("texture",)), ("radial_dist", ("legacy_radial",)),
                           ("calculate_correlation", ("coloc_block", "colocalisation")),
                           ("funk_object_features", ("funk",)),
                           ("spatial_measurements", ("neighbours",)),
                           ("object_distances", ("object_distances",)),
                           ("zernike", ("zernike",))):
            if not set(names) & set(needs):
                out[key] = False
        if "intensity_distance" not in needs:
            out["distance_gaussian_sigma"] = 0
        return out

    def measure(self, plate: str, well: str, field: str, needs, definitions: int,
                new: bool = False):
        """``({table: rows}, sources, why)`` of one field, keyed by field and object, by Measure's own field worker.

        ``new`` measures with the added blocks on.
        """
        import pandas as pd

        from . import measurement_store as tables
        from .database_concurrency import _capture_write_packet
        from .measure import _TABLES_ONLY, _measure_crop_core, _read_measure_field
        from .utils import _merge_and_save_to_database

        settings = self.settings(plate, well)
        if new:
            settings = _with_blocks("classic", settings, self.job["blocks"])
        settings = self.switches(settings, needs)
        settings.update({_DEFINITION_SETTINGS["classic"]: int(definitions),
                         "src": self.source(), "save_png": False, "save_arrays": False,
                         "plot": False, "export_vvvv": False, "confluency": False,
                         "save_measurements": True, "verbose": False, _TABLES_ONLY: True})
        with _illumination(self.flat(settings), settings), _capture_write_packet() as writes:
            result = _measure_crop_core(0, [], field, settings)
        if result[4]:
            return {}, {}, str(result[4]).strip().splitlines()[-1]
        scratch = os.path.join(self.job["work"], "scratch")
        tables.ensure_store(os.path.join(scratch, "measurements"))
        with tables.field_packet() as packet:
            for name, arguments, keywords in writes:
                if name == "merge":
                    arguments = list(arguments)
                    arguments[3] = scratch
                    _merge_and_save_to_database(*arguments, **keywords)
        out = {t: tables._clean(tables._with_keys(t, pd.concat(
            frames, ignore_index=True, sort=False))) for t, frames in packet.items()}
        path = os.path.join(self.source(), field)
        data = _read_measure_field(path, settings)
        roles = {k[:-len("_mask_dim")]: int(v) for k, v in settings.items()
                 if k.endswith("_mask_dim") and v is not None}
        sources = {"images": {"path": path, "planes": list(settings["channels"])},
                   "labels": {"path": path, "names": sorted(roles), "sha256": _array_digest(
                       {r: data[..., d] for r, d in roles.items()})}}
        from .image_store import _is_merged_store, _store_entries

        entry = (_store_entries(self.source()).get(field) if _is_merged_store(self.source())
                 else None) or {}
        if entry.get("plane_sha256"):
            sources["images"]["sha256"] = entry["plane_sha256"]
        elif os.path.isfile(path):
            sources["images"]["files_digest"] = _stat_digest([path])
        return out, sources, ""

    def stored(self, plate: str, well: str, field: str):
        """As :meth:`_OpsFields.stored`: the store rows of one field, table by table."""
        out = []
        for part in self.parts.of(None, plate, well):
            names = [f.name for f in part["schema"] if f.name in self.keys
                     or (_numeric(f.type) and family_of(f.name))]
            table = self.parts.read(part, names, "file_name = ?",
                                    [os.path.splitext(field)[0]])
            out.append((part["table_name"], table, part["table_name"], part["schema"]))
        return out

    def copies(self, plate: str, well: str) -> List[Tuple[str, str]]:
        """None: Measure keeps its features in the store only."""
        return []


class _illumination:
    """Measure one field with a saved illumination model, and leave the process as it was."""

    def __init__(self, path: Optional[str], settings: Mapping[str, Any]):
        """:param path: the model, or None for no correction."""
        self.path, self.settings = path, settings

    def __enter__(self):
        """Install the correction."""
        if self.path:
            from .illumination import (HOOKS_ENV_VAR, MODEL_ENV_VAR, ON_MISSING_ENV_VAR,
                                       enable_illumination_correction)

            self.before = {n: os.environ.get(n) for n in (
                HOOKS_ENV_VAR, MODEL_ENV_VAR, ON_MISSING_ENV_VAR)}
            enable_illumination_correction(self.path, on_missing=str(
                self.settings.get("illumination_on_missing", "error")), verbose=False)

    def __exit__(self, *_error):
        """Remove it again."""
        if self.path:
            from .illumination import HOOK_NAME
            from .measure_hooks import unregister_preprocessing_hook

            unregister_preprocessing_hook(HOOK_NAME)
            for name, value in self.before.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _context_rows(reader, plate: str, well: str, field: str) -> List[Tuple[Any, Any]]:
    """The neighbour and outside-ring values measured before the rescued cells were counted (item 1253).

    A rescued cell was measured among the rescued cells of its field only, so
    each of its values may change. A cell of the field changes where a
    rescued cell appears, or a copy of it goes, within reach of the feature
    (``ops_engine._ph_context_affected``). Empty for a field without rescued
    cells, and for code without that correction.
    """
    engine = reader._engine()
    task = reader.build(plate, well, field)[0]
    context = (task or {}).get("context")
    if context is None or not hasattr(engine, "_ph_context_affected"):
        return []
    if field.startswith("rescue-"):
        index = reader.index(plate, well)
        mine = index.loc[index["rescued"] & (index["site"] == int(field.split("-")[1])), "label"]
        return [(re.compile(f"{FEATURE_FAMILIES[n]['columns'].pattern}"), mine.tolist())
                for n in ("neighbours", "outside_ring")]
    from .ops_field_store import read_ph_masks

    masks = read_ph_masks(task["mask_path"], names=["nuclei", "cells"])
    found = engine._ph_context_affected(
        masks["nuclei"].astype(np.int32), masks["cells"].astype(np.int32), context,
        outside_rule=task.get("outside_rule") or "object")
    tails = {"neighbors_within": r"_neighbors_within_\d+$",
             "nearest_neighbor_distance": r"_nearest_neighbor_distance$",
             "second_neighbor_distance": r"_second_neighbor_distance$",
             "touching": r"_(percent_touching|touching_neighbors)$",
             "outside": r"_(enclosed|\w*?_?outside_\w+)$"}
    out = []
    for feature, labels in found.items():
        role, tail = str(feature).split("_", 1)
        out.append((re.compile(f"^{role}{tails[tail]}"), labels))
    return out


def _shift_rows(reader, plate: str, well: str, field: str) -> List[Tuple[Any, Any]]:
    """The second-round values of rescued cells measured without the recorded whole-pixel shift (item 1253).

    Every column of a moved channel of the field's rescued cells may change.
    Empty where the shifts are those of ``ops_phenotype_registration``, which
    the seam rescue always applied, and for code that does not apply them.
    """
    if not field.startswith("rescue-"):
        return []
    engine = reader._engine()
    shift = reader.build(plate, well, field)[2]
    spec = engine._ph_secondary(reader.settings(plate, well))
    if not shift or not spec or engine._ph_flat_first(shift):
        return []
    index = reader.index(plate, well)
    mine = index.loc[index["rescued"] & (index["site"] == int(field.split("-")[1])), "label"]
    channels = "|".join(re.escape(str(c)) for c in spec["channels"])
    return [(re.compile(f"_({channels})_", re.IGNORECASE), mine.tolist())]


#: The rules naming stored OPS values that are known to be wrong although
#: the definition of their column is unchanged. Each is called with
#: ``(reader, plate, well, field)`` and gives ``(column pattern, labels)``
#: pairs: those values may change; every other one has to be reproduced.
AFFECTED_ROWS: List[Any] = [_context_rows, _shift_rows]


def _affected(reader, plate: str, well: str, field: str) -> List[Tuple[Any, np.ndarray]]:
    """The ``(column pattern, labels)`` pairs of one field's values that may change (:data:`AFFECTED_ROWS`)."""
    if reader.kind != "ops":
        return []
    return [(pattern, np.asarray(sorted({int(v) for v in labels}), dtype=np.int64))
            for rule in AFFECTED_ROWS for pattern, labels in rule(reader, plate, well, field)]


def _keyed(table, keys: Sequence[str]):
    """The index of a frame's rows by its key columns."""
    import pandas as pd

    if "label" in keys:
        return pd.Index(table["label"].astype(np.int64))
    return pd.Index(table["file_name"].astype(str) + "|" + table["object_label"].astype(str))


def _compare_rows(stored, measured, schema, ignore: Sequence[str], keys: Sequence[str],
                  tolerance: float, affected: Sequence[Tuple[Any, Any]] = (),
                  replaced: Sequence[str] = ()) -> Dict[str, Any]:
    """The stored rows of one table against the field's new measurement, matched by key.

    :param stored: Arrow table of the stored rows, with their keys.
    :param measured: DataFrame of the new measurement.
    :param schema: the part's Arrow schema: values are compared in the type
        the part stores them in.
    :param ignore: columns whose definition changed: every row may change.
    :param keys: the key columns.
    :param tolerance: see :func:`_reproduces`.
    :param affected: ``(column pattern, labels)`` of the values that may
        change (:func:`_affected`).
    :param replaced: the columns being replaced, whose changed rows are
        counted.
    :returns: ``stored`` and ``measured`` (rows), ``not_measured`` (stored
        rows the measurement lacks), ``not_stored`` (the reverse),
        ``duplicates``, ``compared`` (columns), ``differ``: ``column ->
        {"rows", "max_abs", "max_rel", "type"}`` of the rows that may not
        change; ``changed``: ``family -> rows`` of the replaced columns whose
        value changes in any of its columns; ``allowed``: ``family -> rows``
        that may; ``left``: ``family -> rows`` that change in columns not
        replaced.
    """
    frame = stored.to_pandas()
    old_keys, new_keys = _keyed(frame, keys), _keyed(measured, keys)
    out: Dict[str, Any] = {
        "stored": len(frame), "measured": len(measured),
        "duplicates": int(old_keys.duplicated().sum() + new_keys.duplicated().sum()),
        "not_measured": int((~old_keys.isin(new_keys)).sum()),
        "not_stored": int((~new_keys.isin(old_keys)).sum()), "compared": [], "differ": {},
        "changed": {}, "allowed": {}, "left": {}}
    if out["duplicates"]:
        return out
    here = new_keys.get_indexer(old_keys)
    found = here >= 0
    free = [(pattern, np.isin(old_keys.to_numpy()[found], labels))
            for pattern, labels in affected]
    moved: Dict[str, np.ndarray] = {}
    allowed: Dict[str, np.ndarray] = {}
    left: Dict[str, np.ndarray] = {}
    for name in frame.columns:
        if ((name in ignore and name not in replaced) or name in ("label", "site", "object_key") or name not in measured
                or name not in schema.names or not _numeric(schema.field(name).type)
                or not family_of(name)):
            continue
        kind = schema.field(name).type
        old = _floats(frame[name])[found]
        new = _floats(measured[name])[here[found]]
        with np.errstate(over="ignore", invalid="ignore"):
            cast = (new.astype(kind.to_pandas_dtype()).astype(np.float64)
                    if str(kind) in ("halffloat", "float") else new)
            same = (old == cast) | (np.isnan(old) & np.isnan(cast))
            if not same.all() and str(kind) in ("float", "double"):
                held = old[np.isfinite(old)]
                if (held != np.rint(held)).any():
                    for narrow in ("float16", "float32"):
                        if np.array_equal(held.astype(narrow).astype(np.float64), held):
                            cast = new.astype(narrow).astype(np.float64)
                            same = (old == cast) | (np.isnan(old) & np.isnan(cast))
                            break
            gap = np.abs(cast - old)
            if tolerance > 0:
                same |= gap <= tolerance * np.abs(old)
        family = family_of(name)
        if name in replaced:
            moved[family] = moved.get(family, False) | ~same
        if name in ignore:
            continue
        for pattern, rows in free:
            if pattern.search(name):
                allowed[family] = allowed.get(family, False) | rows
                if name not in replaced:
                    left[family] = left.get(family, False) | (rows & ~same)
                same = same | rows
        out["compared"].append(name)
        if not same.all():
            worst = gap[~same]
            size = np.abs(old[~same])
            with np.errstate(divide="ignore", invalid="ignore"):
                relative = worst / size
            out["differ"][name] = {
                "rows": int((~same).sum()), "type": str(kind),
                "max_abs": float(np.nanmax(worst)) if np.isfinite(worst).any() else None,
                "max_rel": (float(np.max(relative[np.isfinite(relative)]))
                            if np.isfinite(relative).any() else None)}
    for key, found_rows in (("changed", moved), ("allowed", allowed), ("left", left)):
        out[key] = {family: int(rows.sum()) for family, rows in found_rows.items()}
    return out


def _floats(values) -> np.ndarray:
    """A column as float64, missing values as NaN."""
    import pandas as pd

    return pd.to_numeric(values, errors="coerce").astype("Float64").to_numpy(
        dtype=np.float64, na_value=np.nan)


#: The project readers of a worker process, by job file.
_RECOMPUTE_READERS: Dict[str, Any] = {}


def _reader(job_path: str):
    """The project reader of ``job_path``, made once per process."""
    if job_path not in _RECOMPUTE_READERS:
        with open(job_path, encoding="utf-8") as handle:
            job = json.load(handle)
        _RECOMPUTE_READERS[job_path] = (_OpsFields if job["kind"] == "ops"
                                        else _ClassicFields)(job)
    return _RECOMPUTE_READERS[job_path]


def _recompute_field(job_path: str, plate: str, well: str, field: str, needs,
                     target: str, definitions: int, new: bool = False) -> Dict[str, Any]:
    """Measure one field again, check it against the stored rows and stage the new columns.

    Every column of the measurement whose definition is the stored one has to
    equal its stored value, so a field measured from other images, labels, shifts
    or settings than the stored one is found here.

    :param job_path: the run's ``job.json``.
    :param plate: the plate.
    :param well: the well.
    :param field: the field, as :meth:`_OpsFields.fields` names it.
    :param needs: the measuring blocks to run; None for every recorded one.
    :param target: the staged files' path without a suffix; ``<target>.json``
        is written last.
    :param definitions: the feature definitions to measure with. With those
        the well holds, every column is compared; with later ones, all but
        the columns they changed.
    :param new: measure the families the project lacks too.
    :returns: what ``<target>.json`` holds: ``why`` (empty when measured),
        ``seconds``, ``sources``, ``rows`` (per stored table,
        :func:`_compare_rows`) and ``missing`` (columns to replace the
        measurement does not write).
    """
    import time

    from .tabular import _write_parquet

    if os.path.isfile(target + ".json"):
        with open(target + ".json", encoding="utf-8") as handle:
            return json.load(handle)
    reader = _reader(job_path)
    tick = time.perf_counter()
    tables, sources, why = reader.measure(plate, well, field, needs, definitions, new)
    seconds = time.perf_counter() - tick
    record: Dict[str, Any] = {"field": field, "plate": plate, "well": well, "why": why,
                              "seconds": seconds, "sources": sources, "rows": {},
                              "missing": [], "new": []}
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if not why:
        import pandas as pd

        affected = _affected(reader, plate, well, field)
        step = definitions != reader.job["held"][f"{plate}/{well}"]
        gone = set(reader.job["nulled"]) if step else set()

        for name, stored, measured, schema in reader.stored(plate, well, field):
            table = tables.get(measured)
            if table is None:
                table = pd.DataFrame({k: [] for k in reader.keys})
            added = set() if new else set(reader.job["added"])
            mine = [c for c in schema.names if c in reader.job["replaced"] and c not in added]
            record["missing"] += [f"{name}.{c}" for c in mine
                                  if len(table) and c not in gone and c not in table.columns]
            record["rows"][name] = _compare_rows(
                stored, table, schema, [*(reader.job["ignored"] if step else ()),
                                        *reader.job["added"]], reader.keys,
                float(reader.job["tolerance"]), affected,
                [c for c in reader.job["replaced"] if c not in added])
        for name, table in tables.items():
            if len(table) and new:
                record["missing"] += [
                    f"{name}.{c}" for c, entry in reader.job["added"].items()
                    if name in ("cells", entry["table"]) and c not in table.columns]
            if reader.kind == "classic" and name not in record["rows"] and len(table):
                record["rows"][name] = {
                    "stored": 0, "measured": len(table), "duplicates": 0, "not_measured": 0,
                    "not_stored": len(table), "compared": [], "differ": {},
                    "changed": {}, "allowed": {}, "left": {}}
            columns = [c for c in table.columns if c in reader.job["replaced"]]
            record["new"] += [c for c in table.columns if c not in reader.job["replaced"]
                              and family_of(c) in reader.job["families"]]
            frame = pd.DataFrame({k: table[k] for k in reader.keys if k in table})
            for column in columns:
                frame[column] = _floats(table[column])
            _write_parquet(frame, f"{target}.{name}.parquet", canonicalise=False,
                           compression="zstd")
    temporary = f"{target}.tmp-{os.getpid()}.json"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, default=str)
    os.replace(temporary, target + ".json")
    return record


def _field_problems(record: Mapping[str, Any]) -> List[str]:
    """Why a measured field cannot replace the stored one; empty when it can."""
    where = f"{record['plate']}/{record['well']} {record['field']}"
    if record["why"]:
        return [f"{where}: not measured: {record['why']}"]
    out = []
    if record["missing"]:
        out.append(f"{where}: the measurement writes no {', '.join(record['missing'][:5])}")
    whole = {"cells", "rescued"} & set(record["rows"])
    for name, rows in record["rows"].items():
        if rows["duplicates"]:
            out.append(f"{where}: {rows['duplicates']} object key(s) of {name} are not unique")
        if rows["not_measured"]:
            out.append(f"{where}: {rows['not_measured']} stored row(s) of {name} are not in "
                       "the new measurement")
        if rows["not_stored"] and (name in whole or (
                not whole and record["field"].endswith(".npy"))):
            if not (name == "cells" and record["field"].startswith("rescue-")
                    and "rescued" in whole) and not (
                        name == "rescued" and record["field"].startswith("site-")):
                out.append(f"{where}: {rows['not_stored']} measured row(s) are not among the "
                           f"stored rows of {name}")
        for column, gap in list(rows["differ"].items())[:3]:
            out.append(f"{where}: {column} of {name} is not reproduced in {gap['rows']} row(s) "
                       f"(largest difference {gap['max_abs']}, relative {gap['max_rel']}); "
                       f"{len(rows['differ'])} of {len(rows['compared'])} compared columns differ")
    return out


def _write_json(path: str, record: Any) -> None:
    """Write a JSON file atomically and synced."""
    temporary = f"{path}.tmp-{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    """A JSON file, or None when it is not there."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class _recompute_lock:
    """Hold a project's recompute for this process; a second one refuses."""

    def __init__(self, work: str):
        """:param work: the recompute folder of the project."""
        self.path = os.path.join(work, ".lock")

    def __enter__(self):
        """Take the lock."""
        from .store import StoreError

        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.handle = open(self.path, "a", encoding="utf-8")
        try:
            import fcntl
        except ImportError:
            return self
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            raise StoreError(f"another recompute of this project is running "
                             f"({self.path})") from error
        return self

    def __exit__(self, *_error):
        """Release it."""
        self.handle.close()


def _recompute_folder(project: str, work: Optional[str]) -> str:
    """The recompute folder of a store: ``work``, or ``<store>.recompute`` beside it."""
    return os.path.abspath(work or project.rstrip(os.sep) + ".recompute")


def _open_run(folder: str) -> Optional[Dict[str, Any]]:
    """The job of the unfinished recompute of ``folder``, or None."""
    current = _read_json(os.path.join(folder, "current.json"))
    return (_read_json(os.path.join(folder, current["run_id"], "job.json"))
            if current else None)


#: What :func:`recompute_families` may do with the columns the current
#: definitions no longer write.
_REMOVED_CHOICES = ("keep", "null")


def _recompute_job(project: str, families: Sequence[str], folder: str,
                   tolerance: float, removed: Optional[str] = None,
                   drop: Sequence[str] = (), reason: str = "") -> Dict[str, Any]:
    """What a recompute replaces and measures with, read from the store.

    :raises spacr.store.StoreError: when the project does not hold a family, or the store
        does not record the settings its cells were measured with.
    """
    import pyarrow.parquet as pq

    from .store import StoreError, _code_sha

    parts = _Parts(project)
    if not parts.parts:
        raise StoreError(f"{project} holds no object table (cell, nucleus, ...)")
    held = _family_columns(parts)
    dropped = _columns_named(parts, drop, reason) if drop else {}
    out_of = {c for names in dropped.values() for c in names}
    fresh = [n for n in families if not any(n in c for c in held.values())]
    numbers, current = _held_definitions(parts), _current_definitions()
    lowest = min(numbers.values(), default=1)
    families = [n for n in families if n in fresh or any(
        c not in out_of for t in held for c in held[t].get(n, ()))]
    if not families:
        raise StoreError("every column of the named families is taken out, so nothing is left to "
                         "measure; use remove_columns (spacr store remove-columns)")
    columns = {t: [c for n in families for c in held[t].get(n, ()) if c not in out_of]
               for t in held}
    step = any(_touched_since(c, lowest, "CHANGES") for names in columns.values() for c in names)
    step = step or any(_FAMILY_SINCE.get(n, 1) > lowest for n in fresh)
    nulled: Dict[str, List[str]] = {}
    if step:
        moved = _changed_families(parts, out_of)
        if any(n not in families for n in moved):
            raise StoreError(
                f"the definitions of {', '.join(moved)} changed together "
                f"(from {lowest} to {current}) and a row holds one number for all of them; name "
                f"all of them, or the group {CHANGED_GROUP}")
        nulled = {t: [c for names in held[t].values() for c in names
                      if _touched_since(c, lowest, "REMOVED") and c not in out_of] for t in held}
        if (lowest < _FAMILY_SINCE.get("inside_ring", 0) <= current
                and "inside_ring" not in families and "cytoplasm" in held
                and not held["cytoplasm"].get("inside_ring")
                and held.get("cell", {}).get("outside_ring")):
            families, fresh = [*families, "inside_ring"], [*fresh, "inside_ring"]
        if any(nulled.values()) and removed not in _REMOVED_CHOICES:
            names = sorted({c for names in nulled.values() for c in names})
            raise StoreError(
                f"definitions {current} do not write {len(names)} column(s) this project holds "
                f"({', '.join(names[:4])}, ...); say what happens to them: removed_columns "
                "'keep' leaves their stored values, 'null' empties them")
        gone = {c for names in nulled.values() for c in names}
        if removed == "keep":
            columns = {t: [n for n in c if n not in gone] for t, c in columns.items()}
            nulled = {}
        else:
            columns = {t: c + [n for n in nulled[t] if n not in c] for t, c in columns.items()}
    kept = sorted(gone) if step and removed == "keep" else []
    named = {p["table_name"] for p in parts.parts if step and _DEFINITIONS in p["schema"].names}
    columns = {t: c for t, c in columns.items() if c or t in named or t in dropped}
    runs = _run_settings(project)
    well_run: Dict[str, str] = {}
    settings: Dict[str, Any] = {}
    for part in parts.parts:
        name, run = f"{part['plate']}/{part['well']}", str(part.get("run_id"))
        mine = _measuring_settings(runs.get(run) or {})
        if not mine:
            continue
        if name in well_run:
            other = _measuring_settings(runs[well_run[name]])
            differ = sorted(k for k in set(mine) | set(other) if mine.get(k) != other.get(k))
            if differ:
                raise StoreError(
                    f"the object tables of {name} were written by runs with different "
                    f"measuring settings: {', '.join(differ[:10])}")
            continue
        well_run[name] = run
        settings[run] = runs[run]
    without = [f"{p}/{w}" for p, w in parts.wells() if f"{p}/{w}" not in well_run]
    if without:
        raise StoreError(f"the store records no run settings for {', '.join(without[:10])}; "
                         "without them its cells cannot be measured as they were")
    kind = ("ops" if any(k.startswith("ops_ph_") for s in settings.values() for k in s)
            else "classic")
    if kind == "ops":
        settings = {r: _acquisitions_in_order(_under_todays_ops_names(s))
                    for r, s in settings.items()}
    settings = {r: {k: v for k, v in s.items() if k != _DEFINITION_SETTINGS[kind]}
                for r, s in settings.items()}
    replaced = {c for names in columns.values() for c in names}
    run_folder = os.path.dirname(project)
    job: Dict[str, Any] = {
        "kind": kind, "project": project, "run_folder": run_folder, "work": folder,
        "families": list(families), "columns": columns,
        "held": numbers, "step": step,
        "definitions": current if step or lowest == current else 0,
        "nulled": sorted({c for names in nulled.values() for c in names}), "kept": kept,
        "added": {}, "blocks": [], "dropped": dropped, "reason": str(reason or "").strip(),
        "code_sha": _code_sha(), "tolerance": float(tolerance), "settings": settings,
        "well_run": well_run, "sealed": sorted(parts.sealed & set(_and_keys(columns))),
        "wells": [list(w) for w in parts.wells()]}
    if kind == "ops":
        from .ops_field_store import plate_store_path
        from .ports import run_db_path

        job["db"] = run_db_path(run_folder)
        job["plate_store"] = plate_store_path(run_folder)
        job["secondary"] = {}
        for plate in sorted({w[0] for w in job["wells"]}):
            wells = [w for p, w in job["wells"] if p == plate]
            for well, shifts in _stored_secondary_shifts(run_folder, plate, wells).items():
                job["secondary"][f"{plate}/{well}"] = {
                    str(site): (list(s) if s is not None else None)
                    for site, s in sorted(shifts.items())}
        reader = _OpsFields(job)
        for plate, well in job["wells"]:
            for _name, path in reader.copies(plate, well):
                replaced |= {f.name for f in pq.read_schema(path) if _numeric(f.type)
                             and family_of(f.name) in families}
    changed = {c for t in held for names in held[t].values() for c in names
               if step and _touched_since(c, lowest, "CHANGES")}
    job["changed"] = [n for n in families if n in {family_of(c) for c in changed}]
    job["changed_elsewhere"] = [] if step else _changed_families(parts)
    job["replaced"] = sorted(replaced - set(job["nulled"]) - set(kept) - out_of)
    job["ignored"] = sorted(changed | set(job["nulled"]) | set(kept))
    job["stamp"] = {r: {_DEFINITION_SETTINGS[kind]: job["definitions"]} if step else {}
                    for r in settings}
    if fresh:
        job["blocks"] = sorted({FEATURE_FAMILIES[n]["needs"][0] for n in fresh
                                if FEATURE_FAMILIES[n]["needs"]})
        for run, mine in settings.items():
            job["stamp"][run].update({k: v for k, v in _with_blocks(
                kind, mine, job["blocks"]).items() if mine.get(k) != v})
        job["added"] = _new_columns(job, reader if kind == "ops" else _ClassicFields(job), fresh)
        for column, entry in job["added"].items():
            job["columns"].setdefault(entry["table"], []).append(column)
        job["replaced"] = sorted({*job["replaced"], *job["added"]})
        job["sealed"] = sorted(parts.sealed & set(_and_keys(job["columns"])))
    job["unstamp"] = {r: {k: runs[r].get(k) for k in keys} for r, keys in job["stamp"].items()}
    job["mitotic"] = _calls_mitotic_from(job, reader) if kind == "ops" else []
    if kind == "ops" and out_of:
        _refuse_mitotic_inputs(dict(job, replaced=sorted(out_of), nulled=[]), reader)
    job["needs"] = sorted({b for n in families for b in FEATURE_FAMILIES[n]["needs"]})
    return job


def _calls_mitotic_from(job: Mapping[str, Any], reader) -> List[str]:
    """The replaced columns the mitotic call of a run reads, by its recorded rule or classifier."""
    import pyarrow.parquet as pq

    from . import ops_engine

    touched = set(job["replaced"]) | set(job["nulled"])
    found = set()
    for plate, well in job["wells"]:
        for _name, path in reader.copies(plate, well)[:1]:
            try:
                found |= touched & set(ops_engine._ph_mitotic_inputs(
                    pq.read_schema(path).names, reader.settings(plate, well))[1])
            except (OSError, ValueError, KeyError):
                found |= touched
    return sorted(found)


def _refuse_mitotic_inputs(job: Mapping[str, Any], reader) -> None:
    """Refuse to take out a column the mitotic call reads.

    :raises spacr.store.StoreError: naming the columns.
    """
    from .store import StoreError

    needed = _calls_mitotic_from(job, reader)
    if needed:
        raise StoreError(f"the mitotic call of this project reads {', '.join(needed)}; "
                         "it cannot be taken out")


def _measuring_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The settings of a run that decide what a field's measurement gives; empty for a run that measured nothing.

    OPS: the ``ops_ph_*`` keys but those of workers, staging, the pipeline and
    the merged export, the flat field and the tile folder. Measure: every
    key but the worker count and the folder.
    """
    ops = {k: v for k, v in settings.items() if k.startswith(("ops_ph_", "ops_flatfield"))
           or k == "phenotype_source"}
    if any(k.startswith("ops_ph_") for k in ops):
        return {k: v for k, v in ops.items() if not re.search(
            r"_(workers|tile_batch|pipeline|merged_export|segment_overlap|stage_\w+|gpu_check)$", k)}
    if "channels" not in settings:
        return {}
    return {k: v for k, v in settings.items() if k not in ("n_jobs", "src")}


def _run_settings(project: str) -> Dict[str, Dict[str, Any]]:
    """``run id -> settings`` of the runs a store's catalog records."""
    from .store import CATALOG, _connect

    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        rows = conn.execute("SELECT run_id, settings FROM spacr_runs").fetchall()
    finally:
        conn.close()
    return {str(r): json.loads(s) if s else {} for r, s in rows}


def _settings_digest(project: str) -> str:
    """A sha256 over the measuring settings a store's catalog records for each of its wells."""
    import hashlib

    skip = set(_DEFINITION_SETTINGS.values())
    runs = _run_settings(project)
    held: Dict[str, set] = {}
    for part in _Parts(project).parts:
        mine = _measuring_settings(runs.get(str(part.get("run_id"))) or {})
        if mine:
            held.setdefault(f"{part['plate']}/{part['well']}", set()).add(json.dumps(
                {k: v for k, v in mine.items() if k not in skip}, sort_keys=True, default=str))
    return hashlib.sha256(json.dumps(
        {well: sorted(texts) for well, texts in held.items()},
        sort_keys=True).encode()).hexdigest()


def _job_digest(job: Mapping[str, Any]) -> str:
    """What two calls have to share to be one recompute: columns, definitions, code, settings and tolerance."""
    import hashlib

    keep = {k: job.get(k) for k in ("families", "columns", "definitions", "kept", "added", "dropped",
                                    "reason", "code_sha", "tolerance", "settings", "well_run")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()


def _disk_needed(job: Mapping[str, Any]) -> Dict[str, int]:
    """The bytes a recompute writes before it frees any, estimated from the catalog.

    :returns: ``unsealed`` (the tables put back as parts), ``staged`` (the new
        columns), ``old_values`` (the replaced columns kept), ``rewrite``
        (the largest well, written beside its old files), ``total``.
    """
    reader = _OpsFields(job) if job["kind"] == "ops" else None
    parts = _Parts(job["project"])
    mine = [p for p in parts.parts if p["table_name"] in job["columns"]]
    rows = sum(int(p["rows"]) * len(job["columns"][p["table_name"]]) for p in mine)
    wells: Dict[tuple, int] = {}
    copies = 0
    for part in mine:
        key = (str(part["plate"]), str(part["well"]))
        wells[key] = wells.get(key, 0) + int(part["bytes"])
    if reader is not None:
        import pyarrow.parquet as pq

        for plate, well in job["wells"]:
            files = [p for _n, p in reader.copies(plate, well)]
            copies += sum(pq.ParquetFile(p).metadata.num_rows for p in files)
            files += list(reader.field_copies(well).values())
            files += list(reader.field_copies(well, "phenotype_rescue").values())
            wells[(plate, well)] = wells.get((plate, well), 0) + sum(map(os.path.getsize, files))
    copies *= len(job["replaced"])
    out = {"unsealed": sum(int(p["bytes"]) for p in mine if p["sealed"]),
           "staged": 8 * max(rows, copies) + 8 * (rows + copies) // max(1, len(wells)),
           "old_values": 8 * (rows + copies) + 24 * sum(
               int(p["rows"]) * len(job["dropped"].get(p["table_name"], ())) for p in mine),
           "rewrite": 2 * max(wells.values(), default=0)}
    out["total"] = sum(out.values())
    return out


def _disk_refusal(job: Mapping[str, Any], need: Mapping[str, int]) -> str:
    """Why the disk cannot hold a recompute; empty when it can."""
    spots = {os.stat(p).st_dev: p for p in (job["project"], _existing(job["work"]))}
    share = {os.stat(job["project"]).st_dev: need["unsealed"] + need["rewrite"]}
    device = os.stat(_existing(job["work"])).st_dev
    share[device] = share.get(device, 0) + need["staged"] + need["old_values"]
    for device, wanted in share.items():
        free = shutil.disk_usage(spots[device]).free
        if free < wanted:
            return (f"{wanted / 1e9:.2f} GB are needed on the disk of {spots[device]} and "
                    f"{free / 1e9:.2f} GB are free")
    return ""


def _existing(path: str) -> str:
    """``path``, or its nearest parent that exists."""
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path


def _sample(fields: Sequence[tuple], count: int) -> List[tuple]:
    """``count`` fields spread over the plate, a field of rescued cells among them when there is one."""
    rescued = [f for f in fields if f[2].startswith("rescue-")]
    plain = [f for f in fields if not f[2].startswith("rescue-")]
    count = max(1, int(count))
    picked = [plain[i] for i in sorted({int(round(x)) for x in np.linspace(
        0, len(plain) - 1, min(count, len(plain)))})] if plain else []
    return picked + rescued[len(rescued) // 2:][:1]


def _recompute_workers(job: Mapping[str, Any], fields: int, workers: Optional[int]) -> int:
    """How many fields are measured at once: ``workers``, else the recorded worker setting of the module.

    OPS: ``ops_ph_measure_workers`` or ``n_workers``. Measure: ``n_jobs``.
    A Measure project with ``ram_guard`` on is lowered to what fits in RAM,
    as Measure does.
    """
    settings = dict(next(iter(job["settings"].values())))
    if job["kind"] == "ops":
        from .ops_engine import _ph_measure_workers

        if workers:
            settings["ops_ph_measure_workers"] = int(workers)
        return _ph_measure_workers(settings, fields, bool(settings.get("ops_ph_measure_gpu")))
    from .measure import _clamp_workers_to_ram, _ram_guard_plan, resolve_n_jobs

    count = max(1, min(int(workers or resolve_n_jobs(settings.get("n_jobs"))), fields or 1))
    return _clamp_workers_to_ram(settings, count, _ram_guard_plan(
        _ClassicFields(job).source(), count))


def _measure_fields(job_path: str, tasks: Sequence[tuple], workers: int, say) -> List[Dict[str, Any]]:
    """Run :func:`_recompute_field` over its arguments after the job file, ``workers`` at once."""
    if workers <= 1 or len(tasks) <= 1:
        return [_recompute_field(job_path, *task) for task in tasks]
    import multiprocessing
    from concurrent.futures import as_completed

    from .measure import _initialize_measure_worker, _single_threaded_children
    from .resource_log import _parallel_process_executor

    done = []
    with _single_threaded_children(), _parallel_process_executor(
            workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize_measure_worker) as pool:
        futures = [pool.submit(_recompute_field, job_path, *task) for task in tasks]
        try:
            for number, future in enumerate(as_completed(futures), 1):
                done.append(future.result())
                if number % 50 == 0 or number == len(futures):
                    say(f"{number} of {len(futures)} fields measured")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return done


def recompute_families(project, families: Sequence[str], *, wells: Sequence[str] = (),
                       dry_run: bool = False, workers: Optional[int] = None,
                       sample: int = 3, tolerance: float = 0.0, work: Optional[str] = None,
                       removed_columns: Optional[str] = None, remove: Sequence[str] = (),
                       reason: str = "", say=print) -> Dict[str, Any]:
    """Measure named feature families of a finished project again and replace only their columns (item 1255).

    The fields are measured from the project's own images and labels
    with the settings, flat field and registration shifts the project
    records, by the code the project was measured with: the OPS
    ``ph_measure`` field worker, or Measure's. Four steps:

    1. the recorded inputs are looked for; a missing or changed one refuses,
       naming it, and so does a disk without room (:func:`_disk_needed`);
    2. a sample of fields is measured with the definitions they are stored
       with, and every column, those to be replaced included, has to equal its
       stored value, a channel intensity of every channel among them; measured
       with only the blocks the families need, they have to give the same;
    3. every field is measured and its new columns are staged in the work
       folder, each field checked the same way against its stored rows,
       matched by object key;
    4. well by well, the staged columns replace the stored ones in one
       catalog transaction, with the record of what they were made from. A
       well with a row missing on either side, or a value not reproduced, is
       left as it was. The old values are kept in the work folder.

    Definitions that changed together (:mod:`spacr.measurement_schema`) are
    replaced together: naming one of their families without the others
    refuses. The rows then name the new number in ``feature_definitions``.
    What happens to the columns the new definitions no longer write is
    ``removed_columns``; a project that holds such columns is refused
    without it, unless ``remove`` names them.

    A family the project was measured without is added: its first measuring
    block (``needs`` of :data:`FEATURE_FAMILIES`) is switched on beside the
    recorded ones, with the default of every setting the project does not
    record, and its columns are put into the tables of each well as the well
    is replaced. The recorded settings name the block afterwards. The change
    to definitions 2 adds the ring of the cytoplasm inside the cell border.

    A stopped call goes on where it stopped when made again. Until every
    well is replaced the store records the recompute as not complete, and
    opening the store logs it.

    :param project: the project folder or its store.
    :param families: family or group names (:func:`feature_families`);
        ``'changed'`` is every family whose definition changed since the
        project was measured.
    :param wells: only these wells (as stored, ``A1`` or ``r1c1``); every
        well when empty. The recompute is complete when every well is done.
    :param dry_run: stop after step 2; the store is only read.
    :param workers: fields measured at once; the recorded worker setting of
        the project's module when None (:func:`_recompute_workers`).
    :param sample: how many fields step 2 measures.
    :param tolerance: the relative difference allowed in the columns whose
        definition is unchanged; 0 asks for equality in the stored type.
    :param work: the work folder; ``<store>.recompute`` when None.
    :param removed_columns: ``'keep'`` leaves the columns the new definitions
        no longer write as they are stored, with the values of the earlier
        definitions; ``'null'`` empties them.
    :param remove: columns, or patterns, taken out of every table in the same
        replacement, as :func:`remove_columns` does; they are not measured.
    :param reason: why they are taken out; required with ``remove``.
    :param say: called with each progress line.
    :returns: ``run_id``, ``state`` (``'dry run'``, ``'complete'`` or
        ``'incomplete'``), ``columns``, ``added``, ``removed`` (``table ->
        names`` taken out), ``disk``, ``check`` (step 2),
        ``wells`` (``replaced``, ``refused`` with reasons and ``to_do``),
        ``changed_rows`` (``well -> {table: {family: rows}}``, the stored rows
        whose value changed),
        ``estimate`` (``fields``, ``workers``, ``hours``), ``outdated``
        (:func:`recompute_status`), ``notes`` and ``work``.
    :raises spacr.store.StoreError: when an input is missing or changed, a family is not
        in the project, the disk is too small or the sample is not reproduced;
        nothing in the store is changed.
    """
    from .store import StoreError, _code_sha, _in_wells

    project = _project_store(project)
    families = [part.strip() for name in ([families] if isinstance(families, str) else families)
                for part in str(name).split(",") if part.strip()]
    remove = [remove] if isinstance(remove, str) else [str(c) for c in remove]
    request = {"families": sorted(set(families)), "removed_columns": removed_columns,
               "remove": sorted(set(remove)), "reason": str(reason or "").strip(),
               "tolerance": float(tolerance), "code_sha": _code_sha(),
               "settings": _settings_digest(project)}
    folder = _recompute_folder(project, work)
    with _recompute_lock(folder):
        earlier = _open_run(folder)
        if earlier is not None and earlier.get("removal"):
            raise StoreError(f"the column removal {earlier['run_id']} is not complete; finish it, "
                             "or put its columns back, first")
        same_call = earlier is not None and earlier.get("request") == request
        if same_call:
            job, digest = earlier, earlier["digest"]
        else:
            if CHANGED_GROUP in families:
                families = [n for n in families if n != CHANGED_GROUP] + _changed_families(
                    _Parts(project))
                if not families:
                    raise StoreError("no feature definition changed since this project was "
                                     "measured")
            job = _recompute_job(project, _families_named(families), folder, tolerance,
                                 removed_columns, remove, reason)
            digest = _job_digest(job)
        names = job["families"]
        if earlier is not None and earlier["started"]:
            _finish_files(earlier)
        if (earlier is not None and earlier["digest"] != digest
                and any(_well_state(earlier, *w) == "replaced" for w in earlier["wells"])):
            raise StoreError(
                f"the recompute of {', '.join(earlier['families'])} started "
                f"{earlier['started_at']} is not complete, and this call differs from it in "
                "its families, definitions, code, settings or tolerance; finish it with the "
                "same call and code, or put the old values back (restore_families)")
        if earlier is not None and earlier["digest"] == digest:
            job = earlier
        else:
            job.update(run_id=_new_run_id(), digest=digest, request=request, started=False,
                       started_at=_utc_now())
        home = os.path.join(folder, job["run_id"])
        job["home"] = home
        job_path = os.path.join(home, "job.json")
        report: Dict[str, Any] = {
            "run_id": job["run_id"], "state": "dry run", "project": project, "work": home,
            "kind": job["kind"], "families": names, "columns": job["columns"],
            "added": sorted(job["added"]), "removed": job["dropped"],
            "changed": job["changed"], "changed_elsewhere": job["changed_elsewhere"],
            "notes": []}
        if job["nulled"]:
            report["notes"].append("columns the current definitions do not write are set to "
                                   "null: " + ", ".join(job["nulled"][:20]))
        if job["kept"]:
            report["notes"].append(
                "columns the current definitions do not write keep the values of the earlier "
                "ones: " + ", ".join(job["kept"][:20]))
        same = [n for n in names if n not in job["changed"]
                and n not in {family_of(c) for c in job["added"]}]
        if same:
            report["notes"].append(
                f"the definition of {', '.join(same)} is the one stored, so its new values "
                "have to equal the stored ones, except in rows known to be wrong "
                "(changed_rows)")
        _RECOMPUTE_READERS.pop(job_path, None)
        reader = (_OpsFields if job["kind"] == "ops" else _ClassicFields)(job)
        chosen = [(p, w) for p, w in job["wells"] if _in_wells(w, wells)]
        if not chosen:
            raise StoreError(f"the store holds none of the wells {', '.join(map(str, wells))}")
        states = {tuple(w): _well_state(job, *w) for w in job["wells"]}
        todo = [w for w in chosen if states[w] != "replaced"]
        problems = [why for p, w in todo for why in reader.check(p, w, job["replaced"])]
        report["notes"] += reader.notes
        if problems:
            raise StoreError("nothing was replaced; " + "; ".join(problems[:20]) + (
                f"; and {len(problems) - 20} more" if len(problems) > 20 else ""))
        report["disk"] = _disk_needed(job)
        say(f"disk: up to {report['disk']['total'] / 1e9:.2f} GB in {home} and {project}")
        refusal = _disk_refusal(job, report["disk"])
        if refusal:
            raise StoreError(f"nothing was replaced; {refusal}")
        os.makedirs(home, exist_ok=True)
        _write_json(job_path, job)
        _write_json(os.path.join(folder, "current.json"), {"run_id": job["run_id"]})
        fields = [(p, w, f) for p, w in todo for f in reader.fields(p, w)]
        count = _recompute_workers(job, len(fields), workers)
        if fields:
            report["check"] = _sample_check(job, job_path, _sample(fields, sample), count, say)
            seconds = report["check"]["seconds_per_field"]
            report["estimate"] = {
                "fields": len(fields), "workers": count, "seconds_per_field": seconds,
                "hours": round(seconds * len(fields) / count / 3600.0, 3)}
            say(f"{len(fields)} fields at {seconds:.1f} s each on {count} worker(s): about "
                f"{report['estimate']['hours']} h")
            if not report["check"]["ok"]:
                raise StoreError("nothing was replaced; the stored values are not reproduced: "
                                 + "; ".join(report["check"]["problems"][:10]))
        report["wells"] = {"replaced": [], "refused": {}, "to_do": []}
        report["changed_rows"] = {}
        if dry_run:
            report["wells"]["to_do"] = [f"{p}/{w}" for p, w in todo]
            if not job["started"]:
                os.remove(os.path.join(folder, "current.json"))
                shutil.rmtree(home, ignore_errors=True)
            return report
        needs = job["needs"]
        records = _measure_fields(job_path, [
            (p, w, f, needs, _staged(home, p, w, f), _target(job, p, w), True)
            for p, w, f in fields], count, say)
        if not job["started"]:
            job["started"] = True
            _write_json(job_path, job)
        for plate, well in todo:
            mine = [r for r in records if (r["plate"], r["well"]) == (plate, well)]
            why = [text for r in mine for text in _field_problems(r)]
            if not why:
                why = _replace_well(job, reader, plate, well, mine)
            unproven = sorted({(r.get("sources") or {}).get("registration_unproven")
                               for r in mine
                               if (r.get("sources") or {}).get("registration_unproven")})
            if unproven:
                # Item 1329: nothing proves what these fields were read with,
                # which is said rather than refused.
                report.setdefault("registration_unproven", {})[f"{plate}/{well}"] = unproven
                say(f"{plate}/{well}: {len(unproven)} field(s) whose registration nothing "
                    f"records: {unproven[0]}")
            if why:
                report["wells"]["refused"][f"{plate}/{well}"] = why
                say(f"{plate}/{well}: left as it was: {why[0]}")
                for record in mine:
                    if _field_problems(record):
                        os.remove(_staged(home, plate, well, record["field"]) + ".json")
            else:
                counts = _changed_rows(mine)
                report["changed_rows"][f"{plate}/{well}"] = counts
                say(f"{plate}/{well}: replaced; rows with a changed value: " + ("; ".join(
                    f"{table} " + ", ".join(f"{f} {n}" for f, n in families.items())
                    for table, families in counts.items()) or "none"))
        added = sorted({c for r in records for c in r["new"]})
        if added:
            report["notes"].append("measured columns the store does not hold were not added: "
                                   + ", ".join(added[:20]))
        wrong: Dict[str, int] = {}
        for rows in (rows for r in records for t, rows in r["rows"].items()
                     if t in job["columns"]):
            for family, count in rows["left"].items():
                wrong[family] = wrong.get(family, 0) + count
        if any(wrong.values()):
            report["notes"].append("rows known to be wrong in families this call does not "
                                   "replace: " + ", ".join(
                                       f"{f} {n}" for f, n in wrong.items() if n))
        report["state"] = _close_run(job, folder)
        status = recompute_status(project)
        report["wells"]["replaced"] = [f"{p}/{w}" for p, w in job["wells"]
                                       if _well_state(job, p, w) == "replaced"]
        report["wells"]["to_do"] = [
            f"{p}/{w}" for p, w in job["wells"]
            if _well_state(job, p, w) != "replaced"
            and f"{p}/{w}" not in report["wells"]["refused"]]
        report["outdated"] = status["outdated"]
        _write_json(os.path.join(home, "report.json"), report)
        return report


def _changed_rows(records) -> Dict[str, Dict[str, int]]:
    """``table -> {family: rows}`` of a well's stored rows whose value changes, store tables and run tables."""
    out: Dict[str, Dict[str, int]] = {}
    for record in records:
        for table, rows in record["rows"].items():
            for family, count in rows.get("changed", {}).items():
                if count:
                    mine = out.setdefault(table, {})
                    mine[family] = mine.get(family, 0) + count
    return out


def _new_run_id() -> str:
    """A run id that sorts by time."""
    import uuid

    return f"recompute-{_utc_now().replace(':', '').replace('-', '')[:15]}-{uuid.uuid4().hex[:8]}"


def _utc_now() -> str:
    """The time the catalog stamps its rows with."""
    from .store import _now

    return _now()


def _target(job: Mapping[str, Any], plate: str, well: str) -> int:
    """The definitions a well is measured with: the current ones in a change of definitions, else its own."""
    return job["definitions"] if job["step"] else job["held"][f"{plate}/{well}"]


def _staged(home: str, plate: str, well: str, field: str) -> str:
    """The staged files of one field, without a suffix."""
    return os.path.join(home, "fields", str(plate), str(well), os.path.splitext(field)[0])


def _sample_check(job, job_path: str, picked: Sequence[tuple], workers: int, say) -> Dict[str, Any]:
    """Measure the sample fields twice and compare them with the store and with each other.

    :returns: ``ok``, ``fields``, ``problems``, ``compared`` (values equal to
        the stored ones, per column), ``channels`` (``channel -> its compared
        intensity columns``) and ``seconds_per_field`` of the measurement the
        run will use.
    """
    import pandas as pd

    folder = os.path.join(job["home"], "check")
    shutil.rmtree(folder, ignore_errors=True)
    say(f"checking {len(picked)} field(s): {', '.join('/'.join(f) for f in picked)}")
    kinds = [("stored", None, False), ("needed", job["needs"], True)]
    if job["step"] or job["added"]:
        kinds.append(("all", None, True))
    tasks = [(p, w, f, needs, os.path.join(folder, kind, p, w, os.path.splitext(f)[0]),
              _target(job, p, w) if new else job["held"][f"{p}/{w}"], new)
             for p, w, f in picked for kind, needs, new in kinds]
    records = _measure_fields(job_path, tasks, workers, lambda _text: None)
    problems = [text for r in records for text in _field_problems(r)]
    compared: Dict[str, int] = {}
    for record in records:
        for rows in record["rows"].values():
            for column in rows["compared"]:
                if column not in rows["differ"]:
                    compared[column] = compared.get(column, 0) + rows["stored"]
    for plate, well, field in picked:
        stem = os.path.splitext(field)[0]
        first = os.path.join(folder, "all" if len(kinds) == 3 else "stored", plate, well)
        for name in sorted(os.listdir(first)) if os.path.isdir(first) else ():
            if not (name.startswith(stem + ".") and name.endswith(".parquet")):
                continue
            other = os.path.join(folder, "needed", plate, well, name)
            left = pd.read_parquet(os.path.join(first, name))
            right = (pd.read_parquet(other) if os.path.isfile(other) else pd.DataFrame())
            if not left.equals(right):
                problems.append(f"{plate}/{well} {field}: the families measured alone differ "
                                "from the families measured with every recorded block")
    channels = _channel_controls(job, compared)
    problems += [f"no stored intensity column of channel {c} was compared, so its image and "
                 "registration are not shown to be the measured ones"
                 for c, names in channels.items() if not names]
    alone = [_read_json(task[4] + ".json") for task in tasks if task[3] is not None]
    seconds = [r["seconds"] for r in alone if not r["why"]]
    return {"ok": not problems, "fields": ["/".join(f) for f in picked], "problems": problems,
            "compared": compared, "channels": channels,
            "seconds_per_field": float(np.mean(seconds or [0.0]))}


def _channel_controls(job, compared: Mapping[str, int]) -> Dict[str, List[str]]:
    """``channel -> compared intensity columns`` of the channels the replaced columns read."""
    settings = next(iter(job["settings"].values()))
    if job["kind"] == "ops":
        from .ops_engine import _ph_channels

        names = [str(c).lower() for c in _ph_channels(settings)]
    else:
        from .measure import _measurement_channel_names

        names = _measurement_channel_names(settings) or [
            f"channel_{i}" for i in range(len(settings.get("channels") or ()))]
    out = {}
    for name in names:
        token = re.compile(rf"_{re.escape(str(name))}_")
        if any(token.search(c) for c in job["replaced"]):
            out[str(name)] = sorted(
                c for c, rows in compared.items() if rows and token.search(c)
                and str(family_of(c)).startswith("intensity"))
    return out


def _well_state(job: Mapping[str, Any], plate: str, well: str) -> str:
    """``'replaced'`` when the catalog holds the well's new values of this run, else ``'stored'``."""
    from .store import CATALOG, _connect

    conn = _connect(os.path.join(job["project"], CATALOG), read_only=True)
    table = "spacr_removed_columns" if job.get("removal") else "spacr_recomputed"
    try:
        found = conn.execute(f"SELECT count(*) FROM {table} WHERE run_id = ? AND "
                             "plate = ? AND well = ? AND state = 'current'",
                             [job["run_id"], plate, well]).fetchone()[0]
    except Exception:
        return "stored"
    finally:
        conn.close()
    return "replaced" if found else "stored"


class _NewValues:
    """The staged new columns of one well, field by field."""

    def __init__(self, job, reader, plate: str, well: str):
        """:param reader: the project reader."""
        self.job, self.reader = job, reader
        self.plate, self.well = plate, well
        self.home = os.path.join(job["home"], "fields", plate, well)
        self.held: Tuple[Any, Any] = (None, None)

    def field(self, site: int):
        """The rows of an OPS field, its rescued cells included, indexed by label."""
        import pandas as pd

        if self.held[0] != site:
            frames = [pd.read_parquet(p) for p in (
                os.path.join(self.home, f"{kind}-{site}.cells.parquet")
                for kind in ("site", "rescue")) if os.path.isfile(p)]
            frame = (pd.concat(frames, ignore_index=True) if frames
                     else pd.DataFrame({"site": [], "label": []}))
            self.held = (site, frame.set_index(frame["label"].astype(np.int64)))
        return self.held[1]

    def table(self, name: str):
        """The rows of a Measure table of the well, indexed by field and object."""
        import pandas as pd

        frames = [pd.read_parquet(os.path.join(self.home, n))
                  for n in sorted(os.listdir(self.home)) if n.endswith(f".{name}.parquet")]
        frame = pd.concat(frames, ignore_index=True)
        return frame.set_index(_keyed(frame, self.reader.keys))


def _aligned(path: str, columns: Sequence[str], runs) -> Tuple[Any, int]:
    """Write new values in the row order of a stored table and map them: ``(Arrow table, missing rows)``.

    :param path: the file written, an Arrow IPC file, mapped and not held in
        memory.
    :param columns: the columns.
    :param runs: yields ``(frame, positions)``: the rows to take, -1 for a
        stored row without a new one.
    """
    import pyarrow as pa

    schema = pa.schema([(c, pa.float64()) for c in columns])
    missing = 0
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, schema) as out:
        for frame, positions in runs:
            missing += int((positions < 0).sum())
            if missing:
                continue
            arrays = []
            for column in columns:
                values = _floats(frame[column])[positions]
                arrays.append(pa.array(values, pa.float64(), mask=np.isnan(values)))
            out.write_batch(pa.record_batch(arrays, schema=schema))
    return pa.ipc.open_file(pa.memory_map(path)).read_all(), missing


def _site_runs(sites, labels, new: _NewValues):
    """The :func:`_aligned` runs of a table of OPS cells, a field at a time."""
    if not len(sites):
        return
    cuts = np.concatenate([[0], np.flatnonzero(np.diff(sites)) + 1, [len(sites)]])
    for start, stop in zip(cuts[:-1], cuts[1:]):
        frame = new.field(int(sites[start]))
        yield frame, frame.index.get_indexer(labels[start:stop])


def _replace_well(job, reader, plate: str, well: str, records) -> List[str]:
    """Replace one well's columns with its staged ones: ``[]``, or why the well was left.

    The order makes a stop at any point recoverable: the new run tables are
    written beside the old ones and listed in the well's journal; the store's
    parts and the record are committed together, which is the moment the well
    is replaced; then the listed files take their places
    (:func:`_finish_files` does that part again after a stop).
    """
    import pyarrow.parquet as pq

    from . import store
    from .store_seal import unseal

    home = os.path.join(job["home"], "wells", plate, well)
    kept = os.path.join(job["home"], "old", plate, well)
    for folder in (home, kept):
        # The rmtree already ignores errors; the makedirs after it did not, so the
        # same held directory turned into FileExistsError one line later. A folder
        # that survived is emptied file by file instead (item 1335).
        shutil.rmtree(folder, ignore_errors=True)
        if os.path.isdir(folder):
            LOG.warning("the work folder %s was not removed; its files are cleared instead",
                        folder)
            for name in os.listdir(folder):
                inside = os.path.join(folder, name)
                if os.path.isdir(inside):
                    shutil.rmtree(inside, ignore_errors=True)
                else:
                    try:
                        os.remove(inside)
                    except OSError:
                        pass
        os.makedirs(folder, exist_ok=True)
    unseal(job["project"], _and_keys(job["columns"]))
    reader.parts = _Parts(job["project"])
    new = _NewValues(job, reader, plate, well)
    patches: Dict[str, Dict[str, tuple]] = {}
    widen: Dict[str, Dict[str, str]] = {}
    rows: Dict[str, int] = {}
    add: Dict[str, Dict[str, str]] = {}
    parts = [p for p in reader.parts.of(None, plate, well) if p["table_name"] in job["columns"]]
    snapshot = {}
    for part in reader.parts.parts:
        if part["table_name"] in job["columns"]:
            info = os.stat(os.path.join(job["project"], part["path"]))
            snapshot[part["path"]] = (int(info.st_size), int(info.st_mtime_ns))
    for number, part in enumerate(parts):
        table = part["table_name"]
        path = os.path.join(job["project"], part["path"])
        columns = [c for c in job["columns"][table] if c not in job["nulled"]
                   and (c in part["schema"].names or c in job["added"])]
        gone = [c for c in job["dropped"].get(table, ()) if c in part["schema"].names]
        keys = (_ops_keys(part["schema"].names) if job["kind"] == "ops"
                else list(reader.keys))
        held = pq.read_table(path, columns=keys)
        twice = len(held) - held.group_by(keys).aggregate([]).num_rows
        if twice:
            return [f"{plate}/{well}: {twice} row(s) of {table} share {' and '.join(keys)} with "
                    "another row"]
        if not columns:
            runs = []
        elif job["kind"] == "ops":
            runs = _site_runs(*_ops_cells(held), new)
        else:
            frame = new.table(table)
            runs = [(frame, frame.index.get_indexer(_keyed(held.to_pandas(), keys)))]
        values, missing = _aligned(os.path.join(home, f"{table}-{number}.arrow"), columns, runs)
        if missing:
            return [f"{plate}/{well}: {missing} stored row(s) of {table} have no new measurement"]
        values = _with_definitions(job, values, part["schema"].names, len(held), table)
        store._copy_columns(path, os.path.join(kept, f"{table}-{number}.parquet"),
                            keys + values.column_names + gone)
        patches[part["path"]] = {c: (None, values.column(c)) for c in values.column_names}
        if _DEFINITIONS in values.column_names:
            add.setdefault(table, {})[_DEFINITIONS] = "int32"
        for name in [c for c in columns if c in job["added"]]:
            add.setdefault(table, {})[name] = job["added"][name]["store"]
        rows[table] = rows.get(table, 0) + len(held)
        for name, kind in _wider(part["schema"], values).items():
            widen.setdefault(table, {})[name] = kind
    journal: Dict[str, Any] = {"files": [], "run_id": job["run_id"],
                               "parts": {str(n): p["path"] for n, p in enumerate(parts)}}
    listed: Dict[str, Any] = {"parts": {}, "files": {}}
    schemas = {}
    for number, part in enumerate(parts) if job["added"] or job["dropped"] else ():
        table, schema = part["table_name"], pq.read_schema(
            os.path.join(job["project"], part["path"])).remove_metadata()
        listed["parts"][f"{table}-{number}"] = _schema_text(schema)
        if any(c in schema.names for c in job["dropped"].get(table, ())):
            schemas[part["path"]] = _target_schema(schema, job["dropped"][table],
                                                   widen.get(table, {}), add.get(table, {}))
    if job["kind"] == "ops":
        why = _new_run_tables(job, reader, plate, well, new, home, kept, journal, listed)
        if why:
            _drop_files(journal)
            return why
    if job["added"] or job["dropped"]:
        _write_json(os.path.join(kept, "files.json"), listed)
    _write_json(os.path.join(home, "journal.json"), journal)
    made = dict(_made_from(job, plate, well, records), changed=_changed_rows(records))
    try:
        store._patch_parts(
            job["project"], patches, widen=widen, snapshot=snapshot,
            tables=_and_keys(job["columns"]), verify=True, add=add, schemas=schemas,
            record=lambda conn: _record_well(conn, job, plate, well, rows, made))
    except store.StoreError as error:
        _drop_files(journal)
        return [f"{plate}/{well}: {error}"]
    _finish_files(job, plate, well)
    return []


def _target_schema(schema, drops: Sequence[str], widened: Mapping[str, str],
                   adds: Mapping[str, str]):
    """The schema a store part gets: ``schema`` without ``drops``, with the wider types and the new columns."""
    import pyarrow as pa

    from .store import _arrow_float, _with_columns

    fields = [f.with_type(_arrow_float(widened[f.name])) if f.name in widened else f
              for f in schema if f.name not in set(drops)]
    return _with_columns(pa.schema(fields), [pa.field(n, pa.type_for_alias(k))
                                             for n, k in adds.items() if n not in schema.names])


def _with_definitions(job, values, names: Sequence[str], rows: int, table: Optional[str] = None):
    """The new columns of a table with what a change of definitions adds to them.

    :param job: the run's job.
    :param values: the new columns.
    :param names: the columns the table holds.
    :param rows: its rows.
    :param table: the store table; None for a run table of an OPS project.
        The number goes to every table of Measure and to the OPS tables that
        declare it (:data:`spacr.store_columns.ADDED_COLUMNS`).
    :returns: ``values`` with the columns no longer written as nulls and
        ``feature_definitions``; as given without a change of definitions.
    """
    import pyarrow as pa

    from .store_columns import ADDED_COLUMNS

    if not job["step"]:
        return values
    out = {c: values.column(c) for c in values.column_names}
    out.update({c: pa.nulls(rows, pa.float64()) for c in names if c in set(job["nulled"])})
    if job["kind"] == "classic" or table is None or _DEFINITIONS in ADDED_COLUMNS.get(table, ()):
        out[_DEFINITIONS] = pa.array(np.full(rows, float(job["definitions"])))
    return pa.table(out)


def _wider(schema, values) -> Dict[str, str]:
    """``column -> float type`` of the columns whose new values do not fit their stored float type."""
    import pyarrow as pa

    from .store import _finite_abs_max, _float_holding

    out = {}
    for name in [n for n in values.column_names if n in schema.names]:
        kind = schema.field(name).type
        if pa.types.is_floating(kind):
            stored = np.dtype(kind.to_pandas_dtype()).name
            limit = _finite_abs_max(values.column(name))
            holding = _float_holding(stored, limit) if limit is not None else stored
            if holding != stored:
                out[name] = holding
    return out


def _site_labels(table) -> set:
    """The ``(site, label)`` pairs of an Arrow table."""
    return set(zip(*(np.asarray(table.column(c)).astype(np.int64).tolist()
                     for c in ("site", "label"))))


def _new_run_tables(job, reader, plate: str, well: str, new, home: str, kept: str,
                    journal: Dict[str, Any], listed: Dict[str, Any]) -> List[str]:
    """Write the well's run tables with the new columns beside the old ones and list them in ``journal``.

    These are the tables ``merge``, ``aggregate`` and ``ph_tables`` read: with
    the old columns in them, running one of those phases again would bring the
    old values back. With columns added or taken out, ``listed`` gets the
    schema of every file, and the columns taken out are kept per file.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .store import _copy_columns, _rewrite_columns

    taken = {c for names in job["dropped"].values() for c in names}

    paths = [(name, path, True) for name, path in reader.copies(plate, well)]
    paths += [("field", p, False) for p in reader.field_copies(well).values()]
    paths += [("field", p, False) for p in reader.field_copies(well, "phenotype_rescue").values()]
    for number, (name, path, keep) in enumerate(paths):
        schema = pq.read_schema(path)
        names = schema.names
        fresh = {c: pa.type_for_alias(entry["run"]) for c, entry in job["added"].items()
                 if c not in names}
        columns = [c for c in names if c in job["replaced"]] + list(fresh)
        gone = [c for c in names if c in taken]
        if not columns and not gone and not job["step"]:
            continue
        held = pq.read_table(path, columns=["site", "label"])
        values, missing = _aligned(
            os.path.join(home, f"run-{number}.arrow"), columns, _site_runs(
                np.asarray(held.column("site")).astype(np.int64),
                np.asarray(held.column("label")).astype(np.int64), new))
        if missing:
            return [f"{plate}/{well}: {missing} row(s) of {path} have no new measurement"]
        values = _with_definitions(job, values, names, len(held))
        if keep:
            _copy_columns(path, os.path.join(kept, f"run-{name}.parquet"),
                      ["site", "label"] + values.column_names)
        if job["added"] or gone:
            _copy_columns(path, os.path.join(kept, f"taken-{number}.parquet"),
                          ["site", "label"] + gone)
            listed["files"][os.path.relpath(path, job["run_folder"])] = {
                "kept": f"taken-{number}.parquet", "schema": _schema_text(schema)}
        written = path + f".{job['run_id']}"
        journal["files"].append([written, path])
        _rewrite_columns(path, written, values, gone, fresh)
        os.remove(os.path.join(home, f"run-{number}.arrow"))
    marker = _part_options(job["run_folder"], well)
    if (job["step"] or job["blocks"]) and os.path.isfile(marker):
        options = _read_json(marker)
        _write_json(os.path.join(kept, "part_options.json"), options)
        written = f"{marker}.{job['run_id']}"
        journal["files"].append([written, marker])
        if job["blocks"]:
            field = next(f for f in reader.fields(plate, well) if f.startswith("site-"))
            now = json.loads(json.dumps(reader.build(plate, well, field, new=True)[1]))
            options.update({k: v for k, v in now.items() if k not in (
                "flatfield", "objects", "secondary", "warp", _DEFINITIONS)
                and v != options.get(k)})
        if job["step"]:
            options[_DEFINITIONS] = job["definitions"]
        _write_json(written, options)
    return []


def _drop_files(journal: Mapping[str, Any]) -> None:
    """Remove the new run tables of a well that is not replaced."""
    for written, _path in journal["files"]:
        if os.path.exists(written):
            os.remove(written)


def _finish_files(job, plate: Optional[str] = None, well: Optional[str] = None) -> None:
    """Move the new run tables of every committed well into place, and drop those of the others."""
    for p, w in ([(plate, well)] if plate is not None else job["wells"]):
        home = os.path.join(job["home"], "wells", p, w)
        journal = _read_json(os.path.join(home, "journal.json"))
        if journal is None:
            _drop_strays(job, w)
            continue
        if _well_state(job, p, w) == journal.get("wanted", "replaced"):
            for written, path in journal["files"]:
                if os.path.exists(written):
                    os.replace(written, path)
        else:
            _drop_files(journal)
        # Item 1335: the well IS committed by now - os.replace above moved its new
        # tables into place - and all that is left is the work folder. On a network
        # share a directory whose files were just unlinked can still be reported as
        # non-empty, and raising here failed a run whose every value was written
        # correctly. The folder is left for the next run or for the user to remove.
        try:
            shutil.rmtree(home)
        except OSError as failure:
            LOG.warning("%s: the work folder %s could not be removed (%s); it is left in "
                        "place. The well is replaced and its values are written; nothing "
                        "of the store depends on this folder.", f"{p}/{w}", home, failure)


def _drop_strays(job, well: str) -> None:
    """Remove new run tables a stop left before their journal was written."""
    if job["kind"] != "ops":
        return
    reader = _OpsFields(job)
    folders = {os.path.dirname(p) for _n, p in reader.copies("", well)}
    folders |= {os.path.join(_engine_well_dir(reader._engine(), job["run_folder"], well), n)
                for n in ("phenotype_cells", "phenotype_rescue")}
    for folder in folders:
        for name in os.listdir(folder) if os.path.isdir(folder) else ():
            if name.endswith(f".{job['run_id']}"):
                os.remove(os.path.join(folder, name))


def _source_text(records, kind: str) -> str:
    """The images or labels of a well's fields as one JSON text: paths, names and a digest over the fields."""
    import hashlib

    digest, paths, names, basis = hashlib.sha256(), set(), set(), set()
    for record in sorted(records, key=lambda r: r["field"]):
        source = record["sources"].get(kind) or {}
        for key in ("sha256", "files_digest"):
            if source.get(key):
                basis.add(key)
                digest.update(f"{record['field']}:{source[key]};".encode())
        paths.add(str(source.get("path")))
        names |= {str(n) for n in source.get("names") or source.get("planes") or ()}
    found = sorted(paths)
    return json.dumps({"path": found[0] if len(found) == 1 else os.path.commonpath(found),
                       "names": sorted(names), "fields": len(records),
                       "digest_of": sorted(basis), "sha256": digest.hexdigest()}, sort_keys=True)


def _made_from(job, plate: str, well: str, records) -> Dict[str, Optional[str]]:
    """What one well's new columns were made from: ``images``, ``labels``, ``flat`` and ``registration``, as JSON texts.

    ``registration`` holds the digest of the fields' read transforms and
    names the table and columns they are recorded in: ``ops_phenotype``
    ``secondary_dy``/``secondary_dx``, or ``ops_phenotype_registration``
    ``dy``, ``dx``, ``m11`` to ``m22``. None without a moved channel.
    """
    import hashlib

    settings = job["settings"][job["well_run"][f"{plate}/{well}"]]
    shifts = {r["field"]: r["sources"].get("registration") for r in records}
    registration = None
    if any(shifts.values()):
        registration = json.dumps({
            "recorded_in": _shift_table(job, plate, well, settings), "fields": len(shifts),
            "sha256": hashlib.sha256(json.dumps(shifts, sort_keys=True).encode()).hexdigest()},
            sort_keys=True)
    return {"images": _source_text(records, "images"), "labels": _source_text(records, "labels"),
            "flat": _flat_record(job, settings), "registration": registration}


def _record_well(conn, job, plate: str, well: str, rows: Mapping[str, int],
                 made: Mapping[str, Any]) -> None:
    """Record a well's new columns in the transaction that replaces them.

    The first well also starts the run's row and marks the tables made from
    the old columns.

    :param conn: the open catalog transaction.
    :param job: the run's job.
    :param plate: the plate.
    :param well: the well.
    :param rows: ``table -> rows`` replaced.
    :param made: :func:`_made_from`, and ``changed``, :func:`_changed_rows`.
    """
    from . import __version__

    for statement in _RECOMPUTE_DDL:
        conn.execute(statement)
    now = _utc_now()
    if not conn.execute("SELECT count(*) FROM spacr_recompute_runs WHERE run_id = ?",
                        [job["run_id"]]).fetchone()[0]:
        conn.execute("INSERT INTO spacr_recompute_runs VALUES (?, ?, 'running', 0, ?, ?, NULL, ?)",
                     [job["run_id"], ",".join(job["families"]), len(job["wells"]),
                      job["started_at"], job["home"]])
        _mark_outdated(conn, job, now)
    for table, count in rows.items():
        for family in [n for n in FEATURE_FAMILIES if n in job["families"]
                       or n in {family_of(c) for c in job["nulled"]}]:
            columns = [c for c in job["columns"][table] if family_of(c) == family]
            if not columns:
                continue
            conn.execute("UPDATE spacr_recomputed SET state = ? WHERE table_name = ? AND "
                         "plate = ? AND well = ? AND family = ? AND state = 'current'",
                         [f"replaced by {job['run_id']}", table, plate, well, family])
            conn.execute(f"INSERT INTO spacr_recomputed VALUES ({', '.join('?' * 17)})", [
                job["run_id"], table, plate, well, family, json.dumps(columns),
                _target(job, plate, well), job["code_sha"], str(__version__), made["images"],
                made["labels"], made["flat"], made["registration"], int(count),
                int(count if set(columns) <= set(job["added"])
                    else made["changed"].get(table, {}).get(family, 0)), now, "current"])
        if job["dropped"].get(table):
            conn.execute("INSERT INTO spacr_removed_columns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                         "'current')", [
                             job["run_id"], table, plate, well, json.dumps(job["dropped"][table]),
                             job["reason"], int(count), job["code_sha"], str(__version__), now])
    conn.execute("UPDATE spacr_recompute_runs SET wells_done = (SELECT count(*) FROM (SELECT "
                 "DISTINCT plate, well FROM spacr_recomputed WHERE run_id = ? AND state = "
                 "'current')) WHERE run_id = ?", [job["run_id"], job["run_id"]])


def _shift_table(job, plate: str, well: str, settings) -> str:
    """Where the project records the shifts one well was read with."""
    from . import ops_engine

    table = ops_engine._ph_register_files(settings) != "none" and \
        ops_engine._ph_registration_rows(job["db"], plate, well) is not None
    return ("ops_phenotype_registration: token, dy, dx, m11, m12, m21, m22" if table
            else "ops_phenotype: secondary_dy, secondary_dx")


def _flat_record(job, settings) -> Optional[str]:
    """The flat field a well was measured with, as JSON text, or None."""
    if job["kind"] == "ops":
        from . import ops_engine
        from .ops_flatfield import load_flat_maps

        if ops_engine._ph_flatfield_mode(settings) != "exact":
            return None
        folder = ops_engine._ph_flat_folder(settings, job["run_folder"])
        return json.dumps({"path": folder, "md5": load_flat_maps(
            folder, ops_engine._ph_channels(settings))[2]["md5"]}, sort_keys=True)
    path = _ClassicFields(job).flat(settings)
    return json.dumps({"path": path}) if path else None


#: The report folders no measured feature enters.
_NOT_FEATURES = ("ops_prefix", "ops_decode", "ops_decode_qc", "ops_compare")

#: The plate files of an OPS run folder that are made from the cell features.
_PLATE_FILES = re.compile(r"^ops_(genes|guides|cells|feature_qc|aggregate|report|ph_cell_cycle)_")


def _mark_outdated(conn, job, now: str) -> None:
    """Record every table and report file that may hold results of the old columns.

    Marked are the store's tables that hold a replaced column, or that record
    no inputs and are not one of the tables no feature enters
    (:data:`_NOT_DERIVED`), the files of the project's reports folder and the
    plate files of an OPS run (:data:`_PLATE_FILES`). A mark
    is dropped from :func:`recompute_status` when its table or file has been
    written again since.
    """
    from .store_seal import NATIVE_PREFIX

    families = ",".join(job["families"])
    replaced = set(job["replaced"]) | set(job["nulled"]) | {
        c for names in job.get("dropped", {}).values() for c in names}
    held: Dict[str, set] = {}
    for table, column in conn.execute(
            "SELECT table_name, column_name FROM spacr_columns").fetchall():
        held.setdefault(table, set()).add(column)
    tables = {r[0] for r in conn.execute("SELECT DISTINCT table_name FROM spacr_files").fetchall()}
    base = {"intensity_basic", "shape"} & set(job["families"]) or job["mitotic"]
    for table in sorted(tables):
        if (table.endswith(("__keys", "__rows")) or table.startswith(NATIVE_PREFIX)
                or _Parts.TABLES.match(table) or _NOT_DERIVED.match(table)):
            continue
        mine = replaced & held.get(table, set())
        if mine:
            why = f"holds {len(mine)} column(s) made from the replaced ones"
        elif table.startswith("cells_") and not base:
            continue
        else:
            why = "may be made from the replaced columns (it records no inputs)"
        conn.execute("INSERT INTO spacr_outdated VALUES (?, 'table', ?, ?, ?, ?, NULL)",
                     [job["run_id"], table, why, families, now])
    if (base or job["mitotic"]) and "mitotic" in held.get("cell", ()):
        conn.execute("INSERT INTO spacr_outdated VALUES (?, 'column', 'cell.mitotic', "
                     "'called from replaced columns', ?, ?, NULL)",
                     [job["run_id"], families, now])
    from .project_layout import Layout

    layout = Layout.of(job["run_folder"])
    found = []
    for root in (layout.reports(), *layout.analysis_folders()):
        for folder, _dirs, names in os.walk(root):
            if os.path.basename(folder) not in _NOT_FEATURES:
                found += [os.path.join(folder, name) for name in names]
    folder = os.path.dirname(layout.run_file("ops_genes"))
    found += [os.path.join(folder, name) for name in (
        os.listdir(folder) if job["kind"] == "ops" and os.path.isdir(folder) else ())
        if _PLATE_FILES.match(name) or (job["mitotic"] and name.startswith("ops_mitotic_scale_"))]
    for path in sorted(set(found)):
        if path.endswith(".lock"):
            continue
        conn.execute("INSERT INTO spacr_outdated VALUES (?, 'file', ?, ?, ?, ?, ?)", [
            job["run_id"], os.path.relpath(path, job["run_folder"]),
            "written before the columns were replaced", families, now,
            os.stat(path).st_mtime_ns])


def _close_run(job, folder: str) -> str:
    """Seal the tables that were sealed and record whether every well is replaced: the run's state."""
    from . import store
    from .store_seal import seal

    if job["sealed"]:
        seal(job["project"], job["sealed"])
    done = [w for w in job["wells"] if _well_state(job, *w) == "replaced"]
    state = "complete" if len(done) == len(job["wells"]) else "incomplete"
    if done:
        stamp = _runs_now(job, job.get("stamp") or {})
        with store._register_lock(job["project"]):
            conn = store._connect(os.path.join(job["project"], store.CATALOG))
            try:
                conn.execute("UPDATE spacr_recompute_runs SET state = ?, finished_at = ? "
                             "WHERE run_id = ?", [
                                 state, _utc_now() if state == "complete" else None,
                                 job["run_id"]])
                if state == "complete":
                    _stamp_runs(conn, stamp)
            finally:
                conn.close()
    if state == "complete":
        os.remove(os.path.join(folder, "current.json"))
        shutil.rmtree(os.path.join(job["home"], "fields"), ignore_errors=True)
        shutil.rmtree(os.path.join(job["home"], "check"), ignore_errors=True)
    return state


def _runs_now(job, values: Mapping[str, Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """``values`` also under the runs that wrote the wells' parts again since the job was made, as new genotypes do.

    :param job: the run's job.
    :param values: ``run id of the job -> {setting: value}``.
    """
    out = dict(values)
    for part in _Parts(job["project"]).parts:
        mine = values.get(job.get("well_run", {}).get(f"{part['plate']}/{part['well']}"))
        if mine is not None and part.get("run_id"):
            out.setdefault(str(part["run_id"]), mine)
    return out


def _stamp_runs(conn, values: Mapping[str, Mapping[str, Any]]) -> None:
    """Write the feature definitions and the added blocks into the settings the catalog records for each run.

    :param conn: the open catalog.
    :param values: ``run id -> {setting: value}``; None removes the setting.
    """
    for run, mine in values.items():
        if not mine:
            continue
        text = conn.execute("SELECT settings FROM spacr_runs WHERE run_id = ?", [run]).fetchone()
        settings = json.loads((text or [None])[0] or "{}")
        for key, value in mine.items():
            settings.pop(key, None)
            if value is not None:
                settings[key] = value
        conn.execute("UPDATE spacr_runs SET settings = ? WHERE run_id = ?",
                     [json.dumps(settings, default=str, sort_keys=True), run])


def recompute_status(project) -> Dict[str, Any]:
    """The feature recomputes a store records, and what they left out of date.

    :param project: the project folder or its store.
    :returns: ``runs`` (each recompute with its ``state``: ``complete``,
        ``incomplete``, ``running`` or ``restored``), ``removed`` (one row per
        table and well whose columns were taken out: columns, reason, commit,
        time), ``recomputed`` (one row per
        table, well and family now in the store: definition number, commit,
        image and label source, flat field, registration, time) and
        ``outdated`` (the tables and report files not written again since).
    """
    from .store import CATALOG, _connect

    project = _project_store(project)
    out: Dict[str, Any] = {"project": project, "runs": [], "removed": [], "recomputed": [],
                           "outdated": []}
    conn = _connect(os.path.join(project, CATALOG), read_only=True)

    def rows(sql: str) -> List[Dict[str, Any]]:
        """The rows of a query, empty without the recompute tables."""
        try:
            cursor = conn.execute(sql)
        except Exception:
            return []
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, r)) for r in cursor.fetchall()]

    try:
        out["runs"] = rows("SELECT * FROM spacr_recompute_runs ORDER BY started_at")
        out["recomputed"] = rows("SELECT * FROM spacr_recomputed WHERE state = 'current' "
                                 "ORDER BY table_name, plate, well, family")
        out["removed"] = rows("SELECT * FROM spacr_removed_columns WHERE state = 'current' "
                              "ORDER BY table_name, plate, well")
        marks = rows("SELECT * FROM spacr_outdated ORDER BY kind DESC, name")
    finally:
        conn.close()
    written: Dict[str, str] = {}
    for part in _Parts(project).everything:
        name = part["table_name"]
        written[name] = min(written.get(name, "9"), str(part.get("written_at") or ""))
    for mark in marks:
        if mark["kind"] in ("table", "column"):
            name = mark["name"].split(".")[0]
            if name not in written or written[name] > mark["since"]:
                continue
        else:
            path = os.path.join(os.path.dirname(project), mark["name"])
            if not os.path.isfile(path) or os.stat(path).st_mtime_ns != mark["mtime_ns"]:
                continue
        out["outdated"].append(mark)
    return out


def _unfinished_recompute(project: str) -> List[Dict[str, Any]]:
    """The recomputes of a store that left some of its wells with the earlier values.

    :param project: the store folder.
    :returns: per recompute or column removal: ``run_id``, ``families``,
        ``done`` and ``to_do`` (``plate/well``).
    """
    from .store import CATALOG, _connect

    if not os.path.isfile(os.path.join(project, CATALOG)):
        return []
    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        if not conn.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = "
                            "'spacr_recompute_runs'").fetchone()[0]:
            return []
        runs = conn.execute("SELECT run_id, families, work FROM spacr_recompute_runs WHERE state "
                            "NOT IN ('complete', 'restored')").fetchall()
        known = {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables "
                                            "WHERE table_name IN ('spacr_recomputed', "
                                            "'spacr_removed_columns')").fetchall()}
        done = {run: {f"{p}/{w}" for table in known for p, w in conn.execute(
            f"SELECT DISTINCT plate, well FROM {table} WHERE run_id = ? AND state = "
            "'current'", [run]).fetchall()} for run, _f, _w in runs}
        wells = {f"{p}/{w}" for p, w in conn.execute(
            "SELECT DISTINCT plate, well FROM spacr_files WHERE table_name = 'cell'").fetchall()}
    finally:
        conn.close()
    return [{"run_id": run, "families": families, "done": sorted(done[run]),
             "to_do": sorted(wells - done[run])} for run, families, _work in runs]


def _refuse_half_recomputed(project: str) -> None:
    """Refuse to pool the wells of a store while some hold recomputed values and others the earlier ones.

    :raises spacr.store.StoreError: naming both groups and how to finish.
    """
    from .store import StoreError

    for run in _unfinished_recompute(project):
        if run["done"]:
            raise StoreError(
                f"{', '.join(run['done'])} hold new values of {run['families']} and "
                f"{', '.join(run['to_do']) or 'no well'} the earlier ones ({run['run_id']} is "
                "not complete), so the wells are not pooled; finish it with the same command, or "
                "put the old values back with --restore")


def _refuse_after_recompute(destination: str, phases: Sequence[str]) -> None:
    """Refuse the phases of a run that would pool a half recomputed plate, or report plate tables of earlier values.

    :param destination: the OPS run folder.
    :param phases: the phases asked for.
    :raises spacr.store.StoreError: naming what has to run first.
    """
    from .store import StoreError

    project = os.path.join(destination, "measurements")
    if not {"aggregate", "report"} & set(phases):
        return
    _refuse_half_recomputed(project)
    if "aggregate" in phases or not _recorded_versions(project):
        return
    late = sorted(m["name"] for m in recompute_status(project)["outdated"]
                  if m["kind"] == "table" and m["name"].startswith(("genes_", "guides_")))
    if late:
        raise StoreError(f"{', '.join(late)} are made from values that were replaced since; run "
                         "the aggregate phase with the report, or spacr ops revote-genotypes, "
                         "which makes both")


def restore_families(project, *, run_id: Optional[str] = None, work: Optional[str] = None,
                     say=print) -> Dict[str, Any]:
    """Put back the values a recompute replaced, from the old values in its work folder.

    :param project: the project folder or its store.
    :param run_id: the recompute; the one that is not complete, else the
        latest, when None.
    :param work: the work folder, when the recompute was given one.
    :param say: called with each progress line.
    :returns: ``run_id``, ``wells`` put back and ``outdated``.
    :raises spacr.store.StoreError: when there is no such recompute, its old values are
        gone, a later recompute replaced the same columns, or a well's rows
        changed since.
    """
    import pyarrow.parquet as pq

    from . import store
    from .store_seal import unseal

    project = _project_store(project)
    folder = _recompute_folder(project, work)
    with _recompute_lock(folder):
        job = _open_run(folder)
        if run_id or job is None:
            runs = [r["run_id"] for r in recompute_status(project)["runs"]
                    if r["state"] != "restored" and not r["run_id"].startswith("removal-")]
            run_id = run_id or (runs[-1] if runs else None)
            job = (_read_json(os.path.join(folder, run_id, "job.json")) if run_id else None)
        if job is None or job.get("removal"):
            raise store.StoreError(f"{folder} holds no recompute to put back")
        _finish_files(job)
        done = [w for w in job["wells"] if _well_state(job, *w) == "replaced"]
        back = ({*job["replaced"], *job["nulled"], *([_DEFINITIONS] if job["step"] else ())}
                - set(job["added"]))
        if done:
            unseal(project, _and_keys(job["columns"]))
        for plate, well in done:
            kept = os.path.join(job["home"], "old", plate, well)
            listed = _read_json(os.path.join(kept, "files.json"))
            parts = [p for p in _Parts(project).of(None, plate, well)
                     if p["table_name"] in job["columns"]]
            schemas = {}
            patches, home = {}, os.path.join(job["home"], "wells", plate, well)
            os.makedirs(home, exist_ok=True)
            for number, part in enumerate(parts):
                old = os.path.join(kept, f"{part['table_name']}-{number}.parquet")
                path = os.path.join(project, part["path"])
                patches[part["path"]] = _old_values(old, path, back,
                                                    ("object_key", "file_name", "fieldID", "field",
                                                     "object_label"))
                if listed is not None:
                    schemas[part["path"]] = _old_schema(
                        job, listed["parts"][f"{part['table_name']}-{number}"], part["schema"])
                    patches[part["path"]].update({
                        c: (None, _doubles(pq.read_table(old, columns=[c]).column(c)))
                        for c in job["dropped"].get(part["table_name"], ())
                        if c in pq.read_schema(old).names})
            journal: Dict[str, Any] = {"files": [], "wanted": "stored"}
            reader = _OpsFields(job) if job["kind"] == "ops" else None
            if reader is not None:
                cells = {}
                for name, path in reader.copies(plate, well):
                    old = os.path.join(kept, f"run-{name}.parquet")
                    values = _old_values(old, path, back, ("site", "label"))
                    written = f"{path}.{job['run_id']}"
                    journal["files"].append([written, path])
                    _write_old(job, path, written, _table_of(values), listed, home, kept)
                    cells[name] = pq.read_table(old).to_pandas()
                for name, path in [("cells", p) for p in reader.field_copies(well).values()] + [
                        ("rescued", p) for p in reader.field_copies(
                            well, "phenotype_rescue").values()]:
                    names = [c for c in pq.read_schema(path).names if c in back]
                    frame = cells.get(name)
                    if frame is None or not (names or listed):
                        continue
                    keys = pq.read_table(path, columns=["site", "label"]).to_pandas()
                    found = keys.merge(frame, on=["site", "label"], how="left", indicator=True)
                    if (found["_merge"] != "both").any():
                        raise store.StoreError(f"{path} holds rows the old values lack")
                    written = f"{path}.{job['run_id']}"
                    journal["files"].append([written, path])
                    _write_old(job, path, written, _table_of(
                        {c: (None, _null_nan(_floats(found[c]) if c in found else np.full(
                            len(found), np.nan))) for c in names}), listed, home, kept)
                options = _read_json(os.path.join(kept, "part_options.json"))
                if options is not None:
                    marker = _part_options(job["run_folder"], well)
                    journal["files"].append([f"{marker}.{job['run_id']}", marker])
                    _write_json(f"{marker}.{job['run_id']}", options)
            _write_json(os.path.join(home, "journal.json"), journal)

            def record(conn, plate=plate, well=well):
                """Take back the well's record in the transaction that puts its values back."""
                conn.execute("UPDATE spacr_recomputed SET state = 'restored' WHERE run_id = ? "
                             "AND plate = ? AND well = ? AND state = 'current'",
                             [job["run_id"], plate, well])
                conn.execute("UPDATE spacr_recomputed SET state = 'current' WHERE state = ? "
                             "AND plate = ? AND well = ?",
                             [f"replaced by {job['run_id']}", plate, well])
                conn.execute("UPDATE spacr_removed_columns SET state = 'restored' WHERE run_id = "
                             "? AND plate = ? AND well = ?", [job["run_id"], plate, well])

            store._patch_parts(project, patches, tables=_and_keys(job["columns"]), verify=True,
                               schemas=schemas, record=record)
            _finish_files(job, plate, well)
            say(f"{plate}/{well}: old values put back")
        named = [r["state"] for r in recompute_status(project)["runs"]
                 if r["run_id"] == job["run_id"]]
        if done or (named and named[0] != "restored"):
            empty = {p["path"]: _without(p["schema"], job["added"]) for p in _Parts(project).parts
                     if p["table_name"] in job["columns"] and not p["sealed"]
                     and set(p["schema"].names) & set(job["added"])}
            if empty:
                store._patch_parts(project, {}, tables=_and_keys(job["columns"]), verify=True,
                                   schemas=empty)
            if job["sealed"]:
                from .store_seal import seal

                seal(project, job["sealed"])
            still = {(m["kind"], m["name"]) for m in recompute_status(project)["outdated"]}
            unstamp = _runs_now(job, job["unstamp"])
            with store._register_lock(project):
                conn = store._connect(os.path.join(project, store.CATALOG))
                try:
                    conn.execute("BEGIN TRANSACTION")
                    conn.execute("UPDATE spacr_recompute_runs SET state = 'restored', "
                                 "wells_done = 0, finished_at = ? WHERE run_id = ?",
                                 [_utc_now(), job["run_id"]])
                    _stamp_runs(conn, unstamp)
                    _turn_marks(conn, job, still)
                    conn.execute("COMMIT")
                finally:
                    conn.close()
        current = os.path.join(folder, "current.json")
        if os.path.isfile(current) and _read_json(current)["run_id"] == job["run_id"]:
            os.remove(current)
        return {"run_id": job["run_id"], "wells": [f"{p}/{w}" for p, w in done],
                "outdated": recompute_status(project)["outdated"]}


def _turn_marks(conn, job, still) -> None:
    """After a restore, mark what was written since the change and drop the marks of the rest.

    :param conn: the open catalog.
    :param job: the job that is put back.
    :param still: ``(kind, name)`` of the marks that still held before.
    """
    marks = conn.execute("SELECT kind, name FROM spacr_outdated WHERE run_id = ?",
                         [job["run_id"]]).fetchall()
    conn.execute("DELETE FROM spacr_outdated WHERE run_id = ?", [job["run_id"]])
    for kind, name in marks:
        path = os.path.join(job["run_folder"], name)
        if (kind, name) in still or (kind == "file" and not os.path.isfile(path)):
            continue
        conn.execute("INSERT INTO spacr_outdated VALUES (?, ?, ?, ?, ?, ?, ?)", [
            job["run_id"], kind, name, "written between a recompute and its restore",
            ",".join(job["families"]), _utc_now(),
            os.stat(path).st_mtime_ns if kind == "file" else None])


def _without(schema, names):
    """An Arrow schema without the columns ``names`` and without metadata."""
    import pyarrow as pa

    return pa.schema([f for f in schema if f.name not in set(names)])


def _old_schema(job, text: str, now):
    """The schema a store part had, with the ``feature_definitions`` column its table keeps.

    :param text: the kept schema (:func:`_schema_text`).
    :param now: the part's schema now.
    """
    schema = _without(_schema_of(text), job["added"])
    if _DEFINITIONS in now.names and _DEFINITIONS not in schema.names:
        from .store import _with_columns

        schema = _with_columns(schema, [now.field(_DEFINITIONS)])
    return schema


def _write_old(job, path: str, written: str, values, listed, home: str, kept: str) -> None:
    """Write a run table with its old values to ``written``, with the columns and order it had when they were listed."""
    import pyarrow.parquet as pq

    from .store import _rewrite_as, _rewrite_columns

    entry = ((listed or {}).get("files") or {}).get(os.path.relpath(path, job["run_folder"]))
    if entry is None:
        _rewrite_columns(path, written, values)
        return
    part = os.path.join(home, "old-values.parquet")
    _rewrite_columns(path, part, values)
    schema = _schema_of(entry["schema"])
    extra = _same_rows(os.path.join(kept, entry["kept"]), path, ["site", "label"])
    if set(schema.names) - set(pq.read_schema(part).names) - set(extra.column_names):
        from .store import StoreError

        raise StoreError(f"{path} lacks columns that were not kept")
    _rewrite_as(part, written, schema, extra)
    os.remove(part)


def _null_nan(values):
    """A float64 Arrow array, NaN as null."""
    import pyarrow as pa

    return pa.array(values, pa.float64(), mask=np.isnan(values))


def _table_of(patches: Mapping[str, tuple]):
    """The new columns of whole-column patches as an Arrow table."""
    import pyarrow as pa

    return pa.table({c: v for c, (_rows, v) in patches.items()})


def _old_values(old: str, path: str, columns: Sequence[str], keys: Sequence[str]
                ) -> Dict[str, tuple]:
    """The kept old columns of a table as whole-column patches, refused unless its rows are the same.

    :param old: the kept columns.
    :param path: the table now.
    :param columns: the columns put back.
    :param keys: the key columns, those both hold.
    """
    import pyarrow.parquet as pq

    from .store import StoreError

    if not os.path.isfile(old):
        raise StoreError(f"the old values {old} are not there")
    names = pq.read_schema(old).names
    keys = [k for k in keys if k in names]
    if not pq.read_table(old, columns=keys).equals(pq.read_table(
            path, columns=keys).replace_schema_metadata(None).select(keys)):
        raise StoreError(f"the rows of {path} are not those the old values were kept for")
    kept = pq.read_table(old, columns=[c for c in names if c in set(columns)])
    out = {c: (None, _null_nan(_floats(kept.column(c).to_pandas()))) for c in kept.column_names}
    if (_DEFINITIONS in columns and _DEFINITIONS not in names
            and _DEFINITIONS in pq.read_schema(path).names):
        out[_DEFINITIONS] = (None, _null_nan(np.full(len(kept), np.nan)))
    return out


def _removable(column: str, field) -> bool:
    """Whether a column holds a measured feature: a key, a call or a record is never taken out."""
    return _numeric(field.type) and family_of(column) is not None


def _columns_named(parts: "_Parts", patterns: Sequence[str], reason: str) -> Dict[str, List[str]]:
    """``table -> columns`` of the measured features that names or patterns to take out stand for.

    :raises spacr.store.StoreError: for a name or pattern that matches nothing or a column that
        is no measured feature, or an empty reason.
    """
    from fnmatch import fnmatchcase

    from .store import StoreError

    if not str(reason or "").strip():
        raise StoreError("a reason is needed; it is kept in the store with the removal")
    held: Dict[str, Dict[str, Any]] = {}
    for part in parts.parts:
        for field in part["schema"]:
            held.setdefault(part["table_name"], {}).setdefault(field.name, field)
    columns: Dict[str, List[str]] = {}
    for pattern in patterns:
        found = {(t, c) for t, fields in held.items() for c in fields if fnmatchcase(c, pattern)}
        if not found:
            raise StoreError(f"no object table holds a column {pattern!r}")
        kept = sorted(c for t, c in found if not _removable(c, held[t][c]))
        if kept:
            raise StoreError(f"{pattern!r} names {', '.join(kept[:5])}, which hold no measured "
                             "feature; only measured features are taken out")
        for table, column in found:
            if column not in columns.setdefault(table, []):
                columns[table].append(column)
    return {t: [c for c in held[t] if c in set(names)] for t, names in sorted(columns.items())}


def _removal_job(project: str, patterns: Sequence[str], reason: str, folder: str) -> Dict[str, Any]:
    """Which columns a removal takes out of which tables.

    :raises spacr.store.StoreError: as :func:`_columns_named`, and for a column the mitotic
        call reads.
    """
    from .store import StoreError, _code_sha

    parts = _Parts(project)
    if not parts.parts:
        raise StoreError(f"{project} holds no object table (cell, nucleus, ...)")
    columns = _columns_named(parts, patterns, reason)
    settings = {r: s for r, s in _run_settings(project).items() if _measuring_settings(s)}
    kind = ("ops" if any(k.startswith("ops_ph_") for s in settings.values() for k in s)
            else "classic")
    names = sorted({c for found in columns.values() for c in found})
    job: Dict[str, Any] = {
        "removal": True, "kind": kind, "project": project, "run_folder": os.path.dirname(project),
        "work": folder, "columns": columns, "replaced": names, "nulled": [], "mitotic": [],
        "families": [f"removal of {len(names)} column(s)"], "reason": str(reason).strip(),
        "code_sha": _code_sha(), "sealed": sorted(parts.sealed & set(_and_keys(columns))),
        "wells": [list(w) for w in parts.wells()]}
    if kind == "ops":
        latest = settings[sorted(settings)[-1]]
        job["settings"] = {"run": _under_todays_ops_names(latest)}
        job["well_run"] = {f"{p}/{w}": "run" for p, w in job["wells"]}
        _refuse_mitotic_inputs(job, _OpsFields(job))
    return job


def _uncovered_job(project: str, limit: float, folder: str) -> Dict[str, Any]:
    """What :func:`_empty_uncovered` needs of a finished OPS project: its inputs and the columns of its moved channels.

    :raises spacr.store.StoreError: for a project that is no OPS project, or in which no channel is moved.
    """
    from .ops_field_store import plate_store_path
    from .ports import run_db_path
    from .store import StoreError, _code_sha

    parts = _Parts(project)
    settings = {r: _acquisitions_in_order(_under_todays_ops_names(s))
                for r, s in _run_settings(project).items() if _measuring_settings(s)}
    if not parts.parts or not any(k.startswith("ops_ph_") for s in settings.values() for k in s):
        raise StoreError(f"{project} is no finished OPS project")
    run_folder = os.path.dirname(project)
    job: Dict[str, Any] = {
        "removal": True, "uncovered": float(limit), "kind": "ops", "project": project,
        "run_folder": run_folder, "work": folder, "nulled": [], "mitotic": [], "blocks": [],
        "code_sha": _code_sha(), "settings": settings, "well_run": {}, "secondary": {},
        "held": _held_definitions(parts), "db": run_db_path(run_folder),
        "plate_store": plate_store_path(run_folder), "wells": [list(w) for w in parts.wells()]}
    for part in parts.parts:
        if str(part.get("run_id")) in settings:
            job["well_run"].setdefault(f"{part['plate']}/{part['well']}", str(part["run_id"]))
    without = [f"{p}/{w}" for p, w in job["wells"] if f"{p}/{w}" not in job["well_run"]]
    if without:
        raise StoreError(f"the store records no run settings for {', '.join(without[:10])}")
    for plate in sorted({w[0] for w in job["wells"]}):
        for well, shifts in _stored_secondary_shifts(
                run_folder, plate, [w for p, w in job["wells"] if p == plate]).items():
            job["secondary"][f"{plate}/{well}"] = {
                str(site): (list(v) if v is not None else None) for site, v in shifts.items()}
    reader = _OpsFields(job)
    engine = reader._engine()
    moved = {c for plate, well in job["wells"] for spec in engine._ph_field_reads(
        job["db"], plate, well, reader.settings(plate, well)).values()
        for c, t in engine._ph_channel_map(spec).items() if engine._ph_whole_shift(t) != (0, 0)}
    channels = [c for c in engine._ph_channels(reader.settings(*job["wells"][0]))
                if str(c).upper() in moved]
    held: Dict[str, List[str]] = {}
    for part in parts.parts:
        for field in part["schema"]:
            if _removable(field.name, field) and field.name not in held.setdefault(
                    part["table_name"], []):
                held[part["table_name"]].append(field.name)
    columns = {t: [c for c in names if any(
        c in engine._ph_channel_columns([c], name, channel)
        for name in _COMPARTMENTS for channel in channels)] for t, names in held.items()}
    columns = {t: c for t, c in columns.items() if c}
    if not columns:
        raise StoreError(f"no channel of {project} is moved, so none has a rim without an image")
    names = sorted({c for found in columns.values() for c in found})
    job.update(columns=columns, replaced=names, channels=[str(c) for c in channels],
               families=[f"moved channels under {limit:g} coverage"],
               reason=f"no image of the moved channel on {100 * (1 - limit):g} % or more of the object",
               sealed=sorted(parts.sealed & set(_and_keys(columns))))
    key, runs = "ops_ph_min_channel_coverage", sorted(set(job["well_run"].values()))
    job.update(stamp={r: {key: float(limit)} for r in runs},
               unstamp={r: {key: settings[r].get(key)} for r in runs})
    _refuse_mitotic_inputs(job, reader)
    return job


#: The objects of an OPS cell, as its columns name them.
_COMPARTMENTS = ("cell", "nucleus", "cytoplasm")


def _uncovered_cells(job, reader, plate: str, well: str, workers: Optional[int] = None, say=None):
    """``{(object, channel, part): (site, label) index}`` of a well's objects a moved channel does not cover.

    :param workers: fields looked at once, in threads; the recorded worker
        setting of the project when None (:func:`_recompute_workers`). The
        result does not depend on it.
    :param say: called with a line per hundred fields, or None.
    :raises spacr.store.StoreError: when a field's labels or shifts are not there.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    from .ops_field_store import read_ph_masks
    from .store import StoreError

    engine = reader._engine()
    index = reader.index(plate, well)

    def look(field):
        """The uncovered objects of one field, by its masks and shifts."""
        mask_path, names, shift = field
        masks = read_ph_masks(mask_path, names=names)
        covered = engine._ph_channel_coverage(shift, job["channels"], masks["cells"].shape[:2])
        return engine._ph_uncovered(masks["nuclei"], masks["cells"], [masks[n] for n in names[2:]],
                                    covered, job["uncovered"])

    keys, fields = sorted({(bool(r), int(s)) for r, s in zip(index["rescued"], index["site"])}), []
    found: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = {}
    for rescued, site in keys:
        field = f"{'rescue' if rescued else 'site'}-{site}"
        task, _options, shift, why = reader.build(plate, well, field)
        if why:
            raise StoreError(f"{plate}/{well} {field}: {why}")
        fields.append((task["mask_path"], ["nuclei", "cells", *(task.get("objects") or ())], shift))
    held = {key: set(part.astype(int)) for key, part in index.assign(
        rescued=index["rescued"].astype(bool)).groupby(["rescued", "site"])["label"]}
    with ThreadPoolExecutor(_recompute_workers(job, len(fields), workers)) as pool:
        for number, ((rescued, site), short) in enumerate(zip(keys, pool.map(look, fields)), 1):
            for key, labels in short.items():
                found.setdefault(key, []).extend(
                    (site, int(v)) for v in labels if int(v) in held[rescued, site])
            if say is not None and number % 100 == 0:
                say(f"{plate}/{well}: {number} of {len(fields)} fields looked at")
    return {k: pd.MultiIndex.from_tuples(v, names=["site", "label"]) for k, v in found.items() if v}


def _uncovered_rows(engine, cells, columns: Sequence[str], short) -> Dict[str, np.ndarray]:
    """``column -> row numbers`` whose value has no image, for rows named by ``cells`` (site, label)."""
    import pandas as pd

    index = pd.MultiIndex.from_arrays([np.asarray(v, np.int64) for v in cells], names=["site", "label"])
    out: Dict[str, np.ndarray] = {}
    for (name, channel, part), objects in short.items():
        rows = np.flatnonzero(index.isin(objects))
        for column in engine._ph_channel_columns(columns, name, channel, part) if len(rows) else ():
            out[column] = np.union1d(out[column], rows) if column in out else rows
    return out


def _emptied(path: str, rows: Mapping[str, np.ndarray], kept: Optional[str]):
    """The patches that empty the named values of a file, and the values they had.

    :param path: the Parquet file.
    :param rows: ``column -> row numbers``.
    :param kept: the file the old values go to; None only counts.
    :returns: ``column -> (None, float64 values)`` for :func:`spacr.store._patch_parts`.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .tabular import write_parquet_batches

    patches, old = {}, []
    for column, mine in rows.items():
        values = _doubles(pq.read_table(path, columns=[column]).column(0))
        old.append(pa.table({"column": pa.array([column] * len(mine)), "row": pa.array(mine),
                             "value": values.take(pa.array(mine))}))
        empty = np.array(values.is_null())
        empty[mine] = True
        patches[column] = (None, pa.array(np.asarray(values.fill_null(0.0)), pa.float64(), mask=empty))
    if kept is not None:
        table = pa.concat_tables(old) if old else pa.table(
            {"column": pa.array([], pa.string()), "row": pa.array([], pa.int64()),
             "value": pa.array([], pa.float64())})
        write_parquet_batches([table], kept, table.schema)
    return patches


def _refilled(path: str, kept: str):
    """The patches that put the values :func:`_emptied` kept back into a file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .store import StoreError

    if not os.path.isfile(kept):
        raise StoreError(f"{kept} is not there")
    old = pq.read_table(kept)
    names = np.asarray(old.column("column").to_pylist(), dtype=object)
    places = np.asarray(old.column("row"), np.int64)
    before = _doubles(old.column("value"))
    gone, had = np.asarray(before.is_null()), np.asarray(before.fill_null(0.0))
    patches = {}
    for column in dict.fromkeys(names.tolist()):
        mine = names == column
        now = _doubles(pq.read_table(path, columns=[column]).column(0))
        nulls, values = np.array(now.is_null()), np.array(now.fill_null(0.0))
        if not nulls[places[mine]].all():
            raise StoreError(f"{path}: {column} was written again since its values were emptied")
        nulls[places[mine]], values[places[mine]] = gone[mine], had[mine]
        patches[column] = (None, pa.array(values, pa.float64(), mask=nulls))
    return patches


def _change_uncovered(job, plate: str, well: str, back: bool, workers: Optional[int] = None,
                      say=None) -> None:
    """Empty the values without an image in one well, or put them back, in the order :func:`_change_columns` uses."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from . import store
    from .store_seal import unseal

    unseal(job["project"], _and_keys(job["columns"]))
    reader = _OpsFields(job)
    parts = [p for p in _Parts(job["project"]).of(None, plate, well) if p["table_name"] in job["columns"]]
    home = os.path.join(job["home"], "wells", plate, well)
    kept = os.path.join(job["home"], "old", plate, well)
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    snapshot, patches, rows = {}, {}, {}
    for part in parts:
        info = os.stat(os.path.join(job["project"], part["path"]))
        snapshot[part["path"]] = (int(info.st_size), int(info.st_mtime_ns))
    files = [(os.path.join(job["project"], p["path"]), p["path"], p["table_name"]) for p in parts] + [
        (path, None, None) for path, _c in _removal_files(job, reader, plate, well)]
    journal: Dict[str, Any] = {"files": [], "wanted": "stored" if back else "replaced"}
    if not back:
        short = _uncovered_cells(job, reader, plate, well, workers, say)
        shutil.rmtree(kept, ignore_errors=True)
        os.makedirs(kept)
        _write_json(os.path.join(kept, "files.json"), {
            "files": [os.path.relpath(p, job["run_folder"]) for p, _r, _t in files]})
    elif (_read_json(os.path.join(kept, "files.json")) or {}).get("files") != [
            os.path.relpath(p, job["run_folder"]) for p, _r, _t in files]:
        raise store.StoreError(f"the tables of {plate}/{well} are not those the values were kept for")
    for number, (path, rel, table) in enumerate(files):
        old = os.path.join(kept, f"{number}.parquet")
        if back:
            patch = _refilled(path, old)
        else:
            names = pq.read_schema(path).names
            keys = _ops_keys(names) if rel else ["site", "label"]
            held = pq.read_table(path, columns=keys)
            cells = _ops_cells(held) if rel else (held.column("site"), held.column("label"))
            wanted = _uncovered_rows(reader._engine(), cells,
                                     [c for c in job["replaced"] if c in set(names)], short)
            patch = _emptied(path, wanted, old)
            if rel:
                rows[table] = rows.get(table, 0) + len(set().union(*map(set, wanted.values())))
        if not patch:
            continue
        if rel:
            patches[rel] = patch
            continue
        written = f"{path}.{job['run_id']}"
        journal["files"].append([written, path])
        _write_json(os.path.join(home, "journal.json"), journal)
        store._rewrite_columns(path, written, pa.table({c: v for c, (_n, v) in patch.items()}))
    marker, old = _part_options(job["run_folder"], well), os.path.join(kept, "part_options.json")
    options = _read_json(old if back else marker)
    if options is not None:
        if not back:
            _write_json(old, options)
            options = {**options, "min_channel_coverage": job["uncovered"]}
        journal["files"].append([f"{marker}.{job['run_id']}", marker])
        _write_json(f"{marker}.{job['run_id']}", options)
    _write_json(os.path.join(home, "journal.json"), journal)
    for table in job["columns"]:
        rows.setdefault(table, 0)
    store._patch_parts(job["project"], patches, snapshot=snapshot, tables=_and_keys(job["columns"]),
                       verify=True,
                       record=lambda conn: _record_removal(conn, job, plate, well, rows, back))
    _finish_files(job, plate, well)


def _empty_uncovered(project, min_coverage: float, *, wells: Sequence[str] = (), apply: bool = False,
                    work: Optional[str] = None, workers: Optional[int] = None,
                    say=print) -> Dict[str, Any]:
    """Empty the features of a shifted channel where the object lies outside its image (item 1289).

    The shift that aligns a phenotype channel leaves a rim without an image,
    which was measured as 0. The rule is that of the setting
    ``ops_ph_min_channel_coverage``: below ``min_coverage`` the columns made
    from that channel, alone or with another, are emptied for the cell,
    nucleus or cytoplasm concerned. Nothing is measured again: the covered
    share follows from the stored labels and shifts. No row and no other
    value changes. The limit goes into the record of the options each well was
    measured with and, when every well is done, into the settings recorded
    for the runs, so a later recompute measures with it.
    :func:`restore_columns` puts the values back.

    :param project: the project folder or its store.
    :param min_coverage: the smallest covered share of an object, above 0 up to 1.
    :param wells: only these wells; every well when empty.
    :param apply: change the store; without it the objects are only counted.
    :param work: the work folder; ``<store>.recompute`` when None.
    :param workers: fields looked at once; the recorded worker setting of the
        project when None.
    :param say: called with each progress line.
    :returns: ``run_id``, ``state``, ``channels``, ``columns`` (``table -> names``), ``objects``
        (well -> ``"object channel" -> count``), ``wells`` and ``outdated``.
    :raises spacr.store.StoreError: when no channel is moved, an input is missing, or another
        recompute or removal is not complete.
    """
    from . import store

    limit = float(min_coverage)
    if not 0 < limit <= 1:
        raise store.StoreError(f"min_coverage must be above 0 and at most 1; got {min_coverage}")
    project = _project_store(project)
    folder = _recompute_folder(project, work)
    with _recompute_lock(folder):
        job = _open_run(folder)
        if job is not None and job.get("uncovered") != limit:
            raise store.StoreError(f"{job['run_id']} is not complete; finish it, or put the old "
                                   "values back, first")
        if job is not None:
            _finish_files(job)
        else:
            job = _uncovered_job(project, limit, folder)
            job.update(run_id=_new_run_id().replace("recompute-", "removal-", 1),
                       started_at=_utc_now(), started=True)
            job["home"] = os.path.join(folder, job["run_id"])
        chosen = [w for w in job["wells"] if store._in_wells(w[1], wells)]
        if not chosen:
            raise store.StoreError(f"the store holds none of the wells {', '.join(map(str, wells))}")
        report: Dict[str, Any] = {
            "run_id": job["run_id"], "state": "dry run", "project": project, "work": job["home"],
            "channels": job["channels"], "columns": job["columns"], "min_coverage": limit,
            "objects": {}, "outdated": []}
        todo = [w for w in chosen if _well_state(job, *w) != "replaced"]
        if apply:
            os.makedirs(job["home"], exist_ok=True)
            _write_json(os.path.join(job["home"], "job.json"), job)
            _write_json(os.path.join(folder, "current.json"), {"run_id": job["run_id"]})
            for plate, well in todo:
                _change_uncovered(job, plate, well, back=False, workers=workers, say=say)
                say(f"{plate}/{well}: values without an image emptied")
            report["state"] = _close_run(job, folder)
            report["outdated"] = recompute_status(project)["outdated"]
        else:
            reader = _OpsFields(job)
            for plate, well in todo:
                report["objects"][f"{plate}/{well}"] = {
                    f"{name} {channel}" + ("" if part == "object" else f" {part}"): len(v)
                    for (name, channel, part), v
                    in _uncovered_cells(job, reader, plate, well, workers, say).items()}
        report["wells"] = {
            "done": [f"{p}/{w}" for p, w in job["wells"] if _well_state(job, p, w) == "replaced"],
            "to_do": [f"{p}/{w}" for p, w in job["wells"] if _well_state(job, p, w) != "replaced"]}
        return report


def _removal_files(job, reader, plate: str, well: str) -> List[Tuple[str, List[str]]]:
    """``(path, columns)`` of the run tables of an OPS well that hold a removed column."""
    import pyarrow.parquet as pq

    if job["kind"] != "ops":
        return []
    paths = [path for _name, path in reader.copies(plate, well)]
    for folder in ("phenotype_cells", "phenotype_rescue"):
        paths += list(reader.field_copies(well, folder).values())
    out = []
    for path in paths:
        mine = [c for c in pq.read_schema(path).names if c in set(job["replaced"])]
        if mine:
            out.append((path, mine))
    return out


def _schema_text(schema) -> str:
    """An Arrow schema, metadata included, as text."""
    import base64

    return base64.b64encode(schema.serialize().to_pybytes()).decode()


def _schema_of(text: str):
    """The Arrow schema :func:`_schema_text` wrote."""
    import base64

    import pyarrow as pa

    return pa.ipc.read_schema(pa.py_buffer(base64.b64decode(text)))


def _doubles(column):
    """A numeric Arrow column as float64, nulls and NaN kept apart."""
    import pyarrow as pa

    column = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    nulls = np.asarray(column.is_null())
    values = np.zeros(len(column), np.float64)
    values[~nulls] = np.asarray(column.drop_null().to_numpy(zero_copy_only=False), np.float64)
    return pa.array(values, pa.float64(), mask=nulls)


def _change_columns(job, plate: str, well: str, back: bool) -> None:
    """Take the columns out of one well, or put them back, in the order :func:`_replace_well` uses.

    The kept columns and the schemas of every file are written first, then
    the new run tables beside the old ones and the journal; the store's parts
    and the record are committed together, and the run tables take their
    places last.

    :raises spacr.store.StoreError: when a kept file is gone or its rows are not those of the
        table now.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .store import _rewrite_as
    from . import store
    from .store_seal import unseal

    if job.get("uncovered"):
        return _change_uncovered(job, plate, well, back)
    unseal(job["project"], _and_keys(job["columns"]))
    reader = _OpsFields(job) if job["kind"] == "ops" else _ClassicFields(job)
    parts = [p for p in _Parts(job["project"]).of(None, plate, well)
             if p["table_name"] in job["columns"]]
    home = os.path.join(job["home"], "wells", plate, well)
    kept = os.path.join(job["home"], "old", plate, well)
    shutil.rmtree(home, ignore_errors=True)
    os.makedirs(home)
    snapshot, schemas, patches, rows = {}, {}, {}, {}
    for part in parts:
        info = os.stat(os.path.join(job["project"], part["path"]))
        snapshot[part["path"]] = (int(info.st_size), int(info.st_mtime_ns))
    journal: Dict[str, Any] = {"files": [], "wanted": "stored" if back else "replaced"}
    list_path = os.path.join(kept, "files.json")
    if not back:
        shutil.rmtree(kept, ignore_errors=True)
        os.makedirs(kept)
        listed: Dict[str, Any] = {"parts": {}, "files": {}}
        for number, part in enumerate(parts):
            mine = [c for c in job["columns"][part["table_name"]] if c in part["schema"].names]
            if not mine:
                continue
            path = os.path.join(job["project"], part["path"])
            keys = (_ops_keys(part["schema"].names) if job["kind"] == "ops" else list(reader.keys))
            name = f"{part['table_name']}-{number}.parquet"
            store._copy_columns(path, os.path.join(kept, name), keys + mine)
            schema = pq.read_schema(path)
            listed["parts"][part["path"]] = {"kept": name, "keys": keys, "columns": mine,
                                             "schema": _schema_text(schema)}
            schemas[part["path"]] = pa.schema([f for f in schema.remove_metadata()
                                               if f.name not in set(mine)])
            rows[part["table_name"]] = rows.get(part["table_name"], 0) + int(part["rows"])
        for number, (path, mine) in enumerate(_removal_files(job, reader, plate, well)):
            name = f"run-{number}.parquet"
            store._copy_columns(path, os.path.join(kept, name), ["site", "label"] + mine)
            schema = pq.read_schema(path)
            listed["files"][os.path.relpath(path, job["run_folder"])] = {
                "kept": name, "keys": ["site", "label"], "columns": mine,
                "schema": _schema_text(schema)}
            written = f"{path}.{job['run_id']}"
            journal["files"].append([written, path])
            _write_json(os.path.join(home, "journal.json"), journal)
            _rewrite_as(path, written, pa.schema([f for f in schema if f.name not in set(mine)],
                                                 metadata=schema.metadata))
        _write_json(list_path, listed)
    else:
        listed = _read_json(list_path)
        if listed is None:
            raise store.StoreError(f"the kept columns {kept} are not there")
        here = {p["path"] for p in parts}
        for rel, entry in listed["parts"].items():
            if rel not in here:
                raise store.StoreError(f"{rel} was written again since its columns were taken "
                                       "out; they cannot be put back")
            old = _same_rows(os.path.join(kept, entry["kept"]),
                             os.path.join(job["project"], rel), entry["keys"])
            schemas[rel] = _schema_of(entry["schema"]).remove_metadata()
            patches[rel] = {c: (None, _doubles(old.column(c))) for c in entry["columns"]}
        for rel, entry in listed["files"].items():
            path = os.path.join(job["run_folder"], rel)
            old = _same_rows(os.path.join(kept, entry["kept"]), path, entry["keys"])
            written = f"{path}.{job['run_id']}"
            journal["files"].append([written, path])
            _write_json(os.path.join(home, "journal.json"), journal)
            _rewrite_as(path, written, _schema_of(entry["schema"]), old)
    _write_json(os.path.join(home, "journal.json"), journal)
    store._patch_parts(job["project"], patches, schemas=schemas, snapshot=snapshot,
                       tables=_and_keys(job["columns"]), verify=True,
                       record=lambda conn: _record_removal(conn, job, plate, well, rows, back))
    _finish_files(job, plate, well)


def _same_rows(old: str, path: str, keys: Sequence[str]):
    """The kept columns ``old``, refused unless its rows are those of ``path``, in order."""
    import pyarrow.parquet as pq

    from .store import StoreError

    if not os.path.isfile(old) or not os.path.isfile(path):
        raise StoreError(f"{path if os.path.isfile(old) else old} is not there")
    kept = pq.read_table(old)
    if not kept.select(keys).equals(pq.read_table(path, columns=list(keys))
                                    .replace_schema_metadata(None).select(keys)):
        raise StoreError(f"the rows of {path} are not those the columns were kept for")
    return kept


def _record_removal(conn, job, plate: str, well: str, rows: Mapping[str, int], back: bool) -> None:
    """Record a removal, or its undoing, in the transaction that changes the store's parts.

    :param conn: the open catalog transaction.
    :param job: the removal's job.
    :param plate: the plate.
    :param well: the well.
    :param rows: ``table -> rows``.
    :param back: True when the columns are put back.
    """
    from . import __version__

    for statement in _RECOMPUTE_DDL:
        conn.execute(statement)
    now = _utc_now()
    if back:
        conn.execute("UPDATE spacr_removed_columns SET state = 'restored' WHERE run_id = ? AND "
                     "plate = ? AND well = ?", [job["run_id"], plate, well])
    else:
        if not conn.execute("SELECT count(*) FROM spacr_recompute_runs WHERE run_id = ?",
                            [job["run_id"]]).fetchone()[0]:
            conn.execute("INSERT INTO spacr_recompute_runs VALUES (?, ?, 'running', 0, ?, ?, "
                         "NULL, ?)", [job["run_id"], job["families"][0], len(job["wells"]),
                                      job["started_at"], job["home"]])
            _mark_outdated(conn, job, now)
        for table, count in rows.items():
            conn.execute("INSERT INTO spacr_removed_columns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                         "'current')", [
                             job["run_id"], table, plate, well, json.dumps(job["columns"][table]),
                             job["reason"], int(count), job["code_sha"], str(__version__), now])
    conn.execute("UPDATE spacr_recompute_runs SET wells_done = (SELECT count(*) FROM (SELECT "
                 "DISTINCT plate, well FROM spacr_removed_columns WHERE run_id = ? AND state = "
                 "'current')) WHERE run_id = ?", [job["run_id"], job["run_id"]])


def remove_columns(project, columns: Sequence[str], *, reason: str, wells: Sequence[str] = (),
                   apply: bool = False, work: Optional[str] = None, say=print) -> Dict[str, Any]:
    """Take named feature columns out of the tables of a finished project (item 1279).

    The columns leave the object tables of the store and, in an OPS project,
    the per-cell run tables the tables are made from. Every other column and
    every row stays as it is. The removed values are kept in the work folder
    and :func:`restore_columns` puts them back. Nothing chooses the columns:
    they are the ones named here.

    :param project: the project folder or its store.
    :param columns: column names, or patterns such as
        ``cell_*_skeleton_length``; only measured features.
    :param reason: why; kept in the store with the date and the columns.
    :param wells: only these wells; every well when empty. The removal is
        complete, and the plate can be pooled again, when every well is done.
    :param apply: take the columns out; without it the store is only read.
    :param work: the work folder; ``<store>.recompute`` when None.
    :param say: called with each progress line.
    :returns: ``run_id``, ``state`` (``'dry run'``, ``'complete'`` or
        ``'incomplete'``), ``columns`` (``table -> names``), ``wells``
        (``done`` and ``to_do``), ``disk`` (bytes needed), ``derived`` (the
        store tables that hold such a column), ``outdated`` and ``work``.
    :raises spacr.store.StoreError: when a name matches nothing or no measured feature, the
        reason is empty, the mitotic call reads a column, another recompute or
        removal is not complete, or the disk is too small.
    """
    from . import store

    project = _project_store(project)
    patterns = [columns] if isinstance(columns, str) else [str(c) for c in columns]
    if not patterns:
        raise store.StoreError("no column was named")
    folder = _recompute_folder(project, work)
    with _recompute_lock(folder):
        earlier = _open_run(folder)
        if earlier is not None and not earlier.get("removal"):
            raise store.StoreError(f"the recompute {earlier['run_id']} is not complete; finish "
                                   "it, or put the old values back, first")
        if earlier is not None:
            _finish_files(earlier)
        job = earlier
        if job is None:
            job = _removal_job(project, patterns, reason, folder)
            job.update(run_id=_new_run_id().replace("recompute-", "removal-", 1),
                       started_at=_utc_now(), patterns=sorted(patterns), started=True)
            job["home"] = os.path.join(folder, job["run_id"])
        elif job["patterns"] != sorted(patterns) or job["reason"] != str(reason or "").strip():
            raise store.StoreError(
                f"the removal {job['run_id']} of {', '.join(job['patterns'])} is not complete; "
                "finish it with the same columns and reason, or put its columns back")
        reader = _OpsFields(job) if job["kind"] == "ops" else None
        chosen = [w for w in job["wells"] if store._in_wells(w[1], wells)]
        if not chosen:
            raise store.StoreError(f"the store holds none of the wells {', '.join(map(str, wells))}")
        todo = [w for w in chosen if _well_state(job, *w) != "replaced"]
        parts = _Parts(project)
        sizes = {}
        for well in todo:
            files = [p for p, _c in (_removal_files(job, reader, *well) if reader else ())]
            sizes[tuple(well)] = sum(map(os.path.getsize, files)) + sum(
                int(p["bytes"]) for p in parts.of(None, *well) if p["table_name"] in job["columns"])
        values = sum(int(p["rows"]) * len(job["columns"][p["table_name"]]) for w in todo
                     for p in parts.of(None, *w) if p["table_name"] in job["columns"])
        need = {"unsealed": sum(int(p["bytes"]) for p in parts.parts
                                if p["sealed"] and p["table_name"] in job["columns"]),
                "staged": 0, "old_values": 8 * values * (3 if reader else 1),
                "rewrite": 2 * max(sizes.values(), default=0)}
        need["total"] = sum(need.values())
        derived = _tables_with(project, job["replaced"])
        report: Dict[str, Any] = {
            "run_id": job["run_id"], "state": "dry run", "project": project, "work": job["home"],
            "columns": job["columns"], "reason": job["reason"], "disk": need, "derived": derived,
            "outdated": []}
        refusal = _disk_refusal(job, need)
        if refusal:
            raise store.StoreError(f"nothing was removed; {refusal}")
        if apply:
            os.makedirs(job["home"], exist_ok=True)
            _write_json(os.path.join(job["home"], "job.json"), job)
            _write_json(os.path.join(folder, "current.json"), {"run_id": job["run_id"]})
            for plate, well in todo:
                _change_columns(job, plate, well, back=False)
                say(f"{plate}/{well}: columns taken out")
            report["state"] = _close_run(job, folder)
            report["outdated"] = recompute_status(project)["outdated"]
        report["wells"] = {
            "done": [f"{p}/{w}" for p, w in job["wells"] if _well_state(job, p, w) == "replaced"],
            "to_do": [f"{p}/{w}" for p, w in job["wells"] if _well_state(job, p, w) != "replaced"]}
        return report


def _tables_with(project: str, columns: Sequence[str]) -> List[str]:
    """The store tables other than the object tables that hold one of ``columns``."""
    from .store import CATALOG, _connect

    conn = _connect(os.path.join(project, CATALOG), read_only=True)
    try:
        rows = conn.execute("SELECT DISTINCT table_name, column_name FROM spacr_columns").fetchall()
    finally:
        conn.close()
    wanted = set(columns)
    return sorted({t for t, c in rows if c in wanted and not _Parts.TABLES.match(t)})


def restore_columns(project, *, run_id: Optional[str] = None, work: Optional[str] = None,
                    say=print) -> Dict[str, Any]:
    """Put back the columns a removal took out, at their places and in their types.

    :param project: the project folder or its store.
    :param run_id: the removal; the one that is not complete, else the
        latest, when None.
    :param work: the work folder, when the removal was given one.
    :param say: called with each progress line.
    :returns: ``run_id``, ``wells`` put back, ``columns`` and ``outdated``.
    :raises spacr.store.StoreError: when there is no such removal, its kept columns are
        gone, or a table was written again since.
    """
    from . import store

    project = _project_store(project)
    folder = _recompute_folder(project, work)
    with _recompute_lock(folder):
        job = _open_run(folder)
        if run_id or job is None or not job.get("removal"):
            if job is not None and not run_id:
                raise store.StoreError(f"the recompute {job['run_id']} is not complete; finish it, "
                                       "or put the old values back, first")
            runs = [r["run_id"] for r in recompute_status(project)["runs"]
                    if r["state"] != "restored" and r["run_id"].startswith("removal-")]
            run_id = run_id or (runs[-1] if runs else None)
            job = _read_json(os.path.join(folder, run_id, "job.json")) if run_id else None
        if job is None or not job.get("removal"):
            raise store.StoreError(f"{folder} holds no column removal to put back")
        _finish_files(job)
        done = [w for w in job["wells"] if _well_state(job, *w) == "replaced"]
        _write_json(os.path.join(folder, "current.json"), {"run_id": job["run_id"]})
        for plate, well in done:
            _change_columns(job, plate, well, back=True)
            say(f"{plate}/{well}: columns put back")
        if job["sealed"]:
            from .store_seal import seal

            seal(project, job["sealed"])
        still = {(m["kind"], m["name"]) for m in recompute_status(project)["outdated"]
                 if m["run_id"] == job["run_id"]}
        unstamp = _runs_now(job, job.get("unstamp") or {})
        with store._register_lock(project):
            conn = store._connect(os.path.join(project, store.CATALOG))
            try:
                conn.execute("UPDATE spacr_recompute_runs SET state = 'restored', finished_at = ? "
                             "WHERE run_id = ?", [_utc_now(), job["run_id"]])
                _stamp_runs(conn, unstamp)
                _turn_marks(conn, job, still)
            except Exception as error:
                if done:
                    raise store.StoreError(f"the record of {job['run_id']} could not be "
                                           f"closed: {error}") from error
            finally:
                conn.close()
        os.remove(os.path.join(folder, "current.json"))
        return {"run_id": job["run_id"], "wells": [f"{p}/{w}" for p, w in done],
                "columns": job["columns"], "outdated": recompute_status(project)["outdated"]}


def _check_record_settings(run_folder: str) -> Optional[Dict[str, Any]]:
    """The settings of the last run of ``ops_run_record.json`` that measured phenotype fields (item 1324).

    The store catalog records the settings of a run only from the schema that
    added them, so an older project answers from the run record instead.

    :param run_folder: the run folder.
    :returns: the settings, or None when there is no record or no such run.
    """
    from .ops_engine import _PH_PROJECT_PHASES, read_run_record

    runs = (read_run_record(run_folder) or {}).get("runs") or []
    for entry in reversed(runs):
        if set(entry.get("phases") or ()) & {"ph_segment", *_PH_PROJECT_PHASES}:
            settings = entry.get("settings")
            if settings:
                return dict(settings)
    return None


def _check_settings(parts, runs: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """The settings one well was measured under, and the runs that wrote it (item 1324).

    A well can have parts from several runs. The settings taken are those of
    the LAST run that wrote one of its parts, since that run is the one whose
    values stand; the others are named so that a reader can look.

    :param parts: the object parts of the well (:class:`_Parts`).
    :param runs: ``part path -> {"run_id", "settings"}`` (:func:`_runs`).
    :returns: ``(settings, run_ids)``; settings None when no run of the store
        recorded any.
    """
    seen: Dict[str, Optional[Dict[str, Any]]] = {}
    for part in parts:
        found = runs.get(str(part["path"])) or {}
        run = str(found.get("run_id") or part.get("run_id") or "")
        if run:
            seen.setdefault(run, found.get("settings"))
    order = sorted(seen)
    for run in reversed(order):
        if seen[run]:
            return dict(seen[run]), order
    return None, order


def _check_digest_state(run_folder: str, well: str, sites: Sequence[int],
                        registers: bool) -> Dict[str, Any]:
    """What the mask folder's registration digest proves about a well (items 1212, 1325, 1324).

    :param run_folder: the run folder the store belongs to.
    :param well: the well name.
    :param sites: the fields the well has measurements of.
    :param registers: whether the run that measured it registers the files.
    :returns: ``{"recorded": n, "without": [sites], "missing": [sites]}``:
        how many of the fields have an entry, those recorded as read WITHOUT
        transforms (item 1325), and those with no entry at all, which prove
        nothing either way.
    """
    from . import ops_engine

    folder = os.path.join(_engine_well_dir(ops_engine, run_folder, well), "phenotype_masks")
    recorded = ops_engine._ph_digests(folder)
    without = [site for site in sites
               if recorded.get(str(site)) == ops_engine._PH_NO_TRANSFORMS]
    missing = [site for site in sites if str(site) not in recorded]
    return {"recorded": len(sites) - len(missing), "without": without if registers else [],
            "missing": missing}


def registration_check(project, *, wells: Sequence[str] = (),
                       say=print) -> Dict[str, Any]:
    """Find wells whose measurements were made from planes that were never registered (item 1324).

    The planes in ``fov.ome.zarr`` are stored UNREGISTERED: the shift of each
    file is applied when they are read, from the well's
    ``ops_phenotype_registration`` rows (item 1212). Until item 1323
    ``ph_measure`` served a well whose masks and planes were complete without
    asking whether those rows were there, so a run with registration ON could
    measure the planes where they lay, with no error and nothing in the report.
    This names the wells of a finished project that are in that state.

    It cannot be part of ``spacr store verify``, which has no run settings:
    whether a registration was wanted at all is a property of the run, read
    here from the settings the store recorded for each part.

    A well is reported in one of these states:

      ``no_rows``      registration is on and the well has no stored rows at all.
                       Nothing stored shows that its measurements were
                       registered. Rows can also be missing because an older
                       version did not store them, or because the table was
                       lost.
      ``masks_unregistered``
                       the rows serve the run, and the masks of some fields are
                       recorded as segmented WITHOUT transforms while this run
                       applies them. The masks and the measurements do not
                       belong together.
      ``short_rows``   rows are there but do not cover every measured field or
                       every file of them (:func:`spacr.ops_engine._ph_registration_gap`,
                       the same rule the run itself now applies).
      ``no_rows_unproven``
                       no rows, and nothing in the project shows whether a field of the
                       well was imaged in one file (which writes no row and is
                       complete) or several (which does not). The run measures such a
                       well and says so (item 1331); reported here for an owner to
                       look at, and left out of ``affected``.
      ``no_digest``    the rows serve the run, but the masks of some fields have
                       no registration digest (item 1212, item 1325), so nothing
                       proves what those fields were read with. An owner can
                       look; it is not by itself a fault.

    A well whose run does not register (``ops_ph_register_files`` other than
    ``'ncc'``; under the ``shift_*`` rules the shift is the whole-pixel one of
    ``ops_phenotype`` and the table is not read) cannot be in this state and is
    counted as ``not_registered``.

    Nothing is written. An affected well is repaired by running ``ph_segment``
    again with ``phenotype_source`` pointed at its tiles: that is the phase
    which registers the files and stores the transforms, and the measuring
    phases then read them. The same advice as the run gives when it holds a
    well back.

    The settings a well was measured under are taken from the store catalog,
    and where that records none (an older store) from the last phenotype run of
    ``ops_run_record.json`` beside it.

    :param project: the project (run) folder or its store.
    :param wells: only these wells; every well when empty.
    :param say: called with each progress line.
    :returns: ``{"project", "run_folder", "wells": [...], "counts", "affected"}``;
        each well entry has ``plate``, ``well``, ``state``, ``fields``,
        ``measured``, ``why``, ``runs`` and ``digest``.
    :raises spacr.store.StoreError: when the project is not a store.
    """
    from . import ops_engine
    from .ops_store import _read_rows
    from .ports import run_db_path

    project = _project_store(project)
    run_folder = os.path.dirname(project)
    runs = _runs(project)
    parts = _Parts(project)
    chosen = {str(w) for w in wells}
    recorded_settings = _check_record_settings(run_folder)
    found: List[Dict[str, Any]] = []
    for plate, well in parts.wells():
        if chosen and well not in chosen:
            continue
        settings, run_ids = _check_settings(parts.of(plate=plate, well=well), runs)
        if settings is None:
            # An older store records no settings for its runs; the run record does.
            settings = recorded_settings
        rows = _read_rows(run_db_path(run_folder), "ops_phenotype", str(plate), [str(well)])
        sites = ([] if rows is None or rows.empty or "site" not in rows.columns
                 else sorted({int(site) for site in rows["site"]}))
        entry: Dict[str, Any] = {"plate": str(plate), "well": str(well), "fields": [],
                                 "measured": len(sites), "why": "", "runs": run_ids}
        if settings is None:
            entry["state"] = "no_settings"
            entry["why"] = ("neither the store nor ops_run_record.json of the run folder "
                            "records settings for the runs that wrote this well")
            found.append(entry)
            say(f"{plate}/{well}: no settings recorded, so nothing can be said")
            continue
        registers = ops_engine._ph_registration_applies(settings)
        table = ops_engine._ph_registration_rows(run_db_path(run_folder), str(plate), str(well))
        entry["digest"] = _check_digest_state(run_folder, str(well), sites, registers)
        if not registers:
            entry["state"] = "not_registered"
            entry["why"] = (f"ops_ph_register_files is "
                            f"{str(ops_engine._ph_register_files(settings))!r}, which applies no "
                            "stored transforms when the planes are read")
            found.append(entry)
            continue
        gone = ops_engine._ph_excluded_sites(table) if table is not None else {}
        short, why, hold = ops_engine._ph_registration_gap(
            table, [s for s in sites if s not in gone], settings,
            ops_engine._ph_pairs_evidence(run_db_path(run_folder), plate, well, settings,
                                          run_folder)
            if table is None or table.empty else None,
            ops_engine._ph_missing_fields(run_folder, well),
            owed=ops_engine._ph_owed_lookup(settings, run_folder, well))
        entry["fields"] = list(short)
        entry["why"] = why
        if why == ops_engine._PH_PAIRS_UNKNOWN:
            # Item 1331: no rows, and nothing in the project shows whether a field
            # of this well was imaged in one file or several. The run measures it
            # and says so; an owner can look.
            entry["state"] = "no_rows_unproven"
            entry["why"] = why
            found.append(entry)
            say(f"{plate}/{well}: no_rows_unproven, {len(sites)} measured field(s); "
                "nothing shows whether this well was imaged in one file")
            continue
        if hold:
            entry["state"] = "no_rows" if table is None or table.empty else "short_rows"
            say(f"{plate}/{well}: {entry['state']}, {len(short)} of {len(sites)} measured "
                f"field(s) — {why}")
        elif entry["digest"]["without"]:
            entry["state"] = "masks_unregistered"
            entry["fields"] = list(entry["digest"]["without"])
            entry["why"] = (f"{len(entry['digest']['without'])} of {len(sites)} measured fields "
                            "have masks recorded as segmented WITHOUT transforms, while this run "
                            "applies them")
            say(f"{plate}/{well}: masks_unregistered, {len(entry['digest']['without'])} of "
                f"{len(sites)} measured field(s) were segmented without the transforms this run "
                "applies")
        elif entry["digest"]["missing"]:
            entry["state"] = "no_digest"
            entry["why"] = (f"{len(entry['digest']['missing'])} of {len(sites)} measured fields "
                            "have no registration digest beside their masks, so what they were "
                            "read with is not recorded")
            say(f"{plate}/{well}: no_digest, {len(entry['digest']['missing'])} of {len(sites)} "
                "measured field(s) have nothing to prove what they were read with")
        else:
            entry["state"] = "ok"
        found.append(entry)
    counts: Dict[str, int] = {}
    for entry in found:
        counts[entry["state"]] = counts.get(entry["state"], 0) + 1
    affected = [f"{e['plate']}/{e['well']}" for e in found
                if e["state"] in ("no_rows", "short_rows", "masks_unregistered")]
    return {"project": project, "run_folder": run_folder, "wells": found,
            "counts": counts, "affected": affected}
