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
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["repair_inf", "remeasure_fields", "inf_counts"]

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
    settings = dict(job["settings"])
    destination = job["run_folder"]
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
    db = job["db"]
    plate_store = job["plate_store"]
    warped = set(job.get("warped_wells") or ())
    channels = engine._ph_channels(settings)
    has = set(ENGINE_HELPERS) - set(missing)
    for field in job["fields"]:
        plate, well = str(field["plate"]), str(field["well"])
        site, rescued = int(field["site"]), bool(field["rescued"])
        target = _field_file(out, plate, well, site, rescued)
        if os.path.isfile(target) or os.path.isfile(target + ".left.json"):
            continue
        if rescued and "_ph_rescue_path" not in has:
            _left(target, "the commit has no seam rescue "
                          "(ops_engine._ph_rescue_path, item 1139), so it "
                          "cannot rebuild a rescued cell's masks")
            continue
        mask_path = (engine._ph_rescue_path(destination, well, site) if rescued
                     else _mask_path(engine, settings, destination, plate,
                                     well, site, plate_store))
        if rescued and not os.path.exists(mask_path):
            _left(target, f"its rescue masks {mask_path} are not there")
            continue
        files = _tile_files(engine, settings, destination, well)
        if (not rescued and f"{plate}/{well}" in warped
                and "_ph_apply_transform" not in has):
            _left(target, "the stored ops_phenotype_registration rows of this well "
                          "hold a linear part other than the identity, and the "
                          "commit has no warp (ops_engine._ph_apply_transform, item "
                          "1212); a translation-only commit would measure the "
                          "channels misregistered")
            continue
        spec = engine._ph_secondary(settings) if "_ph_secondary" in has else None
        secondary: Dict[int, Any] = {}
        if spec:
            stored = (job.get("secondary") or {}).get(f"{plate}/{well}") or {}
            secondary = _secondary_by_site(spec, stored)
            if not rescued and site not in secondary:
                _left(target, f"site {site} of {plate}/{well} has no stored "
                              "secondary shift (secondary_dy and secondary_dx "
                              "of its ops_phenotype row are missing or not "
                              "finite), so its second acquisition "
                              f"{', '.join(spec['channels'])} cannot be placed")
                continue
            if ("_ph_field_reads" not in has
                    and "_ph_secondary_by_site" in has):
                theirs = engine._ph_secondary_by_site(db, plate, well, settings)
                if (theirs and not rescued
                        and theirs.get(site) != secondary.get(site)):
                    _left(target, f"site {site} of {plate}/{well}: the "
                                  "commit reads the secondary shift "
                                  f"{theirs.get(site)}, the store holds "
                                  f"{secondary.get(site)}")
                    continue
        if "_ph_field_reads" in has:
            secondary = engine._ph_field_reads(db, plate, well, settings, files)
        warp = (engine._ph_reads_warp(secondary, settings)
                if "_ph_reads_warp" in has else None)
        options = _measure_options(engine, settings, bool(secondary), warp)
        options["measure_gpu"] = False
        name = f"{plate}/{well}/{'rescue' if rescued else 'site'}-{site}"
        _record_field(os.path.join(out, "options.json"), name, options)
        _record_field(os.path.join(out, "secondary.json"), name,
                      None if rescued else secondary.get(site))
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
            channels=channels, mask_path=mask_path,
            cell_path=target + ".cells",
            store_source=(engine._ph_store_source(
                plate_store, plate, well, site, mask_path)
                if "_ph_store_source" in has else {}),
            flat_folder=flat_folder,
            secondary=None if rescued else secondary.get(site),
            objects=None if rescued else roles,
            fragments_path=(engine._ph_fragments_path(mask_dir, site)
                            if (engine._ph_lists_fragments(pairing)
                                if "_ph_lists_fragments" in has else pairing)
                            and not rescued and "_ph_fragments_path" in has else None),
            one_row_per_cell=bool(not rescued and (pairing or {}).get(
                "extra_nuclei") == "keep_all"))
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
