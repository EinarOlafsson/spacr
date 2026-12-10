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
   stopped;
5. a cell is patched only when the new measurement reproduces the values
   the store holds for that cell in its finite columns (within
   ``tolerance``), and only its infinite values are replaced; a cell whose
   images give inf again stays as it is;
6. the parts are rewritten in one register transaction
   (:func:`spacr.store.patch_values`), a float16 column first widened to
   float32 for the whole table when a new value does not fit it;
7. the rewritten parts are compared with copies taken before
   (:func:`spacr.store.store_diff` with the patched cells and widened
   columns), which must show that nothing else changed.

Running it again finds no inf it can repair and changes nothing.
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


def remeasure_fields(job_path: str) -> None:
    """Measure the fields of a repair job with the spaCR on the path; the measuring process runs it.

    This runs in a separate Python process whose path starts with the
    checkout of the commit that wrote the store, so ``spacr`` here is that
    commit's code: only its phenotype measurement
    (``spacr.ops_engine._ph_measure_table``) and the helpers that build a
    field's task as its ``ph_measure`` phase does are used. A field whose
    table is already written is skipped, so a job interrupted part way
    goes on where it stopped. Measured on the CPU.

    :param job_path: a JSON file: ``run_folder``, ``settings``, ``out``
        and ``fields``, each ``{"plate", "well", "site", "labels",
        "rescued"}``. Each field's rows of those labels go to
        ``<out>/<plate>/<well>/<site|rescue>-<n>.parquet``; ``spacr``'s
        location goes to ``<out>/code.json``.
    """
    import pandas as pd

    import spacr
    from spacr import ops_engine as engine
    from spacr.image_store import field_key
    from spacr.ops_field_store import plate_store_path
    from spacr.ports import run_db_path
    from spacr.tabular import write_table

    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)
    settings = dict(job["settings"])
    destination = job["run_folder"]
    out = job["out"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "code.json"), "w", encoding="utf-8") as handle:
        json.dump({"spacr": os.path.dirname(os.path.abspath(spacr.__file__))},
                  handle)
    db = run_db_path(destination)
    channels = engine._ph_channels(settings)
    plate_store = plate_store_path(destination)
    for field in job["fields"]:
        plate, well = str(field["plate"]), str(field["well"])
        site, rescued = int(field["site"]), bool(field["rescued"])
        target = _field_file(out, plate, well, site, rescued)
        if os.path.isfile(target):
            continue
        files = engine._ph_rescue_files(settings, destination, well)
        secondary = (engine._ph_secondary_by_site(db, plate, well, settings)
                     if os.path.isfile(db) else {})
        options = engine._ph_measure_options(settings, bool(secondary))
        options["measure_gpu"] = False
        flat_folder = (engine._ph_flat_folder(settings, destination)
                       if engine._ph_flatfield_mode(settings) == "exact"
                       else None)
        if rescued:
            mask_path = engine._ph_rescue_path(destination, well, site)
            extra: Dict[str, Any] = {}
        else:
            stored = engine._ph_mask_paths(destination, plate, well, settings,
                                           "phenotype_masks")
            mask_path = stored.get(site) or os.path.join(
                plate_store, field_key(well, site))
            pairing = engine._ph_pairing_options(settings)
            mask_dir = os.path.join(destination, well, "phenotype_masks")
            extra = {"secondary": secondary.get(site),
                     "objects": engine._ph_object_roles(settings),
                     "fragments_path": (engine._ph_fragments_path(mask_dir, site)
                                        if pairing else None),
                     "one_row_per_cell": (pairing or {}).get(
                         "extra_nuclei") == "keep_all"}
        task = engine._ph_measure_task(
            settings, options, site=site, files=files.get(site),
            channels=channels, mask_path=mask_path,
            cell_path=target + ".cells", store_source=engine._ph_store_source(
                plate_store, plate, well, site, mask_path),
            flat_folder=flat_folder, **extra)
        table = engine._ph_measure_table(task)[0]
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if table is None:
            table = pd.DataFrame({"label": []})
        else:
            table = table[table["label"].astype(int).isin(
                [int(v) for v in field["labels"]])]
        temporary = f"{target}.tmp-{os.getpid()}.parquet"
        write_table(table, temporary, canonicalise=False)
        os.replace(temporary, target)


def _measure(fields, runs, found, code: str, work: str,
             run_folder: str) -> Dict[tuple, Any]:
    """Run :func:`remeasure_fields` against the checkout ``code``; ``(plate, well, site, rescued) -> table``.

    :raises spacr.store.StoreError: when the measuring process fails or imports another spaCR.
    """
    import pandas as pd

    from .store import StoreError

    settings = None
    for part in found:
        settings = (runs.get(part["path"]) or {}).get("settings")
        if settings:
            break
    if not settings:
        raise StoreError("the store records no run settings for the parts "
                         "holding inf, so their fields cannot be measured again")
    out = os.path.join(work, "remeasured")
    job = {"run_folder": run_folder, "settings": settings, "out": out,
           "fields": [{"plate": p, "well": w, "site": s, "rescued": r,
                       "labels": sorted(labels)}
                      for (p, w, s, r), labels in sorted(fields.items())]}
    os.makedirs(work, exist_ok=True)
    job_path = os.path.join(work, "job.json")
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
        used = json.load(handle)["spacr"]
    if os.path.commonpath([os.path.realpath(used), os.path.realpath(code)]) \
            != os.path.realpath(code):
        raise StoreError(f"the measuring process imported spaCR from {used}, "
                         f"not from the checkout {code}")
    return {key: pd.read_parquet(_field_file(out, *key)) for key in fields}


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


def _check_and_plan(cells, measured, project: str, tolerance: float):
    """Which inf values to replace, after checking each cell's new measurement against the store.

    :returns: ``(patches, widen, patched, unreproduced, still_inf)``:
        ``patches`` is part -> ``{column: (rows, values)}``; ``widen`` table
        -> ``{column: "float32"}`` for a float16 column a new value does
        not fit; ``patched`` the cells patched; the other two the cells
        left as they are, with why.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    patches: Dict[str, Dict[str, tuple]] = {}
    widen: Dict[str, Dict[str, str]] = {}
    patched, unreproduced, still_inf = [], [], []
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
            hit = (None if table is None else
                   table[table["label"].astype(int) == cell["label"]])
            if hit is None or not len(hit):
                unreproduced.append({**cell, "why": "the cell was not found "
                                                    "in its field's new measurement"})
                continue
            new = hit.iloc[0]
            index = order.index(cell["row"])
            shared = [n for n in floats if n in hit.columns]
            differ = []
            for name in shared:
                old = stored.column(name)[index].as_py()
                if old is None or not np.isfinite(old):
                    continue
                kind = np.dtype(schema.field(name).type.to_pandas_dtype())
                value = float(new[name])
                with np.errstate(over="ignore", invalid="ignore"):
                    cast = float(np.asarray(value, dtype=kind))
                if not np.isclose(cast, old, rtol=tolerance,
                                  atol=float(np.finfo(kind).resolution)):
                    differ.append(name)
            if differ:
                unreproduced.append({
                    **cell, "why": f"the new measurement differs from the "
                                   f"stored value in {len(differ)} of "
                                   f"{len(shared)} columns (first: {differ[0]})"})
                continue
            values = {n: float(new[n]) for n in cell["columns"] if n in hit.columns}
            fixed = {n: v for n, v in values.items() if np.isfinite(v)}
            if len(fixed) < len(cell["columns"]):
                still_inf.append({**cell, "columns": sorted(
                    set(cell["columns"]) - set(fixed))})
            if not fixed:
                continue
            for name, value in fixed.items():
                rows, got = patches.setdefault(rel, {}).setdefault(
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


def repair_inf(store_path, *, dry_run: bool = False,
               code_sha: Optional[str] = None, work: Optional[str] = None,
               repo: Optional[str] = None, tolerance: float = 1e-4,
               keep_code: bool = False,
               wells: Sequence[str] = ()) -> Dict[str, Any]:
    """Measure again the cells a store holds as inf and patch them in place (item 1201).

    See the module text for the steps. Safe to run again: a cell already
    repaired holds no inf, and a cell left as it was is reported again.

    :param store_path: the store folder (``<run>/measurements`` of an OPS
        run).
    :param dry_run: count and plan only; nothing is checked out, measured
        or written.
    :param code_sha: the commit to measure with, in place of the one the
        store recorded.
    :param work: the folder for the checkout, the measured fields, the
        copies taken before and the reports; ``<store>.repair_inf`` beside
        the store by default. Kept, so an interrupted repair goes on where
        it stopped.
    :param repo: the git checkout holding the commit; the one spaCR runs
        from by default.
    :param tolerance: the relative difference allowed between a new value
        and the stored one in a cell's finite columns.
    :param keep_code: keep the checkout after the repair.
    :param wells: scan and repair only the parts of these wells (spelled
        ``B3``, as in ``well=B3`` of a part path); every well when empty.
        The list of parts is snapshotted once at the start (item 1203).
    :returns: ``inf_before`` and ``inf_after`` (:func:`inf_counts`),
        ``cells``, ``fields``, ``code_sha``, ``code_differs`` (the measure
        files that differ from the current checkout), ``notes``,
        ``patched``, ``unreproduced``, ``still_inf``, ``refused``,
        ``layouts`` (``table -> {key layout: parts}``, how each table's
        rows were matched to their cells), ``widened``, ``diff`` (the store-diff summary), ``work`` and
        ``dry_run``, ``pending_conform`` (the columns widened in ``wells``
        only while other wells hold them narrower, item 1203b).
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
        "refused": [], "layouts": {}, "widened": {}, "diff": None,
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
    if dry_run or not cells:
        return report
    os.makedirs(work, exist_ok=True)
    code = _checkout(repo, sha, work)
    try:
        measured = _measure(fields, runs, found, code, work,
                            os.path.dirname(project))
    finally:
        if not keep_code:
            _git(repo, "worktree", "remove", "--force", code, check=False)
    store.check_parts(project, snapshot)
    try:
        patches, widen, patched, unreproduced, still_inf = _check_and_plan(
            cells, measured, project, tolerance)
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
