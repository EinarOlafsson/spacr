"""Read-only audit of annotation and training crop sets (item 1096).

Before item 1095 (nightly ``53cffd7707``) ``generate_annotation_dataset`` lined
the per-crop table up with the selection by position,
``selection.head(len(written))``. One missing field stack, one object absent
from its mask, one failed crop write, or a selection order that differed from
``stream``'s field-sorted write order moved every later row onto the wrong
cell: the table named one object and the crop on disk showed another.
``stream`` also took the object mask from the last plane instead of the plane
``mask_dims`` names.

This module finds every ``png_list`` / ``png_list_N`` table (and every
``stream_selection.csv`` training folder), re-cuts the crop of the object each
row NAMES from its source field with the same code the set was made with
(:func:`spacr.crops.open_merged_field`, :func:`spacr.stream_dataset.cut`,
:func:`spacr.measure._save_object_crop`), and compares it with the stored file.

**It never modifies anything it audits.** Databases are opened read-only; the
re-cut pictures are rendered in a private temporary folder that is removed
afterwards. Repair is a separate step: the report only PROPOSES a mapping from
each wrong row to the object its crop actually shows.

Memory is bounded to one merged field plus a table of 16-byte digests.

Each row is one of:

``match``
    the stored crop is the re-cut of the named object.
``mismatch``
    it is not. ``shifted_to`` names the object whose re-cut it equals when one
    is found (a shifted row); ``wrong_plane`` flags a crop cut from the last
    plane rather than the mask plane.
``source_missing``
    the field stack is missing/unreadable, or the object is absent from its
    mask, so nothing can be compared.
``crop_missing``
    the table names a crop file that is not on disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger("spacr.annotation_audit")

__all__ = ["find_sets", "audit_project", "audit_set", "render_text", "main"]

MATCH = "match"
MISMATCH = "mismatch"
SOURCE_MISSING = "source_missing"
CROP_MISSING = "crop_missing"


# ---------------------------------------------------------------- discovery

def _tables_of(db_path: str) -> List[str]:
    """Annotation tables (``png_list``, ``png_list_N``) in a database, read-only."""
    import re

    pattern = re.compile(r"^png_list(?:_(\d+))?$")
    from .database_concurrency import connect

    try:
        con = connect(os.path.abspath(db_path), readonly=True)
    except sqlite3.Error:
        return []
    try:
        names = [n for (n,) in con.execute(
            "select name from sqlite_master where type in ('table','view')")]
    except sqlite3.Error:
        names = []
    finally:
        con.close()
    return sorted((n for n in names if pattern.match(n)),
                  key=lambda n: int(pattern.match(n).group(1) or 1))


def find_sets(root: str, max_depth: int = 4) -> List[Dict[str, Any]]:
    """Every annotation table and training folder under ``root``.

    :param root: a project folder, a ``data_N`` set folder, or a database file.
    :returns: dicts with ``kind`` (``annotation`` / ``training``), ``name``,
        ``project`` and either ``db`` and ``table``, or ``folder``.
    """
    root = os.path.abspath(str(root))
    found: List[Dict[str, Any]] = []
    if os.path.isfile(root) and root.endswith((".db", ".sqlite")):
        project = os.path.dirname(os.path.dirname(root)) \
            if os.path.basename(os.path.dirname(root)) == "measurements" \
            else os.path.dirname(root)
        for table in _tables_of(root):
            found.append({"kind": "annotation", "name": table, "db": root,
                          "table": table, "project": project})
        return found
    base_depth = root.rstrip(os.sep).count(os.sep)
    from .ports import run_db_path

    for here, dirs, files in os.walk(root):
        depth = here.count(os.sep) - base_depth
        dirs[:] = sorted(d for d in dirs
                         if not d.startswith(".") and d not in ("merged",)
                         and depth < max_depth)
        db = run_db_path(here)
        if os.path.basename(db) in files:
            project = os.path.dirname(here) \
                if os.path.basename(here) == "measurements" else here
            for table in _tables_of(db):
                found.append({"kind": "annotation", "name": table, "db": db,
                              "table": table, "project": project})
        if "stream_selection.csv" in files:
            found.append({"kind": "training", "name": os.path.basename(here),
                          "folder": here, "project": os.path.dirname(here)})
    # an annotation set's own folder also holds a stream_selection.csv: it is
    # audited through its table, not a second time as a training set
    owned = {os.path.join(e["project"], "data" + e["table"][len("png_list"):])
             for e in found if e["kind"] == "annotation"}
    return [e for e in found
            if e["kind"] == "annotation" or e["folder"] not in owned]


# ------------------------------------------------------------------ helpers

def _digest(array: np.ndarray) -> bytes:
    """A 16-byte fingerprint of an array's shape, dtype and values."""
    array = np.ascontiguousarray(array)
    h = hashlib.blake2b(digest_size=16)
    h.update(repr((array.shape, str(array.dtype))).encode())
    h.update(array.tobytes())
    return h.digest()


def _read_stored(path: str) -> Optional[np.ndarray]:
    """The stored crop as an array (PNG decoded, or ``.npy``)."""
    try:
        if path.endswith(".npy"):
            return np.load(path)
        from PIL import Image

        with Image.open(path) as image:
            return np.asarray(image).copy()
    except Exception:                                        # noqa: BLE001
        return None


class _Geometry:
    """The cut geometry a set was made with."""

    def __init__(self, channels: Sequence[int], png_size: Sequence[int],
                 bounding_box: Optional[bool], mask_dims: Optional[Mapping[str, int]],
                 object_array: str):
        """Hold the crop geometry a set was cut with: channels, PNG size, box mode, mask sizes and object array."""
        self.channels = [int(c) for c in channels]
        self.png_size = [int(s) for s in png_size]
        self.bounding_box = bounding_box
        self.mask_dims = dict(mask_dims) if mask_dims else None
        self.object_array = object_array

    def describe(self) -> Dict[str, Any]:
        """The geometry as plain JSON."""
        return {"channels": self.channels, "png_size": self.png_size,
                "bounding_box": self.bounding_box, "mask_dims": self.mask_dims,
                "object_array": self.object_array}


def _geometry(options: Mapping[str, Any]) -> _Geometry:
    """Build the geometry from options / a recorded settings mapping."""
    return _Geometry(
        options.get("channel_arrays") or options.get("channels") or (0, 1, 2),
        options.get("png_size") or (224, 224),
        options.get("bounding_box"),
        options.get("mask_dims"),
        str(options.get("object_array") or "cell"))


class _Cutter:
    """Re-cuts objects of one field the way the set was made; one field at a time."""

    def __init__(self, geometry: _Geometry, workdir: str):
        """Start with no field open; ``workdir`` holds what a re-cut writes."""
        self.g = geometry
        self.workdir = workdir
        self.field = None
        self.path = ""
        self._planes: Dict[int, np.ndarray] = {}

    def open(self, path: str) -> Optional[str]:
        """Open a merged field; returns a reason string on failure, else None."""
        from .crops import open_merged_field

        self.field, self.path, self._planes = None, path, {}
        try:
            self.field = open_merged_field(path, self.g.mask_dims,
                                           use_cache=False)
        except Exception as error:                           # noqa: BLE001
            return f"{type(error).__name__}: {error}"
        return None

    def plane_index(self) -> int:
        """The mask plane of the audited object type."""
        return int(self.field.mask_dim(self.g.object_array))

    def _mask(self, plane: int) -> np.ndarray:
        """The raw mask plane (not Measure's measured-mask record: the set was
        cut from the stack itself)."""
        if plane not in self._planes:
            self._planes = {plane: np.asarray(self.field.array[..., plane])}
        return self._planes[plane]

    def labels(self) -> List[int]:
        """Nonzero labels in the mask plane."""
        values = np.unique(self._mask(self.plane_index()))
        return [int(v) for v in values if int(v) != 0]

    def cut(self, label: int, bounding_box: bool, last_plane: bool = False
            ) -> Optional[np.ndarray]:
        """Re-cut one object and render it as the set's stored file would be."""
        from .measure import _save_object_crop
        from .stream_dataset import cut

        plane = -1 if last_plane else self.plane_index()
        mask = self._mask(plane % self.field.shape[2])
        crop = cut(self.field.array, mask, int(label),
                   bounding_box=bounding_box, channels=self.g.channels)
        if crop is None:
            return None
        target = os.path.join(self.workdir, "recut.png")
        written = _save_object_crop(crop, self.g.channels, target,
                                    self.g.png_size)
        return _read_stored(written)


def _field_stem(row: Mapping[str, Any]) -> str:
    """plate_row_col_field for a table row."""
    parts = [str(row.get(k, "") or "") for k in
             ("plateID", "rowID", "columnID", "fieldID")]
    if parts[3][:1] == "f" and parts[3][1:].isdigit():
        parts[3] = parts[3][1:]                  # "f17" is field 17
    return "_".join(p for p in parts if p)


def _label_of(value: Any) -> Optional[int]:
    """Integer object label from ``o12`` / ``12``."""
    from .crops import object_label

    try:
        return int(object_label(value))
    except Exception:                                        # noqa: BLE001
        return None


def _merged_fields(merged: str) -> List[str]:
    """Merged ``.npy`` field file names, sorted."""
    if not os.path.isdir(merged):
        return []
    return sorted(n for n in os.listdir(merged)
                  if n.endswith(".npy") and not n.startswith("."))


def _object_name(row: Mapping[str, Any]) -> str:
    """prcfo-style identity of an object."""
    return str(row.get("prcfo") or
               f"{_field_stem(row)}_{row.get('cell_id', row.get('objectID', ''))}")


# ----------------------------------------------------------------- the audit

def _scan_for(wanted: Dict[bytes, List[str]], merged: str, cutter: _Cutter,
              bounding_box: bool, first: Sequence[str]) -> None:
    """Find which objects the unexplained stored crops belong to.

    Fields are scanned one at a time, those the table references first, and the
    scan stops once every wanted crop has an owner.
    """
    names = _merged_fields(merged)
    order = [n for n in names if os.path.splitext(n)[0] in set(first)] + \
            [n for n in names if os.path.splitext(n)[0] not in set(first)]
    unresolved = {h for h, owners in wanted.items() if not owners}
    for name in order:
        if not unresolved:
            return
        if cutter.open(os.path.join(merged, name)):
            continue
        try:
            labels = cutter.labels()
        except Exception:                                    # noqa: BLE001
            continue
        stem = os.path.splitext(name)[0]
        for label in labels:
            crop = cutter.cut(label, bounding_box)
            if crop is None:
                continue
            h = _digest(crop)
            if h in wanted:
                wanted[h].append(f"{stem}_o{label}")
                unresolved.discard(h)


def _runs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group consecutive shifted rows that share one offset."""
    runs: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    for r in rows:
        key = r.get("shift") if r["status"] == MISMATCH else None
        if key is None:
            current = None
            continue
        if current is not None and current["shift"] == key \
                and r["row"] == current["last"] + 1:
            current["last"] = r["row"]
            continue
        current = {"first": r["row"], "last": r["row"], "shift": key,
                   "named_object": r["object"]}
        runs.append(current)
    for run in runs:
        s = run["shift"]
        run["text"] = (
            f"rows {run['first']}-{run['last']} shifted by "
            f"{s if isinstance(s, str) else format(s, '+d')}; the first of them "
            f"names {run['named_object']}")
    return runs


def audit_set(entry: Mapping[str, Any], *, merged: Optional[str] = None,
              options: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Audit one annotation table or training folder. Read-only.

    :param entry: one element of :func:`find_sets`.
    :param merged: merged-field folder; default ``<project>/merged``.
    :param options: geometry (``channel_arrays``, ``png_size``,
        ``bounding_box``, ``mask_dims``, ``object_array``) as the set recorded
        it; ``bounding_box=None`` is calibrated on the first rows.
    :returns: the per-set report.
    """
    options = dict(options or {})
    geometry = _geometry(options)
    merged = merged or os.path.join(entry["project"], "merged")
    work = tempfile.mkdtemp(prefix="spacr_audit_")
    try:
        if entry["kind"] == "annotation":
            rows = _annotation_rows(entry)
        else:
            rows = _training_rows(entry, geometry.object_array)
        report = _audit_rows(entry, rows, merged, geometry, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return report


def _annotation_rows(entry: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The table rows, with their stored crop path resolved on disk."""
    from .database_concurrency import connect

    con = connect(os.path.abspath(entry["db"]), readonly=True)
    con.row_factory = sqlite3.Row
    try:
        raw = [dict(r) for r in con.execute(
            f'select rowid as _rowid, * from "{entry["table"]}" order by rowid')]
    finally:
        con.close()
    suffix = entry["table"][len("png_list"):]
    folder = os.path.join(entry["project"], "data" + suffix)
    index: Optional[Dict[str, str]] = None
    for r in raw:
        path = str(r.get("png_path") or "")
        if not os.path.isfile(path):
            if index is None:
                index = {}
                for here, _d, files in os.walk(folder):
                    for f in files:
                        index.setdefault(f, os.path.join(here, f))
            path = index.get(str(r.get("file_name") or ""), "")
        r["_stored"] = path
        r["_label"] = _label_of(r.get("cell_id"))
    return raw


def _training_rows(entry: Mapping[str, Any], object_array: str
                   ) -> List[Dict[str, Any]]:
    """Selection rows of a streamed training folder with their crop paths."""
    from .stream_dataset import _stem_of, crop_name

    from .tabular import read_table

    frame = read_table(os.path.join(entry["folder"], "stream_selection.csv"),
                       canonicalise=False, report=None, repair_plate_ids=False,
                       dtype=str, keep_default_na=False)
    out = []
    for n, (_, s) in enumerate(frame.iterrows(), 1):
        row = {k: s.get(k, "") for k in ("plateID", "rowID", "columnID", "fieldID")}
        label = _label_of(s.get("objectID"))
        row["cell_id"] = f"o{label}"
        row["_rowid"] = n
        row["_label"] = label
        row["_stem"] = _stem_of(s)
        stored = ""
        if label is not None:
            name = os.path.splitext(crop_name(row["_stem"], label,
                                              crop_mode=object_array))[0]
            for ext in (".png", ".npy"):
                p = os.path.join(entry["folder"], str(s.get("split", "train")),
                                 name + ext)
                if os.path.isfile(p):
                    stored = p
                    break
        row["_stored"] = stored
        out.append(row)
    return out


def _audit_rows(entry: Mapping[str, Any], rows: List[Dict[str, Any]],
                merged: str, g: _Geometry, work: str) -> Dict[str, Any]:
    """Compare every row with its re-cut; one field at a time."""
    from .stream_dataset import _stack_for

    cutter = _Cutter(g, work)
    results: List[Dict[str, Any]] = []
    by_field: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_field.setdefault(r.get("_stem") or _field_stem(r), []).append(i)

    stored_hash: Dict[int, bytes] = {}
    named_hash: Dict[int, bytes] = {}
    named_hash_last: Dict[int, bytes] = {}
    status: Dict[int, Tuple[str, str]] = {}

    bounding_box = g.bounding_box
    notes: List[str] = []
    if bounding_box is None:
        bounding_box = _calibrate(rows, by_field, merged, cutter, notes)
        g.bounding_box = bounding_box

    fields_used: List[str] = []
    for stem, idxs in sorted(by_field.items()):
        path = _stack_for(merged, stem)
        reason = "no merged stack for this field" if not path else ""
        found = os.path.splitext(os.path.basename(path))[0] if path else stem
        for i in idxs:
            rows[i]["_found"] = found
        if path:
            reason = cutter.open(path) or ""
            if reason:
                reason = f"unreadable: {reason}"
        for i in idxs:
            r = rows[i]
            if not r["_stored"]:
                status[i] = (CROP_MISSING, "stored crop file not found")
                continue
            sh = _read_stored(r["_stored"])
            if sh is None:
                status[i] = (CROP_MISSING, "stored crop unreadable")
                continue
            stored_hash[i] = _digest(sh)
            if reason:
                status[i] = (SOURCE_MISSING, reason)
                continue
            fields_used.append(os.path.splitext(os.path.basename(path))[0])
            if r["_label"] is None:
                status[i] = (SOURCE_MISSING, "row names no object")
                continue
            try:
                crop = cutter.cut(r["_label"], bounding_box)
            except Exception as error:                       # noqa: BLE001
                status[i] = (SOURCE_MISSING, f"{type(error).__name__}: {error}")
                continue
            if crop is None:
                status[i] = (SOURCE_MISSING, "object absent from its mask")
                continue
            named_hash[i] = _digest(crop)
            if named_hash[i] == stored_hash[i]:
                status[i] = (MATCH, "")
                continue
            status[i] = (MISMATCH, "")
            try:
                plane = cutter.plane_index()
                if plane != cutter.field.shape[2] - 1:
                    other = cutter.cut(r["_label"], bounding_box, last_plane=True)
                    if other is not None:
                        named_hash_last[i] = _digest(other)
            except Exception:                                # noqa: BLE001
                pass

    # file_name is the reliable side: it was made from the crop actually
    # written, while the identity columns came from the selection. Re-cut the
    # object the file name says and confirm it.
    truth: Dict[int, str] = {}
    by_file: Dict[str, List[Tuple[int, int]]] = {}
    for i, (st, _why) in status.items():
        if st != MISMATCH:
            continue
        base = os.path.splitext(str(rows[i].get("file_name")
                                    or os.path.basename(rows[i]["_stored"])))[0]
        fstem, _, lab = base.rpartition("_")
        if fstem and lab.isdigit():
            by_file.setdefault(fstem, []).append((i, int(lab)))
    for fstem, items in sorted(by_file.items()):
        path = _stack_for(merged, fstem)
        if not path or cutter.open(path):
            continue
        for i, lab in items:
            try:
                crop = cutter.cut(lab, bounding_box)
            except Exception:                                # noqa: BLE001
                crop = None
            if crop is not None and _digest(crop) == stored_hash[i]:
                truth[i] = f"{fstem}_o{lab}"

    wanted: Dict[bytes, List[str]] = {}
    for i, (s, _why) in status.items():
        if (s == MISMATCH and i not in truth
                and named_hash_last.get(i) != stored_hash.get(i)):
            wanted.setdefault(stored_hash[i], [])
    if wanted:
        _scan_for(wanted, merged, cutter, bounding_box, sorted(set(fields_used)))

    # who is named by which row (to express a shift as a row offset)
    position = {(r.get("_found"), r["_label"]): n for n, r in enumerate(rows)}
    out_rows: List[Dict[str, Any]] = []
    counts = {MATCH: 0, MISMATCH: 0, SOURCE_MISSING: 0, CROP_MISSING: 0}
    repair: List[Dict[str, Any]] = []
    stored_set = set(stored_hash.values())
    for i, r in enumerate(rows):
        st, why = status.get(i, (SOURCE_MISSING, "not examined"))
        item: Dict[str, Any] = {"row": i + 1, "rowid": r.get("_rowid"),
                                "object": _object_name(r), "status": st,
                                "stored": r["_stored"]}
        if why:
            item["why"] = why
        if st == MISMATCH:
            if named_hash_last.get(i) == stored_hash[i]:
                item["wrong_plane"] = True
                item["why"] = "crop was cut from the last plane, not the mask plane"
            else:
                owners = [truth[i]] if i in truth else \
                    wanted.get(stored_hash[i], [])
                if i in truth:
                    item["file_name_confirmed"] = True
                if len(owners) == 1:
                    item["shifted_to"] = owners[0]
                elif owners:
                    item["candidates"] = owners
                if owners:
                    first = owners[0]
                    # an owner named by a row of this table gives a row offset
                    stem_o, _, lab_o = first.rpartition("_o")
                    pos = position.get((stem_o, int(lab_o)))
                    item["shift"] = (pos - i) if pos is not None and len(owners) == 1 \
                        else ("beyond the table" if len(owners) == 1 else "ambiguous")
                else:
                    item["why"] = "matches no object in the merged fields"
                if len(owners) == 1:
                    repair.append({
                        "row": i + 1, "rowid": r.get("_rowid"),
                        "named": _object_name(r),
                        "correct_object": owners[0],
                        "file_name": r.get("file_name"),
                        "basis": ("file_name, confirmed by re-cut" if i in truth
                                  else "re-cut search of the merged fields")})
        counts[st] += 1
        out_rows.append(item)

    if rows and counts[MATCH] == 0 and not truth and counts[MISMATCH]:
        notes.append(
            "NO crop could be reproduced, not even the file_name object: the "
            "cut geometry (channels, size, masked/box, normalisation) probably "
            "differs from what was given, e.g. a Measure-made set. These "
            "mismatches are NOT evidence of shifted rows; pass --settings or "
            "the geometry flags.")
    runs = _runs(out_rows)
    for run in runs:
        # the named object at the start of a forward shift has no crop at all
        h = named_hash.get(run["first"] - 1)
        run["named_object_has_a_crop"] = bool(h in stored_set) if h else None
    report = {
        "kind": entry["kind"], "set": entry["name"],
        "location": entry.get("db", entry.get("folder", "")),
        "rows": len(rows), "match": counts[MATCH], "mismatch": counts[MISMATCH],
        "source_missing": counts[SOURCE_MISSING],
        "crop_missing": counts[CROP_MISSING],
        "geometry": g.describe(), "shift_runs": runs,
        "repair_mapping": repair,
        # a later repair writes ONLY into this copy; the audit writes nothing
        "repair_plan": {"copy_name": f"{entry['name']}_fixed_1095",
                        "originals_touched": False,
                        "rows_to_correct": len(repair),
                        "rows_unresolved": counts[MISMATCH] - len(repair)},
        "row_detail": out_rows, "notes": notes,
    }
    return report


def _calibrate(rows, by_field, merged, cutter, notes) -> bool:
    """Choose bounding box vs masked from the first resolvable rows."""
    from .stream_dataset import _stack_for

    score = {True: 0, False: 0}
    seen = 0
    for stem, idxs in sorted(by_field.items()):
        path = _stack_for(merged, stem)
        if not path or cutter.open(path):
            continue
        for i in idxs:
            r = rows[i]
            if not r["_stored"] or r["_label"] is None:
                continue
            sh = _read_stored(r["_stored"])
            if sh is None:
                continue
            for bb in (True, False):
                try:
                    crop = cutter.cut(r["_label"], bb)
                except Exception:                            # noqa: BLE001
                    crop = None
                if crop is not None and _digest(crop) == _digest(sh):
                    score[bb] += 1
            seen += 1
            if seen >= 20:
                break
        if seen >= 20:
            break
    choice = score[False] > score[True]
    bounding_box = not choice
    notes.append(f"bounding_box not given: calibrated on {seen} rows "
                 f"(box {score[True]}, masked {score[False]}) -> "
                 f"{'bounding box' if bounding_box else 'masked'}")
    return bounding_box


def audit_project(root: str, *, merged: Optional[str] = None,
                  options: Optional[Mapping[str, Any]] = None
                  ) -> Dict[str, Any]:
    """Audit every set found under ``root``.

    :param root: the folder searched for annotation and training sets.
    :returns: ``{"root", "sets": [...]}``; ``sets`` is empty when none exist.
    """
    sets = [audit_set(e, merged=merged, options=options)
            for e in find_sets(root)]
    return {"root": os.path.abspath(str(root)), "sets": sets}


# ------------------------------------------------------------------ the CLI

def render_text(result: Mapping[str, Any], limit: int = 10) -> str:
    """A human-readable report.

    :param result: what :func:`audit_project` returned.
    """
    lines = [f"audit of {result['root']}"]
    if not result["sets"]:
        lines.append("  no annotation or training sets found")
    for s in result["sets"]:
        lines.append(f"- {s['kind']} set {s['set']} ({s['location']})")
        lines.append(f"    rows {s['rows']}: match {s['match']}, mismatch "
                     f"{s['mismatch']}, source missing {s['source_missing']}, "
                     f"crop missing {s['crop_missing']}")
        for note in s["notes"]:
            lines.append(f"    note: {note}")
        for run in s["shift_runs"]:
            tail = "" if run.get("named_object_has_a_crop") is not False else \
                " (that object has no crop in the set)"
            lines.append(f"    {run['text']}{tail}")
        if s["repair_mapping"]:
            lines.append(f"    proposed repair (row -> object its crop shows), "
                         f"{len(s['repair_mapping'])} rows:")
            for m in s["repair_mapping"][:limit]:
                lines.append(f"      row {m['row']}: {m['named']} -> "
                             f"{m['correct_object']}")
            if len(s["repair_mapping"]) > limit:
                lines.append(f"      ... {len(s['repair_mapping']) - limit} more "
                             f"(use --json)")
    return "\n".join(lines)


def _parse_mask_dims(items: Optional[Iterable[str]]) -> Optional[Dict[str, int]]:
    """``cell=3 nucleus=4`` -> dict."""
    if not items:
        return None
    out = {}
    for item in items:
        name, _, value = str(item).partition("=")
        out[name.strip()] = int(value)
    return out


def build_parser() -> argparse.ArgumentParser:
    """The ``spacr audit-annotations`` parser."""
    p = argparse.ArgumentParser(
        prog="spacr audit-annotations",
        description="Read-only audit: does every annotation/training crop "
                    "show the object its table row names? (item 1096)")
    p.add_argument("path", help="a project folder, a set folder, or a "
                                "measurement database")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("--merged", help="merged-field folder (default "
                                    "<project>/merged)")
    p.add_argument("--settings", help="the settings file the set was made with")
    p.add_argument("--channels", type=int, nargs="+", help="channel_arrays")
    p.add_argument("--png-size", type=int, nargs=2)
    p.add_argument("--masked", action="store_true",
                   help="crops were masked, not bounding boxes (default: "
                        "calibrated from the first rows)")
    p.add_argument("--bounding-box", action="store_true",
                   help="crops were bounding boxes")
    p.add_argument("--mask-dims", nargs="+", metavar="OBJ=PLANE")
    p.add_argument("--object", default=None, help="object type (default cell)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the audit; exit 0 when every row matches (or no set), 1 otherwise."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    args = build_parser().parse_args(argv)
    options: Dict[str, Any] = {}
    if args.settings:
        from .cli import load_settings_file

        options.update(load_settings_file(args.settings))
    if args.channels:
        options["channel_arrays"] = args.channels
    if args.png_size:
        options["png_size"] = args.png_size
    if args.masked:
        options["bounding_box"] = False
    if args.bounding_box:
        options["bounding_box"] = True
    elif not args.masked and "bounding_box" not in options:
        options["bounding_box"] = None
    md = _parse_mask_dims(args.mask_dims)
    if md:
        options["mask_dims"] = md
    if args.object:
        options["object_array"] = args.object
    result = audit_project(args.path, merged=args.merged, options=options)
    if args.json:
        json.dump(result, sys.stdout, indent=1, default=str)
        sys.stdout.write("\n")
    else:
        print(render_text(result))
    bad = any(s["mismatch"] or s["source_missing"] or s["crop_missing"]
              for s in result["sets"])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
