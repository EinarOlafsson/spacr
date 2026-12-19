"""The outputs one well of a run owns, and how to list or clear them (item 1094).

PUBLIC API, re-exported as :func:`spacr.store.well_outputs` and
:func:`spacr.store.drop_well_outputs`. It answers the same on the old split
layout (masks in ``<dst>/<well>/phenotype_masks[_raw]``) and on the one-store
layout of item 1077 (labels as label sets of ``<dst>/fov.ome.zarr``), so a
launcher or a resume check never needs to know which one a run used.

Kinds and their locations
-------------------------
``masks``
    Labels. A location is a **path**: the well's mask folder (old layout:
    ``site-<n>.npz`` files and/or a labels-only plate store) or the plate
    store ``<dst>/fov.ome.zarr`` (when it holds committed label sets of the well).
``sbs_cells``
    The SBS cell table. A location is a **store table name**: ``sbs_cells``.
``decode``
    The sequencing read tables: ``reads``, ``barcodes``, ``merge``.
``ph_tables``
    The ``ph_tables`` phase tables ``cell``, ``nucleus``, ``cytoplasm``,
    ``cell_wide``, ``image`` and the aggregate tables of item 1078 (store
    names ``funnel_*``, ``cells_*``, ``guides_*``, ``genes_*``) that hold
    parts of this well. Locations are **store table names**.
``crops``
    The well's crop folders (**paths**, ``crop.ome.zarr/plate=P/well=W`` or
    the older ``crops/plate=P/well=W.zarr``) and the ``crop_index`` store
    table (a **table name**) when it has rows of the well.

Store tables live in the run's store ``<dst>/measurements`` (the store of
``<dst>/measurements.db``); a table counts when it has a part of this exact
plate and well. Whole-plate tables (partition ``_all_``) are never the
well's.
"""
from __future__ import annotations

import json
import os
import shutil
from .project_layout import well_dir as _well_dir
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

__all__ = ["well_outputs", "drop_well_outputs", "WELL_OUTPUT_KINDS"]

WELL_OUTPUT_KINDS = ("masks", "sbs_cells", "decode", "ph_tables", "crops")

_MASK_FOLDERS = ("phenotype_masks", "phenotype_masks_raw")
_DECODE = ("reads", "barcodes", "merge")
_PH = ("cell", "nucleus", "cytoplasm", "cell_wide", "image")
_PH_PREFIXES = ("funnel_", "cells_", "guides_", "genes_")
_CROP_TABLE = "crop_index"


def _project(dst: str) -> str:
    """The store project of output folder ``dst``."""
    from .ops_store import _store_project
    from .ports import run_db_path

    return _store_project(run_db_path(dst))


def _kind_of_table(name: str) -> Optional[str]:
    """The well output kind a stored table belongs to; None for other tables."""
    if name == "sbs_cells":
        return "sbs_cells"
    if name in _DECODE:
        return "decode"
    if name in _PH or name.startswith(_PH_PREFIXES):
        return "ph_tables"
    if name == _CROP_TABLE:
        return "crops"
    return None


def _well_tables(project: str, plate: str, well: str) -> Dict[str, str]:
    """``{store table: kind}`` of the tables with a part of this plate and well."""
    from .ops_store import _open
    from .store import _DATA_KINDS

    if not os.path.isdir(project):
        return {}
    opened = _open(project)
    if opened is None:
        return {}
    try:
        names = {str(f["table_name"]) for f in opened._files
                 if f["kind"] in _DATA_KINDS and str(f["plate"]) == str(plate)
                 and str(f["well"]) == str(well)}
    finally:
        opened.close()
    found = {}
    for name in sorted(names):
        kind = _kind_of_table(name)
        if kind:
            found[name] = kind
    return found


def _plate_label_fields(dst: str, well: str) -> Dict[int, str]:
    """The fields of ``well`` whose masks the plate store holds: field labels (item 1138) or item 1077 label sets."""
    from .ops_field_store import (SET_SUFFIX, committed_label_fields, field_label_fields,
                                  plate_store_path)

    store = plate_store_path(dst)
    out: Dict[int, str] = dict(field_label_fields(store, well))
    for set_name in SET_SUFFIX:
        out.update(committed_label_fields(store, well, set_name))
    return out


def _mask_locations(dst: str, plate: str, well: str) -> List[str]:
    """Where the masks of ``well`` are kept."""
    from .ops_engine import _ph_committed_fields
    from .ops_field_store import plate_store_path

    found = []
    for name in _MASK_FOLDERS:
        folder = os.path.join(_well_dir(dst, str(well)), name)
        if not os.path.isdir(folder):
            continue
        npz = any(f.startswith("site-") and f.endswith(".npz") for f in os.listdir(folder))
        if npz or _ph_committed_fields(folder, plate, well):
            found.append(folder)
    if _plate_label_fields(dst, well):
        found.append(plate_store_path(dst))
    return found


def _crop_locations(dst: str, plate: str, well: str) -> List[str]:
    """Where the crops of ``well`` are kept."""
    from .crop_store import _CROP_ROOTS
    from .store import _encoded

    return [p for p in (os.path.join(dst, root, f"plate={_encoded(plate)}",
                                     f"well={_encoded(well)}{suffix}")
                        for root, suffix in _CROP_ROOTS) if os.path.exists(p)]


def _check_kind(kind: str) -> None:
    """Refuse an unknown well output kind."""
    if kind not in WELL_OUTPUT_KINDS:
        raise ValueError(f"unknown well output kind {kind!r}; "
                         f"use one of {', '.join(WELL_OUTPUT_KINDS)}")


def well_outputs(dst: str, plate: str, well: str,
                 kind: Optional[str] = None, *,
                 store: Optional[str] = None) -> List[Tuple[str, str]]:
    """Every output one well of a run holds, as ``(kind, location)``.

    :param dst: the run folder (``dst_root``); crops are looked for here.
    :param plate: the plate name.
    :param well: the well name.
    :param kind: one of ``masks``, ``sbs_cells``, ``decode``, ``ph_tables``,
        ``crops``; None lists them all (see the module docstring for what each
        covers and whether its location is a path or a store table name).
    :param store: the store folder holding the tables, when it is not
        ``<dst>/measurements`` (a custom location).
    :returns: the pairs, in kind order then location order; empty when the
        well holds none. Read only: nothing is created.
    :raises ValueError: ``kind`` is not one of the kinds.
    """
    if kind is not None:
        _check_kind(kind)
    dst, plate, well = os.path.abspath(os.fspath(dst)), str(plate), str(well)
    tables = _well_tables(os.fspath(store) if store else _project(dst), plate, well)
    out: List[Tuple[str, str]] = []
    for name in WELL_OUTPUT_KINDS:
        if kind not in (None, name):
            continue
        if name == "masks":
            out += [(name, p) for p in _mask_locations(dst, plate, well)]
        elif name == "crops":
            out += [(name, p) for p in _crop_locations(dst, plate, well)]
            out += [(name, t) for t, k in tables.items() if k == name]
        else:
            out += [(name, t) for t, k in tables.items() if k == name]
    return out


def drop_well_outputs(dst: str, plate: str, well: str, kind: str,
                      only: Optional[Sequence[str]] = None) -> List[str]:
    """Remove one kind of output of one well, leaving every other well and kind.

    Safe while another process writes other wells: store tables are removed
    under the store register lock (:func:`spacr.store._register_lock`, only
    this well's parts), plate-store labels under the ledger lock
    (:func:`spacr.image_store._ledger_lock`; only this well's label sets are
    taken out of the ledger and the field images and other wells are kept),
    and folders belong to the well alone.

    :param kind: as in :func:`well_outputs`.
    :param only: when given, remove only these locations of the kind (store
        table names or paths). The ``ph_tables`` phase passes its own tables,
        so the aggregate tables of item 1078 (``cells_*`` and the others),
        which the phase reads its genotypes from, are kept (item 1125).
    :param dst: the run output folder.
    :param plate: the plate.
    :param well: the well.
    :returns: the locations removed (paths or table names), as listed.
    :raises ValueError: ``kind`` is not one of the kinds.
    """
    _check_kind(kind)
    dst, plate, well = os.path.abspath(os.fspath(dst)), str(plate), str(well)
    held = well_outputs(dst, plate, well, kind)
    if only is not None:
        keep = {str(loc) for loc in only}
        held = [(k, loc) for k, loc in held if loc in keep]
    tables = [loc for _, loc in held if not os.path.isabs(loc)]
    if tables:
        from .store import _drop_tables

        _drop_tables(_project(dst), tables, plate=plate, wells=[well])
    for _, loc in held:
        if not os.path.isabs(loc):
            continue
        if kind == "masks" and os.path.basename(loc) == "fov.ome.zarr":
            _drop_plate_labels(loc, well)
        elif os.path.isdir(loc):
            shutil.rmtree(loc, ignore_errors=True)
        elif os.path.exists(loc):
            os.remove(loc)
    return [loc for _, loc in held]


def _drop_plate_labels(store: str, well: str) -> None:
    """Take every label set of ``well`` out of a plate store, under its ledger lock."""
    from .image_store import _ledger_lock

    ledger = os.path.join(store, "spacr_commits.jsonl")
    with _ledger_lock(store):
        latest: Dict[str, Dict[str, Any]] = {}
        with open(ledger, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    latest[str(record["key"])] = record
        lines = []
        for key, record in latest.items():
            sets = record.get("label_sets") or {}
            if str(record.get("well")) != well or not sets:
                continue
            gone = {str(n) for entry in sets.values() for n in entry.get("labels", ())}
            for name in gone:
                shutil.rmtree(os.path.join(store, key, "labels", name), ignore_errors=True)
            kept = [str(n) for n in record.get("labels", []) if str(n) not in gone]
            _set_label_list(os.path.join(store, key, "labels", "zarr.json"), kept)
            entry = {k: v for k, v in record.items() if k not in ("labels", "label_sets")}
            entry["labels"] = kept
            lines.append(json.dumps(entry, sort_keys=True) + "\n")
        if lines:
            with open(ledger, "a", encoding="utf-8") as handle:
                handle.writelines(lines)
                handle.flush()
                os.fsync(handle.fileno())


def _set_label_list(path: str, names: Sequence[str]) -> None:
    """Rewrite the ``ome.labels`` list of a field ``labels`` group."""
    try:
        with open(path, encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return
    meta.setdefault("attributes", {}).setdefault("ome", {})["labels"] = list(names)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle)
    os.replace(tmp, path)
