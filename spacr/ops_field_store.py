"""The phenotype field store of an OPS plate: where masks live and how they are read (item 1077, S2).

One plate can hold its phenotype masks in two layouts, detected per well
from what is on disk, so a plate started on the old layout keeps working:

``split``
    the layout before item 1077: ``<run>/<well>/phenotype_masks/`` holding
    ``site-<n>.npz`` files and/or a labels-only plate store
    ``<plate>.ome.zarr`` of that well.
``plate``
    one ``<run>/fov.ome.zarr`` for the whole plate. Masks are label sets
    in the ledger (``final``; ``uncorrected`` for the flat-map pre-pass,
    whose label names carry the suffix ``_uncorrected``).

The plate layout is written by the ph_segment builder (S3); this module
holds the locators and readers both layouts share. The layout a run
*writes* is read through :func:`ph_store_layout`, which is ``split`` until
the setting ``ops_ph_store_layout`` exists and says otherwise.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

SPLIT = "split"
PLATE = "plate"

#: The plate store layout name kept in the store root attributes.
STORE_LAYOUT = "ops_plate"

#: Label sets of the plate store and the suffix their label names carry.
SET_FINAL = "final"
SET_UNCORRECTED = "uncorrected"
SET_SUFFIX = {SET_FINAL: "", SET_UNCORRECTED: "_uncorrected"}

#: The mask folder of the split layout to the label set of the plate layout.
FOLDER_SET = {"phenotype_masks": SET_FINAL, "phenotype_masks_raw": SET_UNCORRECTED}

#: OPS label names to the Make Masks role they stand for (root attribute ``label_roles``).
LABEL_ROLES = {"nuclei": "nucleus", "cells": "cell", "cytoplasm": "cytoplasm",
               "pathogens": "pathogen"}

_LEDGER = "spacr_commits.jsonl"
_LEDGER_CACHE: Dict[str, Any] = {}
_STORE_NAME = "fov.ome.zarr"


def ph_store_layout(settings: Mapping[str, Any]) -> str:
    """The layout a run writes: ``'split'`` unless ``ops_ph_store_layout`` is ``'plate'``.

    The one reader of the setting. ``ops_ph_image_format='npz'`` forces
    ``split``; a key that is absent (older settings) is ``split``.

    :param settings: read for ``ops_ph_store_layout`` and ``ops_ph_image_format``.
    :returns: ``'split'`` or ``'plate'``.
    :raises ValueError: the setting is neither ``plate`` nor ``split``.
    """
    value = str(settings.get("ops_ph_store_layout") or SPLIT).strip().lower()
    if value not in (SPLIT, PLATE):
        raise ValueError(f"ops_ph_store_layout must be plate or split; got {value}")
    if str(settings.get("ops_ph_image_format") or "ome-zarr").strip().lower() == "npz":
        return SPLIT
    return value


def plate_store_path(destination: str) -> str:
    """The plate store of a run folder: ``<destination>/fov.ome.zarr``.

    :param destination: the run folder.
    :returns: the store path.
    """
    return os.path.join(destination, _STORE_NAME)


def stored_label_name(name: str, set_name: str = SET_FINAL) -> str:
    """The name a label has in the store: ``nuclei`` in set ``uncorrected`` is ``nuclei_uncorrected``.

    :param name: the plain label name.
    :param set_name: the label set.
    :returns: the name stored in the plate store.
    """
    return f"{name}{SET_SUFFIX[set_name]}"


def plain_label_name(stored: str, set_name: str = SET_FINAL) -> str:
    """The inverse of :func:`stored_label_name`.

    :param stored: the name stored in the plate store.
    :param set_name: the label set.
    :returns: the plain label name.
    """
    suffix = SET_SUFFIX[set_name]
    return stored[:-len(suffix)] if suffix and stored.endswith(suffix) else stored


def label_roles(store: Optional[str] = None) -> Dict[str, str]:
    """The ``{OPS name: role}`` map: the store root attribute when it has one, else :data:`LABEL_ROLES`.

    :param store: the plate store folder, or None for the default map.
    :returns: OPS label name to role.
    """
    attrs = _root_attrs(store) if store else {}
    stored = attrs.get("label_roles")
    return dict(stored) if isinstance(stored, dict) and stored else dict(LABEL_ROLES)


def _root_attrs(store: str) -> Dict[str, Any]:
    """The spaCR attributes of ``store``; empty when it has none or cannot be read."""
    try:
        with open(os.path.join(store, "zarr.json"), encoding="utf-8") as handle:
            return dict((json.load(handle).get("attributes") or {}).get("spacr") or {})
    except (OSError, ValueError):
        return {}


def _ledger(store: str) -> Dict[str, Dict[str, Any]]:
    """``{key: last ledger entry}`` of a plate store; empty when it has no ledger."""
    path = os.path.join(store, _LEDGER)
    try:
        info = os.stat(path)
    except OSError:
        return {}
    stamp = (info.st_mtime_ns, info.st_size)
    cached = _LEDGER_CACHE.get(path)
    if cached and cached[0] == stamp:
        return cached[1]
    entries: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    record = json.loads(line)
                except ValueError:  # a line still being written
                    continue
                entries[str(record["key"])] = record
    if len(_LEDGER_CACHE) > 8:
        _LEDGER_CACHE.clear()
    _LEDGER_CACHE[path] = (stamp, entries)
    return entries


def committed_label_fields(store: str, well: str, set_name: str = SET_FINAL,
                           options_digest: Optional[str] = None,
                           names: Optional[Sequence[str]] = None) -> Dict[int, str]:
    """Fields of ``well`` whose label set ``set_name`` is committed and complete.

    A field counts when its ledger entry has ``label_sets[set_name]``, that
    set's ``options_digest`` equals ``options_digest`` (when given) and every
    label group of the set (or of ``names``, plain names) has a ``zarr.json``.

    :param store: the plate store folder.
    :param well: the well name.
    :param set_name: the label set.
    :param options_digest: required ``options_digest`` of the set; any when None.
    :param names: plain label names that must be present; the set's own when None.
    :returns: field number to the field group path in the plate store.
    """
    from .image_store import field_key

    found: Dict[int, str] = {}
    for record in _ledger(store).values():
        if str(record.get("well")) != str(well):
            continue
        entry = (record.get("label_sets") or {}).get(set_name)
        if not entry:
            continue
        if options_digest is not None and entry.get("options_digest") != options_digest:
            continue
        site = int(record["field"])
        path = os.path.join(store, field_key(well, site))
        wanted = (list(entry.get("labels", ())) if names is None else
                  [stored_label_name(n, set_name) for n in names])
        if all(os.path.isfile(os.path.join(path, "labels", n, leaf, "zarr.json"))
               for n in wanted for leaf in ("", "0")):
            found[site] = path
    return found


def detect_layout(destination: str, plate: str, well: str, settings: Mapping[str, Any],
                  mask_folder: str = "phenotype_masks") -> Optional[str]:
    """The layout a well's masks are in, from what is on disk.

    ``split`` when the well folder holds masks (finished wells are never
    rewritten, so they win); else ``plate`` when the plate store has a
    committed label set for the well; else None. When both exist the layout
    chosen by the settings (:func:`ph_store_layout`) is used.

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param settings: the OPS settings of the run.
    :param mask_folder: the well subfolder of the masks (``phenotype_masks``
        or ``phenotype_masks_raw``).
    :returns: ``'split'``, ``'plate'`` or None when the well has no masks.
    """
    split = _split_paths(destination, plate, well, settings, mask_folder)
    plate_found = committed_label_fields(plate_store_path(destination), well,
                                         FOLDER_SET.get(mask_folder, SET_FINAL))
    if split and plate_found:
        return ph_store_layout(settings)
    if split:
        return SPLIT
    if plate_found:
        return PLATE
    return None


def _split_paths(destination: str, plate: str, well: str, settings: Mapping[str, Any],
                 mask_folder: str) -> Dict[int, str]:
    """The old per-well locator (before item 1077), unchanged."""
    from .ops_engine import _ph_committed_fields, _ph_image_format

    folder = os.path.join(destination, str(well), mask_folder)
    legacy = {}
    if os.path.isdir(folder):
        legacy = {int(name[5:-4]): os.path.join(folder, name)
                  for name in os.listdir(folder)
                  if re.fullmatch(r"site-\d+\.npz", name)}
    native = _ph_committed_fields(folder, plate, well)
    return ({**legacy, **native} if _ph_image_format(settings) == "ome-zarr"
            else {**native, **legacy})


def mask_paths(destination: str, plate: str, well: str, settings: Mapping[str, Any],
               mask_folder: str = "phenotype_masks") -> Dict[int, str]:
    """Available phenotype masks of one well, whichever layout holds them.

    The old layout answers exactly as before item 1077. A well with no
    old-layout masks but committed plate-store labels answers with the field
    groups of ``<destination>/fov.ome.zarr`` (set ``final``, or
    ``uncorrected`` for ``mask_folder='phenotype_masks_raw'``).

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param settings: read for ``ops_ph_image_format`` and ``ops_ph_store_layout``.
    :param mask_folder: the well subfolder of the masks.
    :returns: site to NPZ file or committed OME-Zarr field group.
    """
    layout = detect_layout(destination, plate, well, settings, mask_folder)
    if layout == PLATE:
        return committed_label_fields(plate_store_path(destination), well,
                                      FOLDER_SET.get(mask_folder, SET_FINAL))
    return _split_paths(destination, plate, well, settings, mask_folder)


def _field_store(path: str) -> Tuple[str, str]:
    """``(store root, ledger key)`` of a plate-store field group path ``<store>/<row>/<col>/<field>``."""
    parts = os.path.normpath(path).split(os.sep)
    return os.sep.join(parts[:-3]) or os.sep, "/".join(parts[-3:])


def read_ph_masks(path: str, set_name: str = SET_FINAL,
                  names: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Read the masks of one field, from an NPZ bundle or a store field group.

    :param path: what :func:`mask_paths` returned.
    :param set_name: the label set (plate layout only; an old-layout field
        has one set, whatever its name).
    :param names: the plain label names wanted (``'nuclei'``, ``'cells'``,
        roles); all of the set when None. A name the field lacks is left out.
    :returns: plain label name to array, dtype and values preserved.
    """
    names = None if names is None else [str(n) for n in names]
    if os.path.isfile(path):
        with np.load(path, allow_pickle=False) as saved:
            return {name: saved[name] for name in saved.files
                    if names is None or name in names}
    from .image_store import read_labels

    labels = os.path.join(path, "labels")
    store, key = _field_store(path)
    entry = (_ledger(store).get(key) or {}).get("label_sets")
    if entry:
        stored = [str(n) for n in (entry.get(set_name) or {}).get("labels", ())]
    else:  # a store with no label sets: the old layout
        stored = sorted(n for n in os.listdir(labels)
                        if os.path.isfile(os.path.join(labels, n, "zarr.json")))
    out = {}
    for name in sorted(stored):
        plain = plain_label_name(name, set_name) if entry else name
        if names is not None and plain not in names:
            continue
        if os.path.isfile(os.path.join(labels, name, "zarr.json")):
            out[plain] = read_labels(path, name)
    return out


def set_options_marker(writer: Any, set_name: str, well: str,
                       options: Mapping[str, Any]) -> None:
    """Record a well's segmentation options in the store root attributes.

    Stored at ``spacr.label_sets.<set>.wells.<well>.options`` (replacing the
    ``part_options.json`` sidecar), with ``layout`` and ``label_roles``. A
    different value for a marker already stored is refused, which is the
    marker semantics of the sidecar.

    :param writer: a :class:`spacr.image_store.PlateWriter`.
    :param set_name: the label set.
    :param well: the well name.
    :param options: the segmentation options, JSON values.
    :raises ValueError: the store holds other options for this set and well.
    """
    from .image_store import _ledger_lock

    wanted = json.loads(json.dumps(dict(options), default=str, sort_keys=True))
    with _ledger_lock(writer.path):
        group = writer.zarr.open_group(str(writer.path), mode="a", zarr_format=3)
        stored = json.loads(json.dumps(dict(group.attrs.get("spacr") or {})))
        node = stored.setdefault("label_sets", {}).setdefault(
            set_name, {}).setdefault("wells", {}).setdefault(str(well), {})
        if "options" in node and node["options"] != wanted:
            raise ValueError(f"{writer.path}: options of {set_name}/{well} differ from "
                             f"the stored ones; write to a new store")
        node["options"] = wanted
        stored["layout"] = STORE_LAYOUT
        stored.setdefault("label_roles", dict(LABEL_ROLES))
        group.attrs.update({"spacr": stored})


def read_options_marker(store: str, set_name: str, well: str) -> Optional[Dict[str, Any]]:
    """The options :func:`set_options_marker` stored for a set and well, or None.

    :param store: the plate store folder.
    :param set_name: the label set.
    :param well: the well name.
    :returns: the stored options, or None.
    """
    node = ((_root_attrs(store).get("label_sets") or {}).get(set_name) or {})
    options = ((node.get("wells") or {}).get(str(well)) or {}).get("options")
    return dict(options) if isinstance(options, dict) else None


def set_provenance(writer: Any, set_name: str, well: str,
                   provenance: Mapping[str, Any]) -> None:
    """Record how a well's masks were made, in the store root attributes (item 1077 S9).

    Stored at ``spacr.label_sets.<set>.wells.<well>.provenance`` beside the
    options marker: ``cellpose_models`` (role to weights md5 and mask
    settings digest), ``software``, ``gpu_deterministic`` and
    ``segment_flatfield_md5``. The same dict goes to ``ops_report.json``;
    the store copy lets the weights guard work when the report is gone.
    Unlike the options marker it is replaced, not refused: a re-run with
    other weights is the guard's business, not the store's.

    :param writer: a :class:`spacr.image_store.PlateWriter`.
    :param set_name: the label set, such as ``final``.
    :param well: the well the masks belong to.
    :param provenance: the provenance dict to store.
    """
    from .image_store import _ledger_lock

    value = json.loads(json.dumps(dict(provenance), default=str, sort_keys=True))
    with _ledger_lock(writer.path):
        group = writer.zarr.open_group(str(writer.path), mode="a", zarr_format=3)
        stored = json.loads(json.dumps(dict(group.attrs.get("spacr") or {})))
        node = stored.setdefault("label_sets", {}).setdefault(
            set_name, {}).setdefault("wells", {}).setdefault(str(well), {})
        node["provenance"] = value
        group.attrs.update({"spacr": stored})


def read_provenance(store: str, set_name: str = SET_FINAL,
                    well: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """The provenance :func:`set_provenance` stored, ``{well: provenance}``.

    :param well: one well, or every well of the set when None.
    :param store: the plate store path.
    """
    node = ((_root_attrs(store).get("label_sets") or {}).get(set_name) or {}).get("wells") or {}
    return {str(w): dict(v["provenance"]) for w, v in node.items()
            if isinstance(v.get("provenance"), dict) and (well is None or str(w) == str(well))}


def _ph_frame_stack(frame: np.ndarray, entry: Mapping[str, Any], channels: Sequence[str],
                    secondary: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """The ``(H, W, C)`` float32 segmentation stack of a field frame already in memory.

    The pure part of ``_ph_stored_field`` (item 1077): ``frame`` is the
    channels of ``entry['source_channels']`` with z maximum-projected,
    ``(C, Y, X)`` (an unprojected ``(C, Z, Y, X)`` is projected here); the
    channels of the second acquisition are moved by their shift. Equal,
    value for value, to the stack ``_ph_read_field`` reads from tiles.
    """
    from .ops_engine import _ph_projected

    stored = [str(c) for c in entry.get("source_channels") or ()]
    moved: set = set()
    shift = (0, 0)
    if secondary and secondary.get("channels"):
        moved = {str(c).upper() for c in secondary["channels"]}
        shift = (int(secondary.get("dy") or 0), int(secondary.get("dx") or 0))
    planes = [frame[stored.index(c)] for c in channels]
    return _ph_projected(planes, list(channels), moved, shift)
