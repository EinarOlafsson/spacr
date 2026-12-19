"""The phenotype field store of an OPS plate: where masks live and how they are read (items 1077, 1138).

Every new run writes its phenotype masks INSIDE the image field, as Make
Masks does: ``<run>/fov.ome.zarr/<r>/<c>/<f>/labels/<class>`` (layout
``field``, item 1138), through the Make Masks label writer
(:func:`spacr.image_store.write_object_labels`), with Make Masks class
names (``nucleus``, ``cell``, ``nucleus_raw``, ``cell_raw``; extra objects
keep theirs), the compact label dtype and one shard per label image. The
``spacr`` attributes of the store root carry ``merged_layout``, the per-class
``cellpose_models`` and, per well, the segmentation options and provenance
(``ph_segment.wells.<well>``).

Older layouts stay readable, detected per field from what is on disk:

``split``
    the layout before item 1077: ``<run>/<well>/phenotype_masks/`` holding
    ``site-<n>.npz`` files and/or a labels-only plate store
    ``<plate>.ome.zarr`` of that well. ``site-<n>.npz`` is still written
    for ``ops_ph_image_format='npz'`` only. The raw flat-map pre-pass writes
    the labels-only store (``<well>/phenotype_masks_raw/<plate>.ome.zarr``,
    item 1223).
``plate``
    item 1077's opt-in layout: ``<run>/fov.ome.zarr`` with masks as label
    sets in the ledger (``final``; ``uncorrected`` with the suffix
    ``_uncorrected``). No longer written; the setting
    ``ops_ph_store_layout`` was retired at schema 1153.

Readers hand OPS names (``nuclei``, ``cells``, ...) whatever the layout
(:func:`read_ph_masks`), so no phase reader depends on which one holds a field.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from .project_layout import well_dir as _well_dir

SPLIT = "split"
PLATE = "plate"
FIELD = "field"

#: The plate store layout name kept in the store root attributes.
STORE_LAYOUT = "ops_plate"

#: Label sets of the plate store and the suffix their label names carry.
SET_FINAL = "final"
SET_UNCORRECTED = "uncorrected"
SET_SUFFIX = {SET_FINAL: "", SET_UNCORRECTED: "_uncorrected"}

#: The mask folder of the split layout to the label set of the plate layout.
FOLDER_SET = {"phenotype_masks": SET_FINAL, "phenotype_masks_raw": SET_UNCORRECTED}

#: OPS label names to the Make Masks role they stand for (root attribute ``label_roles``
#: of an item 1077 plate store; read only).
LABEL_ROLES = {"nuclei": "nucleus", "cells": "cell", "cytoplasm": "cytoplasm",
               "pathogens": "pathogen"}

#: The OPS mask name to the Make Masks class name it is stored under (item 1138).
#: Names not listed (``pathogen``, ``organelle``) are stored as they are.
LABEL_CLASSES = {"nuclei": "nucleus", "cells": "cell",
                 "nuclei_raw": "nucleus_raw", "cells_raw": "cell_raw"}

#: The OPS masks a field must hold to count as segmented.
REQUIRED_MASKS = ("nuclei", "cells")

#: The root ``spacr`` attribute holding the segmentation options and provenance of each well.
SEGMENT_ATTR = "ph_segment"

_LEDGER = "spacr_commits.jsonl"
_LEDGER_CACHE: Dict[str, Any] = {}
_STORE_NAME = "fov.ome.zarr"


def writes_field_store(settings: Mapping[str, Any]) -> bool:
    """Whether a run writes its phenotype fields and masks to ``fov.ome.zarr`` (item 1138).

    Always, except with the explicit legacy ``ops_ph_image_format='npz'``,
    which keeps ``site-<n>.npz`` files.

    :param settings: read for ``ops_ph_image_format``.
    :returns: True for the field store.
    """
    return str(settings.get("ops_ph_image_format") or "ome-zarr").strip().lower() != "npz"


def label_class(name: str) -> str:
    """The Make Masks class an OPS mask is stored under: ``nuclei`` -> ``nucleus`` (item 1138).

    :param name: the OPS mask name.
    :returns: the class name.
    """
    return LABEL_CLASSES.get(str(name), str(name))


def ops_mask_name(name: str) -> str:
    """The inverse of :func:`label_class`: ``cell_raw`` -> ``cells_raw``.

    :param name: the stored class name.
    :returns: the OPS mask name.
    """
    inverse = {v: k for k, v in LABEL_CLASSES.items()}
    return inverse.get(str(name), str(name))


def plate_store_path(destination: str) -> str:
    """The plate store of a run folder: ``<destination>/fov.ome.zarr``.

    :param destination: the run folder.
    :returns: the store path.
    """
    from .project_layout import Layout

    if Layout.of(destination).is_v2:
        return Layout.of(destination).image_store("fov")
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
                except ValueError:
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


def field_label_fields(store: str, well: str,
                       names: Sequence[str] = REQUIRED_MASKS) -> Dict[int, str]:
    """Fields of ``well`` whose masks are labels of the image field (layout ``field``, item 1138).

    A field counts when its image is committed and each of ``names`` has a
    label image renamed into place under its class name (the presence of
    ``labels/<class>/zarr.json`` and ``labels/<class>/0/zarr.json`` is the
    commit, as for Make Masks). Fields of an item 1077 label set are not
    listed here (:func:`committed_label_fields` lists them).

    :param store: the field store folder.
    :param well: the well name.
    :param names: the OPS mask names that must be present.
    :returns: field number to the field group path.
    """
    from .image_store import field_key

    found: Dict[int, str] = {}
    for record in _ledger(store).values():
        if str(record.get("well")) != str(well) or not record.get("image"):
            continue
        if record.get("label_sets"):
            continue
        site = int(record["field"])
        path = os.path.join(store, field_key(well, site))
        if holds_labels(path, names):
            found[site] = path
    return found


def detect_layout(destination: str, plate: str, well: str, settings: Mapping[str, Any],
                  mask_folder: str = "phenotype_masks") -> Optional[str]:
    """The layout a well's masks are in, from what is on disk.

    ``split`` when the well folder holds masks (finished wells are never
    rewritten, so they win); else ``plate`` when the plate store has a
    committed item 1077 label set for the well; else ``field`` when the
    field store holds the masks of the well as field labels (item 1138); else
    None.

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param settings: the OPS settings of the run.
    :param mask_folder: the well subfolder of the masks (``phenotype_masks``
        or ``phenotype_masks_raw``).
    :returns: ``'split'``, ``'plate'``, ``'field'`` or None when the well has no masks.
    """
    if _split_paths(destination, plate, well, settings, mask_folder):
        return SPLIT
    store = plate_store_path(destination)
    if committed_label_fields(store, well, FOLDER_SET.get(mask_folder, SET_FINAL)):
        return PLATE
    if mask_folder == "phenotype_masks" and field_label_fields(store, well):
        return FIELD
    return None


def _split_paths(destination: str, plate: str, well: str, settings: Mapping[str, Any],
                 mask_folder: str) -> Dict[int, str]:
    """The old per-well locator (before item 1077), where the well's relocation put it (item 1187d)."""
    from .ops_engine import _ph_committed_fields, _ph_image_format
    from .well_relocation import resolve_well_path

    folder = resolve_well_path(destination, str(well),
                               os.path.join(_well_dir(destination, str(well)), mask_folder))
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
    """Available phenotype masks of one well, whichever layout holds each field.

    Per field, the oldest layout wins, because a finished field is never
    rewritten: the split layout (``<well>/<mask_folder>``, answering exactly
    as before item 1077), then an item 1077 label set of
    ``<destination>/fov.ome.zarr`` (set ``final``, or ``uncorrected`` for
    ``mask_folder='phenotype_masks_raw'``), then the field labels of the
    same store (item 1138; final masks only). A run resumed on an older
    layout therefore keeps its finished fields and adds new ones as field
    labels.

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param settings: read for ``ops_ph_image_format``.
    :param mask_folder: the well subfolder of the masks.
    :returns: site to NPZ file or committed OME-Zarr field group.
    """
    store = plate_store_path(destination)
    found: Dict[int, str] = {}
    if mask_folder == "phenotype_masks":
        found.update(field_label_fields(store, well))
    found.update(committed_label_fields(store, well, FOLDER_SET.get(mask_folder, SET_FINAL)))
    found.update(_split_paths(destination, plate, well, settings, mask_folder))
    return found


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
    :returns: plain label name to array, dtype and values preserved. A
        field-layout field (item 1138) answers with OPS names (its
        ``nucleus`` is ``nuclei``) and gives ``nuclei`` and ``cells`` as
        uint32, the dtype every earlier layout gave them.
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
    else:
        stored = sorted(n for n in os.listdir(labels)
                        if not n.startswith(".")
                        and os.path.isfile(os.path.join(labels, n, "zarr.json")))
    classes = not entry and any(n in LABEL_CLASSES.values() for n in stored)
    out = {}
    for name in sorted(stored):
        plain = (plain_label_name(name, set_name) if entry
                 else ops_mask_name(name) if classes else name)
        if names is not None and plain not in names:
            continue
        if os.path.isfile(os.path.join(labels, name, "zarr.json")):
            array = read_labels(path, name)
            if classes and plain in REQUIRED_MASKS:
                array = array.astype(np.uint32, copy=False)
            out[plain] = array
    return out


def write_ph_labels(writer: Any, well: str, site: int,
                    arrays: Mapping[str, np.ndarray]) -> str:
    """Write the phenotype masks of one field as labels of its image field (item 1138).

    THE OPS mask writer: each OPS mask goes to ``labels/<class>``
    (:func:`label_class`) through :func:`spacr.image_store.write_object_labels`,
    the function Make Masks writes its masks with, so the label groups,
    dtype, shards, codecs and metadata are the same. The image of the field must
    be committed first (:func:`spacr.ops_engine._ph_ingest_field`).

    :param writer: the :class:`spacr.image_store.PlateWriter` of the field store.
    :param well: the well name.
    :param site: the field number.
    :param arrays: OPS mask name to label image.
    :returns: the store key of the field.
    """
    from .image_store import write_object_labels

    return write_object_labels(writer, well, site,
                               {label_class(n): a for n, a in arrays.items()})


def label_store_writer(folder: str, plate: str, settings: Mapping[str, Any],
                       name: Optional[str] = None) -> Any:
    """The writer of a labels-only plate store beside a well's other files (item 1223).

    For masks that belong to no image store: the raw masks the flat-field
    maps are fitted on and the rescued seam cells.

    :param folder: the folder that holds the store.
    :param plate: the plate name.
    :param settings: read for ``ome_zarr_ngff_version``, which only a new store takes.
    :param name: the store is ``<name>.ome.zarr``; the plate name when None.
    :returns: a :class:`spacr.image_store.PlateWriter`.
    """
    from .image_store import PlateWriter
    from .ops_engine import _ph_ngff_version

    store = os.path.join(folder, f"{name or plate}.ome.zarr")
    version = (_ph_ngff_version(settings) if settings.get("ome_zarr_ngff_version")
               and not os.path.isfile(os.path.join(store, "zarr.json")) else None)
    return PlateWriter(folder, plate, store_path=store, shards=True, ngff_version=version)


def write_label_field(writer: Any, well: str, site: int,
                      arrays: Mapping[str, np.ndarray]) -> str:
    """Write the masks of one field to a labels-only store (item 1223).

    The class names, dtype, shards and codecs of :func:`write_ph_labels`. The
    field enters the store's ledger last, so a stopped write is done again.

    :param writer: from :func:`label_store_writer`.
    :param well: the well name.
    :param site: the field number.
    :param arrays: OPS mask name to label image.
    :returns: the store path of the field.
    """
    from .image_store import _compact_labels

    key = writer.write_field(well, site, None,
                             {label_class(n): _compact_labels(a) for n, a in arrays.items()})
    return os.path.join(str(writer.path), key)


def holds_labels(path: str, names: Sequence[str] = REQUIRED_MASKS) -> bool:
    """Whether a field group holds each of the masks ``names``, written whole.

    :param path: the field group.
    :param names: the OPS mask names.
    :returns: True when every label image is there.
    """
    return all(os.path.isfile(os.path.join(path, "labels", label_class(n), leaf, "zarr.json"))
               for n in names for leaf in ("", "0"))


def record_ph_segment(writer: Any, well: str, channels: Sequence[str],
                      names: Sequence[str], options: Mapping[str, Any],
                      provenance: Optional[Mapping[str, Any]] = None) -> None:
    """Record the phenotype segmentation of a well in the field store root (item 1138).

    As Make Masks records its masks: ``merged_layout`` (the intensity
    channels and a ``mask_dims`` plane for each segmented class,
    :func:`spacr.image_store.record_mask_layout`) and per class
    ``cellpose_models`` (:func:`spacr.image_store._record_role_provenance`),
    plus ``ph_segment.wells.<well>`` holding ``options`` (refused when the
    store holds other options for the well: masks of two settings are
    never mixed) and ``provenance`` (replaced).

    :param writer: the :class:`spacr.image_store.PlateWriter` of the field store.
    :param well: the well name.
    :param channels: the phenotype channels, the intensity planes.
    :param names: the OPS mask names the fields hold.
    :param options: the segmentation options, JSON values.
    :param provenance: ``cellpose_models`` (role to record), ``software``,
        ``gpu_deterministic`` and ``segment_flatfield_md5``; None records none.
    :raises ValueError: the store holds other options for this well.
    """
    from .image_store import _ledger_lock, _record_role_provenance, record_mask_layout

    wanted = json.loads(json.dumps(dict(options), default=str, sort_keys=True))
    value = (None if provenance is None else
             json.loads(json.dumps(dict(provenance), default=str, sort_keys=True)))
    with _ledger_lock(writer.path):
        group = writer.zarr.open_group(str(writer.path), mode="a", zarr_format=3)
        stored = json.loads(json.dumps(dict(group.attrs.get("spacr") or {})))
        node = stored.setdefault(SEGMENT_ATTR, {}).setdefault("wells", {}).setdefault(
            str(well), {})
        if "options" in node and node["options"] != wanted:
            raise ValueError(f"{writer.path}: options of the phenotype masks of {well} "
                             f"differ from the stored ones; write to a new store")
        node["options"] = wanted
        if value is not None:
            node["provenance"] = value
        group.attrs.update({"spacr": stored})
    record_mask_layout(writer.path, channels, [label_class(n) for n in names])
    models = (provenance or {}).get("cellpose_models") or {}
    roles = {"ph_nuclei": "nucleus", "ph_cells": "cell"}
    by_class = {roles[r]: {**dict(m), "made_by": "ops_ph_segment", "role": r}
                for r, m in models.items() if r in roles and isinstance(m, Mapping)}
    if by_class:
        _record_role_provenance(writer.path, by_class)


def _record_ph_tiles(writer: Any, well: str, summary: Mapping[str, Any]) -> None:
    """Add the tile batches of a well to the provenance :func:`record_ph_segment` stored.

    :param writer: the :class:`spacr.image_store.PlateWriter` of the field store.
    :param well: the well name.
    :param summary: from :func:`spacr._mask_batches._tile_summary`, kept as
        ``ph_segment.wells.<well>.provenance.tile_batch``.
    """
    from .image_store import _ledger_lock

    with _ledger_lock(writer.path):
        group = writer.zarr.open_group(str(writer.path), mode="a", zarr_format=3)
        stored = json.loads(json.dumps(dict(group.attrs.get("spacr") or {})))
        node = stored.setdefault(SEGMENT_ATTR, {}).setdefault("wells", {}).setdefault(
            str(well), {})
        node.setdefault("provenance", {})["tile_batch"] = json.loads(json.dumps(dict(summary)))
        group.attrs.update({"spacr": stored})


def set_options_marker(writer: Any, set_name: str, well: str,
                       options: Mapping[str, Any]) -> None:
    """Record a well's segmentation options in the store root attributes (item 1077; tests and migration only).

    New runs record theirs with :func:`record_ph_segment` (item 1138).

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
    :returns: the stored options, or None. A field-layout store (item 1138)
        answers from ``ph_segment.wells.<well>`` for set ``final``.
    """
    attrs = _root_attrs(store)
    if set_name == SET_FINAL:
        options = (((attrs.get(SEGMENT_ATTR) or {}).get("wells") or {}).get(str(well))
                   or {}).get("options")
        if isinstance(options, dict):
            return dict(options)
    node = ((attrs.get("label_sets") or {}).get(set_name) or {})
    options = ((node.get("wells") or {}).get(str(well)) or {}).get("options")
    return dict(options) if isinstance(options, dict) else None


def set_provenance(writer: Any, set_name: str, well: str,
                   provenance: Mapping[str, Any]) -> None:
    """Record how a well's masks were made, in the store root attributes (item 1077 S9; tests and migration only).

    New runs record theirs with :func:`record_ph_segment` (item 1138).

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
    """The provenance stored per well, ``{well: provenance}``.

    The ``ph_segment.wells`` of the field layout (:func:`record_ph_segment`,
    item 1138, set ``final``) and the label set of an item 1077 store
    (:func:`set_provenance`); the field layout wins for a well in both.

    :param well: one well, or every well of the set when None.
    :param store: the plate store path.
    :param set_name: the label set.
    """
    attrs = _root_attrs(store)
    node = dict(((attrs.get("label_sets") or {}).get(set_name) or {}).get("wells") or {})
    if set_name == SET_FINAL:
        node.update(((attrs.get(SEGMENT_ATTR) or {}).get("wells")) or {})
    return {str(w): dict(v["provenance"]) for w, v in node.items()
            if isinstance(v.get("provenance"), dict) and (well is None or str(w) == str(well))}


def _ph_frame_stack(frame: np.ndarray, entry: Mapping[str, Any], channels: Sequence[str],
                    secondary: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """The ``(H, W, C)`` float32 segmentation stack of a field frame already in memory.

    The pure part of ``_ph_stored_field`` (item 1077): ``frame`` is the
    channels of ``entry['source_channels']`` with z maximum-projected,
    ``(C, Y, X)`` (an unprojected ``(C, Z, Y, X)`` is projected here); each
    channel is moved by the transform of the file it was read from
    (``secondary``, the read spec of ``_ph_field_reads``; item 1212). Equal,
    value for value, to the stack ``_ph_read_field`` reads from tiles.
    """
    from .ops_engine import _ph_projected

    stored = [str(c) for c in entry.get("source_channels") or ()]
    planes = [frame[stored.index(c)] for c in channels]
    return _ph_projected(planes, list(channels), secondary)


def migrate_masks_to_field(destination: str, plate: str, wells: Optional[Sequence[str]] = None,
                           settings: Optional[Mapping[str, Any]] = None, *,
                           dry_run: bool = False) -> Dict[str, Any]:
    """Copy the phenotype masks of older layouts into the field labels of ``fov.ome.zarr`` (item 1138).

    THE MIGRATE STEP of the masks. Each field held in the split layout
    (``<well>/phenotype_masks``: ``site-<n>.npz`` or the unsharded
    ``<plate>.ome.zarr`` of the well) or in an item 1077 label set is
    written again through :func:`write_ph_labels`, the shared writer: Make
    Masks class names, compact dtype and ONE SHARD per label array (inner
    chunks 256 x 256), so a field holds 4 label files where the unsharded
    store held one file per chunk (about 580 for a 2960 px field). Every
    array is read back and compared with its source value for value; a
    difference raises before the next field. Nothing old is deleted (the
    readers keep finding the old copy first, :func:`mask_paths`, until it is
    removed), and a field already in the field layout is skipped. A field
    whose image is not committed in the store is listed under
    ``no_image``: run ``ph_segment`` or ``ph_crops`` first, which store it.

    :param destination: the run folder.
    :param plate: the plate name.
    :param wells: the wells; every well folder holding masks when None.
    :param settings: read for ``ops_ph_image_format``; ``{}`` when None.
    :param dry_run: count only; write nothing.
    :returns: ``{"wells": {well: {"migrated", "skipped", "no_image"}}, "fields"}``.
    :raises ValueError: a migrated label differs from its source.
    """
    from .image_store import _image_entries, _stack_writer, field_key, read_labels

    settings = dict(settings or {})
    store = plate_store_path(destination)
    if wells is None:
        wells = sorted(w for w in os.listdir(destination)
                       if os.path.isdir(os.path.join(destination, w, "phenotype_masks")))
    names = {str(e.get("key")) for e in _image_entries(store).values()} if os.path.isdir(store) else set()
    writer = None
    report: Dict[str, Any] = {"wells": {}, "fields": 0}
    for well in wells:
        old = dict(committed_label_fields(store, well, SET_FINAL))
        old.update(_split_paths(destination, plate, well, settings, "phenotype_masks"))
        done = field_label_fields(store, well)
        entry = {"migrated": [], "skipped": sorted(s for s in old if s in done), "no_image": []}
        for site in sorted(s for s in old if s not in done):
            if field_key(well, site) not in names:
                entry["no_image"].append(site)
                continue
            if dry_run:
                entry["migrated"].append(site)
                continue
            if writer is None:
                writer = _stack_writer(destination, plate)
                writer.refresh()
            masks = read_ph_masks(old[site])
            write_ph_labels(writer, well, site, masks)
            target = os.path.join(store, field_key(well, site))
            for name, array in masks.items():
                back = read_labels(target, label_class(name))
                if back.shape != array.shape or not np.array_equal(back, array):
                    raise ValueError(f"{target}: labels/{label_class(name)} differ from "
                                     f"{old[site]} after migration")
            entry["migrated"].append(site)
        report["wells"][str(well)] = entry
        report["fields"] += len(entry["migrated"])
    return report
