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
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
    from .image_store import _store_spacr_attrs

    return _store_spacr_attrs(store)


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


#: The labels of a field's rescued seam cells beside its own (item 1253): the
#: cells and nuclei :func:`spacr.ops_engine._ph_rescue_nearest` measured as cells
#: of this field, on pixels no cell of ``labels/cell`` holds and with labels
#: above all of them. ``cell`` with ``cell_rescued`` laid over it is what the
#: tables were measured on.
RESCUED_LABELS = {"cells": "cell_rescued", "nuclei": "nucleus_rescued"}


def _label_metadata(folder: str, image: str, dry_run: bool) -> bool:
    """Name the image a label group belongs to: ``image-label.source.image`` (item 1253).

    :param folder: the label image group.
    :param image: the image group, relative to it.
    :param dry_run: write nothing.
    :returns: whether the attribute changes.
    """
    path = os.path.join(folder, "zarr.json")
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    ome = document.setdefault("attributes", {}).setdefault("ome", {})
    label = dict(ome.get("image-label") or {})
    if (label.get("source") or {}).get("image") == image:
        return False
    if not dry_run:
        label["source"] = {"image": image}
        ome["image-label"] = label
        part = f"{path}.{os.getpid()}.part"
        with open(part, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
        os.replace(part, path)
    return True


def _publish_rescued_labels(destination: str, plate: str, well: str, *,
                           dry_run: bool = False) -> Dict[str, Any]:
    """Put the rescued cells of a well among the labels of their fields (item 1253).

    The rescue keeps its masks in a labels-only store
    (:func:`spacr.ops_engine._ph_rescue_path`) no viewer connects to the images. Each
    field that owns rescued cells gets them as the label images
    :data:`RESCUED_LABELS`, listed in its ``labels`` group like every other,
    and both copies name their image. ``labels/cell``, ``labels/nucleus``
    and the image are not touched, so they stay the segmentation's. A field
    that no longer holds rescued cells loses the two images. Only the cells
    of ``ops_phenotype_rescued_<well>.parquet`` are published: the rescue
    store can still hold fields of an earlier rescue. Repeating it changes
    nothing.

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param dry_run: count only.
    :returns: ``{"fields", "cells", "written", "unchanged", "removed",
        "linked", "without_image"}``: fields and rescued cells of the well,
        fields whose labels were written, already equal or removed, label
        groups of the rescue store that now name their image, and fields
        whose image is not in ``fov.ome.zarr``.
    """
    import shutil

    from .image_store import PlateWriter, field_key, read_labels
    from .ops_engine import _ph_rescue_path, _ph_rescued_path
    from .well_relocation import resolve_well_path

    store = plate_store_path(destination)
    out: Dict[str, Any] = {"fields": 0, "cells": 0, "written": 0, "unchanged": 0,
                           "removed": 0, "linked": 0, "without_image": []}
    if not os.path.isfile(os.path.join(store, "zarr.json")):
        return out
    held = {key: entry for key, entry in _ledger(store).items()
            if str(entry.get("well")) == str(well) and entry.get("image")}
    writer = None
    owned: Dict[int, List[int]] = {}
    table = resolve_well_path(destination, well, _ph_rescued_path(destination, well))
    if os.path.isfile(table):
        import pyarrow.parquet as pq

        rows = pq.read_table(table, columns=["site", "label"]).to_pydict()
        for site, label in zip(rows["site"], rows["label"]):
            owned.setdefault(int(site), []).append(int(label))
    wanted = {field_key(well, site): site for site in sorted(owned)}
    for key, site in wanted.items():
        source = _ph_rescue_path(destination, well, site)
        if not (os.path.isfile(source) or holds_labels(source)):
            continue
        masks = read_ph_masks(source, names=list(RESCUED_LABELS))
        measured = np.isin(masks["cells"], owned[site])
        masks = {name: np.where(measured, mask, 0) for name, mask in masks.items()}
        out["fields"] += 1
        out["cells"] += int(np.count_nonzero(np.unique(masks["cells"])))
        if key not in held:
            out["without_image"].append(int(site))
            continue
        labels = os.path.join(store, key, "labels")
        same = all(os.path.isfile(os.path.join(labels, name, leaf, "zarr.json"))
                   for name in RESCUED_LABELS.values() for leaf in ("", "0")) and all(
            np.array_equal(read_labels(os.path.join(store, key), name), masks[plain])
            for plain, name in RESCUED_LABELS.items())
        out["unchanged" if same else "written"] += 1
        if not same and not dry_run:
            from .image_store import write_object_labels

            if writer is None:
                writer = PlateWriter(destination, plate, store_path=store, shards=True)
            write_object_labels(writer, well, site,
                                {name: masks[plain] for plain, name in RESCUED_LABELS.items()})
        if same or not dry_run:
            for name in RESCUED_LABELS.values():
                _label_metadata(os.path.join(labels, name), "../../", dry_run)
        if os.path.isdir(source):
            for name in RESCUED_LABELS:
                folder = os.path.join(source, "labels", label_class(name))
                image = os.path.relpath(os.path.join(store, key), folder).replace(os.sep, "/")
                out["linked"] += _label_metadata(folder, image, dry_run)
    for key in sorted(set(held) - set(wanted)):
        labels = os.path.join(store, key, "labels")
        gone = [n for n in RESCUED_LABELS.values() if os.path.isdir(os.path.join(labels, n))]
        if not gone:
            continue
        out["removed"] += 1
        if dry_run:
            continue
        path = os.path.join(labels, "zarr.json")
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
        ome = document["attributes"]["ome"]
        ome["labels"] = [n for n in ome.get("labels") or () if n not in gone]
        part = f"{path}.{os.getpid()}.part"
        with open(part, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
        os.replace(part, path)
        for name in gone:
            shutil.rmtree(os.path.join(labels, name))
    return out


def _store_channel_transforms(destination: str, plate: str, well: str,
                              reads: Mapping[int, Any], *, sites: Optional[Sequence[int]] = None,
                              dry_run: bool = False,
                              clear_missing: bool = False) -> Dict[str, Any]:
    """Record the transforms the phenotype channels were read with in ``fov.ome.zarr`` (item 1253).

    :param destination: the run folder.
    :param plate: the plate name.
    :param well: the well name.
    :param reads: ``site -> read spec`` (:func:`spacr.ops_engine._ph_field_reads`),
        the transforms segmentation and measurement applied.
    :param sites: the fields to look at; every stored field of the well when None.
    :param dry_run: count only.
    :param clear_missing: also write a field that ``reads`` says nothing about.
        An empty mapping REMOVES an earlier record
        (:func:`spacr.image_store._record_channel_transforms`), so by default a
        field absent from ``reads`` is left alone and counted in ``skipped``:
        the caller has nothing to say about it, which is not the same as saying
        it is unmoved (item 1330).
    :returns: ``{"fields", "moved", "written", "skipped"}``: stored fields
        looked at, those with a moved channel, those whose metadata changed
        (:func:`spacr.image_store._record_channel_transforms`) and those left
        alone for want of a read spec.
    """
    from .image_store import _record_channel_transforms
    from .ops_engine import _ph_channel_map, _ph_whole_shift

    store = plate_store_path(destination)
    out = {"fields": 0, "moved": 0, "written": 0, "skipped": 0}
    chosen = None if sites is None else {int(s) for s in sites}
    for key, entry in sorted(_ledger(store).items() if os.path.isdir(store) else ()):
        if str(entry.get("well")) != str(well) or not entry.get("image"):
            continue
        site = int(entry["field"])
        if chosen is not None and site not in chosen:
            continue
        out["fields"] += 1
        if site not in reads and not clear_missing:
            # Item 1330: writing an empty mapping here erased the record of a
            # field whose registration is simply not in hand.
            out["skipped"] += 1
            continue
        moves = _ph_channel_map(reads.get(site))
        out["written"] += _record_channel_transforms(Path(store) / key, entry, moves, dry_run)
        out["moved"] += any(_ph_whole_shift(t) != (0, 0) for t in moves.values())
    return out


def publish_field_metadata(destination: str, *, wells: Optional[Sequence[str]] = None,
                           settings: Optional[Mapping[str, Any]] = None,
                           db: Optional[str] = None, dry_run: bool = False,
                           clear_stale: bool = False) -> Dict[str, Any]:
    """Bring the ``fov.ome.zarr`` of a finished OPS run up to its tables; ``spacr store publish-fields`` (item 1253).

    Per well :func:`_publish_rescued_labels` and
    :func:`_store_channel_transforms`. No image, no segmentation label and
    no table is written; repeating it changes nothing.

    :param destination: the run folder.
    :param wells: the wells; every well of the store when None.
    :param settings: the run's OPS settings; those of
        ``ops_run_record.json`` (else of the run journal) when None.
    :param db: the run's OPS database; the project's own when None.
    :param dry_run: count what would change; write nothing.
    :returns: ``{"destination", "dry_run", "wells": [{"well", "plate",
        "rescued", "channels"}]}``.
    :raises ValueError: when the run folder has no ``fov.ome.zarr``, no
        such well, or no recorded settings and none are given.
    :param clear_stale: also REMOVE the stored transform record of a field the
        run's reads say nothing about (item 1334). Off by default, because a
        field absent from the reads is a field the caller has nothing to say
        about, which is not the same as one known to be unmoved (item 1330).
        Each removal is named under ``cleared`` per well, and with
        ``dry_run`` they are named and nothing is written.

    The result carries ``clear_stale`` as asked for, and each well carries
    ``cleared``, the fields whose transform record was removed (item 1334).
    """
    from .ops_engine import _ph_field_reads, ops_defaults, read_run_record
    from .ops_run_infra import _run_entry, reconstruct_run_entry
    from .ports import run_db_path

    destination = os.path.abspath(destination)
    store = plate_store_path(destination)
    if not os.path.isfile(os.path.join(store, "zarr.json")):
        raise ValueError(f"{destination} holds no fov.ome.zarr")
    present = sorted({str(e["well"]) for e in _ledger(store).values() if e.get("image")})
    unknown = sorted({str(w) for w in wells or ()} - set(present))
    if unknown:
        raise ValueError(f"no stored field of well {', '.join(unknown)} in {store}")
    with open(os.path.join(store, "zarr.json"), encoding="utf-8") as handle:
        ome = (json.load(handle).get("attributes") or {}).get("ome") or {}
    plate = str((ome.get("plate") or {}).get("name") or "")
    record = read_run_record(destination)
    done = []
    for well in [str(w) for w in wells] if wells else present:
        if settings is None:
            chosen = (_run_entry(record, ("ph_segment", "ph_measure")) if record
                      else reconstruct_run_entry(destination, well)[0])["settings"]
        else:
            chosen = dict(settings)
        settings_of_well = ops_defaults(chosen)
        why = _publish_registration_gap(db or run_db_path(destination), plate, well,
                                        settings_of_well, destination)
        if why:
            done.append({"well": well, "plate": plate, "refused": why})
            continue
        reads = _ph_field_reads(db or run_db_path(destination), plate, well, settings_of_well)
        entry = {"well": well, "plate": plate,
                 "rescued": _publish_rescued_labels(destination, plate, well, dry_run=dry_run),
                 "channels": _store_channel_transforms(
                     destination, plate, well, reads, dry_run=dry_run,
                     clear_missing=bool(clear_stale))}
        if clear_stale:
            entry["cleared"] = _stale_transform_fields(destination, well, reads)
        done.append(entry)
    return {"destination": destination, "dry_run": bool(dry_run),
            "clear_stale": bool(clear_stale), "wells": done,
            "refused": [entry["well"] for entry in done if entry.get("refused")]}


def _stale_transform_fields(destination: str, well: str,
                            reads: Mapping[int, Any]) -> List[int]:
    """The well's stored fields whose transform record ``clear_stale`` really removes (item 1334).

    A field the reads say nothing about AND that HAS a record to remove. A
    field with no record of its own is not named, because removing nothing
    from it changes nothing and a printed list that includes it is not the
    truth of what was taken away.

    :param destination: the run folder.
    :param well: the well name.
    :param reads: ``site -> read spec``.
    """
    store = plate_store_path(destination)
    found = []
    for key, entry in sorted(_ledger(store).items() if os.path.isdir(store) else ()):
        if str(entry.get("well")) != str(well) or not entry.get("image"):
            continue
        site = int(entry["field"])
        if site in reads or not _has_transform_record(Path(store) / key):
            continue
        found.append(site)
    return sorted(found)


def _has_transform_record(group) -> bool:
    """Whether a stored field's ``zarr.json`` holds a channel transform record.

    Both halves count: ``spacr.channel_transforms`` in the attributes, and the
    named ``acquisition_*`` coordinate systems a 0.6 store writes beside it.

    :param group: the field group folder.
    """
    path = Path(group) / "zarr.json"
    if not path.is_file():
        return False
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    attributes = document.get("attributes") or {}
    if attributes.get("spacr.channel_transforms"):
        return True
    systems = ((attributes.get("ome") or {}).get("multiscales") or [{}])[0]
    return any(str(system.get("name", "")).startswith("acquisition_")
               for system in (systems.get("coordinateSystems") or []))


def _publish_registration_gap(db: str, plate: str, well: str,
                              settings: Mapping[str, Any],
                              destination: Optional[str] = None) -> str:
    """Why a well's channel transforms must not be published, or "" (item 1330).

    What is published is derived from
    :func:`spacr.ops_engine._ph_field_reads`, so a well whose
    ``ops_phenotype_registration`` rows are absent or short publishes identity
    or nothing, and an empty record REMOVES the record that was there. The
    stored transforms would be lost and the run would report them as written.

    The same rule and the same implementation as the run itself
    (:func:`spacr.ops_engine._ph_registration_gap`): nothing is asked of a
    project that applies no stored transforms, and a difference that does not
    reach the pixels is not a reason to refuse.

    :param db: the run's measurements database.
    :param plate: the plate name.
    :param well: the well name.
    :param settings: the run settings the metadata is published under.
    :param destination: the run folder, for the evidence of item 1331.
    :returns: the reason, or "" when the well may be published. A well with no
        rows whose layout nothing shows is published, as the run measures it.
    """
    from .ops_engine import (
        _ph_excluded_sites,
        _ph_missing_fields,
        _ph_owed_lookup,
        _ph_pairs_evidence,
        _ph_registration_applies,
        _ph_registration_gap,
        _ph_registration_rows,
        _well_rows,
    )

    if not _ph_registration_applies(settings):
        return ""
    table = _ph_registration_rows(db, plate, well)
    rows = _well_rows(db, "ops_phenotype", plate, well)
    if rows is None or rows.empty:
        return ""
    gone = _ph_excluded_sites(table) if table is not None else {}
    sites = [int(site) for site in rows["site"] if int(site) not in gone]
    _short, why, hold = _ph_registration_gap(
        table, sites, settings,
        _ph_pairs_evidence(db, plate, well, settings, destination) if table is None
        or table.empty else None,
        _ph_missing_fields(destination, well) if destination else None,
        owed=_ph_owed_lookup(settings, destination, well))
    if not hold:
        return ""
    return (f"{why}, so the channel transforms of {well} would be published as identity and the "
            "record that is there would be removed; run ph_segment for the well with "
            "phenotype_source pointed at its tiles")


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
