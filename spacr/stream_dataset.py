"""Create reproducible training datasets from merged image arrays.

The workflow first records a deterministic object selection table, then
extracts the selected crops from merged arrays. Object types, channels, crop
shape, and train/test allocation are therefore explicit settings rather than
properties of a previously exported directory. Crop names use the same naming
function as the standard object-crop exporter.
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LOG = logging.getLogger("spacr.stream_dataset")

from . import _stream_selection  # noqa: E402
from ._stream_selection import (COORDINATE_COLUMNS, METHOD_SETTINGS,  # noqa: E402,F401
                                SELECTION_COLUMNS, SELECTION_FILE,
                                STREAM_METHODS)


def coordinate_column(object_array: str) -> str:
    """Return the identifier column for an object-array type.

    Parameters
    ----------
    object_array : str
        Object type such as ``"cell"`` or ``"nucleus"``.

    Returns
    -------
    str
        Canonical identifier column.

    Raises
    ------
    KeyError
        If the object type is unsupported.
    """
    return _stream_selection.coordinate_column(object_array)


def settings_for_method(method: str) -> Tuple[str, ...]:
    """Return settings used by a dataset-selection method.

    Parameters
    ----------
    method : str
        Selection method name (``'column'`` or ``'array'``), matched
        case-insensitively after stripping whitespace.

    Raises
    ------
    KeyError
        If ``method`` is unsupported.
    """
    return _stream_selection.settings_for_method(method)


def _split_labels(count: int, test_split: float, seed: int) -> np.ndarray:
    """Generate deterministic train/test labels for ``count`` objects."""
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(int(count))
    n_test = int(round(float(test_split) * int(count)))
    out = np.array(["train"] * int(count), dtype=object)
    out[order[:n_test]] = "test"
    return out


def _table_from_answer(answer, why: str):
    """Read the table the user pointed at, and return it with its column.

    :raises ValueError: when the answer turns out not to help after all --
        an empty table, or a column that vanished between being listed and
        being read. Raised rather than asked again, because one question per
        run is the rule and a second dialog on top of the first is how a
        wrong answer becomes a loop.
    """
    from .tabular import read_database

    database, table, column = answer
    try:
        frame = read_database(
            database, table, migrate=False, read_only=True, report=None)[0]
    except Exception as problem:                             # noqa: BLE001
        raise ValueError(f"{why}, but {table} could not be read "
                         f"({problem})") from problem
    if not len(frame):
        raise ValueError(f"{why}, but {table} is empty")
    if column not in set(map(str, frame.columns)):
        raise ValueError(f"{why}, but {table} has no {column!r} column")
    return frame, column


def selection_from_objects(frame: pd.DataFrame, *, object_array: str = "cell",
                           test_split: float = 0.2, seed: int = 0,
                           ask: Optional[Any] = None) -> pd.DataFrame:
    """Build a streaming selection from an object table.

    Parameters
    ----------
    frame : pandas.DataFrame
        One row per measured object.
    object_array : str, default="cell"
        Object type to select.
    test_split : float, default=0.2
        Fraction assigned to the test set.
    seed : int, default=0
        Random seed controlling deterministic split assignment.

    Returns
    -------
    pandas.DataFrame
        Canonical identifiers, object type, split, and source for each object.

    Raises
    ------
    ValueError
        If the table is empty, or if it contains no usable object identifier
        and either ``ask`` is None or ``ask`` returns no answer.

    Notes
    -----
    ``ask`` is called only when the table names no object, and is passed in
    rather than imported so this module never depends on Qt. A batch caller
    passes no ``ask`` and gets the ``ValueError`` without any prompt. It is
    called
    ``ask(tried=..., object_array=...)`` and returns
    ``((database, table, column), why)`` -- see
    :func:`spacr.qt.ask_for_the_path.ask_for_a_database_column`.
    """
    from .schema import COLUMN_KEY, FIELD_KEY, OBJECT_KEY, PLATE_KEY, ROW_KEY

    if frame is None or not len(frame):
        raise ValueError("the object table is empty, so no objects can be "
                         "selected to stream")
    column = coordinate_column(object_array)
    have = set(map(str, frame.columns))
    label = column if column in have else (
        OBJECT_KEY if OBJECT_KEY in have else None)
    if label is None:
        tried = (f"the object table names no object: it has neither "
                 f"{column!r} nor {OBJECT_KEY!r}, so a selection built from "
                 f"it would stream crops it cannot identify")
        if ask is None:
            raise ValueError(tried)
        answer, why = ask(tried=tried, object_array=object_array)
        if answer is None:
            raise ValueError(f"{tried}. {why}")
        frame, label = _table_from_answer(answer, why)
        have = set(map(str, frame.columns))
    out = pd.DataFrame({
        PLATE_KEY: frame.get(PLATE_KEY, ""),
        ROW_KEY: frame.get(ROW_KEY, ""),
        COLUMN_KEY: frame.get(COLUMN_KEY, ""),
        FIELD_KEY: frame.get(FIELD_KEY, ""),
        OBJECT_KEY: frame[label].astype(str),
    })
    out["object_array"] = str(object_array)
    out["split"] = _split_labels(len(out), test_split, seed)
    out["source"] = "object table"
    return out[list(SELECTION_COLUMNS)]


def _mask_plane(mask_dims: Optional[Mapping[str, int]], object_array: str,
                mask_index: Optional[int]) -> int:
    """The merged-array plane that holds the mask of `object_array`.

    :param mask_dims: object name -> plane index, as the screen records it.
    :param object_array: the object type being cut.
    :param mask_index: explicit plane; used when `mask_dims` has no entry.
    :returns: the plane index. Only when neither names a plane is the last
        plane used, with a warning.
    """
    if mask_dims and object_array in mask_dims:
        return int(mask_dims[object_array])
    if mask_index is not None:
        return int(mask_index)
    LOG.warning("no mask_dims for %r: taking the mask from the LAST plane "
                "of the field, which is wrong when it is not the mask",
                object_array)
    return -1


def _store_of(folder: str) -> Optional[str]:
    """The merged store (``fov.ome.zarr``) a ``merged`` folder stands for, or None.

    A project that keeps its fields in a store has no ``merged/*.npy``; its
    fields are read from the store, window by window. A folder that holds
    ``.npy`` fields is a legacy project and is read as before.
    """
    from pathlib import Path

    from .image_store import _is_merged_store, _merged_store_path

    target = str(folder)
    if _is_merged_store(target):
        return target
    if os.path.isdir(target) and any(
            n.endswith(".npy") and not n.startswith(".")
            for n in os.listdir(target)):
        return None
    sibling = _merged_store_path(Path(target).parent)
    return str(sibling) if _is_merged_store(sibling) else None


def _fields_of(folder: str) -> Dict[str, str]:
    """``{field file name: path}`` of a merged store, else of the ``.npy`` fields."""
    store = _store_of(folder)
    if store is not None:
        from .image_store import _store_entries

        return {name: os.path.join(store, name)
                for name in sorted(_store_entries(store))}
    if not os.path.isdir(str(folder)):
        return {}
    return {name: os.path.join(str(folder), name)
            for name in sorted(os.listdir(str(folder)))
            if name.endswith(".npy") and not name.startswith(".")}


def _is_store_field(path: str) -> bool:
    """Whether ``path`` names a field inside a merged store (not an ``.npy`` file)."""
    from .image_store import _store_field

    return _store_field(path) is not None


def _field_labels(path: str, object_array: str, mask_index: Optional[int],
                  mask_dims: Optional[Mapping[str, int]]) -> np.ndarray:
    """The distinct labels of one field's object plane (a store field is read as labels only)."""
    if _is_store_field(path):
        from .crops import open_merged_field

        field = open_merged_field(path, dict(mask_dims) if mask_dims else None)
        return np.unique(_store_labels(field, object_array, mask_index,
                                       mask_dims))
    stack = np.load(path, mmap_mode="r")
    plane = stack[..., _mask_plane(mask_dims, object_array, mask_index)] \
        if getattr(stack, "ndim", 0) >= 3 else stack
    return np.unique(np.asarray(plane))


def _store_labels(field, object_array: str, mask_index: Optional[int],
                  mask_dims: Optional[Mapping[str, int]]) -> np.ndarray:
    """The 2-D label plane of an object class of a store field.

    The class named in the field's recorded ``mask_dims`` wins (it carries
    the labels Measure measured); a plane named by the caller is used only
    when the field does not record the class.
    """
    if object_array in field.mask_dims:
        return field.mask_plane(object_array)
    plane = _mask_plane(mask_dims, object_array, mask_index)
    return np.asarray(field.array[..., plane if plane >= 0
                                  else field.shape[2] + plane])


def selection_from_arrays(merged_folder: str, *, object_array: str = "cell",
                          test_split: float = 0.2, seed: int = 0,
                          mask_index: Optional[int] = None,
                          mask_dims: Optional[Mapping[str, int]] = None
                          ) -> pd.DataFrame:
    """Build a streaming selection from labels in merged arrays.

    Parameters
    ----------
    merged_folder : str
        Directory containing merged ``.npy`` arrays.
    object_array : str, default="cell"
        Object type represented by the selected mask plane.
    test_split : float, default=0.2
        Fraction assigned to the test set.
    seed : int, default=0
        Random seed controlling deterministic split assignment.
    mask_index : int, optional
        Mask plane index. The final plane is used when omitted.

    Returns
    -------
    pandas.DataFrame
        Canonical identifiers, object type, split, and source array for every
        nonzero label.

    Raises
    ------
    FileNotFoundError
        If no merged arrays or nonzero object labels are available.
    """
    folder = str(merged_folder)
    found = _fields_of(folder)
    files = sorted(found)
    if not files:
        raise FileNotFoundError(
            f"{folder} holds no .npy stack, so the object numbers cannot be "
            f"read and there is nothing to stream")

    from .dependent_join import parts_from_path
    from .schema import COLUMN_KEY, FIELD_KEY, OBJECT_KEY, PLATE_KEY, ROW_KEY

    rows: List[Dict[str, Any]] = []
    for name in files:
        try:
            labels = _field_labels(found[name], object_array, mask_index,
                                   mask_dims)
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not read %s", name, exc_info=True)
            continue
        parts = parts_from_path(name)
        for label in labels:
            if int(label) == 0:
                continue
            rows.append({
                PLATE_KEY: parts.get(PLATE_KEY, ""),
                ROW_KEY: parts.get(ROW_KEY, ""),
                COLUMN_KEY: parts.get(COLUMN_KEY, ""),
                FIELD_KEY: parts.get(FIELD_KEY, ""),
                OBJECT_KEY: str(int(label)),
                "object_array": str(object_array),
                "source": f"npy: {name}",
            })
    if not rows:
        raise FileNotFoundError(
            f"{len(files)} .npy stack(s) in {folder} hold no object labels "
            f"other than background, so there is nothing to stream")
    out = pd.DataFrame(rows)
    out["split"] = _split_labels(len(out), test_split, seed)
    return out[list(SELECTION_COLUMNS)]


def selection_from_index(merged_folder: str, *, object_array: str = "cell",
                         test_split: float = 0.2, seed: int = 0
                         ) -> Optional[pd.DataFrame]:
    """Build a selection from the project crop index, or None when it cannot.

    A store project that has measured already records every object and its
    field in the crop index; reading that table is far cheaper than
    reading every label plane. None is returned (and the labels are read
    instead) when the folder is not a store project, the index is missing,
    or any of its rows of this object type names no source field.

    Parameters
    ----------
    merged_folder : str
        The project ``merged`` folder (or its ``fov.ome.zarr``).
    object_array : str, default="cell"
        Object type to select.
    test_split : float, default=0.2
        Fraction assigned to the test set.
    seed : int, default=0
        Random seed controlling the deterministic split.
    """
    store = _store_of(str(merged_folder))
    if store is None:
        return None
    from .crop_store import _read_crop_index

    try:
        index = _read_crop_index(os.path.dirname(store))
    except Exception:                                        # noqa: BLE001
        LOG.debug("crop index not readable", exc_info=True)
        return None
    if index is None or not len(index) or "source_field" not in index.columns:
        return None
    index = index[index["object_type"].astype(str) == str(object_array)]
    names = index["source_field"]
    if not len(index) or names.isna().any() or (names.astype(str) == "").any():
        return None
    index = index[~names.astype(str).str.startswith("ops:")]
    from .schema import COLUMN_KEY, FIELD_KEY, OBJECT_KEY, PLATE_KEY, ROW_KEY

    out = pd.DataFrame({
        PLATE_KEY: index["plate"].astype(str).to_numpy(),
        ROW_KEY: index["row"].astype(str).to_numpy(),
        COLUMN_KEY: index["column"].astype(str).to_numpy(),
        FIELD_KEY: index["field"].astype(str).to_numpy(),
        OBJECT_KEY: index["object_label"].astype(int).astype(str).to_numpy(),
        "object_array": str(object_array),
        "source": ["field: " + str(n) for n in index["source_field"]]})
    out = out.drop_duplicates([PLATE_KEY, COLUMN_KEY, ROW_KEY, FIELD_KEY,
                               OBJECT_KEY, "source"]).reset_index(drop=True)
    out["split"] = _split_labels(len(out), test_split, seed)
    return out[list(SELECTION_COLUMNS)]


def build_selection(dst: str, *, objects: Optional[pd.DataFrame] = None,
                    merged_folder: str = "", object_array: str = "cell",
                    test_split: float = 0.2, seed: int = 0,
                    mask_dims: Optional[Mapping[str, int]] = None
                    ) -> Tuple[pd.DataFrame, str]:
    """Build and save the object-selection table.

    An available object table is preferred; otherwise labels are read from
    merged arrays.

    Parameters
    ----------
    dst : str
        Output folder; created if missing, and ``stream_selection.csv`` is
        written into it.

    Returns
    -------
    pandas.DataFrame
        Selected objects and deterministic split assignments.
    str
        Path to the written ``stream_selection.csv`` file.
    """
    if objects is not None and len(objects):
        table = selection_from_objects(objects, object_array=object_array,
                                       test_split=test_split, seed=seed)
    else:
        table = selection_from_index(merged_folder, object_array=object_array,
                                     test_split=test_split, seed=seed)
        if table is None:
            table = selection_from_arrays(merged_folder,
                                          object_array=object_array,
                                          test_split=test_split, seed=seed,
                                          mask_dims=mask_dims)
    os.makedirs(str(dst), exist_ok=True)
    path = os.path.join(str(dst), SELECTION_FILE)
    from .tabular import write_table

    write_table(table, path)
    return table, path



def crop_name(field_stem: str, object_id, *, crop_mode: str = "cell",
              nucleus_ids=(), pathogen_ids=(), timelapse: bool = False
              ) -> str:
    """Return the standard exported-crop name for an object.

    Naming is delegated to :func:`spacr.utils._generate_names`, ensuring that
    streamed and pre-exported crops from the same object are compatible.

    Parameters
    ----------
    field_stem : str
        File stem of the image field the object comes from; escaped, it
        begins the crop name.
    object_id : int
        Label id of the object; it follows the stem in the name.
    """
    from .utils import _generate_names

    name, _folder, _table = _generate_names(
        str(field_stem),
        np.atleast_1d(np.asarray([object_id], dtype=object)),
        np.atleast_1d(np.asarray(list(nucleus_ids) or [0])),
        np.atleast_1d(np.asarray(list(pathogen_ids) or [0])),
        "", crop_mode=str(crop_mode),
        timelapse=timelapse, object_id=object_id)
    return name


def cut(stack: np.ndarray, mask: np.ndarray, label: int, *,
        bounding_box: bool = True, channels: Sequence[int] = ()
        ) -> Optional[np.ndarray]:
    """Extract one labeled object from an image stack.

    Parameters
    ----------
    stack : numpy.ndarray
        Two- or three-dimensional image data.
    mask : numpy.ndarray
        Integer label mask aligned with the image dimensions.
    label : int
        Object label to extract.
    bounding_box : bool, default=True
        Return the complete bounding box when true. When false, pixels outside
        the selected object are set to zero within the box.
    channels : sequence of int, optional
        Channel indices to retain. All channels are used when omitted.

    Returns
    -------
    numpy.ndarray or None
        Extracted crop, or ``None`` when the label is absent.
    """
    from .crop_store import CropGeometry, cut_array

    data = np.asarray(stack)
    if data.ndim == 2:
        data = data[..., None]
    geometry = CropGeometry(box="bbox", margin=0, edge="clip",
                            keep="all" if bounding_box else "object",
                            channels=tuple(int(c) for c in channels))
    for record in cut_array(data, np.asarray(mask), geometry,
                            objects=[int(label)], channels_last=True):
        return np.moveaxis(record["pixels"], 0, -1).astype(np.float32)
    return None


def _field_stem(row) -> str:
    """Return the canonical field stem used in crop names."""
    from .schema import COLUMN_KEY, FIELD_KEY, PLATE_KEY, ROW_KEY

    parts = [str(row.get(key, "") or "")
             for key in (PLATE_KEY, ROW_KEY, COLUMN_KEY, FIELD_KEY)]
    return "_".join(p for p in parts if p)


def _stem_of(row) -> str:
    """Return the recorded source stem or reconstruct it from identifiers."""
    source = str(row.get("source", "") or "")
    if source.startswith(("npy:", "field:")):
        return os.path.splitext(source.split(":", 1)[1].strip())[0]
    return _field_stem(row)


def _stack_for(merged_folder: str, stem: str) -> Optional[str]:
    """Find an exact field, or its single unambiguous suffixed legacy array.

    Identifier and acquisition-well spellings are equivalent. A suffix must
    start at an underscore boundary; missing fields, empty stems and
    multiple candidate timepoints return ``None`` instead of borrowing data.
    """
    wanted = str(stem)
    found = _fields_of(merged_folder) if wanted else {}
    if not found:
        return None
    return _match_field(found, wanted)


def _match_field(found: Mapping[str, str], wanted: str) -> Optional[str]:
    """The path of ``wanted`` in ``found`` ({file name: path}) by the rules of :func:`_stack_for`."""
    names = sorted(found)
    well = _well_spelling(wanted)
    spellings = (wanted, well) if well and well != wanted else (wanted,)
    for spelling in spellings:
        for name in names:
            if os.path.splitext(name)[0] == spelling:
                return found[name]
    candidates = [name for name in names
                  if any(name.startswith(spelling + "_") for spelling in spellings)]
    if len(candidates) == 1:
        return found[candidates[0]]
    return None


def _well_spelling(stem: str) -> str:
    """``plate1_r1_c1_1`` as ``plate1_A01_1``, or ``""``.

    Rows are letters and columns are two digits in a plate well name, which is
    how an acquisition names its files; spaCR's parsed identifiers keep them
    as `r<n>` and `c<n>`. Only that one substitution is made -- everything
    else in the stem is left exactly as it is, so a name this cannot convert
    is returned as empty rather than as a guess.
    """
    parts = str(stem).split("_")
    row = column = None
    for index, part in enumerate(parts):
        if re.fullmatch(r"r\d+", part) and row is None:
            row = index
        elif re.fullmatch(r"c\d+", part) and column is None:
            column = index
    if row is None or column is None or column != row + 1:
        return ""
    number = int(parts[row][1:])
    if not 1 <= number <= 26:
        return ""
    letter = chr(ord("A") + number - 1)
    well = f"{letter}{int(parts[column][1:]):02d}"
    return "_".join(parts[:row] + [well] + parts[column + 1:])


def stream(selection: pd.DataFrame, merged_folder: str, dst: str, *,
           channel_arrays: Sequence[int] = (0, 1, 2),
           mask_index: Optional[int] = None,
           mask_dims: Optional[Mapping[str, int]] = None,
           bounding_box: bool = True,
           crop_mode: str = "cell",
           write=None,
           geometry: Optional[Any] = None) -> Dict[str, Any]:
    """Write crops described by a saved selection table.

    Each field is opened once and all selected objects from that field are
    cut before advancing, by the one cutter
    (:func:`spacr.crop_store.cut_objects`). A project that keeps its fields in
    ``fov.ome.zarr`` is read window by window; no ``.npy`` is read. Missing or
    ambiguous field matches are reported as missing crops; a different field
    is never used as a fallback.

    Parameters
    ----------
    selection : pandas.DataFrame
        Selection produced by :func:`build_selection`.
    merged_folder : str
        The ``merged`` folder of ``.npy`` arrays (a legacy project), or the
        merged store ``fov.ome.zarr`` (or the ``merged`` path beside it).
    dst : str
        Destination for split-specific crop directories.
    channel_arrays : sequence of int, default=(0, 1, 2)
        Image channels to retain.
    mask_index : int, optional
        Mask plane index, used when ``mask_dims`` does not name the object.
    bounding_box : bool, default=True
        Whether crops retain every pixel in the object bounding box.
    crop_mode : str, default="cell"
        Object type used for crop naming.
    write : callable, optional
        Function accepting ``(path, array)``. The default writes NumPy arrays.
    geometry : CropGeometry, optional
        The cut; the object bounding box by default. A padded window may
        leave the field.

    Returns
    -------
    dict
        Written and missing crop counts, processed field count, destination
        folders, per-field problems, ``written_rows`` (selection index of
        each crop written), ``geometry`` (the recipe, JSON) and ``crop_rows``
        (one crop-index row per crop written, aligned with ``written_rows``,
        each recording the geometry, so it can be cut again).
    """
    from .crop_store import CropGeometry, _field_parts, cut_objects
    from .schema import OBJECT_KEY

    channels = tuple(int(c) for c in channel_arrays)
    if geometry is None:
        geometry = CropGeometry(box="bbox", margin=0, edge="clip",
                                keep="all" if bounding_box else "object",
                                channels=channels)
    else:
        geometry = CropGeometry.from_json(geometry)
        if not geometry.channels and channels:
            geometry = dataclasses.replace(geometry, channels=channels)
    if write is None:
        def write(path, array):
            """Save one extracted crop using the default NumPy format.

            :param path: proposed output path; its extension is replaced with
                ``.npy``.
            :param array: crop data to coerce to an array before saving.
            :returns: None.
            """
            np.save(os.path.splitext(path)[0] + ".npy", np.asarray(array))

    report: Dict[str, Any] = {"written": 0, "missing": 0, "fields": 0,
                              "folders": [], "trouble": [],
                              "written_rows": [], "crop_rows": [],
                              "geometry": geometry.to_json()}
    if selection is None or not len(selection):
        report["trouble"].append(
            "the selection table is empty, so there is nothing to stream")
        return report

    frame = selection.copy()
    frame["_stem"] = [
        _stem_of(row) for _, row in frame.iterrows()]
    for split in sorted(set(map(str, frame.get("split", ["train"])))):
        folder = os.path.join(str(dst), str(split))
        os.makedirs(folder, exist_ok=True)
        report["folders"].append(folder)

    available = _fields_of(str(merged_folder))
    for stem, here in frame.groupby("_stem", sort=True):
        path = _match_field(available, str(stem)) if available else None
        found_stem = (os.path.splitext(os.path.basename(path))[0]
                      if path else str(stem))
        if path is None:
            report["missing"] += int(len(here))
            report["trouble"].append(f"no merged stack for {stem}")
            continue
        try:
            source, own = _open_for_cut(path, crop_mode, mask_index,
                                        mask_dims)
        except Exception as error:                           # noqa: BLE001
            report["missing"] += int(len(here))
            report["trouble"].append(f"{stem}: {type(error).__name__}")
            continue
        report["fields"] += 1
        wanted: Dict[int, Any] = {}
        for idx, row in here.iterrows():
            try:
                from .crops import object_label

                wanted[idx] = object_label(row[OBJECT_KEY])
            except Exception:                                # noqa: BLE001
                report["missing"] += 1
        cuts: Dict[int, Dict[str, Any]] = {}
        if wanted:
            for record in cut_objects(
                    source, own, geometry, objects=sorted(set(wanted.values())),
                    object_type=crop_mode,
                    channels_last=not _is_store_field(path)):
                cuts[int(record["object_label"])] = record
        file_name = os.path.basename(path)
        plate, well, field_number = _field_parts(file_name)
        for idx, label in wanted.items():
            record = cuts.get(label)
            if record is None or record.get("pixels") is None:
                report["missing"] += 1
                continue
            crop = np.moveaxis(record["pixels"], 0, -1).astype(np.float32)
            row = here.loc[idx]
            name = crop_name(found_stem, label, crop_mode=crop_mode)
            out = os.path.join(str(dst), str(row.get("split", "train")), name)
            try:
                write(out, crop)
            except Exception as error:                       # noqa: BLE001
                report["missing"] += 1
                report["trouble"].append(
                    f"{found_stem} o{label}: crop not written "
                    f"({type(error).__name__}: {error})")
                continue
            report["written"] += 1
            report["written_rows"].append(idx)
            report["crop_rows"].append({
                "object_id": f"{plate}_{well}_{field_number}_{crop_mode}_{label}",
                "object_type": str(crop_mode), "plate": plate, "well": well,
                "field": field_number, "object_label": int(label),
                **{k: record[k] for k in ("bbox_y0", "bbox_x0", "bbox_y1",
                                          "bbox_x1", "margin_px",
                                          "clipped_at_edge")},
                "source_field": file_name,
                "source_channels": ",".join(map(str, (
                    geometry.channels or range(record["pixels"].shape[0])))),
                "crop_dtype": record["pixels"].dtype.str,
                "zero_outside": geometry.keep == "object",
                "label_classes": str(crop_mode),
                "split": str(row.get("split", "train")),
                "geometry": geometry.to_json()})
    return report


def _open_for_cut(path: str, crop_mode: str, mask_index: Optional[int],
                  mask_dims: Optional[Mapping[str, int]]):
    """``(field, labels)`` for :func:`spacr.crop_store.cut_objects`.

    A store field is opened for windowed reads
    (:func:`spacr.crops.open_merged_field`) and nothing of it is read whole
    but its label plane. An ``.npy`` field (a legacy project) is memory
    mapped.

    :raises Exception: when the field cannot be opened, which the caller
        reports as that field's trouble.
    """
    if _is_store_field(path):
        from .crops import open_merged_field

        field = open_merged_field(path, dict(mask_dims) if mask_dims else None)
        return field, _store_labels(field, crop_mode, mask_index, mask_dims)
    stack = np.load(path, mmap_mode="r")
    if getattr(stack, "ndim", 0) < 3:
        stack = np.asarray(stack)[..., None]
        return stack, np.asarray(stack[..., 0])
    plane = _mask_plane(mask_dims, crop_mode, mask_index)
    return stack, np.asarray(stack[..., plane])


def stream_dataset(settings: Mapping[str, Any], dst: str, *,
                   objects: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Build, save, and execute a streamed-dataset selection.

    Parameters
    ----------
    settings : mapping
        Source, object type, split, channel, and crop-shape settings.
    dst : str
        Dataset destination.
    objects : pandas.DataFrame, optional
        Object table used to build the selection. Merged-array labels are used
        when the table is unavailable.

    Returns
    -------
    dict
        Streaming report augmented with the saved selection-table path.
    """
    merged = str(settings.get("merged_folder")
                 or os.path.join(str(settings.get("src", "")), "merged"))
    table, path = build_selection(
        dst, objects=objects, merged_folder=merged,
        object_array=str(settings.get("object_array") or "cell"),
        test_split=float(settings.get("test_split") or 0.2),
        seed=int(settings.get("random_seed") or 0),
        mask_dims=settings.get("mask_dims"))
    crop_mode = str(settings.get("object_array") or "cell")
    store = _store_of(merged)
    report = stream(
        table, merged, dst, mask_dims=settings.get("mask_dims"),
        channel_arrays=list(settings.get("channel_arrays") or (0, 1, 2)),
        bounding_box=bool(settings.get("bounding_box", True)),
        crop_mode=crop_mode,
        write=(lambda path, array: None) if store is not None else None)
    report["selection"] = path
    if store is not None and report["crop_rows"]:
        # a store project: the set is one pooled crop set in the project
        # store, not a folder of .npy files
        from .crop_store import write_crop_set

        name = str(settings.get("set_name")
                   or os.path.basename(os.path.normpath(str(dst))) or "stream")
        write_crop_set(os.path.dirname(store), name, report["crop_rows"],
                       report["geometry"], pooled=True)
        report["crop_set"] = name
    return report
