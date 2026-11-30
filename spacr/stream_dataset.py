"""Create reproducible training datasets from merged image arrays.

The workflow first records a deterministic object selection table, then
extracts the selected crops from merged arrays. Object types, channels, crop
shape, and train/test allocation are therefore explicit settings rather than
properties of a previously exported directory. Crop names use the same naming
function as the standard object-crop exporter.
"""
from __future__ import annotations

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
    files = sorted(f for f in os.listdir(folder)
                   if f.endswith(".npy") and not f.startswith(".")) \
        if os.path.isdir(folder) else []
    if not files:
        raise FileNotFoundError(
            f"{folder} holds no .npy stack, so the object numbers cannot be "
            f"read and there is nothing to stream")

    from .dependent_join import parts_from_path
    from .schema import COLUMN_KEY, FIELD_KEY, OBJECT_KEY, PLATE_KEY, ROW_KEY

    rows: List[Dict[str, Any]] = []
    for name in files:
        try:
            stack = np.load(os.path.join(folder, name), mmap_mode="r")
        except Exception:                                    # noqa: BLE001
            LOG.debug("could not read %s", name, exc_info=True)
            continue
        plane = stack[..., _mask_plane(mask_dims, object_array, mask_index)] \
            if getattr(stack, "ndim", 0) >= 3 else stack
        labels = np.unique(np.asarray(plane))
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
    from .crop_source import crop_object

    data = np.asarray(stack)
    if data.ndim == 2:
        data = data[..., None]
    planes = list(channels) if channels else list(range(data.shape[2]))
    return crop_object(data, np.asarray(mask), int(label),
                       channels=planes,
                       shape="bounding_box" if bounding_box else "object")



def _field_stem(row) -> str:
    """Return the canonical field stem used in crop names."""
    from .schema import COLUMN_KEY, FIELD_KEY, PLATE_KEY, ROW_KEY

    parts = [str(row.get(key, "") or "")
             for key in (PLATE_KEY, ROW_KEY, COLUMN_KEY, FIELD_KEY)]
    return "_".join(p for p in parts if p)


def _stem_of(row) -> str:
    """Return the recorded source stem or reconstruct it from identifiers."""
    source = str(row.get("source", "") or "")
    if source.startswith("npy:"):
        return os.path.splitext(source.split(":", 1)[1].strip())[0]
    return _field_stem(row)


def _stack_for(merged_folder: str, stem: str) -> Optional[str]:
    """Find an exact field, or its single unambiguous suffixed legacy array.

    Identifier and acquisition-well spellings are equivalent. A suffix must
    start at an underscore boundary; missing fields, empty stems and
    multiple candidate timepoints return ``None`` instead of borrowing data.
    """
    wanted = str(stem)
    if not wanted or not os.path.isdir(str(merged_folder)):
        return None
    names = sorted(name for name in os.listdir(str(merged_folder))
                   if name.endswith(".npy") and not name.startswith("."))
    well = _well_spelling(wanted)
    spellings = (wanted, well) if well and well != wanted else (wanted,)
    for spelling in spellings:
        for name in names:
            if os.path.splitext(name)[0] == spelling:
                return os.path.join(str(merged_folder), name)
    candidates = [name for name in names
                  if any(name.startswith(spelling + "_") for spelling in spellings)]
    if len(candidates) == 1:
        return os.path.join(str(merged_folder), candidates[0])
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
           write=None) -> Dict[str, Any]:
    """Write crops described by a saved selection table.

    Each merged field is loaded once and all selected objects from that field
    are extracted before advancing. Missing or ambiguous field matches are
    reported as missing crops; a different field is never used as a fallback.

    Parameters
    ----------
    selection : pandas.DataFrame
        Selection produced by :func:`build_selection`.
    merged_folder : str
        Directory containing merged ``.npy`` arrays.
    dst : str
        Destination for split-specific crop directories.
    channel_arrays : sequence of int, default=(0, 1, 2)
        Image channels to retain.
    mask_index : int, optional
        Mask plane index. The final plane is used when omitted.
    bounding_box : bool, default=True
        Whether crops retain every pixel in the object bounding box.
    crop_mode : str, default="cell"
        Object type used for crop naming.
    write : callable, optional
        Function accepting ``(path, array)``. The default writes NumPy arrays.

    Returns
    -------
    dict
        Written and missing crop counts, processed field count, destination
        folders, and per-field problems.
    """
    from .schema import OBJECT_KEY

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
                              "written_rows": []}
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

    for stem, here in frame.groupby("_stem", sort=True):
        path = _stack_for(merged_folder, str(stem))
        found_stem = (os.path.splitext(os.path.basename(path))[0]
                      if path else str(stem))
        if path is None:
            report["missing"] += int(len(here))
            report["trouble"].append(f"no merged stack for {stem}")
            continue
        try:
            stack = np.load(path)
        except Exception as error:                           # noqa: BLE001
            report["missing"] += int(len(here))
            report["trouble"].append(f"{stem}: {type(error).__name__}")
            continue
        report["fields"] += 1
        plane = _mask_plane(mask_dims, crop_mode, mask_index)
        mask = stack[..., plane] if getattr(stack, "ndim", 0) >= 3 else stack
        for idx, row in here.iterrows():
            try:
                from .crops import object_label

                label = object_label(row[OBJECT_KEY])
            except Exception:                                # noqa: BLE001
                report["missing"] += 1
                continue
            crop = cut(stack, mask, label, bounding_box=bounding_box,
                       channels=list(channel_arrays))
            if crop is None:
                report["missing"] += 1
                continue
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
    return report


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
    report = stream(
        table, merged, dst, mask_dims=settings.get("mask_dims"),
        channel_arrays=list(settings.get("channel_arrays") or (0, 1, 2)),
        bounding_box=bool(settings.get("bounding_box", True)),
        crop_mode=str(settings.get("object_array") or "cell"))
    report["selection"] = path
    return report
