"""Build an annotation set and register it for annotating (item 1076: index only).

A generated set is rows of the project ``crop_sets`` table (object id, source field, box):
no picture, ``.npy`` or ``png_list_N`` is written, and Annotate cuts each crop when it shows it.
Older ``png_list_N`` sets stay listed: annotations editable, pixels read-only. The
``png_list`` helpers below (:func:`write_png_list` ...) remain for those legacy tables.


Annotation works on single-object crops. Producing them with Measure means
running it over a whole plate -- about twenty minutes for 52 fields on a
30-core machine -- and running it again to cut the crops differently.

Every field's objects are already described twice over once Measure has run:
by the label masks inside the merged arrays, and by the coordinate columns in
``measurements.db``. Either is enough to cut crops from, so a second set can be
built in seconds without measuring anything again.

The two routes produce different crops:

* ``array`` reads the object masks out of the merged stacks, so it can cut to
  the object itself -- masked, or to its bounding box;
* ``database`` reads the coordinate columns, which are all the database
  stores, so it can only produce a bounding box.

Comparing the two is therefore only meaningful with ``bounding_box=True``.
:func:`spacr.annotation_dataset` says so in the settings it accepts, and the
GUI says it beside the picker.

"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .database_concurrency import connect as connect_database
from .tabular import read_database

LOG = logging.getLogger("spacr.annotation_dataset")

__all__ = [
    "PNG_TABLE_BASE",
    "STREAM_SOURCES",
    "next_png_table",
    "filter_selection",
    "png_list_frame",
    "write_png_list",
    "generate_annotation_dataset",
    "CROP_SET_PREFIX",
    "AnnotationSet",
    "AnnotationSetModel",
    "CropSetSource",
    "annotation_sets",
    "is_crop_set",
    "store_view",
]

#: The table the annotation viewer reads. See `spacr.agreement.PNG_TABLE`.
PNG_TABLE_BASE = "png_list"

#: Where the objects can be read from, as ``(value, label)``.
#:
#: The names match `stream_dataset.STREAM_METHODS` in meaning but not in
#: spelling -- that module says "column" for what a user calls the database.
STREAM_SOURCES: Tuple[Tuple[str, str], ...] = (
    ("array", "the object masks in the merged arrays"),
    ("database", "the coordinate columns in measurements.db"),
)

#: ``png_list`` as `measure_crop` writes it. Matching it exactly is what lets
#: the annotation viewer open a streamed set without knowing how it was made.
PNG_LIST_COLUMNS: Tuple[str, ...] = (
    "png_path", "file_name", "plateID", "rowID", "columnID", "fieldID",
    "prcfo", "cell_id", "annotate",
)

_TABLE_SUFFIX = re.compile(r"^png_list(?:_(\d+))?$")


def next_png_table(connection: sqlite3.Connection) -> str:
    """Return the table name a new annotation set should be written under.

    ``png_list`` when it is free, then ``png_list_2``, ``png_list_3`` and so
    on. An existing set is never overwritten: it may already carry
    annotations, and those are hand-made and unrecoverable.

    The caller must hold a write transaction. Choosing a name and creating the
    table are two steps, and two runs started together would otherwise choose
    the same one. :func:`write_png_list` does this correctly; call it rather
    than this.

    :param connection: an open connection to the measurements database.
    :returns: the free table name.
    """
    taken = set()
    for (name,) in connection.execute(
            "select name from sqlite_master where type in ('table', 'view')"):
        match = _TABLE_SUFFIX.match(str(name))
        if match:
            taken.add(int(match.group(1) or 1))
    number = 1
    while number in taken:
        number += 1
    return PNG_TABLE_BASE if number == 1 else f"{PNG_TABLE_BASE}_{number}"


def filter_selection(selection: pd.DataFrame,
                     settings: Mapping[str, Any]) -> pd.DataFrame:
    """Drop objects a run would not have cropped.

    The predicates are the ones `measure_crop` applies, so a streamed set and
    a measured one describe the same population. They are expressed against the
    selection table's columns rather than against a measurement frame, because
    the array route has no measurements -- only labels and geometry.

    Recognised settings, each optional and each skipped when absent:

    ``{object}_min_size`` / ``{object}_max_size``
        Object area in pixels. ``0`` and ``None`` both mean "no bound", which
        is what the Measure panel writes for an unset field -- treating 0 as a
        real minimum would drop nothing and look like it had worked.
    ``wells`` / ``exclude_wells``
        Well ids to keep or drop, as ``rowID+columnID`` pairs or as plain
        well names.
    ``max_objects``
        A cap, applied LAST and deterministically (by the sort the selection
        already has), so a capped set is reproducible.

    :param selection: a selection table from :mod:`spacr.stream_dataset`.
    :param settings: the run settings.
    :returns: a new frame; the input is not modified.
    """
    if selection is None or not len(selection):
        return selection
    frame = selection.copy()
    object_type = str(settings.get("object_array") or "cell")

    area = None
    for candidate in ("area", f"{object_type}_area", "object_area"):
        if candidate in frame.columns:
            area = candidate
            break
    if area is not None:
        minimum = settings.get(f"{object_type}_min_size")
        maximum = settings.get(f"{object_type}_max_size")
        if minimum:
            frame = frame[frame[area] >= float(minimum)]
        if maximum:
            frame = frame[frame[area] <= float(maximum)]

    keep = settings.get("wells")
    drop = settings.get("exclude_wells")
    if keep or drop:
        names = _well_names(frame)
        if keep:
            frame = frame[names.isin({str(w) for w in keep})]
            names = _well_names(frame)
        if drop:
            frame = frame[~names.isin({str(w) for w in drop})]

    cap = settings.get("max_objects")
    if cap:
        frame = frame.head(int(cap))
    return frame.reset_index(drop=True)


def _well_names(frame: pd.DataFrame) -> pd.Series:
    """Well ids as one comparable string per row."""
    if "well" in frame.columns:
        return frame["well"].astype(str)
    row = frame["rowID"].astype(str) if "rowID" in frame.columns else ""
    column = frame["columnID"].astype(str) if "columnID" in frame.columns else ""
    return (row + column) if len(frame) else pd.Series([], dtype=str)


def png_list_frame(selection: pd.DataFrame, paths: Sequence[str]) -> pd.DataFrame:
    """The rows the annotation viewer reads, in `measure_crop`'s own schema.

    :param selection: the filtered selection table.
    :param paths: the written crop path for each of its rows, in order.
    :returns: a frame with exactly :data:`PNG_LIST_COLUMNS`.
    """
    if selection is None or not len(selection):
        return pd.DataFrame(columns=list(PNG_LIST_COLUMNS))
    frame = selection.reset_index(drop=True).copy()
    if len(paths) != len(frame):
        raise ValueError(
            f"{len(paths)} crop paths for {len(frame)} selected objects; the "
            "two must correspond row for row or the table would name the "
            "wrong picture for an object")
    out = pd.DataFrame({
        "png_path": [str(p) for p in paths],
        "file_name": [os.path.basename(str(p)) for p in paths],
        "plateID": frame.get("plateID", ""),
        "rowID": frame.get("rowID", ""),
        "columnID": frame.get("columnID", ""),
        "fieldID": frame.get("fieldID", ""),
        "cell_id": ["o" + str(v) for v in frame.get("objectID", [])],
    })
    out["fieldID"] = out["fieldID"].astype(str)
    out["prcfo"] = (out["plateID"].astype(str) + "_"
                    + out["rowID"].astype(str) + "_"
                    + out["columnID"].astype(str) + "_f"
                    + out["fieldID"].str.lstrip("f") + "_"
                    + out["cell_id"].astype(str))
    out["annotate"] = None
    return out[list(PNG_LIST_COLUMNS)]


def reserve_png_table(db_path: str) -> str:
    """Claim the next free table name by creating it, empty.

    The name is reserved before the crops are cut, so the folder they are
    written into can be named to match: `png_list_2` gets `data_2`. Deriving
    the folder from the table is what makes a set on disk traceable to the set
    in the database -- with two independent counters they drift the first time
    either is deleted, and then nothing says which folder a table describes.

    Creating the table is what reserves it: two runs started together would
    otherwise choose the same name, and the second would fail on insert after
    it had already written a folder full of crops.

    :param db_path: the measurements database.
    :returns: the reserved table name.
    """
    connection = connect_database(str(db_path))
    try:
        connection.execute("BEGIN IMMEDIATE")
        name = next_png_table(connection)
        columns = ", ".join(f'"{c}"' for c in PNG_LIST_COLUMNS)
        connection.execute(f'CREATE TABLE "{name}" ({columns})')
        connection.execute("COMMIT")
    except Exception:
        try:
            connection.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        connection.close()
    return name


def crops_folder_for(table: str) -> str:
    """The crop folder that belongs to ``table``.

    ``png_list`` -> ``data``; ``png_list_2`` -> ``data_2``. The suffix is
    carried across rather than counted again, so the pair cannot drift.
    """
    suffix = str(table)[len(PNG_TABLE_BASE):]
    return "data" + suffix


def write_png_list(db_path: str, frame: pd.DataFrame, *,
                   table: Optional[str] = None) -> str:
    """Write an annotation set into the measurements database.

    The name is chosen and the table created inside one transaction, so two
    runs started together cannot pick the same one. A caller that already
    reserved a name with :func:`reserve_png_table` passes it as ``table``.

    :param db_path: the measurements database.
    :param frame: rows as :func:`png_list_frame` builds them.
    :param table: a name already reserved.
    :returns: the table actually written.
    """
    connection = connect_database(str(db_path))
    try:
        connection.execute("BEGIN IMMEDIATE")
        name = table or next_png_table(connection)
        columns = ", ".join(f'"{c}"' for c in PNG_LIST_COLUMNS)
        if table is None:
            connection.execute(f'CREATE TABLE "{name}" ({columns})')
        placeholders = ", ".join("?" for _ in PNG_LIST_COLUMNS)
        connection.executemany(
            f'INSERT INTO "{name}" ({columns}) VALUES ({placeholders})',
            [tuple(None if pd.isna(v) else v for v in row)
             for row in frame[list(PNG_LIST_COLUMNS)].itertuples(index=False)])
        connection.execute("COMMIT")
    except Exception:
        try:
            connection.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        connection.close()
    LOG.info("wrote %d rows to %s in %s", len(frame), name, db_path)
    return name


def _legacy_png_tables(path: str) -> List[str]:
    """The ``png_list`` tables of a legacy SQLite file (empty when it has none or is unreadable)."""
    try:
        with contextlib.closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as probe:
            return [str(r[0]) for r in probe.execute("select name from sqlite_master where type = 'table'")
                    if _TABLE_SUFFIX.match(str(r[0]))]
    except sqlite3.Error:
        return []


def next_set_name(project: str) -> str:
    """The first free ``annotation_N`` name among the project crop sets.

    :param project: the project folder.
    """
    from .crop_store import crop_set_names

    taken = set(crop_set_names(project))
    number = 1
    while f"annotation_{number}" in taken:
        number += 1
    return f"annotation_{number}"


def generate_annotation_dataset(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Select objects and save them as an index-only crop set (item 1076).

    Nothing is cut and nothing is written as a picture: no ``png_list_N``, no
    ``data_N/`` folder, no ``.npy`` or ``.png``. The set is rows of the
    project ``crop_sets`` table (:func:`spacr.crop_store.write_crop_set`),
    each with its object id, its source field and its box; Annotate cuts a
    crop when it shows it (:func:`spacr.crop_store.read_crops` with
    :func:`store_view`).

    :param settings: needs ``src`` (the plate folder) and accepts
        ``stream_source`` (:data:`STREAM_SOURCES`), ``object_array``,
        ``channel_arrays``, ``bounding_box``, ``mask_dims``, ``set_name``,
        the filtration keys :func:`filter_selection` reads. ``png_size`` is accepted and
        ignored: no PNG is written, the store view shows each crop at its own size.
    :returns: ``written`` (objects in the set), ``missing``, ``fields``,
        ``folders`` (always empty), ``set`` (the set name), ``table`` (what
        Annotate opens: :data:`CROP_SET_PREFIX` + the name) and ``trouble``.
    """
    from .crop_store import CropGeometry, _field_parts, cut_objects, write_crop_set
    from .crops import open_merged_field
    from .stream_dataset import (_stack_for, _stem_of, selection_from_arrays,
                                 selection_from_objects)

    source = str(settings.get("stream_source") or "array").lower()
    src = str(settings.get("src") or "")
    merged = str(settings.get("merged_folder") or os.path.join(src, "merged"))
    database = str(settings.get("database")
                   or os.path.join(src, "measurements", "measurements.db"))
    object_type = str(settings.get("object_array") or "cell")
    mask_dims = settings.get("mask_dims")
    failed = {"written": 0, "missing": 0, "fields": 0, "folders": [],
              "table": "", "set": ""}

    from .measurement_store import legacy_database

    legacy = legacy_database(database)
    if legacy is not None and _legacy_png_tables(legacy):
        # A crop set creates the store catalog beside measurements.db, and from then on the
        # engine reads the store and no longer sees the png_list tables of the old file.
        return {**failed, "trouble": [
            f"{database} is a legacy SQLite database that holds png_list tables. Convert the "
            "project to the spaCR store first (spacr.store.migrate_sqlite); until then a new "
            "crop set would hide those tables and their annotations."]}

    if source == "database":
        objects = read_objects_from_database(database, object_type)
        if objects is None or not len(objects):
            return {**failed, "trouble": [f"no {object_type} rows in {database}"]}
        selection = selection_from_objects(
            objects, object_array=object_type,
            test_split=float(settings.get("test_split") or 0.0),
            seed=int(settings.get("random_seed") or 0))
    else:
        selection = selection_from_arrays(
            merged, object_array=object_type,
            test_split=float(settings.get("test_split") or 0.0),
            seed=int(settings.get("random_seed") or 0), mask_dims=mask_dims)
    selection = filter_selection(selection, settings)
    if not len(selection):
        return {**failed, "trouble": ["every object was filtered out"]}

    bounding_box = True if source == "database" else bool(settings.get("bounding_box", True))
    channels = [int(c) for c in (settings.get("channel_arrays") or (0, 1, 2))]
    geometry = CropGeometry(box="bbox", margin=0, edge="clip",
                            keep="all" if bounding_box else "object", channels=tuple(channels))
    name = str(settings.get("set_name") or settings.get("table") or "") or next_set_name(src)

    by_field: Dict[str, List[Tuple[int, str, str]]] = {}
    for index, row in selection.iterrows():
        by_field.setdefault(_stem_of(row), []).append(
            (int(index), str(row["objectID"]), str(row.get("split", ""))))
    rows: List[Dict[str, Any]] = []
    missing, fields = 0, 0
    for stem, members in by_field.items():
        path = _stack_for(merged, stem)
        if path is None:
            missing += len(members)
            continue
        try:
            dims = dict(mask_dims or {})
            if object_type not in dims:
                # the selection took the last plane (stream_dataset._mask_plane); so does the cut
                dims[object_type] = int(np.load(path, mmap_mode="r").shape[2]) - 1
            field = open_merged_field(path, mask_dims=dims)
            labels = field.mask_plane(object_type)
            wanted = {int(label): (split) for _i, label, split in members}
            cut = list(cut_objects(None, labels, geometry, objects=sorted(wanted),
                                   object_type=object_type))
        except Exception:                                    # noqa: BLE001
            LOG.warning("could not read the objects of %s", path, exc_info=True)
            missing += len(members)
            continue
        fields += 1
        plate, well, number = _field_parts(os.path.basename(path))
        found = {int(c["object_label"]) for c in cut}
        missing += len(wanted) - len(found)
        def _row(crop):
            """The crop-set row of one cut object: its own id, its field, its box and its split."""
            label = int(crop["object_label"])
            return {
                "object_id": f"{plate}_{well}_{number}_{object_type}_{label}",
                "object_type": object_type, "plate": plate, "well": well,
                "field": number, "object_label": label,
                "source_field": os.path.basename(path),
                "source_channels": ",".join(str(c) for c in channels),
                "crop_dtype": np.dtype(field.crop_dtype).str,
                "zero_outside": not bounding_box, "label_classes": object_type,
                "split": wanted[label], "annotate": None, "class": None,
                **{k: crop[k] for k in ("bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1",
                                        "margin_px", "clipped_at_edge")}}

        rows.extend(_row(crop) for crop in cut)
    report: Dict[str, Any] = {"written": len(rows), "missing": missing, "fields": fields,
                              "folders": [], "set": "", "table": "", "trouble": []}
    if not rows:
        report["trouble"].append("no selected object was found in its field; no set written")
        return report
    write_crop_set(src, name, rows, geometry, pooled=False)
    report.update(set=name, table=CROP_SET_PREFIX + name)
    if missing:
        LOG.warning("%d of %d selected objects are not in the set (missing field or object "
                    "absent from its mask)", missing, len(selection))
    return report


#: The ``table`` value Annotate uses for a crop set: ``crop_sets:<set name>``.
CROP_SET_PREFIX = "crop_sets:"


def is_crop_set(table: Any) -> bool:
    """Whether ``table`` names a crop set (not a ``png_list`` table).

    :param table: the ``png_table`` value Annotate holds.
    """
    return str(table or "").startswith(CROP_SET_PREFIX)


_STORE_VIEW = None


def store_view():
    """The view Annotate shows a crop set with: per-channel 0.1-99.9 stretch, 8-bit, aspect kept."""
    global _STORE_VIEW
    if _STORE_VIEW is None:
        from .crops import CropView

        _STORE_VIEW = CropView(stretch="display", to="uint8")
    return _STORE_VIEW


def project_of(db_path: str) -> str:
    """The project folder of a ``measurements/measurements.db`` path."""
    return os.path.dirname(os.path.dirname(os.path.abspath(str(db_path))))


@dataclass(frozen=True)
class AnnotationSet:
    """One set Annotate can open.

    :param name: the crop-set name, or the ``png_list`` table name.
    :param kind: ``'crop_set'`` (index only, pixels cut on read) or ``'png_list'`` (legacy).
    :param table: what Annotate stores in its ``png_table`` setting.
    :param count: objects in the set.
    :param pixels_editable: always False: a legacy set keeps its PNGs read-only and a crop
        set has no pixels of its own. Annotations are editable in both.
    """

    name: str
    kind: str
    table: str
    count: int
    pixels_editable: bool = False


def annotation_sets(project: str) -> List[AnnotationSet]:
    """Every set a project offers Annotate: its crop sets, then its legacy ``png_list`` tables.

    :param project: the project folder.
    """
    from .crop_store import crop_set_names, read_crop_set

    found = [AnnotationSet(n, "crop_set", CROP_SET_PREFIX + n, len(read_crop_set(project, n)))
             for n in crop_set_names(project)]
    database = os.path.join(str(project), "measurements", "measurements.db")
    try:
        from .measurement_store import tables as measurement_tables

        names = sorted(t for t in measurement_tables(database) if _TABLE_SUFFIX.match(str(t)))
    except Exception:                                        # noqa: BLE001
        names = []
    if os.path.isfile(database):
        try:
            with contextlib.closing(sqlite3.connect(f"file:{database}?mode=ro", uri=True)) as probe:
                names = sorted(set(names) | {r[0] for r in probe.execute(
                    "select name from sqlite_master where type = 'table'")
                    if _TABLE_SUFFIX.match(str(r[0]))})
        except sqlite3.Error:
            pass
    for table in names:
        from .qt.annotate_engine import count_rows

        found.append(AnnotationSet(str(table), "png_list", str(table), count_rows(database, table=str(table))))
    return found


class CropSetSource:
    """Crops of one crop set for the Annotate grid: the store view, cut on read, aspect kept."""

    kind = "ome-zarr"
    keeps_aspect = True

    def __init__(self, project: str, name: str):
        """Load the set rows once; pixels are cut per request.

        :param project: the project folder.
        :param name: the crop-set name.
        """
        from .crop_store import read_crop_set

        self.project, self.name = str(project), str(name)
        self._rows = {str(r["object_id"]): r for r in read_crop_set(self.project, self.name)}

    def rows(self) -> List[Dict[str, Any]]:
        """The set rows in stored order."""
        return list(self._rows.values())

    def _row(self, row: Any) -> Mapping[str, Any]:
        """The set row of an ``{object_id: ...}`` request."""
        return self._rows[str(row["object_id"] if isinstance(row, Mapping) else row)]

    def get(self, row: Any) -> np.ndarray:
        """``(h, w, 3)`` uint8: the crop as the store view shows it.

        :param row: ``{"object_id": ...}`` or the object id.
        """
        from .crop_store import read_crops

        return read_crops(self.project, [self._row(row)], view=store_view())[0]

    def get_raw(self, row: Any):
        """``(pixels (C, h, w), mask (h, w))`` as stored or cut.

        :param row: ``{"object_id": ...}`` or the object id.
        """
        from .crop_store import read_crops

        return read_crops(self.project, [self._row(row)])[0]


class AnnotationSetModel:
    """Annotate view of one set: the same calls for a crop set and a legacy ``png_list``.

    Annotations are editable in both. Pixels: a crop set is cut on read
    (:func:`store_view`); a legacy set shows its PNGs and never writes them.
    """

    def __init__(self, project: str, entry: Any, column: str = "annotate"):
        """Open a set.

        :param project: the project folder.
        :param entry: an :class:`AnnotationSet` or its ``table`` string.
        :param column: the annotation column.
        """
        table = entry.table if isinstance(entry, AnnotationSet) else str(entry)
        self.project, self.table, self.column = str(project), table, column
        self.database = os.path.join(self.project, "measurements", "measurements.db")
        self.crop_set = is_crop_set(table)
        self.name = table[len(CROP_SET_PREFIX):] if self.crop_set else table
        self.source = CropSetSource(self.project, self.name) if self.crop_set else None

    def count(self) -> int:
        """How many objects the set holds."""
        if self.crop_set:
            return len(self.source.rows())
        from .qt.annotate_engine import count_rows

        return count_rows(self.database, table=self.table)

    def page(self, offset: int, size: int) -> List[Tuple[str, Optional[int]]]:
        """``(identity, annotation)`` rows in stored order: object ids, or ``png_path`` for legacy.

        :param offset: rows to skip.
        :param size: rows to return.
        """
        if self.crop_set:
            rows = self.source.rows()[int(offset):int(offset) + int(size)]
            return [(str(r["object_id"]), None if r.get("annotate") is None else int(r["annotate"]))
                    for r in rows]
        from .qt.annotate_engine import fetch_page

        return fetch_page(self.database, self.column, offset, size, table=self.table)

    def crops(self, identities: Sequence[str]) -> List[np.ndarray]:
        """The pictures of some identities, ``(h, w, 3)`` uint8.

        :param identities: object ids (crop set) or ``png_path`` values (legacy).
        """
        if self.crop_set:
            return [self.source.get(i) for i in identities]
        from .qt.annotate_engine import load_crop_image

        return [np.asarray(load_crop_image(str(p), db_path=self.database)) for p in identities]

    def annotate(self, values: Mapping[str, Optional[int]]) -> int:
        """Write annotations by identity; pixels are never touched. Returns the rows changed.

        :param values: ``{identity: class or None}``.
        """
        if self.crop_set:
            from .crop_store import annotate_crop_set

            changed = annotate_crop_set(self.project, self.name, dict(values))
            self.source = CropSetSource(self.project, self.name)
            return changed
        from .qt.annotate_engine import SaveWorker

        worker = SaveWorker(self.database, self.column, table=self.table)
        worker.start()
        worker.submit(dict(values))
        worker.stop(wait=True)
        return len(values)

    def class_counts(self) -> List[Tuple[int, int]]:
        """``(class, count)`` of the annotated rows."""
        if self.crop_set:
            counts: Dict[int, int] = {}
            for r in self.source.rows():
                if r.get("annotate") is not None:
                    counts[int(r["annotate"])] = counts.get(int(r["annotate"]), 0) + 1
            return sorted(counts.items())
        from .qt.annotate_engine import class_counts

        return class_counts(self.database, self.column, table=self.table)

    def clear(self) -> None:
        """Remove every annotation of the set."""
        if self.crop_set:
            from .crop_store import annotate_crop_set

            annotate_crop_set(self.project, self.name,
                              {str(r["object_id"]): None for r in self.source.rows()})
            self.source = CropSetSource(self.project, self.name)
            return
        from .qt.annotate_engine import clear_column

        clear_column(self.database, self.column, table=self.table)


def read_objects_from_database(db_path: str, object_type: str
                               ) -> Optional[pd.DataFrame]:
    """The object table a streamed set can be built from.

    :param db_path: the measurements database.
    :param object_type: ``cell``, ``nucleus``, ``pathogen`` …
    :returns: the rows, or ``None`` when the table is not there.
    """
    if not os.path.isfile(str(db_path)):
        return None
    try:
        frame, = read_database(
            db_path,
            object_type,
            canonicalise=False,
            report=None,
            migrate=False,
            read_only=True,
        )
    except ValueError as error:
        if str(error).startswith("Table not found in database:"):
            return None
        raise
    return frame
