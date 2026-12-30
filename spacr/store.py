"""The spaCR store: Parquet tables, Zarr crops and one DuckDB catalog.

A project folder holds one table per object class under
``tables/<class>/plate=<P>/well=<W>/part-<N>.parquet``, one crop store per
well under ``crops/plate=<P>/well=<W>.zarr`` and the catalog
``spacr.duckdb``, which registers every file with its row count and sha256
and defines one view per table over the registered files only.

Each well writes its own files with :func:`write_part` (a temporary name, an
atomic rename, then a manifest), so wells write in parallel without a lock.
:func:`register` adds every waiting manifest to the catalog in one
transaction. :func:`open` reads the registry and answers queries through an
in-memory DuckDB, so a reader never holds the catalog. A folder holding only
an older ``measurements.db`` opens through the same API.
"""
from __future__ import annotations

import atexit
import builtins
import contextlib
import contextvars
import datetime
import functools
import glob
import hashlib
import json
import logging
import math
import os
import re
import sys
import threading as _threading
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import (Any, Dict, Iterator, List, Mapping, Optional, Sequence,
                    Tuple)

import numpy as np

__all__ = ["StoreError", "DtypeChangeError", "NulledColumnError", "column_values", "NULLABLE_COLUMNS", "Store", "open", "writer", "WellWriter",
           "write_table", "write_part", "register", "cleanup", "CATALOG",
           "SCHEMA_VERSION", "edit", "journal", "EditJournal",
           "ensure_columns", "undo", "compact", "write_scores", "append_rows",
           "activate", "transaction", "Transaction", "migrate_legacy",
           "FOLD_EVERY"]

#: The catalog's file name at the project root.
CATALOG = "spacr.duckdb"

#: The layout version written into every registry row.
SCHEMA_VERSION = 1

#: Rows per Parquet row group, before the byte cap. A scattered lookup reads
#: whole row groups, so 8,192 rows keep a point read of one cell at
#: 1/16 of the 131,072-row group it replaced; the page index and the column
#: statistics keep full scans as fast (benchmark, 100M x 300: a single-cell
#: read touched one 50,000-row group, 0.40 s).
_ROW_GROUP_ROWS = 8192

#: The most uncompressed bytes one row group may hold.
_ROW_GROUP_BYTES = 64 * 2 ** 20

#: Rows per row group of a key table, which holds only narrow columns.
_KEYS_GROUP_ROWS = 131072

#: The most bytes :meth:`Store.query` holds from its fallback scan before it
#: stops and names :meth:`Store.batches`.
_QUERY_BYTES = 8 * 2 ** 30

#: Rows per Arrow batch the fallback scan of :meth:`Store.query` reads.
_QUERY_BATCH = 8192

#: The file at the project root that holds the store's layout version.
STORE_VERSION_FILE = "STORE_VERSION"

#: The lock file :func:`register` holds while it writes the catalog.
_LOCK = ".spacr-register.lock"

#: Seconds between the log lines of a wait for a lock another live process
#: holds; the wait itself has no limit (item 1258).
_LOCK_WAIT = 120.0

#: Seconds a lock file may stay untouched before it counts as left behind,
#: where its holder cannot be looked up: another computer's (its holder
#: touches it every :data:`_LOCK_BEAT` seconds), or one without a readable
#: holder record.
_LOCK_STALE = 600.0

#: Seconds between the touches of a held lock file.
_LOCK_BEAT = 30.0

#: Seconds a waiting part of another computer's writer is left to it before
#: it counts as left behind (item 1258).
_LEFT_BEHIND = 86400.0

#: ``lock file -> (process, thread)`` of the locks this process holds.
_LOCKS_HELD: Dict[str, tuple] = {}

#: Cells per Zarr chunk.
_CROP_CHUNK = 256

_POINTER = ("crop_store", "crop_index")
_PARTITION = ("plate", "well")
_PENDING = "_pending"
_KEYS = "__keys"
_ROWS = "__rows"

#: Rows per chunk of a row-major copy. Item 974's micro-benchmark (20,000
#: rows x 10,000 float32, 1,000 random rows read, 4 threads): 4 rows 0.37 s,
#: 8 rows 0.42 s, 16 rows 0.61 s, 32 rows 0.70 s, 64 rows 1.08 s; 16 keeps
#: 6,250 chunk files per 100,000-cell well at a read time within 2x of the
#: smallest chunks.
_ROW_CHUNK = 16
_LOCATORS = ("_part", "_row_group", "_group_row")

#: The most rows (or 2 % of the table) a selection may hold to be read from
#: the row-major copy, or row group by row group when it asks for at most
#: :data:`_NARROW_COLUMNS` columns.
_LOOKUP_ROWS = 20_000

#: The most columns a scattered selection may ask for on the row-group path.
_NARROW_COLUMNS = 64

#: The largest share of the table's row groups a wide selection may touch
#: and still be read row group by row group; above it DuckDB scans the view.
_TOUCHED_GROUPS = 0.25

#: The most rows the key table is asked to locate before DuckDB takes over.
_LOCATE_MAX = 2_000_000
_LEGACY_NAMES = ("measurements.db", os.path.join("measurements",
                                                 "measurements.db"))

#: The recorded storage dtype of each measurement column, each measured on
#: its own by ``tools/measure_store_dtypes.py`` (the map names the plate,
#: well and cells it was measured on).
_DTYPE_MAP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "resources", "data", "store_dtypes.json")

#: The object classes a column name may start with; any module's.
_COMPARTMENTS = ("cell", "nucleus", "cytoplasm", "pathogen")

#: The integer types a column may be stored in, narrowest first.
_INT_LADDER = ("uint8", "int8", "uint16", "int16", "uint32", "int32",
               "int64")


class StoreError(ValueError):
    """A store that cannot be read or written as asked; the message says why."""


class DtypeChangeError(StoreError):
    """A rewrite would change the stored type of a column a registered part holds (item 1195).

    A registered part keeps every column's Arrow type; only the columns its
    caller names (``retypes_columns`` of a writer, a repair's verified
    columns) and columns of the Parquet null type may change type.
    """


class _StoreAbsent(StoreError):
    """There is no store, or no such table in it (item 1258).

    The one store error a reader may answer with "nothing there"; any other
    means that the rows could not be read, not that there are none.
    """


class _StoreBusy(StoreError):
    """The store could not be read or written now, because another process held it (item 1258).

    Never a sign that a table or a store is absent: a reader that answers
    "nothing there" to :class:`StoreError` lets this one through.
    """


def _require(name: str):
    """Import ``name`` or refuse with the install hint."""
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError as missing:
        raise StoreError(
            f"the spaCR store needs {name}, which is part of spaCR's core "
            f"install on Python 3.10 and later; install it with "
            f"'pip install {name}'") from missing


def _ident(name: str) -> str:
    """A SQL identifier in double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


def _literal(text: str) -> str:
    """A SQL string literal."""
    return "'" + str(text).replace("'", "''") + "'"


def _encoded(value: Any) -> str:
    """A partition value as it appears in a folder name."""
    return urllib.parse.quote(str(value), safe="")


def _now() -> str:
    """The current UTC time in ISO format."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


def _sha256(path: str) -> str:
    """The sha256 of one file."""
    from .checkpoint import file_hash

    return file_hash(path, "sha256", 8 * 2 ** 20)


def _fingerprint(path: str) -> Dict[str, Any]:
    """``sha256``, ``bytes`` and ``mtime_ns`` of a file or a Zarr folder.

    A folder's hash runs over every file's relative path and sha256 in
    sorted order; its size is the sum and its mtime the newest.
    """
    if os.path.isfile(path):
        stat = os.stat(path)
        return {"sha256": _sha256(path), "bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns)}
    digest = hashlib.sha256()
    total, newest = 0, 0
    for name in sorted(_folder_files(path)):
        full = os.path.join(path, name)
        stat = os.stat(full)
        total += int(stat.st_size)
        newest = max(newest, int(stat.st_mtime_ns))
        digest.update(name.encode("utf-8") + b"\0" + _sha256(full).encode())
    return {"sha256": digest.hexdigest(), "bytes": total, "mtime_ns": newest}


def _folder_files(path: str) -> List[str]:
    """Every file under ``path``, relative, with ``/`` separators."""
    found = []
    for folder, _dirs, files in os.walk(path):
        for name in files:
            rel = os.path.relpath(os.path.join(folder, name), path)
            found.append(rel.replace(os.sep, "/"))
    return found


def _stat(path: str) -> Optional[Dict[str, int]]:
    """``bytes`` and ``mtime_ns`` of a file or folder, or None when absent."""
    if os.path.isfile(path):
        stat = os.stat(path)
        return {"bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    if not os.path.isdir(path):
        return None
    total, newest = 0, 0
    for name in _folder_files(path):
        stat = os.stat(os.path.join(path, name))
        total += int(stat.st_size)
        newest = max(newest, int(stat.st_mtime_ns))
    return {"bytes": total, "mtime_ns": newest}



_log = logging.getLogger(__name__)


def _fsync_dir(path: str) -> None:
    """Flush a directory entry to disk; skipped where a platform cannot."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _seal(project: str, files: List[Dict[str, Any]]) -> None:
    """Make every listed file final and make its entry equal the disk.

    Each file (or every file of a Zarr folder) is fsynced, as is its
    folder; an entry whose size or mtime then differs from the disk is
    fingerprinted again. Called last, so a manifest never records a state
    older than the file it names.
    """
    for entry in files:
        full = os.path.join(project, entry["path"])
        names = ([""] if os.path.isfile(full)
                 else _folder_files(full))
        for name in names:
            target = os.path.join(full, name) if name else full
            _fsync(target)
            _fsync_dir(os.path.dirname(target))
        if _stat(full) != {"bytes": entry["bytes"],
                           "mtime_ns": entry["mtime_ns"]}:
            entry.update(_fingerprint(full))


def _fsync(path: str) -> None:
    """Flush one file to disk; opened writable, as Windows requires."""
    with builtins.open(path, "r+b") as handle:
        os.fsync(handle.fileno())


def _next_name(folder: str, stem: str, suffix: str) -> str:
    """``<stem><N><suffix>`` with N one past the highest in ``folder``.

    Never the number of a part a register just superseded, so a path names
    one file's bytes for as long as a reader's catalog can list it: a
    reader whose catalog is older finds the file gone, never another
    generation's rows under its name (item 1101).
    """
    used = [-1]
    for path in glob.glob(os.path.join(glob.escape(folder),
                                       f"{stem}*{suffix}")):
        middle = os.path.basename(path)[len(stem):-len(suffix)]
        if middle.isdigit():
            used.append(int(middle))
    return f"{stem}{max(used) + 1}{suffix}"


def _row_group_rows(schema, requested: Optional[int]) -> int:
    """Rows per row group: ``requested`` or the default, under the byte cap."""
    rows = int(requested or _ROW_GROUP_ROWS)
    width = 0
    for field in schema:
        try:
            width += max(1, field.type.bit_width // 8)
        except ValueError:
            width += 16
    return max(1024, min(rows, _ROW_GROUP_BYTES // max(1, width)))


#: ``spacr_files.kind`` of a table sealed into the catalog (:mod:`spacr.store_seal`).
_SEALED = "sealed"

#: ``spacr_files.kind`` of the rows that hold a table's data.
_DATA_KINDS = ("parquet", _SEALED)


def _attach_read_only(conn, catalog: str, alias: str, wait: float = 120.0) -> None:
    """ATTACH ``catalog`` read-only as ``alias``, retrying while a writer
    holds it or a detach of ``alias`` is not yet visible to ``conn``."""
    deadline = time.monotonic() + wait
    delay = 0.02
    while True:
        try:
            conn.execute(f"ATTACH {_literal(catalog)} AS {_ident(alias)} (READ_ONLY)")
            return
        except Exception as error:
            waiting = _lock_conflict(error) or (
                f'name "{alias}" already exists' in str(error))
            if not waiting or time.monotonic() > deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def _write_parquet_file(path: str, table) -> None:
    """Write one Arrow table as a part file with the store's encodings
    (:func:`_writer_options`); :func:`spacr.store_seal.unseal` writes parts
    back this way."""
    pq = _require("pyarrow.parquet")
    pq.write_table(table, path, **_writer_options(table.schema))
    _fsync(path)


def _writer_options(schema) -> Dict[str, Any]:
    """The Parquet encodings of a part: zstd, dictionaries, byte-stream split.

    Dictionaries go to the non-float columns; byte-stream split to float32
    and float64 only, because DuckDB 2.0 reads byte-stream-split data only
    for FLOAT, DOUBLE, INT32 and INT64. Statistics are on.
    """
    pa = _require("pyarrow")
    floats = {f.name for f in schema if pa.types.is_floating(f.type)}
    split = [f.name for f in schema if f.name in floats
             and not pa.types.is_float16(f.type)]
    others = [n for n in schema.names if n not in floats]
    return {"compression": "zstd", "write_statistics": True,
            "use_dictionary": others or False,
            "use_byte_stream_split": split or False}


def _arrow_table(frame):
    """``frame`` as a pyarrow Table without its index.

    pandas 3 string columns convert to ``large_string``; they are cast to
    ``string``, the type pandas 2 gives and DuckDB returns, so a part's
    schema does not depend on the pandas version and every read path of
    the store returns the same types.
    """
    pa = _require("pyarrow")
    if isinstance(frame, pa.Table):
        return frame
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if any(pa.types.is_large_string(f.type) for f in table.schema):
        table = table.cast(pa.schema([
            f.with_type(pa.string()) if pa.types.is_large_string(f.type)
            else f for f in table.schema], metadata=table.schema.metadata))
    return table


def _sorted_order(table, sort_by: Sequence[str]) -> np.ndarray:
    """The stable order of ``table`` by ``sort_by``, nulls last."""
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    names = [name for name in sort_by if name in table.column_names]
    if not names:
        return np.arange(table.num_rows)
    if int(str(pa.__version__).split(".")[0]) >= 25:
        return np.asarray(pc.sort_indices(table, sort_keys=[
            (name, "ascending", "at_end") for name in names]))
    return np.asarray(pc.sort_indices(
        table, sort_keys=[(name, "ascending") for name in names],
        null_placement="at_end"))


def _create_crop_array(path: str, shape, dtype, name: str = "crops",
                       chunk_rows: int = _CROP_CHUNK):
    """A Zarr format 2 array under ``path``/``name``, through zarr 2 or 3."""
    zarr = _require("zarr")
    numcodecs = _require("numcodecs")
    chunks = (min(chunk_rows, max(1, shape[0])),) + tuple(shape[1:])
    codec = numcodecs.Zstd(level=3)
    target = os.path.join(path, name)
    if int(str(zarr.__version__).split(".")[0]) >= 3:
        return zarr.create_array(store=target, shape=shape, chunks=chunks,
                                 dtype=dtype, compressors=codec,
                                 zarr_format=2, fill_value=0)
    return zarr.open_array(target, mode="w", shape=shape, chunks=chunks,
                           dtype=dtype, compressor=codec, fill_value=0)


def _write_crops(path: str, crops, order: np.ndarray, masks=None) -> None:
    """Write ``crops[order]`` (and ``masks[order]``) chunk by chunk."""
    os.makedirs(path, exist_ok=True)
    shape = (len(order),) + tuple(crops.shape[1:])
    array = _create_crop_array(path, shape, np.dtype(crops.dtype))
    mask_array = (_create_crop_array(path, (len(order),) + tuple(
        masks.shape[1:]), np.dtype(masks.dtype), "masks")
        if masks is not None else None)
    for start in range(0, len(order), _CROP_CHUNK):
        chosen = order[start:start + _CROP_CHUNK]
        array[start:start + len(chosen)] = np.asarray(crops[chosen])
        if mask_array is not None:
            mask_array[start:start + len(chosen)] = np.asarray(masks[chosen])
    with builtins.open(os.path.join(path, ".zgroup"), "w",
                       encoding="utf-8") as handle:
        json.dump({"zarr_format": 2}, handle)


def write_table(project, table: str, frame, *, plate, well,
                run_id: Optional[str] = None,
                sort_by: Optional[Sequence[str]] = ("object_key", "timeID"),
                key_columns: Optional[Sequence[str]] = None, crops=None,
                crop_rows=None, masks=None,
                row_group_rows: Optional[int] = None,
                row_copy: bool = False, narrow: bool = False,
                channels: Sequence[str] = (),
                adds_columns: Sequence[str] = (),
                retypes_columns: Sequence[str] = ()) -> Dict[str, Any]:
    """Write one well's rows of ``table``, held whole, and leave a manifest.

    The one-shot form of :func:`writer`: the rows are sorted by
    ``sort_by`` (those present, nulls last) and handed to one
    :class:`WellWriter`, which writes them under a temporary name, flushes
    and renames them into ``tables/<table>/plate=<P>/well=<W>/``, puts the
    crops in ``crops/plate=<P>/well=<W>.zarr`` in the same row order (each
    row gets ``crop_store`` and ``crop_index``) and writes the manifest in
    ``_pending/`` last; nothing is visible to readers until
    :func:`register` adds it to the catalog.

    :param project: the project folder.
    :param table: the object class or table, for example ``cell``.
    :param frame: a DataFrame or Arrow table, one row per object.
    :param plate: the plate name.
    :param well: the well name.
    :param run_id: the run this write belongs to.
    :param sort_by: the columns the rows are sorted by, those present.
    :param key_columns: the columns every feature query returns.
    :param crops: an array ``(k, C, H, W)`` indexable by an integer array.
    :param crop_rows: the frame row of each crop; every row when None.
    :param masks: an array ``(k, H, W)`` beside the crops, or None.
    :param row_group_rows: rows per row group, under the byte cap.
    :param row_copy: also write the float columns as a row-major Zarr copy,
        which point lookups of every column read instead of the Parquet part.
    :param narrow: store numeric columns in the recorded dtypes
        (:func:`_stored_types`), guarded by the frame's own ranges.
    :param channels: the run's channel names, for the dtype families.
    :param adds_columns: the columns this part may add to the table.
    :param retypes_columns: the existing columns whose stored type this
        part may change in every registered part (item 1195).
    :returns: the manifest.
    :raises StoreError: when the frame's plate or well disagree with the
        partition, or the crops do not match ``crop_rows``.
    """
    pa = _require("pyarrow")
    data = _arrow_table(frame)
    order = _sorted_order(data, sort_by or ())
    data = data.take(pa.array(order))
    position = None
    if crops is not None:
        rows = (np.arange(len(order)) if crop_rows is None
                else np.asarray(crop_rows, dtype=np.int64))
        if len(rows) != int(crops.shape[0]):
            raise StoreError(
                f"{table}: {crops.shape[0]} crops for {len(rows)} crop rows")
        inverse = np.empty(len(order), dtype=np.int64)
        inverse[order] = np.arange(len(order))
        position = inverse[rows]
    schema = ranges = None
    if narrow:
        schema = data.schema.remove_metadata()
        ranges = _table_ranges(data)
    part = WellWriter(project, table, plate=plate, well=well, schema=schema,
                      ranges=ranges, narrow=narrow, channels=channels,
                      sort_by=sort_by or (), key_columns=key_columns or (),
                      crops=crops, crop_rows=position, masks=masks,
                      run_id=run_id, row_group_rows=row_group_rows,
                      row_copy=row_copy, adds_columns=adds_columns,
                      retypes_columns=retypes_columns)
    part._sorted_here = True
    with part:
        part.append(data)
    return part.manifest


def write_part(project, table: str, frame, *, plate, well,
               sort_by: Sequence[str] = ("gene", "cell_id"),
               key_columns: Sequence[str] = (), crops=None,
               crop_rows=None, masks=None, run_id: Optional[str] = None,
               row_group_rows: Optional[int] = None,
               row_copy: bool = False) -> Dict[str, Any]:
    """Write one well's rows of ``table`` (and its crops) and leave a manifest.

    The rows are sorted by ``sort_by`` and written under a temporary name,
    flushed and renamed into ``tables/<table>/plate=<P>/well=<W>/``. The
    crops go to ``crops/plate=<P>/well=<W>.zarr`` in the same row order and
    each row gets ``crop_store`` and ``crop_index``. The manifest in
    ``_pending/`` is written last; nothing is visible to readers until
    :func:`register` adds it to the catalog.

    :param project: the project folder.
    :param table: the object class, for example ``cells``.
    :param frame: a DataFrame or Arrow table, one row per object.
    :param plate: the plate name.
    :param well: the well name.
    :param sort_by: the columns the rows are sorted by, those present.
    :param key_columns: the columns every feature query returns.
    :param crops: an array ``(k, C, H, W)`` indexable by an integer array.
    :param crop_rows: the frame row of each crop; every row when None.
    :param masks: an array ``(k, H, W)`` beside the crops, or None.
    :param run_id: the run this write belongs to.
    :param row_group_rows: rows per row group, under the byte cap.
    :param row_copy: also write the float columns as a row-major Zarr copy,
        which point lookups of every column read instead of the Parquet part.
    :returns: the manifest.
    :raises StoreError: when the frame's plate or well disagree with the
        partition, or the crops do not match ``crop_rows``.
    """
    return write_table(project, table, frame, plate=plate, well=well,
                       run_id=run_id, sort_by=sort_by,
                       key_columns=key_columns, crops=crops,
                       crop_rows=crop_rows, masks=masks,
                       row_group_rows=row_group_rows, row_copy=row_copy)


def writer(project, table: str, *, plate, well, run_id: Optional[str] = None,
           sort_by: Sequence[str] = ("object_key", "timeID"),
           key_columns: Optional[Sequence[str]] = None,
           row_copy: bool = False, **options) -> "WellWriter":
    """The streamed writer of one well's part of ``table``: every module's.

    Measure, OPS and every other module that saves a table too large to
    hold at once appends it here a field (or a batch) at a time and
    finishes it once; :func:`write_table` is the same writer for a frame
    held whole. Use it as a context manager: it finishes on success and
    aborts on an error, so nothing half-written becomes visible.

    :param project: the project folder (a run's ``measurements``).
    :param table: the object class or table.
    :param plate: the plate name.
    :param well: the well name.
    :param run_id: the run this write belongs to.
    :param sort_by: the order the rows are appended in (recorded only when
        they did arrive in it).
    :param key_columns: the columns every feature query returns.
    :param row_copy: also write the row-major copy of the float columns.
    :param options: :class:`WellWriter`'s other arguments: ``schema``,
        ``ranges``, ``narrow``, ``channels``, ``dtype_map``, ``crops``,
        ``crop_rows``, ``masks`` and ``row_group_rows``.
    :returns: the :class:`WellWriter`.
    """
    return WellWriter(project, table, plate=plate, well=well, run_id=run_id,
                      sort_by=sort_by, key_columns=key_columns or (),
                      row_copy=row_copy, **options)


def _table_ranges(data) -> Dict[str, tuple]:
    """``column -> (min, max, evidence)`` of an Arrow table's numeric columns.

    See :func:`_parts_ranges`.
    """
    return _parts_ranges([data])


def _float_evidence(values) -> Optional[Dict[str, Any]]:
    """What a float column's own values say about the 16- and 32-bit stores.

    :param values: the column as a float64 array, NaN included.
    :returns: ``{"sd", "n", "mean", "integral", "abs_max", "error": {dtype:
        max abs rounding error}}`` over the finite values, or None when there are
        none. ``abs_max`` is the largest finite magnitude, so a column that
        also holds a real inf is sized by its finite values (item 1201). A
        value too big for the dtype rounds to inf and counts as an infinite
        error.
    """
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    error = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for name in ("float16", "float32"):
            error[name] = float(np.max(np.abs(
                finite - finite.astype(name).astype("float64"))))
    return {"sd": float(np.std(finite)), "n": int(finite.size),
            "mean": float(np.mean(finite)),
            "integral": bool(np.all(finite == np.round(finite))),
            "abs_max": float(np.max(np.abs(finite))),
            "error": error}


def _pooled_spread(first: Mapping[str, Any], second: Mapping[str, Any]) -> Dict[str, Any]:
    """The SD, count and mean of two parts' values together, from their :func:`_float_evidence`.

    :param first: one part's evidence.
    :param second: the other's.
    :returns: ``{"sd", "n", "mean"}``, the population SD of the rows of both
        parts; with evidence that lacks ``n`` or ``mean`` (written before
        item 1239) the smaller of the two SDs, which no pooled SD is below.
    """
    if not all(k in e for k in ("n", "mean") for e in (first, second)):
        return {"sd": min(float(first["sd"]), float(second["sd"]))}
    n1, n2 = int(first["n"]), int(second["n"])
    total = n1 + n2
    m1, m2 = float(first["mean"]), float(second["mean"])
    mean = (n1 * m1 + n2 * m2) / total
    variance = (n1 * float(first["sd"]) ** 2 + n2 * float(second["sd"]) ** 2
                + n1 * n2 / total * (m1 - m2) ** 2) / total
    return {"sd": float(np.sqrt(max(variance, 0.0))), "n": total, "mean": float(mean)}


def _parts_ranges(parts) -> Dict[str, tuple]:
    """``column -> (min, max, evidence)`` over Arrow tables of one schema.

    NaN is not counted; a column whose every value is NaN gives
    ``(nan, nan, None)``. ``evidence`` (floats only, :func:`_float_evidence`)
    is what :func:`_stored_types` checks a narrowed float against: the values
    themselves, not the dtype map's measurement on another dataset.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    ranges: Dict[str, tuple] = {}
    if not parts:
        return ranges
    for field in parts[0].schema:
        kind = field.type
        floating = pa.types.is_floating(kind)
        if not (floating or pa.types.is_integer(kind)):
            continue
        low = high = None
        for part in parts:
            column = part.column(field.name)
            if floating:
                column = pc.if_else(pc.is_nan(column), pa.scalar(None, kind),
                                    column)
            found = pc.min_max(column).as_py()
            if found["min"] is None:
                continue
            low = found["min"] if low is None else min(low, found["min"])
            high = found["max"] if high is None else max(high, found["max"])
        if low is None:
            ranges[field.name] = (np.nan, np.nan, None)
            continue
        evidence = None
        if floating:
            evidence = _float_evidence(np.concatenate([
                part.column(field.name).to_numpy().astype("float64")
                for part in parts]))
        ranges[field.name] = (low, high, evidence)
    return ranges


class _CropPieces:
    """Crops appended a batch at a time, indexable as one array."""

    def __init__(self):
        """No pieces yet."""
        self.pieces: List[tuple] = []
        self.count = 0

    def add(self, crops, masks, order) -> None:
        """Keep ``crops[order]`` (and ``masks[order]``) as the next crops."""
        self.pieces.append((crops, masks, np.asarray(order, dtype=np.int64)))
        self.count += len(order)

    @property
    def shape(self):
        """``(k, C, H, W)`` of every crop held."""
        return (self.count,) + tuple(self.pieces[0][0].shape[1:])

    @property
    def dtype(self):
        """The crops' dtype."""
        return np.dtype(self.pieces[0][0].dtype)

    def _take(self, rows, masks: bool) -> np.ndarray:
        """Crops (or masks) of ``rows``, counted over every piece."""
        rows = np.asarray(rows, dtype=np.int64)
        starts = np.cumsum([0] + [len(p[2]) for p in self.pieces])
        first = self.pieces[0][1 if masks else 0]
        out = np.empty((len(rows),) + tuple(first.shape[1:]), dtype=first.dtype)
        piece = np.searchsorted(starts, rows, side="right") - 1
        for number in np.unique(piece):
            crops, mask, order = self.pieces[int(number)]
            mine = np.flatnonzero(piece == number)
            source = mask if masks else crops
            out[mine] = np.asarray(source[order[rows[mine] - starts[number]]])
        return out

    def __getitem__(self, rows) -> np.ndarray:
        """The crops of ``rows``."""
        return self._take(rows, False)

    def masks(self):
        """The masks as an indexable view, or None when no piece has any."""
        if any(p[1] is None for p in self.pieces):
            return None
        holder = self

        class _Masks:
            """The masks of the held pieces."""

            shape = (holder.count,) + tuple(holder.pieces[0][1].shape[1:])
            dtype = np.dtype(holder.pieces[0][1].dtype)

            def __getitem__(self, rows):
                """The masks of ``rows``."""
                return holder._take(rows, True)

        return _Masks()


class WellWriter:
    """Write one well's part of a table in batches, then leave its manifest.

    The one writer every module saves tables with (made by :func:`writer`;
    :func:`write_table` hands it a frame held whole). Batches -- a well's
    cells one field at a time -- are appended in order, so a well needs
    the memory of one row group, not of the well, and the part is one file
    per table per well: nothing is spooled and nothing needs compacting.
    :meth:`finish` writes the key table, the crops and the row-major copy
    from the finished part, and the manifest last.

    Values: every batch is cast to the part's schema, which with
    ``narrow`` is the recorded dtype map's (:func:`_stored_types`, keys
    untouched), widened where ``ranges`` show a column does not fit. A
    value the stored type cannot hold is refused, never wrapped or turned
    infinite; NaN is stored as null (DuckDB orders NaN above every number
    and averages it to NaN), and inf stays inf. float16 columns are not
    byte-stream split, which DuckDB 2.0 cannot read.

    :param project: the project folder.
    :param table: the object class or table.
    :param plate: the plate name.
    :param well: the well name.
    :param schema: the part's Arrow schema without ``plate``, ``well`` and
        the crop pointer, as the source holds it; a column a batch lacks is
        null. None takes the first batch's schema.
    :param ranges: ``column -> (min, max)`` over the whole part
        (:func:`_column_ranges` of the source), for the dtype guard; without
        them a float16 family is stored as float32.
    :param narrow: apply the recorded dtype map to ``schema``.
    :param channels: the run's channel names, for the dtype families.
    :param dtype_map: the recorded dtype map; None is the shipped one
        (``spacr/resources/data/store_dtypes.json``).
    :param sort_by: the order the caller appends the rows in. Nothing is
        sorted here: the catalog records it only when the rows did arrive
        non-decreasing in its first column, and records no order otherwise.
    :param key_columns: the columns every feature query returns; never
        narrowed.
    :param crops: the well's crops, ``(k, C, H, W)`` indexable by an integer
        array, given at once (or per batch to :meth:`append`, not both).
    :param crop_rows: the part row of each of those crops; every row when
        None.
    :param masks: an array ``(k, H, W)`` beside them, or None.
    :param run_id: the run this write belongs to.
    :param row_group_rows: rows per row group, under the byte cap.
    :param row_copy: also write the row-major copy of the float columns.
    :param adds_columns: the columns this part may add to the table
        (item 1170). :func:`register` gives every other registered part of
        the table those it lacks, in the same transaction
        (:func:`_evolved_schema`); a column the table lacks and that is
        not named here is still refused. The columns the writer derives
        itself (``field``, ``object_key``) are always named.
    :param retypes_columns: the existing columns whose stored type this
        part may change (item 1195). Without it a registered part keeps
        every column's type and this part is cast to it.
    :param derives_columns: the columns of :data:`_WRITER_DERIVED` this
        writer derives when a batch lacks them; None is all of them. A
        rewrite of a stored part (:func:`fill_key_column`) names only those
        the stored part holds, so a part written before item 1148 keeps its
        own column set and gains no ``field`` or ``object_key``.
    :raises StoreError: from :meth:`append` when a batch's plate or well
        disagree with the partition, a value does not fit its column's type
        or a column is not in the schema; from :meth:`finish` when the crops
        do not match the rows written.
    """

    def __init__(self, project, table: str, *, plate, well, schema=None,
                 ranges=None, narrow: bool = False,
                 channels: Sequence[str] = (),
                 dtype_map: Optional[str] = None,
                 sort_by: Sequence[str] = (),
                 key_columns: Sequence[str] = (), crops=None,
                 crop_rows=None, masks=None, run_id: Optional[str] = None,
                 row_group_rows: Optional[int] = None,
                 row_copy: bool = False, adds_columns: Sequence[str] = (),
                 retypes_columns: Sequence[str] = (),
                 derives_columns: Optional[Sequence[str]] = None):
        """Reserve the part's names; nothing is written before :meth:`append`."""
        pa = _require("pyarrow")
        self.project = os.path.abspath(os.fspath(project))
        self.table = table
        self.plate, self.well = plate, well
        self.sort_by = list(sort_by)
        self.key_columns = list(key_columns)
        self.crops, self.masks = crops, masks
        self.run_id = run_id
        self.row_copy = row_copy
        self.adds_columns = list(adds_columns)
        self.retypes_columns = list(retypes_columns)
        unknown = [n for n in (derives_columns or ())
                   if n not in _WRITER_DERIVED]
        if unknown:
            raise StoreError(f"{table}: the writer derives no column "
                             f"{unknown}; it derives {list(_WRITER_DERIVED)}")
        self.derives_columns = (list(_WRITER_DERIVED)
                                if derives_columns is None
                                else [n for n in _WRITER_DERIVED
                                      if n in set(derives_columns)])
        self.rows = 0
        self._key_nulls: Dict[str, int] = {}
        self.manifest: Optional[Dict[str, Any]] = None
        self.promoted: List[Dict[str, Any]] = []
        self._ordered = bool(self.sort_by)
        self._sorted_here = False
        self._last = None
        self.uid = uuid.uuid4().hex
        self._requested = row_group_rows
        if schema is not None:
            schema = schema.remove_metadata()
            if narrow:
                types, self.promoted = _stored_types(
                    pa.schema([f for f in schema
                               if f.name not in set(self.key_columns)]),
                    ranges or {}, channels, path=dtype_map)
                schema = pa.schema([pa.field(f.name, types.get(f.name, f.type))
                                    for f in schema])
        self._schema = schema
        self.dtype_map_version = (
            int(_dtype_map(dtype_map).get("version") or 0) or None
            if schema is not None and narrow else None)
        self._full = None
        self._writer = None
        self._pending: List[Any] = []
        self._held = 0
        self._group_rows = 0
        self._crop_rows = None
        self._ranked = None
        self._crop_store = None
        self._appended = None
        self._landed: List[str] = []
        if crops is not None:
            count = int(crops.shape[0])
            if crop_rows is not None:
                self._crop_rows = np.asarray(crop_rows, dtype=np.int64)
                if len(self._crop_rows) != count:
                    raise StoreError(f"{table}: {count} crops for "
                                     f"{len(self._crop_rows)} crop rows")
                self._ranked = np.sort(self._crop_rows)
                if len(self._ranked) and (
                        self._ranked[0] < 0
                        or np.any(np.diff(self._ranked) == 0)):
                    raise StoreError(f"{table}: crop rows must be distinct "
                                     f"and not negative")
            self._reserve_crops()
        folder = os.path.join(self.project, "tables", table,
                              f"plate={_encoded(plate)}",
                              f"well={_encoded(well)}")
        os.makedirs(folder, exist_ok=True)
        self._final = os.path.join(folder, _next_name(folder, "part-",
                                                      ".parquet"))
        self._temporary = f"{self._final}.tmp-{self.uid}"

    def _reserve_crops(self) -> None:
        """Choose the well's crop store name."""
        crop_dir = os.path.join(self.project, "crops",
                                f"plate={_encoded(self.plate)}")
        os.makedirs(crop_dir, exist_ok=True)
        stem = f"well={_encoded(self.well)}"
        versioned = glob.glob(os.path.join(glob.escape(crop_dir),
                                           f"{glob.escape(stem)}.v*.zarr"))
        name = (f"{stem}.zarr" if not versioned and not os.path.exists(
            os.path.join(crop_dir, f"{stem}.zarr"))
            else _next_name(crop_dir, f"{stem}.v", ".zarr"))
        self._crop_final = os.path.join(crop_dir, name)
        self._crop_store = os.path.relpath(
            self._crop_final, self.project).replace(os.sep, "/")

    def __enter__(self) -> "WellWriter":
        """The writer itself, for ``with``."""
        return self

    def __exit__(self, kind, value, trace) -> None:
        """Finish on success, abort on an error."""
        if kind is None:
            self.finish()
        else:
            self.abort()

    def _conform(self, data):
        """``data`` cast to the part's schema, each value checked to fit.

        Item 1201, overflow is loss: a float column whose type cannot hold a
        finite value of ``data`` is widened first (:meth:`_widen`), never
        written as inf.
        """
        pa = _require("pyarrow")
        pc = _require("pyarrow.compute")
        if self._schema is None:
            self._schema = data.schema.remove_metadata()
        names = set(self._schema.names)
        extra = [n for n in data.column_names if n not in names]
        if extra:
            raise StoreError(f"{self.table}: column {extra[:5]} is not in "
                             f"the part's schema")
        present = {n: i for i, n in enumerate(data.column_names)}
        wider = _overflowing_columns(data, self._schema)
        if wider:
            self._widen(wider)
        arrays = []
        for field in self._schema:
            if field.name not in present:
                arrays.append(pa.nulls(data.num_rows, field.type))
                continue
            column = data.column(present[field.name])
            if pa.types.is_floating(column.type):
                nan = pc.is_nan(column)
                if pc.any(nan).as_py():
                    column = pc.if_else(nan, pa.scalar(None, column.type),
                                        column)
            if column.type == field.type:
                arrays.append(column)
                continue
            try:
                cast = pc.cast(column, field.type, safe=True)
            except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
                raise StoreError(f"{self.table}: column {field.name} does "
                                 f"not fit {field.type}: {error}") from error
            if (pa.types.is_floating(field.type)
                    and pa.types.is_floating(column.type)
                    and _overflows(column, cast)):
                raise StoreError(
                    f"{self.table}: column {field.name} holds finite values "
                    f"beyond the range of {field.type}")
            arrays.append(cast)
        return pa.Table.from_arrays(arrays, schema=self._schema)

    def _widen(self, wider: Mapping[str, Any]) -> None:
        """Give the columns of ``wider`` their wider float type, in the rows written so far too (item 1201).

        Widening a float is exact, so the rows already written keep their
        values: the held batches are cast, and a part already open is
        copied row group by row group into a new temporary file of the
        wider schema, which this writer then goes on writing. Each change
        is logged and recorded in :attr:`promoted` with the reason
        ``range``.

        :param wider: column name -> its new Arrow float type.
        """
        pa = _require("pyarrow")
        pq = _require("pyarrow.parquet")
        for name, kind in wider.items():
            old = self._schema.field(name).type
            _log.warning(_message(
                "{table} {plate}/{well}: column {column} holds finite values "
                "beyond the range of {old}; stored as {new} instead, because "
                "an overflow would be written as inf (item 1201)",
                table=self.table, plate=self.plate, well=self.well,
                column=name, old=str(old), new=str(kind)))
            self.promoted = [p for p in self.promoted
                             if p.get("column") != name] + [{
                "column": name, "recorded": _numpy_name(old),
                "stored": _numpy_name(kind), "reason": "range"}]

        def retyped(schema):
            """``schema`` with the widened columns."""
            return pa.schema([f.with_type(wider[f.name]) if f.name in wider
                              else f for f in schema])

        self._schema = retyped(self._schema)
        if self._full is None:
            return
        self._full = retyped(self._full)
        self._pending = [table.cast(self._full) for table in self._pending]
        self._writer.close()
        self._writer = None
        old = self._temporary
        self._temporary = f"{self._final}.tmp-w{uuid.uuid4().hex[:8]}-{self.uid}"
        written = pq.ParquetFile(old)
        self._writer = pq.ParquetWriter(self._temporary, self._full,
                                        **_writer_options(self._full))
        for group in range(written.metadata.num_row_groups):
            block = written.read_row_group(group).cast(self._full)
            self._writer.write_table(block, row_group_size=max(
                1, block.num_rows))
        _remove(old)

    def append(self, frame, *, field=None, crops=None, crop_rows=None,
               masks=None) -> int:
        """Append the rows of ``frame``, a DataFrame or Arrow table.

        :param frame: the rows, in the part's order.
        :param field: the field they come from, for messages only.
        :param crops: these rows' crops, ``(k, C, H, W)``, when the crops
            were not given to the writer.
        :param crop_rows: the frame row of each crop; every row when None.
        :param masks: their masks, or None.
        :returns: the rows written so far.
        """
        pa = _require("pyarrow")
        data = _arrow_table(frame)
        for name, value in (("plate", self.plate), ("well", self.well)):
            if name in data.column_names:
                found = set(map(str, data.column(name).to_pylist()))
                if found - {str(value)}:
                    raise StoreError(
                        f"{self.table}: column {name} holds "
                        f"{sorted(found)[:3]}, not only {value!r}; one part "
                        f"holds one {name}")
                data = data.drop_columns([name])
        data = data.drop_columns([c for c in _POINTER
                                  if c in data.column_names])
        try:
            data = self._conform(data)
        except StoreError as error:
            if field is None:
                raise
            raise StoreError(f"field {field}: {error}") from error
        count = data.num_rows
        for name in self.key_columns:
            if name in data.column_names:
                self._key_nulls[name] = (self._key_nulls.get(name, 0)
                                         + data.column(name).null_count)
        if self._ordered and count and not self._sorted_here:
            self._check_order(data)
        if crops is not None:
            if self.crops is not None:
                raise StoreError(f"{self.table}: crops were given to the "
                                 f"writer and to append")
            local = (np.arange(count) if crop_rows is None
                     else np.asarray(crop_rows, dtype=np.int64))
            if len(local) != int(crops.shape[0]):
                raise StoreError(f"{self.table}: {crops.shape[0]} crops for "
                                 f"{len(local)} crop rows")
            if self._appended is None:
                self._appended = _CropPieces()
                self._reserve_crops()
            order = np.argsort(local, kind="stable")
            index = np.full(count, -1, dtype=np.int64)
            index[local[order]] = self._appended.count + np.arange(len(local))
            self._appended.add(crops, masks, order)
            has = index >= 0
        elif self.crops is not None:
            here = np.arange(self.rows, self.rows + count, dtype=np.int64)
            if self._ranked is None:
                index = here
                has = here < int(self.crops.shape[0])
            else:
                index = np.searchsorted(self._ranked, here)
                inside = index < len(self._ranked)
                has = np.zeros(count, bool)
                has[inside] = self._ranked[index[inside]] == here[inside]
        else:
            has = None
        if has is not None or self._appended is not None:
            if has is None:
                has = np.zeros(count, bool)
                index = np.full(count, -1, dtype=np.int64)
            data = data.append_column("crop_store", pa.array(
                [self._crop_store if h else None for h in has], pa.string()))
            data = data.append_column("crop_index", pa.array(
                np.where(has, index, -1), pa.int64(), mask=~has))
        data = data.append_column("plate", pa.array(
            [str(self.plate)] * count, pa.string()))
        data = data.append_column("well", pa.array(
            [str(self.well)] * count, pa.string()))
        for name in self.derives_columns:
            if name not in data.column_names:
                made = _derived_column(name, data)
                if made is not None:
                    data = data.append_column(name, made)
        if self._writer is None:
            self._open(data.schema)
        elif data.schema != self._full:
            raise StoreError(f"{self.table}: crops must come with every "
                             f"batch or with none")
        self.rows += count
        self._pending.append(data)
        self._held += count
        if self._held >= self._group_rows:
            self._flush(final=False)
        return self.rows

    @property
    def all_null_keys(self) -> List[str]:
        """The key columns null in every row written so far (item 1136).

        Empty while no row is written. A caller that knows which keys must
        hold values (the OPS tables' ``mitotic``, ``gene``) warns on these.
        """
        if not self.rows:
            return []
        return [name for name in self.key_columns
                if name in self._key_nulls and self._key_nulls[name] == self.rows]

    def _check_order(self, data) -> None:
        """Keep :attr:`sort_by` only while its first column never decreases."""
        name = self.sort_by[0]
        if name not in data.column_names or data.column(name).null_count:
            self._ordered = False
            return
        values = data.column(name).to_numpy(zero_copy_only=False)
        try:
            ordered = bool(np.all(values[1:] >= values[:-1])) and (
                self._last is None or values[0] >= self._last)
        except TypeError:
            ordered = False
        self._ordered = ordered
        self._last = values[-1]

    def _open(self, schema) -> None:
        """Open the temporary part with the store's encodings.

        zstd; dictionaries for the non-float columns; byte-stream split for
        float32 and float64 only, because DuckDB 2.0 reads byte-stream-split
        data only for FLOAT, DOUBLE, INT32 and INT64.
        """
        pq = _require("pyarrow.parquet")
        self._full = schema
        self._group_rows = _row_group_rows(schema, self._requested)
        self._writer = pq.ParquetWriter(self._temporary, schema,
                                        **_writer_options(schema))

    def _flush(self, *, final: bool) -> None:
        """Write every whole row group held, and the remainder when ``final``."""
        pa = _require("pyarrow")
        if not self._pending:
            return
        held = (pa.concat_tables(self._pending) if len(self._pending) > 1
                else self._pending[0])
        size = self._group_rows
        whole = held.num_rows if final else held.num_rows // size * size
        for start in range(0, whole, size):
            self._writer.write_table(held.slice(start, min(size,
                                                           whole - start)),
                                     row_group_size=size)
        rest = held.slice(whole)
        self._pending = [rest] if rest.num_rows else []
        self._held = rest.num_rows

    def finish(self) -> Dict[str, Any]:
        """Finish the part, write its key table, crops and copy, then the manifest.

        :returns: the manifest.
        """
        if self.manifest is not None:
            return self.manifest
        try:
            return self._finish()
        except BaseException as error:
            self._close()
            self._roll_back(f"writing {self.table} failed ({error!r})")
            raise

    def _close(self) -> None:
        """Close the open Parquet writer, ignoring an error."""
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None

    def _own_files(self) -> List[Dict[str, str]]:
        """The manifest entries of every file this writer has put in place.

        Only files whose final name this writer took are listed (they are
        recorded as each one lands), never a guessed name another writer
        might hold.
        """
        return [{"path": rel} for rel in self._landed]

    def _temporaries(self) -> List[str]:
        """The temporary names this writer may have used, all ending in its uid."""
        part = os.path.relpath(self._final, self.project).replace(os.sep, "/")
        keys = os.path.join(self.project, "tables", _keys_name(self.table),
                            f"plate={_encoded(self.plate)}",
                            f"well={_encoded(self.well)}",
                            os.path.basename(self._final))
        names = [self._temporary, f"{keys}.tmp-{self.uid}",
                 os.path.join(self.project,
                              f"{_row_copy_path(part)}.tmp-{self.uid}")]
        if self._crop_store is not None:
            names.append(f"{self._crop_final}.tmp-{self.uid}")
        return names

    def _roll_back(self, why: str) -> None:
        """Remove this writer's temporaries, landed files and own manifest.

        :meth:`abort` calls it too, also on a writer that had finished (a
        caller whose later write failed), so its own waiting manifest goes
        as well (item 1163), unless a register has already taken it in.

        The landed files and the manifest go through
        :func:`_rollback_pending` under the register lock, the one
        implementation that never removes a registered file. No other
        writer's manifest or file is named.
        """
        for name in self._temporaries():
            _remove(name)
        manifest = os.path.join(self.project, _PENDING, f"{self.uid}.json")
        if not self._landed and not os.path.exists(manifest):
            return
        _rollback_one(self.project, manifest, {"files": self._own_files()},
                      why)

    def _finish(self) -> Dict[str, Any]:
        """:meth:`finish` without its rollback.

        :meth:`finish` calls it, and any error from it rolls back what this
        writer wrote, its own waiting manifest included (item 1163), and is
        raised again, so the next write of the well needs no manual step.
        """
        pa = _require("pyarrow")
        pq = _require("pyarrow.parquet")
        if self._writer is None:
            if self._schema is None:
                raise StoreError(f"{self.table}: no rows and no schema to "
                                 f"write")
            self.append(self._schema.empty_table())
        self._flush(final=True)
        self._writer.close()
        self._writer = None
        files: List[Dict[str, Any]] = []
        if self.crops is not None or self._appended is not None:
            if self._appended is not None:
                source, masks = self._appended, self._appended.masks()
                order = np.arange(self._appended.count)
            else:
                count = int(self.crops.shape[0])
                rows = (np.arange(count) if self._crop_rows is None
                        else self._crop_rows)
                if len(rows) and int(rows.max()) >= self.rows:
                    raise StoreError(f"{self.table}: a crop names row "
                                     f"{int(rows.max())} of {self.rows}")
                source, masks = self.crops, self.masks
                order = np.argsort(rows, kind="stable")
            temporary = f"{self._crop_final}.tmp-{self.uid}"
            _write_crops(temporary, source, order, masks)
            os.replace(temporary, self._crop_final)
            self._landed.append(self._crop_store)
            files.append({"path": self._crop_store, "kind": "zarr",
                          "rows": int(len(order)),
                          **_fingerprint(self._crop_final)})
        _fsync(self._temporary)
        self._take_name()
        os.replace(self._temporary, self._final)
        rel = os.path.relpath(self._final, self.project).replace(os.sep, "/")
        self._landed.append(rel)
        files.insert(0, {"path": rel, "kind": "parquet", "rows": self.rows,
                         **_fingerprint(self._final)})
        part = pq.ParquetFile(self._final)
        keep = set(self.key_columns) | set(_POINTER) | set(_PARTITION)
        narrow = [f.name for f in self._full if f.name in keep
                  or not pa.types.is_floating(f.type)]
        files.insert(1, _write_keys(self.project, self.table,
                                    part.read(columns=narrow), rel,
                                    self._group_rows, self.key_columns,
                                    self.plate, self.well, self.uid))
        self._landed.append(files[1]["path"])
        if files[1].get("key_digest"):
            files[0]["key_digest"] = files[1]["key_digest"]
        if self.row_copy:
            files.append(_write_row_copy(self.project, self.table, part, rel,
                                         self.key_columns, self.uid))
            self._landed.append(files[-1]["path"])
        manifest = {"uuid": self.uid, "table": self.table,
                    "plate": str(self.plate), "well": str(self.well),
                    "sort_by": self.sort_by if self._ordered else [],
                    "key_columns": self.key_columns, "files": files,
                    "schema_version": SCHEMA_VERSION, "written_at": _now(),
                    "run_id": self.run_id, "writer": _writer_record(),
                    **({"together": True} if _TOGETHER.get() else {}),
                    "promoted": self.promoted,
                    "dtype_map_version": self.dtype_map_version,
                    "adds_columns": self._adds(),
                    "retypes_columns": list(self.retypes_columns)}
        _seal(self.project, files)
        pending = os.path.join(self.project, _PENDING)
        os.makedirs(pending, exist_ok=True)
        path = os.path.join(pending, f"{self.uid}.json")
        _write_manifest(path, manifest)
        self.manifest = manifest
        collected = _COLLECTED.get()
        if collected is not None:
            collected.append(manifest)
        return manifest

    def _take_name(self) -> None:
        """Take a part name no other writer has, as an empty file (item 1258).

        Two writers of one well may have chosen the same name when they
        began; the second to finish would have put its file over the
        first's.
        """
        folder = os.path.dirname(self._final)
        while True:
            try:
                os.close(os.open(self._final,
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return
            except FileExistsError:
                self._final = os.path.join(folder, _next_name(
                    folder, "part-", ".parquet"))

    def _adds(self) -> List[str]:
        """The columns this part may add to the table (item 1170).

        Those the caller named and those the writer derived itself.
        """
        own = set(self._schema.names) if self._schema is not None else set()
        derived = [n for n in _WRITER_DERIVED
                   if n in self._full.names and n not in own]
        return [n for n in dict.fromkeys(self.adds_columns + derived)
                if n in self._full.names]

    def abort(self) -> None:
        """Drop the unfinished part; nothing of it reaches the catalog."""
        self._close()
        self._roll_back("the write was aborted")


#: The list :func:`_collecting` gathers finished manifests in, or None.
_COLLECTED: contextvars.ContextVar = contextvars.ContextVar(
    "spacr_store_collected", default=None)


@contextmanager
def _collecting() -> Iterator[List[Dict[str, Any]]]:
    """The manifests of the parts finished in the block, for :func:`_register_parts`."""
    parts: List[Dict[str, Any]] = []
    token = _COLLECTED.set(parts)
    try:
        yield parts
    finally:
        _COLLECTED.reset(token)


#: True while parts are written that only their own process may register
#: (:func:`_written_together`).
_TOGETHER: "contextvars.ContextVar[bool]" = contextvars.ContextVar(
    "spacr_store_together", default=False)


@contextmanager
def _written_together():
    """Parts that are registered together by this process, or not at all (item 1276).

    The register of another process finishes the waiting parts of a writer
    that is gone (:func:`_register_left`). For parts that belong to one
    change of several tables that would register half of it, so the parts
    written here carry ``together`` and are removed instead.
    """
    token = _TOGETHER.set(True)
    try:
        yield
    finally:
        _TOGETHER.reset(token)


def _write_manifest(path: str, manifest: Mapping[str, Any]) -> None:
    """Write a waiting manifest whole or not at all, and flush its folder."""
    from .checkpoint import _atomic_json

    _atomic_json(path, manifest, indent=1, sort_keys=False,
                 normalize=False, ensure_ascii=True, newline=False)
    _fsync_dir(os.path.dirname(path))


def _rebuild(project, tables: Sequence[str], *, plate=None,
             wells: Optional[Sequence[str]] = None) -> List[str]:
    """Clear ``tables`` and an older ``measurements.db`` before a run rebuilds them.

    For a phase that rewrites its tables on every run, so a well this run
    does not write cannot survive from an older one (:func:`_drop_tables`).
    With ``plate`` and ``wells`` only those wells of those tables are
    cleared, so the other wells of the project stay registered and one
    store holds a plate written well by well.

    :returns: the paths removed, relative to the project.
    """
    project = os.path.abspath(os.fspath(project))
    for suffix in ("", "-wal", "-shm", "-journal"):
        _remove(os.path.join(project, _LEGACY_NAMES[0] + suffix))
    return _drop_tables(project, tables, plate=plate, wells=wells)


def _numpy_name(kind) -> str:
    """The NumPy dtype name of an Arrow numeric type (``halffloat`` is ``float16``)."""
    return np.dtype(kind.to_pandas_dtype()).name


def _overflowing_columns(data, schema) -> Dict[str, Any]:
    """The float columns of ``data`` whose ``schema`` type cannot hold every finite value (item 1201).

    :param data: an Arrow table.
    :param schema: the types it is about to be cast to.
    :returns: column name -> the narrowest float type up
        :data:`_FLOAT_LADDER` that holds its finite values; empty when
        every column fits.
    """
    pa = _require("pyarrow")
    out: Dict[str, Any] = {}
    present = set(data.column_names)
    for field in schema:
        if (field.name not in present or not pa.types.is_floating(field.type)
                or pa.types.is_float64(field.type)):
            continue
        column = data.column(field.name)
        if not (pa.types.is_floating(column.type)
                or pa.types.is_integer(column.type)):
            continue
        limit = _finite_abs_max(column)
        target = _numpy_name(field.type)
        if limit is not None and limit > float(np.finfo(target).max):
            out[field.name] = pa.from_numpy_dtype(np.dtype(
                _float_holding(target, limit)))
    return out


def _finite_abs_max(column) -> Optional[float]:
    """The largest finite magnitude of an Arrow numeric column, or None when it holds none."""
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    values = np.asarray(pc.cast(column, pa.float64()).to_numpy(
        zero_copy_only=False), dtype="float64")
    finite = values[np.isfinite(values)]
    return float(np.max(np.abs(finite))) if finite.size else None


def _overflows(original, cast) -> bool:
    """Whether a float cast turned a finite value infinite."""
    pc = _require("pyarrow.compute")
    before = pc.sum(pc.is_finite(original)).as_py() or 0
    after = pc.sum(pc.is_finite(cast)).as_py() or 0
    return after < before


def _keys_name(table: str) -> str:
    """The name of ``table``'s narrow key table."""
    return f"{table}{_KEYS}"


def _write_keys(project: str, table: str, data, part: str, group_rows: int,
                key_columns: Sequence[str], plate, well, uid: str):
    """Write the narrow key table of one part; returns its manifest entry.

    It holds every column that is not a float feature (and every key
    column), the crop pointer and, per row, where the row sits in the full
    part: ``_part``, ``_row_group`` and ``_group_row``. Key-only queries,
    crop batches and point lookups read it instead of the wide part.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    keep = set(key_columns) | set(_POINTER) | set(_PARTITION)
    names = [f.name for f in data.schema if f.name in keep
             or not pa.types.is_floating(f.type)]
    rows = np.arange(data.num_rows, dtype=np.int64)
    keys = data.select(names)
    keys = keys.append_column("_part", pa.array([part] * data.num_rows,
                                                pa.string()))
    keys = keys.append_column("_row_group", pa.array(rows // group_rows,
                                                     pa.int32()))
    keys = keys.append_column("_group_row", pa.array(rows % group_rows,
                                                     pa.int32()))
    folder = os.path.join(project, "tables", _keys_name(table),
                          f"plate={_encoded(plate)}", f"well={_encoded(well)}")
    os.makedirs(folder, exist_ok=True)
    final = os.path.join(folder, os.path.basename(part))
    temporary = f"{final}.tmp-{uid}"
    pq.write_table(keys, temporary, compression="zstd",
                   row_group_size=_KEYS_GROUP_ROWS, write_statistics=True)
    _fsync(temporary)
    os.replace(temporary, final)
    entry = {"path": os.path.relpath(final, project).replace(os.sep, "/"),
             "kind": "parquet", "table": _keys_name(table),
             "rows": int(keys.num_rows), **_fingerprint(final),
             "schema_digest": _schema_digest(keys.schema)}
    if "object_key" in keys.column_names:
        entry["key_digest"] = _column_digest(keys.column("object_key"))
    return entry


def _rows_name(table: str) -> str:
    """The registry name of ``table``'s row-major copies."""
    return f"{table}{_ROWS}"


def _row_copy_path(part: str) -> str:
    """Where the row-major copy of a Parquet part goes, relative."""
    head, _, rest = part.partition("/")
    return "rows/" + rest[:-len(".parquet")] + ".zarr"


def _row_group_blocks(parquet, rows: int, columns=None):
    """Blocks of at most ``rows`` rows of a Parquet file, one row group read at a time (item 1171).

    ``ParquetFile.iter_batches`` keeps the file's decoded and pre-buffered
    pages alive while the iterator lives (measured: 0.61 GB of Arrow
    memory held for a 0.26 GB part, growing with the file), so a pass over
    a whole well held about the well. Here each row group is read, cut
    into blocks and dropped before the next, so the memory is one row
    group whatever the file's size. The rows and their order are the
    file's.

    :param parquet: a ``pyarrow.parquet.ParquetFile``.
    :param rows: the most rows per block.
    :param columns: the columns to read; every column when None.
    :returns: a generator of Arrow tables.
    """
    step = max(1, int(rows))
    for index in range(parquet.metadata.num_row_groups):
        group = parquet.read_row_group(index, columns=columns)
        for start in range(0, group.num_rows, step):
            yield group.slice(start, step)
        del group


def _write_row_copy(project: str, table: str, data, part: str,
                    key_columns: Sequence[str], uid: str):
    """Write the float columns of one part as a row-major Zarr array.

    The array ``features`` is ``(rows, float columns)`` in the part's row
    order, in the widest float type of those columns (float32 at least),
    chunked :data:`_ROW_CHUNK` rows by every column; its column names are
    in ``columns.json``. Nulls are stored as NaN. ``data`` is an Arrow
    table or the written part as a ``pyarrow.parquet.ParquetFile``, which is
    read a block of rows at a time.
    """
    pa = _require("pyarrow")
    schema = getattr(data, "schema_arrow", None) or data.schema
    total = (int(data.metadata.num_rows) if hasattr(data, "schema_arrow")
             else data.num_rows)
    keep = set(key_columns) | set(_POINTER) | set(_PARTITION)
    names = [f.name for f in schema if f.name not in keep
             and pa.types.is_floating(f.type)]
    wide = any(schema.field(n).type == pa.float64() for n in names)
    dtype = np.dtype(np.float64 if wide else np.float32)
    final = os.path.join(project, _row_copy_path(part))
    temporary = f"{final}.tmp-{uid}"
    os.makedirs(temporary, exist_ok=True)
    array = _create_crop_array(temporary, (total, len(names)), dtype,
                               "features", chunk_rows=_ROW_CHUNK)
    step = _ROW_CHUNK * 64
    if hasattr(data, "schema_arrow"):
        blocks = _row_group_blocks(data, step, names)
    else:
        blocks = (data.slice(s, step) for s in range(0, total, step))
    start = 0
    for block in blocks:
        matrix = np.empty((block.num_rows, len(names)), dtype=dtype)
        for position, name in enumerate(names):
            matrix[:, position] = block.column(name).to_numpy(
                zero_copy_only=False)
        array[start:start + block.num_rows] = matrix
        start += block.num_rows
    with builtins.open(os.path.join(temporary, "columns.json"), "w",
                       encoding="utf-8") as handle:
        json.dump(names, handle)
    with builtins.open(os.path.join(temporary, ".zgroup"), "w",
                       encoding="utf-8") as handle:
        json.dump({"zarr_format": 2}, handle)
    os.replace(temporary, final)
    return {"path": os.path.relpath(final, project).replace(os.sep, "/"),
            "kind": "zarr", "table": _rows_name(table),
            "rows": int(total), **_fingerprint(final)}


_FILE_COLUMNS = (
    ("path", "VARCHAR"), ("table_name", "VARCHAR"), ("kind", "VARCHAR"),
    ("plate", "VARCHAR"), ("well", "VARCHAR"), ("rows", "BIGINT"),
    ("schema_version", "INTEGER"), ("sha256", "VARCHAR"),
    ("bytes", "BIGINT"), ("mtime_ns", "BIGINT"), ("written_at", "VARCHAR"),
    ("run_id", "VARCHAR"), ("schema_digest", "VARCHAR"),
    ("key_digest", "VARCHAR"), ("content_digest", "VARCHAR"),
    ("dtype_map_version", "INTEGER"), ("promoted", "VARCHAR"))

#: The catalog table naming the current score table of each output kind.
_ACTIVE_DDL = ("CREATE TABLE IF NOT EXISTS spacr_active_outputs (kind "
               "VARCHAR PRIMARY KEY, table_name VARCHAR, target VARCHAR, "
               "activated_at VARCHAR)")

_REGISTRY_DDL = (
    "CREATE TABLE IF NOT EXISTS spacr_schema (version INTEGER)",
    "CREATE TABLE IF NOT EXISTS spacr_tables (name VARCHAR PRIMARY KEY, "
    "sort_by VARCHAR, key_columns VARCHAR, created_at VARCHAR)",
    "CREATE TABLE IF NOT EXISTS spacr_files (path VARCHAR PRIMARY KEY, "
    "table_name VARCHAR, kind VARCHAR, plate VARCHAR, well VARCHAR, "
    "rows BIGINT, schema_version INTEGER, sha256 VARCHAR, bytes BIGINT, "
    "mtime_ns BIGINT, written_at VARCHAR, run_id VARCHAR)",
    "CREATE TABLE IF NOT EXISTS spacr_runs (run_id VARCHAR PRIMARY KEY, "
    "started_at VARCHAR, spacr_version VARCHAR, settings VARCHAR)",
    "ALTER TABLE spacr_runs ADD COLUMN IF NOT EXISTS code_sha VARCHAR",
    "ALTER TABLE spacr_runs ADD COLUMN IF NOT EXISTS widened VARCHAR",
    "CREATE TABLE IF NOT EXISTS spacr_columns (table_name VARCHAR, "
    "ordinal INTEGER, column_name VARCHAR, family VARCHAR, "
    "stored_type VARCHAR, compute_type VARCHAR, nullable BOOLEAN, "
    "dtype_map_version INTEGER)",
    _ACTIVE_DDL,
) + tuple(f"ALTER TABLE spacr_files ADD COLUMN IF NOT EXISTS {name} {kind}"
          for name, kind in _FILE_COLUMNS[12:])


def _message(text: str, **values: Any) -> str:
    """``text`` in the interface language, its ``{name}`` fields filled."""
    from .qt.i18n import tr

    return tr(text, **values)


def _schema_digest(schema) -> str:
    """The sha256 of a schema's column names and types, in order."""
    digest = hashlib.sha256()
    for field in schema:
        digest.update(f"{field.name}\0{field.type}\n".encode("utf-8"))
    return digest.hexdigest()


def _column_digest(column) -> str:
    """The sha256 of one Arrow column's values, independent of chunking."""
    pa = _require("pyarrow")
    one = pa.table({"v": pa.chunked_array(column.chunks).combine_chunks()
                    if hasattr(column, "chunks") else column})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, one.schema) as stream:
        stream.write_table(one)
    return hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()


def _source(paths: Sequence[str], *, uniform: bool = False) -> str:
    """The ``read_parquet`` expression over ``paths``.

    :param uniform: every file has one schema (the catalog guarantees it),
        so DuckDB binds the first footer instead of unifying every file's
        on each query.
    """
    listed = ", ".join(_literal(p) for p in paths)
    return (f"read_parquet([{listed}], hive_partitioning = true, "
            f"hive_types = {{'plate': VARCHAR, 'well': VARCHAR}}, "
            f"union_by_name = {'false' if uniform else 'true'})")


#: Seconds :func:`_connect` retries a catalog another process holds open (item 1072).
_CONNECT_WAIT = 120.0


def _lock_conflict(error: BaseException) -> bool:
    """Whether a DuckDB error is another process, or another thread's database, holding the file."""
    return any(text in str(error) for text in (
        "Could not set lock", "Unique file handle conflict",
        "same database file with a different configuration"))


def _connect_file(duckdb, path: str, read_only: bool):
    """Open the DuckDB file ``path``; wait while another process holds it (item 1072).

    DuckDB lets one process at a time open a file read-write, and no
    other process may open it at all meanwhile, so a lane that registers
    while another reads or writes the catalog waits (0.05 s, doubling to
    1 s) for up to :data:`_CONNECT_WAIT` seconds, and beyond that for as
    long as another live process holds the project's register lock (item
    1258: widening a column of a large plate takes minutes). Other errors
    are raised at once.

    :raises _StoreBusy: the lock stayed held for :data:`_CONNECT_WAIT`
        seconds by something other than a register.
    """
    deadline = time.monotonic() + _CONNECT_WAIT
    delay = 0.05
    while True:
        try:
            return duckdb.connect(path, read_only=read_only)
        except duckdb.Error as error:
            if not _lock_conflict(error):
                raise
            if (time.monotonic() + delay > deadline
                    and not _registering_elsewhere(os.path.dirname(path))):
                raise _StoreBusy(_message(
                    "{path} stayed open in another process for {seconds} s, "
                    "so it could not be opened {mode}: {error}", path=path,
                    seconds=int(_CONNECT_WAIT),
                    mode="read-only" if read_only else "for writing",
                    error=str(error).splitlines()[0])) from error
            time.sleep(delay)
            delay = min(delay * 2, 1.0)


def _connect(path: Optional[str] = None, *, read_only: bool = False,
             threads: Optional[int] = None):
    """A DuckDB connection, in memory when ``path`` is None."""
    duckdb = _require("duckdb")
    conn = (_connect_file(duckdb, path, read_only) if path
            else duckdb.connect())
    conn.execute("SET enable_progress_bar = false")
    if not path:
        conn.execute("SET parquet_metadata_cache = true")
    if threads:
        conn.execute(f"SET threads = {int(threads)}")
    return conn


def _uniform(digests: Sequence[Optional[str]]) -> bool:
    """Whether every file of a table has the same recorded schema."""
    return bool(digests) and None not in digests and len(set(digests)) == 1


def _rebuild_views(conn, project: str, tables: Sequence[str]) -> None:
    """Point each table's catalog view at its registered Parquet files.

    The paths are relative to the project, so a copied project opens in
    the DuckDB CLI started in its folder. A table whose files all record
    one schema is read without ``union_by_name``.
    """
    conn.execute(f"SET file_search_path = {_literal(project)}")
    for name in tables:
        rows = conn.execute(
            "SELECT path, schema_digest FROM spacr_files WHERE table_name = ? "
            "AND kind = 'parquet' ORDER BY plate, well, path",
            [name]).fetchall()
        if rows:
            same = _uniform([r[1] for r in rows])
            conn.execute(
                f"CREATE OR REPLACE VIEW {_ident(name)} AS SELECT * FROM "
                f"{_source([r[0] for r in rows], uniform=same)}")
        elif conn.execute("SELECT 1 FROM spacr_files WHERE table_name = ? AND "
                          "kind = ? LIMIT 1", [name, _SEALED]).fetchone():
            from .store_seal import native_select

            conn.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS "
                         f"{native_select(name)}")
        else:
            conn.execute(f"DROP VIEW IF EXISTS {_ident(name)}")


def _alive(pid: int, started: Any = None) -> bool:
    """Whether the process ``pid`` runs and, when ``started`` is given, began then.

    A process id is used again after its process has gone; a start time that
    differs tells the two apart (:func:`spacr._gpu_governor._alive`). A
    process that has ended and waits for its parent to collect it is gone:
    it finishes nothing.
    """
    from ._gpu_governor import _alive as alive

    if not alive(pid, started):
        return False
    try:
        import psutil

        return psutil.Process(int(pid)).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return alive(pid, started)


@functools.lru_cache(maxsize=1)
def _this_host() -> str:
    """This computer since its last start: its name and, on Linux, the boot id and pid namespace.

    A process id means something only there: on another computer, in
    another container or after a restart it names another process.
    """
    import platform

    found = [platform.node()]
    try:
        with builtins.open("/proc/sys/kernel/random/boot_id",
                           encoding="ascii") as handle:
            found.append(handle.read().strip())
        found.append(os.readlink("/proc/self/ns/pid"))
    except OSError:
        pass
    return " ".join(found)


@functools.lru_cache(maxsize=4)
def _started(pid: int) -> Optional[float]:
    """When process ``pid`` began (:func:`spacr._gpu_governor._process_start`), read once."""
    from ._gpu_governor import _process_start

    return _process_start(pid)


def _read_lock(path: str) -> tuple:
    """``(text, holder)`` of a lock file; ``holder`` is None when unreadable.

    ``holder`` has ``pid`` and, since item 1258, ``started``, ``host`` and
    ``token``. An older spaCR writes the process id alone.

    :raises OSError: when the file is gone.
    """
    with builtins.open(path, encoding="utf-8") as handle:
        text = handle.read()
    try:
        found = json.loads(text)
        holder = found if isinstance(found, dict) else {"pid": int(found)}
        return text, {**holder, "pid": int(holder["pid"])}
    except (ValueError, KeyError, TypeError):
        return text, None


def _before_restart(host: Any, stamp: float) -> bool:
    """Whether ``host`` is this computer before its last start and ``stamp`` is older than that."""
    then, now = str(host).rsplit(" ", 2), _this_host().rsplit(" ", 2)
    if len(then) != 3 or len(now) != 3 or then[0] != now[0] or then[1] == now[1]:
        return False
    try:
        import psutil

        return stamp < psutil.boot_time()
    except Exception:
        return False


def _holder_state(holder, stamp: float = float("inf")) -> str:
    """``alive``, ``dead`` or ``unknown`` for the holder of a lock file last touched at ``stamp``."""
    if holder is None:
        return "unknown"
    if holder.get("host") not in (None, _this_host()):
        return "dead" if _before_restart(holder["host"], stamp) else "unknown"
    if _alive(holder["pid"], holder.get("started")):
        return "alive"
    return "unknown" if holder.get("host") is None else "dead"


def _registering_elsewhere(project: str) -> bool:
    """Whether another live process of this computer holds the project's register lock."""
    path = os.path.join(project, _LOCK)
    try:
        _text, holder = _read_lock(path)
    except OSError:
        return False
    return (_holder_state(holder) == "alive"
            and int(holder["pid"]) != os.getpid())


def _take_over_lock(path: str, text: str) -> None:
    """Remove the lock file ``path`` of a dead holder, if it is still that one.

    Two waiters may both find the holder dead. The second must not remove
    the lock the first has taken since, so one at a time looks again, under
    ``<lock>.takeover``, and removes the file only when it still reads
    ``text``.
    """
    guard = f"{path}.takeover"
    try:
        os.close(os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(guard) > 60.0:
                _remove(guard)
        except OSError:
            pass
        return
    try:
        if _read_lock(path)[0] == text:
            _log.warning("the lock %s was left by a process that is gone "
                         "(%s); taken over", path, text.strip())
            _remove(path)
    except OSError:
        pass
    finally:
        _remove(guard)


def _writer_record() -> Dict[str, Any]:
    """Who writes a part: this computer, this process and the one whose pool it works for.

    ``chain`` is ``[[pid, start], ...]``, this process first. A pool worker
    names its parent too, since the parent registers what its workers wrote.
    """
    import multiprocessing

    chain = [[os.getpid(), _started(os.getpid())]]
    parent = multiprocessing.parent_process()
    if parent is not None:
        chain.append([parent.pid, _started(parent.pid)])
    return {"host": _this_host(), "chain": chain}


def _part_owner(manifest: Mapping[str, Any], stamp: float) -> str:
    """Whose waiting part this is: ``mine``, ``other`` or ``left`` (item 1258).

    ``mine``: written by this process or by a worker of its pools.
    ``other``: its writer, or the process that writer works for, still runs,
    or may run on another computer. ``left``: they are gone, a writer on
    another computer has not registered it for :data:`_LEFT_BEHIND`
    seconds, or an older spaCR, which names no writer, left it more than
    :data:`_LOCK_STALE` seconds ago.

    :param manifest: the waiting manifest.
    :param stamp: when it was written, as a file time.
    """
    record = manifest.get("writer")
    age = time.time() - stamp
    if not isinstance(record, Mapping):
        return "left" if age > _LOCK_STALE else "other"
    if record.get("host") != _this_host():
        gone = _before_restart(record.get("host"), stamp)
        return "left" if gone or age > _LEFT_BEHIND else "other"
    chain = [tuple(entry) for entry in record.get("chain") or ()]
    if (os.getpid(), _started(os.getpid())) in chain:
        return "mine"
    return ("other" if any(_alive(pid, started) for pid, started in chain)
            else "left")


def _touch_lock(path: str, text: str, stop) -> None:
    """Touch a held lock file every :data:`_LOCK_BEAT` seconds until ``stop`` is set."""
    while not stop.wait(_LOCK_BEAT):
        try:
            if _read_lock(path)[0] != text:
                return
            os.utime(path)
        except OSError:
            continue


@contextmanager
def _register_lock(project: str, wait: Optional[float] = None, *,
                   name: str = _LOCK):
    """Hold the project's register lock file; wait while another live process holds it.

    The file is made with ``O_EXCL`` and names its holder: process id,
    start time and computer. A waiter keeps waiting while the holder lives,
    however long its work takes (item 1258), with a log line every
    :data:`_LOCK_WAIT` seconds. The lock of a holder that is gone is taken
    over at once; the start time tells it from a later process with the
    same id. A holder on another computer (the project is on a network
    disk) cannot be looked up; it touches its file every
    :data:`_LOCK_BEAT` seconds, and the lock is taken over once the file
    has not changed for :data:`_LOCK_STALE` seconds of the waiter's own
    clock.

    :param project: the project folder.
    :param wait: seconds to wait before giving up, None for no limit.
    :param name: the lock file's name in the project folder.
    :raises _StoreBusy: when the lock stays held for ``wait`` seconds, or
        at once when this thread holds it already.
    """
    import threading

    path = os.path.abspath(os.path.join(project, name))
    mine = (os.getpid(), threading.get_ident())
    if _LOCKS_HELD.get(path) == mine:
        raise _StoreBusy(_message(
            "this thread holds {lock} already", lock=path))
    text = json.dumps({"pid": os.getpid(), "started": _started(os.getpid()),
                       "host": _this_host(), "token": uuid.uuid4().hex})
    began = said = time.monotonic()
    delay = 0.05
    seen, since = None, began
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(handle, text.encode("utf-8"))
            finally:
                os.close(handle)
            break
        except FileExistsError:
            pass
        now = time.monotonic()
        try:
            held, holder = _read_lock(path)
            stamp = (held, os.stat(path).st_mtime_ns)
        except OSError:
            time.sleep(0.01)
            continue
        if stamp != seen:
            seen, since = stamp, now
        state = _holder_state(holder, stamp[1] / 1e9)
        old = (holder is not None and holder.get("host") is None
               and time.time() - stamp[1] / 1e9 > _LOCK_STALE)
        if state == "dead" or (state == "unknown" and (
                old or now - since > _LOCK_STALE)):
            _take_over_lock(path, held)
            if not os.path.exists(path):
                continue
        if wait is not None and now - began > wait:
            raise _StoreBusy(_message(
                "another process is registering {project}; its lock "
                "file {lock} stayed for {seconds} s", project=project,
                lock=path, seconds=int(wait)))
        if now - said >= _LOCK_WAIT:
            said = now
            _log.warning("store %s: waiting for %s for %d s; its holder is "
                         "%s (%s)", project, name, int(now - began), state,
                         held.strip())
        time.sleep(delay)
        delay = min(delay * 2, 1.0)
    _LOCKS_HELD[path] = mine
    stop = threading.Event()
    threading.Thread(target=_touch_lock, args=(path, text, stop), daemon=True,
                     name="spacr-store-lock").start()
    try:
        yield
    finally:
        stop.set()
        _LOCKS_HELD.pop(path, None)
        try:
            if _read_lock(path)[0] == text:
                _remove(path)
        except OSError:
            pass


def _write_version(project: str) -> None:
    """Write the layout version into ``STORE_VERSION`` when it differs."""
    path = os.path.join(project, STORE_VERSION_FILE)
    text = f"{SCHEMA_VERSION}\n"
    try:
        with builtins.open(path, encoding="ascii") as handle:
            if handle.read() == text:
                return
    except OSError:
        pass
    with builtins.open(f"{path}.tmp", "w", encoding="ascii") as handle:
        handle.write(text)
    os.replace(f"{path}.tmp", path)


def _check_version(project: str) -> None:
    """Refuse a store a newer spaCR wrote."""
    try:
        with builtins.open(os.path.join(project, STORE_VERSION_FILE),
                           encoding="ascii") as handle:
            found = int(handle.read().strip())
    except (OSError, ValueError):
        return
    if found > SCHEMA_VERSION:
        raise StoreError(_message(
            "{project} is store version {found}; this spaCR reads up to "
            "version {known}. Update spaCR to open it.", project=project,
            found=found, known=SCHEMA_VERSION))


def _same_columns(schema, reference) -> bool:
    """Whether two schemas have the same column names and types in order."""
    return ([(f.name, f.type) for f in schema]
            == [(f.name, f.type) for f in reference])


def _refuse_retype(path: str, schema, reference, table: str,
                   allowed=()) -> None:
    """Refuse a rewrite that changes the stored type of a column ``schema`` holds (item 1195).

    The one guard of every rewrite of a registered part (the additive
    backfill, the declared-schema widening, :func:`repair_null_types` and
    :func:`repair_dtype_drift` all reach it through :func:`_conformed_part`).
    A column the part holds keeps its Arrow type exactly; it may change
    only when it is of the Parquet null type (it holds no value) or its
    caller names it in ``allowed``.

    :param path: the part, for the message.
    :param schema: the part's Arrow schema as stored.
    :param reference: the schema it is about to be rewritten to.
    :param table: the table name, for the message.
    :param allowed: the column names whose type may change.
    :raises DtypeChangeError: naming every other column whose type would change.
    """
    pa = _require("pyarrow")
    target = {f.name: f.type for f in reference}
    permitted = set(allowed)
    changed = [f"{f.name} ({f.type} -> {target[f.name]})" for f in schema
               if f.name in target and f.type != target[f.name]
               and not pa.types.is_null(f.type) and f.name not in permitted]
    if changed:
        raise DtypeChangeError(_message(
            "{path}: rewriting this part of {table} would change the stored "
            "type of {names}; a rewrite keeps every existing column's type. "
            "Name the column in the writer's retypes_columns to change it on "
            "purpose.", path=path, table=table,
            names=", ".join(changed[:8])))


def _conformed_part(path: str, reference, table: str, *,
                    retypes=None, patches=None, drops=()) -> None:
    """Rewrite one part so its columns are ``reference``'s, losslessly.

    A column the part lacks becomes null (a column the writer derives,
    ``field`` or ``object_key``, takes the writer's value from the part's
    own columns, :func:`_derived_column`), a column of another type is cast
    exactly (a value that does not fit refuses), and the columns are put in
    the reference's order. Row groups, order and statistics are kept; the
    part is read and written one row group at a time, never whole. Every
    column the part holds keeps its values, so this is the one backfill of
    the additive schema evolution (item 1170) as well; a part holding a
    column ``reference`` lacks is refused unless ``drops`` names it.

    Item 1195: a registered part (``retypes`` given) keeps every column's
    stored type unless ``retypes`` names it (:func:`_refuse_retype`); the
    rewrite is Arrow-native, so the values of the columns it keeps are
    bit-identical and the rows keep their order. A float column cast to a
    narrower float refuses a finite value that would turn infinite.

    :param retypes: None for a new, unregistered part (each column is cast
        to the reference type); for a registered part, the column names
        whose type may change.
    :param patches: ``column -> (rows, values)``, values to put in place of
        the part's own at those part rows (``spacr store repair-inf``,
        item 1201); every other value is kept. A value the column's type
        cannot hold refuses.
    :param drops: columns taken out of the part on purpose (item 1279).
    :raises StoreError: when the part holds a column the reference lacks,
        or a value does not fit.
    :raises DtypeChangeError: when ``retypes`` is given and a column it
        does not name would change type.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    pq = _require("pyarrow.parquet")
    part = pq.ParquetFile(path)
    schema = part.schema_arrow.remove_metadata()
    if retypes is not None:
        _refuse_retype(path, schema, reference, table, retypes)
    extra = [n for n in schema.names if n not in set(reference.names) and n not in drops]
    if extra:
        raise StoreError(_message(
            "{path}: column(s) {names} are not in the other parts of "
            "{table}; one table has one schema. Declare {names} for {table} "
            "in spacr/store_columns.py (ADDED_COLUMNS), or name it in the "
            "writer's adds_columns, or drop it from the rows.",
            path=path, names=", ".join(extra[:5]), table=table))
    temporary = f"{path}.tmp-{uuid.uuid4().hex}"
    out = pq.ParquetWriter(temporary, reference, **_writer_options(reference))
    start = 0
    try:
        for index in range(part.metadata.num_row_groups):
            data = part.read_row_group(index)
            for name in _WRITER_DERIVED:
                if name in reference.names and name not in data.column_names:
                    made = _derived_column(name, data)
                    if made is not None:
                        data = data.append_column(name, made)
            arrays = []
            for field in reference:
                if field.name not in data.column_names:
                    arrays.append(pa.nulls(data.num_rows, field.type))
                    continue
                column = data.column(field.name)
                if column.type != field.type:
                    if (pa.types.is_integer(field.type)
                            and pa.types.is_floating(column.type)):
                        column = pc.if_else(pc.is_nan(column), pa.scalar(
                            None, column.type), column)
                    try:
                        cast = pc.cast(column, field.type, safe=True)
                        if (pa.types.is_floating(column.type)
                                and pa.types.is_floating(field.type)
                                and _overflows(column, cast)):
                            raise pa.ArrowInvalid("a finite value overflows")
                        column = cast
                    except (pa.ArrowInvalid,
                            pa.ArrowNotImplementedError) as error:
                        raise StoreError(_message(
                            "{path}: column {column} ({found}) does not fit "
                            "{expected}, the type of the other parts of "
                            "{table}", path=path, column=field.name,
                            found=str(column.type), expected=str(field.type),
                            table=table)) from error
                arrays.append(column)
            block = _patched_rows(pa.Table.from_arrays(arrays,
                                                       schema=reference),
                                  patches or {}, start, path)
            start += data.num_rows
            out.write_table(block, row_group_size=max(1, data.num_rows))
        out.close()
    except BaseException:
        try:
            out.close()
        except Exception:
            pass
        _remove(temporary)
        raise
    _fsync(temporary)
    os.replace(temporary, path)


def _patched_rows(data, patches, start: int, path: str):
    """``data`` (the part rows from ``start``) with the ``patches`` that fall in it put in place.

    :param data: one row group of a part, an Arrow table.
    :param patches: ``column -> (rows, values)``, part rows and values; rows
        None replaces the whole column by ``values``, a float64 Arrow array
        of the part's length (:func:`_replaced_column`, item 1255).
    :param start: the part row of ``data``'s first row.
    :param path: the part, for the message.
    :raises StoreError: when a patched column is neither a float nor a text
        column of the part, or a value is beyond the range of its type. A
        text column takes the values as given (``spacr store reorganize``
        rewrites path columns this way).
    """
    pa = _require("pyarrow")
    for name, (rows, values) in patches.items():
        if rows is None:
            data = _replaced_column(data, name, values.slice(start, data.num_rows), path)
            continue
        rows = np.asarray(rows, dtype=np.int64)
        here = (rows >= start) & (rows < start + data.num_rows)
        if not here.any():
            continue
        if name in data.column_names and (
                pa.types.is_string(data.column(name).type)
                or pa.types.is_large_string(data.column(name).type)):
            column = data.column(name)
            texts = column.to_pylist()
            for row, value in zip(rows[here] - start,
                                  np.asarray(values, dtype=object)[here]):
                texts[int(row)] = None if value is None else str(value)
            data = data.set_column(data.schema.get_field_index(name),
                                   data.schema.field(name),
                                   pa.array(texts, column.type))
            continue
        if (name not in data.column_names
                or not pa.types.is_floating(data.column(name).type)):
            raise StoreError(f"{path}: {name} is not a float column (nor a "
                             "text column) of the part; only float and text "
                             "values are patched")
        column = data.column(name)
        kind = column.type
        array = np.array(column.to_numpy(), dtype="float64")
        nulls = np.array(column.is_null())
        new = np.asarray(values, dtype="float64")[here]
        array[rows[here] - start] = new
        nulls[rows[here] - start] = False
        target = np.dtype(kind.to_pandas_dtype())
        finite = new[np.isfinite(new)]
        if finite.size and np.max(np.abs(finite)) > float(np.finfo(target).max):
            raise StoreError(_message(
                "{path}: a patched value of {column} is beyond the range of "
                "{kind}; widen the column first", path=path, column=name,
                kind=str(kind)))
        data = data.set_column(data.schema.get_field_index(name),
                               data.schema.field(name), pa.array(
                                   array.astype(target), kind, mask=nulls))
    return data


def _replaced_column(data, name: str, values, path: str):
    """``data`` with the numeric column ``name`` replaced by ``values``, in the column's own type (item 1255).

    :param data: one row group of a part, an Arrow table.
    :param name: a float, integer or boolean column of ``data``.
    :param values: float64 Arrow array of ``data.num_rows`` values, null
        where there is none.
    :param path: the part, for the message.
    :raises StoreError: when the column is missing or not numeric, or a value
        does not fit its type.
    """
    pa = _require("pyarrow")
    kind = data.schema.field(name).type if name in data.column_names else None
    if kind is None or not (pa.types.is_floating(kind) or pa.types.is_integer(kind)
                            or pa.types.is_boolean(kind)):
        raise StoreError(f"{path}: {name} is not a numeric column of the part; "
                         "only numeric columns are replaced")
    if len(values) != data.num_rows:
        raise StoreError(f"{path}: {len(values)} new values of {name} for "
                         f"{data.num_rows} rows")
    nulls = np.asarray(values.is_null())
    new = np.where(nulls, 0.0, np.asarray(values.fill_null(0.0).to_numpy(
        zero_copy_only=False), dtype="float64"))
    finite = new[np.isfinite(new)]
    if not pa.types.is_floating(kind) and finite.size and np.max(np.abs(finite)) > 2 ** 53:
        raise StoreError(f"{path}: {name} holds integers beyond 2**53, which are not replaced")
    target = np.dtype(bool) if pa.types.is_boolean(kind) else np.dtype(kind.to_pandas_dtype())
    if pa.types.is_floating(kind):
        fits = not finite.size or np.max(np.abs(finite)) <= float(np.finfo(target).max)
    else:
        low, high = ((0, 1) if target == bool else
                     (np.iinfo(target).min, np.iinfo(target).max))
        fits = bool(finite.size == new.size and (new == np.rint(new)).all()
                    and (new >= low).all() and (new <= high).all())
    if not fits:
        raise StoreError(f"{path}: a new value of {name} does not fit its type {kind}")
    return data.set_column(data.schema.get_field_index(name), data.schema.field(name),
                           pa.array(new.astype(target), kind, mask=nulls))


def _copy_columns(path: str, target: str, columns: Sequence[str]) -> None:
    """Copy ``columns`` of a Parquet file to ``target``, row group by row group, in their own types (item 1255)."""
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    source = pq.ParquetFile(path)
    schema = source.schema_arrow.remove_metadata()
    columns = [c for c in schema.names if c in set(columns)]
    with pq.ParquetWriter(target + ".tmp", pa.schema([schema.field(c) for c in columns]),
                          compression="zstd") as out:
        for group in range(source.metadata.num_row_groups):
            out.write_table(source.read_row_group(group, columns=columns).replace_schema_metadata(None))
    os.replace(target + ".tmp", target)


def _rewrite_as(path: str, target: str, schema, extra=None) -> None:
    """Write the Parquet file ``path`` to ``target`` with the columns of ``schema``.

    :param path: the file.
    :param target: the new file.
    :param schema: the Arrow schema of the new file, metadata included.
    :param extra: Arrow table with the values, row by row, of the columns
        ``path`` lacks.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")

    source = pq.ParquetFile(path)
    meta = source.metadata
    codec = meta.row_group(0).column(0).compression.lower() if meta.num_row_groups else "snappy"
    start = 0
    with pq.ParquetWriter(target, schema,
                          compression="none" if codec == "uncompressed" else codec) as out:
        for group in range(meta.num_row_groups):
            data = source.read_row_group(group, columns=[
                n for n in source.schema_arrow.names if n in schema.names])
            piece = None if extra is None else extra.slice(start, data.num_rows)
            out.write_table(pa.Table.from_arrays(
                [(data if n in data.column_names else piece).column(n) for n in schema.names],
                schema=schema), row_group_size=max(1, data.num_rows))
            start += data.num_rows
    _fsync(target)


def _rewrite_columns(path: str, target: str, values, drops: Sequence[str] = (),
                     adds: Optional[Mapping[str, Any]] = None) -> None:
    """Write the Parquet file ``path`` to ``target`` with the columns of ``values`` in place of its own (item 1255).

    ``feature_definitions`` is added to a file that lacks it.

    :param path: the file.
    :param target: the new file.
    :param values: the new columns, an Arrow table in the row order of ``path``.
    :param drops: columns left out of the new file.
    :param adds: ``column -> Arrow type`` of the columns of ``values`` the
        file gets at its end.
    """
    from .measurement_schema import FEATURE_DEFINITIONS_COLUMN as stamp

    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    source = pq.ParquetFile(path)
    meta = source.metadata
    codec = (meta.row_group(0).column(0).compression.lower() if meta.num_row_groups else "snappy")
    patches = {c: (None, values.column(c)) for c in values.column_names}
    start = 0
    schema = source.schema_arrow
    lacks = {n: k for n, k in (adds or {}).items() if n not in schema.names}
    if stamp in patches and stamp not in schema.names:
        lacks[stamp] = pa.int32()
    schema = pa.schema([f for f in schema if f.name not in set(drops)]
                       + [pa.field(n, k) for n, k in lacks.items()], metadata=schema.metadata)
    with pq.ParquetWriter(target, schema,
                          compression="none" if codec == "uncompressed" else codec) as out:
        for group in range(meta.num_row_groups):
            data = source.read_row_group(group, columns=[
                n for n in source.schema_arrow.names if n in schema.names])
            for name, kind in lacks.items():
                data = data.append_column(schema.field(name), pa.nulls(data.num_rows, kind))
            out.write_table(_patched_rows(data, patches, start, path),
                            row_group_size=max(1, data.num_rows))
            start += data.num_rows
    _fsync(target)


def _columns_rows(table: str, schema, version) -> List[tuple]:
    """The ``spacr_columns`` rows of one table's schema."""
    pa = _require("pyarrow")
    rows = []
    for position, field in enumerate(schema):
        compute = _compute_type(field.type)
        rows.append((table, position, field.name, _dtype_family(field.name),
                     str(field.type), compute, bool(field.nullable),
                     version))
    return rows


#: The columns the store adds to a key table; they are not the main table's.
_KEY_EXTRA = ("_part", "_row_group", "_group_row")


def _identifier_column(name: str, key_columns) -> bool:
    """Whether ``name`` names an object, so it stays integer (item 1132b).

    The table's key columns, the crop pointer and ``id`` / ``*_id`` columns
    are identifiers; every other numeric column is a measurement.
    """
    return (name in set(key_columns) or name in _POINTER or name == "id"
            or name.endswith("_id"))


def _promoted_type(declared, found, identifier: bool):
    """The one type a column takes when two parts hold it as ``declared`` and ``found``.

    Item 1132b: the type follows the column, never the data of one part.
    Two numeric types meet at the narrowest type that holds both exactly
    (an int64 and a float64 measurement are float64, a nullable numeric); an
    identifier stays integer, a float part's values are cast to it (NaN
    becomes null, a fractional value refuses). A null-typed (all-null)
    column takes the other type. Any other difference keeps ``declared``,
    and the exact cast in :func:`_conformed_part` decides.
    """
    pa = _require("pyarrow")
    if declared == found:
        return declared
    if pa.types.is_null(declared):
        return found
    if pa.types.is_null(found):
        return declared

    def numeric(kind):
        """Whether an Arrow type is an integer or floating type."""
        return pa.types.is_integer(kind) or pa.types.is_floating(kind)

    if not (numeric(declared) and numeric(found)):
        return declared
    dtypes = [np.dtype(t.to_pandas_dtype()) for t in (declared, found)]
    integers = [d for d in dtypes if d.kind in "iu"]
    if identifier and integers:
        out = (integers[0] if len(integers) == 1
               else np.promote_types(*integers))
        if out.kind not in "iu":
            out = np.dtype("int64")
    else:
        out = np.promote_types(*dtypes)
    return pa.from_numpy_dtype(out)


def _retype_allowed(stored, kind, name: str, key_columns, retypes) -> bool:
    """Whether a registered column of type ``stored`` may become ``kind`` (item 1195).

    The stored type of a registered column wins: a new part is cast to it.
    It changes only when it is the Parquet null type (item 1192), when an
    integer MEASUREMENT meets a float part (item 1132b: a float with NaN
    holds every integer value the column had), when a float IDENTIFIER
    becomes integer (item 1132b; the exact cast refuses a fractional
    value), or when a writer names the column in ``retypes_columns``. A
    float never widens to a wider float (a float16 column stays float16;
    item 1195), unless the new part's values do not fit it, which
    :func:`_reconcile` passes in ``retypes`` (:func:`_stored_overflow`, item
    1201).
    """
    pa = _require("pyarrow")
    if stored == kind or name in set(retypes) or pa.types.is_null(stored):
        return True
    identifier = _identifier_column(name, key_columns)
    if pa.types.is_floating(stored) and pa.types.is_integer(kind):
        return identifier
    return (pa.types.is_integer(stored) and pa.types.is_floating(kind)
            and not identifier)


def _declared_schema(first, schemas, key_columns, *, held=(), retypes=()):
    """``first`` with each column promoted to hold every schema's type of it.

    Item 1195: the ``held`` schemas (the registered parts) are promoted
    among themselves first; a column they hold then keeps its type against
    the new ``schemas`` unless :func:`_retype_allowed`, so the new part is
    cast to the stored type and no registered part is rewritten to a wider
    type.
    """
    pa = _require("pyarrow")
    fields = {f.name: f for f in first}

    def promote(schema, stored):
        """Promote ``fields`` by one schema, keeping ``stored`` types."""
        for field in schema:
            have = fields.get(field.name)
            if have is None:
                continue
            kind = _promoted_type(have.type, field.type, _identifier_column(
                field.name, key_columns))
            if kind == have.type:
                continue
            if field.name in stored and not _retype_allowed(
                    stored[field.name], kind, field.name, key_columns,
                    retypes):
                continue
            fields[field.name] = have.with_type(kind)

    for schema in held:
        promote(schema, {})
    stored = {n: f.type for n, f in fields.items()} if held else {}
    for schema in schemas:
        promote(schema, stored)
    return pa.schema([fields[n] for n in first.names])


def _evolved_schema(first, schemas, adds):
    """``first`` with the columns of ``schemas`` named in ``adds`` it lacks (item 1170).

    The additive schema evolution: a writer that adds new columns to a
    table names them (``adds_columns`` of :class:`WellWriter`), and the
    table's one schema gains them. Each new column goes after the column
    that precedes it in the part that brings it, so a part with the new
    columns keeps its own order and the old parts get them in the same
    place. A column in ``adds`` that the table already holds changes
    nothing here (its type follows :func:`_promoted_type`, and a value
    that does not fit still refuses); a column a part holds that the table
    lacks and ``adds`` does not name is left out, so
    :func:`_conformed_part` refuses it as before.

    :param first: the table's schema.
    :param schemas: the new parts' schemas.
    :param adds: the column names the new parts may add.
    :returns: the evolved schema (``first`` itself when nothing is added).
    """
    pa = _require("pyarrow")
    allowed = set(adds)
    if not allowed:
        return first
    fields = list(first)
    names = [f.name for f in fields]
    for schema in schemas:
        previous = None
        for field in schema:
            if field.name in names:
                previous = field.name
                continue
            if field.name not in allowed:
                continue
            at = 0 if previous is None else names.index(previous) + 1
            names.insert(at, field.name)
            fields.insert(at, field)
            previous = field.name
    if len(fields) == len(first):
        return first
    return pa.schema(fields)


def _evolved_keys(first, names, added, main_schema, key_columns):
    """The key table's schema and columns with the main table's added columns (item 1170).

    An added column goes to the key table when :func:`_write_keys` would
    put it there (a key column, the crop pointer, a partition column or a
    column that is not a float), after the nearest column that precedes it
    in the main table and is in the key table.

    :returns: ``(schema, names)``; ``names`` without the locator columns.
    """
    pa = _require("pyarrow")
    keep = set(key_columns) | set(_POINTER) | set(_PARTITION)
    names = list(names)
    for name in added:
        field = main_schema.field(name)
        if name in names or not (name in keep
                                 or not pa.types.is_floating(field.type)):
            continue
        before = main_schema.names[:main_schema.names.index(name)]
        previous = next((n for n in reversed(before) if n in names), None)
        names.insert(0 if previous is None else names.index(previous) + 1,
                     name)
    if len(names) == len([n for n in first.names if n not in _KEY_EXTRA]):
        return first, names
    held = {f.name: f for f in first}
    fields = [held[n] if n in held else main_schema.field(n) for n in names]
    fields += [held[n] for n in _KEY_EXTRA if n in held]
    return pa.schema(fields), names


def _rebuilt_keys(project: str, path: str, main_path: str, names, main_schema,
                  reference) -> None:
    """Write one new part's key table again with ``names``, read from its main part.

    The key table's columns are the table's first-seen key columns, in
    their declared types, whatever the part's own dtypes made of them
    (item 1132b). ``_part``, ``_row_group`` and ``_group_row`` are kept.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    old = pq.read_table(path)
    from_main = [n for n in names if n in main_schema.names]
    main = (pq.read_table(main_path, columns=from_main) if from_main
            else None)
    arrays, fields = [], []
    for name in names:
        if name in from_main:
            column = main.column(name)
        elif name in old.column_names:
            column = old.column(name)
        else:
            column = pa.nulls(old.num_rows, reference.field(name).type)
        arrays.append(column)
        fields.append(pa.field(name, column.type))
    for name in _KEY_EXTRA:
        arrays.append(old.column(name))
        fields.append(old.schema.field(name))
    keys = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    temporary = f"{path}.tmp-{uuid.uuid4().hex}"
    pq.write_table(keys, temporary, compression="zstd",
                   row_group_size=_KEYS_GROUP_ROWS, write_statistics=True)
    _fsync(temporary)
    os.replace(temporary, path)


#: The infix of the hard-linked copy of a registered part a register
#: rewrites (:func:`_widen_registered`); removed after the commit, put back
#: by :func:`_restore_widened` when the commit never happened.
_WIDEN_BACKUP = ".tmp-widen-"

#: What the name of a part widened before the lock is taken ends in.
_WIDEN_AHEAD = ".tmp-ahead-"

#: Bytes of registered parts a register widens while it holds the lock; more
#: are widened beside the old parts with the lock released (item 1258).
_WIDEN_LOCKED_BYTES = 64 * 2 ** 20

#: Times a register lets go of its lock to widen parts that other writers
#: registered meanwhile, before it widens them under the lock.
_WIDEN_ROUNDS = 3


class _WidenAhead(Exception):
    """A register needs registered parts rewritten and lets go of the lock for it.

    ``parts`` lists ``(path, declared schema, table, retypes)``; nothing
    registered has changed. Raised by :func:`_reconcile`, caught by
    :func:`register`.
    """

    def __init__(self, parts):
        """Keep the parts to rewrite."""
        super().__init__(f"{len(parts)} part(s) to widen")
        self.parts = parts


def _widen_beside(project: str, parts, ahead: Dict[str, Dict[str, Any]]) -> None:
    """Write the widened copy of each of ``parts`` beside it, without the lock (item 1258).

    The registered part is only read. ``ahead`` gets ``path -> {"copy",
    "stat", "declared", "retypes", "found"}``; :func:`_widen_registered`
    puts a copy in place under the lock when the part, the schema and the
    columns to retype are still the ones it was made for, and rewrites the
    part itself otherwise.
    """
    import shutil

    for rel, declared, table, retypes in parts:
        full = os.path.join(project, rel)
        held = ahead.pop(rel, None)
        if held is not None:
            _remove(held["copy"])
        copy = f"{full}{_WIDEN_AHEAD}{uuid.uuid4().hex}"
        stat = _stat(full)
        if stat is None:
            continue
        ahead[rel] = {"copy": copy, "stat": None}
        try:
            os.link(full, copy)
        except FileNotFoundError:
            continue
        except OSError:
            shutil.copy2(full, copy)
        _conformed_part(copy, declared, table, retypes=retypes)
        ahead[rel] = {"copy": copy, "stat": stat, "declared": declared,
                      "retypes": set(retypes), "found": _fingerprint(copy)}


def _fits_ahead(ahead, rel: str, full: str, declared, retypes, patches) -> bool:
    """Whether the copy :func:`_widen_beside` made of a part can take its place."""
    held = (ahead or {}).get(rel)
    return (held is not None and held["stat"] is not None and not patches
            and _stat(full) == held["stat"]
            and held["declared"].equals(declared)
            and held["retypes"] == set(retypes))


def _put_back(backup: str, full: str) -> None:
    """Put the hard-linked copy ``backup`` back at ``full``.

    ``rename`` does nothing when both names are links to one file (a part
    not yet rewritten), so the copy is then removed instead.
    """
    try:
        same = os.path.samefile(backup, full)
    except OSError:
        same = False
    if same:
        os.remove(backup)
    else:
        os.replace(backup, full)


def _restore_widened(project: str) -> List[str]:
    """Put back the registered parts a killed register had rewritten (item 1170).

    :func:`_widen_registered` keeps each old part as a hard link
    ``<part>.tmp-widen-<uid>`` until the catalog commits, then removes it.
    One found here belongs to a register that was killed: when the catalog
    still records the old file (its size, and its mtime or sha256), the
    commit never happened and the old part is put back; otherwise the
    commit did, and the copy is removed. Runs under the register lock.

    :returns: the parts put back, relative to the project.
    """
    tables = os.path.join(project, "tables")
    catalog = os.path.join(project, CATALOG)
    found = []
    for folder, _dirs, files in os.walk(tables):
        found += [os.path.join(folder, n) for n in files
                  if _WIDEN_BACKUP in n]
        for name in files:
            if _WIDEN_AHEAD in name:
                stat = _stat(os.path.join(folder, name))
                if stat and time.time() - stat["mtime_ns"] / 1e9 > 86400:
                    _remove(os.path.join(folder, name))
    if not found:
        return []
    recorded: Dict[str, tuple] = {}
    if os.path.isfile(catalog):
        conn = _connect(catalog, read_only=True)
        try:
            recorded = {r[0]: (r[1], r[2], r[3]) for r in conn.execute(
                "SELECT path, bytes, mtime_ns, sha256 FROM spacr_files"
            ).fetchall()}
        finally:
            conn.close()
    restored = []
    for backup in sorted(found):
        full = backup[:backup.index(_WIDEN_BACKUP)]
        rel = os.path.relpath(full, project).replace(os.sep, "/")
        row = recorded.get(rel)
        stat = os.stat(backup)
        old = (row is not None and int(row[0]) == stat.st_size
               and (int(row[1]) == stat.st_mtime_ns
                    or _sha256(backup) == row[2]))
        if old:
            _put_back(backup, full)
            restored.append(rel)
            _log.warning("store %s: put back %s, which a register that did "
                         "not commit had rewritten", project, rel)
        else:
            _remove(backup)
    return restored


def _widen_registered(conn, project: str, rel: str, declared, table: str,
                      widened: List[tuple], retypes=(), patches=None,
                      ahead=None, drops=()) -> None:
    """Rewrite one registered part to the table's declared schema (item 1132b).

    Only a lossless widening reaches a registered part (an int column of a
    measurement that a later part holds as float, an int8 that a later part
    needs as int16). The old file is kept beside it until the catalog
    commits; ``widened`` collects ``(path, backup)`` so a failed commit puts
    it back. Its catalog row gets the new fingerprint and schema digest.
    Item 1195: a column it holds keeps its stored type unless ``retypes``
    names it (:func:`_refuse_retype`). Item 1201: ``patches`` are values
    put in place in the same rewrite (:func:`_conformed_part`). Item 1258:
    a copy in ``ahead`` that still fits (:func:`_widen_beside`) is renamed
    into place instead of rewriting the part here.
    """
    import shutil

    full = os.path.join(project, rel)
    backup = f"{full}{_WIDEN_BACKUP}{uuid.uuid4().hex}"
    try:
        os.link(full, backup)
    except OSError:
        shutil.copy2(full, backup)
    widened.append((full, backup))
    if _fits_ahead(ahead, rel, full, declared, retypes, patches):
        made = ahead.pop(rel)
        os.replace(made["copy"], full)
        found = made["found"]
    else:
        _conformed_part(full, declared, table, retypes=retypes,
                        patches=patches, drops=drops)
        found = _fingerprint(full)
    conn.execute(
        "UPDATE spacr_files SET sha256 = ?, bytes = ?, mtime_ns = ?, "
        "content_digest = ?, schema_digest = ? WHERE path = ?",
        [found["sha256"], int(found["bytes"]), int(found["mtime_ns"]),
         found["sha256"], _schema_digest(declared), rel])


def _typed_nulls(schema, table: str, added=()):
    """``schema`` with its added columns never of the Parquet null type (item 1192).

    A column whose every part holds only nulls has the null type, which no
    later part of real values matches in a strict comparison. A column
    :func:`spacr.store_columns.declared_type` types for the table (a key
    table: its main table) takes its declared type, and every part is then cast
    to it. A null-typed column the registry does not type is refused when
    it is ``added`` (new to the table, or named in a writer's
    ``adds_columns``): the backfill would otherwise copy the null type into
    every other well. A table's own null-typed column (a crop index's
    ``png_path`` without PNGs) is kept; a later part of values promotes it
    (:func:`_promoted_type`).

    :param schema: a table's declared schema.
    :param table: the table name.
    :param added: the column names added to the table by this register.
    :returns: the schema with declared types in place of null types.
    :raises StoreError: for a null-typed added column the registry does
        not type.
    """
    pa = _require("pyarrow")
    if not any(pa.types.is_null(f.type) for f in schema):
        return schema
    from .store_columns import arrow_type, declared_type

    main = table[:-len(_KEYS)] if table.endswith(_KEYS) else table
    types = {f.name: declared_type(main, f.name) for f in schema
             if pa.types.is_null(f.type)}
    types = {name: kind for name, kind in types.items() if kind is not None}
    untyped = [f.name for f in schema if pa.types.is_null(f.type)
               and f.name not in types and f.name in set(added)]
    if untyped:
        raise StoreError(_message(
            "{table}: column(s) {names} hold only nulls and have no type "
            "(the Parquet null type), so a later write of values would not "
            "match. Write them in their type (a typed empty array), or "
            "declare them with their type for {main} in "
            "spacr/store_columns.py (ADDED_COLUMNS).",
            table=table, names=", ".join(untyped[:5]), main=main))
    return pa.schema([f.with_type(arrow_type(types[f.name]))
                      if pa.types.is_null(f.type) and f.name in types else f
                      for f in schema])


def _permitted_retypes(schema, declared, key_columns, retypes) -> List[str]:
    """The columns of a registered part whose type :func:`_reconcile` may change.

    Those :func:`_retype_allowed` permits; the guard :func:`_refuse_retype`
    refuses every other type change.
    """
    target = {f.name: f.type for f in declared}
    return [f.name for f in schema if f.name in target and _retype_allowed(
        f.type, target[f.name], f.name, key_columns, retypes)]


def _reconcile(conn, project: str, manifests: List[tuple],
               widened: Optional[List[tuple]] = None,
               overflowed: Optional[Dict[str, Dict[str, Any]]] = None,
               ahead: Optional[Dict[str, Dict[str, Any]]] = None,
               release: bool = False) -> Dict[str, Any]:
    """Make every Parquet part of a table have the table's one schema.

    Item 1132b: a column's table and type follow its NAME and the table's
    declared schema, never the dtype one part's data happened to give it.
    The declared schema starts from the first registered part of the table
    that this batch does not replace (or else the first new part) and each
    column is promoted to hold every part's type of it
    (:func:`_promoted_type`: measurements widen, identifiers stay integer).
    New parts are cast to it exactly (a value that does not fit refuses);
    registered parts that are narrower are widened losslessly
    (:func:`_widen_registered`). A key table keeps the table's first-seen
    key columns, so a column that is int in one part and float in another
    no longer moves between the key table and the float columns; a new
    part whose types changed gets its row-major copy written again. Each
    entry gets its ``schema_digest``; the declared schema of every table
    touched is returned.

    Item 1170, the additive schema evolution: the columns a new part brings
    and its manifest names in ``adds_columns`` join the declared schema
    (:func:`_evolved_schema`, the key table's too, :func:`_evolved_keys`),
    and every registered part of the table lacking them is given them as
    typed nulls (the writer-derived ``field`` and ``object_key`` as the
    writer derives them) by :func:`_widen_registered`, in this same
    transaction: a failed commit puts every old part back. A row-major copy
    is not rewritten; a float column it lacks reads as null. Item 1190: the
    columns the store's column registry lists for the table
    (:func:`spacr.store_columns.added_columns`) join as well, whichever
    writer wrote the part. A column a part brings that neither the
    manifest nor the registry names is still refused. Item 1192: no column
    keeps the Parquet null type (:func:`_typed_nulls`); an all-null
    registry column is stored, and backfilled, in its declared type.

    Item 1201: a stored numeric column whose values in a new part it
    cannot keep (:func:`_stored_overflow`) is widened for the whole table;
    ``overflowed``, when given, is filled with ``table -> column ->
    {"from", "to", "reason"}`` for the run record (:func:`_commit_manifests`).

    Item 1258: the registered parts are widened last. With ``release``, when
    those without a fitting copy in ``ahead`` hold more than
    :data:`_WIDEN_LOCKED_BYTES`, none is widened and :class:`_WidenAhead`
    names them; the new parts rewritten by then are recorded in their
    manifests, marked ``reconciled``, for the next round.
    """
    pq = _require("pyarrow.parquet")
    widened = [] if widened is None else widened
    overflowed = {} if overflowed is None else overflowed
    replaced = set()
    for _path, manifest in manifests:
        for name in (manifest["table"], _keys_name(manifest["table"]),
                     _rows_name(manifest["table"])):
            replaced.add((name, manifest["plate"], manifest["well"]))
    groups: Dict[str, List[tuple]] = {}
    for _path, manifest in manifests:
        for entry in manifest["files"]:
            if entry["kind"] == "parquet":
                groups.setdefault(entry.get("table", manifest["table"]),
                                  []).append((manifest, entry))
    order = ([n for n in groups if not n.endswith(_KEYS)]
             + [n for n in groups if n.endswith(_KEYS)])
    reference: Dict[str, Any] = {}
    added: Dict[str, List[str]] = {}
    changed: set = {id(m) for _path, m in manifests if m.get("reconciled")}
    paths = {id(m): path for path, m in manifests}
    todo: List[tuple] = []
    for name in order:
        entries = groups[name]
        held = [r[0] for r in conn.execute(
            "SELECT path, plate, well FROM spacr_files WHERE "
            "table_name = ? AND kind = 'parquet' ORDER BY plate, "
            "well, path", [name]).fetchall()
            if (name, r[1], r[2]) not in replaced]
        first_path = (os.path.join(project, held[0]) if held
                      else os.path.join(project, entries[0][1]["path"]))
        first = pq.read_schema(first_path).remove_metadata()
        key_columns = sorted({c for m, _e in entries
                              for c in (m.get("key_columns") or ())})
        if name.endswith(_KEYS):
            main = name[:-len(_KEYS)]
            names = [n for n in first.names if n not in _KEY_EXTRA]
            if held and added.get(main):
                first, names = _evolved_keys(first, names, added[main],
                                             reference[main], key_columns)
            for manifest, entry in entries:
                full = os.path.join(project, entry["path"])
                own = pq.read_schema(full).remove_metadata()
                mine = [n for n in own.names if n not in _KEY_EXTRA]
                main_entry = next((e for e in manifest["files"]
                                   if e["kind"] == "parquet"
                                   and e.get("table", manifest["table"])
                                   == main), None)
                if main_entry is None or main not in reference or (
                        mine == names and id(manifest) not in changed):
                    continue
                _announce(paths[id(manifest)], manifest)
                _rebuilt_keys(project, full,
                              os.path.join(project, main_entry["path"]),
                              names, reference[main], first)
                entry.update(_fingerprint(full))
        schemas = [pq.read_schema(os.path.join(project, e["path"]))
                   .remove_metadata() for _m, e in entries]
        if held and not name.endswith(_KEYS):
            from .store_columns import added_columns

            evolved = _evolved_schema(first, schemas, {
                c for m, _e in entries for c in (m.get("adds_columns") or ())}
                | set(added_columns(name, [n for schema in schemas
                                           for n in schema.names])))
            added[name] = [n for n in evolved.names if n not in first.names]
            first = evolved
        held_schemas = [pq.read_schema(os.path.join(project, rel))
                        .remove_metadata() for rel in held]
        retypes = {c for m, _e in entries
                   for c in (m.get("retypes_columns") or ())}
        overflow = _stored_overflow(project, name, entries, schemas,
                                    held_schemas)
        retypes |= set(overflow)
        declared = _declared_schema(first, schemas, key_columns,
                                    held=held_schemas, retypes=retypes)
        main = name[:-len(_KEYS)] if name.endswith(_KEYS) else name
        declared = _typed_nulls(declared, name, set(added.get(main, ())) | {
            c for m, _e in entries for c in (m.get("adds_columns") or ())})
        for column, found in overflow.items():
            if column in declared.names:
                overflowed.setdefault(name, {})[column] = {
                    "from": found["from"],
                    "to": _numpy_name(declared.field(column).type),
                    "reason": found["reason"]}
        for (manifest, entry), schema in zip(entries, schemas):
            if not _same_columns(schema, declared):
                full = os.path.join(project, entry["path"])
                _announce(paths[id(manifest)], manifest)
                _conformed_part(full, declared, name)
                entry.update(_fingerprint(full))
                changed.add(id(manifest))
            entry["schema_digest"] = _schema_digest(declared)
        todo += [(rel, declared, name, _permitted_retypes(
                     schema, declared, key_columns, retypes))
                 for rel, schema in zip(held, held_schemas)
                 if not _same_columns(schema, declared)]
        reference[name] = declared
    unmade = [part for part in todo if not _fits_ahead(
        ahead, part[0], os.path.join(project, part[0]), part[1], part[3],
        None)]
    if release and sum(os.path.getsize(os.path.join(project, part[0]))
                       for part in unmade) > _WIDEN_LOCKED_BYTES:
        for path, manifest in manifests:
            if id(manifest) in changed:
                manifest["reconciled"] = True
            manifest.pop("conforming", None)
            _write_manifest(path, manifest)
        raise _WidenAhead(unmade)
    for rel, declared, name, given in todo:
        _widen_registered(conn, project, rel, declared, name, widened,
                          retypes=given, ahead=ahead)
    for _path, manifest in manifests:
        if id(manifest) not in changed:
            continue
        main_entry = next((e for e in manifest["files"]
                           if e["kind"] == "parquet"
                           and e.get("table", manifest["table"])
                           == manifest["table"]), None)
        for index, entry in enumerate(manifest["files"]):
            if (main_entry is None or entry["kind"] != "zarr"
                    or entry.get("table") != _rows_name(manifest["table"])):
                continue
            _remove(os.path.join(project, entry["path"]))
            manifest["files"][index] = _write_row_copy(
                project, manifest["table"], pq.ParquetFile(
                    os.path.join(project, main_entry["path"])),
                main_entry["path"], manifest.get("key_columns") or (),
                uuid.uuid4().hex)
    return reference


def _stored_overflow(project: str, table: str, entries, schemas,
                     held_schemas) -> Dict[str, Dict[str, str]]:
    """The stored numeric columns of registered parts a new part's values do not fit (item 1201).

    The stored type of a registered column wins (item 1195), so a new part
    is cast to it. A float column a new part holds wider is widened instead
    when the new values are beyond the stored type's range, or rounding
    them to it would exceed 1 % of their standard deviation
    (:func:`_float_fits`, the compact-format rule); an integer column a new
    part holds wider is widened when a new value is outside the stored
    type's range. The column is widened in every registered part of the
    table (:func:`_reconcile`): a float or integer upcast is exact, the
    old values stay as they were, and the change is logged. Any table, any
    column, on demand.

    :param project: the store folder.
    :param table: the table being registered.
    :param entries: its new ``(manifest, entry)`` parts.
    :param schemas: their schemas.
    :param held_schemas: the schemas of its registered parts.
    :returns: column name -> ``{"from": stored dtype, "reason": why}``, for
        each column to widen.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    pq = _require("pyarrow.parquet")
    stored: Dict[str, Any] = {}
    for schema in held_schemas:
        for field in schema:
            kind = field.type
            if not (pa.types.is_floating(kind) or pa.types.is_integer(kind)):
                continue
            have = stored.get(field.name)
            if have is None:
                stored[field.name] = np.dtype(kind.to_pandas_dtype())
                continue
            mine = np.dtype(kind.to_pandas_dtype())
            if have.kind == mine.kind == "f":
                stored[field.name] = max(have, mine, key=lambda d: d.itemsize)
            elif have.kind in "iu" and mine.kind in "iu":
                stored[field.name] = np.promote_types(have, mine)
    found: Dict[str, Dict[str, str]] = {}
    for (_manifest, entry), schema in zip(entries, schemas):
        names = []
        for field in schema:
            have = stored.get(field.name)
            if have is None or field.name in found:
                continue
            if not (pa.types.is_floating(field.type)
                    or pa.types.is_integer(field.type)):
                continue
            mine = np.dtype(field.type.to_pandas_dtype())
            if have.kind == "f" and mine.kind == "f" and (
                    mine.itemsize > have.itemsize):
                names.append(field.name)
            elif (have.kind in "iu" and mine.kind in "iu"
                  and np.promote_types(have, mine) != have):
                names.append(field.name)
        if not names:
            continue
        part = pq.read_table(os.path.join(project, entry["path"]),
                             columns=names)
        for name in names:
            have = stored[name]
            column = part.column(name)
            if have.kind == "f":
                values = np.asarray(pc.cast(column, pa.float64()).to_numpy(
                    zero_copy_only=False), dtype="float64")
                evidence = _float_evidence(values)
                if evidence is None:
                    continue
                reason = _float_fits(have.name, -evidence["abs_max"],
                                     evidence["abs_max"], evidence)
            else:
                low, high = pc.min_max(column).values()
                low, high = low.as_py(), high.as_py()
                if low is None:
                    continue
                limits = np.iinfo(have)
                reason = (None if limits.min <= low and high <= limits.max
                          else "range")
            if reason is None:
                continue
            found[name] = {"from": have.name, "reason": reason}
            _log.warning(_message(
                "{table}: column {column} is stored as {stored}, and the new "
                "part {path} holds values it cannot keep ({reason}); every "
                "registered part of {table} stores it wider from now on "
                "(item 1201)", table=table, column=name, stored=have.name,
                path=entry["path"], reason=reason))
    return found


def _stage(manifests: List[tuple]) -> tuple:
    """The manifests that register and the paths of those they replace.

    Of several manifests for one well, the last wins; the earlier ones'
    files are superseded.
    """
    last: Dict[tuple, tuple] = {}
    dropped: List[str] = []
    for path, manifest in manifests:
        key = (manifest["table"], manifest["plate"], manifest["well"])
        if key in last:
            dropped.extend(e["path"] for e in last[key][1]["files"])
        last[key] = (path, manifest)
    keep = list(last.values())
    kept = {e["path"] for _p, m in keep for e in m["files"]}
    return keep, [p for p in dropped if p not in kept]


def register(project, *, run: Optional[Mapping[str, Any]] = None,
             accept_changes: bool = False,
             allow_nulled: Sequence[str] = ()) -> Dict[str, Any]:
    """Register this process's waiting manifests in one transaction.

    Each manifest's files are checked against their recorded size and
    mtime first. The well's earlier files of the same table are replaced in
    the registry, the views are rebuilt and, after the commit, the replaced
    files and the manifests are deleted.

    Only the parts this process or a worker of its pools wrote are taken in,
    and only they are rolled back (item 1258): a failed commit removes them
    and re-raises; one whose file is missing or changed is removed, the
    others are registered, and the error is raised. The waiting parts of
    another running process are left to it. The parts of a process that is
    gone are registered first, in a transaction of their own; those that
    cannot be, or whose well was registered again since, stay on disk
    and their manifest moves to ``_pending/aborted/`` with a warning, as does
    a manifest none of whose files exists (an aborted write, item 1163).

    :param project: the project folder.
    :param run: a ``spacr_runs`` row (``run_id``, ``settings``), or None.
        Its ``widened`` column records, as JSON, the stored numeric
        columns this register widened for their whole table because a new
        part's values do not fit them (item 1201).
    :param accept_changes: rehash files whose size or mtime changed after
        the manifest was written and register their new hash.
    :param allow_nulled: column names a new part may hold all-null where
        the part it replaces held values (item 1211); every other such
        column refuses the register (:class:`NulledColumnError`).
    :returns: ``{"registered", "superseded", "tables", "nulls_grew"}``;
        ``nulls_grew`` lists the columns a replacing part holds with more
        nulls than the part it replaces (a share, not all; reported, not
        refused, since a refilled well may change its rows).
    :raises NulledColumnError: item 1211: when a part replacing a well's
        registered part holds a column all-null that the replaced part
        held values in; nothing is registered and the new parts are
        rolled back.
    :raises StoreError: when a part of this process could not be registered.
    """
    return _register_parts(project, None, run=run,
                           accept_changes=accept_changes,
                           allow_nulled=allow_nulled)


def _register_parts(project, parts: Optional[Sequence[Mapping[str, Any]]], *,
                    run: Optional[Mapping[str, Any]] = None,
                    accept_changes: bool = False,
                    allow_nulled: Sequence[str] = ()) -> Dict[str, Any]:
    """:func:`register`, which then finds every one of ``parts`` in the catalog.

    :param parts: the manifests the caller wrote, or None to check none.
    :raises StoreError: when the catalog lacks one of them, or holds it with
        another number of rows; the others stay registered.
    """
    project = os.path.abspath(os.fspath(project))
    os.makedirs(project, exist_ok=True)
    ahead: Dict[str, Dict[str, Any]] = {}
    try:
        rounds = _WIDEN_ROUNDS
        while True:
            try:
                with _register_lock(project):
                    return _register_locked(
                        project, run, accept_changes, tuple(allow_nulled),
                        ahead, rounds > 0, parts)
            except _WidenAhead as needed:
                narrow, rounds = needed.parts, rounds - 1
            try:
                _widen_beside(project, narrow, ahead)
            except Exception as error:
                _log.warning("store %s: could not widen parts ahead of the "
                             "lock (%s); doing it under the lock", project,
                             error)
                rounds = 0
    finally:
        for made in ahead.values():
            _remove(made["copy"])


def _register_locked(project: str, run, accept_changes: bool,
                     allow_nulled: Sequence[str] = (),
                     ahead: Optional[Dict[str, Dict[str, Any]]] = None,
                     release: bool = False,
                     parts: Optional[Sequence[Mapping[str, Any]]] = None
                     ) -> Dict[str, Any]:
    """:func:`register` while the lock file is held.

    The parts of a writer that is gone are finished first
    (:func:`_register_left`), so a part this process wrote of the same well
    replaces them. Then this process's own parts are committed.
    """
    _restore_widened(project)
    mine, left, lost = _waiting_parts(project, accept_changes)
    adopted = _register_left(project, left) if left else 0
    try:
        report = _commit_waiting(project, run, mine, allow_nulled, ahead,
                                 release)
    except _WidenAhead:
        raise
    except BaseException:
        _rollback_pending(project, mine, "register failed")
        raise
    held = report.pop("held")
    report["registered"] += adopted
    if lost:
        raise StoreError(_message(
            "{project}: {count} part(s) just written could not be "
            "registered, and their rows are not in the store: {parts}",
            project=project, count=len(lost), parts="; ".join(lost[:5])))
    if parts is not None:
        _require_held(project, parts, held)
    return report


def _require_held(project: str, parts, held: Mapping[str, int]) -> None:
    """Refuse to go on when the catalog lacks one of ``parts``, or rows of it (item 1258).

    :param parts: manifests; of several for one well and table, the last.
    :param held: ``path -> rows`` of the catalog.
    """
    last = {_part_place(m): m for m in parts}
    wrong = []
    for (table, plate, well), manifest in sorted(last.items(),
                                                 key=lambda item: item[0]):
        entry = manifest["files"][0]
        found = held.get(entry["path"])
        if found is None or int(found) != int(entry["rows"]):
            wrong.append(f"{table} {plate}/{well}: {int(entry['rows'])} -> "
                         f"{0 if found is None else int(found)}")
    if wrong:
        raise StoreError(_message(
            "{project}: the store does not hold the rows just written "
            "(written -> registered): {parts}", project=project,
            parts="; ".join(wrong[:5])))


def _waiting_parts(project: str, accept_changes: bool) -> tuple:
    """``(mine, left, lost)`` of the waiting manifests, each file checked.

    ``mine`` and ``left`` are ``(path, manifest)`` lists in the order they
    were written (:func:`_part_owner`); the parts of another running writer
    are in neither. ``lost`` describes this process's own parts that cannot
    be registered and that no other part of the same well replaces.

    A manifest none of whose files is there, or each of whose names now
    holds another waiting write's file, is an aborted write, not a corrupt
    one (item 1163). A writer puts every part in place (``os.replace`` into
    its final name, then :func:`_seal`) BEFORE it writes the manifest
    (``WellWriter._finish`` writes it last, atomically through a ``.tmp``
    name the ``*.json`` glob does not match), so a manifest that can be
    read here never belongs to a writer whose parts are still to come.
    What leaves one behind is a failed write or clean-up that removed the
    files and not the manifest. It is moved to ``_pending/aborted/``, never
    deleted, and the register goes on. An own manifest only some of whose
    files are missing is rolled back (item 1133); another writer's is set
    aside and its files stay.
    """
    loaded = []
    for path in glob.glob(os.path.join(glob.escape(project), _PENDING,
                                       "*.json")):
        try:
            stamp = os.path.getmtime(path)
            with builtins.open(path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            recorded = [(e["path"], (e["bytes"], e["mtime_ns"]))
                        for e in manifest["files"]]
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError) as error:
            _set_aside(project, path, f"unreadable ({error})")
            continue
        loaded.append((stamp, path, manifest, recorded))
    loaded.sort(key=lambda entry: entry[:2])
    owners = _file_owners([entry[1:] for entry in loaded])
    mine, left, broken = [], [], []
    for stamp, path, manifest, _recorded in loaded:
        owner = _part_owner(manifest, stamp)
        if owner == "other":
            continue
        if owner == "left" and manifest.get("together"):
            _rollback_pending(project, [(path, manifest)],
                              "its writer is gone before the other tables were written")
            continue
        entries = manifest["files"]
        found = {e["path"]: _stat(os.path.join(project, e["path"]))
                 for e in entries}
        taken = {e["path"] for e in entries
                 if found[e["path"]] is not None
                 and _owned_elsewhere(owners, path, e, found[e["path"]])}
        if entries and all(found[e["path"]] is None or e["path"] in taken
                           for e in entries):
            _set_aside(project, path,
                       "it lists no file that exists (an aborted write)")
            continue
        bad = None
        if manifest.get("conforming"):
            bad = _after_a_kill(project, manifest)
            entries = []
        for entry in entries:
            stat = found[entry["path"]]
            if stat is None:
                bad = f"{entry['path']} is missing"
                break
            if entry["path"] in taken:
                bad = f"{entry['path']} now holds another write's file"
                break
            if (stat["bytes"], stat["mtime_ns"]) != (entry["bytes"],
                                                     entry["mtime_ns"]):
                if not accept_changes:
                    bad = f"{entry['path']} changed after it was recorded"
                    break
                entry.update(_fingerprint(os.path.join(project,
                                                       entry["path"])))
        if bad and owner == "left":
            _set_aside(project, path, bad)
        elif bad:
            _rollback_pending(project, [(path, manifest)], bad)
            broken.append((_part_place(manifest), bad))
        else:
            (mine if owner == "mine" else left).append((path, manifest))
    kept = {_part_place(m) for _p, m in mine}
    lost = [f"{' '.join(place)}: {bad}" for place, bad in broken
            if place not in kept]
    return mine, left, lost


def _announce(path: str, manifest) -> None:
    """Say in a waiting manifest that its own files are about to be rewritten (item 1258).

    A register brings a new part to the table's schema before it commits.
    Killed in between, it left a manifest whose sizes and hashes were those
    of the files before, and the part was refused as changed. With
    ``conforming`` set, :func:`_after_a_kill` reads the files again.
    """
    if not manifest.get("conforming"):
        manifest["conforming"] = True
        _write_manifest(path, manifest)


def _after_a_kill(project: str, manifest) -> Optional[str]:
    """Take the files of a ``conforming`` manifest as they are now; why not, else None.

    Each was replaced whole or not at all, so a table file that opens and
    has the recorded rows is the part, before or after its rewrite. The row
    copy is made again (``reconciled``), so it is not looked at.
    """
    for entry in manifest["files"]:
        full = os.path.join(project, entry["path"])
        if entry.get("table") == _rows_name(manifest["table"]):
            continue
        stat = _stat(full)
        if stat is None:
            return f"{entry['path']} is missing"
        if (stat["bytes"], stat["mtime_ns"]) == (entry["bytes"],
                                                 entry["mtime_ns"]):
            continue
        try:
            rows = _require("pyarrow.parquet").ParquetFile(
                full).metadata.num_rows if entry["kind"] == "parquet" else -1
        except Exception:
            rows = -1
        if rows != int(entry["rows"]):
            return f"{entry['path']} changed after it was recorded"
        entry.update(_fingerprint(full))
    manifest["reconciled"] = True
    return None


def _part_place(manifest: Mapping[str, Any]) -> tuple:
    """``(table, plate, well)`` of a manifest, as text."""
    return (str(manifest["table"]), str(manifest["plate"]),
            str(manifest["well"]))


def _register_left(project: str, left) -> int:
    """Finish the complete parts of writers that are gone; how many were registered (item 1258).

    They are committed without this process's own parts, so one that cannot
    be registered costs it nothing. A part whose well the catalog holds from
    a later write is not put over it. What is not registered stays on disk
    and its manifest goes to ``_pending/aborted/``.
    """
    catalog = os.path.join(project, CATALOG)
    newer: Dict[tuple, str] = {}
    if os.path.isfile(catalog):
        conn = _connect(catalog, read_only=True)
        try:
            newer = {(r[0], r[1], r[2]): str(r[3]) for r in conn.execute(
                "SELECT table_name, plate, well, max(written_at) FROM "
                "spacr_files GROUP BY ALL").fetchall()}
        except _require("duckdb").CatalogException:
            newer = {}
        finally:
            conn.close()
    ready = []
    for path, manifest in left:
        if newer.get(_part_place(manifest), "") > str(manifest["written_at"]):
            _set_aside(project, path, "its well was registered again since")
        else:
            ready.append((path, manifest))
    if not ready:
        return 0
    try:
        _commit_waiting(project, None, ready)
    except _StoreBusy:
        raise
    except Exception as error:
        if len(ready) == 1:
            _set_aside(project, ready[0][0], f"register failed ({error})")
            return 0
        return sum(_register_left(project, [one]) for one in ready)
    _log.warning("store %s: registered %d part(s) left by a writer that is "
                 "gone", project, len(ready))
    return len(ready)


def _commit_waiting(project: str, run, manifests,
                    allow_nulled: Sequence[str] = (), ahead=None,
                    release: bool = False) -> Dict[str, Any]:
    """Unseal the tables of ``manifests`` and commit them (:func:`_commit_manifests`)."""
    tables = sorted({e.get("table", m["table"]) for _p, m in manifests
                     for e in m["files"]} | {m["table"] for _p, m in manifests})
    if tables:
        from .store_seal import unseal_locked

        unseal_locked(project, tables)
    return _commit_manifests(project, run, manifests, tables, allow_nulled,
                             ahead, release)


def _file_owners(loaded) -> Dict[str, Dict[str, tuple]]:
    """``path -> {manifest: (bytes, mtime_ns)}`` over the waiting manifests."""
    owners: Dict[str, Dict[str, tuple]] = {}
    for path, _manifest, recorded in loaded:
        for name, stats in recorded:
            owners.setdefault(name, {})[path] = stats
    return owners


def _owned_elsewhere(owners, path: str, entry, found) -> bool:
    """Whether the file at ``entry`` is another waiting manifest's, not ``path``'s.

    A failed write's part name is free again once its file is removed, and
    the next write of the well takes it (item 1163). The disk's size and
    mtime then match the newer manifest's entry and not this one's.
    """
    disk = (found["bytes"], found["mtime_ns"])
    if disk == (entry["bytes"], entry["mtime_ns"]):
        return False
    return any(other != path and recorded == disk
               for other, recorded in owners.get(entry["path"], {}).items())


def _set_aside(project: str, path: str, why: str) -> str:
    """Move a waiting manifest to ``_pending/aborted/``; its files are not touched.

    Kept for forensics; a name already there gets a ``-1``, ``-2`` ...
    suffix. Runs under the register lock (item 1163).

    :param why: the reason, for the log.
    :returns: where the manifest went.
    """
    folder = os.path.join(project, _PENDING, "aborted")
    os.makedirs(folder, exist_ok=True)
    stem, suffix = os.path.splitext(os.path.basename(path))
    target = os.path.join(folder, stem + suffix)
    count = 0
    while os.path.exists(target):
        count += 1
        target = os.path.join(folder, f"{stem}-{count}{suffix}")
    os.replace(path, target)
    _log.warning("store %s: pending manifest %s not registered: %s; moved "
                 "to %s", project, os.path.basename(path), why,
                 os.path.relpath(target, project))
    return target


def _rollback_one(project: str, path: str, manifest, why: str) -> None:
    """:func:`_rollback_pending` of one writer's own manifest, under the lock.

    Used where a write fails (item 1163). A lock that cannot be had is
    logged instead of raised, so it does not hide the write's own error.
    """
    try:
        with _register_lock(project):
            _rollback_pending(project, [(path, manifest)], why)
    except StoreError as error:
        _log.warning("store %s: could not roll back %s (%s)", project,
                     os.path.basename(path), error)


def _claimed_paths(project: str, skip: Sequence[str]) -> set:
    """The paths listed by waiting manifests other than ``skip``.

    A rollback leaves them alone: a part name freed by an earlier failed
    write may hold a newer write's file (item 1163).
    """
    skipped = {os.path.abspath(p) for p in skip}
    claimed = set()
    for path in glob.glob(os.path.join(glob.escape(project), _PENDING,
                                       "*.json")):
        if os.path.abspath(path) in skipped:
            continue
        try:
            with builtins.open(path, encoding="utf-8") as handle:
                claimed.update(e["path"] for e in json.load(handle)["files"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return claimed


def _rollback_pending(project: str, manifests, why: str) -> None:
    """Drop manifests and the parts they list that are not registered.

    Leaves the store as it was before the manifests' parts were written;
    registered files and files another waiting manifest lists are never
    touched. Runs under the register lock.
    """
    try:
        held = _registered_paths(project)
    except Exception:
        held = None
    if held is not None:
        held = held | _claimed_paths(project, [p for p, _m in manifests])
    for path, manifest in manifests:
        removed = []
        if held is not None:
            for entry in (manifest or {}).get("files", []):
                if entry["path"] not in held:
                    _remove(os.path.join(project, entry["path"]))
                    removed.append(entry["path"])
        if held is not None or manifest is None:
            _remove(path)
        _log.warning("store %s: rolled back pending manifest %s (%s); "
                     "removed %s", project, os.path.basename(path), why,
                     removed)


@functools.lru_cache(maxsize=1)
def _code_sha() -> Optional[str]:
    """The commit of the spaCR checkout this process runs, for the ``spacr_runs`` stamp (item 1201).

    The whole hash, ``+dirty`` when the tree has edits, None outside a
    checkout (:func:`spacr.run_journal._git_hash`); read once per process.
    ``spacr store repair-inf`` measures again with the code of this commit.
    """
    from .run_journal import _git_hash

    return _git_hash(full=True)


def _commit_manifests(project: str, run, manifests, tables,
                      allow_nulled: Sequence[str] = (),
                      ahead: Optional[Dict[str, Dict[str, Any]]] = None,
                      release: bool = False) -> Dict[str, Any]:
    """The catalog transaction of :func:`register`."""
    pa = _require("pyarrow")
    conn = _connect(os.path.join(project, CATALOG))
    superseded: List[str] = []
    grew: List[Dict[str, Any]] = []
    widened: List[tuple] = []
    try:
        conn.execute("BEGIN TRANSACTION")
        for ddl in _REGISTRY_DDL:
            conn.execute(ddl)
        if not conn.execute("SELECT COUNT(*) FROM spacr_schema").fetchone()[0]:
            conn.execute("INSERT INTO spacr_schema VALUES (?)",
                         [SCHEMA_VERSION])
        if run:
            from . import __version__ as version

            conn.execute(
                "INSERT OR REPLACE INTO spacr_runs (run_id, started_at, "
                "spacr_version, settings, code_sha) VALUES (?, ?, ?, ?, ?)",
                [str(run.get("run_id")), str(run.get("started_at") or _now()),
                 str(version), json.dumps(run.get("settings") or {},
                                          default=str, sort_keys=True),
                 run.get("code_sha") or _code_sha()])
        overflowed: Dict[str, Dict[str, Any]] = {}
        reference = _reconcile(conn, project, manifests, widened, overflowed,
                               ahead, release)
        if run and overflowed:
            conn.execute("UPDATE spacr_runs SET widened = ? WHERE run_id = ?",
                         [json.dumps(overflowed, sort_keys=True),
                          str(run.get("run_id"))])
        keep, dropped = _stage(manifests)
        superseded.extend(dropped)
        rows = []
        wells = []
        for _path, manifest in keep:
            conn.execute(
                "INSERT OR IGNORE INTO spacr_tables VALUES (?, ?, ?, ?)",
                [manifest["table"], json.dumps(manifest["sort_by"]),
                 json.dumps(manifest["key_columns"]), _now()])
            for name in sorted({manifest["table"],
                                _keys_name(manifest["table"]),
                                _rows_name(manifest["table"])}):
                wells.append((name, manifest["plate"], manifest["well"]))
            for entry in manifest["files"]:
                rows.append({
                    "path": entry["path"],
                    "table_name": entry.get("table", manifest["table"]),
                    "kind": entry["kind"], "plate": manifest["plate"],
                    "well": manifest["well"], "rows": int(entry["rows"]),
                    "schema_version": int(manifest["schema_version"]),
                    "sha256": entry["sha256"], "bytes": int(entry["bytes"]),
                    "mtime_ns": int(entry["mtime_ns"]),
                    "written_at": manifest["written_at"],
                    "run_id": manifest.get("run_id"),
                    "schema_digest": entry.get("schema_digest"),
                    "key_digest": entry.get("key_digest"),
                    "content_digest": entry["sha256"],
                    "dtype_map_version": manifest.get("dtype_map_version"),
                    "promoted": (json.dumps(manifest["promoted"])
                                 if manifest.get("promoted")
                                 and entry["kind"] == "parquet"
                                 and entry.get("table", manifest["table"])
                                 == manifest["table"] else None)})
        if rows:
            types = {"VARCHAR": pa.string(), "BIGINT": pa.int64(),
                     "INTEGER": pa.int32()}
            conn.register("spacr_stage_files", pa.table(
                {name: pa.array([r[name] for r in rows], types[kind])
                 for name, kind in _FILE_COLUMNS}))
            conn.register("spacr_stage_wells", pa.table({
                "table_name": pa.array([w[0] for w in wells], pa.string()),
                "plate": pa.array([w[1] for w in wells], pa.string()),
                "well": pa.array([w[2] for w in wells], pa.string())}))
            replaced = conn.execute(
                "SELECT f.path, f.table_name, f.plate, f.well, f.kind FROM "
                "spacr_files f JOIN spacr_stage_wells s "
                "USING (table_name, plate, well) WHERE f.path NOT IN "
                "(SELECT path FROM spacr_stage_files)").fetchall()
            superseded.extend(r[0] for r in replaced)
            grew = _refuse_nulled(project, replaced, rows, allow_nulled)
            conn.execute(
                "DELETE FROM spacr_files WHERE EXISTS (SELECT 1 FROM "
                "spacr_stage_wells s WHERE s.table_name = "
                "spacr_files.table_name AND s.plate = spacr_files.plate "
                "AND s.well = spacr_files.well)")
            names = ", ".join(_ident(n) for n, _k in _FILE_COLUMNS)
            conn.execute(f"INSERT OR REPLACE INTO spacr_files ({names}) "
                         f"SELECT {names} FROM spacr_stage_files")
            conn.unregister("spacr_stage_files")
            conn.unregister("spacr_stage_wells")
        for name, schema in reference.items():
            if name.endswith(_KEYS) or name.endswith(_ROWS):
                continue
            version = next((m.get("dtype_map_version") for _p, m in keep
                            if m["table"] == name), None)
            conn.execute("DELETE FROM spacr_columns WHERE table_name = ?",
                         [name])
            conn.executemany(
                "INSERT INTO spacr_columns VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                _columns_rows(name, schema, version))
        _sync_pending_conform(conn, project, {}, ())
        _rebuild_views(conn, project, tables)
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        for full, backup in reversed(widened):
            _put_back(backup, full)
        raise
    finally:
        conn.close()
    for _full, backup in widened:
        _remove(backup)
    _write_version(project)
    still = _registered_rows(project)
    for rel in superseded:
        if rel not in still:
            _remove(os.path.join(project, rel))
    for path, _manifest in manifests:
        _remove(path)
    return {"registered": len(manifests), "superseded": len(superseded),
            "tables": tables, "nulls_grew": grew, "held": still}


#: Columns every writer may leave all-null where an earlier part held
#: values: none is a measurement or a call (item 1211). ``timeID`` is null
#: in every OPS row by design (no time axis). The ``rescue_*`` provenance of
#: the OPS ownership (item 1139h) is null on every cell that was not rescued,
#: so a well whose rerun rescues no cell holds it all-null (item 1229: with
#: the cpg_cropped fields at their true positions, CP186F W4 went from 14,387
#: rescued cells to none). ``profile_excluded_reason`` of the OPS guide and
#: gene tables names only guides whose every cell is a biased rescue (item
#: 1181), so it goes all-null with the rescues.
NULLABLE_COLUMNS = ("timeID", "rescue_source_field", "rescue_source_label",
                    "rescue_clipped_fraction", "profile_excluded_reason")


class NulledColumnError(StoreError):
    """A write would replace a column's values with nulls (item 1211).

    Plate A wells A1 and A2: a whole-well rebuild by code older than item
    1136 wrote ``mitotic`` all-null, and the register put it in place of
    the backfilled calls (75,321 and 96,665 mitotic cells) without a word.
    """


def column_values(path: str) -> Dict[str, tuple]:
    """``column -> (rows, non-null values)`` of one Parquet part, from its footer where it can (item 1211).

    The row-group statistics give the null count without reading the
    column; a column chunk without them is read, that column only.

    :param path: the Parquet part to count, a file path.
    :return: ``column -> (rows, non-null values)`` for every column of the part.
    """
    pq = _require("pyarrow.parquet")
    meta = pq.ParquetFile(path).metadata
    schema = meta.schema.to_arrow_schema()
    out: Dict[str, tuple] = {}
    unread: List[str] = []
    for index, name in enumerate(schema.names):
        nulls = 0
        for group in range(meta.num_row_groups):
            chunk = meta.row_group(group).column(index)
            stats = chunk.statistics
            if stats is None or not stats.has_null_count:
                unread.append(name)
                break
            nulls += int(stats.null_count)
        else:
            out[name] = (meta.num_rows, meta.num_rows - nulls)
    if unread:
        data = pq.read_table(path, columns=unread)
        for name in unread:
            column = data.column(name)
            out[name] = (len(column), len(column) - column.null_count)
    return out


def _well_values(project: str, paths) -> Dict[str, tuple]:
    """``column -> (rows, non-null values)`` summed over ``paths`` of one table and well."""
    total: Dict[str, List[int]] = {}
    for rel in paths:
        for name, (rows, values) in column_values(
                os.path.join(project, rel)).items():
            held = total.setdefault(name, [0, 0])
            held[0] += rows
            held[1] += values
    return {n: tuple(v) for n, v in total.items()}


def _refuse_nulled(project: str, replaced, staged, allow_nulled=()
                   ) -> List[Dict[str, Any]]:
    """Refuse new parts that null a column the parts they replace held values in (item 1211).

    :param replaced: ``(path, table, plate, well, kind)`` of the registered
        files the register replaces.
    :param staged: the new ``spacr_files`` rows (dicts).
    :param allow_nulled: column names exempt from the refusal.
    :returns: the columns whose share of nulls grew without becoming
        all-null, ``{"table", "plate", "well", "column", "before",
        "after"}`` with ``(rows, non-null)`` counts; reported, not refused.
        A column the new parts do not write at all is the writer's schema
        change (a rerun with other features); it is reported with
        ``"after": None``, not refused.
    :raises NulledColumnError: naming the table, well, parts, column and
        counts of each column that held values and is now all-null.
    """
    exempt = set(NULLABLE_COLUMNS) | set(allow_nulled)
    old: Dict[tuple, List[str]] = {}
    for path, table, plate, well, kind in replaced:
        if kind == "parquet" and os.path.isfile(os.path.join(project, path)):
            old.setdefault((table, plate, well), []).append(path)
    if not old:
        return []
    new: Dict[tuple, List[str]] = {}
    for row in staged:
        if row["kind"] == "parquet":
            new.setdefault((row["table_name"], row["plate"], row["well"]),
                           []).append(row["path"])
    lost, grew = [], []
    for key, paths in sorted(old.items()):
        if key not in new:
            continue
        before = _well_values(project, paths)
        after = _well_values(project, new[key])
        for name, (rows, values) in before.items():
            if not values or name in exempt:
                continue
            if name not in after:
                grew.append({"table": key[0], "plate": key[1],
                             "well": key[2], "column": name,
                             "before": [rows, values], "after": None})
                continue
            now_rows, now_values = after[name]
            if now_rows and not now_values:
                lost.append((key, paths, new[key], name, (rows, values),
                             (now_rows, now_values)))
            elif now_rows and (now_rows - now_values) * rows > (
                    rows - values) * now_rows:
                grew.append({"table": key[0], "plate": key[1],
                             "well": key[2], "column": name,
                             "before": [rows, values],
                             "after": [now_rows, now_values]})
    for item in grew:
        if item["after"] is None:
            _log.warning("store %s: %s %s/%s column %s held values and is "
                         "not in the new parts", project, item["table"],
                         item["plate"], item["well"], item["column"])
            continue
        _log.warning("store %s: %s %s/%s column %s: null share grew from "
                     "%d of %d rows to %d of %d", project, item["table"],
                     item["plate"], item["well"], item["column"],
                     item["before"][0] - item["before"][1],
                     item["before"][0],
                     item["after"][0] - item["after"][1], item["after"][0])
    if lost:
        text = "; ".join(
            f"{t} {p}/{w} column {name}: {values} of {rows} rows held values "
            f"in {', '.join(was)}, 0 of {now[0]} "
            f"in {', '.join(made)}"
            for (t, p, w), was, made, name, (rows, values), now in lost[:8])
        raise NulledColumnError(_message(
            "the new parts would replace values with nulls ({lost}); "
            "nothing was registered. A writer older than the column's "
            "producer (for example code before item 1136 for mitotic), or "
            "a failed call, wrote it empty. Write the well with current "
            "code, or name the column in register(allow_nulled=...) when "
            "emptying it is intended (item 1211).", lost=text))
    return grew


def _column_parts(project, tables: Sequence[str], wells: Sequence[str],
                  plate: Optional[str]) -> tuple:
    """The registered parts whose columns are rewritten in place, and what their rewrite needs.

    :param project: the store project folder; a sealed one is unsealed.
    :param tables: the tables.
    :param wells: only the parts of these wells; every well when empty.
    :param plate: only the parts of this plate; every plate when None.
    :returns: ``(project, parts, others, layout)``: the ``spacr_files`` rows
        of the parts, ``(table, plate, well) -> path`` of their key and row
        copies, and ``table -> (sort_by, key_columns)``.
    :raises StoreError: when the folder holds no catalog.
    """
    project = os.path.abspath(os.fspath(project))
    catalog = os.path.join(project, CATALOG)
    if not os.path.isfile(catalog):
        raise StoreError(f"{project} holds no {CATALOG}")
    _unsealed(project)
    conn = _connect(catalog, read_only=True)
    try:
        names = [str(t) for t in tables]
        marks = ", ".join("?" for _ in names) or "NULL"
        files = conn.execute(
            "SELECT path, table_name, plate, well, run_id, kind, promoted, "
            "dtype_map_version FROM spacr_files WHERE table_name IN "
            f"({marks}) OR table_name IN ({marks}) OR table_name IN ({marks}) "
            "ORDER BY table_name, plate, well, path",
            names + [_keys_name(t) for t in names]
            + [_rows_name(t) for t in names]).fetchall()
        layout = {row[0]: (json.loads(row[1] or "[]"), json.loads(row[2] or "[]"))
                  for row in conn.execute(
                      "SELECT name, sort_by, key_columns FROM spacr_tables"
                  ).fetchall()}
    finally:
        conn.close()
    parts = [f for f in files if f[1] in names and f[5] == "parquet"
             and (not wells or str(f[3]) in {str(w) for w in wells})
             and (plate is None or str(f[2]) == str(plate))]
    others = {(f[1], f[2], f[3]): f[0] for f in files if f[1] not in names}
    return project, parts, others, layout


def _rewrite_part(project: str, part, columns: Mapping[str, Any], old, others,
                  layout, written: List[tuple], run_id: Optional[str] = None) -> None:
    """Write one registered part again with ``columns`` replaced; everything else is checked equal.

    The new part and its key table are pending until :func:`register`. A
    failure before the part is finished removes it.

    :param project: the store project folder.
    :param part: its row from :func:`_column_parts`.
    :param columns: column -> the new Arrow array, of the stored type.
    :param old: the part as an Arrow table.
    :param others: from :func:`_column_parts`.
    :param layout: from :func:`_column_parts`.
    :param written: gets ``(manifest path, manifest)`` of the pending part.
    :param run_id: the run the new part names; None keeps the run of the old one.
    :raises StoreError: when anything but ``columns`` would change.
    """
    pa = _require("pyarrow")
    _path, table, plate, well, held_run, _kind, promoted, version = part
    run_id = held_run if run_id is None else run_id
    new = old
    for column, values in columns.items():
        new = new.set_column(old.schema.get_field_index(column),
                             old.schema.field(column), values)
    derived = _derived_after_partition(old.column_names)
    if derived:
        new = new.drop_columns(derived)
    schema = pa.schema([f for f in old.schema
                        if f.name not in _PARTITION
                        and f.name not in derived])
    sort_by, key_columns = layout.get(table, ([], []))
    part_writer = WellWriter(
        project, table, plate=plate, well=well, schema=schema,
        key_columns=key_columns, sort_by=sort_by, run_id=run_id,
        row_copy=(_rows_name(table), plate, well) in others,
        derives_columns=derived)
    try:
        part_writer.promoted = json.loads(promoted) if promoted else []
        part_writer.dtype_map_version = version
        part_writer.append(new)
        manifest = part_writer.finish()
    except BaseException:
        part_writer.abort()
        raise
    written.append((os.path.join(project, _PENDING,
                                 f"{part_writer.uid}.json"), manifest))
    _check_filled(project, columns, old, manifest,
                  others.get((_keys_name(table), plate, well)))


def replace_key_columns(project, columns: Sequence[str], values_of, *,
                        tables: Sequence[str], plate: str,
                        wells: Sequence[str],
                        run: Optional[Mapping[str, Any]] = None,
                        also: Sequence[Mapping[str, Any]] = (),
                        ready=None) -> Dict[str, Any]:
    """Replace key columns of the registered parts of some wells; nothing else changes (item 1272).

    Each part is written again as :func:`fill_key_column` writes it: rows,
    order, types and every other column are checked against the old part and
    its key table, and all new parts are registered in one transaction. A
    failure leaves the store as it was. A part whose values are already the
    new ones is left alone.

    :param project: the store project folder.
    :param columns: the key columns to replace.
    :param values_of: ``(part, keys) -> {column: values}``, ``part`` and
        ``keys`` as for :func:`fill_key_column`; None is null.
    :param tables: the tables.
    :param plate: the plate.
    :param wells: the wells.
    :param run: a ``spacr_runs`` row (``run_id``, ``settings``) the new parts
        name; None keeps the run of each old part (item 1276).
    :param also: waiting manifests this process wrote that are registered in
        the same transaction, and rolled back with it (item 1276).
    :param ready: called without arguments when every new part is written
        and checked, directly before the register (item 1276).
    :returns: ``{"parts": [...], "registered"}``; each part has ``table``,
        ``plate``, ``well``, ``rows_before``, ``rows_after`` and ``changed``
        (column -> rows whose value changed).
    :raises StoreError: without wells, for a part with crops or without one
        of the columns, or a part that would change beyond ``columns``.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    if not wells or not plate:
        raise StoreError(_message("key columns are replaced for named wells of one plate"))
    project, parts, others, layout = _column_parts(project, tables, wells, plate)
    report: Dict[str, Any] = {"parts": [], "registered": None}
    written: List[tuple] = [(os.path.join(project, _PENDING, f"{m['uuid']}.json"), m)
                            for m in also]
    try:
        for part in parts:
            path, table, held_plate, well, run_id = part[:5]
            old = pq.read_table(os.path.join(project, path))
            where = f"{table} {held_plate}/{well}"
            missing = [c for c in columns if c not in old.column_names]
            if missing:
                raise StoreError(_message("{part}: the part holds no column {names}",
                                          part=where, names=", ".join(missing)))
            if any(c in old.column_names for c in _POINTER):
                raise StoreError(_message("{part}: the part holds crops; its key "
                                          "columns are not rewritten", part=where))
            narrow = [f.name for f in old.schema if not pa.types.is_floating(f.type)]
            values = values_of({"table": table, "plate": held_plate, "well": well,
                                "run_id": run_id, "path": path},
                               old.select(narrow).to_pandas())
            new, changed = {}, {}
            for column in columns:
                before = old.column(column).to_pylist()
                after = list(values[column])
                if len(after) != old.num_rows:
                    raise StoreError(_message("{part}: {n} values for {rows} rows", part=where,
                                              n=len(after), rows=old.num_rows))
                changed[column] = sum(a != b for a, b in zip(before, after))
                new[column] = pa.array(after, type=old.schema.field(column).type)
            if any(changed.values()):
                _rewrite_part(project, part, new, old, others, layout, written,
                              None if run is None else str(run["run_id"]))
            report["parts"].append({
                "table": table, "plate": held_plate, "well": well,
                "rows_before": int(old.num_rows),
                "rows_after": int(written[-1][1]["files"][0]["rows"] if any(changed.values())
                                  else old.num_rows),
                "changed": changed})
        if ready is not None:
            ready()
        if written:
            report["registered"] = _register_parts(
                project, [manifest for _path, manifest in written], run=run)
    except BaseException:
        if written and report["registered"] is None:
            with _register_lock(project):
                _rollback_pending(project, written, "replacing key columns failed")
        raise
    return report


def fill_key_column(project, column: str, values_of, *,
                    tables: Sequence[str], dry_run: bool = False,
                    wells: Sequence[str] = (),
                    plate: Optional[str] = None) -> Dict[str, Any]:
    """Fill the null rows of one key column of registered parts; nothing else changes (item 1136).

    For each registered part of ``tables`` holding ``column``,
    ``values_of(part, keys)`` gives the column's value for every row; the
    rows where the column is null take it, every other row keeps its
    value. A part with nothing to fill is left alone. A changed part is
    written again by :class:`WellWriter` with the part's own stored schema,
    key columns, order, run and row copy, so its key table is rebuilt from
    it, and both are checked against the old ones column by column: every
    column but ``column`` (and the key table's ``_part`` locator) must be
    equal in type and value, or nothing is registered. The new parts are
    then registered in one :func:`register` transaction, which replaces the
    old ones. On any failure the new, unregistered parts are rolled back,
    so the store is left as it was. The columns the writer derives after the
    partition columns (item 1148: ``field`` from ``fieldID``, and
    ``object_key``) are dropped and derived again, so the rewritten part
    keeps the old part's column order and the derived values are checked
    against the old ones. The writer derives only those the old part
    holds (``derives_columns``): a part written before item 1148, without
    ``field`` or ``object_key`` after its partition columns, keeps exactly
    its own column set and order.

    :param project: the store project folder.
    :param column: the key column to fill.
    :param values_of: ``(part, keys) -> values``: ``part`` is a dict with
        ``table``, ``plate``, ``well``, ``run_id`` and ``path``; ``keys`` a
        DataFrame of the part's non-float columns in row order; ``values``
        an array over those rows, NaN where unknown.
    :param tables: the tables to fill.
    :param dry_run: count only; write nothing.
    :param wells: only the parts of these wells (item 1211); every well
        when empty. A part of another well is neither read nor rewritten.
    :param plate: only the parts of this plate; every plate when None.
    :returns: ``{"parts": [...], "filled", "still_null", "disagree",
        "registered"}``; each part entry has ``table``, ``plate``,
        ``well``, ``rows``, ``null_before``, ``filled``, ``null_after``
        ``true_after`` (rows equal to 1 after the fill) and
        ``fraction_after`` (``true_after`` over the non-null rows after the
        fill, None when there are none; worked out from the values already
        computed, so nothing more is held in memory), and ``disagree``
        (non-null rows whose stored value differs from
        ``values_of``'s; they are kept).
    :raises StoreError: for a part with crops, or a part that would change
        beyond ``column``.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    pq = _require("pyarrow.parquet")
    project, parts, others, layout = _column_parts(project, tables, wells, plate)
    report: Dict[str, Any] = {"parts": [], "filled": 0, "still_null": 0,
                              "disagree": 0, "registered": None}
    written: List[tuple] = []
    try:
        for part in parts:
            path, table, plate, well, run_id = part[:5]
            full = os.path.join(project, path)
            old = pq.read_table(full)
            if column not in old.column_names:
                continue
            if any(c in old.column_names for c in _POINTER):
                raise StoreError(f"{table} {plate}/{well}: the part holds "
                                 f"crops; filling {column} would rewrite them")
            field = old.schema.field(column)
            narrow = [f.name for f in old.schema
                      if not pa.types.is_floating(f.type)]
            values = np.asarray(values_of(
                {"table": table, "plate": plate, "well": well,
                 "run_id": run_id, "path": path},
                old.select(narrow).to_pandas()), dtype=float)
            if len(values) != old.num_rows:
                raise StoreError(f"{table} {plate}/{well}: {len(values)} "
                                 f"values for {old.num_rows} rows")
            stored = old.column(column).to_pandas().to_numpy(dtype=float,
                                                             na_value=np.nan)
            missing = np.isnan(stored)
            known = ~np.isnan(values)
            fill = missing & known
            merged = np.where(fill, values, stored)
            called = ~np.isnan(merged)
            true_after = int((merged[called] == 1).sum())
            entry = {"table": table, "plate": plate, "well": well,
                     "rows": int(old.num_rows),
                     "true_after": true_after,
                     "fraction_after": (true_after / int(called.sum())
                                        if called.any() else None),
                     "null_before": int(missing.sum()),
                     "filled": int(fill.sum()),
                     "null_after": int(np.isnan(merged).sum()),
                     "disagree": int((~missing & known
                                      & (stored != values)).sum())}
            report["parts"].append(entry)
            report["filled"] += entry["filled"]
            report["still_null"] += entry["null_after"]
            report["disagree"] += entry["disagree"]
            if dry_run or not entry["filled"]:
                continue
            gaps = np.isnan(merged)
            if pa.types.is_integer(field.type):
                filled = np.where(gaps, 0, merged).astype(
                    field.type.to_pandas_dtype())
            else:
                filled = merged
            new_column = pa.array(filled, type=field.type, mask=gaps)
            _rewrite_part(project, part, {column: new_column}, old, others,
                          layout, written)
        if not dry_run and written:
            report["registered"] = register(project)
    except BaseException:
        if written and report["registered"] is None:
            with _register_lock(project):
                _rollback_pending(project, written, f"filling {column} failed")
        raise
    return report


def _with_columns(schema, fields):
    """An Arrow schema of a part with ``fields`` added where the writer would put them: before ``plate`` and ``well``."""
    pa = _require("pyarrow")
    names = list(schema.names)
    place = (min(names.index(p) for p in _PARTITION) if set(_PARTITION) <= set(names)
             else len(names))
    held = list(schema)
    return pa.schema([*held[:place], *fields, *held[place:]])


def _derived_after_partition(names: Sequence[str]) -> List[str]:
    """The columns of a part after its ``plate`` and ``well`` (item 1148).

    :class:`WellWriter` appends ``plate`` and ``well`` to every batch and
    after them the columns it derives when a batch lacks them (``field``
    from ``fieldID``, ``object_key``); a part rewritten through the writer
    keeps its column order only when those are derived again.

    :raises StoreError: when a column after them is not one the writer
        derives, so a rewrite could not keep the part's order.
    """
    names = list(names)
    if not set(_PARTITION) <= set(names):
        return []
    tail = names[max(names.index(p) for p in _PARTITION) + 1:]
    unknown = [n for n in tail if n not in _WRITER_DERIVED]
    if unknown:
        raise StoreError(f"columns {unknown} follow the partition columns "
                         f"and are not derived by the writer")
    return tail


#: The columns :class:`WellWriter` derives after the partition columns when
#: a batch lacks them (item 1148).
_WRITER_DERIVED = ("field", "object_key")


def _check_filled(project: str, columns, old, manifest,
                  old_keys: Optional[str]) -> None:
    """Raise unless a rewritten part and its key table equal the old ones beyond ``columns``."""
    pq = _require("pyarrow.parquet")
    entries = manifest["files"]
    new = pq.read_table(os.path.join(project, entries[0]["path"]))
    _same_beyond(old, new, set(columns), f"{manifest['table']} part")
    if old_keys is not None:
        keys = next((e for e in entries
                     if e.get("table") == _keys_name(manifest["table"])), None)
        if keys is None:
            raise StoreError(f"{manifest['table']}: no key table was written")
        _same_beyond(pq.read_table(os.path.join(project, old_keys)),
                     pq.read_table(os.path.join(project, keys["path"])),
                     {*columns, "_part"}, f"{manifest['table']} key table")


def _same_beyond(old, new, skip, what: str) -> None:
    """Raise :class:`StoreError` unless ``old`` and ``new`` agree on every column not in ``skip``."""
    if old.column_names != new.column_names or old.num_rows != new.num_rows:
        raise StoreError(f"{what}: the columns or rows changed")
    for name in old.column_names:
        if name in skip:
            continue
        before, after = old.column(name), new.column(name)
        if before.type != after.type or not before.equals(after):
            raise StoreError(f"{what}: column {name} would change")


def _registered_paths(project: str) -> set:
    """Every path the catalog registers."""
    return set(_registered_rows(project))


def _registered_rows(project: str) -> Dict[str, int]:
    """``path -> rows`` of every file the catalog registers.

    A catalog without the table (its first register was rolled back)
    registers none.
    """
    catalog = os.path.join(project, CATALOG)
    if not os.path.isfile(catalog):
        return {}
    conn = _connect(catalog, read_only=True)
    try:
        return dict(conn.execute(
            "SELECT path, rows FROM spacr_files").fetchall())
    except _require("duckdb").CatalogException:
        return {}
    finally:
        conn.close()


def _remove(path: str) -> None:
    """Delete a file or folder; a missing one is fine."""
    import shutil

    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        os.remove(path)


def cleanup(project, *, older_than: float = 3600.0) -> List[str]:
    """Remove temporary files older than ``older_than`` seconds.

    These are what a writer killed mid-write leaves behind. Registered files
    and waiting manifests are never touched, nor the copies of registered
    parts a killed register leaves (``.tmp-widen-``), which the next
    :func:`register` puts back or removes (:func:`_restore_widened`).

    :param project: the project folder.
    :param older_than: the age in seconds below which a file is kept,
        since a writer may still be busy with it.
    :returns: the paths removed, relative to the project.
    """
    project = os.path.abspath(os.fspath(project))
    cutoff = time.time() - float(older_than)
    removed = []
    for folder, dirs, files in os.walk(project):
        for name in list(dirs) + files:
            if ".tmp-" not in name and not name.endswith(".json.tmp"):
                continue
            if _WIDEN_BACKUP in name:
                continue
            path = os.path.join(folder, name)
            if os.path.getmtime(path) <= cutoff:
                _remove(path)
                removed.append(os.path.relpath(path, project))
                if name in dirs:
                    dirs.remove(name)
    return removed


def _arrow_of(conn, sql: str, params=None):
    """The result of ``sql`` as an Arrow table, on DuckDB 1 or 2."""
    relation = conn.sql(sql, params=list(params)) if params else conn.sql(sql)
    for name in ("to_arrow_table", "fetch_arrow_table", "arrow"):
        method = getattr(relation, name, None)
        if method is not None:
            return method()
    raise StoreError("this DuckDB has no Arrow output")


def _arrow_bounded(conn, sql: str, params=None):
    """The result of ``sql`` read in bounded batches, as one Arrow table.

    The scan streams :data:`_QUERY_BATCH` rows at a time, so DuckDB never
    holds the whole result beside the copy kept here; the copy itself is
    capped at :data:`_QUERY_BYTES`.

    :raises StoreError: when the result outgrows the cap (use
        :meth:`Store.batches`).
    """
    pa = _require("pyarrow")
    reader = _reader_of(conn, sql, params, _QUERY_BATCH)
    kept, held = [], 0
    for batch in reader:
        kept.append(batch)
        held += batch.nbytes
        if held > _QUERY_BYTES:
            raise StoreError(_message(
                "the query result is larger than {gigabytes} GB; read it "
                "with Store.batches() or narrow it with features= or where=",
                gigabytes=_QUERY_BYTES // 2 ** 30))
    if not kept:
        return reader.schema.empty_table()
    return pa.Table.from_batches(kept)


def _reader_of(conn, sql: str, params, rows: int):
    """The result of ``sql`` as an Arrow record batch reader."""
    relation = conn.sql(sql, params=list(params)) if params else conn.sql(sql)
    for name in ("to_arrow_reader", "fetch_arrow_reader", "record_batch"):
        method = getattr(relation, name, None)
        if method is not None:
            return method(rows)
    raise StoreError("this DuckDB has no Arrow batch reader")


#: Longest wait, in seconds, of a read for a refresh of its store and of a refresh for reads.
_GATE_WAIT = 30.0

#: Times a read reads the catalog again when a part it named is gone (item 1101).
_READ_RETRIES = 10


def _backoff(attempt: int) -> float:
    """Seconds to wait before retry ``attempt``: 0.02 s, doubling to 0.5 s."""
    return min(0.02 * 2 ** attempt, 0.5)


class _PartGone(StoreError):
    """A registered file a read touched is missing (item 1101)."""

    def __init__(self, message: str, path: str = ""):
        """The error, with the missing ``path``."""
        super().__init__(message)
        self.path = path


def _gone_path(error: BaseException) -> Optional[str]:
    """The missing file a failed read names; ``""`` when it names none.

    None when ``error`` is not a missing file, so the read does not retry.
    A sealed table that another run unsealed, or sealed again with other
    columns, since the views were made counts as one that is gone.
    """
    if isinstance(error, _PartGone):
        return error.path
    if isinstance(error, FileNotFoundError):
        return str(error.filename or "")
    duckdb = sys.modules.get("duckdb")
    if duckdb is not None and "spacr_sealed__" in str(error) and (
            "does not exist" in str(error)):
        return ""
    if duckdb is not None and isinstance(error, duckdb.BinderException) and (
            "Contents of view were altered" in str(error)):
        return ""
    if duckdb is not None and isinstance(error, duckdb.IOException):
        text = str(error)
        if any(mark in text for mark in ("No files found", "No such file",
                                         "does not exist")):
            found = re.search(r'"([^"]+)"', text)
            return found.group(1) if found else ""
    return None


def _same_bytes(path: str, entry, found) -> bool:
    """Whether a file whose size matches but whose mtime differs is unchanged (item 1169).

    A copy onto a filesystem that keeps microseconds but not nanoseconds
    (``cp -a``, ``rsync -t``) moves every ``mtime_ns`` a little, which is not
    a change outside spaCR. The content decides: the file is hashed with the
    one hashing code (:func:`_fingerprint`) and compared with the sha256 the
    catalog recorded when it was written. Only a file whose mtime differs is
    ever hashed. A row without a recorded sha256 (an older store) cannot be
    hashed against anything, so its mtime is accepted when it differs by
    less than a microsecond and is a change otherwise.
    """
    recorded = entry.get("sha256")
    if not recorded:
        return abs(int(found["mtime_ns"]) - int(entry["mtime_ns"])) < 1000
    return _fingerprint(path)["sha256"] == recorded


def _refresh_mtimes(project: str, drifted) -> None:
    """Record the mtimes of files that :func:`_same_bytes` found unchanged (item 1169).

    The catalog rows are updated under the register lock, as a register
    would. The in-memory rows are updated first, so a read goes on whether
    or not the catalog can be written (a read-only folder, or a lock held
    longer than a read should wait): the check then repeats on the next
    open.
    """
    for entry, mtime in drifted:
        entry["mtime_ns"] = int(mtime)
    catalog = os.path.join(project, CATALOG)
    try:
        with _register_lock(project, 10.0):
            conn = _connect(catalog)
            try:
                for entry, mtime in drifted:
                    conn.execute("UPDATE spacr_files SET mtime_ns = ? "
                                 "WHERE path = ?",
                                 [int(mtime), entry["path"]])
            finally:
                conn.close()
    except Exception as error:
        _log.warning("store %s: could not refresh %d recorded mtimes (%s)",
                     project, len(drifted), error)


def _check_files(project: str, entries, *, full: bool) -> int:
    """Check registered files against their catalog rows.

    :param full: rehash every file; otherwise compare sizes and mtimes.
    :returns: how many files were checked.
    :raises _PartGone: when a file is missing.
    :raises StoreError: naming each file that changed.
    """
    changed, missing, drifted = [], [], []
    for entry in entries:
        if entry.get("kind") == _SEALED:
            continue
        path = os.path.join(project, entry["path"])
        found = _stat(path)
        if found is None:
            changed.append(f"{entry['path']} is missing")
            missing.append(entry["path"])
            continue
        if full:
            digest = _fingerprint(path)["sha256"]
            if digest != entry["sha256"]:
                changed.append(f"{entry['path']}: sha256 {digest[:12]} "
                               f"!= registered {entry['sha256'][:12]}")
        elif found["bytes"] != entry["bytes"]:
            changed.append(f"{entry['path']}: size or mtime changed")
        elif found["mtime_ns"] != entry["mtime_ns"]:
            if _same_bytes(path, entry, found):
                drifted.append((entry, found["mtime_ns"]))
            else:
                changed.append(f"{entry['path']}: size or mtime changed")
    if drifted and not changed:
        _refresh_mtimes(project, drifted)
    if changed:
        text = ("files changed outside spaCR: " + "; ".join(changed[:10]) +
                ". Write those wells again, or register them with "
                "accept_changes=True to adopt the new bytes.")
        if missing:
            raise _PartGone(text, missing[0])
        raise StoreError(text)
    return len(entries)


def _tolerant(method):
    """Run a Store read again on the current catalog when a part is gone.

    A concurrent :func:`register` removes the parts it superseded after
    its commit; a read built on the catalog before it then meets a
    missing file. The read reads the catalog again and runs once more on
    that one generation, so it never mixes old and new parts of a table
    (item 1101). Nested reads leave the retry to the outermost.
    """
    import inspect

    signature = inspect.signature(method)

    @functools.wraps(method)
    def read(self, *args, **kwargs):
        """The wrapped read, run again on the current catalog when a part is gone."""
        if self.legacy is not None:
            return method(self, *args, **kwargs)
        nesting = self._nesting
        if getattr(nesting, "depth", 0):
            self._touch(self._read_names(signature, args, kwargs))
            return _when_free(lambda: method(self, *args, **kwargs))
        for attempt in range(_READ_RETRIES + 1):
            self._gate.enter()
            generation = self._files
            nesting.depth = 1
            try:
                with self._sealed_read():
                    self._touch(self._read_names(signature, args, kwargs))
                    return _when_free(lambda: method(self, *args, **kwargs))
            except Exception as error:
                if self.legacy is not None or _gone_path(error) is None:
                    raise
                failed = error
            finally:
                nesting.depth = 0
                self._gate.leave()
            self._recover(failed, self._read_names(signature, args, kwargs),
                          attempt, generation)
        raise AssertionError("unreachable")

    return read


#: How often, and with what pause in seconds, a call is made again on a connection that is busy.
_BUSY_TRIES, _BUSY_PAUSE = 200, 0.005


def _when_free(call):
    """``call()``, made again while DuckDB says that the connection is busy (item 1300).

    DuckDB 2 refuses a call on a connection another call holds. A reader has a
    connection of its own, yet Python may free an earlier result of it on any
    thread, which holds the connection for that moment. Only for calls that
    can be repeated: a read, or closing.

    :param call: a function without arguments.
    :returns: its result.
    """
    for attempt in range(_BUSY_TRIES):
        try:
            return call()
        except Exception as error:
            if type(error).__name__ != "ResourceInUseException" or attempt == _BUSY_TRIES - 1:
                raise
        time.sleep(_BUSY_PAUSE)


def _tolerant_iter(method):
    """:func:`_tolerant` for a streaming read: it retries until the first
    item; a part removed later in the stream raises."""
    import inspect

    signature = inspect.signature(method)

    @functools.wraps(method)
    def read(self, *args, **kwargs):
        """The wrapped generator read, run again on the current catalog when a part is gone."""
        if self.legacy is not None:
            yield from method(self, *args, **kwargs)
            return
        nesting = self._nesting
        for attempt in range(_READ_RETRIES + 1):
            outer = getattr(nesting, "depth", 0)
            if not outer:
                self._gate.enter()
            generation = self._files
            nesting.depth = 1
            held = self._sealed_read()
            try:
                held.__enter__()
                self._touch(self._read_names(signature, args, kwargs))
                stream = method(self, *args, **kwargs)
                first = next(stream)
                break
            except StopIteration:
                held.__exit__(None, None, None)
                return
            except Exception as error:
                held.__exit__(None, None, None)
                if self.legacy is not None or _gone_path(error) is None:
                    raise
                failed = error
            finally:
                nesting.depth = outer
                if not outer:
                    self._gate.leave()
            self._recover(failed, self._read_names(signature, args, kwargs),
                          attempt, generation)
        try:
            yield first
            yield from stream
        finally:
            held.__exit__(None, None, None)

    return read


class _Gate:
    """Lets the reads of one store run together, and a refresh of it alone.

    A refresh replaces the store's views and connection, so it waits for the
    reads other threads are in, and new ones wait for it. It waits at most
    :data:`_GATE_WAIT` seconds: two threads that each refresh inside a read
    would otherwise wait for one another.
    """

    def __init__(self):
        """A gate nobody has passed yet."""
        self.changed = _threading.Condition()
        self.readers: Dict[int, int] = {}
        self.alone_in: Optional[int] = None

    def enter(self) -> None:
        """Start a read of the calling thread."""
        me = _threading.get_ident()
        with self.changed:
            self.changed.wait_for(
                lambda: self.alone_in in (None, me) or me in self.readers,
                _GATE_WAIT)
            self.readers[me] = self.readers.get(me, 0) + 1

    def leave(self) -> None:
        """End a read of the calling thread."""
        me = _threading.get_ident()
        with self.changed:
            self.readers[me] -= 1
            if not self.readers[me]:
                del self.readers[me]
            self.changed.notify_all()

    @contextmanager
    def alone(self):
        """Run without the reads of other threads; may be nested by its thread."""
        me = _threading.get_ident()
        with self.changed:
            nested = self.alone_in == me
            if not nested:
                self.changed.wait_for(lambda: self.alone_in is None, _GATE_WAIT)
                self.alone_in = me
                self.changed.wait_for(lambda: not set(self.readers) - {me}, _GATE_WAIT)
        try:
            yield
        finally:
            if not nested:
                with self.changed:
                    if self.alone_in == me:
                        self.alone_in = None
                    self.changed.notify_all()


class _SealedHold:
    """The one attachment of a sealed catalog in a store's DuckDB database.

    A store and its forks are cursors of one database, in which a name can be
    attached once. The first read attaches the catalog, the reads that start
    meanwhile, on any thread, count themselves in, and the last one detaches it.
    A detach DuckDB refuses leaves the catalog attached for the next read,
    whose end tries again.

    :param catalog: the ``spacr.duckdb`` file.
    """

    def __init__(self, catalog: str):
        """A hold nothing uses yet."""
        self.catalog = catalog
        self.lock = _threading.Lock()
        self.readers = 0
        self.cursor = None

    def enter(self, duck) -> None:
        """Count one read in; attach the catalog when it is the first.

        :param duck: a cursor of the store's database.
        """
        from .store_seal import ATTACHED

        with self.lock:
            if self.cursor is None:
                cursor = duck.cursor()
                try:
                    _attach_read_only(cursor, self.catalog, ATTACHED)
                except BaseException:
                    cursor.close()
                    raise
                self.cursor = cursor
            self.readers += 1

    def leave(self) -> None:
        """Count one read out; detach the catalog when it was the last."""
        from .store_seal import ATTACHED

        with self.lock:
            self.readers -= 1
            if self.readers or self.cursor is None:
                return
            try:
                _when_free(lambda: self.cursor.execute(f"DETACH {_ident(ATTACHED)}"))
            except Exception as error:
                _log.debug("store %s: detach: %s", self.catalog, error)
                return
            _when_free(self.cursor.close)
            self.cursor = None


#: The unfinished recomputes already named in the log of this process.
_WARNED_RECOMPUTE: set = set()


def _warn_recompute(conn, project: str) -> None:
    """Log, once per process, that a store's feature recompute is not complete (item 1255).

    :param conn: the open catalog.
    :param project: the store folder.
    """
    try:
        rows = conn.execute("SELECT run_id, families, wells_done, wells_total FROM "
                            "spacr_recompute_runs WHERE state NOT IN ('complete', 'restored')").fetchall()
    except Exception:
        return
    for run_id, families, done, total in rows:
        if (project, run_id) not in _WARNED_RECOMPUTE:
            _WARNED_RECOMPUTE.add((project, run_id))
            _log.warning("store %s: recompute of %s is not complete (%s of %s wells hold the "
                         "new values); run spacr store recompute-features again, or with "
                         "--restore", project, families, done, total)


class Store:
    """An open spaCR store, or an older SQLite project, made by :func:`open`.

    :param project: the project folder, or a SQLite file.
    :param threads: DuckDB threads; None leaves DuckDB's default.
    :param verify: as for :meth:`refresh`.
    """

    def __init__(self, project: str, *, threads: Optional[int] = None,
                 verify: str = "quick", timeout: Optional[float] = None):
        """Read the registry of ``project``; see :func:`open`."""
        self.project = os.path.abspath(os.fspath(project))
        self.threads = threads
        self.busy_timeout = timeout
        self._cursors: Optional[Dict[int, Any]] = {}
        self._lazy_legacy: Optional[List[str]] = None
        self._conn = None
        self._files: List[Dict[str, Any]] = []
        self._tables: Dict[str, Dict[str, Any]] = {}
        self._arrays: Dict[str, Any] = {}
        self._views: List[str] = []
        self._alias_tables: set = set()
        self._described: Dict[str, List[str]] = {}
        self._parts = _threading.local()
        self._pending: Dict[str, List[Dict[str, Any]]] = {}
        self._column_rows: List[tuple] = []
        self._active: List[tuple] = []
        self._edit_state: Optional[tuple] = None
        self._labeled: Dict[str, str] = {}
        self._verify = verify
        self._checked: set = set()
        self._nesting = _threading.local()
        self._gate = _Gate()
        self.legacy: Optional[str] = None
        self.refresh(verify=verify)

    def refresh(self, *, verify: str = "quick") -> "Store":
        """Read the registry again and rebuild the views.

        Nothing is stat-ed here (item 1101): with ``"quick"`` each read
        compares the sizes and mtimes of the files of the tables it touches,
        once per refresh, so opening a store of thousands of parts costs one
        catalog read. A view that names a part a concurrent :func:`register`
        has since removed makes the catalog be read again, up to
        :data:`_READ_RETRIES` times.

        :param verify: ``"quick"`` compares sizes and mtimes of what a read
            touches, ``"full"`` rehashes every file now, ``"none"`` checks
            nothing.
        :returns: the store.
        :raises StoreError: when a registered file is missing although the
            catalog, read again, still lists it, or a file changed.
        """
        with self._gate.alone():
            return self._refreshed(verify)

    def _refreshed(self, verify: str) -> "Store":
        """:meth:`refresh` while no other thread reads this store."""
        previous = None
        for attempt in range(_READ_RETRIES + 1):
            try:
                return self._load(verify)
            except Exception as error:
                if self.legacy is not None or _gone_path(error) is None:
                    raise
                current = self._snapshot()
                if attempt == _READ_RETRIES or current == previous:
                    self._raise_lost((), error, attempt)
                previous = current
                time.sleep(_backoff(attempt))
        return self

    def _load(self, verify: str) -> "Store":
        """One :meth:`refresh`: read the catalog once and build its views.

        The database of the earlier views is let go, not closed: a stream
        another thread still reads (:meth:`batches`) ends on it.
        """
        self._duck = self._lazy_legacy = None
        self._verify = verify
        self._checked = set()
        self._arrays = {}
        catalog = os.path.join(self.project, CATALOG)
        if os.path.isfile(self.project) or not os.path.isfile(catalog):
            self._attach_legacy()
            return self
        _check_version(self.project)
        found = _stat(catalog) or {}
        self._catalog_stamp = (found.get("bytes"), found.get("mtime_ns"))
        self._conn = _connect(threads=self.threads)
        source = _connect(catalog, read_only=True)
        try:
            columns = [c[0] for c in source.execute(
                "SELECT * FROM spacr_files LIMIT 0").description]
            self._files = [dict(zip(columns, row)) for row in source.execute(
                "SELECT * FROM spacr_files ORDER BY plate, well, path"
            ).fetchall()]
            self._tables = {row[0]: {"sort_by": json.loads(row[1]),
                                     "key_columns": json.loads(row[2])}
                            for row in source.execute(
                                "SELECT name, sort_by, key_columns FROM "
                                "spacr_tables").fetchall()}
            try:
                self._column_rows = source.execute(
                    "SELECT table_name, ordinal, column_name, family, "
                    "stored_type, compute_type, nullable, dtype_map_version "
                    "FROM spacr_columns ORDER BY table_name, ordinal"
                ).fetchall()
            except Exception:
                self._column_rows = []
            _warn_recompute(source, self.project)
            try:
                self._active = source.execute(
                    "SELECT kind, table_name, target FROM "
                    "spacr_active_outputs ORDER BY kind").fetchall()
            except Exception:
                self._active = []
        finally:
            source.close()
        if verify == "full":
            self.verify(full=True)
        self._views = sorted({f["table_name"] for f in self._files
                              if f["kind"] in _DATA_KINDS})
        self._sealed = {f["table_name"] for f in self._files if f["kind"] == _SEALED}
        self._sealed_hold = _SealedHold(os.path.join(self.project, CATALOG))
        self._described = {}
        self._parts = _threading.local()
        self._alias_tables = set()
        self._sources: Dict[str, str] = {}
        self._aliased: set = set()
        self._pending = {}
        for name in self._views:
            held = [f for f in self._files
                    if f["table_name"] == name and f["kind"] in _DATA_KINDS]
            if held:
                self._pending[name] = held
        self._crop_alias()
        self._object_join()
        self._edit_state = None
        self._labels()
        return self

    def _canonical_keys(self, name: str) -> None:
        """Read every table under the one key vocabulary of item 1148, whatever wrote it.

        THE READ ALIAS of :data:`CANONICAL_KEYS`. A part written before
        schema 1154 is answered as a new one would be:

        * a table with ``fieldID`` (``'f3'``) gets ``field`` (``3``,
          INTEGER) where its parts lack it;
        * ``crop_index``: the text crop key that was ``object_id`` is
          ``crop_key``, the integer that was ``ops_object_id`` is
          ``object_id`` (BIGINT) and the integer object key is computed
          where the part lacks it, from the well, field and object label
          as :func:`spacr.ops_run_infra.integer_cell_key` computes it.

        Nothing is rewritten on disk; a store written today is read as it is.
        The names a view is aliased in are kept in ``self._aliased``. Run by
        :meth:`_build` on the view of ``name`` just made (item 1149: views are
        made on first use), so a table is aliased before anything reads it.

        :param name: a table whose source view :meth:`_build` just created.
        """
        if name not in self._sources:
            return
        columns = {r[0]: str(r[1]).upper() for r in self._conn.execute(
            f"DESCRIBE SELECT * FROM {_ident(name)}").fetchall()}
        sql = _canonical_select(name, columns, self._sources[name])
        if sql is None:
            return
        self._conn.execute(f"CREATE OR REPLACE VIEW {_ident(name)} AS {sql}")
        self._sources[name] = f"({sql})"
        self._described.pop(name, None)
        self._aliased.add(name)

    def _object_join(self) -> None:
        """Answer :data:`OBJECT_JOIN` (``cell_nucleus``): every cell with its nucleus and cytoplasm features in one row.

        A view, written nowhere: ``cell`` joined 1:1 to ``nucleus`` on
        ``plate``, ``field`` and ``object_key`` (item 1148: the one integer
        object key, which holds the row and column), so per-cell analyses get
        the nucleus features without a hand-made join; ``cytoplasm`` is
        joined the same way where the store holds it (a cell without a
        cytoplasm row keeps nulls there). Each joined table adds only the
        columns ``cell`` does not have (its features carry its prefix), so
        the keys come once, from ``cell``. A cell with no nucleus row is not
        listed. The time point is matched too where the tables have one. A
        table in which two rows share a key is refused when the join is read
        (:func:`_require_one_row`, item 1261).
        """
        if (not {"cell", "nucleus"} <= set(self._pending)
                or OBJECT_JOIN in self._views):
            return
        self._pending[OBJECT_JOIN] = []
        self._views = sorted(set(self._views) | {OBJECT_JOIN})

    def _make_object_join(self) -> None:
        """Create the :data:`OBJECT_JOIN` view over the built part sources.

        When a table lacks one of the join keys no view is made and the name
        is withdrawn, so :meth:`cell_nucleus` raises as it would have at open.
        The parts are read from their sources, not the views by name, so a
        reader that renames or narrows the views (measurement_store) keeps
        the join. It is a view only: :meth:`tables` does not list it (it holds
        no parts of its own), but it is queried by name like any table.
        """
        self._build(["cell", "nucleus", "cytoplasm"])
        if not {"cell", "nucleus"} <= set(self._sources):
            self._views = [v for v in self._views if v != OBJECT_JOIN]
            return
        held = {name: [r[0] for r in self._conn.execute(
                    f"DESCRIBE SELECT * FROM {self._sources[name]}").fetchall()]
                for name in ("cell", "nucleus", "cytoplasm") if name in self._sources}
        keys = ("plate", "field", "object_key")
        if any(k not in cols for cols in held.values() for k in keys):
            self._views = [v for v in self._views if v != OBJECT_JOIN]
            return
        for name in held:
            self._require_unique(name)
        timed = all("timeID" in cols for cols in held.values())
        base = set(held["cell"])
        sql = [f"SELECT c.*"]
        joins = []
        for alias, name, how in (("n", "nucleus", "JOIN"), ("y", "cytoplasm", "LEFT JOIN")):
            if name not in held:
                continue
            extra = [c for c in held[name] if c not in base]
            base |= set(extra)
            sql.extend(f"{alias}.{_ident(c)}" for c in extra)
            joins.append(f"{how} {self._sources[name]} {alias} ON " + " AND ".join(
                [f"c.{_ident(k)} = {alias}.{_ident(k)}" for k in keys]
                + ([f'c."timeID" IS NOT DISTINCT FROM {alias}."timeID"']
                   if timed else [])))
        self._conn.execute(
            f"CREATE OR REPLACE VIEW {_ident(OBJECT_JOIN)} AS {', '.join(sql)} "
            f"FROM {self._sources['cell']} c {' '.join(joins)}")

    def _require_labels_fit(self, text: str) -> None:
        """:meth:`_require_unique` of every table whose labelled view ``text`` names.

        A table with a text identity (a crop's path) is labelled by that,
        not by ``object_key``.

        :param text: a table name or an SQL statement.
        """
        for base in list(self._labeled):
            if _identity(base) is None and re.search(
                    rf"\b{re.escape(base)}_labeled\b", text):
                self._require_unique(base)

    def _require_unique(self, name: str) -> None:
        """:func:`_require_one_row` of a whole table, looked at once per catalog.

        :param name: a registered table; one without ``object_key`` passes.
        """
        try:
            stat = os.stat(os.path.join(self.project, CATALOG))
        except OSError:
            return
        seen = (self.project, stat.st_mtime_ns, stat.st_size, name)
        if seen in _UNIQUE_SEEN or name not in self._views:
            return
        with self._sealed_read():
            self._build([name])
            source = self._sources[name]
            held = {r[0] for r in self._conn.execute(
                f"DESCRIBE SELECT * FROM {source}").fetchall()}
            if "object_key" not in held:
                return
            names = ", ".join(_ident(c) for c in _ONE_ROW if c in held)
            rows, keys = self._conn.execute(
                f"SELECT coalesce(sum(n), 0), count(*) FROM (SELECT count(*) "
                f"AS n FROM {source} WHERE object_key IS NOT NULL "
                f"GROUP BY {names})").fetchall()[0]
        _require_one_row(name, rows, keys)
        _UNIQUE_SEEN.add(seen)

    def cell_nucleus(self, where: Optional[str] = None, params=None, *, as_: str = "pandas"):
        """Every cell with its nucleus (and cytoplasm) features in one row (item 1148).

        The reader of the :data:`OBJECT_JOIN` view: ``cell`` joined 1:1 to
        ``nucleus`` on ``plate``, ``field`` and ``object_key``, and
        left-joined to ``cytoplasm`` the same way (:meth:`_object_join`).

        :param where: an optional SQL condition on the joined columns.
        :param params: its ``?`` parameters.
        :param as_: ``"pandas"`` or ``"arrow"``.
        :returns: the joined rows.
        :raises StoreError: the store holds no cell and nucleus tables.
        """
        if self.legacy is None:
            self._build([OBJECT_JOIN])
        if OBJECT_JOIN not in self._views:
            raise StoreError(f"{self.project} holds no cell and nucleus tables to join")
        return self.sql(f"SELECT * FROM {_ident(OBJECT_JOIN)}"
                        + (f" WHERE {where}" if where else ""), params, as_=as_)

    def _crop_alias(self) -> None:
        """Answer ``ssCell_Crops`` from ``crop_index`` when the store holds no such table (item 1084).

        The crop index is written once, as ``crop_index``; Annotate, Classify
        and every older reader that asks for ``ssCell_Crops`` get this view of
        it (pool columns under their old names), and the annotation edit log
        labels it like any table. A project that still holds a stored
        ``ssCell_Crops`` keeps it.
        """
        if "crop_index" not in self._views or CROP_ALIAS in self._views:
            return
        self._pending[CROP_ALIAS] = []
        self._views = sorted(set(self._views) | {CROP_ALIAS})
        self._tables[CROP_ALIAS] = dict(self._tables.get(
            "crop_index", {"sort_by": [], "key_columns": []}))
        self._alias_tables = {CROP_ALIAS}

    def _make_crop_alias(self) -> None:
        """Create the ``ssCell_Crops`` view over the built ``crop_index``.

        The legacy name keeps its legacy shape (item 1148): ``object_id`` is
        the text crop key and ``ops_object_id`` the sequencing id, so the
        readers and the edit log of ``ssCell_Crops`` are unchanged.
        """
        held = {r[0] for r in self._conn.execute(
            f"DESCRIBE SELECT * FROM {_ident('crop_index')}").fetchall()}
        legacy = {"crop_key", "object_id"} <= held
        renames = ", ".join(f"{_ident(a)} AS {_ident(b)}" for a, b in
                            (("pool_store", "crop_store"),
                             ("pool_index", "crop_index"),
                             *((("crop_key", "object_id"),) if legacy else ()))
                            if a in held)
        self._conn.execute(
            f"CREATE OR REPLACE VIEW {_ident(CROP_ALIAS)} AS SELECT "
            + ("* EXCLUDE (object_id)" if legacy else "*")
            + (f" RENAME ({renames})" if renames else "")
            + (", object_id AS ops_object_id" if legacy else "")
            + f" FROM {_ident('crop_index')}")

    def _labels(self) -> Dict[str, str]:
        """Rebuild the edit views when the edit log changed since last time.

        :returns: ``{table: its labelled view}`` for every table that has
            label columns or an active output.
        """
        if self.legacy is not None:
            return {}
        state = _edit_signature(self.project) + tuple(self._active)
        if state == self._edit_state:
            return self._labeled
        with _BUILD_LOCK, self._sealed_read():
            if state == self._edit_state:
                return self._labeled
            return self._make_labels(state)

    def _make_labels(self, state: tuple) -> Dict[str, str]:
        """Create the edit views of :meth:`_labels` for the edit log at ``state``."""
        _edit_views(self._conn, self.project)
        for name, files in _bookkeeping_files(self.project).items():
            if name in self._views:
                continue
            self._conn.execute(
                f"CREATE OR REPLACE VIEW {_ident(name)} AS "
                + _bookkeeping_select(self.project, name, files))
            self._described.pop(name, None)
            self._tables.setdefault(name, {"sort_by": [], "key_columns": []})
        scores: Dict[str, List[tuple]] = {}
        for _kind, name, target in self._active:
            if name in self._views and target in self._views:
                columns = self._columns(name)
                keys = [c for c in ([_identity(target)] if _identity(target)
                                    else ["object_key", "timeID"])
                        if c in columns and c in self._columns(target)]
                if keys:
                    scores.setdefault(target, []).append((name, columns, keys))
        labeled = {}
        named = {row[0] for row in self._conn.execute(
            "SELECT DISTINCT \"table\" FROM spacr_edits").fetchall()}
        named |= {t for t, _c in _declared(self.project)}
        for table in sorted((named | set(scores)) & set(self._views)):
            sql = _labeled_select(self._conn, self.project, table,
                                  self._columns(table), scores.get(table, ()))
            if sql is not None:
                view = f"{table}_labeled"
                self._described.pop(view, None)
                self._conn.execute(
                    f"CREATE OR REPLACE VIEW {_ident(view)} AS {sql}")
                labeled[table] = view
                self._tables[view] = dict(self._tables.get(
                    table, {"sort_by": [], "key_columns": []}))
        self._labeled = labeled
        self._edit_state = state
        return labeled

    def edits(self, kind: Optional[str] = None, *, latest: bool = True,
              table: Optional[str] = None, column: Optional[str] = None):
        """The edit log, including journals still open.

        :param kind: only this kind (``annotation``, ``verdict``, ...).
        :param latest: True: the latest value of each labelled cell
            (``labels_latest``); False: every edit ever recorded, oldest
            first, with its author and source, for history and agreement.
        :param table: only edits of this table.
        :param column: only edits of this column.
        :returns: a DataFrame; empty for an older ``measurements.db``, which
            keeps no history.
        """
        import pandas as pd

        names = [n for n, _k in _EDIT_COLUMNS] + ["kind"]
        if self.legacy is not None:
            return pd.DataFrame(columns=names)
        self._labels()
        clauses, params = [], []
        for name, value in (("kind", kind), ("table", table),
                            ("column", column)):
            if value is not None:
                clauses.append(f"{_ident(name)} = ?")
                params.append(str(value))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        source = "labels_latest" if latest else "spacr_edits"
        return _exact_pandas(_arrow_of(
            self._conn,
            f"SELECT * FROM {source}{where} ORDER BY seq_ns, seq_writer",
            params))

    def active_outputs(self):
        """The score tables that are current, from ``spacr_active_outputs``.

        :returns: a DataFrame with ``kind``, ``table`` and ``target``.
        """
        import pandas as pd

        return pd.DataFrame(self._active, columns=["kind", "table", "target"])

    @_tolerant
    def training(self, table: str, column: str, *, features=None):
        """The labelled rows of one label column, with their features.

        The labels come from the column's training table (written whenever
        labels are recorded) or, while a journal is open, from
        ``labels_latest``; the rows are then fetched by key, so a classifier
        on a 100-million-row table reads only the rows it was given labels
        for.

        :param table: the table, for example ``cell`` or ``png_list``.
        :param column: the label column.
        :param features: the feature columns; None returns every column.
        :returns: a DataFrame of the rows with the label in ``column``.
        :raises StoreError: for an older ``measurements.db`` or an unknown
            table.
        """
        import pandas as pd

        if self.legacy is not None:
            raise StoreError(_message(
                "an older measurements.db has no training table; read its "
                "label column directly"))
        self._known(table)
        path = _training_path(self.project, table, column)
        files, journals = _edit_sources(self.project)
        fresh = os.path.isfile(path) and not journals and all(
            os.path.getmtime(f) <= os.path.getmtime(path) for f in files)
        if fresh:
            labels = _exact_pandas(
                _require("pyarrow.parquet").read_table(path))
        else:
            self._labels()
            labels = _exact_pandas(_arrow_of(
                self._conn,
                "SELECT object_key, \"timeID\", key, value_num, value_text "
                "FROM labels_latest WHERE \"table\" = ? AND \"column\" = ?",
                [table, column]))
        value = labels["value_text"].where(labels["value_text"].notna(),
                                           labels["value_num"])
        identity = _identity(table)
        if identity is not None:
            keys = labels["key"].astype(str).tolist()
            found = self.query({identity: keys}, table=table,
                               features=None if features is None else list(
                                   dict.fromkeys([identity, *features])))
            if column in found.columns:
                found = found.drop(columns=[column])
            found = found.merge(pd.DataFrame({identity: keys,
                                              column: value.tolist()}),
                                on=identity, how="inner")
        else:
            from .measurement_schema import (FEATURE_DEFINITIONS_COLUMN,
                                             _frame_feature_definitions,
                                             _require_one_feature_definition)

            keys = labels["object_key"].astype("int64").tolist()
            present = self._columns(table)
            found = self.query({"object_key": keys}, table=table,
                               features=None if features is None else list(
                                   dict.fromkeys([c for c in (
                                       "object_key", "timeID", FEATURE_DEFINITIONS_COLUMN)
                                       if c in present] + list(features))))
            _require_one_feature_definition(
                {f"the labelled rows of {table}": _frame_feature_definitions(found)},
                list(found.columns))
            if (features is not None and FEATURE_DEFINITIONS_COLUMN in found.columns
                    and FEATURE_DEFINITIONS_COLUMN not in features):
                found = found.drop(columns=[FEATURE_DEFINITIONS_COLUMN])
            _require_unique_keys(table, found)
            frame = pd.DataFrame({"object_key": keys, column: value.tolist()})
            on = ["object_key"]
            if "timeID" in found.columns and labels["timeID"].notna().any():
                frame["timeID"] = labels["timeID"].fillna(0).astype("int64")
                on.append("timeID")
            if column in found.columns:
                found = found.drop(columns=[column])
            found = found.merge(frame, on=on, how="inner")
        if value.map(lambda v: isinstance(v, float)).all() and len(found):
            numbers = pd.to_numeric(found[column])
            if (numbers == numbers.round()).all():
                found[column] = numbers.astype("int64")
        return found

    def _attach_legacy(self) -> None:
        """Open an older ``measurements.db``, ``.duckdb`` or ``.parquetdb``.

        A SQLite file gets its DuckDB views on first SQL use.
        """
        if _legacy_attach(self):
            return
        path = self.project
        if not os.path.isfile(path):
            path = next((os.path.join(self.project, n) for n in _LEGACY_NAMES
                         if os.path.isfile(os.path.join(self.project, n))),
                        None)
        if path is None:
            raise _StoreAbsent(
                f"{self.project} has neither {CATALOG} nor measurements.db")
        self.legacy = path
        names = _legacy_sqlite_tables(path, self.busy_timeout)
        self._tables = {name: {"sort_by": [], "key_columns": []}
                        for name in names}
        self._lazy_legacy = names

    def _legacy_views(self, names: List[str]) -> None:
        """One DuckDB view per table of the attached SQLite file."""
        path = self.legacy
        try:
            for statement in ("LOAD sqlite", "INSTALL sqlite"):
                try:
                    self._conn.execute(statement)
                    break
                except Exception:
                    continue
            self._conn.execute("LOAD sqlite")
            self._conn.execute(f"ATTACH {_literal(path)} AS legacy "
                               f"(TYPE sqlite, READ_ONLY)")
            for name in names:
                self._conn.execute(
                    f"CREATE VIEW {_ident(name)} AS SELECT * FROM "
                    f"legacy.{_ident(name)}")
        except Exception:
            for name in names:
                self._conn.register(name, _sqlite_arrow(path, name))

    def tables(self) -> List[str]:
        """The tables this store answers queries on."""
        return sorted(self._tables)

    def columns(self, table: str):
        """The columns of ``table`` as the catalog records them.

        Read from ``spacr_columns``, so no Parquet footer is opened.

        :param table: the table.
        :returns: a DataFrame with ``name``, ``family``, ``stored_type``,
            ``compute_type`` (what a reader computes in: float16 is float32),
            ``nullable`` and ``dtype_map_version``, in stored order; an
            older project without the record gets ``name`` and
            ``stored_type`` read from the view.
        :raises StoreError: when the store has no such table.
        """
        import pandas as pd

        self._known(table)
        rows = [r[2:] for r in self._column_rows if r[0] == table]
        names = ["name", "family", "stored_type", "compute_type", "nullable",
                 "dtype_map_version"]
        if rows:
            return pd.DataFrame(rows, columns=names)
        found = self._table_columns(table)
        frame = pd.DataFrame({"name": found["name"], "family": None,
                              "stored_type": found["type"],
                              "compute_type": found["type"], "nullable": True,
                              "dtype_map_version": None})
        return frame[names]

    @_tolerant
    def count(self, table: str, where=None) -> int:
        """The number of rows of ``table``, optionally matching ``where``.

        Without ``where`` the registry's row counts are added, so nothing
        is read; with it the narrow key table answers when it holds every
        column the filter names, and the wide table otherwise.

        :param table: the table.
        :param where: a SQL ``WHERE`` clause or a mapping, as for
            :meth:`query`; None counts every row.
        :returns: the row count.
        :raises StoreError: when the store has no such table.
        """
        self._known(table)
        if where is None and not self.legacy:
            held = [f for f in self._files if f["table_name"] == table
                    and f["kind"] in _DATA_KINDS]
            if held:
                return int(sum(int(f["rows"]) for f in held))
        duckdb = _require("duckdb")
        clause, params = _where_clause(where)
        keys = _keys_name(table)
        sources = [table]
        if (where is not None and not self.legacy and keys in self._views):
            sources.insert(0, keys)
        for source in sources:
            try:
                return int(self._conn.execute(
                    f"SELECT COUNT(*) FROM {_ident(source)}{clause}",
                    params or None).fetchall()[0][0])
            except duckdb.Error:
                if source == sources[-1]:
                    raise
        return 0

    def _base_table(self, table: str) -> str:
        """The stored table a ``<table>_labeled`` view reads; ``table`` otherwise."""
        base = table[:-len("_labeled")] if table.endswith("_labeled") else table
        return base if self._labeled.get(base) == table else table

    def _page_sort(self, table: str) -> List[str]:
        """The columns that order the rows of ``table`` within a well, ties broken.

        A keyset page continues after the last key, so rows that share a key
        would be skipped at a page boundary. A crop table holds several crops
        of one object and a table stored without a sort order promises
        nothing, so their identity columns follow the stored sort keys.

        :param table: the table.
        :returns: the sort columns; empty when the table has none.
        """
        present = self._columns(table)
        info = self._tables[table]
        stored = [c for c in (info.get("sort_by") or []) if c in present]
        keys = [c for c in (info.get("key_columns") or []) if c in present]
        sort = stored or [c for c in ("object_key",) if c in present] or keys[:1]
        if not sort:
            return []
        identity = _identity(self._base_table(table))
        ties = ["timeID", *(() if stored else keys),
                *([identity] if identity else [])]
        return list(dict.fromkeys([*sort, *(
            c for c in ties if c in present and c not in ("plate", "well"))]))

    @_tolerant
    def page(self, table: str, *, columns=None, where=None, order_by=None,
             after=None, limit: int = 200):
        """One page of ``table`` by keyset, not by offset.

        A page is the rows after a cursor, in key order, so page 1,000 costs
        what page 1 does. Unsorted, the order is plate, well, then the
        table's sort keys, and a page reads one well's files (a well whose
        rows run out continues in the next well). With ``order_by`` the
        order is that column, then plate, well and the sort keys; rows where
        the column is null are not paged. The sort keys must identify a
        row within a well.

        :param table: the table.
        :param columns: the columns to return beside the keys (``plate``,
            ``well`` and the sort keys always come); None returns every
            column.
        :param where: a SQL ``WHERE`` clause or a mapping, as for
            :meth:`query`.
        :param order_by: a column name, or ``(column, "asc" or "desc")``;
            None walks the wells in key order.
        :param after: the cursor a previous call returned; None starts at
            the first row.
        :param limit: the most rows in the page.
        :returns: ``(DataFrame, cursor)``; the cursor is None when no row
            follows.
        :raises StoreError: for an older SQLite project, a column the
            table lacks or a cursor of another table.
        """
        self._known(table)
        if self.legacy:
            raise StoreError(_message(
                "page needs a spaCR store; read an older project with "
                "query()"))
        present = self._columns(table)
        stored = self._base_table(table)
        sort = self._page_sort(table)
        if not sort:
            raise StoreError(_message(
                "{table} has no sort key to page by", table=table))
        base = ["plate", "well", *sort]
        wanted = (list(present) if columns is None
                  else [c for c in columns])
        missing = [c for c in wanted if c not in present]
        if missing:
            raise StoreError(f"{table} has no column {missing[:5]}")
        selected = list(dict.fromkeys([*base, *wanted]))
        text = ", ".join(_ident(c) for c in selected)
        clause, params = _where_clause(where)
        clause = clause.replace(" WHERE ", " AND (", 1) + (")" if clause else "")
        limit = max(int(limit), 0)
        if order_by is None:
            wells = sorted({(f["plate"], f["well"]) for f in self._files
                            if f["table_name"] == stored
                            and f["kind"] in _DATA_KINDS})
            start, resume = 0, None
            if after is not None:
                try:
                    start = wells.index((after["plate"], after["well"]))
                    resume = list(after["after"])
                except (KeyError, ValueError, TypeError) as error:
                    raise StoreError(_message(
                        "that cursor is not from {table}", table=table)
                    ) from error
            tables, need, last = [], limit, None
            for plate, well in wells[start:]:
                if need <= 0:
                    break
                where_sql, held = "plate = ? AND well = ?", [plate, well]
                if resume is not None and (plate, well) == wells[start]:
                    marks = ", ".join("?" for _ in sort)
                    where_sql += f" AND ({', '.join(_ident(c) for c in sort)}) > ({marks})"
                    held += [_python(v) for v in resume]
                sql = (f"SELECT {text} FROM {_ident(table)} WHERE {where_sql}"
                       f"{clause} ORDER BY "
                       f"{', '.join(_ident(c) for c in sort)} LIMIT {need}")
                got = _arrow_of(self._conn, sql, held + params)
                if got.num_rows:
                    tables.append(got)
                    need -= got.num_rows
                    last = got
            if need > 0 or last is None:
                cursor = None
            else:
                tail = last.slice(last.num_rows - 1, 1).to_pylist()[0]
                cursor = {"plate": tail["plate"], "well": tail["well"],
                          "after": [_python(tail[c]) for c in sort]}
        else:
            column, direction = (order_by if isinstance(order_by, (tuple, list))
                                  else (order_by, "asc"))
            if column not in present:
                raise StoreError(f"{table} has no column {column!r}")
            descending = str(direction).lower() == "desc"
            order = [column, *base]
            selected = list(dict.fromkeys([*order, *wanted]))
            text = ", ".join(_ident(c) for c in selected)
            sign = "<" if descending else ">"
            tail_sql = " DESC" if descending else ""
            where_sql = f"{_ident(column)} IS NOT NULL"
            held: List[Any] = []
            if after is not None:
                try:
                    values = list(after["after"])
                    assert len(values) == len(order)
                except (KeyError, TypeError, AssertionError) as error:
                    raise StoreError(_message(
                        "that cursor is not from {table}", table=table)
                    ) from error
                marks = ", ".join("?" for _ in order)
                where_sql += (f" AND ({', '.join(_ident(c) for c in order)}) "
                              f"{sign} ({marks})")
                held = [_python(v) for v in values]
            sql = (f"SELECT {text} FROM {_ident(table)} WHERE {where_sql}"
                   f"{clause} ORDER BY " + ", ".join(
                       _ident(c) + tail_sql for c in order) +
                   f" LIMIT {limit}")
            got = _arrow_of(self._conn, sql, held + params)
            tables = [got]
            cursor = None
            if got.num_rows >= limit and got.num_rows:
                tail = got.slice(got.num_rows - 1, 1).to_pylist()[0]
                cursor = {"after": [_python(tail[c]) for c in order]}
        pa = _require("pyarrow")
        whole = (pa.concat_tables(tables) if tables
                 else _arrow_of(self._conn, f"SELECT {text} FROM "
                                f"{_ident(table)} LIMIT 0"))
        return _exact_pandas(_upcast_half(whole), split_blocks=True), cursor

    def verify(self, *, full: bool = False) -> int:
        """Check every registered file against the registry.

        :param full: rehash every file; otherwise compare sizes and mtimes.
        :returns: how many files were checked.
        :raises StoreError: naming each file that is missing or changed.
        """
        return _check_files(self.project, self._files, full=full)

    def _snapshot(self) -> tuple:
        """The registered files and hashes: one catalog generation (item 1101).

        The record of a sealed table names its wells, not its content, so
        the size and time of the catalog count too when a table is sealed.
        """
        stamp = (("", repr(self._catalog_stamp)),) if getattr(
            self, "_sealed", None) else ()
        return stamp + tuple(sorted(
            (f["path"], f.get("sha256") or "") for f in self._files))

    def _build(self, names) -> None:
        """Create the DuckDB views of the tables a read names, on first use.

        Opening a store reads no Parquet footer (item 1149): a table's view,
        which reads the footers of its files, is made when the table is first
        queried. A file that is gone raises as it did at open, and a view
        that fails for another reason checks the table's files first. A
        ``<table>_labeled`` name builds ``<table>``, which its edit view
        reads, and also a registered table of that very name (a watch
        collection stores the labelled crops of each field as a table).
        """
        if not self._pending or self._duck is None:
            return
        with _BUILD_LOCK, self._sealed_read():
            self._build_locked(names)

    def _build_locked(self, names) -> None:
        """:meth:`_build` with the build lock held, so two readers never create one view at once.

        :param names: the tables a read names.
        """
        bases = []
        for name in list(names):
            bases.append(name)
            if name.endswith("_labeled"):
                bases.append(name[:-len("_labeled")])
        for name in dict.fromkeys(bases):
            for wanted in (name, _keys_name(name), _rows_name(name)):
                if wanted not in self._pending:
                    continue
                if wanted == CROP_ALIAS:
                    self._build(["crop_index"])
                    self._make_crop_alias()
                    self._pending.pop(wanted, None)
                    continue
                if wanted == OBJECT_JOIN:
                    self._make_object_join()
                    self._pending.pop(wanted, None)
                    continue
                held = self._pending[wanted]
                if wanted in self._sealed:
                    source = self._sealed_source(wanted)
                else:
                    paths = [os.path.join(self.project, f["path"]) for f in held]
                    same = _uniform([f.get("schema_digest") for f in held])
                    source = _source(paths, uniform=same)
                try:
                    self._conn.execute(
                        f"CREATE OR REPLACE VIEW {_ident(wanted)} AS "
                        f"SELECT * FROM {source}")
                except Exception as error:
                    if _gone_path(error) is not None:
                        raise
                    _check_files(self.project, held, full=False)
                    raise
                self._sources[wanted] = source
                self._pending.pop(wanted, None)
                self._canonical_keys(wanted)

    def _sealed_source(self, name: str) -> str:
        """The FROM source of sealed table ``name``: its native table in the
        catalog, which each read attaches (:meth:`_sealed_read`)."""
        from .store_seal import ATTACHED, native_select

        return f"({native_select(name, ATTACHED)})"

    @contextmanager
    def _sealed_read(self):
        """Hold the catalog attached read-only for one read of a sealed store.

        A store whose tables are sealed (:mod:`spacr.store_seal`) keeps their
        rows in the catalog. The catalog is attached when the outermost read
        starts and detached when it ends, so a reader between reads holds no
        lock and a writer is never kept waiting by an open reader. The hold
        (:class:`_SealedHold`) is shared by every :func:`fork` of the store,
        which read the same DuckDB database from other threads.
        """
        if not getattr(self, "_sealed", None) or self._duck is None:
            yield
            return
        hold = self._sealed_hold
        hold.enter(self._duck)
        try:
            yield
        finally:
            hold.leave()

    def _build_all(self) -> None:
        """Create every view now, for a caller that reads the DuckDB connection itself.

        The :data:`OBJECT_JOIN` of tables with shared keys is left out, with
        a warning; the tables themselves are there.
        """
        self._build([n for n in self._pending if n != OBJECT_JOIN])
        try:
            self._build([OBJECT_JOIN])
        except StoreError as error:
            _log.warning("store %s: no %s view (%s)", self.project,
                         OBJECT_JOIN, error)

    def _touch(self, names) -> None:
        """Quick-check the files of the tables a read touches, once a refresh.

        A table brings its key, row-copy and crop files along. Missing
        files raise :class:`_PartGone`, which a read answers by reading the
        catalog again (item 1101).
        """
        if self.legacy is not None:
            return
        self._build(names)
        if getattr(self, "_verify", "none") != "quick":
            return
        wanted = set()
        for name in names:
            if name.endswith("_labeled"):
                name = name[:-len("_labeled")]
            wanted |= {name, _keys_name(name), _rows_name(name)}
        todo = wanted - self._checked
        if not todo:
            return
        _check_files(self.project, [f for f in self._files
                                    if f["table_name"] in todo], full=False)
        self._checked |= todo

    def _read_names(self, signature, args, kwargs) -> List[str]:
        """The tables one read names: its ``table`` and any view in its SQL."""
        try:
            bound = signature.bind(self, *args, **kwargs)
        except TypeError:
            return []
        bound.apply_defaults()
        found = bound.arguments
        names = [found["table"]] if isinstance(found.get("table"), str) else []
        text = " ".join(v for k, v in found.items()
                        if k in ("where", "statement") and isinstance(v, str))
        if text:
            names += [v for v in self._views
                      if re.search(rf"\b{re.escape(v)}\b", text)]
        return names

    def _recover(self, error: BaseException, names, attempt: int,
                 generation: Optional[list] = None) -> None:
        """Read the catalog again after a read met a missing part (item 1101).

        Returns when the catalog moved on, so the read can run again on the
        new generation; raises when it did not (a real loss) or after
        :data:`_READ_RETRIES` attempts.
        """
        time.sleep(_backoff(attempt))
        with self._gate.alone():
            if (generation is not None and self._files is not generation
                    and attempt < _READ_RETRIES):
                return
            previous = self._snapshot()
            self.refresh(verify="none" if self._verify == "none" else "quick")
            if self._snapshot() != previous and attempt < _READ_RETRIES:
                return
        self._raise_lost(names, error, attempt)

    def _raise_lost(self, names, error: BaseException, attempt: int) -> None:
        """Raise a StoreError naming the registered files that are missing."""
        wanted = set()
        for name in names:
            if name.endswith("_labeled"):
                name = name[:-len("_labeled")]
            wanted |= {name, _keys_name(name), _rows_name(name)}
        entries = [f for f in self._files
                   if not wanted or f["table_name"] in wanted]
        missing = [f for f in entries if not os.path.exists(
            os.path.join(self.project, f["path"]))]
        if not missing and wanted:
            missing = [f for f in self._files if not os.path.exists(
                os.path.join(self.project, f["path"]))]
        if missing:
            listed = "; ".join(f"{f['path']} of table {f['table_name']}"
                               for f in missing[:10])
            raise StoreError(_message(
                "registered file(s) missing and no newer catalog replaces "
                "them: {listed}. Write those wells again.", listed=listed)
            ) from error
        if attempt >= _READ_RETRIES:
            raise StoreError(_message(
                "the catalog of {project} changed on each of {count} reads "
                "while other processes registered; read again: {error}",
                project=self.project, count=attempt + 1,
                error=str(error).splitlines()[0])) from error
        raise error

    def _columns(self, table: str) -> List[str]:
        """The columns of ``table``, read once."""
        columns = self._described.get(table)
        if columns is None:
            with self._sealed_read():
                self._build([table])
                columns = [row[0] for row in self._conn.execute(
                    f"DESCRIBE SELECT * FROM {_ident(table)}").fetchall()]
            self._described[table] = columns
        return columns

    def _wanted(self, table: str, source: str, features) -> List[str]:
        """The key columns, the crop pointer and ``features``, as present."""
        present = self._columns(source)
        keys = list(self._tables[table].get("key_columns") or [])
        wanted = [c for c in keys + ["plate", "well", "cell_id", *_POINTER]
                  if c in present]
        missing = [f for f in features if f not in present]
        if missing:
            raise StoreError(f"{table} has no column {missing[:5]}")
        return list(dict.fromkeys(wanted + list(features)))

    def _routed(self, where, table: str, features):
        """A query answered from the narrow key table, or None.

        Key-only selections (``features`` a list of key columns, or empty)
        are read from the key table alone. Other selections of at most
        :data:`_LOOKUP_ROWS` rows (or 2 % of the table) are located there
        and only their row groups of the wide parts are read. Anything else,
        or a filter on a column the key table lacks, returns None and runs
        on the wide view.
        """
        keys = _keys_name(table)
        if self.legacy is None:
            self._build([table])
        if table in getattr(self, "_aliased", ()):
            return None
        if {table, keys} & set(getattr(self, "_sealed", ())):
            return None
        if (self.legacy or keys not in self._views or table not in self._tables
                or (isinstance(where, str) and where.lstrip().lower(
                ).startswith(("select", "with")))):
            return None
        duckdb = _require("duckdb")
        key_columns = set(self._columns(keys)) - set(_LOCATORS)
        if features is not None and set(features) <= key_columns:
            sql, params = self._select(where, table, features, source=keys)
            try:
                return _arrow_of(self._conn, sql, params)
            except duckdb.Error:
                return None
        sql, params = self._select(where, table, list(_LOCATORS), source=keys)
        sql = sql.replace("SELECT ", "SELECT " + ", ".join(
            _ident(c) for c in _LOCATORS) + " FROM (SELECT ", 1) + ")"
        total = sum(int(f["rows"]) for f in self._files
                    if f["table_name"] == keys)
        limit = max(_LOOKUP_ROWS, int(total * 0.02))
        try:
            located = _arrow_of(self._conn,
                                sql + f" LIMIT {_LOCATE_MAX + 1}", params)
        except duckdb.Error:
            return None
        if located.num_rows > _LOCATE_MAX:
            return None
        columns = (self._columns(table) if features is None
                   else self._wanted(table, table, features))
        copies = {f["path"] for f in self._files
                  if f["table_name"] == _rows_name(table)}
        small = located.num_rows <= limit
        if (features is None and small and located.num_rows and all(
                _row_copy_path(p) in copies
                for p in set(located.column("_part").to_pylist()))):
            sql, params = self._select(where, table, None, source=keys)
            keyed = _arrow_of(self._conn, sql, params)
            return self._read_row_copies(keyed, columns)
        if not located.num_rows:
            return _arrow_of(self._conn, "SELECT " + ", ".join(
                _ident(c) for c in columns) + f" FROM {_ident(table)} LIMIT 0")
        if small and len(columns) <= _NARROW_COLUMNS:
            return self._read_located(located, columns)
        parts = located.column("_part").to_pylist()
        touched = len(set(zip(parts, located.column("_row_group").to_pylist())))
        per_group = max(1, self._part(parts[0]).metadata.row_group(0).num_rows)
        if touched > _TOUCHED_GROUPS * max(1.0, total / per_group):
            return None
        return self._read_located(located, columns)

    def _read_row_copies(self, keyed, columns: List[str]):
        """Every column of the located rows: keys from the key table and the
        float columns from the row-major copies, cast back to their types."""
        pa = _require("pyarrow")
        parts = np.asarray(keyed.column("_part").to_pylist(), dtype=object)
        groups = keyed.column("_row_group").to_numpy().astype(np.int64)
        rows = keyed.column("_group_row").to_numpy().astype(np.int64)
        float_columns: Dict[str, Any] = {}
        covered: Dict[str, Any] = {}
        types: Dict[str, Any] = {}
        for rel in sorted(set(parts)):
            mine = np.flatnonzero(parts == rel)
            handle = self._part(rel)
            starts = np.concatenate([[0], np.cumsum([
                handle.metadata.row_group(g).num_rows
                for g in range(handle.metadata.num_row_groups)])])
            copy = os.path.join(self.project, _row_copy_path(rel))
            if copy not in self._arrays:
                with builtins.open(os.path.join(copy, "columns.json"),
                                   encoding="utf-8") as handle_names:
                    names = json.load(handle_names)
                array = (_ChunkReader.open(os.path.join(copy, "features"),
                                           self.threads)
                         or _require("zarr").open_array(
                             os.path.join(copy, "features"), mode="r"))
                self._arrays[copy] = (names, array)
            names, array = self._arrays[copy]
            matrix = _read_rows(array, starts[groups[mine]] + rows[mine])
            schema = handle.schema_arrow
            for field in schema:
                types.setdefault(field.name, field.type)
            for position, name in enumerate(names):
                types.setdefault(name, schema.field(name).type)
                column = float_columns.setdefault(
                    name, np.full(len(parts), np.nan, dtype=matrix.dtype))
                column[mine] = matrix[:, position]
                covered.setdefault(name, np.zeros(len(parts), dtype=bool))[
                    mine] = True
        present = {name: i for i, name in enumerate(keyed.column_names)}
        arrays = []
        for name in columns:
            if name in float_columns and name in present and not bool(
                    covered[name].all()):
                values = float_columns[name].astype(np.float64)
                gaps = ~covered[name]
                values[gaps] = keyed.column(present[name]).to_numpy(
                    zero_copy_only=False).astype(np.float64)[gaps]
                arrays.append(pa.array(values, from_pandas=True
                                       ).cast(types[name]))
            elif name in float_columns:
                arrays.append(pa.array(float_columns[name], from_pandas=True
                                       ).cast(types[name]))
            elif name in present:
                arrays.append(keyed.column(present[name]))
            else:
                arrays.append(pa.nulls(keyed.num_rows, types.get(name)
                                       or pa.null()))
        return pa.Table.from_arrays(arrays, names=list(columns))

    def _part(self, rel: str):
        """A Parquet file of the store, opened once by each thread.

        An open Parquet file answers one read at a time; two threads reading
        it at once fail in pyarrow.
        """
        held = self._parts.__dict__
        if rel not in held:
            pq = _require("pyarrow.parquet")
            held[rel] = pq.ParquetFile(os.path.join(self.project, rel))
        return held[rel]

    def _read_located(self, located, columns: List[str]):
        """The located rows, reading only their row groups and ``columns``."""
        pa = _require("pyarrow")
        parts = located.column("_part").to_pylist()
        groups = located.column("_row_group").to_numpy()
        rows = located.column("_group_row").to_numpy()
        pieces, positions = [], []
        for rel in sorted(set(parts)):
            mine = np.flatnonzero(np.asarray(parts, dtype=object) == rel)
            handle = self._part(rel)
            names = set(handle.schema_arrow.names)
            chosen = [c for c in columns if c in names]
            taken, where = [], []
            for group in sorted(set(int(g) for g in groups[mine])):
                hit = mine[groups[mine] == group]
                read = handle.read_row_group(group, columns=chosen,
                                             use_threads=True)
                taken.append(read.take(pa.array(rows[hit].astype(np.int64))))
                where.append(hit)
            mine = np.concatenate(where)
            piece = pa.concat_tables(taken)
            index = {name: i for i, name in enumerate(piece.column_names)}
            arrays = [piece.column(index[name]) if name in index
                      else pa.nulls(piece.num_rows) for name in columns]
            pieces.append(pa.Table.from_arrays(arrays, names=list(columns)))
            positions.append(mine)
        try:
            whole = pa.concat_tables(pieces, promote_options="default")
        except TypeError:
            whole = pa.concat_tables(pieces, promote=True)
        order = np.argsort(np.concatenate(positions), kind="stable")
        return whole.take(pa.array(order))

    def _select(self, where, table: str, features,
                source: Optional[str] = None) -> tuple:
        """The SQL and parameters of one :meth:`query`, run on ``source``."""
        if isinstance(where, str) and where.lstrip().lower().startswith(
                ("select", "with")):
            if features is not None:
                raise StoreError("features= applies to a table query, not to "
                                 "a full SELECT")
            return where, None
        if table not in self._tables:
            raise _StoreAbsent(f"no table {table!r}; this store holds "
                             f"{self.tables()}")
        source = source or table
        columns = "*"
        if features is not None:
            columns = ", ".join(_ident(c) for c in self._wanted(
                table, source, features))
        sql = f"SELECT {columns} FROM {_ident(source)}"
        clause, params = _where_clause(where)
        sql += clause
        return sql, params or None

    @_tolerant
    def query(self, where=None, *, table: str = "cells", features=None,
              crops: bool = False, as_: str = "pandas"):
        """Rows of one table, optionally with their crops in row order.

        :param where: a SQL ``WHERE`` clause, a full ``SELECT``, a mapping
            ``{column: value or list}``, or None for every row.
        :param table: the table.
        :param features: the feature columns to return beside the key
            columns and the crop pointer; None returns every column.
        :param crops: also return the crops, ``(n, C, H, W)`` in row order;
            a row without a crop gets zeros.
        :param as_: ``"pandas"``, ``"arrow"`` or ``"numpy"``, the last
            giving ``(metadata DataFrame, float32 feature matrix)``.
        :returns: the result, or ``(result, crops)`` when ``crops``.
        """
        if table.endswith("_labeled"):
            self._labels()
            self._require_labels_fit(table)
        elif (table in _COMPARTMENTS and isinstance(where, Mapping)
                and "object_key" in where):
            self._require_unique(table)
        result = self._routed(where, table, features)
        if result is None:
            sql, params = self._select(where, table, features)
            result = _arrow_bounded(self._conn, sql, params)
        return self._shaped(result, table, features, crops, as_)

    @_tolerant
    def sql(self, statement: str, params=None, *, as_: str = "pandas"):
        """Run raw SQL against the views.

        :param statement: the SQL.
        :param params: its ``?`` parameters.
        :param as_: ``"pandas"`` or ``"arrow"``.
        :returns: the result.
        """
        self._labels()
        self._require_labels_fit(statement)
        result = _upcast_half(_arrow_of(self._conn, statement, params))
        return result if as_ == "arrow" else _exact_pandas(result)

    @_tolerant
    def _arrow(self, statement: str, params=None, *, table: str):
        """The Arrow result of a SELECT on the views of ``table``, half floats widened.

        Every helper outside this class that runs its own SQL reads through
        here or :meth:`_arrow_batches`: they build the view, hold a sealed
        catalog attached and read again when a part was replaced.

        :param statement: the SQL.
        :param params: its ``?`` parameters.
        :param table: the table or labelled view the SQL reads.
        """
        return _upcast_half(_arrow_of(self._conn, statement, params))

    @_tolerant
    def _fetched(self, statement: str, params=None, *, table: str) -> List[tuple]:
        """:meth:`_arrow` as tuples of DuckDB's own Python values."""
        return self._conn.execute(statement, params).fetchall()

    @_tolerant_iter
    def _arrow_batches(self, statement: str, params=None, *, table: str,
                       rows: int) -> Iterator[Any]:
        """:meth:`_arrow` as Arrow tables of at most ``rows`` rows."""
        pa = _require("pyarrow")
        for batch in _reader_of(self._conn, statement, params, int(rows)):
            yield _upcast_half(pa.Table.from_batches([batch]))

    @_tolerant_iter
    def batches(self, where=None, *, table: str = "cells", features=None,
                crops: bool = False, as_: str = "numpy",
                batch_size: int = 1024, shuffle: bool = False,
                seed: int = 0, buffer: int = 8) -> Iterator[Any]:
        """Iterate over a query in batches, for training.

        Rows stream from DuckDB as Arrow record batches, so the whole
        result is never held at once. With ``shuffle`` the files are read in
        a random order and the rows are shuffled within ``buffer`` batches;
        the same seed gives the same order.

        :param where: as for :meth:`query`, but not a full ``SELECT`` when
            shuffling.
        :param table: as for :meth:`query`.
        :param features: as for :meth:`query`.
        :param crops: as for :meth:`query`.
        :param as_: as for :meth:`query`; ``"numpy"`` by default.
        :param batch_size: rows per batch.
        :param shuffle: shuffle the files and the rows within the buffer.
        :param seed: the shuffle seed.
        :param buffer: how many batches are shuffled together.
        :returns: an iterator over results shaped as :meth:`query` shapes
            them.
        """
        sql, params = self._select(where, table, features)
        if not shuffle:
            reader = _reader_of(self._conn, sql, params, int(batch_size))
            for batch in reader:
                yield self._shaped(_table_of([batch]), table, features, crops,
                                   as_)
            return
        if isinstance(where, str) and where.lstrip().lower().startswith(
                ("select", "with")):
            raise StoreError("shuffle needs a WHERE clause or a mapping, "
                             "not a full SELECT")
        rng = np.random.default_rng(seed)
        if table in getattr(self, "_sealed", ()):
            base = self._sealed_source(table)
            paths = [f"(SELECT * FROM {base} WHERE plate = {_literal(str(f['plate']))} "
                     f"AND well = {_literal(str(f['well']))})" for f in self._files
                     if f["table_name"] == table and f["kind"] == _SEALED]
        else:
            paths = [_source([os.path.join(self.project, f["path"])]) for f in self._files
                     if f["table_name"] == table and f["kind"] == "parquet"]
        pending: List[Any] = []
        held = 0
        for position in rng.permutation(len(paths)):
            one = sql.replace(f"FROM {_ident(table)}",
                              f"FROM {paths[position]}", 1)
            for batch in _reader_of(self._conn, one, params, int(batch_size)):
                pending.append(batch)
                held += batch.num_rows
                if held >= batch_size * buffer:
                    yield from self._drain(pending, rng, batch_size, table,
                                           features, crops, as_)
                    pending, held = [], 0
        if pending:
            yield from self._drain(pending, rng, batch_size, table, features,
                                   crops, as_)

    def _drain(self, pending, rng, batch_size, table, features, crops, as_):
        """Shuffle the buffered rows and yield them in batches."""
        pa = _require("pyarrow")
        whole = _table_of(pending)
        whole = whole.take(pa.array(rng.permutation(whole.num_rows)))
        for start in range(0, whole.num_rows, batch_size):
            yield self._shaped(whole.slice(start, batch_size), table,
                               features, crops, as_)

    def _shaped(self, result, table, features, crops, as_):
        """Convert an Arrow result to ``as_`` and attach the crops.

        A float16 column is returned as float32, so nothing computes on
        half precision.
        """
        result = _upcast_half(result)
        stack = self._crops_for(result) if crops else None
        if as_ == "arrow":
            shaped = result
        elif as_ == "pandas":
            shaped = _exact_pandas(result, split_blocks=True)
        elif as_ == "numpy":
            shaped = self._as_numpy(result, table, features)
        else:
            raise StoreError(f"as_ must be pandas, arrow or numpy; got {as_!r}")
        return (shaped, stack) if crops else shaped

    def _as_numpy(self, result, table, features):
        """``(metadata DataFrame, float32 matrix)`` of an Arrow result."""
        import pyarrow.types as types

        keys = set(self._tables.get(table, {}).get("key_columns") or [])
        keys |= {"plate", "well", "cell_id", *_POINTER}
        fields = list(result.schema)
        if features is not None:
            present = {f.name: i for i, f in enumerate(fields)}
            chosen = [present[f] for f in features if f in present]
        else:
            chosen = [i for i, f in enumerate(fields) if f.name not in keys and (
                types.is_floating(f.type) or types.is_integer(f.type))]
        matrix = np.empty((result.num_rows, len(chosen)), dtype=np.float32,
                          order="F")
        for position, index in enumerate(chosen):
            column = result.column(index)
            matrix[:, position] = (column.to_numpy() if column.null_count == 0
                                   else np.asarray(column.to_pandas(),
                                                   dtype=np.float64))
        taken = set(chosen)
        meta = _exact_pandas(result.select([i for i in range(len(fields))
                                            if i not in taken]))
        return meta, np.ascontiguousarray(matrix)

    def _array(self, rel: str):
        """The Zarr crop array of one registered store, opened once."""
        if rel not in self._arrays:
            path = os.path.join(self.project, rel, "crops")
            self._arrays[rel] = (_ChunkReader.open(path, self.threads)
                                 or _require("zarr").open_array(path, mode="r"))
        return self._arrays[rel]

    def _crops_for(self, result) -> np.ndarray:
        """The crops of an Arrow result's rows, in row order."""
        if not all(name in result.column_names for name in _POINTER):
            raise StoreError("crops=True needs crop_store and crop_index in "
                             "the result")
        stores = result.column("crop_store").to_pylist()
        index = result.column("crop_index").to_pandas().to_numpy()
        present = sorted({s for s in stores if s})
        if not present:
            return np.zeros((len(stores), 0, 0, 0), dtype=np.uint16)
        first = self._array(present[0])
        out = np.zeros((len(stores),) + tuple(first.shape[1:]),
                       dtype=first.dtype)
        stores = np.asarray(stores, dtype=object)
        for rel in present:
            array = self._array(rel)
            if tuple(array.shape[1:]) != out.shape[1:]:
                raise StoreError(f"{rel} holds crops of shape "
                                 f"{array.shape[1:]}, not {out.shape[1:]}")
            rows = np.flatnonzero(stores == rel)
            out[rows] = _read_rows(array, index[rows].astype(np.int64))
        return out

    def close(self) -> None:
        """Close the in-memory connection."""
        self._lazy_legacy = None
        if self._cursors:
            with _CURSOR_LOCK:
                held, self._cursors = list(self._cursors.values()), {}
            for cursor in held:
                _when_free(cursor.close)
        if self._duck is not None:
            _when_free(self._duck.close)
            self._duck = None

    def __enter__(self) -> "Store":
        """The store itself, for ``with``."""
        return self

    def __exit__(self, *exc) -> None:
        """Close on leaving ``with``."""
        self.close()

    @property
    def _conn(self):
        """The calling thread's connection to the in-memory DuckDB database.

        A DuckDB connection runs one query at a time and refuses a second
        thread, and one store is read by several (:func:`shared`). The thread
        that opened the store uses its connection; every other thread gets
        its own cursor of the same database, kept for its next read. A
        :func:`fork` belongs to one reader and has one connection only, so
        :func:`interrupt` stops what it runs on any thread.

        An older SQLite file gets the database, and its views, on first use,
        so a caller that only reads whole tables never starts DuckDB.
        """
        if self._lazy_legacy is not None:
            with _BUILD_LOCK:
                if self._duck is None and self._lazy_legacy is not None:
                    self._conn = _connect(threads=self.threads)
                    self._legacy_views(self._lazy_legacy)
                    self._lazy_legacy = None
        base, cursors = self._duck, self._cursors
        thread = _threading.get_ident()
        if base is None or cursors is None or thread == self._owner:
            return base
        with _CURSOR_LOCK:
            cursor = cursors.pop(thread, None)
            if cursor is None:
                cursor = base.cursor()
            cursors[thread] = cursor
            while len(cursors) > _THREAD_CURSORS:
                del cursors[next(iter(cursors))]
            return cursor

    @_conn.setter
    def _conn(self, value) -> None:
        """Hold ``value`` as the DuckDB connection of the calling thread."""
        self._duck = value
        self._owner = _threading.get_ident()
        if self._cursors is not None:
            self._cursors = {}

    def _known(self, table: str) -> None:
        """Refuse a table this store does not hold."""
        if table not in self._tables:
            raise _StoreAbsent(f"no table {table!r}; this store holds "
                             f"{self.tables()}")

    @_tolerant
    def _table_columns(self, table: str):
        """The columns of one table, in stored order.

        :param table: the table.
        :returns: a DataFrame with ``name`` and ``type`` (the stored type).
        :raises StoreError: when the store has no such table.
        """
        import pandas as pd

        self._known(table)
        if _legacy_is_sqlite(self):
            rows = _legacy_sqlite_columns(self.legacy, table)
        else:
            rows = [(row[0], row[1]) for row in self._conn.execute(
                f"DESCRIBE SELECT * FROM {_ident(table)}").fetchall()]
        return pd.DataFrame(rows, columns=["name", "type"])

    @_tolerant_iter
    def _frames(self, table: str, *, limit: Optional[int] = None,
                chunksize: int = 100_000,
                columns: Optional[Sequence[str]] = None,
                **sqlite_kwargs) -> Iterator[Any]:
        """One table as stored, in pandas frames of at most ``chunksize`` rows.

        At least one frame is yielded, empty with the table's columns when
        there are no rows. An older SQLite file is read with SQLite's own
        value types, as ``pandas.read_sql_query`` gives them.

        :param table: the table.
        :param limit: read at most this many rows; None reads every row.
        :param chunksize: rows per frame.
        :param columns: read only these columns, in this order (item 821);
            None reads every column. The names must be the table's own.
        :param sqlite_kwargs: passed to ``pandas.read_sql_query`` for an
            older SQLite file; ignored otherwise.
        :returns: an iterator over DataFrames.
        :raises StoreError: when the store has no such table.
        """
        self._known(table)
        if _legacy_is_sqlite(self):
            yield from _legacy_sqlite_frames(
                self.legacy, table, limit=limit, chunksize=chunksize,
                columns=columns, **sqlite_kwargs)
            return
        source = table
        if str(table).startswith("png_list"):
            source = self._labels().get(table, table)
        listed = ("*" if columns is None
                  else ", ".join(_ident(c) for c in columns) or "*")
        sql = f"SELECT {listed} FROM {_ident(source)}"
        if limit is not None:
            sql += f" LIMIT {max(int(limit), 0)}"
        reader = _reader_of(self._conn, sql, None, int(chunksize))
        yielded = False
        for batch in reader:
            yielded = True
            yield _exact_pandas(_upcast_half(_table_of([batch])),
                                split_blocks=True)
        if not yielded:
            yield reader.schema.empty_table().to_pandas()


#: float64 holds every integer up to this one; an ``object_key`` is larger
#: from well E12 on (:func:`spacr.ops_run_infra.integer_cell_key`).
_EXACT_IN_FLOAT = 2 ** 53


#: The columns that name one row of an object table, those it has: the key;
#: the plate and the merged source, which repeat it; the time point; and the
#: object class and the set of a crop.
_ONE_ROW = ("plate", "source_database", "object_type", "set_name", "object_key",
            "timeID", "timepoint")

#: ``(catalog, mtime, bytes, table)`` of the tables found without a shared key.
_UNIQUE_SEEN: set = set()


def _require_one_row(table: str, rows: int, keys: int) -> None:
    """Refuse to match rows by ``object_key`` where several rows share a key (item 1261).

    The one check of the lookups and joins on ``object_key``: a shared key
    gives a cell its neighbour's features or label, or multiplies rows.

    :param table: the table, for the message.
    :param rows: its rows.
    :param keys: their distinct keys (:data:`_ONE_ROW`).
    :raises StoreError: when ``keys`` is less than ``rows``.
    """
    if int(keys) >= int(rows):
        return
    raise StoreError(_message(
        "{table}: {rows} rows have only {keys} different object_key values, "
        "so rows cannot be matched by object_key. In an OPS project written "
        "by spaCR 1.6.0.0 or 1.6.0.1 the keys of wells from E12 on are "
        "rounded: run its ph_tables phase again with this version "
        "(ops_phases: ph_tables). That writes the keys again without "
        "measuring. Labels and predictions stored by object_key in such a "
        "well must then be made again.",
        table=table, rows=int(rows), keys=int(keys)))


def _require_unique_keys(table: str, frame) -> None:
    """:func:`_require_one_row` of a DataFrame's rows; one without ``object_key`` passes."""
    if "object_key" not in frame.columns or not len(frame):
        return
    names = [c for c in _ONE_ROW if c in frame.columns]
    held = frame.loc[frame["object_key"].notna(), names]
    _require_one_row(table, len(held), len(held) - int(held.duplicated().sum()))


def _exact_pandas(result, **options):
    """``result.to_pandas(**options)`` that rounds no 64-bit integer (item 1261).

    pandas holds an integer column with missing values as float64, where
    ``object_key`` values of wells from E12 on become their neighbours'. A
    64-bit column with missing values and a value beyond 2**53 is returned
    as pandas' nullable ``Int64`` (``UInt64``); every other column is what
    ``to_pandas`` gives.

    :param result: an Arrow table.
    :param options: passed to ``to_pandas``.
    """
    pa = _require("pyarrow")
    frame = result.to_pandas(**options)
    wide = {pa.int64(): "Int64", pa.uint64(): "UInt64"}
    for name, column in zip(result.schema.names, result.columns):
        if column.type not in wide or not column.null_count:
            continue
        ends = _require("pyarrow.compute").min_max(column).as_py()
        if ends["min"] is None or max(abs(ends["min"]), abs(
                ends["max"])) <= _EXACT_IN_FLOAT:
            continue
        import pandas as pd

        frame[name] = pd.array(column.to_pylist(), dtype=wide[column.type])
    return frame


def _exact_column(values):
    """A list of integers with gaps as pandas' ``Int64``; any other list as it is (item 1261).

    ``pandas.DataFrame`` turns such a list into float64, which rounds an
    ``object_key``.
    """
    import pandas as pd

    values = list(values)
    gaps = [v is None or v is pd.NA or (isinstance(v, float) and v != v)
            for v in values]
    if not any(gaps) or not all(
            gap or (isinstance(v, (int, np.integer))
                    and not isinstance(v, bool))
            for gap, v in zip(gaps, values)):
        return values
    return pd.array([None if gap else int(v)
                     for gap, v in zip(gaps, values)], dtype="Int64")


def _upcast_half(result):
    """``result`` with every float16 column cast to float32."""
    pa = _require("pyarrow")
    if not any(pa.types.is_float16(f.type) for f in result.schema):
        return result
    fields = [pa.field(f.name, pa.float32(), f.nullable, f.metadata)
              if pa.types.is_float16(f.type) else f for f in result.schema]
    return result.cast(pa.schema(fields, metadata=result.schema.metadata))


def _drop_tables(project, tables: Sequence[str], *, plate=None,
                 wells: Optional[Sequence[str]] = None) -> List[str]:
    """Remove ``tables`` from a store: their catalog rows, views and files.

    For a writer that rebuilds its tables on every run, so the rows of a
    well the new run does not write cannot survive from an older run, and
    a waiting manifest of a killed run cannot be registered later. Their
    key tables and row-major copies go too; other tables are untouched.

    :param project: the project folder.
    :param tables: the table names.
    :param plate: with ``wells``, remove only these wells of this plate
        (the ``plate=`` / ``well=`` partitions); the views of a table that
        keeps other wells are pointed at the files left.
    :param wells: the wells, or None for every well of every plate.
    :returns: the paths removed, relative to the project.
    """
    project = os.path.abspath(os.fspath(project))
    names = sorted({n for t in tables
                    for n in (t, _keys_name(t), _rows_name(t))})
    scoped = wells is not None
    chosen = sorted({str(w) for w in (wells or ())})
    if not names or (scoped and not chosen):
        return []
    if not os.path.isdir(project):
        return _drop_tables_locked(project, names, scoped, plate, chosen)
    with _register_lock(project):
        return _drop_tables_locked(project, names, scoped, plate, chosen)


def _drop_tables_locked(project: str, names: Sequence[str], scoped: bool,
                        plate, chosen: Sequence[str]) -> List[str]:
    """:func:`_drop_tables` under the register lock (item 1072).

    The waiting parts of another running writer stay, and with them the
    folders of these tables (item 1258).
    """
    removed: List[str] = []
    theirs: set = set()
    catalog = os.path.join(project, CATALOG)
    if os.path.isfile(catalog):
        conn = _connect(catalog)
        try:
            marks = ", ".join("?" for _ in names)
            where, params = f"table_name IN ({marks})", list(names)
            if scoped:
                where += (f" AND plate = ? AND well IN "
                          f"({', '.join('?' for _ in chosen)})")
                params += [str(plate), *chosen]
            conn.execute("BEGIN TRANSACTION")
            removed = [row[0] for row in conn.execute(
                f"SELECT path FROM spacr_files WHERE {where}",
                params).fetchall()]
            conn.execute(f"DELETE FROM spacr_files WHERE {where}", params)
            if scoped:
                left = {row[0] for row in conn.execute(
                    f"SELECT DISTINCT table_name FROM spacr_files WHERE "
                    f"table_name IN ({marks})", names).fetchall()}
                empty = [n for n in names if n not in left]
                if empty:
                    conn.execute(
                        f"DELETE FROM spacr_tables WHERE name IN "
                        f"({', '.join('?' for _ in empty)})", empty)
                _rebuild_views(conn, project, names)
            else:
                conn.execute(f"DELETE FROM spacr_tables WHERE name IN "
                             f"({marks})", names)
                for name in names:
                    conn.execute(f"DROP VIEW IF EXISTS {_ident(name)}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
    for path in sorted(glob.glob(os.path.join(glob.escape(project), _PENDING,
                                              "*.json"))):
        with builtins.open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("table") in names and (
                not scoped or (str(manifest.get("plate")) == str(plate)
                               and str(manifest.get("well")) in chosen)):
            if _part_owner(manifest, os.path.getmtime(path)) == "other":
                theirs.update(entry["path"] for entry in manifest["files"])
                continue
            removed.extend(entry["path"] for entry in manifest["files"])
            _remove(path)
    for rel in removed:
        if rel not in theirs:
            _remove(os.path.join(project, rel))
    if theirs:
        return removed
    for name in names:
        for top in ("tables", "rows"):
            if not scoped:
                _remove(os.path.join(project, top, name))
                continue
            plate_dir = os.path.join(project, top, name,
                                     f"plate={_encoded(plate)}")
            for well in chosen:
                _remove(os.path.join(plate_dir, f"well={_encoded(well)}"))
            for folder in (plate_dir, os.path.dirname(plate_dir)):
                if os.path.isdir(folder) and not os.listdir(folder):
                    os.rmdir(folder)
    return removed


def _dtype_family(column: str, channels: Sequence[str] = (), *,
                  literal_numbers: bool = False) -> str:
    """The column family of a measurement column, for reporting dtype evidence.

    The dtype map is per column (:func:`_stored_types`); the family only
    groups the evidence and the equivalence report. The name is split at
    ``_``; a leading object class (``cell``, ``nucleus``, ``cytoplasm``,
    ``pathogen``) becomes ``{compartment}``, a channel of ``channels``
    becomes ``{channel}`` and, unless ``literal_numbers``, a whole number
    becomes ``{n}``: so ``nucleus_gfp_percentile_95`` is
    ``{compartment}_{channel}_percentile_{n}``.

    :param column: the column name.
    :param channels: the run's channel names, any case.
    :param literal_numbers: keep whole numbers as they are.
    :returns: the family.
    """
    names = {str(c).lower() for c in channels}
    tokens = []
    for position, token in enumerate(str(column).lower().split("_")):
        if position == 0 and token in _COMPARTMENTS:
            tokens.append("{compartment}")
        elif token in names:
            tokens.append("{channel}")
        elif token.isdigit() and not literal_numbers:
            tokens.append("{n}")
        else:
            tokens.append(token)
    return "_".join(tokens)


def _dtype_map(path: Optional[str] = None) -> Dict[str, Any]:
    """A recorded dtype map, read once: ``{"columns": {column: entry}}``.

    Each entry names the dtype that column is stored in, the source dtype
    it was measured from and the evidence of the four criteria for it
    (``tools/measure_store_dtypes.py``). None reads the shipped map
    (:data:`_DTYPE_MAP_PATH`, looked up at the call).
    """
    return _read_dtype_map(os.path.abspath(path or _DTYPE_MAP_PATH))


@functools.lru_cache(maxsize=8)
def _read_dtype_map(path: str) -> Dict[str, Any]:
    """The dtype map at ``path``, parsed once."""
    with builtins.open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _fitted_dtype(dtype: str, kind: str, low, high) -> str:
    """``dtype``, or the next one up its ladder that holds ``[low, high]``.

    :param dtype: the recorded dtype.
    :param kind: ``"float"`` or ``"int"``.
    :param low: the column's smallest value, None when no statistics were
        written, NaN when every value is NaN.
    :param high: its largest.
    :returns: the dtype to store the column in.
    """
    if kind == "float":
        if dtype not in _FLOAT_LADDER or dtype == "float64":
            return dtype
        if low is None or high is None:
            return "float32" if dtype == "float16" else dtype
        if np.isnan(low) and np.isnan(high):
            return dtype
        limit = max(abs(float(low)), abs(float(high)))
        if not np.isfinite(limit):
            return "float32" if dtype == "float16" else dtype
        return _float_holding(dtype, limit)
    if low is None or high is None:
        return "int64"
    if np.isnan(low) and np.isnan(high):
        return dtype
    start = _INT_LADDER.index(dtype) if dtype in _INT_LADDER else 0
    for name in _INT_LADDER[start:]:
        info = np.iinfo(name)
        if info.min <= low and high <= info.max:
            return name
    return "int64"


def _column_ranges(meta) -> Dict[str, tuple]:
    """``column -> (min, max)`` over a Parquet file's row-group statistics.

    NaN is not counted; a column whose every value is NaN gives
    ``(nan, nan)`` and one without statistics ``(None, None)``.

    :param meta: a ``pyarrow.parquet.FileMetaData``.
    """
    ranges: Dict[str, tuple] = {}
    for group in range(meta.num_row_groups):
        row_group = meta.row_group(group)
        for index in range(row_group.num_columns):
            chunk = row_group.column(index)
            name = chunk.path_in_schema
            stats = chunk.statistics
            low, high = ranges.get(name, (np.nan, np.nan))
            if stats is None:
                ranges[name] = (None, None)
                continue
            if low is None:
                continue
            if stats.has_min_max:
                if not isinstance(stats.min, (int, float, np.number)):
                    continue
                low = float(np.fmin(low, float(stats.min)))
                high = float(np.fmax(high, float(stats.max)))
            ranges[name] = (low, high)
    return ranges


def _file_ranges(path, *, dtype_map: Optional[str] = None) -> Dict[str, tuple]:
    """``column -> (min, max[, evidence])`` of a Parquet file, with value evidence where it narrows.

    The ranges come from the row-group statistics (:func:`_column_ranges`);
    each float column the recorded dtype map would store narrower than the
    file holds it is then read, one column at a time, for the value
    evidence the per-part guard checks (:func:`_float_evidence`: rounding
    error against the SD, integers exact), so a streamed writer narrows by
    the values as a frame held whole does, not by the range alone.
    A float column holding an integer measurement (1.6.0.2,
    :func:`spacr.store_columns.integer_measurement`) is read too, so the
    writer can store it as a nullable integer.

    :param path: the Parquet file.
    :param dtype_map: the recorded dtype map; None is the shipped one.
    :returns: the ranges, as :class:`WellWriter` takes them.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    parquet = pq.ParquetFile(path)
    ranges = _column_ranges(parquet.metadata)
    recorded = _dtype_map(dtype_map).get("columns") or {}
    from .store_columns import integer_measurement

    for field in parquet.schema_arrow:
        entry = recorded.get(field.name)
        integer = (pa.types.is_floating(field.type)
                   and integer_measurement(field.name) is not None)
        if not integer and (
                not pa.types.is_floating(field.type) or not entry
                or entry.get("kind") != "float"
                or np.dtype(entry["dtype"]).itemsize
                >= np.dtype(field.type.to_pandas_dtype()).itemsize):
            continue
        low, high = ranges.get(field.name, (None, None))[:2]
        if low is None:
            continue
        values = parquet.read(columns=[field.name]).column(0)
        values = values.to_numpy().astype("float64")
        ranges[field.name] = (low, high, _float_evidence(values))
    return ranges


_FLOAT_LADDER = ("float16", "float32", "float64")


def _float_holding(dtype: str, limit: float) -> str:
    """``dtype``, or the first float up :data:`_FLOAT_LADDER` whose range holds ``limit`` (item 1201).

    Overflow is loss: a finite value beyond a float type's range would be
    stored as inf, so the type that holds it is chosen instead.

    :param dtype: the float type to start from.
    :param limit: the largest finite magnitude to hold.
    :returns: the type name.
    """
    start = _FLOAT_LADDER.index(dtype) if dtype in _FLOAT_LADDER else 0
    for name in _FLOAT_LADDER[start:]:
        if limit <= float(np.finfo(name).max):
            return name
    return "float64"


def _float_fits(name: str, low, high, evidence) -> Optional[str]:
    """Why the column's own values do not fit ``name``, or None when they do.

    The 16-bit criteria, on the values of THIS part: they fit the range, the
    largest rounding error is under 1 % of the column's standard deviation,
    integer-valued columns stay exact. NaN and inf are kept by the float
    types themselves.

    :param name: ``float16``, ``float32`` or ``float64``.
    :param low: the column's smallest value.
    :param high: its largest.
    :param evidence: :func:`_float_evidence`.
    """
    if name == "float64":
        return None
    limit = evidence.get("abs_max")
    if limit is None:
        limit = max(abs(float(low)), abs(float(high)))
    if limit > float(np.finfo(name).max):
        return "range"
    error = evidence["error"][name]
    if evidence["integral"] and error > 0:
        return "integers not exact"
    if error > 0.01 * evidence["sd"]:
        return "rounding error over 1 % of SD"
    return None


def _integer_start(name: str, kind: str, low, high, evidence) -> Optional[str]:
    """The integer type an integer measurement starts from, or None to type ``name`` as before (1.6.0.2).

    An integer measurement (:func:`spacr.store_columns.integer_measurement`)
    is stored as a nullable integer whether the source holds it as integers
    or, because some object has none, as floats with NaN: NaN becomes NULL.
    A float source qualifies only when its values are known to be whole
    and finite (``evidence["integral"]``), or when every value is NaN; a
    fractional value, an inf or a float column without value evidence keeps
    the float path, so nothing is refused at the write.

    :param name: the column.
    :param kind: ``"int"`` or ``"float"``, the source's kind.
    :param low: the column's smallest value (NaN when all NaN, None when
        unknown).
    :param high: its largest.
    :param evidence: :func:`_float_evidence` of a float column, or None.
    """
    from .store_columns import integer_measurement

    start = integer_measurement(name)
    if start is None:
        return None
    if kind == "int":
        return start
    if low is None or high is None:
        return None
    if np.isnan(low) and np.isnan(high):
        return start
    if not (np.isfinite(low) and np.isfinite(high)):
        return None
    if evidence is None or not evidence.get("integral"):
        return None
    return start


def _stored_types(schema, ranges, channels: Sequence[str] = (), *,
                  path: Optional[str] = None):
    """The Arrow type each numeric column of a table is stored in.

    PER COLUMN: the dtype the recorded map holds for that column name is only
    the STARTING choice (measured on one dataset, ``tools/measure_store_dtypes.py``),
    never wider than the column already is. A float is then checked against
    the part's own values (:func:`_float_fits`: range, rounding error under
    1 % of its SD, integers exact) and moved up float16, float32, float64
    until they fit; an integer moves up its ladder when the table's own
    range does not fit (:func:`_fitted_dtype`). Each move is reported with
    its reason in the part's ``promoted`` list. A column the
    map does not hold keeps its type; an integer column the map measured
    as floats takes the narrowest integer type its range fits, and a float
    column it measured as integers keeps its type. Readers get float16
    columns back as float32 (:meth:`Store.query`). Item 1201: an intensity
    statistic (:func:`spacr.store_columns.least_float`) starts at float32
    whatever the map recorded, because its values have no fixed upper
    bound, and no float is chosen whose range a finite value exceeds.
    1.6.0.2: an integer measurement
    (:data:`spacr.store_columns.INTEGER_MEASUREMENTS`) is stored as a
    nullable integer from its declared type up, whether the source holds it
    as integers or as whole floats with NaN (:func:`_integer_start`), so
    its type no longer depends on whether some object lacks a value.

    :param schema: the source table's Arrow schema.
    :param ranges: :func:`_column_ranges` of the source.
    :param channels: the run's channel names (unused; kept for callers).
    :param path: the dtype map; None is the shipped one.
    :returns: ``({column: pyarrow type}, promotions)``; each promotion
        names the column, the recorded dtype and the one used.
    """
    pa = _require("pyarrow")
    from .store_columns import least_float

    recorded = _dtype_map(path).get("columns") or {}
    types: Dict[str, Any] = {}
    promoted: List[Dict[str, Any]] = []
    for field in schema:
        if pa.types.is_floating(field.type):
            kind = "float"
        elif pa.types.is_integer(field.type):
            kind = "int"
        else:
            continue
        source = np.dtype(field.type.to_pandas_dtype()).name
        entry = recorded.get(field.name)
        chosen = source
        if entry and entry.get("kind") == kind:
            chosen = entry["dtype"]
        elif entry and kind == "int":
            chosen = _INT_LADDER[0]
        least = least_float(field.name) if kind == "float" else None
        if (least and chosen in _FLOAT_LADDER and _FLOAT_LADDER.index(chosen)
                < _FLOAT_LADDER.index(least)):
            chosen = least
        if np.dtype(chosen).itemsize > np.dtype(source).itemsize:
            chosen = source
        found = tuple(ranges.get(field.name, (None, None)))
        low, high = found[0], found[1]
        evidence = found[2] if len(found) > 2 else None
        integer = _integer_start(field.name, kind, low, high, evidence)
        if integer is not None:
            fitted = _fitted_dtype(integer, "int", low, high)
            if fitted != integer:
                promoted.append({"column": field.name, "recorded": integer,
                                 "stored": fitted, "reason": "range"})
            types[field.name] = pa.from_numpy_dtype(np.dtype(fitted))
            continue
        reason = None
        if (kind == "float" and chosen in _FLOAT_LADDER
                and evidence is not None and low is not None):
            fitted = chosen
            reason = _float_fits(fitted, low, high, evidence)
            first = reason
            while reason is not None and fitted != "float64":
                fitted = _FLOAT_LADDER[_FLOAT_LADDER.index(fitted) + 1]
                reason = _float_fits(fitted, low, high, evidence)
            reason = first
        else:
            fitted = _fitted_dtype(chosen, kind, low, high)
            if fitted != chosen:
                reason = "range"
        if fitted != chosen:
            promoted.append({"column": field.name, "recorded": chosen,
                             "stored": fitted, "reason": reason})
        types[field.name] = pa.from_numpy_dtype(np.dtype(fitted))
    return types, promoted


#: The sequence stamp of the edit log is two columns, ``seq_ns`` (int64
#: nanoseconds since the epoch, about 1.7e18, under the int64 maximum 9.2e18)
#: and ``seq_writer`` (int32), ordered lexicographically. A single
#: ``ns * 1000 + writer`` would be about 1.7e21 and overflow int64.
_EDIT_COLUMNS = (
    ("table", "string"), ("object_key", "int64"), ("timeID", "int64"),
    ("key", "string"), ("column", "string"), ("value_num", "float64"),
    ("value_text", "string"), ("op", "string"), ("seq_ns", "int64"),
    ("seq_writer", "int32"), ("author", "string"), ("source", "string"),
    ("session", "string"), ("run_id", "string"))

_EDIT_LAST: Dict[int, int] = {}


def _edit_schema():
    """The Arrow schema of one edit-log file (see :data:`_EDIT_COLUMNS`)."""
    pa = _require("pyarrow")
    return pa.schema([pa.field(name, getattr(pa, kind)())
                      for name, kind in _EDIT_COLUMNS])


def _edit_stamp(writer: int = 0) -> tuple:
    """The next ``(seq_ns, seq_writer)`` of ``writer``, strictly increasing.

    Order edits by ``seq_ns`` then ``seq_writer``; a later edit of one
    writer always sorts after its earlier ones, even when the clock stalls
    or steps back.
    """
    writer = int(writer)
    now = time.time_ns()
    last = _EDIT_LAST.get(writer, 0)
    stamp = now if now > last else last + 1
    _EDIT_LAST[writer] = stamp
    return stamp, writer


def _where_clause(where) -> tuple:
    """The SQL ``WHERE`` clause and its parameters, from a mapping or an SQL ``where`` string."""
    params: List[Any] = []
    if isinstance(where, Mapping):
        clauses = []
        for name, value in where.items():
            if value is None:
                clauses.append(f"{_ident(name)} IS NULL")
            elif isinstance(value, (list, tuple, set, np.ndarray)):
                values = list(value)
                clauses.append(f"{_ident(name)} IN (" + (", ".join(
                    "?" for _ in values) or "NULL") + ")")
                params.extend(_python(v) for v in values)
            else:
                clauses.append(f"{_ident(name)} = ?")
                params.append(_python(value))
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), params
    if where:
        return f" WHERE {where}", params
    return "", params


def _python(value):
    """A NumPy scalar as a Python one, for DuckDB parameters."""
    return value.item() if isinstance(value, np.generic) else value


def _table_of(batches):
    """One Arrow table from record batches."""
    pa = _require("pyarrow")
    return pa.Table.from_batches(batches)


class _ChunkReader:
    """A Zarr format 2 array read chunk by chunk with numcodecs, in threads.

    Used for the stores :func:`write_part` writes (zstd, no filters, C
    order); zarr's own reader is used for anything else.
    """

    def __init__(self, path, meta, threads):
        """Hold the array's metadata."""
        self.path = path
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value") or 0
        self.separator = meta.get("dimension_separator") or "."
        self.threads = max(1, int(threads or 4))
        self.codec = _require("numcodecs").Zstd()

    @classmethod
    def open(cls, path, threads):
        """The reader of ``path``, or None when the array is not plain zstd."""
        try:
            with builtins.open(os.path.join(path, ".zarray"),
                               encoding="utf-8") as handle:
                meta = json.load(handle)
        except (OSError, ValueError):
            return None
        compressor = meta.get("compressor") or {}
        if (meta.get("zarr_format") != 2 or meta.get("filters")
                or meta.get("order", "C") != "C"
                or compressor.get("id") != "zstd"
                or any(c != s for c, s in zip(meta["chunks"][1:],
                                              meta["shape"][1:]))):
            return None
        return cls(path, meta, threads)

    def _chunk(self, number: int) -> np.ndarray:
        """One decoded chunk."""
        name = self.separator.join([str(number)] + ["0"] * (len(self.shape) - 1))
        try:
            with builtins.open(os.path.join(self.path, name), "rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            return np.full(self.chunks, self.fill, dtype=self.dtype)
        return np.frombuffer(self.codec.decode(raw),
                             dtype=self.dtype).reshape(self.chunks)

    def __getitem__(self, span: slice) -> np.ndarray:
        """Rows ``span.start`` to ``span.stop``."""
        from concurrent.futures import ThreadPoolExecutor

        size = self.chunks[0]
        first, last = span.start // size, (span.stop - 1) // size
        numbers = list(range(first, last + 1))
        if len(numbers) > 1:
            with ThreadPoolExecutor(min(self.threads, len(numbers))) as pool:
                blocks = list(pool.map(self._chunk, numbers))
        else:
            blocks = [self._chunk(numbers[0])]
        whole = np.concatenate(blocks) if len(blocks) > 1 else blocks[0]
        return whole[span.start - first * size:span.stop - first * size]


def _read_rows(array, indices: np.ndarray) -> np.ndarray:
    """``array[indices]`` reading each needed chunk span once."""
    out = np.empty((len(indices),) + tuple(array.shape[1:]), dtype=array.dtype)
    if not len(indices):
        return out
    chunk = int(array.chunks[0])
    order = np.argsort(indices, kind="stable")
    wanted = indices[order]
    chunk_of = wanted // chunk
    spans = np.split(np.arange(len(wanted)),
                     np.flatnonzero(np.diff(chunk_of) > 1) + 1)
    for span in spans:
        lo = int(chunk_of[span[0]]) * chunk
        hi = min(int(array.shape[0]), (int(chunk_of[span[-1]]) + 1) * chunk)
        block = np.asarray(array[lo:hi])
        out[order[span]] = block[wanted[span] - lo]
    return out


def _sqlite_tables(path: str) -> List[str]:
    """The table names of a SQLite file."""
    return _legacy_sqlite_tables(path)


def _sqlite_arrow(path: str, table: str):
    """One SQLite table as an Arrow table, when DuckDB's reader is absent."""
    import sqlite3

    pa = _require("pyarrow")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True,
                         timeout=30) as conn:
        cursor = conn.execute(f"SELECT * FROM {_ident(table)}")
        names = [c[0] for c in cursor.description]
        rows = cursor.fetchall()
    return pa.table({name: [row[i] for row in rows]
                     for i, name in enumerate(names)})


def open(project, *, threads: Optional[int] = None,
         verify: str = "quick", timeout: Optional[float] = None) -> Store:
    """Open a spaCR store, or an older SQLite project, for reading.

    :param project: a project folder with ``spacr.duckdb``, that file
        itself, or a folder or file holding ``measurements.db``.
    :param threads: DuckDB threads; None leaves DuckDB's default.
    :param verify: ``"quick"`` (sizes and mtimes), ``"full"`` (sha256) or
        ``"none"``.
    :param timeout: seconds an older SQLite file's readers wait for a lock
        another program holds (as :func:`spacr.database_concurrency.connect`
        waits); None keeps thirty.
    :returns: the :class:`Store`.
    :raises StoreError: when there is nothing to open, or a registered file
        changed.
    """
    from .measurement_store import store_folder

    project = store_folder(project) or project
    if os.path.basename(os.fspath(project)) == CATALOG:
        project = os.path.dirname(os.path.abspath(os.fspath(project)))
    return Store(project, threads=threads, verify=verify, timeout=timeout)



#: Suffixes of a DuckDB measurement copy.
_LEGACY_DUCKDB_SUFFIXES: tuple[str, ...] = (".duckdb", ".ddb")

#: Suffix of a Parquet-folder measurement copy.
_LEGACY_PARQUET_SUFFIX = ".parquetdb"


def _legacy_kind(path: Any) -> str:
    """Which older format a path holds: ``'parquet'``, ``'duckdb'`` or
    ``'sqlite'``.

    :param path: a file or folder path.
    :returns: the format name; anything that is neither a ``.parquetdb``
        folder nor a ``.duckdb``/``.ddb`` file is SQLite.
    """
    text = os.fspath(path).rstrip("/\\")
    suffix = os.path.splitext(text)[1].lower()
    if suffix == _LEGACY_PARQUET_SUFFIX:
        return "parquet"
    if (suffix in _LEGACY_DUCKDB_SUFFIXES and os.path.basename(text) != CATALOG
            and not os.path.isdir(text)):
        return "duckdb"
    return "sqlite"


def _legacy_is_sqlite(store) -> bool:
    """Whether an open :class:`spacr.store.Store` reads an older SQLite file.

    :param store: the store.
    :returns: True for a SQLite file, False for a store project or another
        older format.
    """
    return store.legacy is not None and _legacy_kind(store.legacy) == "sqlite"


def _legacy_sqlite_connection(path: Any, *, read_only: bool = True,
                              timeout: Optional[float] = None):
    """Open a SQLite file the way spaCR reads and writes measurements.

    Inside an atomic write packet for the same file, the packet's own
    connection is returned, so the caller sees its uncommitted rows.

    :param path: the SQLite file.
    :param read_only: open through ``file:...?mode=ro``.
    :param timeout: seconds a reader waits for a lock, as
        :func:`spacr.database_concurrency.connect` waits; None keeps its
        default of thirty.
    :returns: a :class:`sqlite3.Connection`.
    """
    import sqlite3

    from .database_concurrency import _inside_write_packet, connect

    if read_only:
        if timeout is None:
            return connect(path, readonly=True)
        return connect(path, readonly=True, timeout=timeout)
    if _inside_write_packet(path):
        return connect(path)
    return sqlite3.connect(path, timeout=30)


@contextmanager
def _legacy_reading(path: str, timeout: Optional[float] = None):
    """A read-only connection, closed afterwards unless a write packet owns it."""
    from .database_concurrency import _inside_write_packet

    conn = _legacy_sqlite_connection(path, read_only=True, timeout=timeout)
    try:
        yield conn
    finally:
        if not _inside_write_packet(path):
            conn.close()


def _legacy_quoted(name: str) -> str:
    """A SQLite identifier in double quotes."""
    return '"' + str(name).replace('"', '""') + '"'


def _legacy_sqlite_tables(path: str,
                          timeout: Optional[float] = None) -> List[str]:
    """The table names of a SQLite file, without SQLite's own tables.

    :param path: the SQLite file.
    :param timeout: seconds to wait for a lock; None keeps the default.
    :returns: the names, sorted.
    """
    with _legacy_reading(path, timeout) as conn:
        return [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name "
            "NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]


def _legacy_sqlite_columns(path: str, table: str) -> List[tuple[str, str]]:
    """The columns of one SQLite table, with their declared types.

    :param path: the SQLite file.
    :param table: the table.
    :returns: ``(name, declared type)`` pairs in stored order.
    """
    with _legacy_reading(path) as conn:
        return [(str(row[1]), str(row[2] or "")) for row in conn.execute(
            f"PRAGMA table_info({_legacy_quoted(table)})").fetchall()]


def _legacy_sqlite_frames(path: str, table: str, *, limit: Optional[int] = None,
                  chunksize: int = 100_000,
                  columns: Optional[Sequence[str]] = None,
                  **kwargs) -> Iterator[Any]:
    """One SQLite table in pandas frames, with SQLite's own value types.

    :param path: the SQLite file.
    :param table: the table.
    :param limit: read at most this many rows; None reads every row.
    :param chunksize: rows per frame.
    :param columns: read only these columns, in this order; None reads all.
    :param kwargs: passed to :func:`pandas.read_sql_query`.
    :returns: an iterator yielding at least one frame.
    """
    import pandas as pd

    quoted = _legacy_quoted(table)
    listed = ("*" if not columns
              else ", ".join(_legacy_quoted(c) for c in columns))
    query = f"SELECT {listed} FROM {quoted}"
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    with _legacy_reading(path) as conn:
        yielded = False
        for chunk in pd.read_sql_query(query, conn, chunksize=chunksize,
                                       **kwargs):
            yielded = True
            yield chunk
        if not yielded:
            yield pd.read_sql_query(f"SELECT {listed} FROM {quoted} LIMIT 0",
                                    conn, **kwargs)


def _legacy_parquet_tables(folder: str) -> List[str]:
    """The tables of a ``.parquetdb`` folder that hold at least one part.

    A folder is read as an escaped table name only when it is exactly the
    Windows spelling of a name Windows forbids.

    :param folder: the ``.parquetdb`` folder.
    :returns: the names, sorted.
    """
    from .tabular import (_parquet_parts, _parquet_table_name,
                          _parquet_verbatim_folder)

    if not os.path.isdir(folder):
        return []
    names = set()
    for entry in os.listdir(folder):
        table = _parquet_table_name(entry)
        if (table != entry and not _parquet_verbatim_folder(folder, table)
                and _parquet_parts(folder, table)):
            names.add(table)
        elif _parquet_parts(folder, entry):
            names.add(entry)
    return sorted(names)


def _legacy_attach(store) -> bool:
    """Give an open store the views of a ``.duckdb`` file or a ``.parquetdb``
    folder.

    :param store: the :class:`spacr.store.Store` being refreshed.
    :returns: True when ``store.project`` is one of those formats (attached,
        or absent and so empty), False for SQLite, which the store attaches
        itself.
    """
    path = store.project
    found = _legacy_kind(path)
    if found == "sqlite":
        return False
    store.legacy = path
    names: List[str] = []
    if found == "parquet":
        from .tabular import _parquet_parts

        names = _legacy_parquet_tables(path)
        store._conn = _connect(threads=store.threads)
        for name in names:
            files = ", ".join(_literal(part)
                              for part in _parquet_parts(path, name))
            store._conn.execute(
                f"CREATE VIEW {_ident(name)} AS SELECT * FROM "
                f"read_parquet([{files}], union_by_name = true)")
    else:
        store._conn = _connect(threads=store.threads)
    if found == "duckdb" and os.path.isfile(path):
        store._conn.execute(f"ATTACH {_literal(path)} AS legacy (READ_ONLY)")
        names = sorted(row[0] for row in store._conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = 'legacy' AND table_schema = 'main' "
            "AND table_type = 'BASE TABLE'").fetchall())
        for name in names:
            store._conn.execute(
                f"CREATE VIEW {_ident(name)} AS SELECT * FROM "
                f"legacy.{_ident(name)}")
    store._tables = {name: {"sort_by": [], "key_columns": []}
                     for name in names}
    return True



#: The folder of the edit log in a store project (unified-store step S5).
#:
#: Annotations, verdicts, exclusions, condition labels, hit promotions, UMAP
#: lasso labels and Database Browser cell edits are rows appended to
#: ``edits/<kind>/edit-<seq_ns>-<uuid>.parquet``; a GUI click is one fsynced
#: JSON line in ``edits/_journal/<kind>/<session>-<pid>.jsonl`` until its
#: journal is folded. Nothing is updated in place. The views ``spacr_edits``
#: (every row), ``labels_latest`` (the latest ``set`` of each cell) and
#: ``<table>_labeled`` (the table with its resolved label columns and its
#: active score tables) resolve them. An older ``measurements.db`` keeps its
#: in-place columns: there the same calls write SQLite, so a legacy project
#: shows the same labels after the same clicks it always did.
EDITS = "edits"

#: Edits a journal holds before it is folded into one Parquet edit file.
FOLD_EVERY = 500

_JOURNALS = "_journal"
_TRAINING = "_training"
_BOOKKEEPING = "_bookkeeping"
_DECLARED = "columns.jsonl"
_TRANSACTIONS = "_tx"
_TX_FILE = re.compile(r"\.tx([0-9a-f]{32})\.parquet$")
_TX_SEQ = "_spacr_seq"
_TX_KEY = "key.json"
_EDIT_LOCK = ".spacr-edit.lock"
_KIND = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

#: SQLite column types and the DuckDB types the labelled views cast to.
_LABEL_TYPES = {"INTEGER": "BIGINT", "REAL": "DOUBLE", "TEXT": "VARCHAR",
                "NUMERIC": "DOUBLE", "BOOLEAN": "BIGINT", "": None}

#: SQLite's spellings of a table's implicit row id. On an older
#: ``measurements.db`` a ``key_column`` of one of these addresses rows by row
#: id (when the table declares no column of that name).
_ROWIDS = ("_rowid_", "oid", "rowid")


def _legacy_ident(name: str, table_columns: Sequence[str] = ()) -> str:
    """``name`` quoted, or bare when it is a row id the table does not shadow."""
    taken = {str(c).lower() for c in table_columns}
    if str(name).lower() in _ROWIDS and str(name).lower() not in taken:
        return str(name)
    return _legacy_quoted(name)


#: The name older readers use for the crop index; a view of ``crop_index`` (item 1084).
CROP_ALIAS = "ssCell_Crops"

#: ONE NAME, ONE KEY, ONE TYPE in every table (item 1148, schema 1154):
#: ``object_key`` is the integer that names one object (row, column,
#: field and label, :func:`spacr.ops_run_infra.integer_cell_key`) in every
#: object table and in ``crop_index`` -- the key tables join on;
#: ``object_id`` is the integer OPS sequencing object id wherever it occurs
#: (null when an object has none, as every Measure crop);
#: ``crop_key`` is the text key of one crop (``crop_index`` and crop sets
#: only; it was ``object_id`` there before 1154); ``field`` is the field
#: number, an INTEGER, in every table (``fieldID`` stays the text label
#: ``'f<n>'`` of the Measure name grammar, not a key).
CANONICAL_KEYS = {"object_key": "BIGINT", "object_id": "BIGINT",
                  "crop_key": "VARCHAR", "field": "INTEGER"}

#: The view of every cell with its nucleus (and cytoplasm) features in one
#: row, joined 1:1 on plate, field and ``object_key`` (item 1148;
#: :meth:`Store._object_join`). Read it with :meth:`Store.cell_nucleus`
#: (``store.open(project).cell_nucleus()``) or in SQL as ``cell_nucleus``.
OBJECT_JOIN = "cell_nucleus"

#: DuckDB integer types a ``field`` column is read as INTEGER from (item 1148).
_OTHER_INTEGERS = frozenset({"TINYINT", "SMALLINT", "BIGINT", "HUGEINT", "UTINYINT",
                             "USMALLINT", "UINTEGER", "UBIGINT"})


def _object_key_column(data):
    """The BIGINT ``object_key`` of each row (item 1148): ``integer_cell_key`` of row, column, field and label.

    Null where a part of the key is missing or out of the key's range, so
    an object is never given another object's key.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")

    def numbers(name):
        """The integer in each value of one column, null where it has none."""
        column = data.column(name)
        if pa.types.is_integer(column.type):
            return column.to_pandas().to_numpy(dtype=float, na_value=np.nan)
        found = pc.struct_field(pc.extract_regex(pc.cast(column, pa.string()),
                                                 r"(?P<n>[0-9]+)"), [0])
        return pc.cast(found, pa.float64()).to_pandas().to_numpy(dtype=float, na_value=np.nan)

    row, column = numbers("rowID"), numbers("columnID")
    field, label = numbers("field"), numbers("object_label")
    ok = (np.isfinite(row) & np.isfinite(column) & np.isfinite(field) & np.isfinite(label)
          & (row >= 0) & (row < 64) & (column >= 0) & (column < 100)
          & (field >= 0) & (field < 2 ** 24) & (label >= 0) & (label < 2 ** 20))
    keys = np.zeros(len(row), dtype=np.int64)
    if ok.any():
        r, c = row[ok].astype(np.int64), column[ok].astype(np.int64)
        keys[ok] = ((r * 100 + c) * 2 ** 24 + field[ok].astype(np.int64)) * 2 ** 20 \
            + label[ok].astype(np.int64)
    return pa.array(keys, pa.int64(), mask=~ok)


def _derived_column(name: str, data):
    """The writer's own value of a column it derives (item 1148), or None.

    ``field`` from ``fieldID`` and ``object_key`` from ``rowID``,
    ``columnID``, ``field`` and ``object_label``; None when ``name`` is not
    one of :data:`_WRITER_DERIVED` or ``data`` lacks its sources. The one
    implementation :meth:`WellWriter.append` and the additive schema
    backfill (:func:`_conformed_part`, item 1170) use.
    """
    names = set(data.column_names)
    if name == "field" and "fieldID" in names:
        return _field_numbers(data.column("fieldID"))
    if name == "object_key" and {"rowID", "columnID", "field",
                                 "object_label"} <= names:
        return _object_key_column(data)
    return None


def _field_numbers(field_ids):
    """The INTEGER ``field`` of a ``fieldID`` column (``'f3'`` -> 3; null when it holds no number), item 1148."""
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    text = pc.cast(field_ids, pa.string())
    digits = pc.extract_regex(text, r"(?P<n>[0-9]+)")
    numbers = pc.struct_field(digits, [0])
    return pc.cast(numbers, pa.int32())


def _canonical_select(name: str, columns: Mapping[str, str], source: str) -> Optional[str]:
    """The SELECT that reads table ``name`` under :data:`CANONICAL_KEYS`, or None when it already does.

    :param name: the table name.
    :param columns: its columns and their DuckDB types, upper case.
    :param source: the SQL source of its parts (``read_parquet(...)``).
    """
    view = source
    field_sql = ("TRY_CAST(regexp_extract(CAST(\"fieldID\" AS VARCHAR), '([0-9]+)', 1) "
                 "AS INTEGER)")
    replace, extra = [], []
    number = ("TRY_CAST(regexp_extract(CAST({0} AS VARCHAR), '([0-9]+)', 1) AS BIGINT)")
    if ("object_label" in columns and {"rowID", "columnID"} <= set(columns)
            and ("field" in columns or "fieldID" in columns)):
        field_value = (f"COALESCE(TRY_CAST(\"field\" AS BIGINT), {number.format(chr(34) + 'fieldID' + chr(34))})"
                       if "field" in columns and "fieldID" in columns
                       else "TRY_CAST(\"field\" AS BIGINT)" if "field" in columns
                       else number.format('"fieldID"'))
        computed = (f"(({number.format(chr(34) + 'rowID' + chr(34))} * 100 + "
                    f"{number.format(chr(34) + 'columnID' + chr(34))}) * 16777216 + {field_value})"
                    f" * 1048576 + TRY_CAST(\"object_label\" AS BIGINT)")
        if "object_key" not in columns:
            extra.append(f"CAST({computed} AS BIGINT) AS \"object_key\"")
        elif columns["object_key"] != "BIGINT":
            replace.append(f"COALESCE(TRY_CAST(\"object_key\" AS BIGINT), {computed}) AS \"object_key\"")
    if "fieldID" in columns and "field" not in columns:
        extra.append(f"{field_sql} AS \"field\"")
    elif "fieldID" in columns and columns["field"] != "INTEGER":
        replace.append(f"COALESCE(TRY_CAST(\"field\" AS INTEGER), {field_sql}) AS \"field\"")
    elif "field" in columns and columns["field"] in _OTHER_INTEGERS:
        replace.append("TRY_CAST(\"field\" AS INTEGER) AS \"field\"")
    if name in ("crop_index", "crop_sets"):
        old_id = "object_id" in columns and columns["object_id"] != "BIGINT"
        if old_id or "ops_object_id" in columns or "crop_key" not in columns:
            text = ("CASE WHEN TRY_CAST(\"object_id\" AS BIGINT) IS NULL "
                    "THEN CAST(\"object_id\" AS VARCHAR) END") if "object_id" in columns else "NULL"
            crop_key = (f"COALESCE(\"crop_key\", {text})" if "crop_key" in columns else text)
            number = ("TRY_CAST(\"object_id\" AS BIGINT)" if "object_id" in columns else "NULL")
            if "ops_object_id" in columns:
                number = f"COALESCE({number}, TRY_CAST(\"ops_object_id\" AS BIGINT))"
            excluded = [c for c in ("object_id", "ops_object_id", "crop_key") if c in columns]
            key = None
            if {"well", "field", "object_label"} <= set(columns):
                letters = "regexp_extract(\"well\", '^([A-Za-z]+)', 1)"
                row = (f"(CASE WHEN length({letters}) = 1 THEN ascii(upper({letters})) - 64 "
                       f"WHEN length({letters}) = 2 THEN (ascii(upper({letters}[1])) - 64) * 26 "
                       f"+ ascii(upper({letters}[2])) - 64 END)")
                col = "TRY_CAST(regexp_extract(\"well\", '([0-9]+)$', 1) AS BIGINT)"
                key = (f"((({row} * 100 + {col}) * 16777216 + TRY_CAST(\"field\" AS BIGINT))"
                       f" * 1048576 + TRY_CAST(\"object_label\" AS BIGINT))")
            if "object_key" in columns:
                excluded.append("object_key")
                key = f"COALESCE(\"object_key\", {key})" if key else "\"object_key\""
            select = (f"SELECT * EXCLUDE ({', '.join(_ident(c) for c in excluded)})"
                      if excluded else "SELECT *")
            if replace:
                select += f" REPLACE ({', '.join(replace)})"
                replace = []
            cols = [f"{crop_key} AS \"crop_key\"", f"CAST({number} AS BIGINT) AS \"object_id\""]
            if key is not None:
                cols.append(f"CAST({key} AS BIGINT) AS \"object_key\"")
            return f"{select}, {', '.join(cols + extra)} FROM {view}"
    if not replace and not extra:
        return None
    select = "SELECT *" + (f" REPLACE ({', '.join(replace)})" if replace else "")
    return f"{select}{''.join(', ' + e for e in extra)} FROM {view}"


#: The cell of an edit: which row of which table, and which column.
_CELL = ("table", "object_key", "timeID", "key", "column")


def _identity(table: str) -> Optional[str]:
    """The text column that identifies a row of ``table``, or None.

    Crop tables (``png_list``, ``png_list_2``, ...) are keyed by
    ``png_path``, ``ssCell_Crops`` by ``object_id``; object tables by
    ``object_key`` and ``timeID``, which is what None means.
    """
    if table == "ssCell_Crops":
        return "object_id"
    if str(table).startswith("png_list"):
        return "png_path"
    return None


def _writer_id() -> int:
    """This process's writer number in the edit stamp."""
    return os.getpid() & 0x7FFFFFFF


def _edit_target(project) -> tuple:
    """``("store", folder)`` or ``("legacy", sqlite file)`` for ``project``.

    A ``measurements.db`` path whose folder is a store project (step S4,
    :func:`spacr.measurement_store.store_folder`) is that store, so an edit
    never lands in a stray SQLite file beside the project's store.

    :raises StoreError: for a path that is neither, or an older DuckDB or
        Parquet-folder copy, which takes no edits.
    """
    text = os.fspath(project)
    if not text:
        raise StoreError(_message("no project was given for these edits"))
    path = os.path.abspath(os.path.expanduser(text))
    from .measurement_store import store_folder

    folder = store_folder(path)
    if folder is not None:
        return "store", folder
    if os.path.isfile(path):
        if _legacy_kind(path) != "sqlite" or os.path.basename(path) == CATALOG:
            raise StoreError(_message(
                "{path} is not a project that takes edits", path=path))
        return "legacy", path
    if os.path.isfile(os.path.join(path, CATALOG)):
        return "store", path
    for name in _LEGACY_NAMES:
        found = os.path.join(path, name)
        if os.path.isfile(found):
            return "legacy", found
    raise StoreError(_message(
        "{path} has neither {catalog} nor measurements.db", path=path,
        catalog=CATALOG))


def _missing(value) -> bool:
    """Whether ``value`` is None or a float NaN."""
    if value is None:
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def _edit_value(value) -> tuple:
    """``(op, value_num, value_text)`` of one edited value."""
    value = _python(value)
    if _missing(value):
        return "clear", None, None
    if isinstance(value, bool):
        return "set", float(value), None
    if isinstance(value, (int, float)):
        return "set", float(value), None
    return "set", None, str(value)


def _records(rows, *, table, columns, column) -> List[tuple]:
    """``(table, identity, {column: value})`` of each row.

    :param rows: a DataFrame or an iterable of mappings. Each carries its
        identity (``key``, or ``object_key`` and optionally ``timeID``),
        optionally ``table``, and either ``column`` and ``value`` or the
        ``columns`` named.
    :param table: the table of rows that name none.
    :param columns: the value columns of wide rows; None for long rows.
    :param column: the column of long rows that name none.
    """
    import pandas as pd

    if isinstance(rows, pd.DataFrame):
        items = rows.to_dict("records")
    elif isinstance(rows, Mapping):
        items = [rows]
    else:
        items = list(rows)
    out = []
    for item in items:
        name = item.get("table", table)
        if not name:
            raise StoreError(_message("an edit names no table"))
        identity = {}
        for field in ("key", "object_key", "timeID"):
            if field in item and not _missing(item[field]):
                identity[field] = _python(item[field])
        if columns is None:
            target = item.get("column", column)
            if not target:
                raise StoreError(_message("an edit names no column"))
            values = {str(target): _python(item.get("value"))}
        else:
            values = {str(c): _python(item[c]) for c in columns if c in item}
        if values:
            out.append((str(name), identity, values))
    return out


def _guard_sql(column: str, guard) -> str:
    """The SQL condition of ``guard`` on ``column``, or ``""``."""
    quoted = _legacy_quoted(column)
    if guard is None:
        return ""
    if guard == "unset":
        return f"{quoted} IS NULL"
    kind, bound = guard
    bound = float(bound)
    bound = int(bound) if bound.is_integer() else bound
    if kind == "above":
        return f"{quoted} > {bound}"
    if kind == "unset_or_above":
        return f"({quoted} IS NULL OR {quoted} > {bound})"
    raise StoreError(_message("unknown edit guard {guard}", guard=guard))


def _guard_passes(current, guard) -> bool:
    """Whether a cell holding ``current`` may be written under ``guard``."""
    if guard is None:
        return True
    if guard == "unset":
        return _missing(current)
    kind, bound = guard
    if kind == "above":
        return not _missing(current) and float(current) > float(bound)
    if kind == "unset_or_above":
        return _missing(current) or float(current) > float(bound)
    raise StoreError(_message("unknown edit guard {guard}", guard=guard))


def _sql_type(values) -> str:
    """The SQLite type a new column takes for ``values``."""
    present = [v for v in values if not _missing(v)]
    if present and all(isinstance(v, (bool, int)) for v in present):
        return "INTEGER"
    if present and all(isinstance(v, (bool, int, float)) for v in present):
        return "REAL"
    if present:
        return "TEXT"
    return "INTEGER"


def _legacy_connection(path: str, *, readonly: bool = False,
                       timeout: float = 30.0):
    """A configured connection to a legacy file, for the edit log's writes."""
    from .database_concurrency import connect

    return connect(path, readonly=readonly, timeout=timeout)


def _legacy_columns(conn, table: str) -> List[str]:
    """The column names of one SQLite table, empty when it is absent."""
    return [row[1] for row in conn.execute(
        f"PRAGMA table_info({_legacy_quoted(table)})").fetchall()]


def _legacy_add_columns(conn, table: str, present: List[str],
                        types: Mapping[str, str], names, *,
                        quoted: bool = True) -> List[str]:
    """``ALTER TABLE ... ADD COLUMN`` for each of ``names`` not present.

    SQLite keeps the statement's text in the schema, so ``quoted`` says
    whether the names are written in double quotes (or bare, as some
    writers always added them).
    """
    added = []
    for name in names:
        if name in present:
            continue
        kind = types.get(name, "INTEGER")
        suffix = f" {kind}" if kind else ""
        spelled = _legacy_quoted(name) if quoted else str(name)
        conn.execute(f"ALTER TABLE {_legacy_quoted(table) if quoted else table}"
                     f" ADD COLUMN {spelled}{suffix}")
        present.append(name)
        added.append(name)
    return added


def _record_shape(record) -> tuple:
    """What records written by one statement share."""
    return record[0], tuple(record[2]), tuple(sorted(record[1]))


def _legacy_apply(conn, records, *, guard, every_row: bool,
                  key_column: Optional[str], types: Mapping[str, str],
                  upsert: bool, create: bool = True) -> int:
    """Write ``records`` into an open SQLite transaction; rows changed.

    With ``create`` a missing column is added first (and clearing one that
    does not exist does nothing); without it SQLite's own ``no such
    column`` is raised and the transaction rolls back.
    """
    present: Dict[str, List[str]] = {}
    changed = 0
    index = 0
    while index < len(records):
        table, identity, values = records[index]
        end = index + 1
        while end < len(records) and (_record_shape(records[end])
                                      == _record_shape(records[index])):
            end += 1
        batch = records[index:end]
        index = end
        if table not in present:
            present[table] = _legacy_columns(conn, table)
        columns = present[table]
        if not columns:
            continue
        names = list(values)
        if create and all(_missing(vals[n]) for _t, _i, vals in batch
                          for n in names):
            names = [n for n in names if n in columns]
            if not names:
                continue
            values = {n: None for n in names}
            batch = [(t, i, {n: v[n] for n in names}) for t, i, v in batch]
        if upsert:
            for _t, ident, vals in batch:
                for name, value in vals.items():
                    changed += conn.execute(
                        f"INSERT OR REPLACE INTO {_legacy_quoted(table)} "
                        f"({_legacy_quoted(key_column)}, "
                        f"{_legacy_quoted(name)}) VALUES (?, ?)",
                        (ident.get("key"), value)).rowcount
            continue
        wanted = {name: types[name] if name in types else _sql_type(
            [vals[name] for _t, _i, vals in batch]) for name in names}
        if create:
            _legacy_add_columns(conn, table, columns, wanted, names)
        sql = (f"UPDATE {_legacy_quoted(table)} SET "
               + ", ".join(f"{_legacy_quoted(n)} = ?" for n in names))
        every = not identity
        if every and not every_row:
            raise StoreError(_message(
                "an edit of {table} names no row; pass every_row=True to "
                "edit every row", table=table))
        conditions = []
        if not every:
            if "key" in identity:
                ident = [key_column or _identity(table) or "object_key"]
            else:
                ident = ["object_key"] + (["timeID"] if "timeID" in identity
                                          else [])
            conditions.extend(f"{_legacy_ident(c, columns)} = ?"
                              for c in ident)
        conditions.extend(c for c in (_guard_sql(n, guard) for n in names) if c)
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        params = []
        for _t, ident, vals in batch:
            row = [vals[n] for n in names]
            if not every:
                row += ([ident["key"]] if "key" in ident else
                        [ident["object_key"]] + ([ident["timeID"]]
                                                 if "timeID" in ident else []))
            params.append(tuple(row))
        if every:
            for row in params:
                changed += conn.execute(sql, row).rowcount
        else:
            changed += conn.executemany(sql, params).rowcount
    return changed


def _legacy_edit(path: str, records, *, guard, every_row, key_column, types,
                 upsert, timeout, create=True) -> int:
    """:func:`edit` on an older ``measurements.db``: in place, one transaction."""
    from .database_concurrency import transaction

    conn = _legacy_connection(path, timeout=timeout)
    try:
        with transaction(conn):
            return _legacy_apply(conn, records, guard=guard,
                                 every_row=every_row, key_column=key_column,
                                 types=types, upsert=upsert, create=create)
    finally:
        conn.close()


def _edit_folder(project: str, *parts: str) -> str:
    """A folder of the edit log, made when missing."""
    folder = os.path.join(project, EDITS, *parts)
    os.makedirs(folder, exist_ok=True)
    return folder


def _edit_rows(records, *, kind, author, source, session,
               run_id) -> List[Dict[str, Any]]:
    """The edit-log rows of ``records``, each with its own stamp.

    A record with no identity becomes an every-row edit of its column.
    """
    writer = _writer_id()
    rows = []
    for table, identity, values in records:
        for name, value in values.items():
            op, number, text = _edit_value(value)
            seq_ns, seq_writer = _edit_stamp(writer)
            key = identity.get("key")
            rows.append({
                "table": table,
                "object_key": identity.get("object_key"),
                "timeID": identity.get("timeID"),
                "key": None if key is None else str(key),
                "column": name, "value_num": number, "value_text": text,
                "op": op, "seq_ns": seq_ns, "seq_writer": seq_writer,
                "author": None if author is None else str(author),
                "source": str(source),
                "session": None if session is None else str(session),
                "run_id": None if run_id is None else str(run_id),
                "kind": str(kind)})
    return rows


def _publish_edit_file(project: str, kind: str, rows, *,
                       stem: str = "edit",
                       tx: Optional[str] = None) -> Optional[str]:
    """Write edit rows as one Parquet file of ``kind``, atomically.

    With ``tx`` the file belongs to that :func:`transaction` and stays
    invisible until the transaction's commit marker is written.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    if not len(rows):
        return None
    schema = _edit_schema()
    data = pa.table({name: pa.array([r.get(name) for r in rows],
                                    schema.field(name).type)
                     for name in schema.names}, schema=schema)
    folder = _edit_folder(project, kind)
    first = int(min(r["seq_ns"] for r in rows))
    final = os.path.join(folder, f"{stem}-{first:020d}-{uuid.uuid4().hex}"
                                 f"{_tx_suffix(tx)}.parquet")
    temporary = final + ".tmp"
    pq.write_table(data, temporary, compression="zstd")
    _fsync(temporary)
    os.replace(temporary, final)
    return final


def _tx_suffix(tx: Optional[str]) -> str:
    """The part of a file name that ties it to transaction ``tx``."""
    return "" if tx is None else f".tx{tx}"


def _committed(project: str) -> set:
    """The ids of the transactions whose commit marker is written."""
    folder = os.path.join(project, EDITS, _TRANSACTIONS)
    try:
        names = os.listdir(folder)
    except OSError:
        return set()
    return {n[:-len(".done")] for n in names if n.endswith(".done")}


def _visible(paths: Sequence[str], committed: set) -> List[str]:
    """``paths`` without the files of transactions that never committed."""
    out = []
    for path in paths:
        found = _TX_FILE.search(path)
        if found is None or found.group(1) in committed:
            out.append(path)
    return out


def _edit_sources(project: str) -> tuple:
    """``(parquet files, journal files)`` of the edit log, sorted.

    Files of a :func:`transaction` that never committed are left out.
    """
    root = os.path.join(project, EDITS)
    if not os.path.isdir(root):
        return [], []
    skip = tuple(os.sep + name + os.sep
                 for name in (_TRAINING, _JOURNALS, _BOOKKEEPING,
                              _TRANSACTIONS))
    files = _visible(sorted(p for p in glob.glob(os.path.join(
        glob.escape(root), "*", "**", "*.parquet"), recursive=True)
        if not any(s in p for s in skip)), _committed(project))
    journals = []
    for path in sorted(glob.glob(os.path.join(glob.escape(root), _JOURNALS,
                                              "*", "*.jsonl"))):
        try:
            if os.path.getsize(path):
                journals.append(path)
        except OSError:
            continue
    return files, journals


def _edit_signature(project: str) -> tuple:
    """What changes whenever an edit is written: names, sizes, mtimes."""
    files, journals = _edit_sources(project)
    declared = os.path.join(project, EDITS, _DECLARED)
    out = []
    kept = [p for found in _bookkeeping_files(project).values()
            for p in found]
    for path in files + journals + [declared] + kept:
        try:
            found = os.stat(path)
        except OSError:
            continue
        out.append((path, found.st_size, found.st_mtime_ns))
    return tuple(out)


def _edits_select(files, journals) -> str:
    """The SQL of every edit row of ``files`` and ``journals``, once each."""
    names = [n for n, _k in _EDIT_COLUMNS]
    duck = {"string": "VARCHAR", "int64": "BIGINT", "int32": "INTEGER",
            "float64": "DOUBLE"}
    typed = {n: duck[k] for n, k in _EDIT_COLUMNS}
    typed["kind"] = "VARCHAR"
    selects = []
    cast = ", ".join(f"CAST({_ident(n)} AS {typed[n]}) AS {_ident(n)}"
                     for n in names)
    if files:
        listed = ", ".join(_literal(p) for p in files)
        kind = ("regexp_extract(replace(filename, '\\', '/'), "
                "'/edits/([^/]+)/', 1)")
        selects.append(
            f"SELECT {cast}, CAST({kind} AS VARCHAR) AS kind FROM "
            f"read_parquet([{listed}], union_by_name = true, "
            f"filename = true)")
    if journals:
        listed = ", ".join(_literal(p) for p in journals)
        spec = ", ".join(f"{_literal(n)}: {_literal(typed[n])}"
                         for n in names + ["kind"])
        selects.append(
            f"SELECT {cast}, kind FROM read_json([{listed}], format = "
            f"'newline_delimited', columns = {{{spec}}}, "
            f"ignore_errors = true)")
    if not selects:
        empty = ", ".join(f"CAST(NULL AS {typed[n]}) AS {_ident(n)}"
                          for n in names + ["kind"])
        return f"SELECT {empty} WHERE false"
    return ("SELECT DISTINCT * FROM (" + " UNION ALL BY NAME ".join(selects)
            + ") WHERE seq_ns IS NOT NULL")


def _later(left: str, right: str) -> str:
    """SQL: the stamp of alias ``left`` sorts after that of ``right``."""
    return (f"({left}.seq_ns > {right}.seq_ns OR ({left}.seq_ns = "
            f"{right}.seq_ns AND {left}.seq_writer > {right}.seq_writer))")


def _edit_views(conn, project: str) -> None:
    """Create ``spacr_edits``, ``labels_latest`` and their helpers on ``conn``."""
    files, journals = _edit_sources(project)
    conn.execute("CREATE OR REPLACE VIEW spacr_edits AS "
                 + _edits_select(files, journals))
    cell = ", ".join(_ident(c) for c in _CELL)
    conn.execute(
        "CREATE OR REPLACE VIEW spacr_edit_cells AS SELECT * EXCLUDE (_n) "
        "FROM (SELECT *, row_number() OVER (PARTITION BY "
        f"{cell} ORDER BY seq_ns DESC, seq_writer DESC) AS _n FROM "
        "spacr_edits WHERE object_key IS NOT NULL OR key IS NOT NULL) "
        "WHERE _n = 1")
    conn.execute(
        "CREATE OR REPLACE VIEW labels_every_row AS SELECT * EXCLUDE (_n) "
        "FROM (SELECT *, row_number() OVER (PARTITION BY \"table\", "
        "\"column\" ORDER BY seq_ns DESC, seq_writer DESC) AS _n FROM "
        "spacr_edits WHERE object_key IS NULL AND key IS NULL) WHERE _n = 1")
    conn.execute(
        "CREATE OR REPLACE VIEW labels_latest AS SELECT c.\"table\", "
        "c.object_key, c.\"timeID\", c.key, c.\"column\", c.value_num, "
        "c.value_text, c.seq_ns, c.seq_writer, c.author, c.source, "
        "c.session, c.kind FROM spacr_edit_cells c LEFT JOIN "
        "labels_every_row a ON a.\"table\" = c.\"table\" AND a.\"column\" = "
        f"c.\"column\" WHERE c.op = 'set' AND (a.seq_ns IS NULL OR "
        f"{_later('c', 'a')})")


def _declared(project: str) -> Dict[tuple, str]:
    """``{(table, column): SQLite type}`` declared by :func:`ensure_columns`."""
    path = os.path.join(project, EDITS, _DECLARED)
    out: Dict[tuple, str] = {}
    if not os.path.isfile(path):
        return out
    committed = None
    with builtins.open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                if row.get("tx") is not None:
                    if committed is None:
                        committed = _committed(project)
                    if row["tx"] not in committed:
                        continue
                out[(str(row["table"]), str(row["column"]))] = str(
                    row.get("type") or "")
            except (ValueError, KeyError, TypeError):
                continue
    return out


def _journal_lock(path: str):
    """Hold the lock of the journal folder of ``path``.

    A fold reads a journal, publishes its lines and empties it. A line added
    between the read and the emptying would be lost without the lock.
    """
    from pathlib import Path

    from .remote_execution import _file_lock

    return _file_lock(Path(os.path.dirname(path)) / ".journal.lock")


def _append_lines(path: str, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append JSON lines to ``path`` and fsync before returning."""
    text = "".join(json.dumps(dict(r), sort_keys=True) + "\n" for r in rows)
    with _journal_lock(path), builtins.open(path, "a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _label_columns(conn, project: str, table: str) -> List[tuple]:
    """``(column, DuckDB type)`` of the label columns of ``table``, sorted."""
    declared = {c: t for (name, c), t in _declared(project).items()
                if name == table}
    found = conn.execute(
        "SELECT \"column\", bool_or(value_text IS NOT NULL), "
        "bool_and(value_num IS NULL OR value_num = trunc(value_num)) "
        "FROM spacr_edits WHERE \"table\" = ? GROUP BY \"column\"",
        [table]).fetchall()
    kinds = {}
    for name, text, integral in found:
        kinds[name] = "VARCHAR" if text else ("BIGINT" if integral
                                              else "DOUBLE")
    for name, kind in declared.items():
        mapped = _LABEL_TYPES.get(str(kind).upper())
        kinds[name] = mapped or kinds.get(name) or "DOUBLE"
    return sorted(kinds.items())


def _every_row_case(expression: str, number: int, kind: str, every) -> str:
    """``expression`` overridden by a later every-row edit of its column."""
    op, value, text, seq_ns, seq_writer = every
    constant = "NULL"
    if op == "set":
        constant = _literal(text) if kind == "VARCHAR" else repr(float(value))
    return (f"CASE WHEN l.n{number} IS NULL OR {int(seq_ns)} > l.n{number} "
            f"OR ({int(seq_ns)} = l.n{number} AND {int(seq_writer)} > "
            f"l.w{number}) THEN {constant} ELSE ({expression}) END")


def _labeled_select(conn, project: str, table: str, base_columns: List[str],
                    scores: Sequence[tuple] = ()) -> Optional[str]:
    """The SQL of ``<table>_labeled``, or None when nothing labels it.

    :param scores: ``(score table, its columns, join keys)`` of the
        active outputs of ``table``.
    """
    labels = _label_columns(conn, project, table)
    if not labels and not scores:
        return None
    identity = _identity(table)
    if identity is not None:
        join = f"b.{_ident(identity)} = l.key"
        ident = "key"
    else:
        join = "b.object_key = l.object_key"
        if "timeID" in base_columns:
            join += (" AND coalesce(b.\"timeID\", 0) = "
                     "coalesce(l.\"timeID\", 0)")
        ident = "object_key, \"timeID\""
    every = {row[0]: row[1:] for row in conn.execute(
        "SELECT \"column\", op, value_num, value_text, seq_ns, seq_writer "
        "FROM labels_every_row WHERE \"table\" = ?", [table]).fetchall()}
    aggregates = []
    outputs = []
    replaced = []
    for number, (name, kind) in enumerate(labels):
        value = "value_text" if kind == "VARCHAR" else "value_num"
        quoted = _literal(name)
        aggregates.append(
            f"max(CASE WHEN \"column\" = {quoted} THEN 1 END) AS e{number}, "
            f"max(CASE WHEN \"column\" = {quoted} AND op = 'set' THEN "
            f"{value} END) AS v{number}, max(CASE WHEN \"column\" = {quoted} "
            f"THEN seq_ns END) AS n{number}, max(CASE WHEN \"column\" = "
            f"{quoted} THEN seq_writer END) AS w{number}")
        base = "NULL"
        if name in base_columns:
            base = f"b.{_ident(name)}"
            replaced.append(name)
        expression = (f"CASE WHEN l.e{number} = 1 THEN l.v{number} "
                      f"ELSE {base} END")
        if name in every:
            expression = _every_row_case(expression, number, kind,
                                         every[name])
        outputs.append(f"CAST({expression} AS {kind}) AS {_ident(name)}")
    joins = ""
    if labels:
        joins += (f" LEFT JOIN (SELECT {ident}, " + ", ".join(aggregates)
                  + " FROM spacr_edit_cells WHERE \"table\" = "
                  f"{_literal(table)} GROUP BY {ident}) l ON {join}")
    taken = {name for name, _k in labels}
    for number, (score_table, score_columns, keys) in enumerate(scores):
        alias = f"s{number}"
        on = " AND ".join(f"b.{_ident(k)} = {alias}.{_ident(k)}" for k in keys)
        joins += f" LEFT JOIN {_ident(score_table)} {alias} ON {on}"
        for name in score_columns:
            if name in taken or name in keys or name in ("plate", "well"):
                continue
            taken.add(name)
            if name in base_columns:
                replaced.append(name)
            outputs.append(f"{alias}.{_ident(name)} AS {_ident(name)}")
    keep = "b.*"
    if replaced:
        keep = "b.* EXCLUDE (" + ", ".join(_ident(n) for n in replaced) + ")"
    return (f"SELECT {keep}" + "".join(", " + o for o in outputs)
            + f" FROM {_ident(table)} b{joins}")


def _resolved(conn, table: str, column: str) -> Dict[Any, Any]:
    """``{identity: value}`` of the latest cell edits of one column.

    The identity is the text key, or ``(object_key, timeID)``; a cleared
    cell maps to None. Every-row edits are not included.
    """
    rows = conn.execute(
        "SELECT key, object_key, \"timeID\", op, value_num, value_text FROM "
        "spacr_edit_cells WHERE \"table\" = ? AND \"column\" = ?",
        [table, column]).fetchall()
    out = {}
    for key, object_key, time_id, op, number, text in rows:
        ident = key if key is not None else (object_key, time_id)
        out[ident] = None if op != "set" else (text if text is not None
                                               else number)
    return out


def _edit_connection(project: str):
    """An in-memory DuckDB with the edit views of ``project``."""
    conn = _connect()
    _edit_views(conn, project)
    return conn


def _base_keys(project: str, table: str, column: str, values,
               *, want: Sequence[str]):
    """Rows of a registered ``table`` whose ``column`` is in ``values``.

    :returns: a DataFrame of ``column`` and ``want``, or None when the
        store has no such table.
    """
    if not os.path.isfile(os.path.join(project, CATALOG)):
        return None
    reader = Store(project, verify="none")
    try:
        if table not in reader._views:
            return None
        if "object_key" in (column, *want):
            reader._require_unique(table)
        present = reader._columns(table)
        if column not in present:
            raise StoreError(_message(
                "{table} has no column {column}", table=table, column=column))
        wanted = [c for c in dict.fromkeys([column, *want]) if c in present]
        listed = [_python(v) for v in dict.fromkeys(values)]
        select = ", ".join(_ident(c) for c in wanted)
        if not listed:
            return reader._arrow(f"SELECT {select} FROM {_ident(table)} LIMIT 0",
                                 table=table).to_pandas()
        return _exact_pandas(reader._arrow(
            f"SELECT {select} FROM {_ident(table)} WHERE "
            f"{_ident(column)} IN (SELECT unnest(?))", [listed],
            table=table))
    finally:
        reader.close()


def _matched(found, column: str, idents) -> Dict[Any, List[Dict[str, Any]]]:
    """``{value of column: [identity, ...]}`` of the rows ``found``."""
    matches: Dict[Any, List[Dict[str, Any]]] = {}
    for row in found.to_dict("records"):
        ident = {}
        for name in idents:
            if name in row and not _missing(row[name]):
                ident[name] = (str(row[name]) if name == "key"
                               else int(row[name]))
        matches.setdefault(_python(row[column]), []).append(ident)
    return matches


def _store_targets(project: str, records, *, key_column: Optional[str],
                   every_row: bool) -> List[tuple]:
    """``records`` keyed by their table's identity, rows the table lacks dropped.

    A record keyed by another column (``key_column``, for example
    ``prcfo``) becomes one record per row that column matches. Edits of a
    table the store does not hold yet are kept as they are.
    """
    every = [r for r in records if not r[1]]
    if every and not every_row:
        raise StoreError(_message(
            "an edit of {table} names no row; pass every_row=True to edit "
            "every row", table=every[0][0]))
    out = []
    keyed = [r for r in records if r[1]]
    for table in dict.fromkeys(r[0] for r in records):
        out.extend((t, {}, v) for t, i, v in records if t == table and not i)
        mine = [r for r in keyed if r[0] == table]
        if not mine:
            continue
        identity = _identity(table)
        match = key_column or identity or "object_key"
        if match == "object_key":
            found = _base_keys(project, table, "object_key",
                               [r[1].get("object_key") for r in mine],
                               want=[])
            known = None if found is None else set(
                int(v) for v in found["object_key"].tolist())
            out.extend(r for r in mine if "object_key" in r[1] and (
                known is None or int(r[1]["object_key"]) in known))
            continue
        want = [identity] if identity else ["object_key", "timeID"]
        found = _base_keys(project, table, match,
                           [r[1].get("key") for r in mine], want=want)
        if found is None:
            if match != identity:
                raise StoreError(_message(
                    "{table} is not in this store, so {column} cannot be "
                    "matched", table=table, column=match))
            out.extend(r for r in mine if "key" in r[1])
            continue
        if identity:
            found = found.assign(key=found[identity].astype(str))
        matches = _matched(found, match, ["key"] if identity
                           else ["object_key", "timeID"])
        for _t, ident, values in mine:
            for target in matches.get(ident.get("key"), []):
                out.append((table, target, values))
    return out


def _cell_identity(identity: Mapping[str, Any]):
    """The key :func:`_resolved` uses for one record's identity."""
    if "key" in identity:
        return str(identity["key"])
    return (identity.get("object_key"), identity.get("timeID"))


def _guarded(project: str, targets, guard) -> List[tuple]:
    """The targets whose current cells pass ``guard``."""
    conn = _edit_connection(project)
    try:
        current: Dict[tuple, Dict[Any, Any]] = {}
        kept = []
        for table, identity, values in targets:
            passes = True
            for name in values:
                if (table, name) not in current:
                    current[(table, name)] = _resolved(conn, table, name)
                passes = passes and _guard_passes(
                    current[(table, name)].get(_cell_identity(identity)),
                    guard)
            if passes:
                kept.append((table, identity, values))
        return kept
    finally:
        conn.close()


def _store_edit(project: str, records, *, kind, author, source, session,
                run_id, guard, every_row, key_column) -> int:
    """:func:`edit` on a store project: append one edit file."""
    targets = _store_targets(project, records, key_column=key_column,
                             every_row=every_row)
    with _register_lock(project, name=_EDIT_LOCK):
        if guard is not None:
            targets = _guarded(project, targets, guard)
        rows = _edit_rows(targets, kind=kind, author=author, source=source,
                          session=session, run_id=run_id)
        _publish_edit_file(project, kind, rows)
    _refresh_training(project, {(r["table"], r["column"]) for r in rows})
    return len(targets)


def _check_kind(kind: str) -> str:
    """``kind`` when it is a safe folder name."""
    text = str(kind or "")
    if not _KIND.match(text):
        raise StoreError(_message("{kind} is not an edit kind; use letters, "
                                  "digits and underscores", kind=kind))
    return text


def edit(project, rows, *, kind: str, source: str,
         author: Optional[str] = None, session: Optional[str] = None,
         run_id: Optional[str] = None, table: Optional[str] = None,
         column: Optional[str] = None, columns: Optional[Sequence[str]] = None,
         key_column: Optional[str] = None, guard=None,
         every_row: bool = False, types: Optional[Mapping[str, str]] = None,
         upsert: bool = False, create: bool = True,
         timeout: float = 30.0) -> int:
    """Record edits to labels, verdicts, exclusions and other user columns.

    In a store project the edits are appended to the edit log and nothing
    is changed in place; ``<table>_labeled`` and ``labels_latest`` show the
    latest value of each cell, and the full history stays. In an older
    ``measurements.db`` the same call writes the columns in place, in one
    transaction, adding a missing column first, so a legacy project shows
    exactly the labels it always did.

    :param project: a store project folder, or an older ``measurements.db``
        (or the folder that holds one).
    :param rows: a DataFrame or mappings, one per edit. Each carries the
        row it edits (``key``: the table's text identity such as
        ``png_path``, or ``object_key`` with an optional ``timeID``) and
        ``value`` (None or NaN clears), plus ``column`` and ``table`` when
        they differ from the keywords. With ``columns`` each mapping
        instead carries those columns' values.
    :param kind: the log the edits belong to, for example ``annotation``,
        ``verdict``, ``exclusion`` or ``browser``.
    :param source: who made them: ``annotator``, ``suggest``, ``browser``,
        ``rule:<id>``, ``import``, ...
    :param author: the person, kept beside every edit.
    :param session: the session that made them.
    :param run_id: the run they came from.
    :param table: the table of rows that name none.
    :param column: the column of rows that name none.
    :param columns: the value columns of wide rows.
    :param key_column: the column ``key`` matches when it is not the
        table's identity (for example ``prcfo``); in a store project the
        matched rows are recorded by their identity.
    :param guard: write only cells whose current value passes: ``"unset"``
        (empty), ``("above", n)`` or ``("unset_or_above", n)``.
    :param every_row: allow rows that carry no identity; each applies to
        every row of the table (in a store project one edit row says so).
        Rows that do carry one are still applied to their row, after the
        every-row edits of their table.
    :param types: SQLite types for columns a legacy file lacks; ``""`` adds
        an untyped column. Inferred from the values otherwise.
    :param upsert: legacy only: ``INSERT OR REPLACE`` ``(key_column,
        column)`` rows instead of updating, for key/value tables such as
        ``settings``.
    :param create: legacy only: add a missing column; when False, writing
        a column the table lacks raises SQLite's ``no such column``.
    :param timeout: seconds a legacy write waits for SQLite's lock.
    :returns: the rows changed (legacy) or the edits recorded for rows the
        table holds (store).
    :raises StoreError: for a project that takes no edits, an unknown
        guard or a bad kind.
    """
    kind = _check_kind(kind)
    records = _records(rows, table=table, columns=columns, column=column)
    if not records:
        return 0
    where, path = _edit_target(project)
    if where == "legacy":
        return _legacy_edit(path, records, guard=guard, every_row=every_row,
                            key_column=key_column, types=types or {},
                            upsert=upsert, timeout=timeout, create=create)
    return _store_edit(path, records, kind=kind, author=author, source=source,
                       session=session, run_id=run_id, guard=guard,
                       every_row=every_row, key_column=key_column)


def _legacy_ready(path: str, table: str, columns, index, timeout) -> bool:
    """Whether a legacy table has ``columns`` and ``index``, read only."""
    import sqlite3

    try:
        conn = _legacy_connection(path, readonly=True, timeout=timeout)
    except sqlite3.Error:
        return False
    try:
        present = _legacy_columns(conn, table)
        return all(c in present for c in columns) and (
            index is None or conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' AND "
                "name = ?", (index[0],)).fetchone() is not None)
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def ensure_columns(project, table: str, columns: Mapping[str, str], *,
                   index: Optional[tuple] = None, quoted: bool = True,
                   timeout: float = 30.0) -> List[str]:
    """Declare label columns of ``table``, so they exist before any edit.

    An older ``measurements.db`` gets ``ALTER TABLE ... ADD COLUMN`` for each
    missing one (and the index, when asked), after a read-only check, so a
    table that already has them takes no write lock. A store project records
    the declaration, and ``<table>_labeled`` shows the column, typed, even
    while it holds no edit.

    :param project: a store project or an older ``measurements.db``.
    :param table: the table.
    :param columns: ``{column: SQLite type}``, in the order to add them;
        ``""`` adds an untyped column.
    :param index: ``(index name, column)`` to create on a legacy table.
    :param quoted: write the legacy ``ALTER TABLE`` with quoted names
        (False only for plain names, as some tables were always altered).
    :param timeout: seconds a legacy write waits for SQLite's lock.
    :returns: the columns added or newly declared, in order.
    :raises spacr.database_concurrency.DatabaseBusy: when a legacy file
        stays locked for ``timeout`` seconds.
    """
    where, path = _edit_target(project)
    if where == "store":
        known = _declared(path)
        added = [c for c in columns if (table, c) not in known]
        if added:
            _edit_folder(path)
            _append_lines(os.path.join(path, EDITS, _DECLARED),
                          [{"table": table, "column": c,
                            "type": columns[c]} for c in added])
        return added
    import sqlite3

    from .database_concurrency import DatabaseBusy, is_busy_error, transaction

    if _legacy_ready(path, table, columns, index, timeout):
        return []
    conn = _legacy_connection(path, timeout=timeout)
    try:
        with transaction(conn):
            present = _legacy_columns(conn, table)
            if not present:
                return []
            if not quoted and not all(_KIND.match(str(c)) for c in columns):
                raise StoreError(_message(
                    "only plain column names can be added unquoted"))
            added = _legacy_add_columns(conn, table, present, columns,
                                        list(columns), quoted=quoted)
            if index is not None:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {_legacy_quoted(index[0])} "
                    f"ON {_legacy_quoted(table)} ({_legacy_quoted(index[1])})")
            return added
    except sqlite3.OperationalError as exc:
        if is_busy_error(exc) and not isinstance(exc, DatabaseBusy):
            raise DatabaseBusy(
                f"{path} stayed locked by another connection for "
                f"{timeout:g} s: {exc}") from exc
        raise
    finally:
        conn.close()


class EditJournal:
    """A GUI session's edits: each :meth:`add` costs one fsynced line.

    Made by :func:`journal`. In a store project the lines go to
    ``edits/_journal/<kind>/<session>-<pid>.jsonl``, which every view reads
    at once, and every :data:`FOLD_EVERY` edits (and on :meth:`close`) they
    are folded into one Parquet edit file. A crash loses nothing that was
    fsynced: the journal stays, the views keep reading it and
    :func:`compact` folds it. In an older ``measurements.db`` each add is
    one SQLite transaction on the journal's own connection, made in the
    thread that opens it; a column the table lacks is not added (declare it
    with :func:`ensure_columns`), so the write fails as it always did.

    :param project: a store project or an older ``measurements.db``.
    :param kind: the edit kind.
    :param source: the source of every edit.
    :param author: the person.
    :param session: the session name; a fresh one when None.
    :param run_id: the run, if any.
    :param fold_every: edits between folds.
    :param timeout: seconds a legacy write waits for SQLite's lock.
    """

    def __init__(self, project, *, kind: str, source: str,
                 author: Optional[str] = None, session: Optional[str] = None,
                 run_id: Optional[str] = None, fold_every: int = FOLD_EVERY,
                 timeout: float = 30.0):
        """Open the journal; nothing is written until the first add."""
        self.kind = _check_kind(kind)
        self.source = str(source)
        self.author = author
        self.session = session or uuid.uuid4().hex[:12]
        self.run_id = run_id
        self.fold_every = max(1, int(fold_every))
        self.timeout = timeout
        self.where, self.path = _edit_target(project)
        self._conn = None
        self._lines = 0
        self._added: List[List[tuple]] = []
        self._closed = False
        self.file: Optional[str] = None
        if self.where == "store":
            self.file = os.path.join(
                self.path, EDITS, _JOURNALS, self.kind,
                f"{_safe_name(self.session)}-{os.getpid()}.jsonl")
        else:
            self._conn = _legacy_connection(self.path, timeout=self.timeout)

    def __enter__(self) -> "EditJournal":
        """The journal itself, for ``with``."""
        return self

    def __exit__(self, *exc) -> None:
        """Fold and close on leaving ``with``."""
        self.close()

    def add(self, key=None, value=None, *, column: str, table: str,
            object_key=None, timeID=None) -> int:
        """Record one edit: ``value`` (None clears) in ``column`` of one row.

        :param key: the row's text identity (``png_path`` of a crop table).
        :param value: the new value; None clears the cell.
        :param column: the column.
        :param table: the table.
        :param object_key: the row's object key, instead of ``key``.
        :param timeID: the row's time point, with ``object_key``.
        :returns: rows changed (legacy) or 1.
        """
        identity = {"key": key} if key is not None else {
            "object_key": object_key, "timeID": timeID}
        return self.add_many(table, column, [(identity, value)])

    def add_many(self, table: str, column: str, values, *,
                 key_column: Optional[str] = None) -> int:
        """Record a batch of edits of one column, with one fsync.

        :param table: the table.
        :param column: the column.
        :param values: ``{key: value}``, or ``(identity mapping, value)``
            pairs; None clears.
        :param key_column: legacy only: the column ``key`` matches when it
            is not the table's identity.
        :returns: rows changed (legacy) or the edits recorded.
        :raises StoreError: after :meth:`close`.
        """
        return self.add_batch(table, {column: values}, key_column=key_column)

    def add_batch(self, table: str, columns: Mapping[str, Any], *,
                  key_column: Optional[str] = None) -> int:
        """Record batches of several columns at once: one fsync, or one
        SQLite transaction in an older ``measurements.db``.

        :param table: the table.
        :param columns: ``{column: values}``, each as for :meth:`add_many`.
        :param key_column: legacy only: the column ``key`` matches when it
            is not the table's identity.
        :returns: rows changed (legacy) or the edits recorded.
        :raises StoreError: after :meth:`close`.
        """
        if self._closed:
            raise StoreError(_message("this edit journal is closed"))
        records = []
        for column, values in columns.items():
            items = values.items() if isinstance(values, Mapping) else values
            for ident, value in items:
                if isinstance(ident, Mapping):
                    identity = {k: _python(v) for k, v in ident.items()
                                if not _missing(v)}
                else:
                    identity = {"key": _python(ident)}
                records.append((str(table), identity, {str(column): value}))
        if not records:
            return 0
        if self.where == "legacy":
            from .database_concurrency import transaction

            with transaction(self._conn):
                return _legacy_apply(self._conn, records, guard=None,
                                     every_row=False, key_column=key_column,
                                     types={c: "INTEGER" for c in columns},
                                     upsert=False, create=False)
        rows = _edit_rows(records, kind=self.kind, author=self.author,
                          source=self.source, session=self.session,
                          run_id=self.run_id)
        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        _append_lines(self.file, rows)
        self._added.append([(r["table"], r["object_key"], r["timeID"],
                             r["key"], r["column"], r["seq_ns"],
                             r["seq_writer"]) for r in rows])
        self._lines += len(rows)
        if self._lines >= self.fold_every:
            self.fold()
        return len(rows)

    def undo(self) -> int:
        """Undo this journal's latest add: append each cell's earlier value.

        The undone edit stays in the history; the cell gets the value it
        held just before it (from any author), or is cleared when it had
        none.

        :returns: the edits appended; 0 when there is nothing to undo.
        :raises StoreError: on an older ``measurements.db``, which keeps no
            history.
        """
        if self.where == "legacy":
            raise StoreError(_message(
                "an older measurements.db keeps no edit history to undo"))
        if not self._added:
            return 0
        rows = _undo_rows(self.path, self._added.pop(), kind=self.kind,
                          author=self.author, source=self.source,
                          session=self.session, run_id=self.run_id)
        _append_lines(self.file, rows)
        self._lines += len(rows)
        return len(rows)

    def fold(self) -> Optional[str]:
        """Fold the journal's lines into one Parquet edit file now.

        :returns: the new file, or None when there was nothing to fold.
        """
        if self.where == "legacy" or self.file is None:
            return None
        folded = _fold_journal(self.path, self.file)
        self._lines = 0
        return folded

    def close(self) -> Optional[str]:
        """Fold what is left and close the journal.

        :returns: the last folded file, or None.
        """
        if self._closed:
            return None
        self._closed = True
        if self._conn is not None:
            _when_free(self._conn.close)
            self._conn = None
        folded = self.fold()
        if (self.file is not None and os.path.isfile(self.file)
                and not os.path.getsize(self.file)):
            _remove(self.file)
        return folded


def journal(project, *, kind: str, source: str, author: Optional[str] = None,
            session: Optional[str] = None, run_id: Optional[str] = None,
            fold_every: int = FOLD_EVERY) -> EditJournal:
    """Open an :class:`EditJournal` for a GUI session's clicks.

    :param project: a store project or an older ``measurements.db``.
    :param kind: the edit kind, for example ``annotation``.
    :param source: the source of every edit, for example ``annotator``.
    :param author: the person.
    :param session: the session name; a fresh one when None.
    :param run_id: the run, if any.
    :param fold_every: edits between folds into a Parquet file.
    :returns: the journal; close it (or use ``with``) to fold it.
    """
    return EditJournal(project, kind=kind, source=source, author=author,
                       session=session, run_id=run_id, fold_every=fold_every)


def _read_journal(path: str) -> List[Dict[str, Any]]:
    """The complete lines of a journal; a torn last line is skipped."""
    rows = []
    try:
        with builtins.open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except FileNotFoundError:
        return []
    return rows


def _fold_journal(project: str, path: str, *, remove: bool = False) -> Optional[str]:
    """Write a journal's lines as one edit file, then empty or remove the journal.

    A crash between the two leaves the rows twice, once in each; every view
    reads edits ``DISTINCT``, so they count once.
    """
    if not os.path.isfile(path):
        return None
    with _journal_lock(path):
        rows, folded = _publish_journal(project, path)
        if remove:
            _remove(path)
    if rows:
        _refresh_training(project, {(r["table"], r["column"]) for r in rows})
    return folded


def _publish_journal(project: str, path: str) -> tuple:
    """Publish a journal's lines and empty it; ``(rows, last file)``. The lock is held."""
    rows = _read_journal(path)
    if not rows:
        return [], None
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    fallback = os.path.basename(os.path.dirname(path))
    for row in rows:
        by_kind.setdefault(str(row.get("kind") or fallback), []).append(row)
    folded = None
    for kind, mine in sorted(by_kind.items()):
        folded = _publish_edit_file(project, kind, mine)
    with builtins.open(path, "r+", encoding="utf-8") as handle:
        handle.truncate(0)
        handle.flush()
        os.fsync(handle.fileno())
    return rows, folded


def _undo_rows(project: str, undone: Sequence[tuple], *, kind, author,
               source, session, run_id) -> List[Dict[str, Any]]:
    """Rows that give each undone cell the value it held just before."""
    conn = _edit_connection(project)
    writer = _writer_id()
    rows = []
    try:
        for table, object_key, time_id, key, column, seq_ns, seq_writer in undone:
            before = conn.execute(
                "SELECT op, value_num, value_text FROM spacr_edits WHERE "
                "\"table\" = ? AND \"column\" = ? AND key IS NOT DISTINCT "
                "FROM ? AND object_key IS NOT DISTINCT FROM ? AND \"timeID\" "
                "IS NOT DISTINCT FROM ? AND (seq_ns < ? OR (seq_ns = ? AND "
                "seq_writer < ?)) ORDER BY seq_ns DESC, seq_writer DESC "
                "LIMIT 1", [table, column, key, object_key, time_id, seq_ns,
                            seq_ns, seq_writer]).fetchone()
            op, number, text = before if before else ("clear", None, None)
            if op != "set":
                op, number, text = "clear", None, None
            stamp, mine = _edit_stamp(writer)
            rows.append({"table": table, "object_key": object_key,
                         "timeID": time_id, "key": key, "column": column,
                         "value_num": number, "value_text": text, "op": op,
                         "seq_ns": stamp, "seq_writer": mine,
                         "author": author, "source": source,
                         "session": session, "run_id": run_id, "kind": kind})
    finally:
        conn.close()
    return rows


def undo(project, stamp: tuple, *, kind: str, source: str,
         author: Optional[str] = None, session: Optional[str] = None) -> int:
    """Undo one recorded edit by appending the value its cell held before.

    :param project: a store project.
    :param stamp: the edit's ``(seq_ns, seq_writer)``.
    :param kind: the kind the undo is recorded under.
    :param source: its source.
    :param author: its author.
    :param session: its session.
    :returns: the edits appended (0 when no edit has that stamp).
    :raises StoreError: on an older ``measurements.db``, which keeps no
        history.
    """
    kind = _check_kind(kind)
    where, path = _edit_target(project)
    if where == "legacy":
        raise StoreError(_message(
            "an older measurements.db keeps no edit history to undo"))
    conn = _edit_connection(path)
    try:
        found = conn.execute(
            "SELECT \"table\", object_key, \"timeID\", key, \"column\", "
            "seq_ns, seq_writer FROM spacr_edits WHERE seq_ns = ? AND "
            "seq_writer = ?", [int(stamp[0]), int(stamp[1])]).fetchall()
    finally:
        conn.close()
    if not found:
        return 0
    rows = _undo_rows(path, found, kind=kind, author=author, source=source,
                      session=session, run_id=None)
    _publish_edit_file(path, kind, rows)
    _refresh_training(path, {(r["table"], r["column"]) for r in rows})
    return len(rows)


def _training_path(project: str, table: str, column: str) -> str:
    """Where the training table of one label column lives."""
    return os.path.join(project, EDITS, _TRAINING, _encoded(table),
                        _encoded(column) + ".parquet")


def _refresh_training(project: str, touched) -> None:
    """Rewrite the training table of each touched ``(table, column)``.

    One small file per label column holds the identity and latest value of
    every labelled row, so a classifier's training pull reads the labelled
    rows by key and never joins the whole table.
    """
    if not touched:
        return
    pq = _require("pyarrow.parquet")
    conn = _edit_connection(project)
    try:
        for table, column in sorted(touched):
            data = _arrow_of(
                conn,
                "SELECT object_key, \"timeID\", key, value_num, value_text, "
                "seq_ns, seq_writer FROM labels_latest WHERE \"table\" = ? "
                "AND \"column\" = ? ORDER BY key, object_key, \"timeID\"",
                [table, column])
            path = _training_path(project, table, column)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            temporary = path + f".{uuid.uuid4().hex}.tmp"
            pq.write_table(data, temporary, compression="zstd")
            _fsync(temporary)
            os.replace(temporary, path)
    finally:
        conn.close()


def _owner_alive(path: str) -> bool:
    """Whether another live process owns the journal at ``path``."""
    match = re.search(r"-(\d+)\.jsonl$", path)
    if not match:
        return False
    pid = int(match.group(1))
    return pid != os.getpid() and _alive(pid)


def _snapshot(path: str, kind: str, files: List[str]) -> int:
    """Replace ``files`` of one kind by one sorted snapshot; its rows."""
    pq = _require("pyarrow.parquet")
    conn = _connect()
    try:
        data = _arrow_of(
            conn, "SELECT * EXCLUDE (kind) FROM (" + _edits_select(files, [])
            + ") ORDER BY \"table\", \"column\", object_key, key, \"timeID\", "
            "seq_ns, seq_writer")
    finally:
        conn.close()
    schema = _edit_schema()
    data = data.select(schema.names).cast(schema)
    folder = _edit_folder(path, kind)
    first = int(data.column("seq_ns")[0].as_py()) if data.num_rows else 0
    final = os.path.join(folder,
                         f"snapshot-{first:020d}-{uuid.uuid4().hex}.parquet")
    temporary = final + ".tmp"
    pq.write_table(data, temporary, compression="zstd")
    _fsync(temporary)
    os.replace(temporary, final)
    for name in files:
        _remove(name)
    return data.num_rows


def _drop_uncommitted(project: str) -> int:
    """Remove the files of transactions that never committed; how many.

    Run while the edit lock is held: a transaction commits under that lock,
    so a transaction file without a marker then belongs to none still open.
    """
    committed = _committed(project)
    dropped = 0
    root = os.path.join(project, EDITS)
    for path in glob.glob(os.path.join(glob.escape(root), "**", "*.parquet"),
                          recursive=True):
        found = _TX_FILE.search(path)
        if found is not None and found.group(1) not in committed:
            _remove(path)
            dropped += 1
    return dropped


def compact(project) -> Dict[str, Any]:
    """Fold the edit log of a store project into one snapshot per kind.

    Journals whose session has ended are folded first. Each kind's edit
    files then become one file sorted by ``(table, column, object_key,
    key, seq)``, written before the old ones are removed; it keeps the full
    history, and a reader that sees both reads each row once.

    :param project: a store project folder.
    :returns: ``{"journals", "files", "rows"}``: journals folded, edit files
        replaced, rows in the snapshots.
    :raises StoreError: on an older ``measurements.db``.
    """
    where, path = _edit_target(project)
    if where == "legacy":
        raise StoreError(_message(
            "an older measurements.db has no edit log to compact"))
    folded = replaced = total = 0
    with _register_lock(path, name=_EDIT_LOCK):
        _drop_uncommitted(path)
        for journal_file in _edit_sources(path)[1]:
            if not _owner_alive(journal_file):
                if _fold_journal(path, journal_file, remove=True):
                    folded += 1
        by_kind: Dict[str, List[str]] = {}
        root = os.path.join(path, EDITS)
        for name in _edit_sources(path)[0]:
            kind = os.path.relpath(name, root).split(os.sep)[0]
            by_kind.setdefault(kind, []).append(name)
        for kind, mine in sorted(by_kind.items()):
            total += _snapshot(path, kind, mine)
            replaced += len(mine)
    return {"journals": folded, "files": replaced, "rows": total}


def _bookkeeping_files(project: str) -> Dict[str, List[str]]:
    """``{table: its Parquet files}`` of the bookkeeping tables, sorted."""
    root = os.path.join(project, EDITS, _BOOKKEEPING)
    out: Dict[str, List[str]] = {}
    for path in _visible(sorted(glob.glob(os.path.join(
            glob.escape(root), "*", "*.parquet"))), _committed(project)):
        name = urllib.parse.unquote(os.path.basename(os.path.dirname(path)))
        out.setdefault(name, []).append(path)
    return out


def _bookkeeping_key(project: str, table: str) -> Optional[List[str]]:
    """The key columns that :meth:`Transaction.update_rows` recorded, or None."""
    path = os.path.join(project, EDITS, _BOOKKEEPING, _encoded(table),
                        _TX_KEY)
    try:
        with builtins.open(path, encoding="utf-8") as handle:
            return [str(c) for c in json.load(handle)]
    except (OSError, ValueError, TypeError):
        return None


def _bookkeeping_select(project: str, table: str, files) -> str:
    """The SQL of one bookkeeping table's view over its ``files``.

    A table whose rows were updated (:meth:`Transaction.update_rows`) keeps
    each version; the view shows the latest one of each key.
    """
    listed = ", ".join(_literal(f) for f in files)
    source = f"read_parquet([{listed}], union_by_name = true)"
    key = _bookkeeping_key(project, table)
    if not key:
        return f"SELECT * FROM {source}"
    conn = _connect()
    try:
        names = [c[0] for c in conn.execute(
            f"SELECT * FROM {source} LIMIT 0").description]
    finally:
        conn.close()
    if _TX_SEQ not in names:
        return f"SELECT * FROM {source}"
    partition = ", ".join(_ident(c) for c in key)
    return (f"SELECT * EXCLUDE ({_ident(_TX_SEQ)}, _n) FROM (SELECT *, "
            f"row_number() OVER (PARTITION BY {partition} ORDER BY "
            f"{_ident(_TX_SEQ)} DESC NULLS LAST) AS _n FROM {source}) "
            f"WHERE _n = 1")


def append_rows(project, table: str, rows, *, columns: Sequence[str],
                ddl: str, timeout: float = 30.0) -> int:
    """Append bookkeeping rows (provenance, run logs, audits) to ``table``.

    These are records, not edits of another table's cells: each call adds
    rows and nothing is changed. An older ``measurements.db`` gets ``ddl``
    (a ``CREATE TABLE IF NOT EXISTS``) and the rows in one transaction; a
    store project gets one Parquet file per call under
    ``edits/_bookkeeping/<table>/``, which :class:`Store` shows as the view
    ``table``.

    :param project: a store project or an older ``measurements.db``.
    :param table: the bookkeeping table.
    :param rows: mappings, each holding every one of ``columns``.
    :param columns: the columns, in the table's order.
    :param ddl: the SQLite ``CREATE TABLE IF NOT EXISTS`` of ``table``.
    :param timeout: seconds a legacy write waits for SQLite's lock.
    :returns: the rows appended.
    """
    rows = [dict(r) for r in rows]
    where, path = _edit_target(project)
    if where == "legacy":
        from .database_concurrency import transaction

        conn = _legacy_connection(path, timeout=timeout)
        try:
            with transaction(conn):
                conn.execute(ddl)
                if not rows:
                    return 0
                marks = ", ".join("?" for _c in columns)
                return conn.executemany(
                    f"INSERT INTO {_legacy_quoted(table)} VALUES ({marks})",
                    [tuple(_python(r.get(c)) for c in columns)
                     for r in rows]).rowcount
        finally:
            conn.close()
    if not rows:
        return 0
    _publish_bookkeeping(path, table, rows, columns)
    return len(rows)


def _publish_bookkeeping(project: str, table: str, rows, columns, *,
                         tx: Optional[str] = None) -> str:
    """Write bookkeeping rows of ``table`` as one Parquet file, atomically.

    With ``tx`` the file stays invisible until that transaction commits.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    data = pa.Table.from_pylist([{c: _python(r.get(c)) for c in columns}
                                 for r in rows])
    folder = _edit_folder(project, _BOOKKEEPING, _encoded(table))
    stamp, _writer = _edit_stamp(_writer_id())
    final = os.path.join(folder, f"rows-{stamp:020d}-{uuid.uuid4().hex}"
                                 f"{_tx_suffix(tx)}.parquet")
    temporary = final + ".tmp"
    pq.write_table(data, temporary, compression="zstd")
    _fsync(temporary)
    os.replace(temporary, final)
    return final


def _safe_name(text: str) -> str:
    """``text`` with anything but letters, digits, ``_``, ``.``, ``-`` as ``_``."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))


def write_scores(project, frame, *, model: str, run_id: str, target: str,
                 kind: str = "classifier", plate=None, well=None,
                 activate: bool = True) -> str:
    """Write a model's dense outputs as their own table, and make it active.

    Scores are not edits: a million of them are one column. They go to
    ``score__<model>__<run_id>``, one part per well, keyed like
    ``target``, and ``spacr_active_outputs`` names the table that is
    current for ``kind``; ``<target>_labeled`` joins it. Switching models
    changes that one row.

    :param project: a store project folder.
    :param frame: one row per object: the identity of ``target``
        (``object_key`` and ``timeID``, or its text identity such as
        ``png_path``) and the output columns; ``plate`` and ``well``
        columns split it into parts.
    :param model: the model name.
    :param run_id: the scoring run.
    :param target: the table the scores belong to, for example ``cell``.
    :param kind: the output kind, for example ``classifier``.
    :param plate: the plate when ``frame`` has no ``plate`` column.
    :param well: the well when ``frame`` has no ``well`` column.
    :param activate: make this table the active one for ``kind``.
    :returns: the table name.
    :raises StoreError: when ``frame`` lacks the target's identity.
    """
    import pandas as pd

    frame = pd.DataFrame(frame)
    identity = _identity(target)
    keys = [identity] if identity else [c for c in ("object_key", "timeID")
                                        if c in frame.columns]
    if not keys or any(k not in frame.columns for k in keys):
        raise StoreError(_message(
            "scores for {target} need the column(s) {keys}", target=target,
            keys=", ".join(keys or ["object_key"])))
    name = f"score__{_safe_name(model)}__{_safe_name(run_id)}"
    frame = frame.copy()
    if "plate" not in frame.columns:
        frame["plate"] = str(plate if plate is not None else "plate")
    if "well" not in frame.columns:
        frame["well"] = str(well if well is not None else "all")
    if not identity:
        _require_unique_keys(target, frame)
    for (plate_name, well_name), part in frame.groupby(["plate", "well"],
                                                       sort=True):
        write_table(project, name, part.reset_index(drop=True),
                    plate=str(plate_name), well=str(well_name),
                    run_id=run_id, sort_by=tuple(keys),
                    key_columns=tuple(keys))
    register(project)
    if activate:
        _activate(project, kind, name, target)
    return name


def activate(project, kind: str, table: str, target: str) -> None:
    """Make ``table`` the active output of ``kind`` for ``target``.

    One row of ``spacr_active_outputs`` in the catalog changes, under the
    register lock; ``<target>_labeled`` then joins ``table``.

    :param project: a store project folder.
    :param kind: the output kind, for example ``classifier``.
    :param table: a registered score table.
    :param target: the table the scores belong to.
    :raises StoreError: when the store does not hold ``table``.
    """
    _activate(project, kind, table, target)


def _activate(project, kind: str, table: str, target: str) -> None:
    """:func:`activate`, callable where a parameter shadows its name."""
    path = os.path.abspath(os.fspath(project))
    with _register_lock(path):
        conn = _connect(os.path.join(path, CATALOG))
        try:
            known = conn.execute("SELECT 1 FROM spacr_files WHERE "
                                 "table_name = ? LIMIT 1", [str(table)]
                                 ).fetchone()
            if known is None:
                raise StoreError(_message(
                    "{table} is not a table of this store", table=table))
            conn.execute(_ACTIVE_DDL)
            conn.execute("INSERT OR REPLACE INTO spacr_active_outputs VALUES "
                         "(?, ?, ?, ?)", [str(kind), str(table), str(target),
                                          _now()])
        finally:
            conn.close()
    _recheck_shared(path)


def _recheck_shared(project: str) -> None:
    """Make the next :func:`shared` call of ``project`` check its catalog again.

    :func:`shared` looks at the catalog at most every two seconds, so a store
    shared before a write of this process would otherwise go on serving the
    old tables and active outputs for up to two seconds. The store itself is
    not closed; a query still running on it finishes.

    :param project: the project folder.
    """
    try:
        key = locate(project)
    except (FileNotFoundError, StoreError):
        return
    with _SHARED_LOCK:
        held = _SHARED.get(key)
        if held is not None:
            held["checked"] = float("-inf")


#: Values a legacy ``IN (...)`` carries per statement, under SQLite's limit.
_IN_CHUNK = 900


def _where_sql(where: Optional[Mapping[str, Any]], *, legacy: bool) -> tuple:
    """``(" WHERE ...", params)`` of a :meth:`Transaction.rows` filter.

    A value of None means ``IS NULL``, a list, tuple or set ``IN``, anything
    else ``=``.
    """
    clauses: List[str] = []
    params: List[Any] = []
    for name, value in (where or {}).items():
        quoted = _legacy_quoted(name) if legacy else _ident(name)
        if value is None:
            clauses.append(f"{quoted} IS NULL")
        elif isinstance(value, (list, tuple, set, frozenset)):
            listed = [_python(v) for v in dict.fromkeys(value)]
            if legacy:
                clauses.append(
                    f"{quoted} IN ({', '.join('?' for _v in listed)})"
                    if listed else "0")
                params.extend(listed)
            else:
                clauses.append(f"{quoted} IN (SELECT unnest(?))")
                params.append(listed)
        else:
            clauses.append(f"{quoted} = ?")
            params.append(_python(value))
    return ((" WHERE " + " AND ".join(clauses)) if clauses else ""), params


def _in_chunks(where: Optional[Mapping[str, Any]]):
    """``where`` split so no list in it is longer than :data:`_IN_CHUNK`."""
    where = dict(where or {})
    long = [n for n, v in where.items()
            if isinstance(v, (list, tuple, set, frozenset))
            and len(v) > _IN_CHUNK]
    if not long:
        yield where
        return
    name = long[0]
    values = list(dict.fromkeys(where[name]))
    for start in range(0, len(values), _IN_CHUNK):
        yield from _in_chunks({**where, name: values[start:start + _IN_CHUNK]})


class Transaction:
    """An all-or-nothing batch of edits and bookkeeping rows.

    Made by :func:`transaction`. Reads, checks and writes inside one
    transaction see one state of the project and land together or not at
    all: an older ``measurements.db`` runs them on one SQLite connection
    inside ``BEGIN IMMEDIATE`` and rolls back on any error; a store project
    holds the edit lock from the first read to the commit, writes every
    file under a name that ties it to the transaction, and makes them
    visible at once by writing one commit marker last. A crash or an error
    before the marker leaves nothing visible, and :func:`compact` removes
    the files.

    Reads see the project as it was when the transaction began; in a store
    project the transaction's own writes are not visible to its reads, so
    read and check first, then write.

    :param project: a store project or an older ``measurements.db``.
    :param timeout: seconds a legacy write waits for SQLite's lock.
    """

    def __init__(self, project, *, timeout: float = 30.0):
        """Resolve the project; nothing is locked until :func:`transaction`."""
        self.where, self.path = _edit_target(project)
        self.timeout = timeout
        self.id = uuid.uuid4().hex
        self._conn = None
        self._reader: Optional[Store] = None
        self._edits: Dict[str, List[Dict[str, Any]]] = {}
        self._kept: List[tuple] = []
        self._declare: List[Dict[str, Any]] = []
        self._keys: Dict[str, List[str]] = {}

    def _store(self) -> "Store":
        """The store reader of this transaction, opened once."""
        if self._reader is None:
            self._reader = Store(self.path, verify="none")
        return self._reader

    def tables(self) -> List[str]:
        """The tables of the project, bookkeeping tables included.

        :returns: the table names, sorted.
        """
        if self.where == "legacy":
            return [row[0] for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "ORDER BY name").fetchall()]
        return sorted(t for t in self._store().tables()
                      if not t.endswith("_labeled"))

    def columns(self, table: str) -> List[str]:
        """The columns of ``table``, label columns included.

        In a store project these are the table's own columns, the columns
        declared by :func:`ensure_columns` (and by this transaction) and
        those its edits name.

        :param table: the table.
        :returns: the column names; empty when the table does not exist.
        """
        if self.where == "legacy":
            return _legacy_columns(self._conn, table)
        reader = self._store()
        if table not in reader.tables():
            return []
        source = reader._labels().get(table, table)
        names = list(reader._columns(source))
        for row in self._declare:
            if row["table"] == table and row["column"] not in names:
                names.append(row["column"])
        return names

    def rows(self, table: str, columns: Sequence[str], *,
             where: Optional[Mapping[str, Any]] = None,
             order_by: Optional[Sequence[str]] = None) -> List[tuple]:
        """The rows of ``table`` matching ``where``, as tuples of ``columns``.

        :param table: the table; a store project reads its labelled view.
        :param columns: the columns to return; a column the table lacks
            reads as None in a store project. On an older
            ``measurements.db`` ``_rowid_``, ``oid`` or ``rowid`` returns
            the row id, which :meth:`edit` takes as ``key_column``.
        :param where: ``{column: value}``; None means empty, a list means
            any of its values.
        :param order_by: columns to sort by; stored order otherwise.
        :returns: the rows; empty when the table does not exist.
        """
        out: List[tuple] = []
        order = ""
        if self.where == "legacy":
            if not _legacy_columns(self._conn, table):
                return out
            present = _legacy_columns(self._conn, table)
            select = ", ".join(_legacy_ident(c, present) for c in columns)
            if order_by:
                order = " ORDER BY " + ", ".join(_legacy_quoted(c)
                                                 for c in order_by)
            for chunk in _in_chunks(where):
                clause, params = _where_sql(chunk, legacy=True)
                out.extend(tuple(r) for r in self._conn.execute(
                    f"SELECT {select} FROM {_legacy_quoted(table)}{clause}"
                    f"{order}", params).fetchall())
            return out
        reader = self._store()
        if table not in reader.tables():
            return out
        source = reader._labels().get(table, table)
        present = set(reader._columns(source))
        select = ", ".join(_ident(c) if c in present
                           else f"NULL AS {_ident(c)}" for c in columns)
        clause, params = _where_sql(where, legacy=False)
        if order_by:
            order = " ORDER BY " + ", ".join(_ident(c) for c in order_by)
        return [tuple(r) for r in reader._fetched(
            f"SELECT {select} FROM {_ident(source)}{clause}{order}",
            params, table=source)]

    def edit(self, rows, *, kind: str, source: str,
             author: Optional[str] = None, session: Optional[str] = None,
             run_id: Optional[str] = None, table: Optional[str] = None,
             column: Optional[str] = None,
             columns: Optional[Sequence[str]] = None,
             key_column: Optional[str] = None, guard=None,
             every_row: bool = False,
             types: Optional[Mapping[str, str]] = None) -> int:
        """Record edits as part of the transaction, as :func:`edit` does.

        :param rows: the edits, as for :func:`edit`.
        :param kind: the edit kind.
        :param source: who made them.
        :param author: the person.
        :param session: the session.
        :param run_id: the run.
        :param table: the table of rows that name none.
        :param column: the column of rows that name none.
        :param columns: the value columns of wide rows.
        :param key_column: the column ``key`` matches.
        :param guard: as for :func:`edit`.
        :param every_row: as for :func:`edit`.
        :param types: SQLite types for columns a legacy file lacks.
        :returns: the rows changed (legacy) or the edits recorded for rows
            the table holds (store).
        """
        kind = _check_kind(kind)
        records = _records(rows, table=table, columns=columns, column=column)
        if not records:
            return 0
        if self.where == "legacy":
            return _legacy_apply(self._conn, records, guard=guard,
                                 every_row=every_row, key_column=key_column,
                                 types=types or {}, upsert=False, create=True)
        targets = _store_targets(self.path, records, key_column=key_column,
                                 every_row=every_row)
        if guard is not None:
            targets = _guarded(self.path, targets, guard)
        self._edits.setdefault(kind, []).extend(_edit_rows(
            targets, kind=kind, author=author, source=source,
            session=session, run_id=run_id))
        return len(targets)

    def ensure_columns(self, table: str, columns: Mapping[str, str], *,
                       index: Optional[tuple] = None,
                       quoted: bool = True) -> List[str]:
        """Declare label columns as part of the transaction, as
        :func:`ensure_columns` does.

        :param table: the table.
        :param columns: ``{column: SQLite type}``; ``""`` adds an untyped
            column.
        :param index: ``(index name, column)`` to create on a legacy table.
        :param quoted: write the legacy ``ALTER TABLE`` with quoted names.
        :returns: the columns added or newly declared, in order.
        """
        if self.where == "legacy":
            present = _legacy_columns(self._conn, table)
            if not present:
                return []
            if not quoted and not all(_KIND.match(str(c)) for c in columns):
                raise StoreError(_message(
                    "only plain column names can be added unquoted"))
            added = _legacy_add_columns(self._conn, table, present, columns,
                                        list(columns), quoted=quoted)
            if index is not None:
                self._conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {_legacy_quoted(index[0])} "
                    f"ON {_legacy_quoted(table)} ({_legacy_quoted(index[1])})")
            return added
        known = set(_declared(self.path)) | {
            (r["table"], r["column"]) for r in self._declare}
        added = [c for c in columns if (table, c) not in known]
        self._declare.extend({"table": table, "column": c,
                              "type": columns[c], "tx": self.id}
                             for c in added)
        return added

    def append_rows(self, table: str, rows, *, columns: Sequence[str],
                    ddl: str, replace: Optional[Sequence[str]] = None,
                    update: Optional[Sequence[str]] = None) -> int:
        """Append bookkeeping rows as part of the transaction, as
        :func:`append_rows` does.

        :param table: the bookkeeping table.
        :param rows: mappings, each holding every one of ``columns``.
        :param columns: the columns, in the table's order.
        :param ddl: the SQLite ``CREATE TABLE IF NOT EXISTS`` of ``table``.
        :param replace: the key columns of a table whose rows replace the
            row with the same key (``INSERT OR REPLACE`` on an older
            ``measurements.db``; in a store project the view shows the
            latest row of each key).
        :param update: with ``replace``, only these columns change when the
            key is already there (``ON CONFLICT ... DO UPDATE``); the row
            keeps its other values.
        :returns: the rows appended.
        """
        rows = [dict(r) for r in rows]
        if self.where == "legacy":
            self._conn.execute(ddl)
            if not rows:
                return 0
            marks = ", ".join("?" for _c in columns)
            names = ", ".join(_legacy_quoted(c) for c in columns)
            if replace and update:
                sql = (f"INSERT INTO {_legacy_quoted(table)} ({names}) VALUES "
                       f"({marks}) ON CONFLICT("
                       + ", ".join(_legacy_quoted(c) for c in replace)
                       + ") DO UPDATE SET " + ", ".join(
                           f"{_legacy_quoted(c)}=excluded.{_legacy_quoted(c)}"
                           for c in update))
            else:
                verb = "INSERT OR REPLACE" if replace else "INSERT"
                sql = f"{verb} INTO {_legacy_quoted(table)} VALUES ({marks})"
            return self._conn.executemany(
                sql, [tuple(_python(r.get(c)) for c in columns)
                      for r in rows]).rowcount
        if rows and replace and update:
            rows = self._merged(table, rows, columns, replace, update)
        if rows and replace:
            stamp, _writer = _edit_stamp(_writer_id())
            rows = [{**r, _TX_SEQ: stamp + n} for n, r in enumerate(rows)]
            self._kept.append((table, rows, list(columns) + [_TX_SEQ]))
            self._keys[table] = [str(c) for c in replace]
        elif rows:
            self._kept.append((table, rows, list(columns)))
        return len(rows)

    def _merged(self, table: str, rows, columns, replace, update):
        """``rows`` with the stored values of their key outside ``update``."""
        keys = [str(c) for c in replace]
        found = self.rows(table, list(columns), where={
            keys[0]: [r.get(keys[0]) for r in rows]}) if (
                table in self._store().tables()) else []
        stored = {}
        for row in found:
            record = dict(zip(columns, row))
            stored[tuple(record[k] for k in keys)] = record
        out = []
        for row in rows:
            ident = tuple(_python(row.get(k)) for k in keys)
            if ident in stored:
                merged = dict(stored[ident])
                merged.update({c: row.get(c) for c in update})
                row = merged
            stored[ident] = dict(row)
            out.append(row)
        return out

    def update_rows(self, table: str, values: Mapping[str, Any], *,
                    where: Mapping[str, Any], key: Sequence[str]) -> int:
        """Change bookkeeping rows matching ``where``, for example to stamp
        an audit row as undone.

        An older ``measurements.db`` runs one ``UPDATE``. A store project
        changes nothing in place: it appends the matched rows again with
        ``values`` and a sequence number, and the table's view shows the
        latest version of each ``key``.

        :param table: the bookkeeping table.
        :param values: ``{column: new value}``.
        :param where: the rows to change, as for :meth:`rows`.
        :param key: the columns that identify one row of ``table``.
        :returns: the rows changed.
        """
        if self.where == "legacy":
            if not _legacy_columns(self._conn, table):
                return 0
            assign = ", ".join(f"{_legacy_quoted(c)} = ?" for c in values)
            changed = 0
            for chunk in _in_chunks(where):
                clause, params = _where_sql(chunk, legacy=True)
                changed += self._conn.execute(
                    f"UPDATE {_legacy_quoted(table)} SET {assign}{clause}",
                    [_python(v) for v in values.values()] + params).rowcount
            return changed
        reader = self._store()
        if table not in reader.tables():
            return 0
        names = [c for c in reader._columns(table) if c != _TX_SEQ]
        found = self.rows(table, names, where=where)
        if not found:
            return 0
        stamp, _writer = _edit_stamp(_writer_id())
        updated = []
        for number, row in enumerate(found):
            record = dict(zip(names, row))
            record.update({c: _python(v) for c, v in values.items()})
            record[_TX_SEQ] = stamp + number
            updated.append(record)
        self._kept.append((table, updated, names + [_TX_SEQ]))
        self._keys[table] = [str(c) for c in key]
        return len(updated)

    def _commit(self) -> None:
        """Make every write of a store transaction visible at once."""
        if not (self._edits or self._kept or self._declare):
            return
        for kind, rows in sorted(self._edits.items()):
            _publish_edit_file(self.path, kind, rows, tx=self.id)
        for table, rows, columns in self._kept:
            _publish_bookkeeping(self.path, table, rows, columns, tx=self.id)
        for table, key in self._keys.items():
            path = os.path.join(self.path, EDITS, _BOOKKEEPING,
                                _encoded(table), _TX_KEY)
            temporary = path + ".tmp"
            with builtins.open(temporary, "w", encoding="utf-8") as handle:
                json.dump(key, handle)
            _fsync(temporary)
            os.replace(temporary, path)
        if self._declare:
            _edit_folder(self.path)
            _append_lines(os.path.join(self.path, EDITS, _DECLARED),
                          self._declare)
        _write_commit_marker(self.path, self.id)
        _refresh_training(self.path, {(r["table"], r["column"])
                                      for rows in self._edits.values()
                                      for r in rows})

    def _close(self) -> None:
        """Release the reader and the legacy connection."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._conn is not None:
            _when_free(self._conn.close)
            self._conn = None


def _write_commit_marker(project: str, tx: str) -> None:
    """Write the marker that makes transaction ``tx`` visible: the commit."""
    folder = _edit_folder(project, _TRANSACTIONS)
    final = os.path.join(folder, f"{tx}.done")
    temporary = final + ".tmp"
    with builtins.open(temporary, "w", encoding="ascii") as handle:
        handle.write(_now())
    _fsync(temporary)
    os.replace(temporary, final)


@contextmanager
def transaction(project, *, timeout: float = 30.0) -> Iterator[Transaction]:
    """An all-or-nothing batch of reads, checks, edits and bookkeeping rows.

    Use it where a check and the writes it allows must not be split, for
    example promoting calls into a label column together with their audit
    rows::

        with store.transaction(project) as tx:
            if column in tx.columns("png_list"):
                raise ...
            tx.ensure_columns("png_list", {column: ""})
            tx.edit(rows, kind="promotion", source="rule:hits", ...)
            tx.append_rows("audit", audit, columns=..., ddl=...)

    Leaving the block commits; an exception rolls everything back and is
    raised again. See :class:`Transaction` for what each project keeps.

    :param project: a store project or an older ``measurements.db``.
    :param timeout: seconds a legacy write waits for SQLite's lock.
    :returns: the open transaction.
    :raises StoreError: for a project that takes no edits, or when another
        writer keeps the store's edit lock.
    """
    tx = Transaction(project, timeout=timeout)
    if tx.where == "legacy":
        from .database_concurrency import transaction as sqlite_transaction

        tx._conn = _legacy_connection(tx.path, timeout=timeout)
        try:
            with sqlite_transaction(tx._conn):
                yield tx
        finally:
            tx._close()
        return
    with _register_lock(tx.path, name=_EDIT_LOCK):
        try:
            yield tx
            tx._commit()
        finally:
            tx._close()


def _legacy_file(project: str, db: Optional[str]) -> str:
    """The older ``measurements.db`` beside a store project, or ``db``."""
    if db is not None:
        path = os.path.abspath(os.path.expanduser(os.fspath(db)))
        if not os.path.isfile(path) or _legacy_kind(path) != "sqlite":
            raise StoreError(_message(
                "{path} is not an older measurements.db", path=path))
        return path
    for name in _LEGACY_NAMES:
        found = os.path.join(project, name)
        if os.path.isfile(found):
            return found
    raise StoreError(_message(
        "{path} holds no older measurements.db to migrate", path=project))


def _same_value(held, value) -> bool:
    """Whether a shown value already equals an imported one."""
    held, value = _python(held), _python(value)
    if _missing(held):
        return False
    try:
        return float(held) == float(value)
    except (TypeError, ValueError):
        return str(held) == str(value)


def migrate_legacy(project, *, db: Optional[str] = None,
                   table: str = "png_list",
                   columns: Optional[Sequence[str]] = None,
                   author: Optional[str] = None) -> Dict[str, Any]:
    """Bring the label columns of an older ``measurements.db`` into the edit log.

    Run only on request. The label columns of the older file's ``table``
    (its columns that the store's own ``table`` lacks, or ``columns``) are
    declared with their SQLite types and every value becomes one edit with
    ``source="import"``, keyed by the table's identity (``png_path`` for
    ``png_list``), in one :func:`transaction`. The ``.db`` is only read and
    stays as it is. Cells the store already shows with the same value are
    skipped, so a second run records nothing.

    :param project: a store project folder.
    :param db: the older file; the ``measurements.db`` in ``project`` when
        None.
    :param table: the crop table whose label columns to import.
    :param columns: the columns to import; None imports every column the
        store's ``table`` lacks.
    :param author: recorded beside every imported edit.
    :returns: ``{"source", "columns", "edits"}``: the file read, the columns
        imported and the edits recorded.
    :raises StoreError: when ``project`` is not a store project, holds no
        ``table``, or no older file is found.
    """
    where, path = _edit_target(project)
    if where != "store":
        raise StoreError(_message(
            "{path} is not a store project; migrate_legacy brings an older "
            "file's labels into one", path=path))
    source = _legacy_file(path, db)
    identity = _identity(table)
    if identity is None:
        raise StoreError(_message(
            "migrate_legacy imports the labels of crop tables; {table} is "
            "not one", table=table))
    from .database_concurrency import _DIRECT_SQLITE

    direct = _DIRECT_SQLITE.set(True)
    try:
        conn = _legacy_connection(source, readonly=True)
    finally:
        _DIRECT_SQLITE.reset(direct)
    try:
        found = conn.execute(
            f"PRAGMA table_info({_legacy_quoted(table)})").fetchall()
        types = {row[1]: str(row[2] or "") for row in found}
        if identity not in types:
            raise StoreError(_message(
                "{table} in {path} has no {column} to key the labels by",
                table=table, path=source, column=identity))
        reader = Store(path, verify="none")
        try:
            if table not in reader._views:
                raise StoreError(_message(
                    "this store holds no {table} to label", table=table))
            base = set(reader._columns(table))
        finally:
            reader.close()
        wanted = [c for c in (columns if columns is not None else
                              [c for c in types if c not in base])
                  if c in types and c != identity]
        values: Dict[str, List[tuple]] = {}
        for name in wanted:
            values[name] = conn.execute(
                f"SELECT {_legacy_quoted(identity)}, {_legacy_quoted(name)} "
                f"FROM {_legacy_quoted(table)} WHERE {_legacy_quoted(name)} "
                f"IS NOT NULL AND {_legacy_quoted(identity)} IS NOT NULL "
                f"ORDER BY rowid").fetchall()
    finally:
        conn.close()
    recorded = 0
    with transaction(path) as tx:
        tx.ensure_columns(table, {name: types[name] for name in wanted})
        present = set(tx.columns(table))
        current: Dict[str, Dict[Any, Any]] = {}
        shown = [name for name in wanted if name in present]
        if shown:
            for row in tx.rows(table, [identity] + shown):
                for name, value in zip(shown, row[1:]):
                    current.setdefault(name, {})[row[0]] = value
        for name in wanted:
            rows = []
            for key, value in dict(values[name]).items():
                if _same_value(current.get(name, {}).get(key), value):
                    continue
                rows.append({"key": key, "value": value})
            recorded += tx.edit(rows, kind="import", source="import",
                                author=author, table=table, column=name)
    return {"source": source, "columns": wanted, "edits": recorded}



#: The read side for the GUI (unified-store step S6) starts here, one block
#: apart from the edit side: the shared Store per project, a per-thread twin,
#: the project locator, distinct values for filter lists and the export.
_SHARED_VERSION = 1

__all__ += ["locate", "shared", "release_shared", "fork", "distinct",
            "legacy_connection", "export", "interrupt"]

#: The open store of each project this process reads, keyed by its path.
_SHARED: Dict[str, Dict[str, Any]] = {}

#: Held while a view is created on first use. Twins of one store share its
#: connection, and two threads creating the same view collide in DuckDB.
_BUILD_LOCK = _threading.RLock()

#: Held while a thread gets its own cursor of a shared store (:attr:`Store._conn`).
_CURSOR_LOCK = _threading.Lock()

#: Cursors a shared store keeps for its threads; the one unused longest is let
#: go, and closes when its last read ends.
_THREAD_CURSORS = 64

#: Guards :data:`_SHARED`.
_SHARED_LOCK = _threading.Lock()

#: Seconds between two checks of a shared project's catalog on disk.
_SHARED_CHECK = 2.0

#: The most columns SQLite takes in one table; an export splits wider ones.
_SQLITE_COLUMNS = 2000


def locate(path) -> str:
    """The path :func:`open` takes, for a file or folder a user picked.

    Accepted are a store project folder (holding ``spacr.duckdb``), the
    ``spacr.duckdb`` file itself, a run folder whose ``measurements``
    folder is a store project, an older ``measurements.db`` (or
    ``.duckdb``, ``.parquetdb``) file, and a run or ``measurements``
    folder holding ``measurements.db``. A store wins over an older file
    in the same folder: a ``measurements.db`` path, whether the file exists
    or not, whose folder is a store project names that store
    (:func:`spacr.measurement_store.store_folder`).

    :param path: the file or folder.
    :returns: the absolute path of the project folder or the older file.
    :raises FileNotFoundError: when nothing there opens.
    """
    if path is None or not str(path).strip():
        raise FileNotFoundError("no project given")
    found = os.path.abspath(os.path.expanduser(str(path).strip()))
    from .measurement_store import store_folder

    folder = store_folder(found)
    if folder is not None:
        return folder
    if os.path.isfile(found):
        if os.path.basename(found) == CATALOG:
            return os.path.dirname(found)
        return found
    if os.path.isdir(found):
        if found.rstrip("/\\").lower().endswith(_LEGACY_PARQUET_SUFFIX):
            return found
        for candidate in (found, os.path.join(found, "measurements")):
            if os.path.isfile(os.path.join(candidate, CATALOG)):
                return candidate
        for candidate in (os.path.join(found, "measurements",
                                       "measurements.db"),
                          os.path.join(found, "measurements.db")):
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(
            f"{found} holds neither {CATALOG} nor measurements.db")
    raise FileNotFoundError(f"no such file or folder: {found}")


def _shared_stamp(project: str) -> Optional[tuple]:
    """Size and mtime of what a shared store was opened from."""
    target = project
    if os.path.isdir(project):
        catalog = os.path.join(project, CATALOG)
        target = catalog if os.path.isfile(catalog) else project
    found = _stat(target)
    return None if found is None else (found["bytes"], found["mtime_ns"])


def shared(project, *, verify: str = "quick",
           timeout: Optional[float] = None) -> Store:
    """The one open :class:`Store` of ``project`` in this process.

    Every screen reading the same project gets the same store, so the
    registry, the Parquet footers and the views are read once. The catalog
    (or the older file) is checked at most every two seconds; when it
    changed, the next call opens the project again. The store replaced
    then is not closed, so a query still running on it finishes.

    The store's connection belongs to the thread that asked first; a
    worker thread reads through :func:`fork`.

    :param project: anything :func:`locate` accepts.
    :param verify: as for :func:`open`, used when the store is opened.
    :param timeout: as for :func:`open`; it applies when the store is
        opened here, and a reader of an already shared store passes its
        own to :func:`legacy_connection`.
    :returns: the store.
    :raises FileNotFoundError: when nothing there opens.
    :raises StoreError: when the project does not open.
    """
    key = locate(project)
    now = time.monotonic()
    with _SHARED_LOCK:
        held = _SHARED.get(key)
        if held is not None and now - held["checked"] < _SHARED_CHECK:
            return held["store"]
        stamp = _shared_stamp(key)
        if held is not None and held["stamp"] == stamp:
            held["checked"] = now
            return held["store"]
        opened = Store(key, verify=verify, timeout=timeout)
        _SHARED[key] = {"store": opened, "stamp": stamp, "checked": now}
        return opened


def release_shared(project=None) -> None:
    """Close the shared store of ``project``, or of every project.

    :param project: anything :func:`locate` accepts; None closes all.
    """
    with _SHARED_LOCK:
        if project is None:
            keys = list(_SHARED)
        else:
            try:
                keys = [locate(project)]
            except FileNotFoundError:
                keys = [os.path.abspath(os.fspath(project))]
        for key in keys:
            held = _SHARED.pop(key, None)
            if held is not None:
                held["store"].close()


atexit.register(release_shared)


def fork(store: Store) -> Store:
    """A twin of ``store`` with its own DuckDB cursor, for another thread.

    The twin shares the registry, the views and the cached file handles,
    so it costs a cursor, not an open. Closing it closes only its cursor;
    ``twin.interrupt()`` stops the query it is running.

    :param store: an open store.
    :returns: the twin.
    """
    import copy

    twin = copy.copy(store)
    base = store._conn
    twin._lazy_legacy = None
    twin._cursors = None
    twin._nesting = _threading.local()
    twin._gate = _Gate()
    twin._duck = base.cursor() if base is not None else None
    return twin


def distinct(store: Store, table: str, column: str, *, where=None,
             limit: int = 1000) -> List[Any]:
    """The distinct values of one column, for a filter's drop-down list.

    A store reads them from the narrow key table when it holds the
    column, so a million-row table answers in milliseconds; an older
    SQLite file answers with SQLite itself. Nulls are left out.

    :param store: an open store.
    :param table: the table.
    :param column: the column.
    :param where: a SQL ``WHERE`` clause or a mapping, as for
        :meth:`Store.query`.
    :param limit: the most values returned.
    :returns: the values, sorted.
    :raises StoreError: when the table or the column is unknown.
    """
    store._known(table)
    names = list(store._table_columns(table)["name"])
    if column not in names:
        raise StoreError(f"{table} has no column {column!r}")
    limit = max(int(limit), 0)
    if _legacy_is_sqlite(store):
        quoted = _legacy_quoted(column)
        sql = (f"SELECT DISTINCT {quoted} FROM {_legacy_quoted(table)} "
               f"WHERE {quoted} IS NOT NULL")
        clause, params = _where_clause(where)
        if clause:
            sql += " AND (" + clause[len(" WHERE "):] + ")"
        sql += f" ORDER BY {quoted} LIMIT {limit}"
        with _legacy_reading(store.legacy, store.busy_timeout) as conn:
            return [row[0] for row in conn.execute(sql, params).fetchall()]
    source = table
    keys = _keys_name(table)
    clause, params = _where_clause(where)
    if not store.legacy and keys in store._views:
        held = set(store._columns(keys))
        if column in held and (where is None or (
                isinstance(where, Mapping) and set(where) <= held)):
            source = keys
    sql = (f"SELECT DISTINCT {_ident(column)} FROM {_ident(source)} WHERE "
           f"{_ident(column)} IS NOT NULL")
    if clause:
        sql += " AND (" + clause[len(" WHERE "):] + ")"
    sql += f" ORDER BY 1 LIMIT {limit}"
    result = store._arrow(sql, params or None, table=source)
    return [_python(v) for v in result.column(0).to_pylist()]


@contextmanager
def legacy_connection(store: Store, *, timeout: Optional[float] = None):
    """A read-only SQLite connection to an older project's ``measurements.db``.

    For readers that need SQLite's own dialect and ``rowid`` (the
    Database Browser pages an older file by it). The connection is
    opened ``mode=ro`` and closed on leaving the block.

    :param store: a store opened on an older SQLite file.
    :param timeout: seconds the connection waits for a lock another program
        holds, with the busy-wait of
        :func:`spacr.database_concurrency.connect` (``busy_timeout`` and the
        driver timeout both set). None uses the store's own wait, given to
        :func:`open` or :func:`shared`, else thirty seconds.
    :returns: a context manager yielding the connection.
    :raises StoreError: when the store is not an older SQLite file.
    """
    wait = timeout if timeout is not None else store.busy_timeout
    with _legacy_reading(_legacy_path(store), wait) as conn:
        yield conn


def _legacy_path(store: Store) -> str:
    """The SQLite file of a store opened on an older project.

    :param store: an open store.
    :returns: the file path.
    :raises StoreError: when the store is not an older SQLite file.
    """
    if not _legacy_is_sqlite(store):
        raise StoreError("legacy_connection needs an older SQLite project")
    return store.legacy


def _legacy_open(store: Store, timeout: Optional[float] = None):
    """The read-only connection of :func:`legacy_connection`, for a caller that closes it.

    :param store: a store opened on an older SQLite file.
    :param timeout: as for :func:`legacy_connection`.
    :returns: a :class:`sqlite3.Connection`; the caller closes it.
    :raises StoreError: when the store is not an older SQLite file.
    """
    wait = timeout if timeout is not None else store.busy_timeout
    return _legacy_sqlite_connection(_legacy_path(store), read_only=True,
                                     timeout=wait)


def _export_select(store: Store, table: str, columns, where, params,
                   order_by) -> tuple:
    """The SELECT of one export, in the dialect of the store's reader."""
    present = list(store._table_columns(table)["name"])
    wanted = present if not columns else list(columns)
    missing = [c for c in wanted if c not in present]
    if missing:
        raise StoreError(f"{table} has no column {missing[:5]}")
    sqlite = _legacy_is_sqlite(store)
    quote = _legacy_quoted if sqlite else _ident
    sql = (f"SELECT {', '.join(quote(c) for c in wanted)} FROM "
           f"{quote(table)}")
    clause, held = _where_clause(where)
    sql += clause
    order = []
    if order_by is not None:
        column, direction = (order_by if isinstance(order_by, (tuple, list))
                             else (order_by, "asc"))
        if column not in present:
            raise StoreError(f"{table} has no column {column!r}")
        order.append(quote(column) + (" DESC" if str(direction).lower()
                                      == "desc" else ""))
    if not store.legacy:
        sort = [c for c in (store._tables[table].get("sort_by") or [])
                if c in present]
        order += [quote(c) for c in ("plate", "well", *sort) if c in present]
    if order:
        sql += " ORDER BY " + ", ".join(order)
    return wanted, sql, list(held) + list(params or ())


def _export_batches(store: Store, table: str, columns, where, params,
                    order_by, batch_size: int):
    """The rows of one export as Arrow tables, never the whole result."""
    pa = _require("pyarrow")
    wanted, sql, held = _export_select(store, table, columns, where, params,
                                       order_by)
    if _legacy_is_sqlite(store):
        import pandas as pd

        declared = dict(_legacy_sqlite_columns(store.legacy, table))
        types = {"INTEGER": pa.int64(), "REAL": pa.float64(),
                 "TEXT": pa.string(), "BLOB": pa.binary()}
        schema = pa.schema([(c, types.get(_affinity(declared.get(c, "")),
                                          pa.string())) for c in wanted])
        with _legacy_reading(store.legacy, store.busy_timeout) as conn:
            for frame in pd.read_sql_query(sql, conn, params=held or None,
                                           chunksize=batch_size):
                yield _conformed(frame, schema)
        return
    yield from store._arrow_batches(sql, held or None, table=table,
                                    rows=int(batch_size))


def _affinity(declared: str) -> str:
    """SQLite's type affinity of a declared column type."""
    text = str(declared or "").upper()
    if "INT" in text:
        return "INTEGER"
    if "CHAR" in text or "CLOB" in text or "TEXT" in text:
        return "TEXT"
    if "BLOB" in text:
        return "BLOB"
    if "REAL" in text or "FLOA" in text or "DOUB" in text:
        return "REAL"
    return "NUMERIC"


def _conformed(frame, schema):
    """A pandas chunk of an older file as Arrow in one schema.

    A column whose values do not fit its declared type (SQLite stores
    what it is given) is written as text, never dropped.
    """
    pa = _require("pyarrow")
    arrays = []
    for field in schema:
        values = frame[field.name] if field.name in frame else None
        try:
            arrays.append(pa.array(values, type=field.type,
                                   from_pandas=True))
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
            arrays.append(pa.array(
                [None if v is None or v != v else str(v) for v in values],
                type=pa.string()))
    return pa.table(arrays, names=[f.name for f in schema])


def _csv_header(path: str, names) -> None:
    """Write a CSV header line the way Python's csv module quotes it."""
    import csv

    with builtins.open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(list(names))


def _sqlite_type(kind) -> str:
    """The declared SQLite type an Arrow type is exported as."""
    pa = _require("pyarrow")
    if pa.types.is_boolean(kind) or pa.types.is_integer(kind):
        return "INTEGER"
    if pa.types.is_floating(kind) or pa.types.is_decimal(kind):
        return "REAL"
    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return "BLOB"
    return "TEXT"


def _export_group(name: str, family: Optional[str], table: str) -> str:
    """The family group a column is exported under when a table is split."""
    text = str(family or name)
    text = text.replace("{compartment}_", "")
    if text.startswith(f"{table}_"):
        text = text[len(table) + 1:]
    head = text.split("_", 1)[0].strip("{}") or "other"
    return "".join(ch if ch.isalnum() else "_" for ch in head.lower())


def _export_split(store: Store, table: str, wanted: List[str]) -> List[tuple]:
    """``(sqlite table, columns)`` pairs for one exported table.

    One table when its columns fit SQLite; otherwise one table per feature
    family (the channel or measurement named first), each repeating the
    key columns, so every split table joins back on them.
    """
    if len(wanted) < _SQLITE_COLUMNS:
        return [(table, wanted)]
    keys = [c for c in ["plate", "well",
                        *(store._tables.get(table, {}).get("key_columns")
                          or [])] if c in wanted]
    if not keys and "rowid" not in wanted:
        keys = wanted[:1]
    families = {}
    try:
        recorded = store.columns(table)
        families = dict(zip(recorded["name"], recorded["family"]))
    except StoreError:
        pass
    groups: Dict[str, List[str]] = {}
    for column in wanted:
        if column in keys:
            continue
        groups.setdefault(_export_group(column, families.get(column), table),
                          []).append(column)
    room = _SQLITE_COLUMNS - 1 - len(keys)
    pieces = []
    for group, members in groups.items():
        chunks = [members[i:i + room] for i in range(0, len(members), room)]
        for number, chunk in enumerate(chunks, 1):
            suffix = group if len(chunks) == 1 else f"{group}_{number}"
            pieces.append((f"{table}__{suffix}", keys + chunk))
    return pieces


def export(project, target, *, fmt: str, tables=None, where=None,
           params=None, features=None, order_by=None,
           batch_size: int = 65536) -> Dict[str, Any]:
    """Stream tables of a project to a CSV, Parquet or SQLite file.

    Rows are read in batches of ``batch_size`` and written as they come,
    so memory stays bounded whatever the table's size. CSV and Parquet
    take one table; Parquet keeps the stored types. SQLite takes any
    number of tables; a table with 2,000 columns or more is split by
    feature family into ``<table>__<family>`` tables, each repeating the
    key columns, and the table ``spacr_export_tables`` lists the split.
    The file appears complete or not at all (written aside, then
    renamed).

    :param project: an open :class:`Store`, or anything :func:`locate`
        accepts.
    :param target: the file to write.
    :param fmt: ``"csv"``, ``"parquet"`` or ``"sqlite"``.
    :param tables: a table name or a list of them; None exports every
        table (SQLite only).
    :param where: a SQL ``WHERE`` clause or a mapping, as for
        :meth:`Store.query`, in the reader's dialect (SQLite's for an
        older SQLite file).
    :param params: the ``?`` parameters of ``where``.
    :param features: the columns to export; None exports every column.
    :param order_by: a column, or ``(column, "asc" or "desc")``; the
        rows otherwise come in the store's key order.
    :param batch_size: rows per batch.
    :returns: ``{"path", "rows", "tables"}``; ``tables`` maps each written
        table to its row count.
    :raises StoreError: for an unknown format, table or column, or more
        than one table to CSV or Parquet.
    """
    fmt = str(fmt).lower()
    if fmt not in ("csv", "parquet", "sqlite"):
        raise StoreError(f"fmt must be csv, parquet or sqlite; got {fmt!r}")
    held = project if isinstance(project, Store) else Store(locate(project))
    try:
        names = (held.tables() if tables is None else
                 [tables] if isinstance(tables, str) else list(tables))
        for name in names:
            held._known(name)
        if fmt != "sqlite" and len(names) != 1:
            raise StoreError(f"{fmt} takes one table; got {len(names)}")
        target = os.path.abspath(os.fspath(target))
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        pending = target + ".partial"
        if os.path.exists(pending):
            os.remove(pending)
        try:
            total, counts = _export_into(held, pending, fmt, names, where,
                                         params, features, order_by,
                                         int(batch_size))
            os.replace(pending, target)
        except BaseException:
            if os.path.exists(pending):
                os.remove(pending)
            raise
    finally:
        if held is not project:
            held.close()
    return {"path": target, "rows": int(total), "tables": counts}


def _export_into(store: Store, path: str, fmt: str, names: List[str], where,
                 params, features, order_by, batch_size: int) -> tuple:
    """Write the export to ``path``.

    :returns: ``(rows exported, {written table: its row count})``.
    """
    pa = _require("pyarrow")
    counts: Dict[str, int] = {}
    if fmt in ("csv", "parquet"):
        table = names[0]
        wanted = _export_select(store, table, features, where, params,
                                order_by)[0]
        writer, sink, rows = None, None, 0
        try:
            for chunk in _export_batches(store, table, wanted, where, params,
                                         order_by, batch_size):
                if writer is None:
                    if fmt == "csv":
                        from pyarrow import csv as pa_csv
                        _csv_header(path, chunk.schema.names)
                        sink = builtins.open(path, "ab")
                        writer = pa_csv.CSVWriter(
                            sink, chunk.schema,
                            write_options=pa_csv.WriteOptions(
                                include_header=False,
                                quoting_style="needed"))
                    else:
                        import pyarrow.parquet as pq
                        writer = pq.ParquetWriter(path, chunk.schema)
                writer.write_table(chunk.cast(writer.schema)
                                   if fmt == "parquet" else chunk)
                rows += chunk.num_rows
            if writer is None:
                empty = pa.table({c: pa.array([], pa.string())
                                  for c in wanted})
                if fmt == "csv":
                    _csv_header(path, wanted)
                else:
                    import pyarrow.parquet as pq
                    pq.write_table(empty, path)
        finally:
            if writer is not None:
                writer.close()
            if sink is not None:
                sink.close()
        counts[table] = rows
        return rows, counts
    import sqlite3

    conn = sqlite3.connect(path, timeout=30.0)
    total = 0
    try:
        conn.execute("CREATE TABLE spacr_export_tables (table_name TEXT, "
                     "source_table TEXT, columns INTEGER)")
        for table in names:
            wanted = _export_select(store, table, features, where, params,
                                    order_by)[0]
            pieces = _export_split(store, table, wanted)
            created = False
            rows = 0
            for chunk in _export_batches(store, table, wanted, where, params,
                                         order_by, batch_size):
                if not created:
                    for name, members in pieces:
                        kinds = ", ".join(
                            f"{_legacy_quoted(c)} "
                            f"{_sqlite_type(chunk.schema.field(c).type)}"
                            for c in members)
                        conn.execute(f"CREATE TABLE {_legacy_quoted(name)} "
                                     f"({kinds})")
                    created = True
                for name, members in pieces:
                    marks = ", ".join("?" for _ in members)
                    columns = [chunk.column(c).to_pylist() for c in members]
                    conn.executemany(
                        f"INSERT INTO {_legacy_quoted(name)} VALUES ({marks})",
                        zip(*columns))
                rows += chunk.num_rows
            if not created:
                for name, members in pieces:
                    conn.execute(f"CREATE TABLE {_legacy_quoted(name)} (" +
                                 ", ".join(_legacy_quoted(c)
                                           for c in members) + ")")
            conn.executemany("INSERT INTO spacr_export_tables VALUES (?, ?, ?)",
                             [(name, table, len(members))
                              for name, members in pieces])
            for name, _members in pieces:
                counts[name] = rows
            total += rows
        conn.commit()
    finally:
        conn.close()
    return total, counts


def interrupt(store: Store) -> None:
    """Stop the query a store (or a :func:`fork` of one) is running.

    The query raises in the thread that runs it; nothing else is touched.

    :param store: the store or its twin.
    """
    held = store._duck
    if held is not None:
        try:
            held.interrupt()
        except Exception:
            pass


#: Small read helpers for library readers (unified-store step S7). They stay
#: private: modules that read spaCR data take rows through them instead of
#: opening SQLite, and the public reading surface stays as S6 left it.
_S7_READ_HELPERS = 1


def _select_rows(store: Store, table: str, columns, *, distinct: bool = False,
                 where=None, params=None, order_by=None,
                 limit: Optional[int] = None):
    """Rows of some columns of one table, as Python tuples.

    An older SQLite file answers with SQLite itself, so values keep the types
    SQLite stores; a store project answers in DuckDB.

    :param store: an open store.
    :param table: the table.
    :param columns: the column names to select.
    :param distinct: select ``DISTINCT`` rows.
    :param where: a SQL ``WHERE`` clause or a mapping, as for
        :meth:`Store.query`.
    :param params: the ``?`` values of a SQL ``where`` string.
    :param order_by: column names to sort by; none leaves the order open.
    :param limit: the most rows; None returns all.
    :returns: a list of tuples, one per row.
    :raises StoreError: when the table or a column is unknown.
    """
    store._known(table)
    present = list(store._table_columns(table)["name"])
    wanted = list(columns)
    missing = [c for c in wanted + list(order_by or ()) if c not in present]
    if missing:
        raise StoreError(f"{table} has no column {missing[:5]}")
    sqlite = _legacy_is_sqlite(store)
    quote = _legacy_quoted if sqlite else _ident
    sql = (f"SELECT {'DISTINCT ' if distinct else ''}"
           f"{', '.join(quote(c) for c in wanted)} FROM {quote(table)}")
    clause, held = _where_clause(where)
    params = list(params or ()) + held
    sql += clause
    if order_by:
        sql += " ORDER BY " + ", ".join(quote(c) for c in order_by)
    if limit is not None:
        sql += f" LIMIT {max(int(limit), 0)}"
    if sqlite:
        with _legacy_reading(store.legacy, store.busy_timeout) as conn:
            return [tuple(row) for row in conn.execute(sql, params).fetchall()]
    result = store._arrow(sql, params or None, table=table)
    columns_ = [result.column(i).to_pylist() for i in range(len(wanted))]
    return [tuple(_python(v) for v in row) for row in zip(*columns_)]


def _like(store: Store) -> str:
    """The case-insensitive ``LIKE`` operator of the store's SQL dialect.

    SQLite's ``LIKE`` ignores ASCII case; DuckDB's does not and spells the
    same test ``ILIKE``.

    :param store: an open store.
    :returns: ``"LIKE"`` for an older SQLite file, ``"ILIKE"`` otherwise.
    """
    return "LIKE" if _legacy_is_sqlite(store) else "ILIKE"


def _select_frame(store: Store, table: str, columns, **kwargs):
    """:func:`_select_rows` as a DataFrame, typed as ``pandas.read_sql_query`` types it.

    :param store: an open store.
    :param table: the table.
    :param columns: the column names to select.
    :param kwargs: passed to :func:`_select_rows`.
    :returns: a DataFrame with ``columns`` in the order given.
    """
    import pandas as pd

    rows = _select_rows(store, table, columns, **kwargs)
    frame = pd.DataFrame.from_records(rows, columns=list(columns),
                                      coerce_float=True)
    for position, name in enumerate(columns):
        if name in ("object_key", "parent_cell_key", "cell_key"):
            frame[name] = _exact_column(row[position] for row in rows)
    return frame


def _sql_frame(store: Store, sql: str, params=None):
    """The result of one SELECT as a DataFrame, in the store's own dialect.

    An older SQLite file answers with SQLite itself and
    ``pandas.read_sql_query`` typing; a store project answers in DuckDB.

    :param store: an open store.
    :param sql: the SELECT.
    :param params: its ``?`` values.
    :returns: a DataFrame.
    """
    import pandas as pd

    if _legacy_is_sqlite(store):
        with _legacy_reading(store.legacy, store.busy_timeout) as conn:
            return pd.read_sql_query(sql, conn, params=params)
    return store.sql(sql, params)


def _relations(store: Store) -> List[str]:
    """The names a reader may select from: tables, and views of an older file.

    :param store: an open store.
    :returns: the names, sorted.
    """
    if not _legacy_is_sqlite(store):
        return store.tables()
    with _legacy_reading(store.legacy, store.busy_timeout) as conn:
        return [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]


def _relation_columns(store: Store, name: str) -> List[tuple]:
    """``(column, type)`` of a table, or of a view of an older SQLite file.

    :param store: an open store.
    :param name: the table or view.
    :returns: the pairs in stored order; the type is SQLite's declared type
        for an older file.
    :raises StoreError: when there is no such table or view.
    """
    if not _legacy_is_sqlite(store):
        if name.endswith("_labeled"):
            store._labels()
        return [tuple(row) for row in store._table_columns(name).itertuples(
            index=False, name=None)]
    with _legacy_reading(store.legacy, store.busy_timeout) as conn:
        rows = conn.execute(
            f"PRAGMA table_info({_legacy_quoted(name)})").fetchall()
    if not rows:
        raise _StoreAbsent(f"no table {name!r}; this store holds "
                         f"{_relations(store)}")
    return [(row[1], row[2]) for row in rows]


def read_frame(project, sql: Optional[str] = None, *, table: Optional[str] = None,
               columns=None, where=None, params=None,
               timeout: Optional[float] = None):
    """Rows of a project as a DataFrame, whichever kind of project it is.

    Give either ``sql`` (one SELECT) or ``table`` (with optional ``columns``
    and ``where``). An older SQLite file answers with SQLite itself and
    ``pandas.read_sql_query`` typing, waiting up to ``timeout`` for a lock;
    a store project answers in DuckDB, on its views, with its stored types.

    :param project: an open :class:`Store`, or anything :func:`locate`
        accepts (the project's shared store is used).
    :param sql: a SELECT, with ``?`` for each value of ``params``.
    :param table: the table to read when ``sql`` is not given.
    :param columns: the columns of ``table``; None reads every column.
    :param where: a SQL ``WHERE`` clause or a mapping, as for
        :meth:`Store.query`, in the reader's dialect.
    :param params: the ``?`` values of ``sql``, or of a ``where`` string.
    :param timeout: seconds to wait for a lock an older file's writer
        holds; None uses the store's own wait.
    :returns: a DataFrame.
    :raises StoreError: when both or neither of ``sql`` and ``table`` are
        given, or a table or column is unknown.
    """
    import pandas as pd

    if (sql is None) == (table is None):
        raise StoreError("read_frame needs exactly one of sql and table")
    opened = project if isinstance(project, Store) else shared(project)
    sqlite = _legacy_is_sqlite(opened)
    values = list(params) if params is not None else None
    if table is not None:
        present = [name for name, _ in _relation_columns(opened, table)]
        wanted = list(columns) if columns is not None else present
        missing = [c for c in wanted if c not in present]
        if missing:
            raise StoreError(f"{table} has no column {missing[:5]}")
        quote = _legacy_quoted if sqlite else _ident
        clause, held = _where_clause(where)
        sql = (f"SELECT {', '.join(quote(c) for c in wanted)} "
               f"FROM {quote(table)}{clause}")
        values = list(params or ()) + held
    if sqlite:
        wait = timeout if timeout is not None else opened.busy_timeout
        with _legacy_reading(opened.legacy, wait) as conn:
            return pd.read_sql_query(sql, conn, params=values)
    return opened.sql(sql, values or None)


#: A chunk size no table reaches, for reading one table in one frame.
_ALL_ROWS = 2**31 - 1


def _table_frame(store: Store, table: str, **kwargs):
    """One whole table as one DataFrame, typed as the store's reader types it.

    :param store: an open store.
    :param table: the table.
    :param kwargs: passed to :meth:`Store._frames` (``limit`` and so on).
    :returns: the DataFrame.
    :raises StoreError: when the store has no such table.
    """
    frames = list(store._frames(table, chunksize=_ALL_ROWS, **kwargs))
    if len(frames) == 1:
        return frames[0]
    pd = _require("pandas")
    return pd.concat(frames, ignore_index=True)


def _count_rows(store: Store, table: str, where=None) -> int:
    """The number of rows of ``table``; an older SQLite file counts with SQLite.

    :meth:`Store.count` counts an older file through DuckDB, which refuses a
    column whose values do not fit its declared type; SQLite does not.

    :param store: an open store.
    :param table: the table.
    :param where: a SQL ``WHERE`` clause or a mapping.
    :returns: the row count.
    :raises StoreError: when the store has no such table.
    """
    if not _legacy_is_sqlite(store):
        return store.count(table, where)
    store._known(table)
    clause, params = _where_clause(where)
    with _legacy_reading(store.legacy, store.busy_timeout) as conn:
        return int(conn.execute(
            f"SELECT COUNT(*) FROM {_legacy_quoted(table)}{clause}",
            params).fetchone()[0])


#: The relative error each stored float width may differ by when two stores
#: hold the same values (:func:`compare`): half the width of the type's own
#: step, so a value rounded to float16 or float32 still counts as equal.
_COMPARE_RELATIVE = {"16": 2.0 ** -10, "half": 2.0 ** -10, "float": 2.0 ** -23,
                     "real": 2.0 ** -23, "32": 2.0 ** -23}


def _compare_tolerance(*stored: str) -> float:
    """The relative tolerance for columns stored as the given types."""
    best = 0.0
    for kind in stored:
        text = str(kind).lower()
        if "double" in text or "64" in text:
            continue
        for key, relative in _COMPARE_RELATIVE.items():
            if key in text:
                best = max(best, relative)
                break
    return best


def compare(first, second, *, tables=None) -> Dict[str, Any]:
    """Compare the tables of two projects: rows, columns and values.

    Tables found in both projects are compared; rows are paired in the
    order of ``plate``, ``well``, ``object_key`` and ``timeID`` (those the
    table has). For each column both hold, the report gives the largest
    absolute difference of a numeric column and the tolerance allowed by
    its stored type (zero for integers, text and double; the type's own
    rounding step, relative to the column's largest value, for float32 and
    float16), or the number of differing values for any other column.

    :param first: an open :class:`Store`, or anything :func:`locate`
        accepts.
    :param second: the same, for the project to compare with.
    :param tables: one table name or a list; None compares every table
        both hold.
    :returns: ``{"ok", "only_first", "only_second", "tables"}``; each entry
        of ``tables`` holds ``rows`` (a pair), ``only_first`` and
        ``only_second`` columns, ``columns`` (``max_diff``, ``tolerance``,
        ``differing`` and ``ok`` per column) and ``ok``.
    :raises StoreError: when a named table is not in both projects.
    """
    stores = [p if isinstance(p, Store) else Store(locate(p))
              for p in (first, second)]
    try:
        held = [set(s.tables()) for s in stores]
        if tables is None:
            names = sorted(held[0] & held[1])
        else:
            names = [tables] if isinstance(tables, str) else list(tables)
            for name in names:
                if name not in held[0] or name not in held[1]:
                    raise StoreError(_message(
                        "table {table} is not in both projects", table=name))
        report: Dict[str, Any] = {
            "only_first": sorted(held[0] - held[1]),
            "only_second": sorted(held[1] - held[0]), "tables": {}}
        for name in names:
            report["tables"][name] = _compare_table(stores[0], stores[1], name)
        report["ok"] = (not report["only_first"] and not report["only_second"]
                        and all(t["ok"] for t in report["tables"].values()))
        return report
    finally:
        for s, given in zip(stores, (first, second)):
            if s is not given:
                s.close()


def _compare_table(first: Store, second: Store, table: str) -> Dict[str, Any]:
    """One table's part of :func:`compare`."""
    cols = [s.columns(table).set_index("name")["stored_type"].to_dict()
            for s in (first, second)]
    common = [c for c in cols[0] if c in cols[1]]
    order = [c for c in ("plate", "well", "object_key", "timeID") if c in common]
    clause = (" ORDER BY " + ", ".join(f'"{c}"' for c in order)) if order else ""
    rows = (first.count(table), second.count(table))
    out: Dict[str, Any] = {
        "rows": rows, "columns": {},
        "only_first": [c for c in cols[0] if c not in cols[1]],
        "only_second": [c for c in cols[1] if c not in cols[0]]}
    for column in common:
        if rows[0] != rows[1]:
            break
        pair = [s.sql(f'SELECT "{column}" AS v FROM "{table}"{clause}')["v"]
                .reset_index(drop=True) for s in (first, second)]
        numeric = all(p.dtype.kind in "iuf" for p in pair)
        if numeric:
            a, b = (p.astype("float64") for p in pair)
            same_null = a.isna() & b.isna()
            diff = (a - b).abs().where(~same_null)
            bad_null = int((a.isna() != b.isna()).sum())
            top = float(np.nanmax(np.abs(np.concatenate(
                [a.to_numpy(), b.to_numpy()])))) if len(a) and not (
                    a.isna().all() and b.isna().all()) else 0.0
            tol = _compare_tolerance(cols[0][column], cols[1][column]) * top
            worst = float(diff.max()) if diff.notna().any() else 0.0
            differing = bad_null + int((diff > tol).sum())
            out["columns"][column] = {"max_diff": worst, "tolerance": tol,
                                      "differing": differing,
                                      "ok": differing == 0}
        else:
            a, b = (p.astype(object).where(p.notna(), None) for p in pair)
            differing = int(sum(1 for x, y in zip(a, b) if x != y))
            out["columns"][column] = {"max_diff": None, "tolerance": 0.0,
                                      "differing": differing,
                                      "ok": differing == 0}
    out["ok"] = (rows[0] == rows[1] and not out["only_first"]
                 and not out["only_second"]
                 and all(c["ok"] for c in out["columns"].values()))
    return out


def _older_tables(path: str) -> Dict[str, Dict[str, Any]]:
    """The tables of an older ``measurements.db`` that hold rows, read from the file itself.

    :param path: the SQLite file; a store project beside it is not consulted.
    :returns: per table its ``rows`` and its ``columns``.
    """
    import sqlite3

    found: Dict[str, Dict[str, Any]] = {}
    with contextlib.closing(sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as con:
        for (name,) in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE "
                "'sqlite_%' AND name NOT LIKE '_spacr_write_queue%' ORDER BY name").fetchall():
            quoted = _legacy_quoted(name)
            rows = int(con.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
            if rows:
                found[name] = {"rows": rows, "columns": [
                    row[1] for row in con.execute(f"PRAGMA table_info({quoted})")]}
    return found


def _older_rows(path: str, older: Mapping[str, Any], name: str):
    """One table of an older ``measurements.db`` as stored, read from the file itself.

    :param path: the SQLite file.
    :param older: its tables, from :func:`_older_tables`.
    :param name: the table.
    :returns: the rows, or None when ``older`` lacks the table.
    """
    import sqlite3

    import pandas as pd

    if name not in older:
        return None
    with contextlib.closing(sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as con:
        return pd.read_sql_query(f"SELECT * FROM {_legacy_quoted(name)}", con)


def migrate_sqlite(db, *, settings: Optional[Mapping[str, Any]] = None
                   ) -> Dict[str, Any]:
    """Convert a classic ``measurements.db`` into a store project beside it.

    Every per-object table Measure owns is written, well by well, through
    :func:`write_table` (the same writer Measure itself saves with, so the
    result equals what a run of today would have written), then registered.
    The ``.db`` is only read and is kept. Afterwards each table's rows in
    the store are counted and checked against the rows of the ``.db``.

    :param db: the ``measurements.db`` file, or the folder holding it.
    :param settings: the run settings to record with the run; ``{}`` when
        None.
    :returns: ``{"project", "tables"}``; ``tables`` maps each migrated table
        to ``{"source", "store"}`` row counts.
    :raises StoreError: when no ``measurements.db`` is found, nothing could
        be written, or a table's row count differs afterwards.
    """
    from .measure import _MEASURE_STORE_SKIP, _write_measure_store
    from .measurement_store import write_rows
    from .resume import MEASURE_OWNED_TABLES

    found = _legacy_file(os.path.abspath(os.path.expanduser(os.fspath(db))),
                         os.fspath(db) if os.path.isfile(os.fspath(db)) else None)
    project = os.path.dirname(found)
    older = _older_tables(found)
    if not older:
        raise StoreError(_message("could not write a store project from {path}",
                                  path=found))

    read = functools.partial(_older_rows, found, older)
    existed = os.path.isfile(os.path.join(project, CATALOG))
    entries = set(os.listdir(project))
    write = set(older)
    if existed:
        held = Store(project, verify="none")
        try:
            for name in sorted(set(older) & set(held.tables())):
                if ("plateID" in older[name]["columns"]
                        and "plateID" not in list(held.columns(name)["name"])):
                    if held.count(name) != older[name]["rows"]:
                        raise StoreError(_message(
                            "row counts differ after migrating: {what}",
                            what=f"{name}: {older[name]['rows']} rows in the .db, "
                                 f"{held.count(name)} in the store"))
                else:
                    write.discard(name)
        finally:
            held.close()
    owned = MEASURE_OWNED_TABLES - _MEASURE_STORE_SKIP
    keyed = {name for name in write if name in owned and "prcfo" in older[name]["columns"]}
    try:
        if existed:
            _drop_tables(project, sorted(write))
        for name in sorted(write - keyed):
            write_rows(project, name, read(name), register=False)
        if keyed and _write_measure_store(found, dict(settings or {}), tables=keyed,
                                          read=read) is None:
            raise StoreError(_message("could not write a store project from {path}",
                                      path=found))
        if write:
            register(project)
        held = Store(project, verify="none")
        try:
            counts = {name: {"source": older[name]["rows"],
                             "store": held.count(name) if name in held.tables() else 0}
                      for name in older}
        finally:
            held.close()
        wrong = [f"{n}: {c['source']} rows in the .db, {c['store']} in the store"
                 for n, c in counts.items() if n in write and c["source"] != c["store"]]
        if wrong:
            raise StoreError(_message("row counts differ after migrating: {what}",
                                      what="; ".join(wrong)))
    except BaseException:
        if not existed:
            _undo_migration(project, entries)
        raise
    return {"project": project, "tables": counts}


def _undo_migration(project: str, entries: set) -> None:
    """Remove what a failed migration wrote, the catalog first.

    :func:`migrate_sqlite` calls this only for a folder that was not a store
    project, so the ``.db`` stays in use. In a project an earlier version
    migrated without some tables, or without their ``plateID``, it writes
    those tables from the kept ``.db`` and leaves the others as they are.

    :param project: the measurements folder.
    :param entries: the names the folder held before.
    """
    import shutil

    release_shared(project)
    new = sorted(set(os.listdir(project)) - entries, key=lambda n: n != CATALOG)
    for name in new:
        path = os.path.join(project, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)


__all__ += ["compare", "migrate_sqlite"]


def well_outputs(dst, plate, well, kind=None, *, store=None):
    """The outputs of one well of a run as ``(kind, location)`` (item 1094).

    Public; see :func:`spacr.well_outputs.well_outputs` for the kinds and
    whether each location is a path or a store table name. Same answer on the
    split layout and on the one-store layout of item 1077.

    :param dst: the run output folder.
    :param plate: the plate.
    :param well: the well.
    """
    from .well_outputs import well_outputs as _impl

    return _impl(dst, plate, well, kind, store=store)


def drop_well_outputs(dst, plate, well, kind, only=None):
    """Remove one kind of output of one well only (item 1094); ``only`` limits it to those locations (item 1125).

    Public; takes the register lock for store tables and the ledger lock for
    plate-store labels, so it is safe while another process writes other
    wells. See :func:`spacr.well_outputs.drop_well_outputs`.

    :param dst: the run output folder.
    :param plate: the plate.
    :param well: the well.
    :param kind: the output kind, as in :func:`well_outputs`.
    """
    from .well_outputs import drop_well_outputs as _impl

    return _impl(dst, plate, well, kind, only=only)


__all__ += ["well_outputs", "drop_well_outputs"]


def null_type_columns(project, *, wells: Sequence[str] = (),
                      snapshot: Optional[Mapping[str, tuple]] = None
                      ) -> List[Dict[str, Any]]:
    """Every registered part column of the Parquet null type, read-only (item 1192).

    A store written before item 1192 may hold an added column whose values
    were all null in the null type (a B1 refill's ``owner_status``, in the
    refilled part and in the parts it backfilled). Only the catalog (opened
    read-only) and the Parquet footers are read; nothing is written.

    :param project: the store folder (holding ``spacr.duckdb``).
    :param wells: only the parts of these wells (spelled ``B3``); every well
        when empty (item 1203).
    :param snapshot: :func:`snapshot_parts` the parts are checked against
        before each is read; taken here when None (item 1203).
    :returns: one dict per column found, ``{"table", "path", "column",
        "declared"}``; ``path`` is relative to the store and ``declared`` the
        Arrow type name of :func:`spacr.store_columns.declared`, or None when
        the column is not declared.
    :raises spacr.store.StoreError: when the folder holds no store catalog,
        or a part changed or disappeared during the scan (``store changed
        during scan: <part>``).
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    from .store_columns import declared_type

    project = os.path.abspath(os.fspath(project))
    catalog = os.path.join(project, CATALOG)
    if not os.path.isfile(catalog):
        raise StoreError(f"{project}: no store catalog {CATALOG}")
    conn = _connect(catalog, read_only=True)
    try:
        parts = conn.execute(
            "SELECT table_name, path, well FROM spacr_files WHERE kind = "
            "'parquet' ORDER BY table_name, plate, well, path").fetchall()
    finally:
        conn.close()
    parts = [(t, r) for t, r, w in parts if _in_wells(str(w), wells)]
    if snapshot is None:
        snapshot = snapshot_parts(project, wells=wells)
    found = []
    for table, rel in parts:
        main = table[:-len(_KEYS)] if table.endswith(_KEYS) else table
        _before_read(project, rel)
        check_parts(project, snapshot, [rel])
        try:
            schema = pq.read_schema(os.path.join(project, rel))
        except (OSError, pa.ArrowException):
            check_parts(project, snapshot, [rel])
            raise
        for field in schema:
            if pa.types.is_null(field.type):
                found.append({"table": table, "path": rel,
                              "column": field.name,
                              "declared": declared_type(main, field.name)})
    return found


def repair_null_types(project, *, apply: bool = False,
                      wells: Sequence[str] = ()) -> Dict[str, Any]:
    """Rewrite null-typed DECLARED columns of registered parts to their declared types (item 1192).

    Without ``apply`` this only reports (:func:`null_type_columns`). With
    ``apply`` each part holding a declared null-typed column is cast to the
    declared type through the register's own transaction (under the
    register lock; every rewritten part is kept beside it until the catalog
    commits and put back when it does not), its catalog fingerprint,
    ``spacr_columns`` and the views follow. An undeclared null-typed
    column is reported and never rewritten.

    :param project: the store folder.
    :param apply: rewrite the declared columns; False (the default) writes
        nothing.
    :param wells: only the parts of these wells (spelled ``B3``) are
        scanned and rewritten; every well when empty (item 1203).
    :returns: ``{"found": [...], "repaired": [...], "undeclared": [...]}``,
        each a list of :func:`null_type_columns` rows; ``repaired`` is empty
        without ``apply``.
    :raises spacr.store.StoreError: when a part changed or disappeared during
        the scan (``store changed during scan: <part>``).
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    from .store_columns import arrow_type

    project = os.path.abspath(os.fspath(project))
    snapshot = snapshot_parts(project, wells=wells)
    found = null_type_columns(project, wells=wells, snapshot=snapshot)
    undeclared = [r for r in found if r["declared"] is None]
    fixable = [r for r in found if r["declared"] is not None]
    if not apply or not fixable:
        return {"found": found, "repaired": [], "undeclared": undeclared}
    with _register_lock(project):
        _restore_widened(project)
        check_parts(project, snapshot)
        found = null_type_columns(project, wells=wells, snapshot=snapshot)
        undeclared = [r for r in found if r["declared"] is None]
        fixable = [r for r in found if r["declared"] is not None]
        by_part: Dict[tuple, Dict[str, str]] = {}
        for row in fixable:
            by_part.setdefault((row["table"], row["path"]), {})[
                row["column"]] = row["declared"]
        conn = _connect(os.path.join(project, CATALOG))
        widened: List[tuple] = []
        try:
            conn.execute("BEGIN TRANSACTION")
            schemas: Dict[str, Any] = {}
            for (table, rel), types in by_part.items():
                schema = pq.read_schema(os.path.join(project, rel)
                                        ).remove_metadata()
                target = pa.schema([
                    f.with_type(arrow_type(types[f.name]))
                    if f.name in types else f for f in schema])
                _widen_registered(conn, project, rel, target, table, widened)
                schemas[table] = target
            for table, schema in schemas.items():
                if table.endswith(_KEYS) or table.endswith(_ROWS):
                    continue
                for position, field in enumerate(schema):
                    conn.execute(
                        "UPDATE spacr_columns SET stored_type = ?, "
                        "compute_type = ? WHERE table_name = ? AND "
                        "column_name = ? AND stored_type = 'null'",
                        [str(field.type), str(field.type), table,
                         field.name])
            _rebuild_views(conn, project, sorted(schemas))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            for full, backup in reversed(widened):
                _put_back(backup, full)
            raise
        finally:
            conn.close()
        for _full, backup in widened:
            _remove(backup)
    return {"found": found, "repaired": fixable, "undeclared": undeclared}


#: DuckDB type name -> numpy dtype name, for the integer-type repair.
_DUCK_NUMPY = {"TINYINT": "int8", "UTINYINT": "uint8", "SMALLINT": "int16",
               "USMALLINT": "uint16", "INTEGER": "int32",
               "UINTEGER": "uint32", "BIGINT": "int64", "UBIGINT": "uint64",
               "FLOAT": "float32", "DOUBLE": "float64"}


def _integer_type_plan(conn) -> Dict[str, Any]:
    """The plan of :func:`repair_integer_types`, read from an open catalog (1.6.0.2).

    For every main table and every integer measurement it holds
    (:func:`spacr.store_columns.integer_measurement`): its stored type, the
    type the current writer gives it (per well :func:`_fitted_dtype` from
    the declared type, the wells promoted together as a register of them
    all promotes them, :func:`_promoted_type`), whether its key table holds
    it in that type, and per value why it could not be cast.
    """
    from .store_columns import integer_measurement

    tables = [r[0] for r in conn.execute(
        "SELECT DISTINCT table_name FROM spacr_files ORDER BY table_name"
    ).fetchall() if not (str(r[0]).endswith(_KEYS)
                         or str(r[0]).endswith(_ROWS))]
    views = {r[0] for r in conn.execute(
        "SELECT table_name FROM information_schema.tables").fetchall()}
    plan: Dict[str, Any] = {"changes": [], "refused": [], "unchanged": []}
    for table in tables:
        if table not in views:
            continue
        described = {r[0]: str(r[1]) for r in conn.execute(
            f"DESCRIBE {_ident(table)}").fetchall()}
        keys = _keys_name(table)
        key_types = ({r[0]: str(r[1]) for r in conn.execute(
            f"DESCRIBE {_ident(keys)}").fetchall()} if keys in views else {})
        for name, duck in described.items():
            start = integer_measurement(name)
            if start is None or duck not in _DUCK_NUMPY:
                continue
            column = _ident(name)
            floating = duck in ("FLOAT", "DOUBLE")
            finite = f"isfinite({column})" if floating else "TRUE"
            nan = (f"count(*) FILTER (WHERE isnan({column}))" if floating
                   else "0")
            inf = (f"count(*) FILTER (WHERE isinf({column}))" if floating
                   else "0")
            fractional = (f"count(*) FILTER (WHERE isfinite({column}) AND "
                          f"{column} <> round({column}))" if floating
                          else "0")
            wells = conn.execute(
                f"SELECT plate, well, count(*), count({column}), {nan}, "
                f"{inf}, {fractional}, "
                f"min({column}) FILTER (WHERE {finite}), "
                f"max({column}) FILTER (WHERE {finite}) "
                f"FROM {_ident(table)} GROUP BY plate, well "
                f"ORDER BY plate, well").fetchall()
            rows = sum(int(w[2]) for w in wells)
            missing = sum(int(w[2]) - int(w[3]) + int(w[4]) for w in wells)
            infinite = sum(int(w[5]) for w in wells)
            fraction = sum(int(w[6]) for w in wells)
            lows = [float(w[7]) for w in wells if w[7] is not None]
            highs = [float(w[8]) for w in wells if w[8] is not None]
            entry = {"table": table, "column": name,
                     "stored": _DUCK_NUMPY[duck], "rows": rows,
                     "nulls": missing,
                     "min": min(lows) if lows else None,
                     "max": max(highs) if highs else None,
                     "wells": len(wells),
                     "keys": (_DUCK_NUMPY.get(key_types[name], key_types[name])
                              if name in key_types else None)}
            if infinite or fraction:
                why = []
                if fraction:
                    why.append(f"{fraction} value(s) not whole")
                if infinite:
                    why.append(f"{infinite} infinite value(s)")
                plan["refused"].append({**entry, "why": "; ".join(why)})
                continue
            target = None
            for well in wells:
                low = np.nan if well[7] is None else float(well[7])
                high = np.nan if well[8] is None else float(well[8])
                fitted = np.dtype(_fitted_dtype(start, "int", low, high))
                target = (fitted if target is None
                          else np.promote_types(target, fitted))
            target_name = (np.dtype(start) if target is None
                           else target).name
            entry["target"] = target_name
            if (entry["stored"] == target_name
                    and entry["keys"] == target_name):
                plan["unchanged"].append(entry)
            else:
                plan["changes"].append(entry)
    return plan


def repair_integer_types(project, *, apply: bool = False) -> Dict[str, Any]:
    """Store every integer measurement as the current writer does: a nullable integer in the key table too (1.6.0.2).

    A store written before 1.6.0.2 holds an integer measurement
    (:data:`spacr.store_columns.INTEGER_MEASUREMENTS`, e.g.
    ``cytoplasm_euler_number``) as float16 wherever some object had no
    value, and then leaves it out of the key table; the current writer
    stores it as a nullable integer (:func:`_integer_start`). This brings
    each such column to the type the current writer gives it.

    Without ``apply`` only the plan is read (the catalog read-only; a sealed
    store stays sealed and untouched). With ``apply``: a plan that refuses a
    column (a value that is not whole, or infinite) changes nothing. The
    tables to change are unsealed (:func:`spacr.store_seal.unseal`); under
    the register lock each main part is cast exactly (NaN becomes NULL,
    :func:`_conformed_part`, only the named columns may change type), each
    key part is written again from its main part with the column in the
    place the writer puts it (:func:`_rebuilt_keys`), the catalog rows,
    ``spacr_columns`` and the views follow, and one ``spacr_runs`` row
    (``repair-integer-types-<time>``) records the changes, all in one
    transaction; a failure puts every part back. The tables that were
    sealed are sealed again (also after a failure).

    :param project: the store folder (``<run>/measurements``).
    :param apply: rewrite the store; False (the default) writes nothing.
    :returns: ``{"store", "applied", "changes", "refused", "unchanged",
        "run_id", "sealed_again"}``; each change names the table, column,
        stored type, target type, key table type (None when absent), rows,
        null rows, wells and value range.
    """
    from .store_seal import seal, sealed_tables, unseal

    root = _store_root(project)
    catalog = os.path.join(root, CATALOG)
    conn = _connect(catalog, read_only=True)
    try:
        conn.execute(f"SET file_search_path = {_literal(root)}")
        plan = _integer_type_plan(conn)
        sealed = set(sealed_tables(conn))
    finally:
        conn.close()
    result: Dict[str, Any] = {"store": root, "applied": False, **plan,
                              "run_id": None, "sealed_again": []}
    if not apply or plan["refused"] or not plan["changes"]:
        return result
    by_table: Dict[str, Dict[str, str]] = {}
    for change in plan["changes"]:
        by_table.setdefault(change["table"], {})[change["column"]] = (
            change["target"])
    touched = sorted(set(by_table) | {_keys_name(t) for t in by_table})
    reseal = sorted(sealed & set(touched))
    try:
        if reseal:
            unseal(root, reseal)
        with _register_lock(root):
            _restore_widened(root)
            conn = _connect(catalog)
            widened: List[tuple] = []
            try:
                conn.execute("BEGIN TRANSACTION")
                conn.execute(f"SET file_search_path = {_literal(root)}")
                recorded = {r[0]: json.loads(r[1] or "[]") for r in conn.execute(
                    "SELECT name, key_columns FROM spacr_tables").fetchall()}
                for table, types in sorted(by_table.items()):
                    _retype_table(conn, root, table, types,
                                  recorded.get(table) or [], widened)
                    for name, kind in types.items():
                        conn.execute(
                            "UPDATE spacr_columns SET stored_type = ?, "
                            "compute_type = ? WHERE table_name = ? AND "
                            "column_name = ?", [kind, kind, table, name])
                _rebuild_views(conn, root, touched)
                run_id = "repair-integer-types-" + datetime.datetime.now(
                    datetime.timezone.utc).strftime("%Y-%m-%d_%H%M%S")
                from . import __version__ as version

                conn.execute(
                    "INSERT OR REPLACE INTO spacr_runs (run_id, started_at, "
                    "spacr_version, settings, code_sha) VALUES (?, ?, ?, ?, ?)",
                    [run_id, _now(), str(version), json.dumps(
                        {"operation": "spacr store repair-types",
                         "changes": plan["changes"]}, default=str,
                        sort_keys=True), _code_sha()])
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                for full, backup in reversed(widened):
                    _put_back(backup, full)
                raise
            finally:
                conn.close()
            for _full, backup in widened:
                _remove(backup)
        result.update(applied=True, run_id=run_id)
        for change in plan["changes"]:
            _log.info(_message(
                "store {store}: {table}.{column} {old} -> {new} ({rows} rows, "
                "{nulls} null), key table {keys} -> {new} (run {run})",
                store=root, table=change["table"], column=change["column"],
                old=change["stored"], new=change["target"],
                rows=change["rows"], nulls=change["nulls"],
                keys=change["keys"] or "absent", run=run_id))
    finally:
        if reseal and not _tables_sealed(root, reseal):
            seal(root, reseal)
            result["sealed_again"] = reseal
    return result


def _tables_sealed(root: str, tables: Sequence[str]) -> bool:
    """Whether every one of ``tables`` is sealed in the store at ``root``."""
    from .store_seal import sealed_tables

    conn = _connect(os.path.join(root, CATALOG), read_only=True)
    try:
        return set(tables) <= set(sealed_tables(conn))
    finally:
        conn.close()


def _retype_table(conn, root: str, table: str, types: Mapping[str, str],
                  key_columns: Sequence[str], widened: List[tuple]) -> None:
    """Cast ``types``' columns in every part of ``table`` and write its key parts again (1.6.0.2).

    Each main part goes through :func:`_widen_registered` with only these
    columns allowed to change type; each key part is then rebuilt from its
    main part (:func:`_rebuilt_keys`) with the columns :func:`_write_keys`
    keeps, a column new to it placed as :func:`_evolved_keys` places an
    added one, its old file kept beside it until the commit.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    rows = conn.execute(
        "SELECT path, plate, well FROM spacr_files WHERE table_name = ? AND "
        "kind = 'parquet' ORDER BY plate, well, path", [table]).fetchall()
    for rel, _plate, _well in rows:
        full = os.path.join(root, rel)
        schema = pq.read_schema(full).remove_metadata()
        target = pa.schema([f.with_type(pa.from_numpy_dtype(np.dtype(
            types[f.name]))) if f.name in types else f for f in schema])
        _widen_registered(conn, root, rel, target, table, widened,
                          retypes=list(types))
        _renew_keys(conn, root, rel, table, list(types), key_columns, widened)


def _renew_keys(conn, root: str, rel: str, table: str, changed: Sequence[str],
                key_columns: Sequence[str], backups: List[tuple]):
    """Write the key part of a rewritten main part again, when ``changed`` touches its columns.

    :param conn: the open catalog transaction.
    :param root: the store folder.
    :param rel: the main part, as it is now.
    :param table: its table.
    :param changed: the columns of it that were replaced, retyped, added or
        taken out.
    :param key_columns: the key columns of the table.
    :param backups: gets ``(path, kept old file)`` of the key part.
    :returns: the key part's Arrow schema, or None when it stays as it is or
        there is none.
    """
    import shutil

    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    prefix = f"tables/{table}/"
    if not rel.startswith(prefix):
        return None
    key_rel = f"tables/{_keys_name(table)}/{rel[len(prefix):]}"
    if not conn.execute("SELECT 1 FROM spacr_files WHERE path = ? AND kind = 'parquet'",
                        [key_rel]).fetchone():
        return None
    target = pq.read_schema(os.path.join(root, rel)).remove_metadata()
    key_full = os.path.join(root, key_rel)
    old = pq.read_schema(key_full).remove_metadata()
    if not any(n in old.names or (n in target.names and not pa.types.is_floating(
            target.field(n).type)) for n in changed):
        return None
    names = [n for n in old.names if n not in _KEY_EXTRA
             and (n in target.names or n not in changed)]
    _schema, names = _evolved_keys(old, names, [n for n in target.names if n in set(changed)],
                                   target, key_columns)
    backup = f"{key_full}{_WIDEN_BACKUP}{uuid.uuid4().hex}"
    try:
        os.link(key_full, backup)
    except OSError:
        shutil.copy2(key_full, backup)
    backups.append((key_full, backup))
    _rebuilt_keys(root, key_full, os.path.join(root, rel), names, target, target)
    written = pq.read_schema(key_full).remove_metadata()
    found = _fingerprint(key_full)
    conn.execute(
        "UPDATE spacr_files SET sha256 = ?, bytes = ?, mtime_ns = ?, "
        "content_digest = ?, schema_digest = ? WHERE path = ?",
        [found["sha256"], int(found["bytes"]), int(found["mtime_ns"]),
         found["sha256"], _schema_digest(written), key_rel])
    return written


#: Rows per streamed batch of :func:`compare_parts`.
_COMPARE_ROWS = 65536


def _aligned_chunks(first, second, rows: int):
    """Yield equal-length Arrow tables of two streams of record batches.

    ``first`` and ``second`` yield record batches over the same rows; a
    batch of either may end anywhere, so each yielded pair is cut to the
    shorter. Only one batch of each is held at a time.
    """
    pa = _require("pyarrow")
    left = right = None
    one, two = iter(first), iter(second)
    while True:
        if left is None or left.num_rows == 0:
            left = next(one, None)
        if right is None or right.num_rows == 0:
            right = next(two, None)
        if left is None or right is None:
            return
        size = min(left.num_rows, right.num_rows, rows)
        if size == 0:
            continue
        yield (pa.Table.from_batches([left.slice(0, size)]),
               pa.Table.from_batches([right.slice(0, size)]))
        left, right = left.slice(size), right.slice(size)


def _unequal(a, b) -> int:
    """How many rows of two Arrow arrays of one type and length differ (:func:`_differing`)."""
    return int(np.count_nonzero(_differing(a, b)))


def _differing(a, b) -> np.ndarray:
    """Which rows of two Arrow arrays of one type and length differ, a boolean array.

    Exact: a float is compared bit for bit (NaN equals NaN, ``-0.0`` does
    not equal ``0.0``), a null only equals a null.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    a = a.combine_chunks() if isinstance(a, pa.ChunkedArray) else a
    b = b.combine_chunks() if isinstance(b, pa.ChunkedArray) else b
    nulls = np.asarray(a.is_null()) != np.asarray(b.is_null())
    if pa.types.is_floating(a.type):
        x = np.asarray(a.fill_null(0).to_numpy(zero_copy_only=False))
        y = np.asarray(b.fill_null(0).to_numpy(zero_copy_only=False))
        width = {2: np.uint16, 4: np.uint32, 8: np.uint64}[x.dtype.itemsize]
        differ = x.view(width) != y.view(width)
        differ &= ~(np.isnan(x) & np.isnan(y))
        differ &= ~(np.asarray(a.is_null()) & np.asarray(b.is_null()))
        return differ | nulls
    try:
        same = pc.equal(a, b)
    except (pa.ArrowNotImplementedError, pa.ArrowInvalid, TypeError):
        return np.full(len(a), not a.equals(b))
    return ~np.asarray(same.fill_null(True)) | nulls


def _main_table(path: str, table: Optional[str]) -> Optional[str]:
    """The main table of a part (``cell`` for ``cell__keys``), from ``table`` or its path."""
    if table is None:
        parts = os.path.normpath(path).split(os.sep)
        if "tables" in parts[:-1]:
            table = parts[len(parts) - 1 - parts[::-1].index("tables") + 1]
    if table is None:
        return None
    return table[:-len(_KEYS)] if table.endswith(_KEYS) else table


def compare_parts(before, after, *, table: Optional[str] = None,
                  declared_columns: Sequence[str] = (),
                  rows: int = _COMPARE_ROWS,
                  patched: Optional[Mapping[str, Sequence[int]]] = None,
                  widened: Sequence[str] = ()) -> Dict[str, Any]:
    """Compare one Parquet part with its earlier copy, streamed (item 1195).

    The one comparison of a part with its earlier copy:
    :func:`store_diff` and :func:`repair_dtype_drift` both use it. Both
    files are read a batch at a time over the columns ``before`` holds,
    never whole. A part is unchanged in the sense of the additive schema
    evolution when it has the same rows in the same order, every column
    ``before`` holds keeps its type and its values exactly (floats bit for
    bit, NaN equal to NaN, null equal to null), and every column ``after``
    adds is declared for the table
    (:func:`spacr.store_columns.declared`, the columns the writer derives,
    ``field`` and ``object_key``, or ``declared_columns``). A column whose type changed is
    listed in ``retyped`` and compared after casting ``after`` back to the
    earlier type and ``before`` up to the new one: it counts as a mismatch
    unless both casts reproduce the other file's values exactly (a float16
    widened to float32 passes; a float32 value that is not
    ``float32(float16(value))`` does not).

    :param before: the earlier copy of the part (a path).
    :param after: the part now (a path).
    :param table: the part's table; read from ``tables/<table>/`` in the
        path when None.
    :param declared_columns: further column names an added column may have
        (a writer's ``adds_columns``).
    :param rows: rows per streamed batch.
    :param patched: ``column -> part rows`` a repair put new values in
        (``spacr store repair-inf``, item 1201): a change there is counted
        in ``patched``, not a violation; a change anywhere else still is.
    :param widened: columns a repair widened on purpose (item 1201): their
        type change is not a violation, their values still must cast back
        exactly.
    :returns: ``{"before", "after", "table", "rows_before", "rows_after",
        "added", "undeclared", "removed", "retyped": {column: [before
        type, after type]}, "mismatched": {column: rows}, "patched":
        {column: rows}, "violations": [...], "ok"}``. ``violations`` names
        every way ``after`` is not ``before`` plus declared columns other
        than a type change; ``retyped`` columns are violations too, unless
        named in ``widened``.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    pq = _require("pyarrow.parquet")
    from .store_columns import declared, declared_type

    first, second = pq.ParquetFile(before), pq.ParquetFile(after)
    old = first.schema_arrow.remove_metadata()
    new = second.schema_arrow.remove_metadata()
    main = _main_table(os.fspath(after), table)
    allowed = (set(declared(main)) if main else set()) | set(
        _WRITER_DERIVED) | set(declared_columns)
    old_names, new_names = set(old.names), set(new.names)
    added = [n for n in new.names if n not in old_names]
    report: Dict[str, Any] = {
        "before": os.fspath(before), "after": os.fspath(after),
        "table": table or main, "rows_before": first.metadata.num_rows,
        "rows_after": second.metadata.num_rows, "added": added,
        "undeclared": [n for n in added if n not in allowed
                       and not (main and declared_type(main, n))],
        "removed": [n for n in old.names if n not in new_names],
        "retyped": {}, "mismatched": {}, "patched": {}}
    allowed_rows = {n: np.asarray(sorted(r), dtype=np.int64)
                    for n, r in (patched or {}).items()}
    shared = [n for n in old.names if n in new_names]
    for name in shared:
        if old.field(name).type != new.field(name).type:
            report["retyped"][name] = [str(old.field(name).type),
                                       str(new.field(name).type)]
    if report["rows_before"] == report["rows_after"] and shared:
        counts = dict.fromkeys(shared, 0)
        fixed = dict.fromkeys(shared, 0)
        start = 0
        for left, right in _aligned_chunks(
                first.iter_batches(batch_size=rows, columns=shared),
                second.iter_batches(batch_size=rows, columns=shared), rows):
            for name in shared:
                a, b = left.column(name), right.column(name)
                if a.type == b.type:
                    differ = _differing(a, b)
                else:
                    try:
                        back = pc.cast(b, a.type, safe=False)
                        up = pc.cast(a, b.type, safe=False)
                    except (pa.ArrowInvalid, pa.ArrowNotImplementedError):
                        counts[name] += left.num_rows
                        continue
                    differ = _differing(a, back) | _differing(up, b)
                if name in allowed_rows and differ.any():
                    here = np.flatnonzero(differ) + start
                    known = np.isin(here, allowed_rows[name])
                    fixed[name] += int(np.count_nonzero(known))
                    counts[name] += int(np.count_nonzero(~known))
                else:
                    counts[name] += int(np.count_nonzero(differ))
            start += left.num_rows
        report["mismatched"] = {n: c for n, c in counts.items() if c}
        report["patched"] = {n: c for n, c in fixed.items() if c}
    violations = []
    if report["rows_before"] != report["rows_after"]:
        violations.append(f"rows {report['rows_before']} -> "
                          f"{report['rows_after']}")
    violations += [f"removed column {n}" for n in report["removed"]]
    violations += [f"type of {n} changed {t[0]} -> {t[1]}"
                   for n, t in report["retyped"].items()
                   if n not in set(widened)]
    violations += [f"{c} value(s) of {n} changed"
                   for n, c in report["mismatched"].items()]
    violations += [f"undeclared added column {n}"
                   for n in report["undeclared"]]
    report["violations"] = violations
    report["ok"] = not violations
    return report


def _store_root(path) -> str:
    """The absolute store folder ``path``, refused when it holds no store (item 1195d).

    A store is a folder holding the catalog or a ``tables`` folder (a
    partial copy of a store's files). A run folder is not a store: its
    store is ``<run>/measurements``.

    :param path: the folder named as a store.
    :returns: its absolute path.
    :raises StoreError: when it holds neither, naming ``<path>/measurements``
        when that holds a catalog.
    """
    root = os.path.abspath(os.fspath(path))
    if (os.path.isfile(os.path.join(root, CATALOG))
            or os.path.isdir(os.path.join(root, "tables"))):
        return root
    child = os.path.join(root, "measurements")
    if os.path.isfile(os.path.join(child, CATALOG)):
        raise StoreError(f"no store found at {root}; did you mean {child}?")
    raise StoreError(f"no store found at {root} (no {CATALOG} and no tables "
                     "folder)")


def _unsealed(path) -> str:
    """The store folder of ``path`` with its sealed tables put back as parts.

    A maintenance function reads and rewrites the Parquet parts; it calls
    this first, so a sealed store (:mod:`spacr.store_seal`) is unsealed.
    """
    from .store_seal import unseal

    root = _store_root(path)
    unseal(root)
    return root


def _part_index(root: str) -> Dict[str, tuple]:
    """``relative path -> (table, plate, well)`` of a store's Parquet parts.

    The registered parts of a store holding a catalog; otherwise (a partial
    copy of some of its files, mirroring their paths) every
    ``tables/<table>/plate=<P>/well=<W>/*.parquet`` file under ``root``.
    """
    catalog = os.path.join(root, CATALOG)
    if os.path.isfile(catalog):
        conn = _connect(catalog, read_only=True)
        try:
            return {r[0]: (r[1], str(r[2]), str(r[3])) for r in conn.execute(
                "SELECT path, table_name, plate, well FROM spacr_files "
                "WHERE kind = 'parquet' ORDER BY path").fetchall()}
        finally:
            conn.close()
    found = {}
    for path in sorted(glob.glob(os.path.join(
            root, "tables", "*", "plate=*", "well=*", "*.parquet"))):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        bits = rel.split("/")
        found[rel] = (bits[1], bits[2][len("plate="):],
                      bits[3][len("well="):])
    return found


def _reference_index(root: str) -> Tuple[Dict[str, tuple], List[str]]:
    """The parts of a reference that exist on disk, and those its catalog lists but lacks (item 1195d).

    A reference may be a partial file set holding a copy of the catalog,
    which lists every part of the plate: only the parts present on disk
    are compared; a listed part that is not is "absent from reference".

    :param root: the reference folder.
    :returns: ``(relative path -> (table, plate, well) of the parts on
        disk, sorted relative paths the catalog lists that are not)``.
    """
    listed = _part_index(root)
    present = {rel: where for rel, where in listed.items()
               if os.path.isfile(os.path.join(root, rel))}
    return present, sorted(rel for rel in listed if rel not in present)


def _key_columns_of(root: str, table: str) -> Optional[List[str]]:
    """The key columns the catalog of ``root`` records for ``table``, or None without one."""
    catalog = os.path.join(root, CATALOG)
    if not os.path.isfile(catalog):
        return None
    conn = _connect(catalog, read_only=True)
    try:
        found = conn.execute("SELECT key_columns FROM spacr_tables WHERE name = ?",
                             [str(table)]).fetchone()
    finally:
        conn.close()
    return None if found is None else list(json.loads(found[0] or "[]"))


def compare_fields(before, after, rewritten: Sequence[int], *,
                   key_columns: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compare the key columns of a part's rows outside the rewritten fields (item 1207).

    A refill writeback rewrites a whole well's part, but only the refilled
    and seam fields may change: every other field's rows must keep their
    ``object_key`` and their key columns (``mitotic``, the genotype, the
    ownership status). Rows are matched by ``object_key``; a row's field is
    its ``field`` column, else ``(object_key >> 20) & (2**24 - 1)``.

    :param before: the earlier copy of the part (a path).
    :param after: the part now (a path).
    :param rewritten: the fields the writeback rewrote on purpose.
    :param key_columns: the columns compared; by default every column of
        ``before`` that is not a float, ``object_key`` aside.
    :returns: ``{"rows_compared", "removed", "added", "changed": {column:
        rows}, "fields": {field: {column or "removed"/"added": rows}},
        "violations"}``; a part without ``object_key`` gives
        ``{"skipped": reason, "violations": []}``.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    old = pq.ParquetFile(before).schema_arrow
    new = pq.ParquetFile(after).schema_arrow
    if "object_key" not in old.names or "object_key" not in new.names:
        return {"skipped": "no object_key column", "violations": []}
    if key_columns is None:
        key_columns = [f.name for f in old if not pa.types.is_floating(f.type)]
    columns = [c for c in dict.fromkeys(["object_key", *key_columns])
               if c in old.names and c in new.names]
    with_field = "field" in columns
    first = pq.read_table(before, columns=columns).to_pandas()
    second = pq.read_table(after, columns=columns).to_pandas()
    for path, rows in ((before, first), (after, second)):
        _require_unique_keys(os.fspath(path), rows)
    skip = {int(f) for f in rewritten}

    def kept(frame):
        """The rows outside the rewritten fields, indexed by object_key."""
        keys = frame["object_key"].to_numpy(np.int64)
        field = (frame["field"].to_numpy(np.int64) if with_field
                 else (keys >> 20) & (2 ** 24 - 1))
        out = frame.assign(_field=field)[~np.isin(field, list(skip))]
        return out.set_index("object_key")

    first, second = kept(first), kept(second)
    shared = first.index.intersection(second.index)
    fields: Dict[int, Dict[str, int]] = {}
    for name, keys, frame in (("removed", first.index.difference(second.index), first),
                              ("added", second.index.difference(first.index), second)):
        for field in frame.loc[keys, "_field"]:
            entry = fields.setdefault(int(field), {})
            entry[name] = entry.get(name, 0) + 1
    changed: Dict[str, int] = {}
    left, right = first.loc[shared], second.loc[shared]
    for column in columns:
        if column in ("object_key", "field"):
            continue
        x = left[column].astype(object)
        y = right[column].astype(object)
        differs = ~((x == y) | (x.isna() & y.isna())).to_numpy(bool)
        if differs.any():
            changed[column] = int(differs.sum())
            for field in left["_field"].to_numpy()[differs]:
                entry = fields.setdefault(int(field), {})
                entry[column] = entry.get(column, 0) + 1
    violations = [f"field {field} {what} in {rows} row(s)"
                  for field, entry in sorted(fields.items())
                  for what, rows in sorted(entry.items())]
    return {"rows_compared": int(len(shared)),
            "removed": int(len(first.index.difference(second.index))),
            "added": int(len(second.index.difference(first.index))),
            "changed": changed, "fields": {str(k): v for k, v in sorted(fields.items())},
            "violations": violations}


def store_diff(before, after, refilled_wells: Sequence[str] = (), *,
               declared_columns: Sequence[str] = (),
               patched: Optional[Mapping[str, Any]] = None,
               fields: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Compare a store with its earlier copy, part by part (item 1195b).

    Checks a per-well rewrite of a store (a refill writeback): every part
    of a well NOT in ``refilled_wells`` must have the same rows, the same
    values and types in the columns it held, and only declared added
    columns (:func:`compare_parts`). A refilled well's parts are compared
    and reported but not held to that. ``before`` may be a whole store
    (holding a catalog) or a partial copy of some of its files at the same
    relative paths; only parts present in both are compared, and a part
    missing from ``after`` is a violation. Without a catalog in ``before``
    a part only ``after`` holds is listed, never a violation; with one, it
    is a violation outside the refilled wells. Every part is streamed.

    Item 1195d: a partial ``before`` that holds a copy of the catalog
    (which lists every part of the plate) is compared over the parts that
    exist on disk; a part its catalog lists that is not on disk is listed
    in ``absent`` ("absent from reference"), never opened and never a
    violation. A folder holding no store is refused
    (:func:`_store_root`), naming ``<folder>/measurements`` when that is
    the store.

    :param before: the earlier store folder, or a folder of its copied files.
    :param after: the store folder now.
    :param refilled_wells: the wells the rewrite replaced on purpose.
    :param declared_columns: further column names an added column may have
        (:func:`compare_parts`).
    :param patched: what a repair changed on purpose (``spacr store
        repair-inf`` writes it, item 1201): ``{"parts": {path: {column:
        [part rows]}}, "widened": {table: [columns]}}``. Those values may
        differ and those columns may be wider (:func:`compare_parts`);
        everything else must be as it was.
    :param fields: the fields the writeback rewrote in the refilled wells
        (the refilled and seam fields, item 1207). Given, every main-table
        part of a refilled well is also held, row by row, outside them: a
        row added, removed or with a changed key column (the catalog's key
        columns of the table) in another field is a violation
        (:func:`compare_fields`, ``"fields"`` in the part's report).
    :returns: ``{"parts": [compare_parts reports, each with "plate",
        "well", "refilled"], "missing": [...], "new": [...], "absent":
        [...], "violations": [...], "ok"}``.
    :raises StoreError: when ``before`` or ``after`` holds no store.
    """
    before, after = _unsealed(before), _unsealed(after)
    refilled = {str(w) for w in refilled_wells}
    old, absent = _reference_index(before)
    new = _part_index(after)
    whole = os.path.isfile(os.path.join(before, CATALOG))
    parts, missing, added, violations = [], [], [], []
    for rel in sorted((set(old) | set(new)) - set(absent)):
        table, plate, well = new.get(rel) or old[rel]
        held = well in refilled
        if rel in old and rel in new and os.path.isfile(
                os.path.join(after, rel)):
            report = compare_parts(
                os.path.join(before, rel), os.path.join(after, rel),
                table=table, declared_columns=declared_columns,
                patched=((patched or {}).get("parts") or {}).get(rel),
                widened=((patched or {}).get("widened") or {}).get(table, ()))
            report.update(path=rel, plate=plate, well=well, refilled=held)
            parts.append(report)
            if not held:
                violations += [f"{plate}/{well} {table} {rel}: {v}"
                               for v in report["violations"]]
            elif fields is not None and "__" not in table:
                report["fields"] = compare_fields(
                    os.path.join(before, rel), os.path.join(after, rel),
                    fields, key_columns=_key_columns_of(after, table))
                violations += [f"{plate}/{well} {table} {rel}: {v}"
                               for v in report["fields"]["violations"]]
        elif rel in old:
            missing.append(rel)
            if not held:
                violations.append(f"{plate}/{well} {table} {rel}: part "
                                  "missing from the store")
        else:
            added.append(rel)
            if whole and not held:
                violations.append(f"{plate}/{well} {table} {rel}: part not "
                                  "in the earlier store")
    return {"parts": parts, "missing": missing, "new": added,
            "absent": absent, "violations": violations, "ok": not violations}


def store_diff_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``spacr store-diff <before> <after> --well W [--fields F,G] [--declare COLUMN]`` (item 1195b).

    Prints one line per compared part (``OK``, ``REFILLED`` or ``FAIL``
    with what changed) and one per part missing or new. With ``--fields``
    (item 1207) each part of a refilled well also gets a ``FIELDS`` line:
    the key-column changes in the fields not named, each a violation.

    :param argv: arguments after ``store-diff``; ``sys.argv[1:]`` when None.
    :returns: 0 when every part outside the refilled wells is unchanged
        (same rows, values and types; only declared columns added), 1 on
        any violation, 2 when a folder cannot be read.
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="spacr store-diff",
        description="Compare a spaCR store with its earlier copy (a whole "
                    "store or the copied files). Every part outside the "
                    "refilled wells must keep its rows, its values and "
                    "types, and add only declared columns. Read-only.")
    parser.add_argument("before", help="the earlier store, or a folder of "
                                       "its files at the same paths")
    parser.add_argument("after", help="the store now")
    parser.add_argument("--well", action="append", default=[],
                        help="a well rewritten on purpose (repeatable)")
    parser.add_argument("--declare", action="append", default=[],
                        help="a column the rewrite may add besides the "
                             "registry's (repeatable)")
    parser.add_argument("--fields", action="append", default=None,
                        help="fields of the refilled wells the rewrite "
                             "changed on purpose, refilled and seam "
                             "(\"12,57\", repeatable): every other field's "
                             "rows must keep their key columns")
    parser.add_argument("--patched", default=None,
                        help="the patched.json a repair-inf wrote: the "
                             "values it changed and the columns it widened "
                             "on purpose")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        patched = None
        if args.patched:
            with builtins.open(args.patched, encoding="utf-8") as handle:
                patched = json.load(handle)
        fields = None if args.fields is None else sorted({
            int(f) for text in args.fields for f in str(text).split(",")
            if f.strip()})
        result = store_diff(args.before, args.after, args.well,
                            declared_columns=args.declare, patched=patched,
                            fields=fields)
    except (OSError, ValueError, StoreError) as error:
        print(f"spacr store-diff: {error}", file=sys.stderr)
        return 2
    for part in result["parts"]:
        state = ("REFILLED" if part["refilled"]
                 else "OK" if part["ok"] else "FAIL")
        detail = "; ".join(part["violations"]) or (
            f"added {', '.join(part['added'])}" if part["added"] else
            "patched " + ", ".join(f"{n} ({c} row(s))" for n, c in
                                   part["patched"].items())
            if part["patched"] else
            "widened " + ", ".join(part["retyped"]) if part["retyped"] else
            "identical rows, values and types")
        print(f"{state} {part['plate']}/{part['well']} {part['table']} "
              f"{part['path']}: {detail}")
        checked = part.get("fields")
        if checked is not None:
            print(f"FIELDS {part['plate']}/{part['well']} {part['table']}: "
                  + ("; ".join(checked["violations"]) or
                     f"{checked.get('rows_compared', 0)} row(s) outside the "
                     "rewritten fields unchanged"))
    for rel in result["missing"]:
        print(f"MISSING {rel}")
    for rel in result["new"]:
        print(f"NEW {rel}")
    for rel in result["absent"]:
        print(f"ABSENT {rel}: absent from reference (listed in its catalog, "
              "not on disk); not compared")
    print(f"{len(result['parts'])} part(s) compared; "
          f"{len(result['absent'])} absent from reference; "
          f"{len(result['violations'])} violation(s)")
    return 0 if result["ok"] else 1


def _compute_type(kind) -> str:
    """The ``spacr_columns`` compute type of a stored type: float16 computes as float32."""
    pa = _require("pyarrow")
    return "float32" if pa.types.is_float16(kind) else str(kind)


def _widen_pending(project: str, live, targets, widen: List[Dict[str, Any]]) -> None:
    """Add to ``widen`` the parts still narrower than a pending conform's type (item 1203b).

    :param project: the store folder.
    :param live: :func:`_part_index` of the store.
    :param targets: ``table -> {column: type}`` the repair narrows back;
        those columns are left alone.
    :param widen: the parts to widen (:func:`repair_dtype_drift`), extended.
    """
    pq = _require("pyarrow.parquet")
    pa = _require("pyarrow")
    for entry in pending_conform(project):
        table, name = entry["table"], entry["column"]
        if name in targets.get(table, {}):
            continue
        wide = _arrow_float(entry["dtype"])
        for rel, where in sorted(live.items()):
            if where[0] != table:
                continue
            schema = pq.read_schema(os.path.join(project, rel))
            kind = schema.field(name).type if name in schema.names else None
            if (kind is None or not pa.types.is_floating(kind)
                    or kind.bit_width >= wide.bit_width):
                continue
            found = next((w for w in widen if w["path"] == rel), None)
            if found is None:
                found = {"path": rel, "table": table, "columns": {}}
                widen.append(found)
            found["columns"][name] = [_numpy_name(kind), entry["dtype"]]


def repair_dtype_drift(project, reference, *, wells: Sequence[str] = (),
                       apply: bool = False,
                       conform_others: bool = False) -> Dict[str, Any]:
    """Narrow columns a backfill widened back to their stored type (item 1195).

    A register before item 1195 widened registered parts (a float16 column
    to float32) when a new part held a wider type. ``reference`` is the
    store before (or a folder of copies of the overwritten files at the
    same relative paths). Each registered part with a reference copy is
    compared (:func:`compare_parts`): it is restorable when the rows are
    the same, every value is exactly the reference value (a widened float
    casts back to it bit for bit), only declared columns were added, and
    no column was removed. Its widened columns then go back to the
    reference type, values bit-identical. The parts of ``wells`` (the
    refilled wells) are not held to the reference. A registered part of a
    restored table that still holds a restored column in another type (the
    refilled well's own part) is listed in ``others``; ``conform_others``
    casts it to the restored type (a float rounded to it, a value that
    would overflow refuses) so the table keeps one schema; without it,
    ``apply`` refuses while any are left.

    Item 1201: a column the repair would narrow back to float16 is kept
    as wide as it is, for the whole table, when any registered part holds
    a value float16 cannot keep (beyond its range, which float16 would
    store as inf, or rounded by more than 1 % of the values' SD); it is
    listed in ``kept``, and the parts still holding it as float16 are
    widened (``widen``), exactly, so the table keeps one schema.

    Without ``apply`` nothing is written. With it every part is rewritten
    through the register transaction (under the register lock; each old
    file is kept until the catalog commits and put back when it does not),
    each restored part is compared with its reference again before the
    commit, and ``spacr_columns`` and the views follow.

    Item 1195d: every table and part the store and the reference both
    hold is compared; a reference that is a partial file set holding a
    copy of the catalog contributes only the parts on disk, and the parts
    its catalog lists that are not on disk are listed in ``absent``. A
    folder holding no store is refused (:func:`_store_root`). A refused
    part keeps its type changes in ``retyped``, so they are reported with
    the refusal (item 1195c).

    :param project: the store folder.
    :param reference: the earlier store, or a folder of its files.
    :param wells: the refilled wells, not held to the reference.
    :param apply: rewrite the store.
    :param conform_others: also cast the ``others`` parts, and widen the
        parts still narrower than a pending conform (:func:`pending_conform`,
        item 1203b), which clears it.

    :returns: ``{"restore": [{"path", "table", "columns": {column:
        [now, restored]}}], "others": [same], "refused": [compare
        reports], "absent": [paths], "unchanged": int, "kept": [{"table",
        "column", "type", "reason", "path"}], "widen": [same as restore],
        "applied": bool}``.
    :raises StoreError: when ``project`` or ``reference`` holds no store;
        with ``apply``, when a part does not verify or ``others`` are left
        without ``conform_others``.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    project = _unsealed(project)
    reference = _unsealed(reference)
    skip = {str(w) for w in wells}
    absent = _reference_index(reference)[1]

    def plan():
        """What the repair would rewrite; read-only."""
        live = _part_index(project)
        restore, refused, unchanged = [], [], 0
        targets: Dict[str, Dict[str, Any]] = {}
        for rel, (table, _plate, well) in sorted(live.items()):
            copy = os.path.join(reference, rel)
            if well in skip or not os.path.isfile(copy):
                continue
            report = compare_parts(copy, os.path.join(project, rel),
                                   table=table)
            report["path"] = rel
            bad = [v for v in report["violations"]
                   if not v.startswith("type of ")]
            if bad:
                report["blocking"] = bad
                refused.append(report)
                continue
            if not report["retyped"]:
                unchanged += 1
                continue
            old = pq.read_schema(copy).remove_metadata()
            columns = {n: [t[1], t[0]] for n, t in report["retyped"].items()}
            restore.append({"path": rel, "table": table,
                            "columns": columns})
            for name in columns:
                targets.setdefault(table, {})[name] = old.field(name).type
        others = []
        done = {r["path"] for r in restore}
        for rel, (table, _plate, _well) in sorted(live.items()):
            if rel in done or table not in targets:
                continue
            schema = pq.read_schema(os.path.join(project, rel))
            columns = {n: [str(schema.field(n).type), str(kind)]
                       for n, kind in targets[table].items()
                       if n in schema.names and schema.field(n).type != kind}
            if columns:
                others.append({"path": rel, "table": table,
                               "columns": columns})
        kept, widen = _kept_wide(project, live, targets)
        if kept:
            gone = {(k["table"], k["column"]) for k in kept}

            def trimmed(items):
                """``items`` without the kept columns, dropping those left empty."""
                out = []
                for item in items:
                    columns = {n: t for n, t in item["columns"].items()
                               if (item["table"], n) not in gone}
                    if columns:
                        out.append({**item, "columns": columns})
                return out

            unchanged += sum(1 for item in restore if not trimmed([item]))
            restore, others = trimmed(restore), trimmed(others)
            for table, name in gone:
                targets[table].pop(name, None)
            targets = {t: k for t, k in targets.items() if k}
        if conform_others:
            _widen_pending(project, live, targets, widen)
        return restore, others, refused, unchanged, targets, kept, widen

    restore, others, refused, unchanged, targets, kept, widen = plan()
    result = {"restore": restore, "others": others, "refused": refused,
              "absent": absent, "unchanged": unchanged, "kept": kept,
              "widen": widen, "applied": False}
    if not apply or not (restore or others or widen):
        return result
    if refused:
        raise StoreError(_message(
            "{n} part(s) differ from the reference beyond a type change "
            "({first}); nothing was rewritten", n=len(refused),
            first=f"{refused[0]['path']}: {refused[0]['blocking'][0]}"))
    if others and not conform_others:
        raise StoreError(_message(
            "{n} other part(s) of {tables} hold the restored columns in "
            "another type ({first}); give conform_others (--conform-others) "
            "to cast them too, so the table keeps one schema; nothing was "
            "rewritten", n=len(others),
            tables=", ".join(sorted({o["table"] for o in others})),
            first=others[0]["path"]))
    with _register_lock(project):
        _restore_widened(project)
        restore, others, refused, unchanged, targets, kept, widen = plan()
        if refused:
            raise StoreError(f"{refused[0]['path']} changed while waiting "
                             "for the register lock; nothing was rewritten")
        conn = _connect(os.path.join(project, CATALOG))
        widened: List[tuple] = []
        try:
            conn.execute("BEGIN TRANSACTION")
            for item in widen:
                rel, table = item["path"], item["table"]
                schema = pq.read_schema(os.path.join(project, rel)
                                        ).remove_metadata()
                target = pa.schema([f.with_type(_arrow_float(
                    item["columns"][f.name][1])) if f.name in item["columns"]
                    else f for f in schema])
                _widen_registered(conn, project, rel, target, table, widened,
                                  retypes=list(item["columns"]))
            for item in restore + (others if conform_others else []):
                rel, table = item["path"], item["table"]
                schema = pq.read_schema(os.path.join(project, rel)
                                        ).remove_metadata()
                kinds = targets[table]
                target = pa.schema([f.with_type(kinds[f.name])
                                    if f.name in item["columns"] else f
                                    for f in schema])
                _widen_registered(conn, project, rel, target, table, widened,
                                  retypes=list(item["columns"]))
            wide = {(k["table"], k["column"]) for k in kept}
            for item in restore:
                check = compare_parts(os.path.join(reference, item["path"]),
                                      os.path.join(project, item["path"]),
                                      table=item["table"])
                left = [v for v in check["violations"] if not any(
                    v.startswith(f"type of {n} changed")
                    for t, n in wide if t == item["table"])]
                if left:
                    raise StoreError(_message(
                        "{path}: the restored part does not equal the "
                        "reference ({why}); nothing was rewritten",
                        path=item["path"], why=left[0]))
            stored = [(t, n, k) for t, kinds in targets.items()
                      for n, k in kinds.items()]
            stored += [(k["table"], k["column"], _arrow_float(k["type"]))
                       for k in kept]
            for table, name, kind in stored:
                conn.execute(
                    "UPDATE spacr_columns SET stored_type = ?, "
                    "compute_type = ? WHERE table_name = ? AND "
                    "column_name = ?",
                    [str(kind), _compute_type(kind), table, name])
            _sync_pending_conform(conn, project, {}, ())
            _rebuild_views(conn, project, sorted({
                i["table"] for i in restore + others + widen}))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            for full, backup in reversed(widened):
                _put_back(backup, full)
            raise
        finally:
            conn.close()
        for _full, backup in widened:
            _remove(backup)
    result.update(restore=restore, others=others, kept=kept, widen=widen,
                  applied=True)
    return result


#: The key columns :func:`find_inf` returns for each row holding an inf:
#: those of Measure's layout and of the OPS layouts (``site`` and
#: ``label``, ``parent_cell_key`` of a nucleus or cytoplasm row, the
#: ``prcfo`` text key), item 1201c.
_INF_KEYS = ("object_key", "field", "fieldID", "object_label", "site",
             "label", "parent_cell_key", "prcfo", "rescue_source_field")


def _in_wells(well: str, wells: Sequence[str]) -> bool:
    """True when ``wells`` is empty or names ``well`` (compared without case or blanks)."""
    return not wells or str(well).strip().upper() in {
        str(w).strip().upper() for w in wells}


def snapshot_parts(project, *, wells: Sequence[str] = ()) -> Dict[str, tuple]:
    """``part path -> (bytes, mtime_ns)`` of the registered Parquet parts, taken once (item 1203).

    A store may hold finished wells and wells still being written. A scan or
    repair takes this snapshot first and checks it again (:func:`check_parts`)
    before each part is read and before any part is patched.

    :param project: the store folder.
    :param wells: only the parts of these wells (spelled ``B3``); every part
        when empty.
    :returns: the snapshot, ordered by path.
    :raises spacr.store.StoreError: when the folder holds no store, or a
        registered part is already missing.
    """
    project = _unsealed(project)
    out: Dict[str, tuple] = {}
    for rel, (_table, _plate, well) in sorted(_part_index(project).items()):
        if not _in_wells(well, wells):
            continue
        try:
            info = os.stat(os.path.join(project, rel))
        except OSError:
            raise StoreError(f"store changed during scan: {rel}") from None
        out[rel] = (int(info.st_size), int(info.st_mtime_ns))
    return out


def check_parts(project, snapshot: Mapping[str, tuple],
                paths: Optional[Sequence[str]] = None) -> None:
    """Refuse when a part of ``snapshot`` was rewritten or removed since it was taken (item 1203).

    :param project: the store folder.
    :param snapshot: what :func:`snapshot_parts` returned.
    :param paths: only these parts; every part of the snapshot when None.
    :raises spacr.store.StoreError: ``store changed during scan: <part>``
        for the first part whose size or modification time differs, that is
        gone, or (for a part asked for) that the snapshot does not hold.
    """
    project = os.path.abspath(os.fspath(project))
    for rel in sorted(snapshot if paths is None else paths):
        try:
            info = os.stat(os.path.join(project, rel))
        except OSError:
            raise StoreError(f"store changed during scan: {rel}") from None
        if rel not in snapshot or (int(info.st_size),
                                   int(info.st_mtime_ns)) != tuple(snapshot[rel]):
            raise StoreError(f"store changed during scan: {rel}")


def _before_read(project: str, rel: str) -> None:
    """The point between the snapshot and the read of one part; does nothing (a test hook)."""
    return None


def find_inf(project, *, tables: Sequence[str] = (),
             wells: Sequence[str] = (),
             snapshot: Optional[Mapping[str, tuple]] = None
             ) -> List[Dict[str, Any]]:
    """Every registered part row holding +inf or -inf in a float column (item 1201).

    Each part is read a row group at a time, over its float columns only.
    The list of parts is taken once (:func:`snapshot_parts`) and each part
    is checked against it before and after it is read (item 1203).

    :param project: the store folder.
    :param tables: only these tables; every main table when empty.
    :param wells: only the parts of these wells (spelled ``B3``); every well
        when empty.
    :param snapshot: the parts to scan, from :func:`snapshot_parts`; taken
        here when None.
    :returns: one entry per part holding an inf: ``{"path", "table",
        "plate", "well", "columns": {column: [part rows]}, "keys": {part
        row: {key column: value}}}`` with the :data:`_INF_KEYS` it holds.
    :raises spacr.store.StoreError: when the folder holds no store, or a part
        changed or disappeared during the scan (``store changed during scan:
        <part>``).
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    project = _unsealed(project)
    wanted = set(tables)
    if snapshot is None:
        snapshot = snapshot_parts(project, wells=wells)
    found: List[Dict[str, Any]] = []
    for rel, (table, plate, well) in sorted(_part_index(project).items()):
        if rel not in snapshot:
            if _in_wells(well, wells):
                raise StoreError(f"store changed during scan: {rel}")
            continue
        if table.endswith(_KEYS) or (wanted and table not in wanted):
            continue
        _before_read(project, rel)
        check_parts(project, snapshot, [rel])
        try:
            entry = _inf_in_part(project, rel, table, plate, well, pa, pq)
        except (OSError, pa.ArrowException):
            check_parts(project, snapshot, [rel])
            raise
        check_parts(project, snapshot, [rel])
        if entry is not None:
            found.append(entry)
    return found


def _inf_in_part(project, rel, table, plate, well, pa, pq):
    """The :func:`find_inf` entry of one part, None when it holds no inf."""
    part = pq.ParquetFile(os.path.join(project, rel))
    schema = part.schema_arrow
    floats = [f.name for f in schema if pa.types.is_floating(f.type)]
    if not floats:
        return None
    columns: Dict[str, List[int]] = {}
    start = 0
    for group in range(part.metadata.num_row_groups):
        block = part.read_row_group(group, columns=floats)
        for name in floats:
            values = np.asarray(block.column(name).to_numpy(),
                                dtype="float64")
            rows = np.flatnonzero(np.isinf(values))
            if rows.size:
                columns.setdefault(name, []).extend(
                    int(r) + start for r in rows)
        start += block.num_rows
    if not columns:
        return None
    rows = sorted({r for v in columns.values() for r in v})
    keys = [n for n in _INF_KEYS if n in schema.names]
    held = part.read(columns=keys).take(pa.array(rows)) if keys else None
    return {
        "path": rel, "table": table, "plate": plate, "well": well,
        "columns": columns,
        "keys": {row: ({n: held.column(n)[i].as_py() for n in keys}
                       if held is not None else {})
                 for i, row in enumerate(rows)}}


def patch_values(project, patches: Mapping[str, Mapping[str, tuple]], *,
                 widen: Optional[Mapping[str, Mapping[str, str]]] = None,
                 snapshot: Optional[Mapping[str, tuple]] = None,
                 wells: Sequence[str] = ()) -> Dict[str, Any]:
    """Put values in place in registered parts, in one register transaction (item 1201).

    ``spacr store repair-inf`` writes the values it measured again through
    this. Under the register lock, each part named is rewritten with the
    values put in place (:func:`_conformed_part`, row group by row group,
    rows, order and every other value kept); each column of ``widen`` is
    first given its wider float type in every registered part of its table
    that holds it narrower (widening is exact), so the table keeps one
    schema and a value beyond float16 fits. The old parts are kept until
    the catalog commits and are put back when it does not; a part's
    row-major copy is written again from the new part. ``spacr_columns``
    and the views follow.

    :param project: the store folder.
    :param patches: part path (relative) -> ``{column: (part rows,
        values)}``.
    :param widen: table -> ``{column: float type name}``.
    :param snapshot: :func:`snapshot_parts` taken before the values were
        measured; every part this call would rewrite is checked against it
        under the lock (item 1203).
    :param wells: widen only the parts of these wells, leaving the other
        wells untouched (item 1203); every well when empty.
    :returns: ``{"patched": [paths], "widened": [paths], "row_copies":
        [paths], "pending_conform": [entries]}``; ``pending_conform`` lists
        the columns this call widened in ``wells`` only, while other wells
        of the table hold them narrower (item 1203b, :func:`pending_conform`).
    :raises spacr.store.StoreError: when a part is not registered, a patched
        column is not a float column, a value does not fit its type, or a
        part changed after the snapshot (``store changed during scan:
        <part>``); nothing is then changed.
    """
    return _patch_parts(project, patches, widen=widen, snapshot=snapshot, wells=wells)


def _patch_parts(project, patches: Mapping[str, Mapping[str, tuple]], *,
                 widen: Optional[Mapping[str, Mapping[str, str]]] = None,
                 snapshot: Optional[Mapping[str, tuple]] = None,
                 wells: Sequence[str] = (), tables: Optional[Sequence[str]] = None,
                 record=None, verify: bool = False,
                 add: Optional[Mapping[str, Mapping[str, str]]] = None,
                 schemas: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """:func:`patch_values`, also for whole columns, with a record in the same transaction (item 1255).

    :param project: as for :func:`patch_values`.
    :param patches: as for :func:`patch_values`; part rows None replaces the
        whole column (:func:`_patched_rows`).
    :param widen: as for :func:`patch_values`.
    :param snapshot: as for :func:`patch_values`.
    :param wells: as for :func:`patch_values`.
    :param tables: the sealed tables put back as parts first; every sealed
        table when None.
    :param record: ``record(conn)``, called inside the catalog transaction
        before it commits, so its rows and the new values commit together.
    :param verify: compare every rewritten part with its old copy before the
        commit; a value changed outside the patched columns, or a type changed
        outside ``widen``, refuses and nothing is changed.
    :param add: table -> ``{column: Arrow type name}`` of columns every part
        of the table gets, null but for the parts ``patches`` gives values.
    :param schemas: part path -> the Arrow schema the part gets: a column it
        lacks is taken out of the part, one the part lacks is put in with the
        values of ``patches`` (item 1279). A column kept keeps its type.
    :returns: as :func:`patch_values`.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    project = _store_root(project)
    widen = {t: dict(k) for t, k in (widen or {}).items() if k}
    done: Dict[str, Any] = {"patched": [], "widened": [], "row_copies": [],
                            "pending_conform": []}
    add, schemas = dict(add or {}), dict(schemas or {})
    with _register_lock(project):
        from .store_seal import unseal_locked

        unseal_locked(project, tables)
        _restore_widened(project)
        live = _part_index(project)
        missing = sorted((set(patches) | set(schemas)) - set(live))
        if missing:
            raise StoreError(_message(
                "{path} is not a registered part of {project}; nothing was "
                "changed", path=missing[0], project=project))
        if snapshot is not None:
            check_parts(project, snapshot, sorted(set(patches) | set(schemas)))
        conn = _connect(os.path.join(project, CATALOG))
        backups: List[tuple] = []
        copies: List[tuple] = []
        key_backups: List[tuple] = []
        renewed: Dict[str, Any] = {}
        try:
            conn.execute("BEGIN TRANSACTION")
            for rel, (table, _plate, well) in sorted(live.items()):
                if rel not in patches and not _in_wells(well, wells):
                    continue
                if snapshot is not None and (rel in patches
                                             or widen.get(table)):
                    check_parts(project, snapshot, [rel])
                schema = pq.read_schema(os.path.join(project, rel)
                                        ).remove_metadata()
                kinds = {n: _arrow_float(k)
                         for n, k in widen.get(table, {}).items()
                         if n in schema.names
                         and pa.types.is_floating(schema.field(n).type)
                         and schema.field(n).type.bit_width
                         < _arrow_float(k).bit_width}
                lacks = {n: k for n, k in (add.get(table) or {}).items()
                         if n not in schema.names}
                if rel not in patches and not kinds and not lacks and rel not in schemas:
                    continue
                target = _with_columns(pa.schema([
                    f.with_type(kinds[f.name]) if f.name in kinds else f for f in schema]),
                    [pa.field(n, pa.type_for_alias(k)) for n, k in lacks.items()])
                if lacks:
                    version = conn.execute(
                        "SELECT max(dtype_map_version) FROM spacr_columns WHERE table_name = ?",
                        [table]).fetchone()[0]
                    conn.execute("DELETE FROM spacr_columns WHERE table_name = ?", [table])
                    conn.executemany("INSERT INTO spacr_columns VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                     _columns_rows(table, target, version))
                target = schemas.get(rel, target)
                _widen_registered(conn, project, rel, target, table, backups,
                                  retypes=list(kinds),
                                  patches=dict(patches.get(rel) or {}),
                                  drops=[n for n in schema.names if n not in target.names]
                                  if rel in schemas else ())
                done["patched" if rel in patches else "widened"].append(rel)
                key_columns = json.loads((conn.execute(
                    "SELECT key_columns FROM spacr_tables WHERE name = ?",
                    [table]).fetchone() or ["[]"])[0] or "[]")
                written = _renew_keys(conn, project, rel, table, [
                    *(patches.get(rel) or {}), *lacks,
                    *(set(schema.names) ^ set(target.names))], key_columns, key_backups)
                if written is not None:
                    renewed.setdefault(_keys_name(table), []).append(written)
                copy = _row_copy_path(rel)
                if not conn.execute("SELECT 1 FROM spacr_files WHERE path = ?",
                                    [copy]).fetchone():
                    continue
                full = os.path.join(project, copy)
                aside = f"{full}{_WIDEN_BACKUP}{uuid.uuid4().hex}"
                if os.path.isdir(full):
                    os.replace(full, aside)
                    copies.append((full, aside))
                entry = _write_row_copy(project, table, pq.ParquetFile(
                    os.path.join(project, rel)), rel, key_columns, uuid.uuid4().hex)
                conn.execute(
                    "UPDATE spacr_files SET sha256 = ?, bytes = ?, "
                    "mtime_ns = ?, content_digest = ? WHERE path = ?",
                    [entry["sha256"], int(entry["bytes"]),
                     int(entry["mtime_ns"]), entry["sha256"], copy])
                done["row_copies"].append(copy)
            for table in sorted({live[r][0] for r in schemas} | set(renewed)):
                fields: Dict[str, Any] = {}
                for rel, (name, _plate, _well) in sorted(live.items()):
                    if name == table:
                        for field in pq.read_schema(os.path.join(project, rel)):
                            fields.setdefault(field.name, field)
                version = conn.execute(
                    "SELECT max(dtype_map_version) FROM spacr_columns WHERE table_name = ?",
                    [table]).fetchone()[0]
                conn.execute("DELETE FROM spacr_columns WHERE table_name = ?", [table])
                conn.executemany("INSERT INTO spacr_columns VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                                 _columns_rows(table, pa.schema(list(fields.values())), version))
            for table, kinds in widen.items():
                for name, kind in kinds.items():
                    conn.execute(
                        "UPDATE spacr_columns SET stored_type = ?, "
                        "compute_type = ? WHERE table_name = ? AND "
                        "column_name = ?",
                        [str(_arrow_float(kind)),
                         _compute_type(_arrow_float(kind)), table, name])
            done["pending_conform"] = _sync_pending_conform(
                conn, project, widen, wells)
            _rebuild_views(conn, project, sorted(
                {live[r][0] for r in done["patched"] + done["widened"]} | set(renewed)))
            if verify:
                for full, backup in backups:
                    rel = os.path.relpath(full, project).replace(os.sep, "/")
                    _refuse_other_changes(backup, full, patches.get(rel) or {},
                                          widen.get(live[rel][0]) or {},
                                          [*(add.get(live[rel][0]) or {}),
                                           *(patches.get(rel) or {} if rel in schemas else ())],
                                          schemas.get(rel))
            if record is not None:
                record(conn)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            for full, backup in reversed(backups + key_backups):
                _put_back(backup, full)
            for full, aside in reversed(copies):
                _remove(full)
                os.replace(aside, full)
            raise
        finally:
            conn.close()
        for _full, backup in backups + key_backups:
            _remove(backup)
        for _full, aside in copies:
            _remove(aside)
    return done


def _refuse_other_changes(before: str, after: str, patched, widened, added=(),
                          wanted=None) -> None:
    """Refuse a rewritten part that differs from its old copy outside the patched columns (item 1255).

    :param before: the old copy.
    :param after: the rewritten part.
    :param patched: the columns whose values were replaced.
    :param widened: the columns given a wider type, whose values must cast
        back exactly.
    :param added: the columns the part may have got.
    :param wanted: the schema the part was given, when columns were taken out
        of it on purpose; None allows no column to go.
    :raises StoreError: naming the first column that differs.
    """
    pa = _require("pyarrow")
    pc = _require("pyarrow.compute")
    pq = _require("pyarrow.parquet")
    first, second = pq.ParquetFile(before), pq.ParquetFile(after)
    old, new = first.schema_arrow, second.schema_arrow
    changed = [n for n in old.names if n in new.names and n not in widened
               and old.field(n).type != new.field(n).type]
    stay = [n for n in old.names if wanted is None or n in wanted.names]
    if (stay != [n for n in new.names if n in old.names or n not in added] or changed
            or first.metadata.num_rows != second.metadata.num_rows):
        raise StoreError(f"{after}: its rows, columns or types ({', '.join(changed)}) are "
                         "not those of the old part; nothing was changed")
    keep = [n for n in stay if n not in patched]
    for left, right in _aligned_chunks(first.iter_batches(batch_size=_COMPARE_ROWS, columns=keep),
                                       second.iter_batches(batch_size=_COMPARE_ROWS, columns=keep),
                                       _COMPARE_ROWS):
        for name in keep:
            a, b = left.column(name), right.column(name)
            if a.type != b.type:
                a = pa.chunked_array([pc.cast(a.combine_chunks(), b.type)])
            if _unequal(a, b):
                raise StoreError(f"{after}: column {name} would change; nothing was changed")


#: The catalog table of the columns a ``--well`` repair widened while other
#: wells of the table still hold them narrower (item 1203b). Made on the
#: first entry; a store without it has none.
_PENDING_DDL = ("CREATE TABLE IF NOT EXISTS spacr_pending_conform "
                "(table_name VARCHAR, column_name VARCHAR, dtype VARCHAR, "
                "wells VARCHAR, recorded_at VARCHAR, "
                "PRIMARY KEY (table_name, column_name))")


def _column_types(conn, project: str, table: str, name: str) -> Dict[str, set]:
    """``well -> {float types}`` of column ``name`` in the registered parts of ``table`` (item 1203b)."""
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    found: Dict[str, set] = {}
    for rel, well in conn.execute(
            "SELECT path, well FROM spacr_files WHERE table_name = ? AND "
            "kind = 'parquet' ORDER BY path", [table]).fetchall():
        full = os.path.join(project, rel)
        if not os.path.isfile(full):
            continue
        schema = pq.read_schema(full)
        if name in schema.names and pa.types.is_floating(
                schema.field(name).type):
            found.setdefault(str(well), set()).add(
                _numpy_name(schema.field(name).type))
    return found


def _sync_pending_conform(conn, project: str, widen, wells) -> List[Dict[str, Any]]:
    """Record the columns ``widen`` left narrower in other wells, and clear the entries that no longer hold (item 1203b).

    Run inside the catalog transaction of a register, a patch or a
    dtype-drift repair, after the parts were rewritten. An entry is
    cleared when no part holding its column is narrower than its type or
    the column has one type in every part.

    :param conn: the open catalog connection, in a transaction.
    :param project: the store folder.
    :param widen: table -> ``{column: float type name}`` just widened.
    :param wells: the wells the widening was limited to; empty for all.
    :returns: the entries recorded or kept that still have narrower wells,
        ``[{"table", "column", "dtype", "wells", "narrow"}]`` (``wells``
        the widened wells, ``narrow`` the wells still narrower).
    """
    exists = conn.execute(
        "SELECT 1 FROM information_schema.tables WHERE table_name = "
        "'spacr_pending_conform'").fetchone()
    if not exists and not (wells and widen):
        return []
    named = {str(w).strip().upper() for w in wells}
    for table, kinds in widen.items():
        for name, kind in kinds.items():
            types = _column_types(conn, project, table, name)
            width = np.dtype(kind if kind in ("float16", "float32",
                                              "float64") else _numpy_name(
                _arrow_float(kind))).itemsize
            wide = sorted(w for w, t in types.items()
                          if w.strip().upper() in named
                          and min(np.dtype(x).itemsize for x in t) >= width)
            narrow = [w for w, t in types.items()
                      if min(np.dtype(x).itemsize for x in t) < width]
            if not wells or not wide or not narrow:
                continue
            conn.execute(_PENDING_DDL)
            old = conn.execute(
                "SELECT dtype, wells FROM spacr_pending_conform WHERE "
                "table_name = ? AND column_name = ?", [table, name]).fetchone()
            dtype = _numpy_name(_arrow_float(kind))
            if old:
                wide = sorted(set(wide) | set(json.loads(old[1])))
                dtype = max((dtype, old[0]), key=lambda t: np.dtype(t).itemsize)
            conn.execute(
                "INSERT OR REPLACE INTO spacr_pending_conform VALUES "
                "(?, ?, ?, ?, ?)", [table, name, dtype, json.dumps(wide),
                                    _now()])
    live: List[Dict[str, Any]] = []
    if not conn.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = "
            "'spacr_pending_conform'").fetchone():
        return live
    for table, name, dtype, held in conn.execute(
            "SELECT table_name, column_name, dtype, wells FROM "
            "spacr_pending_conform ORDER BY table_name, column_name"
    ).fetchall():
        types = _column_types(conn, project, table, name)
        width = np.dtype(dtype).itemsize
        narrow = sorted(w for w, t in types.items()
                        if min(np.dtype(x).itemsize for x in t) < width)
        if not narrow or len({x for t in types.values() for x in t}) <= 1:
            conn.execute("DELETE FROM spacr_pending_conform WHERE "
                         "table_name = ? AND column_name = ?", [table, name])
            continue
        live.append({"table": table, "column": name, "dtype": dtype,
                     "wells": json.loads(held), "narrow": narrow})
    return live


def pending_conform(project) -> List[Dict[str, Any]]:
    """The columns a ``--well`` repair widened that other wells still hold narrower (item 1203b).

    ``spacr-store repair-inf --well B3`` widens a column only in the named
    wells, so the table briefly holds it in two types. Each such column is
    recorded in the catalog table ``spacr_pending_conform`` until a later
    full repair, a register or ``spacr check-store --dtype-drift
    --conform-others`` widens it everywhere. A store without the table has
    no entries.

    :param project: the store folder.
    :returns: ``[{"table", "column", "dtype", "wells", "narrow"}]``;
        ``dtype`` is the wider type, ``wells`` the widened wells, ``narrow``
        the wells that still hold it narrower.
    :raises spacr.store.StoreError: when ``project`` holds no store.
    """
    project = _store_root(project)
    catalog = os.path.join(project, CATALOG)
    conn = _connect(catalog, read_only=True)
    try:
        if not conn.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_name = "
                "'spacr_pending_conform'").fetchone():
            return []
        rows = conn.execute(
            "SELECT table_name, column_name, dtype, wells FROM "
            "spacr_pending_conform ORDER BY table_name, column_name"
        ).fetchall()
        out = []
        for table, name, dtype, held in rows:
            types = _column_types(conn, project, table, name)
            width = np.dtype(dtype).itemsize
            out.append({"table": table, "column": name, "dtype": dtype,
                        "wells": json.loads(held), "narrow": sorted(
                            w for w, t in types.items()
                            if min(np.dtype(x).itemsize for x in t) < width)})
        return out
    finally:
        conn.close()


def pending_conform_text(entry: Mapping[str, Any]) -> str:
    """One sentence naming a pending conform: table, column, widened wells and still-narrow wells (item 1203b).

    :param entry: one item of :func:`pending_conform`.
    :returns: the sentence.
    """
    return _message(
        "{table}.{column} was widened to {dtype} in well(s) {wells} but is "
        "still narrower in well(s) {narrow}", table=entry["table"],
        column=entry["column"], dtype=entry["dtype"],
        wells=", ".join(entry["wells"]), narrow=", ".join(entry["narrow"]))



def _arrow_float(name: str):
    """The Arrow type of a float type name (``float16``, ``float32``, ``float64``, or Arrow's ``halffloat``, ``float``, ``double``)."""
    pa = _require("pyarrow")
    return pa.from_numpy_dtype(np.dtype({"halffloat": "float16",
                                         "float": "float32",
                                         "double": "float64"}.get(name, name)))


def _kept_wide(project: str, live, targets):
    """The columns a dtype-drift repair keeps wide because float16 cannot hold their values (item 1201).

    A column the repair would narrow back to float16 stays as wide as its
    widest registered part when any part holds a value float16 cannot keep
    (:func:`_float_fits`: beyond its range, or rounded by more than 1 % of
    the values' SD), for the whole table, so the table keeps one schema:
    the parts that still hold it as float16 are widened (exactly).

    :param project: the store folder.
    :param live: :func:`_part_index` of the store.
    :param targets: ``table -> {column: the type the repair restores}``.
    :returns: ``(kept, widen)``: ``kept`` is ``[{"table", "column",
        "type", "reason", "path"}]`` (``path`` the first part that does not
        fit), ``widen`` the parts to widen, ``[{"path", "table", "columns":
        {column: [now, kept type]}}]``.
    """
    pa = _require("pyarrow")
    pq = _require("pyarrow.parquet")
    kept: List[Dict[str, Any]] = []
    for table, kinds in sorted(targets.items()):
        parts = [rel for rel, where in sorted(live.items())
                 if where[0] == table]
        schemas = {rel: pq.read_schema(os.path.join(project, rel))
                   for rel in parts}
        for name, kind in sorted(kinds.items()):
            if not pa.types.is_float16(kind):
                continue
            wide = [rel for rel in parts if name in schemas[rel].names
                    and pa.types.is_floating(schemas[rel].field(name).type)
                    and not pa.types.is_float16(schemas[rel].field(name).type)]
            for rel in wide:
                values = np.asarray(pq.read_table(
                    os.path.join(project, rel), columns=[name]).column(
                    0).to_numpy(), dtype="float64")
                evidence = _float_evidence(values)
                reason = None if evidence is None else _float_fits(
                    "float16", -evidence["abs_max"], evidence["abs_max"],
                    evidence)
                if reason is None:
                    continue
                widest = max((schemas[r].field(name).type for r in wide),
                             key=lambda t: t.bit_width)
                kept.append({"table": table, "column": name,
                             "type": _numpy_name(widest), "reason": reason,
                             "path": rel})
                break
    widen: List[Dict[str, Any]] = []
    for item in kept:
        for rel, where in sorted(live.items()):
            if where[0] != item["table"]:
                continue
            schema = pq.read_schema(os.path.join(project, rel))
            if (item["column"] in schema.names
                    and _numpy_name(schema.field(item["column"]).type)
                    != item["type"]):
                found = next((w for w in widen if w["path"] == rel), None)
                if found is None:
                    found = {"path": rel, "table": item["table"],
                             "columns": {}}
                    widen.append(found)
                found["columns"][item["column"]] = [
                    _numpy_name(schema.field(item["column"]).type),
                    item["type"]]
    return kept, widen


def check_store_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``spacr check-store <store> --null-types|--dtype-drift [--apply]`` (items 1192, 1195).

    ``--null-types`` prints one ``NULL <table> <part> <column> -> <declared
    type>`` line per null-typed column (``UNDECLARED`` for a column the
    registry does not type, never rewritten); with ``--apply`` the declared
    columns are rewritten by :func:`repair_null_types`.

    ``--dtype-drift --reference <earlier store or its copied files>
    [--well W] [--conform-others]`` prints one ``RESTORE`` line per part
    and column a backfill widened that casts back exactly, ``OTHER`` per
    part of a restored table holding the column in another type, and
    ``REFUSE`` per part that differs from the reference beyond a type
    change; with ``--apply`` :func:`repair_dtype_drift` rewrites them.
    Read-only unless ``--apply`` is given. ``--null-types --well W``
    (repeatable) scans and rewrites only the named wells; a part that
    changes or disappears during the scan stops it with ``store changed
    during scan: <part>`` (item 1203).

    :param argv: arguments after ``check-store``; ``sys.argv[1:]`` when None.
    :returns: 0 when no null-typed column is left, 1 when any is (with
        ``--apply``: when an undeclared one is left), 2 when the folder (or
        the reference) holds no store; a run folder whose store is
        ``<run>/measurements`` is refused naming that folder (item 1195d).
    """
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="spacr check-store",
        description="Check a spaCR store's registered parts. --null-types "
                    "lists every column of the Parquet null type; read-only "
                    "unless --apply.")
    parser.add_argument("store", help="the store folder (holding spacr.duckdb)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--null-types", action="store_true",
                      help="list columns of the Parquet null type")
    mode.add_argument("--dtype-drift", action="store_true",
                      help="list columns whose stored type a backfill "
                           "widened, against --reference")
    parser.add_argument("--reference",
                        help="with --dtype-drift: the earlier store, or a "
                             "folder of its files at the same paths")
    parser.add_argument("--well", action="append", default=[],
                        help="with --null-types: scan and rewrite only this "
                             "well, e.g. B3 (repeatable); with --dtype-drift: "
                             "a refilled well, not held to the reference "
                             "(repeatable)")
    parser.add_argument("--conform-others", action="store_true",
                        help="with --dtype-drift --apply: also cast the other "
                             "parts of a restored table to the restored type")
    parser.add_argument("--apply", action="store_true",
                        help="rewrite the store (declared null-typed columns, "
                             "or the widened columns)")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        _store_root(args.store)
        if args.dtype_drift and args.reference:
            _store_root(args.reference)
    except StoreError as error:
        print(f"spacr check-store: {error}", file=sys.stderr)
        return 2
    if args.dtype_drift:
        return _pending_conform_exit(args.store, _dtype_drift_main(args, parser))
    return _pending_conform_exit(args.store, _null_types_main(args))


def _pending_conform_exit(store: str, code: int) -> int:
    """``code``, or 1 with the pending conforms printed when any is left (item 1203b)."""
    import sys

    if code == 2:
        return code
    left = pending_conform(store)
    for entry in left:
        print("spacr check-store: " + _message(
            "pending conform: {what}", what=pending_conform_text(entry)),
            file=sys.stderr)
    if left:
        print("spacr check-store: " + _message(
            "the store is not finished; once all wells are finished run: "
            "spacr check-store {store} --dtype-drift --reference <earlier "
            "store> --conform-others --apply", store=store), file=sys.stderr)
    return 1 if left else code


def _null_types_main(args) -> int:
    """``spacr check-store --null-types``: print the null-typed columns, rewrite the declared ones when asked."""
    import sys

    try:
        result = repair_null_types(args.store, apply=args.apply,
                                   wells=args.well)
    except StoreError as error:
        print(f"spacr check-store: {error}", file=sys.stderr)
        return 2
    for row in result["found"]:
        target = row["declared"] or "UNDECLARED (not rewritten)"
        print(f"NULL {row['table']} {row['path']} {row['column']} -> {target}")
    left = result["undeclared"] if args.apply else result["found"]
    declared = [r for r in result["found"] if r["declared"]]
    verb = "rewrote" if args.apply else "would rewrite (--apply)"
    print(f"{len(result['found'])} null-typed column(s); {verb} "
          f"{len(declared)}; {len(result['undeclared'])} undeclared")
    return 1 if left else 0


def _dtype_drift_main(args, parser) -> int:
    """``spacr check-store --dtype-drift``: print the plan, apply it when asked."""
    import sys

    if not args.reference:
        parser.error("--dtype-drift needs --reference")
    try:
        result = repair_dtype_drift(args.store, args.reference,
                                    wells=args.well)
        if args.apply and not result["refused"]:
            result = repair_dtype_drift(args.store, args.reference,
                                        wells=args.well, apply=True,
                                        conform_others=args.conform_others)
    except StoreError as error:
        print(f"spacr check-store: {error}", file=sys.stderr)
        return 1 if os.path.isfile(os.path.join(args.store, CATALOG)) else 2
    for label, items in (("RESTORE", result["restore"]),
                         ("OTHER", result["others"])):
        for item in items:
            for name, (now, back) in item["columns"].items():
                print(f"{label} {item['table']} {item['path']} {name} "
                      f"{now} -> {back}")
    for item in result["kept"]:
        print(f"KEEP {item['table']} {item['column']} {item['type']}: "
              f"{item['path']} holds values float16 cannot keep "
              f"({item['reason']}), so the column stays {item['type']} "
              "for the whole table")
    for item in result["widen"]:
        for name, (now, wide) in item["columns"].items():
            print(f"WIDEN {item['table']} {item['path']} {name} "
                  f"{now} -> {wide}")
    for report in result["refused"]:
        print(f"REFUSE {report['table']} {report['path']}: "
              f"{'; '.join(report['blocking'])}")
        for name, (back, now) in report["retyped"].items():
            print(f"DRIFT {report['table']} {report['path']} {name} "
                  f"{now} -> {back} (not restored while refused)")
    for rel in result["absent"]:
        print(f"ABSENT {rel}: absent from reference (listed in its catalog, "
              "not on disk); not compared")
    verb = "restored" if result["applied"] else "would restore (--apply)"
    print(f"{verb} {len(result['restore'])} part(s); "
          f"{len(result['others'])} other part(s); "
          f"{len(result['kept'])} column(s) kept wide; "
          f"{len(result['refused'])} refused; "
          f"{len(result['absent'])} absent from reference; "
          f"{result['unchanged']} unchanged")
    return 1 if result["refused"] else 0


__all__ += ["pending_conform", "pending_conform_text", "snapshot_parts", "check_parts", "null_type_columns",
            "repair_null_types", "repair_integer_types", "check_store_main",
            "compare_parts", "store_diff", "store_diff_main",
            "repair_dtype_drift", "find_inf", "patch_values"]
