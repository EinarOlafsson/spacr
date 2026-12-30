"""Gene and guide profiles from a per-cell embedding made outside the store (item 1200).

An embedding of every cell made by another model (SubCell, OpenPhenom,
Cell-DINO, a ViT) is turned into gene and guide profiles by THE profile
recipe of the measured features, at plate scale and out of core:
:func:`profile_from_embedding` joins the embedding to the store's cells
(their ``plate``, ``well``, ``site`` and ``label``) and to the store's cell
state (interphase by default), then hands it to
:func:`spacr.ops_tvn.cells_to_profiles`, the same call the measured
features go through (the plate-wide clean, the per-cell PCA, TVN on the
non-targeting cells, the trimmed means). With ``fuse_with_features`` the
measured features and the embedding are profiled side by side, each block
scaled to the same total variance (:func:`spacr.ops_tvn.block_scaling_weights`).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import ops_tvn

#: The columns that name a cell, in the embedding and in the store.
EMBEDDING_KEYS = ("plate", "well", "site", "label")

#: The memory budget of :func:`profile_from_embedding` in GB when none is given.
EMBEDDING_MEMORY_GB = 20.0

#: The share of the memory budget the plate-wide clean may use (its column block).
EMBEDDING_CLEAN_SHARE = 0.5

#: The cell states an embedding can be profiled on: those whose cells are chosen row by row.
EMBEDDING_CELL_STATES = ("interphase_rule", "all")

#: The components :func:`profile_from_embedding` keeps when neither its ``pca_components`` nor
#: ``ops_profile_pca_components`` in its settings names a count (item 1205): the variance rule while it
#: needs at most 512 components, else the count of 32, 64, 128, 256 or 512 whose guides agree best
#: (:func:`spacr.ops_tvn.guide_agreement`). Evidence in
#: features/feature_list/1205_explicit_pc_count_for_embedding_profiles.txt; to be confirmed by
#: 1167f Stage B on Home.
EMBEDDING_PCA_COMPONENTS = "up to 32, 64, 128, 256, 512"


class _ColumnStack:
    """Two or more per-cell matrices of one well side by side, read a block at a time.

    The reader :func:`spacr.ops_tvn.clean_cell_features` takes for the
    fused profile: ``shape`` and 2-D slicing with slices. Each part is read
    through :func:`spacr.ops_tvn._paged`, so a memory map's pages are
    released after every read, and every block is returned as float32.
    """

    def __init__(self, parts: Sequence[Any]):
        """Hold the parts, which must have the same number of rows.

        :param parts: matrices (arrays or memory maps), cells by columns.
        :raises ValueError: when the parts have different numbers of rows.
        """
        rows = {int(p.shape[0]) for p in parts}
        if len(rows) != 1:
            raise ValueError(f"the blocks of a fused well have different numbers of cells: {sorted(rows)}")
        self.parts = [ops_tvn._paged(p) for p in parts]
        self.widths = [int(p.shape[1]) for p in parts]
        self.offsets = np.cumsum([0] + self.widths)
        self.shape = (rows.pop(), int(self.offsets[-1]))
        self.dtype = np.dtype(np.float32)

    def __len__(self) -> int:
        """The number of cells."""
        return self.shape[0]

    def __getitem__(self, key):
        """Rows (and a slice of columns) of all parts together, as one float32 block."""
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        if not isinstance(rows, slice) or not isinstance(cols, slice) or cols.step not in (None, 1):
            raise TypeError("a fused well is read with slices of rows and of columns")
        start, stop, _ = cols.indices(self.shape[1])
        pieces = []
        for part, lo, width in zip(self.parts, self.offsets[:-1], self.widths):
            a, b = max(start - int(lo), 0), min(stop - int(lo), width)
            if a < b:
                pieces.append(np.asarray(part[rows, a:b], dtype=np.float32))
        if not pieces:
            return np.empty((len(range(*rows.indices(self.shape[0]))), 0), np.float32)
        return np.hstack(pieces)


def _key_values(column: pd.Series, name: str) -> pd.Series:
    """One key column as text, whole numbers written without a decimal point, so both sides compare equal."""
    if column.isna().any():
        raise ValueError(f"the embedding key column {name!r} has {int(column.isna().sum())} missing values")
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        values = column.to_numpy()
        if np.all(np.mod(values, 1) == 0):
            return pd.Series(values.astype(np.int64).astype(str), index=column.index)
    return column.astype(str)


def _source_keys(keys: pd.DataFrame, where: str) -> pd.DataFrame:
    """The four key columns of an embedding, as text, refused when any is absent or repeated."""
    missing = [c for c in EMBEDDING_KEYS if c not in keys.columns]
    if missing:
        raise ValueError(f"the embedding keys ({where}) have no column {missing}; every row needs "
                         f"{list(EMBEDDING_KEYS)}")
    out = pd.DataFrame({c: _key_values(keys[c].reset_index(drop=True), c) for c in EMBEDDING_KEYS})
    repeated = out.duplicated(keep=False)
    if repeated.any():
        first = out[repeated].iloc[0].to_dict()
        raise ValueError(f"the embedding names {int(out.duplicated().sum())} cells more than once "
                         f"(for example {first}); each (plate, well, site, label) must appear once")
    return out


def _batch_block(batch: Any) -> np.ndarray:
    """The scalar columns of one Arrow record batch as one float32 block, cells by columns."""
    block = np.empty((batch.num_rows, batch.num_columns), np.float32)
    for j in range(batch.num_columns):
        block[:, j] = batch.column(j).to_numpy(zero_copy_only=False)
    return block


def store_table_source(store: Any, table: str, columns: Optional[Sequence[str]] = None,
                       wells: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """A store table as an embedding source of :func:`profile_from_embedding` (item 1204).

    :param store: the store project folder (or an open :class:`spacr.store.Store`).
    :param table: the table, for example ``embedding_dinov3`` (written by
        :func:`spacr.embedder.write_embedding_table`) or ``cells`` with its
        measured feature columns.
    :param columns: the columns read as the embedding; None takes every
        floating column that is not a key.
    :param wells: the wells read, as for :func:`spacr.ops_tvn.store_well_parts`; None reads all.
    :returns: the source mapping :func:`open_embedding_source` reads.
    """
    return {"store": store, "table": str(table), "columns": None if columns is None else list(columns),
            "wells": None if wells is None else list(wells)}


#: The key columns of an embedding table that are never embedding dimensions (item 1204).
_TABLE_KEYS = EMBEDDING_KEYS + ("object_key", "crop_key", "crop_row", "object_label", "field")


def _open_store_table(source: Mapping[str, Any], embedding_columns: Optional[Sequence[str]]
                      ) -> Dict[str, Any]:
    """A store table opened like a Parquet source: its parts read in the store's order, a block at a time.

    The keys come from every part's ``site`` and ``label`` and from its
    ``plate`` and ``well`` columns, or from the part's partition when the
    part does not store them. Every part must hold every embedding column.

    :raises ValueError: when no store is named, a part lacks an embedding
        column, or no embedding column is found.
    """
    import pyarrow.parquet as pq
    import pyarrow.types as types

    if source.get("store") is None:
        raise ValueError("a store-table embedding source names its store: {'store': ..., 'table': ...}")
    table = str(source["table"])
    parts = ops_tvn.store_well_parts(source["store"], table, source.get("wells"))
    paths = [(plate, well, path) for (plate, well), found in parts.items() for path in found]
    names = source.get("columns") if source.get("columns") is not None else embedding_columns
    first = pq.ParquetFile(paths[0][2]).schema_arrow
    if names is None:
        names = [f.name for f in first if f.name not in _TABLE_KEYS and types.is_floating(f.type)]
    names = [str(c) for c in names]
    if not names:
        raise ValueError(f"the store table {table!r} has no embedding column")
    absent = [c for c in names if c not in _present_in_every_part(parts, names)]
    if absent:
        raise ValueError(f"the store table {table!r} lacks the embedding column(s) {absent[:5]} in some part")
    frames = []
    for plate, well, path in paths:
        have = set(pq.ParquetFile(path).schema_arrow.names)
        frame = pq.read_table(path, columns=[c for c in EMBEDDING_KEYS if c in have]).to_pandas()
        frame["plate"] = frame["plate"] if "plate" in frame else plate
        frame["well"] = frame["well"] if "well" in frame else well
        frames.append(frame)
    keys = _source_keys(pd.concat(frames, ignore_index=True), f"store table {table}")

    def blocks(row_block: int):
        """``(start, float32 rows)`` of every part of the table, ``row_block`` rows at a time."""
        start = 0
        for _plate, _well, path in paths:
            reader = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
            for batch in reader.iter_batches(batch_size=int(row_block), columns=names, use_threads=False):
                yield start, _batch_block(batch)
                start += batch.num_rows

    return {"keys": keys, "dims": len(names), "dtype": str(first.field(names[0]).type), "rows": len(keys),
            "blocks": blocks, "kind": "store_table", "path": f"{table}"}


def open_embedding_source(source: Any, embedding_columns: Optional[Sequence[str]] = None
                          ) -> Dict[str, Any]:
    """An embedding source opened for reading a block of rows at a time.

    :param source: one of: the path of a Parquet file with ``plate``,
        ``well``, ``site``, ``label`` and the embedding columns (scalar
        columns, or one list column holding the whole vector); a store
        table ``{"store": ..., "table": ..., "columns": ..., "wells": ...}``
        (:func:`store_table_source`, item 1204: the ``embedding_<embedder>``
        table :func:`spacr.embedder.write_embedding_table` writes, or any
        other table with ``site`` and ``label``); a mapping
        ``{"values": ..., "keys": ...}`` or a pair ``(values, keys)``, where
        ``values`` is a ``.npy`` path (opened as a read-only memory map) or
        an array, cells by dimensions, and ``keys`` a DataFrame or a table
        path with the four key columns, row for row.
    :param embedding_columns: the embedding columns of a Parquet source or
        a store table (the table source's own ``columns`` win); None takes
        every floating column that is not a key (or the one list column
        when there is no floating column).
    :returns: ``{"keys", "dims", "dtype", "rows", "blocks", "kind"}``:
        ``keys`` the key columns as text, ``blocks(row_block)`` a generator
        of ``(start, float32 block)`` in row order.
    :raises ValueError: for a source of another kind, missing or repeated
        keys, keys and values of different lengths, or no embedding column.
    """
    import pyarrow.parquet as pq
    import pyarrow.types as types

    from .tabular import read_table_columns

    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        schema = pq.ParquetFile(path).schema_arrow
        if embedding_columns is None:
            names = [f.name for f in schema if f.name not in EMBEDDING_KEYS and types.is_floating(f.type)]
            if not names:
                names = [f.name for f in schema if f.name not in EMBEDDING_KEYS
                         and (types.is_list(f.type) or types.is_fixed_size_list(f.type))][:1]
        else:
            names = [str(c) for c in embedding_columns]
        absent = [c for c in names if c not in schema.names]
        if absent or not names:
            raise ValueError(f"the embedding {path} has no embedding column {absent or '(none found)'}")
        listed = len(names) == 1 and not types.is_floating(schema.field(names[0]).type)
        keys = _source_keys(read_table_columns(path, list(EMBEDDING_KEYS)), path)
        handle = pq.ParquetFile(path)
        first = handle.read_row_group(0, columns=names[:1]) if listed and handle.num_row_groups else None
        dims = (len(first.column(0)[0]) if first is not None and first.num_rows else 0) if listed else len(names)
        dtype = str(schema.field(names[0]).type.value_type if listed else schema.field(names[0]).type)

        def blocks(row_block: int):
            """``(start, float32 rows)`` of the Parquet file, ``row_block`` rows at a time."""
            reader = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
            start = 0
            for batch in reader.iter_batches(batch_size=int(row_block), columns=names, use_threads=False):
                if listed:
                    flat = batch.column(0).flatten().to_numpy(zero_copy_only=False)
                    block = np.asarray(flat, np.float32).reshape(batch.num_rows, -1)
                else:
                    block = _batch_block(batch)
                yield start, block
                start += batch.num_rows

        return {"keys": keys, "dims": int(dims), "dtype": dtype, "rows": len(keys), "blocks": blocks,
                "kind": "parquet", "path": path}
    if isinstance(source, Mapping) and "table" in source:
        return _open_store_table(source, embedding_columns)
    if isinstance(source, Mapping):
        values, keys = source.get("values"), source.get("keys")
    elif isinstance(source, (tuple, list)) and len(source) == 2:
        values, keys = source
    else:
        raise ValueError("embedding_source must be a Parquet path, {'values': ..., 'keys': ...} or "
                         "(values, keys)")
    path = os.fspath(values) if isinstance(values, (str, os.PathLike)) else None
    matrix = np.load(path, mmap_mode="r") if path is not None else values
    if getattr(matrix, "ndim", 0) != 2:
        raise ValueError("the embedding values must be one matrix, cells by dimensions")
    where = os.fspath(keys) if isinstance(keys, (str, os.PathLike)) else "the keys table"
    frame = (read_table_columns(where, list(EMBEDDING_KEYS)) if isinstance(keys, (str, os.PathLike))
             else pd.DataFrame(keys))
    keys = _source_keys(frame, where)
    if len(keys) != len(matrix):
        raise ValueError(f"the embedding has {len(matrix)} rows but its keys table {len(keys)}; they must "
                         f"match row for row")
    reader = ops_tvn._paged(matrix)

    def blocks(row_block: int):
        """``(start, float32 rows)`` of the matrix, ``row_block`` rows at a time."""
        for start in range(0, len(matrix), int(row_block)):
            yield start, np.asarray(reader[start:start + int(row_block)], dtype=np.float32)

    return {"keys": keys, "dims": int(matrix.shape[1]), "dtype": str(matrix.dtype), "rows": len(keys),
            "blocks": blocks, "kind": "npy", "path": path}


def _join_targets(opened: Mapping[str, Any], metas: Sequence[pd.DataFrame]
                  ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Which well and row of the profiled cells every embedding row fills; refused when a cell has none."""
    wells = [(str(m["plate"].iloc[0]), str(m["well"].iloc[0])) for m in metas]
    keys = opened["keys"]
    code = pd.MultiIndex.from_tuples(wells).get_indexer(pd.MultiIndex.from_arrays([keys["plate"], keys["well"]]))
    target_well = np.full(len(keys), -1, np.int64)
    target_row = np.full(len(keys), -1, np.int64)
    lost: Dict[str, int] = {}
    example = None
    for i, meta in enumerate(metas):
        here = np.flatnonzero(code == i)
        cells = pd.DataFrame({"site": _key_values(meta["site"], "site").to_numpy(),
                              "label": _key_values(meta["label"], "label").to_numpy()})
        if cells.duplicated().any():
            raise ValueError(f"the store repeats {int(cells.duplicated().sum())} cells of {wells[i][0]} "
                             f"{wells[i][1]} (the same site and label); each cell must appear once")
        cells["_row"] = np.arange(len(cells))
        found = pd.DataFrame({"site": keys["site"].to_numpy()[here], "label": keys["label"].to_numpy()[here],
                              "_source": here})
        joined = cells.merge(found, on=["site", "label"], how="left", sort=False, validate="one_to_one")
        absent = joined["_source"].isna().to_numpy()
        if absent.any():
            lost[f"{wells[i][0]} {wells[i][1]}"] = int(absent.sum())
            if example is None:
                example = {"plate": wells[i][0], "well": wells[i][1],
                           **joined.loc[absent, ["site", "label"]].iloc[0].to_dict()}
            continue
        source = joined["_source"].to_numpy(np.int64)
        target_well[source] = i
        target_row[source] = joined["_row"].to_numpy(np.int64)
    if lost:
        raise ValueError(f"the embedding has no row for {sum(lost.values())} of the cells to profile "
                         f"(per well: {lost}; for example {example}); every profiled cell needs one")
    used = int((target_well >= 0).sum())
    return target_well, target_row, {"rows_in_source": int(len(keys)), "rows_used": used,
                                     "rows_not_profiled": int(len(keys) - used)}


def _scatter_embedding(opened: Mapping[str, Any], target_well: np.ndarray, target_row: np.ndarray,
                       sizes: Sequence[int], folder: str, row_block: int) -> Tuple[List[np.ndarray], int]:
    """Write the embedding rows of every well, in the profiled cells' order, to float32 ``.npy`` memory maps.

    The source is read ``row_block`` rows at a time and each row is written to
    its cell's place; non-finite values become NaN, as the measured features'
    loader writes them. Returns the read-only maps and the most rows read at once.
    """
    os.makedirs(folder, exist_ok=True)
    dims = int(opened["dims"])
    outs = [np.lib.format.open_memmap(os.path.join(folder, f"embedding_{i:04d}.npy"), mode="w+",
                                      dtype=np.float32, shape=(int(n), dims)) for i, n in enumerate(sizes)]
    filled = np.zeros(len(sizes), np.int64)
    largest = 0
    for start, block in opened["blocks"](row_block):
        largest = max(largest, len(block))
        if block.shape[1] != dims:
            raise ValueError(f"the embedding rows from {start} have {block.shape[1]} dimensions, not {dims}")
        where = target_well[start:start + len(block)]
        rows = target_row[start:start + len(block)]
        block[~np.isfinite(block)] = np.nan
        for i in np.unique(where[where >= 0]):
            take = where == i
            outs[i][rows[take]] = block[take]
            filled[i] += int(take.sum())
            outs[i].flush()
            ops_tvn._drop_pages(outs[i])
    if not np.array_equal(filled, np.asarray(sizes, np.int64)):
        raise ValueError("the embedding changed while it was read: some cells got no row")
    paths = [o.filename for o in outs]
    del outs
    return [np.load(p, mmap_mode="r") for p in paths], largest


def _profiled_cell(frame: pd.DataFrame, *, state: str, settings: Mapping[str, Any], prefix: str,
                   genotyped_only: bool, controls: set) -> np.ndarray:
    """The cells of one whole well to profile, as the measured-feature profile chooses them.

    The cell state and the biased-rescue rule of :func:`spacr.ops_tvn._stream_keep`; with
    ``genotyped_only`` also only cells with a gene and a guide. Every control guide of the
    well, profiled or not, is added to ``controls`` (the pseudo-gene pool).
    """
    gene, guide = frame["gene"], frame["sgRNA"]
    controls.update(guide[gene.astype(str).str.startswith(prefix) & guide.notna()].astype(str))
    keep = ops_tvn._stream_keep(frame, state=state, phase=None, settings=settings)
    if genotyped_only:
        keep = keep & gene.notna().to_numpy() & guide.notna().to_numpy()
        keep = keep & (gene.astype(str).str.len() > 0).to_numpy() & (guide.astype(str).str.len() > 0).to_numpy()
    return keep


def _present_in_every_part(parts: Mapping[Tuple[str, str], List[str]], names: Sequence[str]) -> List[str]:
    """The ``names`` every Parquet part of every well has."""
    import pyarrow.parquet as pq

    have = None
    for paths in parts.values():
        for path in paths:
            columns = set(pq.ParquetFile(path).schema_arrow.names)
            have = columns if have is None else have & columns
    return [c for c in names if c in (have or set())]


#: What :func:`profile_from_embedding` does with a profiled cell that has no embedding row: refuse
#: (the default) or leave it out and report it in ``info["missing_rows"]`` (item 1200b).
EMBEDDING_ON_MISSING_ROWS = ("refuse", "drop_and_report")

#: How many keys of the left-out cells ``info["missing_rows"]`` lists as a sample.
EMBEDDING_MISSING_SAMPLE = 20


def _cell_list_frame(cells: Any) -> pd.DataFrame:
    """An explicit cell list as a table: its four key columns, its ``object_key``, or both.

    :param cells: a DataFrame (or anything ``pandas.DataFrame`` takes) with
        ``plate``, ``well``, ``site`` and ``label`` or with ``object_key``;
        or an iterable of ``(plate, well, site, label)`` tuples or of
        whole-number object keys.
    :returns: the table.
    :raises ValueError: for an empty list, or a list that names cells neither way.
    """
    if isinstance(cells, pd.DataFrame):
        frame = cells.reset_index(drop=True)
    elif isinstance(cells, Mapping):
        frame = pd.DataFrame(dict(cells))
    else:
        items = list(cells)
        if items and all(isinstance(i, (tuple, list)) for i in items):
            if any(len(i) != len(EMBEDDING_KEYS) for i in items):
                raise ValueError(f"every cell of the cell list is a tuple {EMBEDDING_KEYS}")
            frame = pd.DataFrame([tuple(i) for i in items], columns=list(EMBEDDING_KEYS))
        else:
            frame = pd.DataFrame({"object_key": items})
    if frame.empty:
        raise ValueError("the cell list is empty; give the cells to profile or leave cells=None")
    if not set(EMBEDDING_KEYS) <= set(frame.columns) and "object_key" not in frame.columns:
        raise ValueError(f"the cell list names cells by {list(EMBEDDING_KEYS)} or by object_key; it has "
                         f"the columns {list(frame.columns)[:8]}")
    return frame


def _listed_cells(cells: Any, parts: Mapping[Tuple[str, str], List[str]]
                  ) -> Dict[Tuple[str, str], pd.DataFrame]:
    """The store's ``site`` and ``label`` of every cell of an explicit cell list, per well, in store order.

    Each key frame holds the store's own values (so the loader's join finds
    them) of the listed cells, in the order the store holds them. Cells are
    named by ``plate``, ``well``, ``site`` and ``label`` or, when those are
    absent, by ``object_key``.

    :param cells: the cell list, as :func:`_cell_list_frame` takes it.
    :param parts: ``{(plate, well): [parquet paths]}`` of the store table.
    :returns: ``{(plate, well): DataFrame(site, label)}`` of the wells with a listed cell.
    :raises ValueError: when the list names a cell twice, or names cells or
        wells the store does not have (counted, with an example).
    """
    import pyarrow.parquet as pq

    from .store import _require_unique_keys

    frame = _cell_list_frame(cells)
    by_keys = set(EMBEDDING_KEYS) <= set(frame.columns)
    names = list(EMBEDDING_KEYS) if by_keys else ["object_key"]
    wanted = pd.DataFrame({c: _key_values(frame[c].reset_index(drop=True), c) for c in names})
    if wanted.duplicated().any():
        raise ValueError(f"the cell list names {int(wanted.duplicated().sum())} cells more than once "
                         f"(for example {wanted[wanted.duplicated()].iloc[0].to_dict()})")
    wanted["_listed"] = True
    chosen: Dict[Tuple[str, str], pd.DataFrame] = {}
    matched = []
    for (plate, well), paths in parts.items():
        read = []
        need = ["site", "label"] + ([] if by_keys else ["object_key"])
        for path in paths:
            absent = [c for c in need if c not in set(pq.ParquetFile(path).schema_arrow.names)]
            if absent:
                raise ValueError(f"the store part {path} has no column {absent} to find the listed cells by")
            read.append(pq.read_table(path, columns=need).to_pandas())
        native = pd.concat(read, ignore_index=True)
        if by_keys:
            text = pd.DataFrame({"plate": str(plate), "well": str(well),
                                 "site": _key_values(native["site"], "site").to_numpy(),
                                 "label": _key_values(native["label"], "label").to_numpy()})
        else:
            _require_unique_keys(f"{plate} {well}", native)
            text = pd.DataFrame({"object_key": _key_values(native["object_key"], "object_key").to_numpy()})
        hit = text.merge(wanted, on=names, how="left", sort=False)["_listed"].notna().to_numpy()
        if hit.any():
            chosen[(str(plate), str(well))] = native.loc[hit, ["site", "label"]].reset_index(drop=True)
            matched.append(text[hit])
    found = sum(len(m) for m in matched)
    if found != len(wanted):
        seen = pd.concat(matched, ignore_index=True) if matched else pd.DataFrame(columns=names)
        seen["_seen"] = True
        left = wanted.merge(seen, on=names, how="left", sort=False)
        example = left.loc[left["_seen"].isna(), names].iloc[0].to_dict()
        raise ValueError(f"the store table has {found} of the {len(wanted)} listed cells; "
                         f"{len(wanted) - found} are not in it (for example {example}); every listed cell "
                         f"must be in the profiled wells")
    return chosen


def _listed_cell(frame: pd.DataFrame, *, prefix: str, controls: set) -> np.ndarray:
    """Every cell of an explicit cell list is profiled; its control guides join the pseudo-gene pool."""
    gene, guide = frame["gene"], frame["sgRNA"]
    controls.update(guide[gene.astype(str).str.startswith(prefix) & guide.notna()].astype(str))
    return np.ones(len(frame), bool)


def _text_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    """The four key columns of a well's cells as text, the form the embedding keys are compared in."""
    return pd.MultiIndex.from_arrays([frame["plate"].astype(str).to_numpy(), frame["well"].astype(str).to_numpy(),
                                      _key_values(frame["site"], "site").to_numpy(),
                                      _key_values(frame["label"], "label").to_numpy()])


def _with_embedding_row(frame: pd.DataFrame, *, choose: Callable[[pd.DataFrame], Any], present: pd.MultiIndex,
                        dropped: List[pd.DataFrame]) -> np.ndarray:
    """The cells ``choose`` keeps that have an embedding row; the others are added to ``dropped``.

    :param frame: a well's narrow columns, with ``plate``, ``well``, ``site`` and ``label``.
    :param choose: the selection the cells pass first.
    :param present: the text keys of every embedding row.
    :param dropped: the left-out cells' text keys, one table per well, appended to.
    :returns: the cells to profile.
    """
    keep = np.asarray(choose(frame), bool)
    keys = _text_keys(frame)
    has = np.asarray(keys.isin(present), bool)
    lost = keep & ~has
    if lost.any():
        dropped.append(pd.DataFrame(list(keys[lost]), columns=list(EMBEDDING_KEYS)))
    return keep & has


def _missing_rows_record(mode: str, dropped: Sequence[pd.DataFrame]) -> Dict[str, Any]:
    """``info["missing_rows"]``: the mode, how many cells were left out, per well, and a sample of their keys."""
    if not dropped:
        return {"mode": mode, "dropped": 0, "per_well": {}, "sample": []}
    lost = pd.concat(dropped, ignore_index=True)
    per_well = lost.groupby(["plate", "well"], sort=True).size()
    return {"mode": mode, "dropped": int(len(lost)),
            "per_well": {f"{p} {w}": int(n) for (p, w), n in per_well.items()},
            "sample": lost.head(EMBEDDING_MISSING_SAMPLE).to_dict("records")}


def profile_from_embedding(store: Any, embedding_source: Any, recipe: Union[str, Mapping[str, Any], None] = "cell_tvn_nt",
                           fuse_with_features: bool = False, memory_gb: Optional[float] = EMBEDDING_MEMORY_GB, *,
                           settings: Optional[Mapping[str, Any]] = None, table: str = "cells",
                           wells: Optional[Sequence[Any]] = None, features: Optional[Sequence[str]] = None,
                           embedding_columns: Optional[Sequence[str]] = None,
                           cell_state: str = "interphase_rule", genotyped_only: bool = True,
                           scratch_dir: Optional[str] = None, row_block: int = ops_tvn.STREAM_ROWS,
                           report: Optional[Callable[[str], None]] = None, pca_components: Any = None,
                           pca_grid_score: Optional[Callable[[pd.DataFrame, pd.DataFrame], float]] = None,
                           cells: Any = None, on_missing_rows: str = "refuse", clean: bool = True,
                           require_rows_in: Optional[Sequence[Any]] = None
                           ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Gene and guide profiles from a per-cell embedding made outside the store, at plate scale (item 1200).

    The cells are the store's: every cell of ``table`` in ``cell_state``
    (interphase by the store's ``mitotic`` call by default), without the
    biased seam rescues unless ``ops_profile_include_biased_rescues`` is
    set, and with ``genotyped_only`` only cells with a gene and a guide.
    Each is joined to its embedding row by ``plate``, ``well``, ``site``
    and ``label``; a cell with no row, or a cell named twice, is refused
    with the count and an example. Embedding rows of other cells (mitotic
    cells, other wells) are left out and counted. Then the SAME call as the
    measured features, :func:`spacr.ops_tvn.cells_to_profiles` with the
    plate-wide clean, runs the recipe: for ``'cell_tvn_nt'`` the PCA fitted
    on 100,000 pooled cells (seed 0) centred and scaled by well, keeping
    the components ``pca_components`` asks for (by default 99 % of the
    variance while that needs at most 512 components, else the best of
    the counts of :data:`EMBEDDING_PCA_COMPONENTS`), TVN on the non-targeting cells with the well as batch
    (epsilon 0, Brieflow's rotation), and the 10 % trimmed mean of the
    cells of each guide and of each gene, the non-targeting guides pooled
    into pseudo-genes. An embedding that IS the measured feature matrix
    gives the measured-feature profile value for value
    (tests/test_profiles_from_an_external_embedding_1200.py).

    Everything runs out of core: the embedding is read ``row_block`` rows
    at a time (float16 is read as it is stored and computed in float32) and
    written to per-well float32 memory maps in a new folder under
    ``scratch_dir``, deleted at the end, as are the cleaned wells and the
    cells-by-components embedding of the recipe.

    With ``fuse_with_features`` the store's measured features (``features``)
    and the embedding are profiled side by side (S+E): the two blocks are
    put next to each other, cleaned together, centred and scaled by well
    column by column as the recipe does, and then every column of a block
    is multiplied by 1 over the square root of the number of its columns
    the clean kept (:func:`spacr.ops_tvn.block_scaling_weights`), so each
    block's variances sum to 1 within each well and the two blocks weigh
    the same in the PCA whatever their widths; ``info["column_blocks"]``
    records the widths, kept columns and weights.

    :param store: a spaCR store project folder (or an open :class:`spacr.store.Store`)
        whose ``table`` has ``gene``, ``sgRNA``, ``site``, ``label`` and
        ``mitotic`` (for the interphase state).
    :param embedding_source: a Parquet file keyed by ``plate``, ``well``,
        ``site`` and ``label``, a store table (:func:`store_table_source`;
        without a ``store`` it is a table of ``store``), or a ``.npy``
        matrix with a keys table, as :func:`open_embedding_source` takes.
    :param recipe: the profile recipe: a name of
        :data:`spacr.ops_tvn.PROFILE_PRESETS` (default ``'cell_tvn_nt'``) or
        a mapping, resolved with ``settings`` by
        :func:`spacr.ops_tvn.resolve_profile_settings`. A recipe that needs
        each well whole first (``knn`` impute, ``lof``) is refused.
    :param fuse_with_features: profile the measured features and the embedding together (S+E).
    :param memory_gb: the memory budget in GB (default 20); the plate-wide
        clean takes half of it for its column block, the rest is for the
        PCA sample, the cell labels and one block of rows. None lets the
        clean take half of the free memory less 8 GB.
    :param settings: further profile settings, as for
        :func:`spacr.ops_tvn.profile_cell_tables`: ``ops_profile_min_cells``,
        ``ops_control_prefix``, ``ops_profile_pca_variance``,
        ``ops_well_statistics``, ``ops_profile_include_biased_rescues`` and
        the recipe rows.
    :param table: the store table of the cells.
    :param wells: the wells to profile, as for :func:`spacr.ops_tvn.store_well_parts`; None takes all.
    :param features: the measured features fused with the embedding; None
        takes :func:`spacr.ops_tvn.store_feature_columns` without those
        ``ops_profile_left_out_features`` in ``settings`` names.
    :param embedding_columns: the embedding columns of a Parquet source.
    :param cell_state: ``'interphase_rule'`` (the default) or ``'all'``.
    :param genotyped_only: leave out cells without a gene or a guide.
    :param scratch_dir: the folder the per-well files go in (a new
        subfolder, deleted at the end); None is the system temporary
        folder. Put it on a large local disk.
    :param row_block: rows read at a time from the store and the embedding.
    :param report: called with progress lines.
    :param pca_components: how many components the per-cell PCA keeps
        (item 1205), any value
        :func:`spacr.ops_tvn.profile_pca_components` reads: a whole number
        K, ``'up to K'``, a share, ``'variance'`` (the
        ``ops_profile_pca_variance`` rule, the measured-feature default) or
        a list of counts to choose from. None (the default) takes
        ``ops_profile_pca_components`` from ``settings`` when it is set
        there, else :data:`EMBEDDING_PCA_COMPONENTS`: a high-dimensional
        embedding needs many components to reach 99 % of its variance, and
        the TVN then whitens the low-variance ones up to the weight of the
        rest. ``info["pca"]`` records the count, the variance it explains
        and the mode.
    :param pca_grid_score: the criterion of a list of counts, as
        :func:`spacr.ops_tvn.cells_to_profiles` takes it; None is
        :func:`spacr.ops_tvn.guide_agreement`.
    :param cells: the parity and check path (item 1200b): an explicit cell
        list, a table with ``plate``, ``well``, ``site`` and ``label`` or
        with ``object_key``, or an iterable of ``(plate, well, site,
        label)`` tuples or of object keys. Exactly these cells are
        profiled, in the store's order, in place of the selection by
        ``cell_state``, ``genotyped_only`` and the biased-rescue rule
        (those three are then not read); a listed cell the store does not
        have, or one listed twice, is refused. Their control guides make
        the pseudo-gene pool. None (the default) is the store's own
        selection, the one Measure and OPS share (Einar, 2026-12-10). Use
        it to reproduce a reference profile made from a matched cell list.
    :param on_missing_rows: what a profiled cell without an embedding row
        does: ``'refuse'`` (the default) raises; ``'drop_and_report'``
        leaves it out and ``info["missing_rows"]`` records how many, per
        well, and a sample of their keys.
    :param clean: run the plate-wide clean first (the default, as the
        measured features). False profiles the embedding as it is, the
        per-cell PCA centred and scaled by well with the two-pass
        statistics and nothing dropped or filled, as a reference script
        without the clean does; a non-finite value then stops the PCA.
        Fusion needs the clean (the measured features have gaps).
    :param require_rows_in: further embedding sources (as
        ``embedding_source`` takes them) whose rows a cell must also have
        under ``'drop_and_report'``, so that arms profiled from different
        sources keep the same cells (:func:`spacr.embedder.evaluate_s_plus_e`).
    :returns: ``(genes, guides, info)`` with the columns and row order of
        :func:`spacr.ops_tvn.profile_cell_tables`: ``genes`` has ``gene``,
        ``n_cells`` and ``PC_*``; ``guides`` has ``guide``, ``gene``,
        ``n_cells`` and ``PC_*``; ``info`` has what
        :func:`spacr.ops_tvn.cells_to_profiles` records plus ``recipe``,
        ``tvn_whiten_epsilon``, ``embedding`` (source, dimensions, dtype,
        rows used and not profiled, the most rows read at once),
        ``features`` (fused measured features, 0 without fusion),
        ``memory_gb`` and ``peak_rss_gb`` (the process peak so far), and
        the options of item 1200b: ``selection`` (``'store'`` or
        ``'cell_list'``, the cells listed, ``cell_state`` and
        ``genotyped_only``), ``on_missing_rows``, ``missing_rows``,
        ``plate_clean`` and ``require_rows_in`` (how many further sources).
    :raises ValueError: for missing or repeated keys, an unknown cell state,
        a recipe that cannot run plate-wide, a budget that is not positive,
        an unknown ``on_missing_rows``, a cell list the store does not hold,
        or fusion without the clean.
    """
    say = report or (lambda text: None)
    if cell_state not in EMBEDDING_CELL_STATES:
        raise ValueError(f"cell_state must be one of {list(EMBEDDING_CELL_STATES)}; got {cell_state!r}")
    if memory_gb is not None and not float(memory_gb) > 0:
        raise ValueError(f"memory_gb must be a positive number of GB or None; got {memory_gb!r}")
    if int(row_block) < 1:
        raise ValueError(f"row_block must be 1 or more; got {row_block!r}")
    if on_missing_rows not in EMBEDDING_ON_MISSING_ROWS:
        raise ValueError(f"on_missing_rows must be one of {list(EMBEDDING_ON_MISSING_ROWS)}; "
                         f"got {on_missing_rows!r}")
    if fuse_with_features and not clean:
        raise ValueError("fusion needs the plate-wide clean (clean=True): the measured features have gaps "
                         "it fills")
    resolved_recipe, resolved = ops_tvn.resolve_profile_settings({**dict(settings or {}),
                                                                  "ops_profile_recipe": recipe})
    if not ops_tvn._streams(resolved_recipe, cell_state, ()):
        raise ValueError("this recipe needs each well whole before the plate-wide clean (knn impute or the lof "
                         "filter), which an embedding profile cannot follow; use a recipe with "
                         "ops_profile_impute 'median' and ops_profile_outlier_filter 'off'")
    if pca_components is None:
        given = dict(settings or {}).get("ops_profile_pca_components")
        pca_components = EMBEDDING_PCA_COMPONENTS if given is None or given == "" else given
    components = ops_tvn.profile_pca_components({**resolved, "ops_profile_pca_components": pca_components})
    prefix = str(resolved.get("ops_control_prefix") or "nontargeting")
    epsilon = float(resolved["ops_tvn_whiten_epsilon"])
    min_cells = resolved.get("ops_profile_min_cells")
    min_cells = 10 if min_cells is None or min_cells == "" else int(min_cells)
    parts = ops_tvn._well_sources(store, wells, table)
    listed = None
    if cells is not None:
        listed = _listed_cells(cells, parts)
        parts = {k: v for k, v in parts.items() if tuple(map(str, k)) in listed}
        filters = []
    else:
        filters = (["mitotic"] if cell_state == "interphase_rule" else []) + _present_in_every_part(
            parts, ops_tvn.RESCUE_BIAS_COLUMNS)
    measured, left_out = [], []
    if fuse_with_features:
        if features is None:
            features, left_out = ops_tvn._without_left_out(
                ops_tvn.store_feature_columns(parts, table=table), resolved)
        measured = [str(c) for c in features]
    if isinstance(embedding_source, Mapping) and "table" in embedding_source \
            and embedding_source.get("store") is None:
        embedding_source = {**embedding_source, "store": store}
    opened = open_embedding_source(embedding_source, embedding_columns)
    extra = ([require_rows_in] if isinstance(require_rows_in, (str, os.PathLike, Mapping))
             else list(require_rows_in or ()))
    say(f"embedding: {opened['rows']} rows x {opened['dims']} dimensions ({opened['dtype']}); components: "
        f"{components['mode']} {components['k'] or components['grid'] or components['variance']}")
    if scratch_dir:
        os.makedirs(str(scratch_dir), exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="spacr_embedding_profile_", dir=scratch_dir or None)
    try:
        controls: set = set()
        dropped: List[pd.DataFrame] = []
        choose = (partial(_listed_cell, prefix=prefix, controls=controls) if listed is not None else
                  partial(_profiled_cell, state=cell_state, settings=resolved, prefix=prefix,
                          genotyped_only=genotyped_only, controls=controls))
        if on_missing_rows == "drop_and_report":
            present = pd.MultiIndex.from_frame(opened["keys"])
            for other in extra:
                if isinstance(other, Mapping) and "table" in other and other.get("store") is None:
                    other = {**other, "store": store}
                present = present.intersection(pd.MultiIndex.from_frame(open_embedding_source(other)["keys"]))
            choose = partial(_with_embedding_row, choose=choose, present=present, dropped=dropped)
        stored, metas, loaded = ops_tvn.stream_store_wells(
            parts, measured, os.path.join(scratch, "features") if measured else None, table=table,
            control_prefix=prefix, keys=listed, row_filter=choose,
            filter_columns=filters, nonfinite_to_nan=True, row_block=row_block, batch_column="plate_well",
            carry=("site", "label"))
        for (plate, well), n in zip(loaded["wells"], loaded["cells"]):
            say(f"embedding profile: {plate} {well}: {n} {cell_state} cells")
        target_well, target_row, joined = _join_targets(opened, metas)
        embedded, largest = _scatter_embedding(opened, target_well, target_row, loaded["cells"],
                                               os.path.join(scratch, "embedding"), row_block)
        del target_well, target_row
        values = ([_ColumnStack([f, e]) for f, e in zip(stored, embedded)] if measured else embedded)
        excluded = []
        if listed is None and not resolved.get("ops_profile_include_biased_rescues"):
            for paths in (parts[tuple(w)] for w in loaded["wells"]):
                for path in paths:
                    left = ops_tvn._rescue_left_out(path, resolved, cell_state, None, None)
                    if left is not None:
                        excluded.append(left)
        genes, guides, made = ops_tvn.cells_to_profiles(
            values, metas, resolved_recipe, whiten_epsilon=epsilon, control_prefix=prefix,
            control_guides=sorted(controls), min_cells=min_cells,
            well_statistics=ops_tvn._check_well_statistics(resolved.get("ops_well_statistics")),
            out_of_core=True, scratch_dir=os.path.join(scratch, "profile"), clean=bool(clean),
            clean_memory_gb=None if memory_gb is None else EMBEDDING_CLEAN_SHARE * float(memory_gb),
            pca_variance=ops_tvn.profile_pca_variance(resolved), pca_components=components,
            pca_grid_score=pca_grid_score,
            column_blocks=[len(measured), int(opened["dims"])] if measured else None)
        del values, stored, embedded
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    guides, genes = ops_tvn.profiled_counts(guides, genes,
                                            pd.concat(excluded, ignore_index=True) if excluded else None)
    made.pop("kept_cells", None)
    from .ops_engine import _peak_rss_gb

    peak = _peak_rss_gb()
    info = {**made, "recipe": resolved_recipe, "tvn_whiten_epsilon": epsilon, "cell_state": cell_state,
            "features": len(measured), **({"left_out_features": left_out} if left_out else {}), "memory_gb": memory_gb, "peak_rss_gb": round(peak, 3),
            "embedding": {"kind": opened["kind"], "path": opened["path"], "dims": int(opened["dims"]),
                          "dtype": opened["dtype"], "largest_read_rows": int(largest),
                          "row_block": int(row_block), **joined},
            "selection": {"mode": "store" if listed is None else "cell_list",
                          "cells_listed": None if listed is None else int(sum(len(k) for k in listed.values())),
                          "cell_state": cell_state if listed is None else None,
                          "genotyped_only": bool(genotyped_only) if listed is None else None},
            "on_missing_rows": on_missing_rows, "missing_rows": _missing_rows_record(on_missing_rows, dropped),
            "plate_clean": bool(clean), "require_rows_in": len(extra)}
    return genes, guides, info
