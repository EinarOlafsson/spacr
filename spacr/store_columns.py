"""The store's column registry: the columns a table may GAIN (item 1190).

A spaCR store table has one schema. A write of some wells that brings a
new column extends that schema only when the column is declared: here, for
the table, or by the writer itself (``adds_columns`` of
:func:`spacr.store.writer` and :func:`spacr.store.write_table`). The
register (:func:`spacr.store._reconcile`) then gives every other part of the
table the column as typed nulls, in the same transaction, whichever writer
wrote the part (item 1170's additive schema evolution). An undeclared
column is still refused, naming this file, so an accidental column never
reaches every well; a value that does not fit a column's type is still
refused.

:data:`ADDED_COLUMNS` lists, per STORE table name (an OPS table is stored
without its ``ops_`` prefix; a key ending in ``_`` is a prefix of a family
of tables named by plate), only the columns added since the table's first
write, or written under some settings and not others. A table's original
columns are in every part already and need no entry. Each column carries
its type (item 1192): a backfill, or a part whose values of the column are
all null, stores it in that type, never the Parquet null type, so a later
write of real values fits; :func:`declared` is the lookup.
:data:`ROOT_COLUMNS` does the same for the OPS run-folder root tables
written beside the store (:func:`conform_root`).

:data:`STORE_WRITERS` names every function outside :mod:`spacr.store` that
writes or registers store parts, with the tables it writes;
``tests/test_store_column_registry_1190.py`` checks it against a scan of the
package, so a new writer is reviewed for the columns it may add.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

__all__ = ["ADDED_COLUMNS", "ROOT_COLUMNS", "STORE_WRITERS", "added_columns",
           "arrow_type", "conform_root", "declared"]

#: The 1139h ownership provenance with the types the merge phase writes
#: (item 1192): text status, int32 source field, uint32 source label and a
#: float32 clipped fraction.
_OWNER_PROVENANCE: Dict[str, str] = {
    "owner_status": "string", "rescue_source_field": "int32",
    "rescue_source_label": "uint32", "rescue_clipped_fraction": "float"}
_RESCUE_BIAS: Dict[str, str] = {"rescue_biased": "bool",
                                "rescue_unclipped": "bool"}

#: Store table (or ``<prefix>_``) -> the columns a partial write may add,
#: each with its Arrow type name (item 1192: a column all of whose values
#: are null is stored in this type, never the null type).
#: ``merge``: the 1139h ownership provenance, and the margin ownership
#: depth ``sbs_depth_px`` (items 852/853, written only when
#: ``ops_ownership`` is not ``closer_match``). ``objects`` and ``cells_``
#: (the aggregate cells table): the 1181 rescue bias flags, ``cells_`` also
#: the 1139h provenance. ``cell_cycle``: the 1139h provenance, for the
#: rescued cells item 1165 brings to the cell-cycle phase.
#: ``crop_index``: ``crop_key`` and ``object_key`` (item 1148, schema 1008).
ADDED_COLUMNS: Dict[str, Dict[str, str]] = {
    "merge": {**_OWNER_PROVENANCE, "sbs_depth_px": "double"},
    "objects": dict(_RESCUE_BIAS),
    "cells_": {**_OWNER_PROVENANCE, **_RESCUE_BIAS},
    "cell_cycle": dict(_OWNER_PROVENANCE),
    "crop_index": {"crop_key": "string", "object_key": "int64"},
}

#: OPS run-folder ROOT table (written beside the store, one Parquet file per
#: well, not registered) -> the columns some runs add, with their Arrow type
#: names (item 1192). ``ops_cross_field`` (``ops_cross_field_<well>.parquet``,
#: :func:`spacr.ops_engine._ph_cross_field_table`): the centroid-rule
#: status columns, ``nucleus_touches_field_edge`` (item 1137b) and the 1139
#: rescue columns, in the order the table writes them. The rescue source
#: field and label are float64 there: the rescue sets them on some rows of
#: a column the other rows lack.
ROOT_COLUMNS: Dict[str, Dict[str, str]] = {
    "ops_cross_field": {
        "nearest_field": "int64", "owner_fallback": "bool",
        "owner_status": "string", "nearest_missed_reason": "string",
        "nucleus_touches_field_edge": "bool",
        "rescue_source_field": "double", "rescue_source_label": "double",
        "rescue_failed": "string", "rescue_clipped_fraction": "double",
        "rescue_unclipped": "bool", "rescue_biased": "bool"},
}

#: Arrow type name -> pandas dtype that holds all-null values in that type.
_PANDAS = {"string": "string", "bool": "boolean", "int32": "Int32",
           "uint32": "UInt32", "int64": "Int64", "float": "float32",
           "double": "float64"}

#: ``module:function`` -> the store tables it writes or registers. ``*``
#: is any table its caller names (a generic writer); ``register`` is a
#: function that only registers parts other writers wrote.
STORE_WRITERS: Dict[str, Tuple[str, ...]] = {
    "spacr.core:_watch_merge_store": ("register",),
    "spacr.crop_store:_crop_index_writer": ("crop_index",),
    "spacr.crop_store:_IndexStream.finish": ("crop_index",),
    "spacr.crop_store:_write_crop_index": ("crop_index",),
    "spacr.crop_store:_store_set_rows": ("crop_sets",),
    "spacr.deep_spacr:register_model_card": ("register",),
    "spacr.embedding_profiles:embed_crop_shard": ("embedding",),
    "spacr.measure:_add_original_filename_columns_store": ("register",),
    "spacr.measure:_write_measure_store": ("*",),
    "spacr.measurement_store:ensure_store": ("register",),
    "spacr.measurement_store:rewrite_table": ("*",),
    "spacr.measurement_store:spool_field": ("*",),
    "spacr.measurement_store:spooled_fields": ("register",),
    "spacr.measurement_store:compact": ("register",),
    "spacr.measurement_store:retire_legacy_database": ("register",),
    "spacr.measurement_store:_Session.persist": ("register",),
    "spacr.ops_clusters:write_cluster_arrays": ("*",),
    "spacr.ops_engine:_ph_stream_well": ("*",),
    "spacr.ops_engine:_ph_tables": ("image",),
    "spacr.ops_engine:_ops_store_write": ("register",),
    "spacr.ops_engine:_ph_reown_store": ("register",),
    "spacr.ops_store:_write_part": ("*",),
    "spacr.ops_store:_write_parts": ("register",),
    "spacr.ops_store:_write_well": ("register",),
    "spacr.plate_measurements:_write_merged": ("*",),
    "spacr.plate_measurements:save_merge": ("register",),
    "spacr.power_ops:write_ops_screen": ("*",),
}


def _entry(table: str) -> Dict[str, str]:
    """The :data:`ADDED_COLUMNS` or :data:`ROOT_COLUMNS` entry of ``table``."""
    if table in ROOT_COLUMNS:
        return ROOT_COLUMNS[table]
    if table in ADDED_COLUMNS:
        return ADDED_COLUMNS[table]
    prefixes = [k for k in ADDED_COLUMNS
                if k.endswith("_") and table.startswith(k) and len(table) > len(k)]
    return ADDED_COLUMNS[max(prefixes, key=len)] if prefixes else {}


def added_columns(table: str) -> Tuple[str, ...]:
    """The columns ``table`` may gain on a write of some of its parts.

    :param table: a store table name.
    :returns: the names of its :data:`ADDED_COLUMNS` entry, or that of the
        longest ``<prefix>_`` key it starts with; empty when there is none.
    """
    return tuple(_entry(table))


def declared(table: str) -> Dict[str, str]:
    """The declared added columns of a table and their types (item 1192).

    The lookup a strict comparison of two stores or run folders uses: a
    column named here may be missing from older parts or files, and its
    type is the one a part holding only nulls must still have.

    :param table: a store table name (an OPS table without its ``ops_``
        prefix, a ``cells_<plate>`` table by its family) or an OPS run-folder
        root table name of :data:`ROOT_COLUMNS` (``ops_cross_field``).
    :returns: column name -> Arrow type name (``string``, ``bool``,
        ``int32``, ``uint32``, ``int64``, ``float``, ``double``), a new
        dict; empty when the table declares no added column.
    """
    return dict(_entry(table))


def arrow_type(name: str):
    """The pyarrow type of an Arrow type name of the registry.

    :param name: a type name of :data:`ADDED_COLUMNS` or :data:`ROOT_COLUMNS`.
    :returns: the ``pyarrow.DataType``.
    :raises ValueError: when ``name`` is not a registry type name.
    """
    import pyarrow as pa

    types = {"string": pa.string(), "bool": pa.bool_(), "int32": pa.int32(),
             "uint32": pa.uint32(), "int64": pa.int64(),
             "float": pa.float32(), "double": pa.float64()}
    if name not in types:
        raise ValueError(f"{name!r} is not a type name of spacr/store_columns.py")
    return types[name]


def conform_root(table: str, frame, base: Sequence[str]):
    """An OPS root table's rows with its declared columns in their declared types.

    Item 1192: a root table file is written per well outside the store, so
    nothing reconciles it with the other wells' files. A declared column
    all of whose values are null is given its declared dtype (a column of
    ``None`` would otherwise be written in the Parquet null type); a column
    that holds values keeps the writer's dtype.

    :param table: a :data:`ROOT_COLUMNS` table name.
    :param frame: the pandas rows about to be written.
    :param base: the table's own columns, which need no declaration.
    :returns: ``frame``, or a copy with retyped columns.
    :raises ValueError: when ``frame`` holds a column that is neither in
        ``base`` nor declared for ``table`` in :data:`ROOT_COLUMNS`.
    """
    types = ROOT_COLUMNS.get(table, {})
    extra = [c for c in frame.columns if c not in set(base) and c not in types]
    if extra:
        raise ValueError(
            f"{table}: column(s) {', '.join(map(str, extra[:5]))} are not "
            f"declared; add them with their type to ROOT_COLUMNS in "
            f"spacr/store_columns.py")
    nulls = [c for c in types if c in frame.columns
             and bool(frame[c].isna().all())
             and str(frame[c].dtype) != _PANDAS[types[c]]]
    if not nulls:
        return frame
    out = frame.copy()
    for column in nulls:
        out[column] = out[column].astype(object).where(
            out[column].notna(), None).astype(_PANDAS[types[column]])
    return out
