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
columns are in every part already and need no entry.

:data:`STORE_WRITERS` names every function outside :mod:`spacr.store` that
writes or registers store parts, with the tables it writes;
``tests/test_store_column_registry_1190.py`` checks it against a scan of the
package, so a new writer is reviewed for the columns it may add.
"""
from __future__ import annotations

from typing import Dict, Tuple

__all__ = ["ADDED_COLUMNS", "STORE_WRITERS", "added_columns"]

_OWNER_PROVENANCE = ("owner_status", "rescue_source_field",
                     "rescue_source_label", "rescue_clipped_fraction")
_RESCUE_BIAS = ("rescue_biased", "rescue_unclipped")

#: Store table (or ``<prefix>_``) -> the columns a partial write may add.
#: ``merge``: the 1139h ownership provenance, and the margin ownership
#: depth ``sbs_depth_px`` (items 852/853, written only when
#: ``ops_ownership`` is not ``closer_match``). ``objects`` and ``cells_``
#: (the aggregate cells table): the 1181 rescue bias flags, ``cells_`` also
#: the 1139h provenance. ``cell_cycle``: the 1139h provenance, for the
#: rescued cells item 1165 brings to the cell-cycle phase.
#: ``crop_index``: ``crop_key`` and ``object_key`` (item 1148, schema 1008).
ADDED_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "merge": (*_OWNER_PROVENANCE, "sbs_depth_px"),
    "objects": _RESCUE_BIAS,
    "cells_": (*_OWNER_PROVENANCE, *_RESCUE_BIAS),
    "cell_cycle": _OWNER_PROVENANCE,
    "crop_index": ("crop_key", "object_key"),
}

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


def added_columns(table: str) -> Tuple[str, ...]:
    """The columns ``table`` may gain on a write of some of its parts.

    :param table: a store table name.
    :returns: its :data:`ADDED_COLUMNS` entry, or that of the longest
        ``<prefix>_`` key it starts with; empty when there is none.
    """
    if table in ADDED_COLUMNS:
        return ADDED_COLUMNS[table]
    prefixes = [k for k in ADDED_COLUMNS
                if k.endswith("_") and table.startswith(k) and len(table) > len(k)]
    return ADDED_COLUMNS[max(prefixes, key=len)] if prefixes else ()
