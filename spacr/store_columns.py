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

import fnmatch
from typing import Dict, Optional, Sequence, Tuple

__all__ = ["ADDED_COLUMNS", "ADDED_PATTERNS", "INTENSITY_STATISTICS",
           "LEAST_FLOAT_RULES", "MITOTIC_INPUTS", "ROOT_COLUMNS",
           "INTEGER_MEASUREMENTS", "ROOT_OPEN", "ROOT_WRITERS",
           "STORE_WRITERS", "added_columns", "arrow_type", "conform_root",
           "conform_root_schema", "declared", "declared_type",
           "integer_measurement", "least_float", "root_type"]

#: The 1139h ownership provenance with the types the merge phase writes
#: (item 1192): text status, int32 source field, uint32 source label and a
#: float32 clipped fraction.
_OWNER_PROVENANCE: Dict[str, str] = {
    "owner_status": "string", "rescue_source_field": "int32",
    "rescue_source_label": "uint32", "rescue_clipped_fraction": "float"}
_RESCUE_BIAS: Dict[str, str] = {"rescue_biased": "bool",
                                "rescue_unclipped": "bool",
                                "rescue_degenerate": "bool"}
_RESCUE_SHAPE: Dict[str, str] = {"rescue_cell_pieces": "int32",
                                 "rescue_nucleus_pieces": "int32",
                                 "rescue_degenerate": "bool"}
_COVERAGE: Dict[str, str] = {"secondary_coverage": "float",
                             "secondary_partial": "int8"}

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
#: ``geometry``: the fields the stitch anchored on another cycle than the
#: reference (item 1265, :func:`spacr.ops_engine._store_geometry`), written
#: for a well that has one.
#: ``field_exclusions``: the fields an OPS run left out, per well (item
#: 1214, :func:`spacr.ops_engine._store_field_exclusions`); declared so a
#: well with no exclusion left stores its empty part in these types.
#: ``cell``, ``nucleus``, ``cytoplasm`` and ``cell_wide`` (and so their
#: ``__keys`` tables, which take the entry of their main table): the 1139h
#: provenance the OPS phenotype store writer adds to every table it writes
#: (:func:`spacr.ops_engine._ph_stream_well`, ``adds_columns``; also the
#: re-own :func:`spacr.ops_engine._ph_reown_store`), in the types of
#: :func:`spacr.ops_engine._ph_owner_provenance_fields`, and ``field``,
#: the int32 field number the store writer derives from ``fieldID``
#: (:func:`spacr.store._field_numbers`, item 1148) (item 1195c). ``cell``
#: and ``cell_wide`` also ``n_nuclei`` (item 1214): how many nuclei the
#: cell holds, before ``ops_ph_extra_nuclei`` drops or merges any; and
#: ``flatfield_replaced`` (item 1179): the nucleus centre lies in a flat-field
#: block that rests on too few objects and took the nearest supported value;
#: and ``flatfield_map`` (item 1180): which flat-field maps the intensities
#: were corrected with, only with ``ops_flatfield_final_map`` ``'all_masks'``;
#: and ``secondary_coverage`` and ``secondary_partial`` (item 1253, measured
#: since item 1212): the share of the cell's pixels every moved channel
#: covers, and 1 where that is below 1;
#: and ``feature_definitions`` (item 1252): which definitions the features were
#: measured with (:mod:`spacr.measurement_schema`), null for the first;
#: and ``foci_parameters``: the settings of the foci columns, null without them.
#: ``barcodes``: ``two_genes`` (item 1272), 1 for a nucleus whose reads and
#: call name two or more genes, null in a well decoded before.
#: ``phenotype``: the transform the merge solves for a field. The
#: first well merged adds these columns while other wells are placed and not
#: merged yet, as when all wells are placed before any is merged. In the same
#: way the first well registered adds the ``secondary_*`` columns, the shift of
#: the second acquisition (item 1297).
ADDED_COLUMNS: Dict[str, Dict[str, str]] = {
    "merge": {**_OWNER_PROVENANCE, "sbs_depth_px": "double"},
    "cell": {**_OWNER_PROVENANCE, "field": "int32", "n_nuclei": "int32",
             "flatfield_replaced": "bool", "flatfield_map": "string", **_COVERAGE,
             "feature_definitions": "int32", "foci_parameters": "string"},
    "nucleus": {**_OWNER_PROVENANCE, "field": "int32",
        "feature_definitions": "int32", "foci_parameters": "string"},
    "cytoplasm": {**_OWNER_PROVENANCE, "field": "int32",
        "feature_definitions": "int32", "foci_parameters": "string"},
    "cell_wide": {**_OWNER_PROVENANCE, "field": "int32", "n_nuclei": "int32",
                  "flatfield_replaced": "bool", "flatfield_map": "string", **_COVERAGE,
                  "feature_definitions": "int32", "foci_parameters": "string"},
    "objects": dict(_RESCUE_BIAS),
    "cells_": {**_OWNER_PROVENANCE, **_RESCUE_BIAS},
    "cell_cycle": dict(_OWNER_PROVENANCE),
    "crop_index": {"crop_key": "string", "object_key": "int64"},
    "phenotype": {**{name: "double" for name in (
        "refined", "refined_inliers", "refined_residual_px", "refined_scale",
        "refined_rotation_deg", "refined_offset_y", "refined_offset_x",
        "refined_shift_px", "align_a11", "align_a12", "align_a21", "align_a22",
        "align_ty", "align_tx", "align_tile_groups",
        "secondary_dy", "secondary_dx", "secondary_fallback", "secondary_raw_dy",
        "secondary_raw_dx", "secondary_ncc", "secondary_ncc_applied",
        "secondary_fit_dy", "secondary_fit_dx", "secondary_fit_residual")},
        "secondary_method": "string",
        "align_model": "string", "align_device": "string",
        "align_tile_transforms": "string"},
    "geometry": {"anchor_cycle": "int64", "nuclear_cycle": "int64",
                 "nuclear_dy": "int64", "nuclear_dx": "int64"},
    "barcodes": {"two_genes": "int8"},
    "field_exclusions": {"phase": "string", "site": "int64", "path": "string",
                         "kind": "string", "reason": "string", "source": "string"},
}

#: Store table -> ``fnmatch`` patterns of added columns named by channel,
#: with their Arrow type names (item 1202). ``*_weighted_hu_degenerate``:
#: the flag :func:`spacr.measure.measure_intensity_moments` writes per
#: channel beside the weighted Hu invariants (``cell_channel_3_weighted_hu_
#: degenerate`` in an OPS table), True where the object's weights give no
#: invariants and they are NaN. A store written before it lacks the column,
#: so a later part that brings it adds it (old parts read null). Matched by
#: :func:`declared_type` and :func:`added_columns`.
ADDED_PATTERNS: Dict[str, Dict[str, str]] = {
    table: {"*_weighted_hu_degenerate": "bool"}
    for table in ("cell", "nucleus", "cytoplasm", "cell_wide", "pathogen")}

#: OPS run-folder ROOT table (written beside the store, one Parquet file per
#: well, not registered) -> the columns some runs add, with their Arrow type
#: names (item 1192). Item 1192b covers every root table: a column is
#: declared when some runs write it and others do not, or when a run can
#: write it holding only nulls (an empty well's table, a column of None),
#: so a table's own column is declared too where an empty table would give
#: it the null type. A key holding ``*`` is an ``fnmatch`` pattern for
#: columns named by channel (``cell_*_g``, :func:`root_type`). ``ops_cross_field`` (``ops_cross_field_<well>.parquet``,
#: :func:`spacr.ops_engine._ph_cross_field_table`): the centroid-rule
#: status columns, ``nucleus_touches_field_edge`` (item 1137b) and the 1139
#: rescue columns, in the order the table writes them. The rescue source
#: field and label are float64 there: the rescue sets them on some rows of
#: a column the other rows lack. Item 1209 adds ``cell_edge_distance_px``
#: and ``nucleus_edge_distance_px`` (int32 field pixels to the field's
#: nearest edge, null where the copy has no nucleus) to both the mask pass
#: and the ownership table, and ``nucleus_near_field_edge`` (bool) to the
#: ownership table, after the columns before them. Item 1253 adds the pieces
#: of a rescued cell and its nucleus and ``rescue_degenerate``
#: (:data:`spacr.ops_engine._PH_RESCUE_SHAPE`).
#: ``ops_mitotic_scale`` (``ops_mitotic_scale_<well>.parquet``, item 1207,
#: :func:`spacr.ops_engine._ph_write_mitotic_scale`): one well's frozen
#: mitotic scale, every column declared, so an empty scale is typed too.
ROOT_COLUMNS: Dict[str, Dict[str, str]] = {
    "ops_cross_field": {
        "nearest_field": "int64", "owner_fallback": "bool",
        "owner_status": "string", "nearest_missed_reason": "string",
        "nucleus_touches_field_edge": "bool",
        "rescue_source_field": "double", "rescue_source_label": "double",
        "rescue_failed": "string", "rescue_clipped_fraction": "double",
        "rescue_unclipped": "bool", "rescue_biased": "bool",
        "cell_edge_distance_px": "int32", "nucleus_edge_distance_px": "int32",
        "nucleus_near_field_edge": "bool", "placed_at_well_median": "bool",
        **_RESCUE_SHAPE},
    "ops_cross_field_edges": {"distance": "double", "inter": "int64",
                              "score": "double"},
    "ops_maskpass": {
        "plate": "string", "well": "string", "site": "int64", "label": "int64",
        "cell_px": "double", "nucleus_px": "double", "cytoplasm_px": "double",
        "cell_cy": "double", "cell_cx": "double", "nucleus_cy": "double",
        "nucleus_cx": "double", "cell_*_g": "double", "nucleus_*_g": "double",
        "cytoplasm_*_g": "double", "top": "int64", "bottom": "int64",
        "left": "int64", "right": "int64", "touches_field_edge": "bool",
        "nucleus_touches_field_edge": "bool",
        "rescue_source_field": "double", "rescue_source_label": "double",
        "cell_edge_distance_px": "int32", "nucleus_edge_distance_px": "int32",
        "flatfield_replaced": "bool"},
    "ops_missing_fields": {
        "plate": "string", "well": "string", "modality": "string",
        "phase": "string", "channel": "string", "path": "string",
        "reason": "string"},
    "ops_nucleus_fragments": {
        "well": "string", "site": "int64", "label": "int64",
        "kept_label": "int64", "merged_label": "int64", "cell_label": "int64"},
    "ops_fieldcheck": {
        "plate": "string", "well": "string", "site": "int64", "cells": "int64",
        "matched": "int64", "link_rate": "double",
        "sbs_nuclei_under_field": "int64", "chance_rate": "double",
        "refined": "int64", "refined_inliers": "int64",
        "link_over_chance": "double", "dropped": "bool", "reason": "string"},
    "ops_field_rates": {
        "plate": "string", "well": "string", "site": "int64", "cells": "int64",
        "linked": "int64", "link_rate": "double", "chance_rate": "double",
        "genotyped": "int64", "genotype_rate": "double",
        "distance_median_px": "double", "distance_q95_px": "double",
        "refined": "int64", "alignment_failed": "bool", "interior": "bool",
        "link_rate_outlier": "bool", "genotype_rate_outlier": "bool"},
    "ops_owner_link_conflicts": {
        "plate": "string", "well": "string", "site": "int64", "label": "int64",
        "object_id": "int64", "distance": "double", "refined": "int64",
        "component": "int64", "is_owner": "bool"},
    "ops_ownership": {
        "plate": "string", "well": "string", "site": "int64", "label": "int64",
        "well_y": "double", "well_x": "double", "own_depth": "double",
        "best_other_depth": "double", "in_overlap_margin": "bool",
        "any_match": "bool", "owned_link": "bool", "owned": "bool",
        "ownership_rule": "string"},
    "ops_field_placements": {
        "site": "int64", "scale": "double", "rotation_deg": "double",
        "a11": "double", "a12": "double", "a21": "double", "a22": "double",
        "offset_y": "double", "offset_x": "double", "source": "string",
        "rule": "string", "field_height": "int64", "field_width": "int64"},
    "ops_phenotype_cells": {"rescue_source_field": "double",
                            "rescue_source_label": "double",
                            "n_nuclei": "int32", "flatfield_replaced": "bool", "flatfield_map": "string",
                            **_COVERAGE,
                            "feature_definitions": "int32", "foci_parameters": "string"},
    "ops_phenotype_rescued": {
        "owner_status": "string", "rescue_source_field": "int32",
        "rescue_source_label": "uint32", "rescue_clipped_fraction": "float",
        "n_nuclei": "int32", "flatfield_replaced": "bool", "flatfield_map": "string",
        **_COVERAGE, **_RESCUE_SHAPE,
        "feature_definitions": "int32", "foci_parameters": "string"},
    "ops_guides_tvn": {"gene": "string", "profile_excluded_reason": "string"},
    "ops_genes_tvn": {"gene": "string", "profile_excluded_reason": "string"},
    "ops_profile": {"gene": "string", "kind": "string"},
    "ops_mitotic_scale": {
        "plate": "string", "well": "string", "group": "string",
        "term": "string", "feature": "string", "centre": "double",
        "spread": "double", "reference_cells": "int64",
        "threshold": "double", "rule": "string", "source": "string"},
}

#: The :data:`ROOT_COLUMNS` tables whose other columns are measurement or
#: profile columns named by the run's channels and settings (item 1192b):
#: :func:`conform_root` types their declared columns and refuses no other.
#: ``ops_phenotype_cells`` (the per-copy cell table) and
#: ``ops_phenotype_rescued`` (its rescued cells) hold the measured
#: features; ``ops_guides_tvn``/``ops_genes_tvn`` the aggregate's TVN
#: profiles (``ops_<guides|genes>_<plate><tag>_tvn.parquet``); ``ops_profile``
#: every profile-option table (``ops_<name>_<plate><tag>.parquet``,
#: :func:`spacr.ops_engine._ph_profile_tables`). ``ops_maskpass`` is open
#: too: a rescue or refill rewrites the mask pass of an OLDER run folder,
#: whose columns may predate these declarations, and must not refuse it;
#: its declared columns are still typed, so the null type is never written.
ROOT_OPEN: Tuple[str, ...] = ("ops_phenotype_cells", "ops_phenotype_rescued",
                              "ops_maskpass", "ops_guides_tvn", "ops_genes_tvn",
                              "ops_profile")

#: ``module:function`` -> the :data:`ROOT_COLUMNS` tables it writes into the
#: OPS run folder (item 1192b). Each writes through :func:`conform_root` or
#: :func:`conform_root_schema` (``spacr.ops_engine._ph_write_root`` is the
#: one pandas route); ``tests/test_root_writers_1192b.py`` checks this map
#: against a scan of the OPS modules, so a new root writer is reviewed for
#: the columns it may write all-null.
ROOT_WRITERS: Dict[str, Tuple[str, ...]] = {
    "spacr.ops_engine:_ph_write_root": ("*",),
    "spacr.ops_engine:_ph_conform_cells": ("ops_phenotype_cells",),
    "spacr.ops_engine:_ph_write_cross_field": ("ops_cross_field",),
    "spacr.ops_engine:_ph_collect_fragments": ("ops_nucleus_fragments",),
    "spacr.ops_engine:_record_missing_rows": ("ops_missing_fields",),
    "spacr.ops_engine:_ph_masks": ("ops_maskpass",),
    "spacr.ops_engine:_ph_fields": ("ops_phenotype_cells",),
    "spacr.ops_engine:_ph_merge": ("ops_fieldcheck", "ops_owner_link_conflicts",
                                   "ops_ownership"),
    "spacr.ops_engine:_ph_failed_sites": ("ops_fieldcheck",),
    "spacr.ops_engine:_ph_write_field_rates": ("ops_field_rates",),
    "spacr.ops_genotypes:_new_field_rates": ("ops_field_rates",),
    "spacr.ops_engine:_ph_aggregate": ("ops_guides_tvn", "ops_genes_tvn"),
    "spacr.ops_engine:_ph_drop_embedded_rescues": ("ops_phenotype_cells",),
    "spacr.ops_engine:_ph_append_rescued_maskpass": ("ops_maskpass",),
    "spacr.ops_engine:_ph_write_rescued_rows": ("ops_phenotype_rescued",),
    "spacr.ops_engine:_ph_write_owner_placements": ("ops_field_placements",),
    "spacr.ops_engine:_ph_cross_field_ownership": ("ops_cross_field_edges",),
    "spacr.ops_engine:_ph_profile_tables": ("ops_profile",),
    "spacr.ops_engine:_ph_write_mitotic_scale": ("ops_mitotic_scale",),
}

#: Arrow type name -> pandas dtype that holds all-null values in that type
#: (``string`` goes through :func:`_pandas_dtype`).
_PANDAS = {"string": "string", "bool": "boolean", "int32": "Int32",
           "int8": "Int8", "uint32": "UInt32", "int64": "Int64", "float": "float32",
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
    "spacr.embedder:_write_embedding_well": ("*",),
    "spacr.embedder:_publish_embedding": ("*",),
    "spacr.embedder_bench:_write_s": ("*",),
    "spacr.embedding_profiles:_embed_shard_wells": ("embedding",),
    "spacr.measure:_add_original_filename_columns_store": ("register",),
    "spacr.measure:_write_measure_store": ("*",),
    "spacr.measurement_store:ensure_store": ("register",),
    "spacr.measurement_store:rewrite_table": ("*",),
    "spacr.measurement_store:spool_field": ("*",),
    "spacr.measurement_store:spooled_fields": ("register",),
    "spacr.measurement_store:compact": ("register",),
    "spacr.measurement_store:_write_rows": ("register",),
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


#: The intensity statistics, stored as float32 at least (item 1201): the
#: column name patterns (:mod:`fnmatch`, lower case) of the per-object
#: statistics measured in image intensity units. Their values have no fixed
#: upper bound (a flat-field correction divides by maps below one, so a
#: corrected 16-bit value can exceed 65,535), so the half-precision float
#: the recorded dtype map chose on one plate turned the brightest
#: (mitotic) nuclei of the next plates into +inf. A store already holding
#: one of them as float16 stays readable; a new part that does not fit
#: float16 widens it (:func:`spacr.store._reconcile`), and
#: ``spacr store repair-inf`` measures the lost values again.
INTENSITY_STATISTICS: Tuple[str, ...] = (
    "*_mean_intensity", "*_median_intensity", "*_max_intensity",
    "*_min_intensity", "*_mode_intensity", "*_std_intensity",
    "*_iqr_intensity", "*_range_intensity", "*_integrated_intensity",
    "*_percentile_*", "*_outside_mean", "*_inside_mean", "*_periphery_mean",
    "*_mean_edge", "*_max_edge", "*_min_edge", "*_std_edge",
    "*_integrated_edge", "*_rad_dist_*", "*_foci_contrast")


#: The inputs of the mitotic call, stored as float32 at least (item 1207):
#: the nuclear area and the nuclear terms of
#: :data:`spacr.gene_measurement_compare.MITOTIC_TERMS` (the DNA mean and
#: the cytoplasm halo are intensity statistics already). The call scores
#: them as float32 (:func:`spacr.ops_engine._ph_mitotic`), so the stored
#: table and the frozen scale give the stored call again bit for bit; the
#: recorded dtype map held ``nucleus_area`` and the DNA texture and CV
#: terms in float16, which does not.
MITOTIC_INPUTS: Tuple[str, ...] = (
    "nucleus_area", "nucleus_solidity", "nucleus_*_cv_intensity",
    "nucleus_*_homogeneity_distance_*")

#: The declared exceptions to the recorded dtype map, by the item that made
#: each (the store's equivalent of a settings ``DEFAULT_CHANGES`` row, since
#: the rule is not a setting): ``item -> (float type, column patterns)``.
#: A new part stores a matching float column in that type at least; a part
#: already registered keeps its stored type (item 1195), so an existing
#: store does not change. 1201: the intensity statistics, whose float16
#: overflowed to inf. 1207: the mitotic call's inputs, the measured-loss
#: exception approved 2026-12-10, so the stored flag can be recomputed
#: from the stored table and the frozen scale.
LEAST_FLOAT_RULES: Dict[int, Tuple[str, Tuple[str, ...]]] = {
    1201: ("float32", INTENSITY_STATISTICS),
    1207: ("float32", MITOTIC_INPUTS),
}


def least_float(column: str) -> Optional[str]:
    """The narrowest float type the store may keep ``column`` in, or None when any (item 1201).

    :param column: a store column name.
    :returns: the type of the first :data:`LEAST_FLOAT_RULES` rule whose
        patterns match (``"float32"`` for an intensity statistic or an input
        of the mitotic call), else None.
    """
    name = str(column).lower()
    for kind, patterns in LEAST_FLOAT_RULES.values():
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            return kind
    return None


#: The integer measurements (1.6.0.2): column patterns -> the integer type a
#: part stores them in at least, whatever its values. The measurement step
#: hands such a column over as integers, or as floats when some object of
#: the well has none (a cell without cytoplasm: every cytoplasm feature is
#: NaN), and the type used to follow that: a well, or a whole table once one
#: well held a NaN, was stored as float16 and left out of the key table,
#: so ``cytoplasm_euler_number`` was TINYINT in one run and FLOAT in the
#: next. The writer now stores the column as a nullable integer with NULL
#: for the missing objects; the type moves up the integer ladder only when
#: the values do not fit it. The patterns are those of the integer columns
#: of the recorded dtype map (``kind`` ``int``), widened to every
#: compartment; the Euler number starts signed (a ring is 0, an object
#: with two holes -1), the counts unsigned.
INTEGER_MEASUREMENTS: Dict[str, str] = {
    "*_euler_number": "int8",
    "*_enclosed": "uint8",
    "*_touching_neighbors": "uint8",
    "*_neighbors_within_*": "uint8",
}


def integer_measurement(column: str) -> Optional[str]:
    """The integer type a part stores ``column`` in at least, or None when it is no integer measurement (1.6.0.2).

    :param column: a store column name.
    :returns: the type of the first :data:`INTEGER_MEASUREMENTS` pattern
        that matches, else None.
    """
    name = str(column).lower()
    for pattern, kind in INTEGER_MEASUREMENTS.items():
        if fnmatch.fnmatchcase(name, pattern):
            return kind
    return None


def _entry(table: str) -> Dict[str, str]:
    """The :data:`ADDED_COLUMNS` or :data:`ROOT_COLUMNS` entry of ``table``."""
    if table in ROOT_COLUMNS:
        return ROOT_COLUMNS[table]
    if table in ADDED_COLUMNS:
        return ADDED_COLUMNS[table]
    prefixes = [k for k in ADDED_COLUMNS
                if k.endswith("_") and table.startswith(k) and len(table) > len(k)]
    return ADDED_COLUMNS[max(prefixes, key=len)] if prefixes else {}


def added_columns(table: str, names: Sequence[str] = ()) -> Tuple[str, ...]:
    """The columns ``table`` may gain on a write of some of its parts.

    :param table: a store table name.
    :param names: column names of the new parts; those an
        :data:`ADDED_PATTERNS` pattern of ``table`` matches are added to
        the result (item 1202).
    :returns: the names of its :data:`ADDED_COLUMNS` entry, or that of the
        longest ``<prefix>_`` key it starts with, then the matching
        ``names``; empty when there is none.
    """
    entry = _entry(table)
    matched = [n for n in dict.fromkeys(names)
               if n not in entry and _pattern_type(table, n) is not None]
    return tuple(entry) + tuple(matched)


def _pattern_type(table: str, column: str) -> Optional[str]:
    """The type of the first :data:`ADDED_PATTERNS` pattern of ``table`` that ``column`` matches, or None."""
    for pattern, name in ADDED_PATTERNS.get(table, {}).items():
        if fnmatch.fnmatchcase(str(column), pattern):
            return name
    return None


def declared_type(table: str, column: str) -> Optional[str]:
    """The declared Arrow type name of one added column of a table (items 1192, 1202).

    :param table: as :func:`declared`.
    :param column: a column name.
    :returns: the type :func:`declared` gives the column, else that of the
        :data:`ADDED_PATTERNS` pattern it matches, else None.
    """
    types = _entry(table)
    if column in types:
        return types[column]
    return _pattern_type(table, column)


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
             "int8": pa.int8(),
             "uint32": pa.uint32(), "int64": pa.int64(),
             "float": pa.float32(), "double": pa.float64()}
    if name not in types:
        raise ValueError(f"{name!r} is not a type name of spacr/store_columns.py")
    return types[name]


def root_type(table: str, column: str) -> Optional[str]:
    """The declared Arrow type name of one column of an OPS root table (item 1192b).

    :param table: a :data:`ROOT_COLUMNS` table name.
    :param column: a column name.
    :returns: the type of the column's own entry, else that of the first
        ``fnmatch`` pattern entry (a key holding ``*``) it matches, else None.
    """
    types = ROOT_COLUMNS.get(table, {})
    if column in types:
        return types[column]
    for key, name in types.items():
        if "*" in key and fnmatch.fnmatchcase(column, key):
            return name
    return None


def _root_undeclared(table: str, columns, base: Sequence[str]):
    """The columns of ``columns`` neither in ``base`` nor declared for ``table``."""
    if table in ROOT_OPEN:
        return []
    allowed = set(base)
    return [c for c in columns if c not in allowed and root_type(table, c) is None]


def _root_refuse(table: str, extra) -> None:
    """Raise the undeclared-column error of :func:`conform_root`."""
    if extra:
        raise ValueError(
            f"{table}: column(s) {', '.join(map(str, extra[:5]))} are not "
            f"declared; add them with their type to ROOT_COLUMNS in "
            f"spacr/store_columns.py")


def _written_type(series):
    """The Arrow type pandas would write ``series`` in, from its dtype alone."""
    import pyarrow as pa

    try:
        return pa.Array.from_pandas(series.iloc[:0]).type
    except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError):
        return pa.null()


def _pandas_dtype(name: str):
    """The pandas dtype an all-null column takes to be written in Arrow type ``name``.

    ``string`` is the python-backed ``StringDtype``: the bare ``"string"``
    alias is pyarrow-backed under pandas 3 and writes ``large_string``,
    not the declared ``string``.
    """
    if name == "string":
        import pandas as pd

        return pd.StringDtype("python")
    return _PANDAS[name]


def conform_root(table: str, frame, base: Sequence[str]):
    """An OPS root table's rows with its declared columns in their declared types.

    Item 1192: a root table file is written per well outside the store, so
    nothing reconciles it with the other wells' files. A declared column
    all of whose values are null is given its declared dtype (a column of
    ``None`` would otherwise be written in the Parquet null type); a column
    that holds values keeps the writer's dtype, and so does an all-null (or
    empty) column whose dtype already writes the declared type (an empty
    int64 column of a declared int64), so a frame with no such column is
    returned as it is and writes the same bytes.

    :param table: a :data:`ROOT_COLUMNS` table name.
    :param frame: the pandas rows about to be written.
    :param base: the table's own columns, which need no declaration.
    :returns: ``frame``, or a copy with retyped columns.
    :raises ValueError: when ``frame`` holds a column that is neither in
        ``base`` nor declared for ``table`` in :data:`ROOT_COLUMNS` (a
        table of :data:`ROOT_OPEN` refuses none).
    """
    _root_refuse(table, _root_undeclared(table, frame.columns, base))
    nulls = []
    for column in frame.columns:
        name = root_type(table, column)
        if (name is not None and bool(frame[column].isna().all())
                and _written_type(frame[column]) != arrow_type(name)):
            nulls.append((column, name))
    if not nulls:
        return frame
    out = frame.copy()
    for column, name in nulls:
        out[column] = out[column].astype(object).where(
            out[column].notna(), None).astype(_pandas_dtype(name))
    return out


def conform_root_schema(table: str, schema, base: Sequence[str]):
    """The Arrow schema of a streamed OPS root table write, its null-typed declared columns typed.

    The :func:`conform_root` of a write that streams Arrow tables
    (:func:`spacr.tabular.write_parquet_batches`): a declared column of
    the Parquet null type takes its declared type; every other field is
    kept, so a schema with none is returned as it is (the same object).

    :param table: a :data:`ROOT_COLUMNS` table name.
    :param schema: the ``pyarrow.Schema`` about to be written.
    :param base: the table's own columns, which need no declaration.
    :returns: ``schema``, or a new schema with those fields retyped; the
        caller casts each table it writes to it.
    :raises ValueError: for an undeclared column, as :func:`conform_root`.
    """
    import pyarrow as pa

    names = [n for n in schema.names if not n.startswith("__index_level_")]
    _root_refuse(table, _root_undeclared(table, names, base))
    fields = []
    changed = False
    for field in schema:
        name = root_type(table, field.name)
        if name is not None and pa.types.is_null(field.type):
            field = field.with_type(arrow_type(name))
            changed = True
        fields.append(field)
    if not changed:
        return schema
    return pa.schema(fields, metadata=schema.metadata)
