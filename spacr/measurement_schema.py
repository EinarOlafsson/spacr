"""Shared measurement-table provenance schema.

This module is intentionally dependency-free so measurement writers, database
mergers, and feature documentation can import the same contract without
creating circular imports or pulling analysis dependencies into workers.
"""

from __future__ import annotations

from fnmatch import fnmatchcase

__all__ = ["MEASUREMENT_STAMP_COLUMNS", "MixedFeatureDefinitionsError"]

#: The column that names which feature definitions a measured row was computed
#: with: an integer key of :data:`FEATURE_DEFINITION_CHANGES`, or
#: :data:`FIRST_FEATURE_DEFINITIONS`. A row without the column, or with NULL,
#: was measured before the column existed, with the first definitions.
FEATURE_DEFINITIONS_COLUMN = "feature_definitions"

#: The definitions of every spaCR release before the column existed.
FIRST_FEATURE_DEFINITIONS = 1

#: Per definitions number, the patterns (:mod:`fnmatch`, lower case) of the
#: columns whose VALUES it changed under an unchanged name (item 1252).
#: 2: entropy and mode from 8 grey levels instead of the unique pixel values;
#: cytoskeleton skeletons of the pixels above, not below, the local mean;
#: homogeneity of object pixels only, in four directions.
FEATURE_DEFINITION_CHANGES: dict[int, tuple[str, ...]] = {
    2: ("*_entropy_intensity", "*_mode_intensity", "*_skeleton_length",
        "*_skeleton_branch_points", "*_homogeneity_distance_*"),
}

#: Per definitions number, ``{pattern: column that holds the quantity}`` of the
#: columns it stopped writing (item 1252). 2: the outside ring of the
#: cytoplasm counted the cell's own nucleus as background; without it the ring
#: has the pixels of the cell's ring. Older tables keep the columns, whose
#: values are those of definitions 1.
FEATURE_DEFINITION_REMOVED: dict[int, dict[str, str]] = {
    2: {"cytoplasm_*_outside_*": "cell_*_outside_*",
        "cytoplasm_enclosed": "cell_enclosed"},
}

#: The column that names the values the foci family was measured with, as text:
#: ``r5px s1.5px t6``, or ``r1.0625um s0.31875um t6 (r5px s1.5px)`` for sizes
#: in micrometres, the pixels used in brackets; r the top-hat radius, s the
#: sigma, t the threshold. Written on every row that has foci columns.
FOCI_PARAMETERS_COLUMN = "foci_parameters"

#: The definitions a run measures with unless its settings ask for older ones.
CURRENT_FEATURE_DEFINITIONS = max(FEATURE_DEFINITION_CHANGES)


class MixedFeatureDefinitionsError(ValueError):
    """Rows measured with two feature definitions would be put in one table.

    The columns named by :data:`FEATURE_DEFINITION_CHANGES` hold different
    quantities under one name in the two sets of rows.
    """


def _resolve_feature_definitions(value=None, *, setting="feature_definitions"):
    """The feature definitions a setting asks for, as an integer.

    :param value: the setting; None or empty is
        :data:`CURRENT_FEATURE_DEFINITIONS`.
    :param setting: the setting's name, for the error message.
    :returns: :data:`FIRST_FEATURE_DEFINITIONS` to
        :data:`CURRENT_FEATURE_DEFINITIONS`.
    :raises ValueError: for any other value.
    """
    if value is None or value == "":
        return CURRENT_FEATURE_DEFINITIONS
    try:
        number = int(value)
        valid = number == float(value)
    except (TypeError, ValueError):
        number, valid = 0, False
    if not valid or isinstance(value, bool) or not (
            FIRST_FEATURE_DEFINITIONS <= number <= CURRENT_FEATURE_DEFINITIONS):
        raise ValueError(
            f"{setting} must be an integer from {FIRST_FEATURE_DEFINITIONS} "
            f"to {CURRENT_FEATURE_DEFINITIONS}; got {value!r}")
    return number


def _feature_definitions_held(values):
    """The distinct feature definitions of stored ``feature_definitions`` values.

    :param values: the column's values; None or NaN counts as
        :data:`FIRST_FEATURE_DEFINITIONS`.
    :returns: a set of integers.
    """
    return {FIRST_FEATURE_DEFINITIONS if value is None or value != value
            else int(value) for value in values}


def _frame_feature_definitions(frame):
    """The distinct feature definitions of a pandas table's rows.

    :param frame: a measurement table.
    :returns: a set of integers; empty for a table without rows, and
        :data:`FIRST_FEATURE_DEFINITIONS` alone without the column.
    """
    if not len(frame):
        return set()
    if FEATURE_DEFINITIONS_COLUMN not in frame.columns:
        return {FIRST_FEATURE_DEFINITIONS}
    held = frame[FEATURE_DEFINITIONS_COLUMN]
    found = {int(value) for value in held.dropna().unique()}
    if held.isna().any():
        found.add(FIRST_FEATURE_DEFINITIONS)
    return found


def _changed_patterns(definitions):
    """The column patterns whose meaning differs between feature definitions.

    :param definitions: definitions numbers, at least one.
    :returns: the patterns, in the order of :data:`FEATURE_DEFINITION_CHANGES`.
    """
    low, high = min(definitions), max(definitions)
    return [pattern for number, names in FEATURE_DEFINITION_CHANGES.items()
            if low < number <= high for pattern in names]


def _first_names(names):
    """The first eight names as text, with the number of the others."""
    shown = ", ".join(str(name) for name in names[:8])
    return shown + (f" and {len(names) - 8} more" if len(names) > 8 else "")


def _changed_between_definitions(columns, definitions):
    """The columns whose values differ between the given feature definitions.

    :param columns: column names.
    :param definitions: definitions numbers.
    :returns: the names, in order; empty for fewer than two definitions.
    """
    held = set(definitions)
    if len(held) < 2:
        return []
    patterns = _changed_patterns(held)
    return [column for column in columns
            if any(fnmatchcase(str(column).lower(), pattern)
                   for pattern in patterns)]


def _require_one_feature_definition(sources, columns=None):
    """Refuse to put rows measured with different feature definitions together.

    :param sources: ``{source name: definitions numbers}``; a source without
        rows gives an empty set.
    :param columns: the columns the rows share, when known: without one that
        :data:`FEATURE_DEFINITION_CHANGES` names, the rows are comparable and
        nothing is refused.
    :returns: the one definitions number, or None without rows. The largest
        when several are held and no shared column differs.
    :raises MixedFeatureDefinitionsError: naming the sources and the columns.
    """
    held = {str(name): sorted(set(numbers)) for name, numbers in sources.items()
            if numbers}
    found = {number for numbers in held.values() for number in numbers}
    if len(found) < 2:
        return next(iter(found), None)
    if columns is None:
        differ = sorted(set(_changed_patterns(found)))
    else:
        differ = _changed_between_definitions(columns, found)
        if not differ:
            return max(found)
    raise MixedFeatureDefinitionsError(
        "These rows were measured with different feature definitions: "
        + "; ".join(f"{name}: {', '.join(map(str, numbers))}"
                    for name, numbers in held.items())
        + f". {_first_names(differ)} hold different quantities under one name. Measure them "
          "all with one value of feature_definitions "
          "(ops_ph_feature_definitions in OPS).")


#: Provenance written on every object-measurement row. The order is stable
#: because database writes, merges, and exported feature dictionaries expose
#: it as part of spaCR's public data contract.
MEASUREMENT_STAMP_COLUMNS: tuple[str, ...] = (
    "measurement_ndim",
    "measurement_units",
    "n_z",
    "voxel_size_z_um",
    "voxel_size_xy_um",
    FEATURE_DEFINITIONS_COLUMN,
)


def _model_definitions_warning(name, model_definitions, held, features):
    """What to say when a saved model is applied to other feature definitions than it was trained on.

    :param name: the model, for the message.
    :param model_definitions: the definitions stored with it; None, a model
        saved before they were stored, is :data:`FIRST_FEATURE_DEFINITIONS`.
    :param held: the definitions numbers of the rows it is applied to.
    :param features: the model's input columns.
    :returns: one sentence naming the inputs that differ, or None when none
        does.
    """
    trained = int(model_definitions or FIRST_FEATURE_DEFINITIONS)
    differ = _changed_between_definitions(features, {trained, *held})
    if not differ:
        return None
    return (f"{name} was trained on rows of feature_definitions {trained} and "
            f"is applied to rows of {', '.join(map(str, sorted(held)))}; its "
            f"inputs {_first_names(differ)} hold different quantities in the two. Train it "
            f"again, or measure with feature_definitions {trained}.")


def _require_one_foci_setting(sources):
    """Refuse to put foci measured with different settings together.

    Sizes in micrometres are compared as given: images of two pixel sizes
    measured with the same lengths may be put together.

    :param sources: ``{source name: foci_parameters values}``; None and NaN,
        rows without foci columns, are left out.
    :raises MixedFeatureDefinitionsError: naming the sources and their values.
    """
    held = {str(name): sorted({str(v).split(" (")[0] for v in values
                               if v is not None and v == v})
            for name, values in sources.items()}
    if len({value for values in held.values() for value in values}) < 2:
        return
    raise MixedFeatureDefinitionsError(
        "The foci columns of these rows were measured with different "
        "settings (r: top-hat radius, s: sigma, t: foci_threshold): " + "; ".join(
            f"{name}: {', '.join(values)}" for name, values in held.items() if values)
        + ". Measure them all with one set of values.")
