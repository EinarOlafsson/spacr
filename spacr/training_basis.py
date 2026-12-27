"""One vocabulary for "what defines a training class", shared by Classify (CV)
and Classify (ML).

The two modules did the same job in different words. Of 78 CV settings and 37
ML ones, six shared a name — and two of those six disagreed on their default
(``annotation_column`` was ``'test'`` in one and ``None`` in the other;
``n_jobs`` was 28 and -1). Three more pairs were the same setting under
different names. A settings CSV was therefore not portable between them, and
neither was a user's understanding.

**The training basis.** Classify (CV) already had all three:
``dataset_mode`` is ``'metadata'``, ``'annotation'`` or ``'measurement'``, and
:mod:`spacr.io` builds the dataset from ``class_metadata``/``metadata_rules``,
``annotation_columns``/``annotation_values``
accordingly. Classify (ML) had two, and chose between them **implicitly**:
``ml.py`` asked whether ``annotation_column`` was ``None``. Nothing said so in
the settings panel, so a user who filled in an annotation column silently
stopped training on their plate controls.

No new concept is introduced: ``dataset_mode`` becomes the shared
name, ML gains the basis it lacked, and the choice becomes something the user
makes rather than something they trigger.

**Backward compatibility.** A settings CSV written
before this exists in every user's project folder, and, as INVARIANTS §6
records, a key *absent* from the dict means the pipeline falls back to its own
default, which can differ from the GUI's, and nothing says so. Every rename
here is therefore an alias, not a replacement — :func:`normalize_settings`
translates the old name and the old *implicit* basis into the new explicit
one, and a run from an old CSV does exactly what it did before.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

#: The two ways a training class can be defined, in the order the settings
#: panel offers them.
#:
#: ``measurement`` WAS A THIRD. It defined classes by threshold rules on
#: measured features, which the Classes editor now covers directly: a class
#: is a column and a value, and a threshold is a rule about a column. Keeping
#: both was keeping two vocabularies for one idea, and the rules one had no
#: editor -- it was hand-written JSON in a settings CSV.
TRAINING_BASES: Tuple[str, ...] = ("metadata", "annotation")

#: A basis that no longer exists -> what a settings CSV naming it now means.
#: MIGRATED, NOT REFUSED. Removing an option must not turn every settings
#: file that used it into a file that raises on load; `measurement` wrote a
#: label column and then read it back as an annotation, so `annotation` is
#: not an approximation of what it did, it is the second half of it.
RETIRED_BASES: Dict[str, str] = {"measurement": "annotation"}

#: Retired name -> shared name. The old key keeps working; it is translated
#: once, here, so no consumer has to know both.
#:
#: ``model_type_ml`` is the clearest case: it named the same thing as
#: ``model_type`` and differed only in which module you were standing in.
SETTING_ALIASES: Dict[str, str] = {
    "model_type_ml": "model_type",
    "test_size": "test_split",
    "cross_validation": "cross_validation_enabled",
    "png_type": "path_string",
    "size": "image_size",
}

#: Which settings each basis actually uses. The GUI greys out the rest, and
#: this is the single source for that -- a list that lived in the GUI would
#: drift from what the pipeline reads, and the symptom would be a control the
#: user can edit that changes nothing.
BASIS_SETTINGS: Dict[str, Tuple[str, ...]] = {
    "metadata": (
        "class_metadata", "metadata_rules",
        "location_column", "positive_control_id", "negative_control_id",
    ),
    "annotation": (
        "annotation_column", "annotation_columns", "annotation_values",
    ),
}


class TrainingBasisError(ValueError):
    """Raised for an unknown training basis, or one that cannot run as configured."""


def resolve_basis(settings: Mapping[str, Any]) -> str:
    """Return the training basis a settings dict asks for.

    Precedence, and the reason:

    1. ``dataset_mode``, when set. It is the explicit answer.
    2. Otherwise, the ML module's historical *implicit* rule: an
       ``annotation_column`` that is set meant "train on annotations". This
       is what makes an old settings CSV behave exactly as it used to.
    3. Otherwise ``'metadata'``, which is what both modules defaulted to.

    :param settings: the run settings.
    :returns: one of :data:`TRAINING_BASES`.
    :raises TrainingBasisError: an unrecognised ``dataset_mode``. Silently
        falling back would train on the wrong labels and report success.
    """
    declared = settings.get("dataset_mode")
    if declared:
        basis = str(declared).strip().lower()
        if basis in RETIRED_BASES:
            return RETIRED_BASES[basis]
        if basis not in TRAINING_BASES:
            raise TrainingBasisError(
                f"dataset_mode={declared!r} is not one of {list(TRAINING_BASES)}. "
                f"A run cannot guess which labels were meant.")
        return basis
    if settings.get("annotation_column"):
        return "annotation"
    return "metadata"


def normalize_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``settings`` in the shared vocabulary. Never modifies the input.

    Applies :data:`SETTING_ALIASES` and pins ``dataset_mode`` to whatever
    :func:`resolve_basis` worked out, so every consumer downstream reads one
    name and one explicit basis.

    The **new** name wins when both are present. Someone who has set the
    current key has said what they mean; a stale alias left in the same CSV
    must not override it.

    :param settings: the run settings.
    :returns: a new dict.
    """
    out = dict(settings)
    for old, new in SETTING_ALIASES.items():
        if old in out:
            value = out.pop(old)
            out.setdefault(new, value)
    out["dataset_mode"] = resolve_basis(out)
    return out


def settings_for_basis(basis: str) -> Tuple[str, ...]:
    """The settings that apply to ``basis``.

    :param basis: one of :data:`TRAINING_BASES`.
    :returns: the setting keys that basis reads.
    :raises TrainingBasisError: unknown basis.
    """
    key = str(basis).strip().lower()
    if key not in BASIS_SETTINGS:
        raise TrainingBasisError(
            f"{basis!r} is not one of {list(TRAINING_BASES)}")
    return BASIS_SETTINGS[key]


def inapplicable_settings(basis: str) -> Tuple[str, ...]:
    """Settings belonging to the other bases, which the GUI greys out.

    Greyed, not removed. INVARIANTS §6: a key absent from the dict makes the
    pipeline fall back to its own default, which can differ from the value
    the module needs. A greyed control keeps its value and stops being
    editable; a deleted one changes the run.

    :param basis: the chosen basis.
    :returns: setting keys that do not apply to it.
    """
    mine = set(settings_for_basis(basis))
    other: list = []
    for name, keys in BASIS_SETTINGS.items():
        if name == basis:
            continue
        other.extend(k for k in keys if k not in mine)
    return tuple(dict.fromkeys(other))


def describe_basis(basis: str) -> str:
    """One line for the settings panel, naming what the user must fill in.

    :param basis: normalized training-basis name to describe.
    """
    return {
        "metadata": ("Classes come from plate metadata — the wells named by "
                     "positive/negative control, or by class_metadata."),
        "annotation": ("Classes come from an annotation column of png_list, "
                       "as written by the Annotate module."),
        "measurement": ("Classes come from thresholds on measured features. "
                        "Use more than one measurement: a single threshold "
                        "is a gate, not a class definition."),
    }[str(basis).strip().lower()]


def _png_list_columns(database: str):
    """The columns of ``png_list`` in one SQLite database, or None.

    None when the file is missing, is not SQLite, or has no ``png_list``.
    Read on a read-only connection with a short busy wait.
    """
    import os
    import sqlite3

    from .database_concurrency import connect
    from .measurement_store import exists as _measurements_exist

    if not _measurements_exist(str(database)):
        return None
    try:
        connection = connect(database, readonly=True, timeout=5.0)
    except (sqlite3.Error, ValueError):
        return None
    try:
        columns = [row[1] for row in connection.execute(
            'PRAGMA table_info("png_list")').fetchall()]
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    return columns or None


def labeled_crop_rows(database: str, object_type: str = "cell"):
    """The OME-Zarr crop-index rows of one class, with the annotation edits applied.

    Annotate writes its labels onto ``ssCell_Crops`` through the store's edit
    log; the ``ssCell_Crops_labeled`` view carries them as columns. A store
    without that view gives the plain ``ssCell_Crops`` rows.

    :param database: the run's ``measurements.db`` path (the store folder's
        legacy name) or the store folder.
    :param object_type: the crop class whose rows are returned.
    :returns: a DataFrame, or None when the project has no ``ssCell_Crops``.
    """
    from . import store
    from .measurement_store import store_folder

    folder = store_folder(str(database))
    if folder is None:
        return None
    with store.open(folder) as opened:
        if "ssCell_Crops" not in set(opened.tables()):
            return None
        try:
            frame = opened.query(table="ssCell_Crops_labeled")
        except store._StoreAbsent:
            frame = opened.query(table="ssCell_Crops")
    return frame.loc[frame["object_type"].astype(str) == str(object_type)].copy()


def _crops_with_identity(database: str, object_type: str = "cell"):
    """:func:`labeled_crop_rows` with the well keys, and the genotype of an OPS cell.

    The crop index names a crop by ``plate``, ``well`` and ``field``; the
    class rules name wells by ``plateID``, ``rowID``, ``columnID`` and
    ``fieldID``, which are added where the index lacks them. In an OPS
    project every crop also gets the ``gene`` and ``sgRNA`` of its cell, joined
    on the text key ``prcfo``, so a gene or a guide can be a class. The cells
    without a genotype and the cells without a crop are counted.

    :param database: as for :func:`labeled_crop_rows`.
    :param object_type: the crop class whose rows are returned.
    :returns: a DataFrame, or None when the project has no ``ssCell_Crops``.
    """
    from . import schema, store
    from .measurement_store import (_is_ops_project, _report_genotypes,
                                    store_folder)

    frame = labeled_crop_rows(database, object_type)
    if frame is None:
        return None
    if {"plate", "well", "field"} <= set(frame.columns):
        wells = {}
        for well in frame["well"].astype(str).unique():
            try:
                wells[well] = schema.parse_well(well, strict=True)
            except ValueError:
                wells[well] = (None, None)
        named = frame["well"].astype(str).map(wells)
        added = {"plateID": frame["plate"].astype(str), "rowID": named.str[0],
                 "columnID": named.str[1],
                 "fieldID": [None if value != value or value is None
                             else schema.field_id(int(value)) for value in frame["field"]]}
        for name, values in added.items():
            if name not in frame.columns:
                frame[name] = values
    if not _is_ops_project(database) or "prcfo" not in frame.columns:
        return frame
    with store.open(store_folder(str(database)), verify="none") as opened:
        cells = opened.sql('SELECT prcfo, gene, "sgRNA" FROM cell')
    without = len(cells) - int(cells["prcfo"].isin(set(frame["prcfo"])).sum())
    if without:
        print(f"OPS project: {without} of {len(cells)} cells have no crop and "
              f"take no part in an analysis of the images.")
    index = frame.index
    frame = frame.drop(columns=[c for c in ("gene", "sgRNA") if c in frame.columns]
                       ).merge(cells, on="prcfo", how="left", validate="many_to_one")
    frame.index = index
    _report_genotypes(frame, "crops")
    return frame


def crop_annotations(database: str, column: str, object_type: str = "cell"):
    """The annotation labels of one project's OME-Zarr crop index, keyed by ``prcfo``.

    A project measured with OME-Zarr crops has no ``png_list``; its labels
    come from :func:`labeled_crop_rows`. Each crop row of ``object_type``
    becomes one ``prcfo`` (:func:`spacr.schema.compose_prcfo`), the key the
    measurement tables are merged on.

    :param database: the run's ``measurements.db`` path (the store folder's
        legacy name).
    :param column: the annotation column.
    :param object_type: the crop class whose rows are returned.
    :returns: a DataFrame with ``prcfo`` and ``column``, or None when the
        project has no ``ssCell_Crops`` or the view lacks ``column``.
    """
    from .predictions import _prcfo_from_crop_index

    frame = labeled_crop_rows(database, object_type)
    if frame is None or column not in frame.columns:
        return None
    import pandas as pd

    return pd.DataFrame({"prcfo": _prcfo_from_crop_index(frame).to_numpy(),
                         column: frame[column].to_numpy()})


def _annotation_column_absent(databases, column: str):
    """Why ``column`` cannot be trained on, when no ``png_list`` has it.

    Issue #186: Graph Builder kept its annotation columns on the table they
    were made on, and the error a Classify run then raised named neither
    ``png_list`` nor the missing save. This names both, and lists the
    ``png_list`` columns that do exist.

    :param databases: the run's measurement databases; ones without a
        readable ``png_list`` are passed over.
    :param column: the annotation column the run trains on.
    :returns: the message, or None when a ``png_list`` has ``column`` or
        none could be read.
    """
    if not column:
        return None
    listed = {}
    for database in databases:
        columns = _png_list_columns(database)
        if columns is None:
            continue
        if column in columns:
            return None
        listed[str(database)] = columns
    if not listed:
        return None
    names = sorted({name for columns in listed.values() for name in columns})
    return (f"annotation_column={column!r} is not a column of png_list in "
            f"{', '.join(listed)}. png_list has: {', '.join(names)}. Classify "
            f"reads annotation labels only from png_list. Annotations made in "
            f"Graph Builder must be saved to png_list first: press Save "
            f"annotations in Graph Builder, or choose one of the columns above.")
