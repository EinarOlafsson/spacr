"""Load several measurement databases as one frame, without pooling them.

A screen acquired as several plates can then be shown in one embedding, one
gate and one figure.

Merging databases can go wrong silently in three ways, and every caller must
handle them the same way:

* two plates named ``plate1`` in two files are two plates, and
  ``plate1_r1_c1_f1_o1`` is one key. Pool them and every per-well number
  afterwards is computed over two experiments at once, with nothing on screen
  to say so.
* databases written by different spaCR versions have different columns, and
  intersecting the columns silently drops measurements.
* a row that has forgotten which file it came from cannot be used to test
  whether clusters reflect biology or batch.

This module is the one implementation of all three.

Design: describe the merge before performing it, refuse ambiguity rather than
resolving it silently, and never lose provenance.

Plate ids shared between screens
--------------------------------------------
There is also a case where the first bullet above is *backwards*. Two
screens that share a guide library both have ``plate1..plate4``, and there
they are not two plates claiming one identity -- they are two *different*
plates whose identity was only ever partly written down. The missing part is
the screen.

The check is therefore **"does this plate id appear twice inside one
screen?"**. A plate id shared between screens is normal and is reported in
:attr:`MergePlan.shared_plates_across_screens`; a duplicate inside one screen
is an error.

``on_collision='qualify'`` still exists for callers who want it, but is not
recommended for two screens: rewriting ``plate1`` to ``kd-plate1`` makes the
keys unique, which is all it was built to do, and leaves the screen
un-analysable -- you cannot block on it, test for a screen effect, or colour by
it without parsing a string back apart.
"""
from __future__ import annotations

import datetime as _datetime
import json
import os
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple)

import pandas as pd

from . import schema, tabular
from .logging_util import _spacr_home

__all__ = [
    "SOURCE_COLUMN",
    "SCREEN_COLUMN",
    "MergeCancelled",
    "MergePlan",
    "MergeDecision",
    "SourceSummary",
    "decision_for",
    "decision_log_path",
    "describe_merge",
    "read_merged",
    "record_decision",
    "source_labels",
    "column_kinds",
    "canonical_plate_id",
    "normalise_plate_ids",
    "PLATE_BEARING_COLUMNS",
    "MergeRefused",
]

#: The column every merged frame carries, naming the database a row came from.
#:
#: Not optional, and not a display detail: a merged UMAP whose clusters turn
#: out to be the three plates is the single most important thing this feature
#: can show, and it cannot show it if provenance was dropped at load time.
SOURCE_COLUMN = "source_database"

#: The experiment a row belongs to. ``source_database`` is the *file*;
#: this is the *screen*, and they answer different questions -- one screen is
#: routinely several files, and one file could carry two screens.
#:
#: Defined by :mod:`spacr.schema` and re-exported here so a caller reading a
#: merged frame does not have to know which module owns the name.
SCREEN_COLUMN = schema.SCREEN_KEY

#: Columns a ``columns='common'`` merge never drops, because they are the
#: frame's identity rather than measurements to be intersected. Dropping
#: ``screenID`` because only one source stored it would delete the dimension
#: the merge exists to create.
_ALWAYS_KEPT: Tuple[str, ...] = (SCREEN_COLUMN, SOURCE_COLUMN)


class MergeRefused(RuntimeError):
    """Raised when a merge would silently change what the numbers mean."""


class MergeCancelled(RuntimeError):
    """The user stopped the merge before it finished.

    Not a :class:`MergeRefused`: a refusal is a finding about the data, which
    the caller shows; a cancellation means the user stopped the merge, and
    there is nothing to report about the databases.

    Nothing is half-written when this is raised: every merge in this module
    builds a frame in memory and returns it at the end, so abandoning one
    leaves the previous result exactly where it was.
    """


@dataclass(frozen=True)
class SourceSummary:
    """What one database contributes to a merge.

    :param path: filesystem path of the source database, preserved in the
        form supplied to :func:`describe_merge`.
    :param label: short provenance label assigned uniquely across the
        requested source set.
    :param table: database table inspected for the merge.
    :param rows: number of rows in the inspected source table before any
        per-source preview limit.
    :param columns: stored source-table column names in database order.
    :param plates: sorted canonical plate identifiers contributed by the
        source.
    :param screen: caller-supplied screen override, or ``None`` when a stored
        ``screenID`` or :data:`spacr.schema.DEFAULT_SCREEN` determines it.
    :param screen_plates: sorted distinct canonical ``(screenID, plateID)``
        identities contributed after applying the screen override or stored
        screen values.
    :param stored_plates: sorted distinct plate identifiers exactly as stored,
        retained so non-canonical spellings can be reported.
    """

    path: str
    label: str
    table: str
    rows: int
    columns: Tuple[str, ...]
    plates: Tuple[str, ...]
    #: The screen label the caller assigned to this database, or ``None`` when
    #: they did not -- in which case the screen comes from a stored
    #: ``screenID`` column, or defaults.
    screen: Optional[str] = None
    #: Distinct ``(screenID, plateID)`` pairs this source will contribute
    #: **after** its screen is applied. This, not ``plates``, is what a
    #: collision is computed on.
    screen_plates: Tuple[Tuple[str, str], ...] = ()
    #: The plate ids EXACTLY AS STORED, before
    #: :func:`spacr.schema.canonical_plate_id` collapses a doubled ``pp``.
    #:
    #: ``plates`` is normalised, deliberately: a plan that said ``pplate1``
    #: while the merged frame says ``plate1`` would make the collision check
    #: compare two vocabularies. But that left NOTHING carrying the stored
    #: spelling, so a caller wanting to tell the user "your database is
    #: stamped ``pplate1``" had no source of truth to compare against and its
    #: report was silent on every database. Both are carried now: ``plates``
    #: is what the merge will key on, ``stored_plates`` is what is on disk,
    #: and the difference between them is the thing worth saying.
    stored_plates: Tuple[str, ...] = ()

    @property
    def odd_plates(self) -> Tuple[str, ...]:
        """Stored plate ids whose spelling is not the canonical one.

        Empty in the normal case, which is why a caller can print a line per
        entry and stay silent when there is nothing to say.
        """
        return tuple(plate for plate in self.stored_plates
                     if canonical_plate_id(plate) != str(plate))

    @property
    def name(self) -> str:
        """Short name for a legend or a chip."""
        return self.label

    @property
    def screens(self) -> Tuple[str, ...]:
        """Distinct screens this source contributes, in sorted order."""
        return tuple(sorted({pair[0] for pair in self.screen_plates}))


@dataclass(frozen=True)
class MergePlan:
    """What a merge would do, computed before anything is concatenated.

    It tells the user, before the merge, which columns the merge would drop.

    :param sources: per-database summaries in requested merge order.
    :param common_columns: canonical columns present in every source.
    :param partial_columns: non-common columns mapped to the source labels
        that contain them.
    :param colliding_plates: plate identifiers duplicated within one screen,
        mapped to contributing source labels.
    :param colliding_identities: duplicate ``(screen, plate)`` identities
        mapped to contributing source labels.
    :param shared_plates_across_screens: plate identifiers reused by distinct
        screens; reported for review but deliberately not treated as
        collisions.
    """

    sources: Tuple[SourceSummary, ...]
    common_columns: Tuple[str, ...]
    #: Present in some sources and not others: ``{column: (labels that have it)}``
    partial_columns: Mapping[str, Tuple[str, ...]]
    #: A plate id duplicated **within one screen**: ``{plate: (labels,)}``.
    #: This is the real error, and the only thing ``has_collisions`` reports.
    colliding_plates: Mapping[str, Tuple[str, ...]]
    #: The same, keyed on the full identity: ``{(screen, plate): (labels,)}``.
    #: Needed to say *which* screen is duplicated when there are several.
    colliding_identities: Mapping[Tuple[str, str], Tuple[str, ...]] = field(
        default_factory=dict)
    #: A plate id that appears in more than one screen: ``{plate: (screens,)}``.
    #:
    #: **This is not a collision.** Two screens sharing a guide library both
    #: have ``plate1``, and once ``screenID`` is in the frame those are two
    #: distinct identities. It is reported anyway, because a user who did
    #: *not* mean to run two screens still needs to see that they did.
    shared_plates_across_screens: Mapping[str, Tuple[str, ...]] = field(
        default_factory=dict)

    @property
    def total_rows(self) -> int:
        """Return the sum of pre-merge row counts across all sources."""
        return sum(source.rows for source in self.sources)

    @property
    def has_collisions(self) -> bool:
        """Return whether a plate identity collides within one screen."""
        return bool(self.colliding_plates)

    @property
    def screens(self) -> Tuple[str, ...]:
        """Every screen this merge would produce, in sorted order."""
        found = set()
        for source in self.sources:
            found.update(source.screens)
        return tuple(sorted(found))

    @property
    def screens_were_named(self) -> bool:
        """Whether the caller is working in screens at all.

        True as soon as one database was given a screen label. It is not
        ``len(screens) > 1``: labelling two databases as the same screen is a
        deliberate statement (they are two halves of one experiment), and a
        refusal about them still has to say which screen, or the user cannot
        tell it apart from the two-screen case that is allowed.
        """
        return any(source.screen is not None for source in self.sources)

    @property
    def dropped_columns(self) -> Tuple[str, ...]:
        """Return measurements discarded by a ``columns='common'`` merge.

        Identity columns in :data:`_ALWAYS_KEPT` are excluded because the
        merge retains them even when only some sources contain them.
        """
        return tuple(sorted(
            name for name in self.partial_columns if name not in _ALWAYS_KEPT))

    def describe(self) -> str:
        """A human-readable summary, for a dialog or a log line."""
        lines = [
            f"{len(self.sources)} databases, {self.total_rows:,} rows",
            f"  {len(self.common_columns)} columns in all of them",
        ]
        if self.partial_columns:
            lines.append(
                f"  {len(self.partial_columns)} columns in only some: "
                + ", ".join(sorted(self.partial_columns)[:6])
                + (" ..." if len(self.partial_columns) > 6 else ""))
        screens = self.screens
        if len(screens) > 1:
            lines.append(f"  {len(screens)} screens: " + ", ".join(screens))
        if self.shared_plates_across_screens:
            lines.append(
                f"  {len(self.shared_plates_across_screens)} plate id(s) "
                "appear in more than one SCREEN, which is not a clash: "
                + ", ".join(sorted(self.shared_plates_across_screens)))
        if self.colliding_plates:
            lines.append(
                f"  {len(self.colliding_plates)} plate id(s) appear in more "
                "than one database within one screen: "
                + ", ".join(sorted(self.colliding_plates)))
        return "\n".join(lines)


def _label_for(path: str, used: Sequence[str]) -> str:
    """A short, unique name for a database.

    The file's own stem, because that is what the user called it and what
    they will look for in a legend. Disambiguated with the parent directory
    when two files share a stem, which is common -- every plate's database is
    often ``measurements.db`` under a differently-named folder.
    """
    stem = os.path.splitext(os.path.basename(str(path)))[0]
    if stem not in used:
        return stem
    parent = os.path.basename(os.path.dirname(str(path))) or "?"
    candidate = f"{parent}/{stem}"
    if candidate not in used:
        return candidate
    index = 2
    while f"{candidate} ({index})" in used:
        index += 1
    return f"{candidate} ({index})"


#: Folder names that say nothing about WHICH database is which.
#:
#: spaCR's own layout is ``<plate>/measurements/measurements.db``, so both the
#: file stem AND its immediate parent are the same string for every plate in a
#: screen. Disambiguating on the immediate parent therefore produced
#: ``measurements``, ``measurements/measurements`` and
#: ``measurements/measurements (2)`` for three plates -- three labels that are
#: distinct and tell the user nothing, in the column the merged embedding is
#: COLOURED BY.
_GENERIC_FOLDERS = frozenset({
    "measurements", "measurement", "db", "database", "databases",
    "data", "results", "result", "analysis", "output", "outputs",
})


def _meaningful_parent(path: str) -> str:
    """The nearest ancestor directory whose name says which source this is.

    Climbs past :data:`_GENERIC_FOLDERS`, which is what makes the plate folder
    -- ``plate1`` in ``plate1/measurements/measurements.db`` -- the name of the
    source, exactly as :func:`spacr.core._umap_source_label` already names it.
    """
    parent = os.path.dirname(str(path))
    while parent:
        name = os.path.basename(parent)
        if not name:
            break
        if name.casefold() not in _GENERIC_FOLDERS:
            return name
        nxt = os.path.dirname(parent)
        if nxt == parent:
            break
        parent = nxt
    return ""


#: The plate id in the form the rest of spaCR keys on, and the columns that
#: carry it. Both are :mod:`spacr.schema`'s -- re-exported here, unchanged, so
#: the callers that import them from this module keep working.
#:
#: They used to be DEFINED here, which made three copies of one rule:
#: ``utils.correct_metadata`` repaired frames, this module repaired scalars
#: and database reads, and ``tests/test_multi_database.py`` had to pin the
#: two against each other by test precisely because they were two. One
#: definition cannot disagree with itself.
canonical_plate_id = schema.canonical_plate_id
PLATE_BEARING_COLUMNS = schema.PLATE_BEARING_COLUMNS


def normalise_plate_ids(frame: "pd.DataFrame") -> "pd.DataFrame":
    """Collapse a doubled ``p`` prefix in every column that carries a plate.

    A measurements database stamped ``pplate1`` produces merged rows stamped
    ``pplate1``, while the score and count CSVs have already been normalised to
    ``plate1``. The two then do not meet. Every join inside the merge is
    unaffected, because both sides read the same stored value, so the merge
    succeeds with the right row counts and the failure appears later, in a
    downstream join.

    Composed keys are normalised too. ``prc`` is ``<plate>_<row>_<column>``, so
    a doubled prefix rides in its first component; rewriting ``plateID`` alone
    would leave ``prc`` unjoinable and the two columns disagreeing about the
    same plate.

    Applied on read, so nothing on disk is rewritten and an old database keeps
    working -- the standing rule is to correct the format going forward and
    migrate the content, and a measurements database is the user's data rather
    than ours to edit.

    A thin name over :func:`spacr.schema.normalise_plate_columns`, which is
    the one implementation.

    :param frame: any frame read from a measurements database.
    :returns: the same frame, with the plate-bearing columns normalised in
        place. Columns it does not have are skipped.
    """
    return schema.normalise_plate_columns(frame)


def source_labels(paths: Sequence[str]) -> Tuple[str, ...]:
    """One short, unique, human name per database, decided for the whole set.

    Public because a chip, a legend and the :data:`SOURCE_COLUMN` value have to
    be the same string: a screen that labels a chip ``plate1`` while the
    provenance column says ``measurements (2)`` has provenance the user cannot
    follow.

    Decided across all the paths at once rather than one at a time, because
    "is this name ambiguous?" is a question about the set. Three rules, in
    order:

    1. the file stems, when they differ -- that is what the user called them;
    2. the nearest meaningful parent folder (:func:`_meaningful_parent`), which
       is the plate folder in spaCR's own ``<plate>/measurements/
       measurements.db`` layout;
    3. the historical parent/stem rule with a numeric tail, for the case where
       even the folders repeat.

    :param paths: database paths to label together in their given order.
    """
    paths = [str(path) for path in paths]
    stems = [os.path.splitext(os.path.basename(path))[0] for path in paths]
    if len(set(stems)) == len(stems):
        return tuple(stems)
    folders = [_meaningful_parent(path) for path in paths]
    if all(folders) and len(set(folders)) == len(folders):
        return tuple(folders)
    used: List[str] = []
    for path in paths:
        used.append(_label_for(path, used))
    return tuple(used)


def _reading(path: str):
    """The shared reader, opened on one database; close it when done.

    :param path: a measurement database, or a project folder.
    """
    from . import store

    return store.open(store.locate(path), verify="none")


def _table_columns(path: str, table: str, held=None) -> List[str]:
    """Return stored column names in table order without reading data rows.

    :param path: database path, opened read-only.
    :param table: table whose metadata is requested.
    :param held: an open store on ``path``; one is opened when omitted.
    """
    if held is None:
        with _reading(path) as opened:
            return _table_columns(path, table, opened)
    if table not in held.tables():
        return []
    return [str(name) for name in held.columns(table)["name"]]


#: SQLite's own type-affinity rules, in the order the engine applies them.
#: Substring, first match wins -- ``VARCHAR`` is TEXT because it contains
#: ``CHAR``, ``FLOAT`` is REAL because it contains ``FLOA``.
_AFFINITY_RULES: Tuple[Tuple[str, str], ...] = (
    ("INT", "numeric"),
    ("CHAR", "text"), ("CLOB", "text"), ("TEXT", "text"),
    ("BLOB", "unknown"),
    ("REAL", "numeric"), ("FLOA", "numeric"), ("DOUB", "numeric"),
)


def column_kinds(path: str, table: str) -> Dict[str, str]:
    """``{column: 'numeric' | 'text' | 'unknown'}`` for one table, without
    reading a row.

    A pre-merge plan has to say how each column will be combined, and the merge
    decides that from the column's pandas dtype
    (:func:`spacr.merge_tables.aggregation_plan` asks ``is_numeric_dtype``).
    Matching on the column name alone would report that ``file_name`` and
    ``path_name`` take the default (mean), which cannot happen to a string. The
    declared affinity is what predicts the dtype, and reading it costs one
    ``PRAGMA``.

    ``'unknown'`` is returned rather than guessed for a column declared with no
    type or as a BLOB.

    :param path: the database.
    :param table: the table.
    :returns: one entry per column, in the table's own column order.
    """
    with _reading(path) as held:
        if table in held.tables():
            rows = [(None, str(r[0]), str(r[1] or "")) for r in
                    held._table_columns(table).itertuples(index=False)]
        else:
            rows = []
    out: Dict[str, str] = {}
    for row in rows:
        declared = str(row[2] or "").upper()
        kind = "unknown"
        for token, answer in _AFFINITY_RULES:
            if token in declared:
                kind = answer
                break
        else:
            if declared.strip():
                kind = "numeric"
        out[str(row[1])] = kind
    return out


def _row_count(path: str, table: str, held=None) -> int:
    """Return the exact number of rows in one table.

    :param path: database path, opened read-only.
    :param table: table to count.
    :param held: an open store on ``path``; one is opened when omitted.
    :raises StoreError: when the database has no such table.
    """
    if held is None:
        with _reading(path) as opened:
            return _row_count(path, table, opened)
    from .store import _count_rows
    return _count_rows(held, table)


def _canonical_columns(columns: Sequence[str]) -> Dict[str, str]:
    """``{stored name: the name the merged frame will use}``.

    The plan has to speak the merged frame's vocabulary, not the file's: a
    database spelling a column ``row`` and one spelling it ``rowID`` do not
    contribute two columns, and reporting them as two would tell the user a
    measurement is about to be dropped when it is not. This is the same
    mapping :func:`read_merged` applies, so the two cannot disagree.
    """
    mapping = schema.canonical_rename_plan(list(columns))
    return {name: mapping.get(name, name) for name in columns}


def _stored_plates(path: str, table: str,
                   plate_column: Optional[str], held=None) -> List[str]:
    """The plate ids exactly as the database spells them.

    The un-normalised counterpart of :func:`_plates`. Somebody has to hold
    the stored spelling or the doubled-prefix report has nothing to compare
    against and is silent on every database, including the ones it exists
    for.
    """
    if not plate_column:
        return []
    if held is None:
        with _reading(path) as opened:
            return _stored_plates(path, table, plate_column, opened)
    from .store import _select_rows
    rows = _select_rows(held, table, [plate_column], distinct=True)
    return sorted(str(row[0]) for row in rows if row[0] is not None)


def _plates(path: str, table: str, plate_column: Optional[str],
            held=None) -> List[str]:
    """Return sorted distinct canonical plate IDs from one table.

    :param path: SQLite database path opened read-only.
    :param table: table containing the plate column.
    :param plate_column: stored plate-column name, or ``None`` when absent.
    :param held: an open store on ``path``; one is opened when omitted.
    """
    if not plate_column:
        return []
    if held is None:
        with _reading(path) as opened:
            return _plates(path, table, plate_column, opened)
    from .store import _select_rows
    rows = _select_rows(held, table, [plate_column], distinct=True)
    return sorted({canonical_plate_id(row[0])
                   for row in rows if row[0] is not None})


def _screen_plate_pairs(path: str, table: str, plate_column: Optional[str],
                        screen_column: Optional[str],
                        screen: Optional[str],
                        held=None) -> List[Tuple[str, str]]:
    """Distinct ``(screenID, plateID)`` this source will contribute.

    Three cases, in the order they are decided:

    * the caller named the screen -- their label wins over anything stored,
      because they are the one looking at the files;
    * the database carries a ``screenID`` column -- believe it, because a
      frame that already knows which experiment it came from must not be
      relabelled behind the user's back;
    * neither -- :data:`spacr.schema.DEFAULT_SCREEN`, i.e. a single-screen
      project.
    """
    if not plate_column:
        return []
    if screen is not None or not screen_column:
        label = schema.screen_id(screen)
        return [(label, plate)
                for plate in _plates(path, table, plate_column, held)]
    if held is None:
        with _reading(path) as opened:
            return _screen_plate_pairs(path, table, plate_column,
                                       screen_column, screen, opened)
    from .store import _select_rows
    rows = _select_rows(held, table, [screen_column, plate_column],
                        distinct=True)
    return sorted({(schema.screen_id(row[0]), canonical_plate_id(row[1]))
                   for row in rows if row[1] is not None})


def _resolve_screens(paths: Sequence[str],
                     screens: Any) -> List[Optional[str]]:
    """One screen label per path, or ``None`` where the caller gave none.

    Accepts a sequence parallel to ``paths`` (the shape a CLI has) or a
    mapping from path (the shape a GUI's file table has). A sequence of the
    wrong length is refused rather than zipped short: it would label the wrong
    database, and a mislabelled screen is the exact failure this column was
    added to prevent.
    """
    if screens is None:
        return [None] * len(paths)
    if isinstance(screens, Mapping):
        return [screens.get(str(path), screens.get(path)) for path in paths]
    labels = list(screens)
    if len(labels) != len(paths):
        raise MergeRefused(
            f"screens= has {len(labels)} label(s) for {len(paths)} "
            f"database(s). One label per database, in the same order, or a "
            f"mapping from path -- a short list would silently label the "
            f"wrong screen.")
    return labels


def describe_merge(paths: Sequence[str], table: str, *,
                   screens: Any = None) -> MergePlan:
    """Describe what merging ``paths`` would produce, without reading rows.

    Reads only sqlite metadata and the distinct plate ids, so this is cheap
    enough to run while the user is still choosing files.

    :param paths: measurement databases, in the order the user added them.
    :param table: the table to merge, e.g. ``'cell'``.
    :param screens: optional screen label per database -- a sequence parallel
        to ``paths``, or a mapping from path. Two databases in **different**
        screens may share a plate id; two in the same screen may not.
    :returns: the :class:`MergePlan`.
    """
    assigned = _resolve_screens(paths, screens)
    summaries: List[SourceSummary] = []
    labels = list(source_labels(paths))
    for path, screen, label in zip(paths, assigned, labels):
        with _reading(path) as held:
            columns = _table_columns(path, table, held)
            canonical = _canonical_columns(columns)
            stored = {value: key for key, value in canonical.items()}
            plate_column = stored.get(schema.PLATE_KEY)
            screen_column = stored.get(schema.SCREEN_KEY)
            summaries.append(SourceSummary(
                path=str(path), label=label, table=table,
                rows=_row_count(path, table, held),
                columns=tuple(columns),
                plates=tuple(_plates(path, table, plate_column, held)),
                stored_plates=tuple(_stored_plates(path, table, plate_column,
                                                   held)),
                screen=screen,
                screen_plates=tuple(_screen_plate_pairs(
                    path, table, plate_column, screen_column, screen, held)),
            ))

    if not summaries:
        return MergePlan((), (), {}, {})

    column_sets = [set(_canonical_columns(s.columns).values())
                   for s in summaries]
    common = set.intersection(*column_sets) if column_sets else set()
    everything = set.union(*column_sets) if column_sets else set()
    partial = {
        column: tuple(summary.label
                      for summary, have in zip(summaries, column_sets)
                      if column in have)
        for column in sorted(everything - common)
    }

    seen: Dict[Tuple[str, str], List[str]] = {}
    plate_screens: Dict[str, List[str]] = {}
    for source in summaries:
        for screen_label, plate in source.screen_plates:
            seen.setdefault((screen_label, plate), []).append(source.label)
            if screen_label not in plate_screens.setdefault(plate, []):
                plate_screens[plate].append(screen_label)

    colliding_identities = {identity: tuple(labels_)
                            for identity, labels_ in sorted(seen.items())
                            if len(labels_) > 1}
    colliding: Dict[str, Tuple[str, ...]] = {}
    for (_screen_label, plate), labels_ in colliding_identities.items():
        colliding[plate] = tuple(
            dict.fromkeys(colliding.get(plate, ()) + labels_))
    shared = {plate: tuple(found)
              for plate, found in sorted(plate_screens.items())
              if len(found) > 1}

    return MergePlan(tuple(summaries), tuple(sorted(common)), partial,
                     colliding, colliding_identities, shared)




@dataclass(frozen=True)
class MergeDecision:
    """One merge, and what was decided about it.

    Deliberately flat and JSON-safe: this is written to a log that outlives
    the session, so it holds strings and numbers rather than objects whose
    class may not exist by the time somebody reads it back.

    :param table: database table targeted by the recorded merge.
    :param sources: source database paths in requested merge order.
    :param labels: provenance labels corresponding positionally to
        ``sources``.
    :param rows: pre-merge row count keyed by source label.
    :param columns: column-selection rule supplied for the merge, normally
        ``"common"`` or ``"union"``.
    :param dropped_columns: columns omitted by the selected rule; empty for a
        union merge.
    :param colliding_plates: within-screen duplicate plate identifiers mapped
        to their contributing source labels.
    :param outcome: caller-supplied outcome label, such as ``"merged"``,
        ``"refused"``, or ``"resolved"``.
    :param resolution: operator explanation of how a collision or other
        decision was resolved, or ``""`` when no explanation was recorded.
    :param when: ISO-formatted timestamp attached to the decision;
        :func:`decision_for` generates local time to second precision when
        none is supplied.
    """

    table: str
    sources: Tuple[str, ...]
    labels: Tuple[str, ...]
    #: Rows per source label, BEFORE the merge. The per-source count that a
    #: reader can compare against the merged frame to prove nothing pooled.
    rows: Mapping[str, int]
    columns: str
    dropped_columns: Tuple[str, ...]
    colliding_plates: Mapping[str, Tuple[str, ...]]
    #: Caller-supplied outcome label describing what actually happened.
    outcome: str
    #: What the user did about it, in their own terms. Empty when there was
    #: nothing to decide.
    resolution: str = ""
    when: str = ""

    def as_dict(self) -> Dict[str, Any]:
        """The record as plain JSON-safe data."""
        return {
            "when": self.when,
            "table": self.table,
            "outcome": self.outcome,
            "resolution": self.resolution,
            "columns": self.columns,
            "sources": list(self.sources),
            "labels": list(self.labels),
            "rows": {str(k): int(v) for k, v in dict(self.rows).items()},
            "dropped_columns": list(self.dropped_columns),
            "colliding_plates": {
                str(plate): list(labels)
                for plate, labels in dict(self.colliding_plates).items()},
        }


def decision_for(plan: MergePlan, *, outcome: str, columns: str = "common",
                 resolution: str = "",
                 when: Optional[str] = None) -> MergeDecision:
    """Build the record for what ``plan`` was asked to do.

    :param plan: the plan the decision is about.
    :param outcome: caller-supplied outcome label, such as ``"merged"``,
        ``"refused"``, or ``"resolved"``.
    :param columns: the column rule that was used.
    :param resolution: what the user chose, in words.
    :param when: ISO timestamp; ``None`` takes the current local time.
    """
    return MergeDecision(
        table=plan.sources[0].table if plan.sources else "",
        sources=tuple(source.path for source in plan.sources),
        labels=tuple(source.label for source in plan.sources),
        rows={source.label: source.rows for source in plan.sources},
        columns=columns,
        dropped_columns=tuple(plan.dropped_columns) if columns == "common"
        else (),
        colliding_plates={plate: tuple(labels) for plate, labels
                          in dict(plan.colliding_plates).items()},
        outcome=outcome,
        resolution=resolution,
        when=when or _datetime.datetime.now().isoformat(timespec="seconds"),
    )


def decision_log_path() -> str:
    """Return the file that merge decisions are appended to.

    Beside ``~/.spacr/runs``, where spaCR keeps its run records.
    """
    return os.path.join(str(_spacr_home()),
                        "merge_decisions.jsonl")


def record_decision(decision: MergeDecision,
                    path: Optional[str] = None) -> str:
    """Append ``decision`` to the merge log and return the file it went to.

    JSON lines, appended: a merge decision is an event, and rewriting a whole
    document to add one would lose the others if two screens decided at once.

    Never raises for an unwritable log -- a read-only home directory must not
    take a screen down for the sake of an audit line -- but returns ``""`` so
    a caller that wants to say the record was not kept can.

    :param decision: JSON-safe merge decision to append.
    """
    target = path or decision_log_path()
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(decision.as_dict(), sort_keys=True) + "\n")
    except OSError:
        return ""
    return target


def _qualified_plate(plate: Any, label: str) -> str:
    """``plate`` made unique to ``label``, reversibly.

    Uses the key escape, so the qualified id is still a legal plate token --
    it cannot introduce the separator and split the key into an extra
    component, which is the bug ``schema.KEY_ESCAPES`` exists for.
    """
    return (f"{schema.escape_filename_component(label)}"
            f"-{schema.escape_filename_component(str(plate))}")


def _refuse_mixed_definitions(plan: MergePlan) -> None:
    """Refuse a merge of rows measured with different feature definitions.

    Checked on the stored tables before a row is read, so a merge that keeps
    only common columns, and would drop the ``feature_definitions`` column
    with an older source, is refused too.

    :param plan: the merge plan.
    :raises MergeRefused: naming the sources, their definitions and the
        columns that hold different quantities under one name.
    """
    from .measurement_schema import (FOCI_PARAMETERS_COLUMN,
                                     MixedFeatureDefinitionsError,
                                     _require_one_feature_definition,
                                     _require_one_foci_setting)
    from .utils import _distinct_stamps, _stored_feature_definitions

    held = {source.label: _stored_feature_definitions(source.path, source.table)
            for source in plan.sources}
    columns = {column for source in plan.sources for column in source.columns}
    try:
        _require_one_feature_definition(held, sorted(columns))
        _require_one_foci_setting({
            source.label: [row[0] for row in _distinct_stamps(
                source.path, source.table, (FOCI_PARAMETERS_COLUMN,))]
            for source in plan.sources
            if FOCI_PARAMETERS_COLUMN in source.columns})
    except MixedFeatureDefinitionsError as error:
        raise MergeRefused(str(error)) from error


def _stamped(frame: pd.DataFrame, source: SourceSummary, plan: MergePlan,
             keep: Optional[set], on_collision: str) -> pd.DataFrame:
    """The rows of one source, as a merged frame carries them.

    The screen column is filled in, the columns outside ``keep`` go, a plate
    id that collides is qualified when ``on_collision`` is ``'qualify'``,
    and every row is stamped with the source label in
    :data:`SOURCE_COLUMN`. Whole tables and streamed chunks pass through
    here alike, so both carry the same columns and values.

    :param frame: rows read from ``source``, with canonical column names.
    :param source: the source the rows came from.
    :param plan: the merge plan the source belongs to.
    :param keep: the column names to keep, or None to keep every column.
    :param on_collision: ``'refuse'`` or ``'qualify'``.
    :returns: the stamped rows.
    """
    frame = schema.add_screen_column(
        frame, source.screen, overwrite=source.screen is not None)
    if keep is not None:
        frame = frame[[c for c in frame.columns if c in keep]]
    if (on_collision == "qualify" and plan.colliding_plates
            and schema.PLATE_KEY in frame.columns):
        colliding = set(plan.colliding_plates)
        frame[schema.PLATE_KEY] = [
            _qualified_plate(value, source.label)
            if str(value) in colliding else value
            for value in frame[schema.PLATE_KEY]
        ]
    frame[SOURCE_COLUMN] = source.label
    return frame


def read_merged(paths: Sequence[str],
                table: str,
                *,
                plan: Optional[MergePlan] = None,
                columns: str = "common",
                on_collision: str = "refuse",
                screens: Any = None,
                report: Optional[Callable[[str], None]] = None,
                limit_per_source: Optional[int] = None,
                progress: Optional[Callable[[str, int, int], None]] = None,
                cancelled: Optional[Callable[[], bool]] = None,
                rows_done: int = 0,
                rows_total: Optional[int] = None) -> pd.DataFrame:
    """Read ``table`` from every path and return one frame.

    :param paths: measurement databases.
    :param table: the table to read from each.
    :param plan: a plan from :func:`describe_merge`; recomputed if omitted.
        Pass ``screens=`` to :func:`describe_merge` and here alike, or the
        plan and the read disagree about which screen a database is.
    :param columns: ``'common'`` keeps only columns present in every source
        (safe, and drops); ``'union'`` keeps everything and leaves nulls where
        a source did not have it (keeps, and changes what "missing" means).
        ``'common'`` is the default because measurement tables are wide and
        differ between spaCR versions -- but a dropped measurement is a
        measurement the user came to compare, so the set is reported rather
        than merely defaulted (see ``report`` and ``.attrs``).
    :param on_collision: what to do when a plate id is duplicated **within one
        screen**. ``'refuse'`` raises :class:`MergeRefused`; ``'qualify'``
        prefixes each colliding plate with its source label. There is
        deliberately no option that pools them. Two *different* screens
        sharing a plate id is not a collision and reaches neither branch.
    :param screens: optional screen label per database -- a sequence parallel
        to ``paths``, or a mapping from path. This is the recommended answer
        for two screens: the label is written into :data:`SCREEN_COLUMN`, so
        it stays a dimension you can block on, rather than into the plate id,
        where it becomes a string to be parsed back apart.
    :param report: called with one human-readable line per thing the merge
        cost -- currently the dropped measurements.
    :param limit_per_source: row cap per database, for previews.
    :param progress: called ``progress(stage, done, total)`` before and after
        each database is read. ``stage`` is a sentence naming the table and the
        database it is on; ``done`` and ``total`` are rows, counted against
        ``rows_total`` so a caller reading several tables can show one bar
        across all of them. Called from whatever thread this runs on, so a GUI
        caller must relay it rather than touch a widget in it.
    :param cancelled: called before each database; a true answer raises
        :class:`MergeCancelled` and nothing is returned. Checked between
        sources rather than inside one, because a half-read source is not a
        thing this function can hand back.
    :param rows_done: rows already counted by an earlier call, for the
        multi-table case.
    :param rows_total: the denominator for ``progress``. Defaults to this
        plan's own total, which is right for a single table and too small for
        a caller merging several -- so a caller merging several passes the
        grand total it computed from all their plans.
    :returns: one frame carrying :data:`SOURCE_COLUMN` and
        :data:`SCREEN_COLUMN`, with ``frame.attrs['dropped_columns']`` naming
        the measurements that did not survive.
    :raises MergeRefused: on a within-screen plate collision under
        ``on_collision='refuse'``, or an unknown option.
    :raises MergeCancelled: when ``cancelled()`` answered true.
    """
    if columns not in ("common", "union"):
        raise MergeRefused(
            f"columns must be 'common' or 'union', got {columns!r}")
    if on_collision not in ("refuse", "qualify"):
        raise MergeRefused(
            f"on_collision must be 'refuse' or 'qualify', got "
            f"{on_collision!r}. There is no option that merges two plates of "
            f"the same name into one -- that is the failure this refuses.")

    plan = plan or describe_merge(paths, table, screens=screens)
    if not plan.sources:
        return pd.DataFrame()

    if plan.colliding_plates and on_collision == "refuse":
        raise MergeRefused(_collision_message(plan))

    _refuse_mixed_definitions(plan)
    keep = (set(plan.common_columns) | set(_ALWAYS_KEPT)
            if columns == "common" else None)
    dropped = plan.dropped_columns if columns == "common" else ()
    frames = []
    source_rows: Dict[str, int] = {}
    done = int(rows_done)
    total = int(rows_total) if rows_total is not None else (
        int(rows_done) + plan.total_rows)
    for source in plan.sources:
        if cancelled is not None and cancelled():
            raise MergeCancelled(
                f"stopped while reading {table} — {done:,} of {total:,} rows "
                f"had been read and none of them were kept.")
        if progress is not None:
            progress(f"reading {table} from {source.label}", done, total)
        frame = tabular.read_database(
            source.path, [source.table],
            report=report, warn=report,
            migrate=False, read_only=True,
            limit=int(limit_per_source) if limit_per_source else None,
        )[0]
        frame = _stamped(frame, source, plan, keep, on_collision)
        frames.append(frame)
        source_rows[source.label] = len(frame)
        done += len(frame)
        if progress is not None:
            progress(f"read {table} from {source.label}", done, total)

    merged = pd.concat(frames, ignore_index=True, sort=False)
    merged.attrs["rows_done"] = done
    merged.attrs["dropped_columns"] = dropped
    merged.attrs["screens"] = plan.screens
    merged.attrs["source_rows"] = dict(source_rows)
    merged.attrs["labels"] = tuple(source.label for source in plan.sources)
    if dropped and report is not None:
        report(
            f"{len(dropped)} measurement(s) present in only some databases "
            f"were dropped by columns='common': " + ", ".join(dropped)
            + ". Pass columns='union' to keep them, with nulls where a "
              "database did not have them.")
    return merged


def _collision_message(plan: MergePlan) -> str:
    """Why the merge was refused, naming the screen when there is one to name.

    For an unnamed single-screen project, identify duplicate plate IDs. When
    screens are present, include each screen label so a duplicate within one
    screen is distinguishable from two screens that legitimately share a
    plate name.
    """
    identities = plan.colliding_identities
    if identities and (len(plan.screens) > 1 or plan.screens_were_named):
        detail = "; ".join(
            f"{plate!r} in screen {screen!r} in {', '.join(labels)}"
            for (screen, plate), labels in sorted(identities.items()))
        return (
            "the same plate id appears more than once WITHIN one screen, so "
            "merging would compute every per-well number over two plates of "
            f"one experiment at once: {detail}. Two screens sharing a plate "
            "id would be fine; this is the same screen twice. Rename the "
            "plates, drop one database, or correct the screen labels.")
    detail = "; ".join(
        f"{plate!r} in {', '.join(labels)}"
        for plate, labels in sorted(plan.colliding_plates.items()))
    return (
        "the same plate id appears in more than one database, so merging "
        "would compute every per-well number over two experiments at "
        f"once: {detail}. Remove one of those databases, rename the plates, "
        "or say these are separate screens so each keeps its own identity.")
