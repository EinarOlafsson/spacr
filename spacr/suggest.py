"""Propose labels from a retrained model's scores for review.

Annotate can fit a model on the labels so far and re-rank the queue by
uncertainty. This module writes the model's predictions down as proposed labels
that a reviewer accepts or rejects in bulk.

:func:`spacr.active_learning.retrain_round` fits on every label, scores on a
grouped held-out split so the number is not an artefact of 190 labels coming
from one well, and writes per-class probabilities into ``png_list``. Re-fitting
here would be a second model with a second answer, drifting from the one the
queue is ranked by. What this module adds is the rules below, not the
classifier.

Rules that protect the annotations
========================================
1. A suggestion is never confusable with a decision. Suggestions are stored as
   their own values -- a suggested 1 becomes 11 -- so nothing that reads the
   annotation column can mistake one for a human's answer, and a run that goes
   wrong is undone by deleting a value rather than by remembering which rows
   were touched.
2. A suggestion never overwrites an annotation. Writes carry ``IS NULL``. Not
   when the model is confident, not on a re-run. A human's labels are the
   ground truth the model was fitted on; losing one silently would cost hours
   and would not be noticed until a run came out wrong.
3. There is no confidence floor; the order carries the uncertainty. Every
   unannotated crop gets a suggestion, sorted most-confident first, and the
   reviewer stops where they stop agreeing. A threshold would make that
   decision with an arbitrary number.
4. A judgement is recorded, not inferred. Confirming a suggestion turns it into
   an ordinary label and rejecting one clears it -- and both are written down
   beside the column, in ``<column>_verdict``, as the class that was confirmed
   (``+c``) or rejected (``-c``). A rejection is information the next round can
   train on -- "not class 1" is an example of class 2 in a two-class column --
   whereas a NULL would record nothing. The verdict column is added the first
   time a source is opened, so tables made before it existed gain it without a
   migration step.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .selection import _PandasOnFirstUse

pd = _PandasOnFirstUse(globals())


@contextmanager
def _connect_read_only(db_path):
    """A read-only connection that WAITS for Measure rather than failing.

    A plain read-only SQLite connect takes SQLite's five-second default and
    then raises "database is locked" -- which, against a measurements.db
    a Measure run is still writing, is a report that fails for a reason
    that has nothing to do with the data. `database_concurrency.connect`
    sets `busy_timeout` from its own `timeout` and opens with
    `query_only=ON` (the shared store's reader), so a reader waits out a writer's transaction instead
    of racing it.

    Pinned by `test_no_connection_relies_on_sqlites_five_second_default`.
    """
    from . import store

    with store.legacy_connection(store.shared(db_path)) as connection:
        yield connection


def _has_column(db, table: str, column: str) -> bool:
    """Whether ``table`` really has ``column``, asked before it is used.

    SQLITE READS A DOUBLE-QUOTED NAME THAT IS NOT A COLUMN AS A STRING
    LITERAL rather than failing, so ``WHERE "cell_class" > 10`` against a
    table without that column is ``WHERE 'cell_class' > 10`` -- and a TEXT
    value compares greater than every integer, so it is TRUE for every row.
    :func:`pending_suggestions` therefore reported the WHOLE SCREEN as
    waiting to be accepted before a single suggestion had been made, in the
    Class counts dialog and in the Suggest menu, and its own docstring said
    it returned 0. No quoting avoids this, and no error is raised to catch,
    so the column has to be looked up.

    :param db: an open connection.
    :param table: the table to look in.
    :param column: the column name to look for.
    :returns: True only when the column exists.
    """
    try:
        rows = db.execute(f'PRAGMA table_info("{table}")').fetchall()
    except sqlite3.Error:
        return False
    return any(row[1] == column for row in rows)

#: Added to a class value to mark it a suggestion rather than an answer. Ten,
#: because the annotation column holds small integers: a suggested 1 becomes
#: 11 and cannot collide with a real 2 or 3.
SUGGESTION_OFFSET = 10


@dataclass
class Suggestions:
    """What a suggestion run proposes, and how far to trust it.

    :param frame: one row per unannotated crop with ``png_path``,
        ``suggested``, ``stored`` and ``confidence``, most confident first.
    :param note: what a reader must be told before accepting in bulk.
    :param scored: how many crops carried usable scores.
    :param classes: the class values the scores describe, in column order.
    """

    frame: pd.DataFrame
    note: str = ""
    scored: int = 0
    classes: List[int] = field(default_factory=list)


def _score_columns(columns: Sequence[str]) -> List[str]:
    """The per-class probability columns a retrain wrote, in class order.

    :param columns: the crop table's columns.
    :returns: the score columns, ordered by their class index.
    """
    from .active_learning import ROUND_PRED_PREFIX

    found = [c for c in columns if c.startswith(ROUND_PRED_PREFIX)]

    def index(name):
        """The integer suffix of a score column, for ordering."""
        try:
            return int(name[len(ROUND_PRED_PREFIX):])
        except ValueError:
            return 10 ** 6
    return sorted(found, key=index)


def suggest_from_scores(db_path: str, annotation_column: str, *,
                        png_table: str = "png_list",
                        classes: Optional[Sequence[int]] = None,
                        withhold_rejected: bool = True,
                        ) -> Suggestions:
    """Read the last retrain's probabilities and propose a label for each crop.

    Reads rather than re-fits, so the suggestion a reviewer sees and the
    ranking the queue uses come from one model. A second fit here would drift
    from it and there would be no way to tell which was right.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column holding the labels.
    :param png_table: the crop table.
    :param classes: the class value each score column stands for. Defaults to
        the values already present in the annotation column, in order, which
        is what the retrain encoded them from.
    :param withhold_rejected: leave out every crop whose suggestion the
        annotator rejected (a negative ``<column>_verdict``), so a rejected
        crop is not suggested again in a later round. It still trains as an
        example of the other class (:func:`rejected_suggestions`); it is only
        not proposed.
    :returns: a :class:`Suggestions`; its frame is empty when nothing has been
        scored, and ``note`` says why.
    """
    from .active_learning import as_probabilities

    try:
        from .tabular import read_database
        crops = read_database(db_path, [png_table], report=None,
                              migrate=False)[0]
    except Exception:                                        # noqa: BLE001
        return Suggestions(pd.DataFrame(), note="no crop table")

    if crops.empty:
        return Suggestions(pd.DataFrame(), note="the crop table is empty")

    score_cols = _score_columns(crops.columns)
    if not score_cols:
        return Suggestions(
            pd.DataFrame(),
            note=("no crop has been scored yet -- press Retrain first, which "
                  "fits on the labels so far and writes the probabilities "
                  "this reads"))

    if annotation_column not in crops.columns:
        crops[annotation_column] = np.nan
    labels = pd.to_numeric(crops[annotation_column], errors="coerce")

    if classes is None:
        seen = sorted({int(v) for v in labels.dropna().unique()
                       if int(v) < SUGGESTION_OFFSET})
        classes = seen or list(range(len(score_cols)))
    classes = list(classes)[:len(score_cols)]
    if not classes:
        return Suggestions(pd.DataFrame(),
                           note="nothing has been annotated yet")

    unlabelled = crops[labels.isna()].copy()
    if unlabelled.empty:
        return Suggestions(pd.DataFrame(), classes=classes,
                           note="every crop already carries a value")
    verdict = verdict_column(annotation_column)
    if withhold_rejected and verdict in unlabelled.columns:
        judged = pd.to_numeric(unlabelled[verdict], errors="coerce")
        unlabelled = unlabelled[~(judged < 0)]
        if unlabelled.empty:
            return Suggestions(
                pd.DataFrame(), classes=classes,
                note=("every crop left without a value is one whose "
                      "suggestion was rejected, and a rejected crop is not "
                      "suggested again"))

    raw = unlabelled[score_cols[:len(classes)]].apply(
        pd.to_numeric, errors="coerce")
    usable = raw.notna().all(axis=1)
    unlabelled = unlabelled[usable]
    if unlabelled.empty:
        return Suggestions(pd.DataFrame(), classes=classes,
                           note="no unannotated crop carries a usable score")

    probabilities = as_probabilities(raw[usable].to_numpy(dtype=float))
    best = probabilities.argmax(axis=1)
    out = pd.DataFrame({
        "png_path": unlabelled["png_path"].to_numpy(),
        "suggested": [classes[i] for i in best],
        "confidence": probabilities.max(axis=1),
    })
    for i, name in enumerate(_probability_columns(classes)):
        out[name] = probabilities[:, i]
    out["stored"] = out["suggested"] + SUGGESTION_OFFSET
    out = out.sort_values("confidence", ascending=False, ignore_index=True)
    return Suggestions(out, scored=len(out), classes=classes)


def write_suggestions(db_path: str, annotation_column: str,
                      suggestions: pd.DataFrame, *,
                      png_table: str = "png_list") -> int:
    """Store suggestions, only where nothing has been annotated.

    The ``IS NULL`` is rule 2 and is not an optimisation.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column to write into.
    :param suggestions: the frame from :func:`suggest_from_scores`.
    :param png_table: the crop table.
    :returns: how many rows were written.

    Shared connections are in autocommit mode, so the connection context alone
    would not make these updates one atomic batch.
    """
    if suggestions.empty or "png_path" not in suggestions.columns:
        return 0
    if "suggested" in suggestions.columns:
        collides = sorted({int(v) for v in suggestions["suggested"]
                           if pd.notna(v) and int(v) >= SUGGESTION_OFFSET})
        if collides:
            raise ValueError(
                f"class {collides[0]} cannot be suggested: values at or "
                f"above {SUGGESTION_OFFSET} collide with the suggestion "
                f"offset, so a suggested 1 and an answered "
                f"{SUGGESTION_OFFSET + 1} would be the same number. "
                f"Classes 1 to 9 are fine and always have been -- it is the "
                f"VALUE that collides, not the count.")
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, annotation_column):
            existing = []
        else:
            try:
                existing = sorted({
                    int(v[0]) for v in db.execute(
                        f'SELECT DISTINCT "{annotation_column}" FROM '
                        f'"{png_table}" WHERE "{annotation_column}" >= ?',
                        (SUGGESTION_OFFSET,)).fetchall()
                    if v and v[0] is not None})
            except sqlite3.Error:
                existing = []
    if existing:
        raise ValueError(
            f"{annotation_column} already holds {existing[0]}, at or above "
            f"the suggestion offset {SUGGESTION_OFFSET}. A suggested 1 is "
            f"stored as {SUGGESTION_OFFSET + 1}, so the two cannot be told "
            f"apart and a bulk KEEP would rewrite the answer to a 1. "
            f"Resolve any outstanding suggestions first; if these are real "
            f"answers, this column uses class values Suggest cannot mark, "
            f"and the offset would have to move above them.")

    rows = [{"key": str(p), "value": int(s)} for s, p in
            zip(suggestions["stored"], suggestions["png_path"])
            if pd.notna(s)]
    if not rows:
        return 0
    return _edit(db_path, rows, png_table, annotation_column, guard="unset")


def _edit(db_path, rows, png_table: str, column: str, *, guard=None,
          kind: str = "suggestion") -> int:
    """Write ``rows`` into ``column`` of ``png_table`` through the store.

    Every suggestion, verdict and restore goes through
    :func:`spacr.store.edit`, keyed by ``png_path``: in an older
    ``measurements.db`` that is one transaction in place, in a store project
    an append to the edit log.

    :param db_path: path to a ``measurements.db`` or a store project.
    :param rows: ``{"key": png_path, "value": value}`` mappings.
    :param png_table: the crop table.
    :param column: the column to write.
    :param guard: as for :func:`spacr.store.edit`.
    :param kind: the edit kind.
    :returns: how many rows were written.
    """
    from . import store

    return store.edit(db_path, rows, kind=kind, source="suggest",
                      table=png_table, column=column, key_column="png_path",
                      guard=guard, types={column: "INTEGER"}, create=False)


def resolve_suggestions(db_path: str, annotation_column: str, *,
                        keep: bool, png_table: str = "png_list",
                        paths: Optional[Sequence[str]] = None) -> int:
    """Accept suggestions as annotations, or clear them away.

    Accepting rewrites the offset value to the real class; rejecting sets it
    back to NULL. Both act only on suggestion values, so a human annotation
    caught by the same query is untouched either way.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column holding both.
    :param keep: True to accept, False to discard.
    :param png_table: the crop table.
    :param paths: restrict to these crops; None means every suggestion.
    :returns: how many rows changed.

    Keeping all suggestions at once confirms every suggestion it keeps, so it
    is recorded in the verdict column too (when the column exists): the crops
    then wear the same mark as ones confirmed one at a time, and the count the
    screen shows agrees with what happened. Throwing all suggestions away is
    not a judgement -- "I do not want to review these" is not "these are wrong"
    -- so it records nothing.
    """
    if paths is not None and not len(paths):
        return 0
    verdict = verdict_column(annotation_column)
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, annotation_column):
            return 0
        has_verdict = _has_column(db, png_table, verdict)
    waiting = _suggestion_snapshot(db_path, annotation_column,
                                   png_table=png_table)
    if paths is not None:
        wanted = {str(p) for p in paths}
        waiting = {p: v for p, v in waiting.items() if p in wanted}
    if not waiting:
        return 0
    if keep and has_verdict:
        _edit(db_path, [{"key": p, "value": v - SUGGESTION_OFFSET}
                        for p, v in waiting.items()], png_table, verdict,
              kind="verdict")
    rows = [{"key": p, "value": v - SUGGESTION_OFFSET if keep else None}
            for p, v in waiting.items()]
    return _edit(db_path, rows, png_table, annotation_column,
                 guard=("above", SUGGESTION_OFFSET))


def pending_suggestions(db_path: str, annotation_column: str, *,
                        png_table: str = "png_list") -> int:
    """How many suggestions are waiting to be accepted or thrown away.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column holding them.
    :param png_table: the crop table.
    :returns: the count, or 0 when the column does not exist.
    """
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, annotation_column):
            return 0
        try:
            row = db.execute(
                f'SELECT COUNT(*) FROM "{png_table}" '
                f'WHERE "{annotation_column}" > ?', (SUGGESTION_OFFSET,)
            ).fetchone()
        except sqlite3.Error:
            return 0
    return int(row[0]) if row else 0


def _suggestion_snapshot(db_path: str, annotation_column: str, *,
                         png_table: str = "png_list") -> Dict[str, int]:
    """The suggestions waiting in ``annotation_column``, as stored.

    Taken before a suggestion run clears them, so a run that fails or is
    cancelled before it writes can put them back with
    :func:`_restore_suggestions` instead of leaving the annotator with
    neither the old proposals nor new ones.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column holding them.
    :param png_table: the crop table.
    :returns: ``{png_path: stored value}``; empty when there are none.
    """
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, annotation_column):
            return {}
        rows = db.execute(
            f'SELECT png_path, "{annotation_column}" FROM "{png_table}" '
            f'WHERE "{annotation_column}" > ?', (SUGGESTION_OFFSET,)
        ).fetchall()
    return {str(path): int(value) for path, value in rows
            if path is not None and value is not None}


def _restore_suggestions(db_path: str, annotation_column: str,
                         snapshot: Dict[str, int], *,
                         png_table: str = "png_list") -> int:
    """Put suggestions from :func:`_suggestion_snapshot` back, in one batch.

    Only where the column is still empty: a crop annotated while the run was
    going keeps its annotation.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column to write into.
    :param snapshot: ``{png_path: stored value}``.
    :param png_table: the crop table.
    :returns: how many rows were put back.
    """
    if not snapshot:
        return 0
    return _edit(db_path, [{"key": str(p), "value": int(v)}
                           for p, v in snapshot.items()],
                 png_table, annotation_column, guard="unset")


VERDICT_SUFFIX = "_verdict"


def verdict_column(annotation_column: str) -> str:
    """The column beside ``annotation_column`` that records judgements.

    One value per crop: ``+c`` when a suggested class ``c`` was confirmed,
    ``-c`` when it was rejected, NULL when nothing was judged. It lives in
    the crop table rather than in the screen so a judgement survives a
    restart and reaches the next round of training.

    :param annotation_column: the column the suggestions were written into.
    :returns: the verdict column's name.
    """
    return f"{annotation_column}{VERDICT_SUFFIX}"


def _crop_set_of(png_table: str):
    """``name`` when ``png_table`` is ``crop_sets:<name>`` (item 1099), else None."""
    table = str(png_table or "")
    return table[len("crop_sets:"):] if table.startswith("crop_sets:") else None


def _crop_set_project(db_path: str) -> str:
    """The project folder of a ``measurements/measurements.db`` path."""
    import os

    return os.path.dirname(os.path.dirname(os.path.abspath(str(db_path))))


def ensure_verdict_column(db_path: str, annotation_column: str, *,
                          png_table: str = "png_list") -> bool:
    """Add the verdict column to ``png_table`` if it is missing.

    Called when a source is opened, which is how a table made before the
    column existed gains it: an ``ALTER TABLE ... ADD COLUMN`` with no
    default is a metadata change in SQLite and rewrites no rows.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column whose judgements it will hold.
    :param png_table: the crop table.
    :returns: True when the column exists afterwards.
    """
    if not annotation_column:
        return False
    if _crop_set_of(png_table) is not None:
        return True                       # a crop set gains the column on its first verdict write (item 1099)
    from . import store

    verdict = verdict_column(annotation_column)
    try:
        store.ensure_columns(db_path, png_table, {verdict: "INTEGER"})
    except (sqlite3.Error, store.StoreError):
        return False
    with _connect_read_only(db_path) as db:
        return _has_column(db, png_table, verdict)


def fetch_verdicts(db_path: str, annotation_column: str,
                   paths: Sequence[str], *,
                   png_table: str = "png_list") -> Dict[str, int]:
    """The recorded judgement of each of ``paths`` that has one.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column the judgements belong to.
    :param paths: the crops on the page.
    :param png_table: the crop table.
    :returns: ``{png_path: verdict}`` for the crops that carry one; empty
        when the column does not exist yet.
    """
    paths = [str(p) for p in paths]
    if not paths:
        return {}
    verdict = verdict_column(annotation_column)
    out: Dict[str, int] = {}
    if _crop_set_of(png_table) is not None:
        from .crop_store import crop_set_column

        found = crop_set_column(_crop_set_project(db_path), _crop_set_of(png_table), verdict)
        return {p: int(found[p]) for p in paths if p in found}
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, verdict):
            return {}
        for start in range(0, len(paths), 500):
            chunk = paths[start:start + 500]
            marks = ",".join("?" * len(chunk))
            try:
                rows = db.execute(
                    f'SELECT png_path, "{verdict}" FROM "{png_table}" '
                    f'WHERE "{verdict}" IS NOT NULL AND png_path IN ({marks})',
                    chunk).fetchall()
            except sqlite3.Error:
                return out
            for path, value in rows:
                try:
                    out[str(path)] = int(value)
                except (TypeError, ValueError):
                    continue
    return out


def judgement_counts(db_path: str, annotation_column: str, *,
                     png_table: str = "png_list") -> Dict[str, int]:
    """How the column's suggestions stand: judged, and still to judge.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column the suggestions were written into.
    :param png_table: the crop table.
    :returns: ``{"left": n, "confirmed": n, "rejected": n}`` -- ``left`` is
        the suggestions nobody has judged yet, the other two are every
        judgement recorded in the column so far.
    """
    counts = {"left": 0, "confirmed": 0, "rejected": 0}
    verdict = verdict_column(annotation_column)
    if _crop_set_of(png_table) is not None:
        from .crop_store import read_crop_set

        for row in read_crop_set(_crop_set_project(db_path), _crop_set_of(png_table)):
            if row.get(annotation_column) is not None and int(row[annotation_column]) > SUGGESTION_OFFSET:
                counts["left"] += 1
            if row.get(verdict) is not None:
                counts["confirmed" if int(row[verdict]) > 0 else "rejected"] += int(int(row[verdict]) != 0)
        return counts
    with _connect_read_only(db_path) as db:
        if _has_column(db, png_table, annotation_column):
            try:
                row = db.execute(
                    f'SELECT COUNT(*) FROM "{png_table}" '
                    f'WHERE "{annotation_column}" > ?',
                    (SUGGESTION_OFFSET,)).fetchone()
                counts["left"] = int(row[0]) if row else 0
            except sqlite3.Error:
                pass
        if _has_column(db, png_table, verdict):
            try:
                row = db.execute(
                    f'SELECT SUM("{verdict}" > 0), SUM("{verdict}" < 0) '
                    f'FROM "{png_table}" WHERE "{verdict}" IS NOT NULL'
                ).fetchone()
            except sqlite3.Error:
                row = None
            if row:
                counts["confirmed"] = int(row[0] or 0)
                counts["rejected"] = int(row[1] or 0)
    return counts


def rejected_suggestions(db_path: str, annotation_column: str, *,
                         png_table: str = "png_list") -> Dict[str, int]:
    """The crops whose suggestion was rejected, and the class that was refused.

    Only crops the annotator has not since labelled are returned: a label made
    after a rejection is the stronger statement and is what the fit reads from
    the column itself, so handing the rejection over as well would count the
    crop twice.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column the suggestions were written into.
    :param png_table: the crop table.
    :returns: ``{png_path: rejected class}``; empty when nothing was rejected
        or the verdict column does not exist.
    """
    verdict = verdict_column(annotation_column)
    out: Dict[str, int] = {}
    if _crop_set_of(png_table) is not None:
        from .crop_store import read_crop_set

        return {str(r["object_id"]): -int(r[verdict]) for r in read_crop_set(
            _crop_set_project(db_path), _crop_set_of(png_table))
            if r.get(verdict) is not None and int(r[verdict]) < 0 and r.get(annotation_column) is None}
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, verdict):
            return out
        if not _has_column(db, png_table, annotation_column):
            return out
        try:
            rows = db.execute(
                f'SELECT png_path, "{verdict}" FROM "{png_table}" '
                f'WHERE "{verdict}" < 0 AND "{annotation_column}" IS NULL'
            ).fetchall()
        except sqlite3.Error:
            return out
    for path, value in rows:
        try:
            out[str(path)] = -int(value)
        except (TypeError, ValueError):
            continue
    return out


def _probability_columns(classes: Sequence[int]) -> List[str]:
    """The frame columns holding each class's probability, in class order."""
    return [f"p_{c}" for c in classes]


def _default_thresholds(classes: Sequence[int]) -> Dict[str, object]:
    """Thresholds that suggest the most probable class for every crop.

    :param classes: the class values, in column order.
    :returns: a threshold set for :func:`_threshold_suggestions`.
    """
    return {"threshold": 0.5, "band": False, "low": 0.3, "high": 0.7,
            "minimum": {str(c): 0.0 for c in classes}, "margin": 0.0}


def _threshold_suggestions(frame: pd.DataFrame, classes: Sequence[int],
                           thresholds: Optional[Dict[str, object]] = None
                           ) -> np.ndarray:
    """Which class each crop is suggested as under ``thresholds``.

    Reads only the cached ``p_<class>`` columns, so moving a threshold costs
    a comparison per crop and never a fit.

    Two classes: the second class is suggested when its probability reaches
    ``threshold``, else the first. With ``band`` on, only confident crops are
    suggested: the second class above ``high``, the first below ``low``, and
    nothing in between. More classes: the most probable class is suggested
    when its probability reaches that class's ``minimum`` and leads the
    runner-up by at least ``margin``.

    :param frame: rows from :func:`suggest_from_scores`.
    :param classes: the class values, in column order.
    :param thresholds: from :func:`_default_thresholds`, possibly changed.
    :returns: one value per row, the suggested class or NaN when withheld.
        A frame without probability columns keeps its own ``suggested``.
    """
    classes = list(classes or [])
    if frame is None or frame.empty:
        return np.zeros(0, dtype=float)
    cols = _probability_columns(classes)
    if not classes or not all(c in frame.columns for c in cols):
        if "suggested" in frame.columns:
            return pd.to_numeric(frame["suggested"],
                                 errors="coerce").to_numpy(dtype=float)
        return np.full(len(frame), np.nan)
    rule = dict(_default_thresholds(classes))
    rule.update(thresholds or {})
    probs = frame[cols].to_numpy(dtype=float)
    out = np.full(len(frame), np.nan)
    values = np.asarray(classes, dtype=float)
    if len(classes) == 2:
        second = probs[:, 1]
        if rule.get("band"):
            low = float(rule.get("low", 0.3))
            high = float(rule.get("high", 0.7))
            out[second > high] = values[1]
            out[second < low] = values[0]
        else:
            cut = float(rule.get("threshold", 0.5))
            out = np.where(second >= cut, values[1], values[0])
        return out
    if len(classes) == 1:
        return np.full(len(frame), values[0])
    order = np.argsort(-probs, axis=1)
    best = order[:, 0]
    top = probs[np.arange(len(probs)), best]
    runner = probs[np.arange(len(probs)), order[:, 1]]
    minimum = rule.get("minimum") or {}
    floors = np.asarray([float(minimum.get(str(c), 0.0)) for c in classes])
    keep = (top >= floors[best]) & ((top - runner)
                                    >= float(rule.get("margin", 0.0)))
    out[keep] = values[best[keep]]
    return out


def _suggestion_counts(suggested: np.ndarray,
                       classes: Sequence[int]) -> Dict[str, int]:
    """How many crops each class is suggested for, and how many are withheld.

    :param suggested: from :func:`_threshold_suggestions`.
    :param classes: the class values.
    :returns: ``{str(class): n, ..., "withheld": n}``.
    """
    arr = np.asarray(suggested, dtype=float)
    counts = {str(c): int(np.sum(arr == float(c))) for c in classes}
    counts["withheld"] = int(np.sum(np.isnan(arr)))
    return counts


def _write_rethresholded(db_path: str, annotation_column: str,
                         changes: Dict[str, Optional[int]], *,
                         png_table: str = "png_list") -> int:
    """Store what a threshold move changed, in one batch.

    A crop whose suggestion was withdrawn goes back to NULL only while it
    still holds a suggestion; a crop given one is written only while it is
    NULL or holds a suggestion. So an answer, including a confirmed
    suggestion, is never touched, which is rule 2.

    :param db_path: path to a ``measurements.db``.
    :param annotation_column: the column holding the suggestions.
    :param changes: ``{png_path: class or None}``; a class is stored with
        :data:`SUGGESTION_OFFSET` added.
    :param png_table: the crop table.
    :returns: how many rows changed.
    """
    if not changes:
        return 0
    with _connect_read_only(db_path) as db:
        if not _has_column(db, png_table, annotation_column):
            return 0
    cleared = [{"key": str(p), "value": None}
               for p, v in changes.items() if v is None]
    given = [{"key": str(p), "value": int(v) + SUGGESTION_OFFSET}
             for p, v in changes.items() if v is not None]
    changed = 0
    if cleared:
        changed += _edit(db_path, cleared, png_table, annotation_column,
                         guard=("above", SUGGESTION_OFFSET))
    if given:
        changed += _edit(db_path, given, png_table, annotation_column,
                         guard=("unset_or_above", SUGGESTION_OFFSET))
    return int(changed)


def _suggest_training_set(annotation_column: str, crops: pd.DataFrame,
                          features: pd.DataFrame, *,
                          rejections: Optional[Dict[str, int]] = None,
                          image_type: Optional[str] = None,
                          key: str = "png_path"):
    """The labelled rows a Suggest round fits on, as a matrix and labels.

    The same rows :func:`spacr.active_learning.retrain_round` fits on: the
    human answers in the column (never a suggestion) and, in a two-class
    column, each rejected suggestion as an example of the other class.

    :param annotation_column: the label column in ``crops``.
    :param crops: the crop table, with ``key`` and the label column.
    :param features: the numeric feature matrix, indexed by ``key``.
    :param rejections: ``{png_path: rejected class}``.
    :param image_type: the screen's image filter.
    :param key: the crop key column.
    :returns: ``(x, labels, feature_names)``; ``labels`` holds class values.
    """
    from . import active_learning as al

    frame = crops[[key, annotation_column]].copy()
    if image_type:
        frame = frame[al._image_type_mask(frame[key], image_type)]
    frame = frame.drop_duplicates(subset=key).set_index(key)
    numeric = features.select_dtypes(include=[np.number])
    numeric = numeric.loc[~numeric.index.duplicated(keep="first")]
    shared = frame.index.intersection(numeric.index)
    frame = frame.loc[shared]
    raw = frame[annotation_column]
    mask = raw.notna() & ~raw.map(al._is_suggestion)
    index = list(frame.index[mask.to_numpy()])
    labels = [al._class_value(v) for v in raw[mask].to_numpy()]
    if rejections:
        keys, extra, _ = al._rejections_as_labels(
            rejections, sorted(set(labels), key=str), set(index),
            set(numeric.index))
        index += keys
        labels += extra
    matrix = numeric.loc[index]
    x = np.nan_to_num(matrix.to_numpy(dtype=float), nan=0.0, posinf=0.0,
                      neginf=0.0)
    return x, labels, [str(c) for c in numeric.columns]


def _class_weights(labels: Sequence[int]) -> Dict[str, float]:
    """The ``class_weight="balanced"`` weight of each class in ``labels``."""
    values, counts = np.unique(np.asarray(labels, dtype=object).astype(str),
                               return_counts=True)
    total, k = float(counts.sum()), float(len(counts))
    return {str(v): (total / (k * float(n)) if n else 0.0)
            for v, n in zip(values, counts)}


def _cross_validated_scorecard(x: np.ndarray, labels: Sequence[int], *,
                               model_type: str = "gradient_boosting",
                               seed: int = 0, folds: int = 5
                               ) -> Dict[str, object]:
    """Score the Suggest model on the annotator's own labels, by folds.

    Every labelled crop is predicted by a model that did not see it
    (stratified ``folds``-fold cross-validation), so the scorecard says how
    the suggestions would have fared on crops the annotator already knows.
    The reference row is a majority-class baseline: a "model" that suggests
    the largest class for every crop. A scorecard that does not beat it says
    the model has learned nothing.

    :param x: the feature matrix, one row per label.
    :param labels: one class value per row.
    :param model_type: the estimator name.
    :param seed: makes the folds and fits reproducible.
    :param folds: the most folds to use; fewer when a class is small.
    :returns: ``classes``, per-class ``precision``, ``recall``, ``f1`` and
        ``support``, ``accuracy``, ``balanced_accuracy``, ``f1_macro``, the
        baseline's ``baseline_class``, ``baseline_accuracy`` and
        ``baseline_f1_macro``, the ``confusion`` matrix (rows true, columns
        predicted), the out-of-fold probabilities ``oof`` with the true
        class index ``truth``, ``folds`` and a ``note``; on too few labels
        only ``classes``, ``support`` and ``note``.
    """
    from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_recall_fscore_support)
    from sklearn.model_selection import StratifiedKFold

    from .active_learning import (_build_round_model, _few_threads,
                                  _predict_proba)

    classes = sorted({v for v in labels}, key=lambda v: (str(type(v)), v))
    index = {c: i for i, c in enumerate(classes)}
    y = np.asarray([index[v] for v in labels], dtype=int)
    support = [int(np.sum(y == i)) for i in range(len(classes))]
    card: Dict[str, object] = {"classes": classes, "support": support,
                               "n": int(len(y))}
    smallest = min(support) if support else 0
    if len(classes) < 2 or smallest < 2:
        card["note"] = ("too few labels to cross-validate: every class needs "
                        "at least two")
        return card
    k = int(max(2, min(int(folds), smallest)))
    splitter = StratifiedKFold(n_splits=k, shuffle=True,
                               random_state=int(seed))
    oof = np.zeros((len(y), len(classes)), dtype=float)
    with _few_threads(len(y)):
        for train, test in splitter.split(x, y):
            model = _build_round_model(model_type, int(seed), len(classes),
                                       n_samples=len(train))
            model.fit(x[train], y[train])
            oof[test] = _predict_proba(model, x[test], len(classes))
    predicted = oof.argmax(axis=1)
    labels_idx = list(range(len(classes)))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, labels=labels_idx, zero_division=0)
    majority = int(np.argmax(support))
    baseline = np.full(len(y), majority)
    card.update({
        "precision": [float(v) for v in precision],
        "recall": [float(v) for v in recall],
        "f1": [float(v) for v in f1],
        "accuracy": float(np.mean(predicted == y)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1_macro": float(f1_score(y, predicted, labels=labels_idx,
                                   average="macro", zero_division=0)),
        "baseline_class": classes[majority],
        "baseline_accuracy": float(np.mean(baseline == y)),
        "baseline_balanced_accuracy": float(
            balanced_accuracy_score(y, baseline)),
        "baseline_f1_macro": float(f1_score(y, baseline, labels=labels_idx,
                                            average="macro",
                                            zero_division=0)),
        "confusion": confusion_matrix(y, predicted,
                                      labels=labels_idx).tolist(),
        "oof": oof, "truth": y, "folds": k, "note": "",
    })
    return card


def _flat_probabilities(frame: pd.DataFrame, classes: Sequence[int]) -> bool:
    """Whether every crop got the same probabilities, a model that learned nothing.

    :param frame: rows from :func:`suggest_from_scores`.
    :param classes: the class values.
    :returns: True when no ``p_<class>`` column varies across crops.
    """
    cols = [c for c in _probability_columns(classes) if c in frame.columns]
    if frame is None or len(frame) < 2 or not cols:
        return False
    spread = frame[cols].to_numpy(dtype=float).std(axis=0)
    return bool(np.all(spread < 1e-9))

