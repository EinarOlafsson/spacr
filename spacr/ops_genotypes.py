"""New genotypes for a finished OPS project, decoded again from its sequencing tiles (item 1276).

``spacr ops revote-genotypes <run> --from-tiles`` decodes finished wells again
with other call settings and replaces what depends on the guide calls, and
nothing else. Masks, stitching, registration, links, ownership, object keys,
measurements and crops are read, never written.

A WELL. The decode of a run (:func:`spacr.ops_engine._decode`) writes into
``<run>/genotype_new/<well>/`` instead of the run. When it is complete and
checked (:func:`_check_new`) the new store parts are written beside the old
ones and registered in one catalog transaction: ``ops_barcodes`` and the
genotype and ``mitotic`` columns of the phenotype tables. The files that
cannot be part of a transaction (call files, reports, field caches, the
field-rate table) follow. ``state.json`` says how far a well is:

* no ``state.json``: the decode did not end; it starts again;
* ``decoded``: the new decode is held and checked, the run is as it was;
* ``replacing``: a stop here is finished by the same command. When the
  catalog holds the new parts the files that are left are moved; otherwise
  the replacement starts again from the held decode. Until then
  :func:`spacr.ops_engine.run_ops` refuses the well.

A PLATE. ``genotype_new/plate.json`` lists the wells whose plate tables are
still the old ones. The command that replaces the last well of the plate makes
them again: decode QC, aggregate, the mitotic calls against the scale the
aggregate gives, comparison and report.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .checkpoint import _atomic_json
from .project_layout import reports_dir as _reports_dir
from .project_layout import run_file as _run_file
from .store_inf_repair import _read_json

__all__ = ["replace_from_tiles"]

#: The folder of a run that holds new decodes until they replace the old ones.
NEW = "genotype_new"

#: The settings a new decode changes; the run record gets both values.
CHANGED = ("ops_call_rule", "ops_read_edge_margin")

#: The table phases that need new plate tables before they may run.
_AFTER_PLATE = ("ph_tables", "report")


def _refuse(text: str, **values) -> None:
    """Raise :class:`spacr.ops_run_infra.GenotypeRevoteError` with ``text`` translated."""
    from .ops_run_infra import _refuse_revote

    _refuse_revote(text, **values)


def _new_folder(destination: str, well: str) -> str:
    """Where the new decode of a well is held."""
    return os.path.join(destination, NEW, str(well))


def _write_state(folder: str, state: Mapping[str, Any]) -> None:
    """Write ``state.json`` of a held decode whole or not at all."""
    _atomic_json(os.path.join(folder, "state.json"), state, indent=1, sort_keys=False,
                 default=str, normalize=False, ensure_ascii=True, newline=False,
                 sync_directory=True)


def _state(destination: str, well: str) -> Optional[Dict[str, Any]]:
    """The state of a held decode, or None."""
    return _read_json(os.path.join(_new_folder(destination, well), "state.json"))


def _pending_path(destination: str) -> str:
    """The list of wells whose plate tables are still made from the old genotypes."""
    return os.path.join(destination, NEW, "plate.json")


def _refuse_unfinished(destination: str, phases: Sequence[str],
                       wells: Optional[Sequence[str]]) -> None:
    """Refuse a run on a well whose genotypes are half replaced, or tables from old plate tables.

    :raises spacr.ops_run_infra.GenotypeRevoteError: naming the command that finishes it.
    """
    root = os.path.join(destination, NEW)
    if not os.path.isdir(root):
        return
    asked = None if wells is None else {str(w).upper() for w in wells}
    for well in sorted(os.listdir(root)):
        if asked is not None and well.upper() not in asked:
            continue
        if (_state(destination, well) or {}).get("stage") == "replacing":
            _refuse("{well}: the replacement of its genotypes was stopped; run the same "
                    "spacr ops revote-genotypes command on {path} again to finish it",
                    well=well, path=destination)
    pending = _read_json(_pending_path(destination))
    late = [p for p in phases if p in _AFTER_PLATE]
    if pending and late and "aggregate" not in phases:
        _refuse("{path}: the plate tables are still made from the earlier genotypes of {wells}, "
                "and {phases} would write those again; run the same spacr ops revote-genotypes "
                "command to make them", path=destination,
                wells=", ".join(sorted(pending["wells"])), phases=", ".join(late))


@contextlib.contextmanager
def _well_locks(project: str, wells: Sequence[str]) -> Iterator[None]:
    """Hold each well of a store for one change of its genotypes; refuse one that is held."""
    from . import store

    with contextlib.ExitStack() as held:
        for well in sorted(set(wells)):
            lock = store._register_lock(project, 0.0, name=f".spacr-genotype-{well}.lock")
            try:
                held.enter_context(lock)
            except store._StoreBusy:
                _refuse("{well}: another process replaces its genotypes", well=well)
        yield


@contextlib.contextmanager
def _unsealed(destination: str, project: str) -> Iterator[None]:
    """The store as parts while the block runs; sealed again by the last process that leaves.

    A sealed store would otherwise be sealed and unsealed by every process
    that works on a well of it.
    """
    from . import ops_engine as engine
    from .project_layout import _alone, in_use
    from .store_seal import _was_sealed, seal

    with in_use(destination):
        sealed = _was_sealed(project)
        try:
            engine._unseal_store(project)
            yield
        finally:
            if sealed:
                with _alone(destination) as alone:
                    if alone:
                        seal(project)


# --------------------------------------------------------------------------
# what a well needs before it is decoded
# --------------------------------------------------------------------------

def _tile_index(destination: Optional[str], settings: Mapping[str, Any], well: str):
    """``cycle -> site -> channel -> path`` of a well's sequencing tiles.

    :param destination: the run folder, which keeps the index; None walks the
        tiles and keeps nothing.
    """
    from . import ops_engine as engine

    root = settings.get("genotype_source")
    if not root or not os.path.isdir(str(root)):
        _refuse("{well}: the sequencing tiles are needed and genotype_source {path} is not there",
                well=well, path=root)
    index = engine._cached_tile_index(destination, str(root), "cycled")
    if well not in index:
        _refuse("{well}: no sequencing tile of the well is under {path}", well=well, path=root)
    return index[well]


def _missing_tiles(db: str, plate: str, well: str, tiles, earlier, settings) -> List[str]:
    """``field/cycle`` of the tiles the earlier decode read and that are not there now."""
    from . import ops_engine as engine

    placed, _shape = engine._placements(db, plate, well)
    decode = earlier.get("decode") or {}
    known = {(int(site), int(c)) for site, cycles in (decode.get("cycles_missing") or {}).items()
             for c in cycles}
    out_before = {int(s) for s in decode.get("skipped") or {}}
    channels = engine._base_channels(settings)
    out = []
    for cycle in earlier.get("cycles") or sorted(tiles):
        for site in sorted(placed):
            if (int(site), int(cycle)) in known or int(site) in out_before:
                continue
            found = engine._plane_sources((tiles.get(int(cycle)) or {}).get(site, {}))
            if any(not (found.get(c) and os.path.isfile(found[c][0])) for c in channels):
                out.append(f"{site}/{cycle}")
    return out


def _has_phenotype(destination: str, project: str, plate: str, well: str) -> bool:
    """Whether the well has phenotype cells: a cell table of the run, or rows in the store."""
    from . import ops_engine as engine
    from .ops_run_infra import _stored_genotypes

    return (os.path.isfile(engine._ph_cells_path(destination, well))
            or bool(_stored_genotypes(project, plate, well)))


def _check_well(destination: str, db: str, project: str, plate: str, well: str,
                settings: Mapping[str, Any], keep_index: bool = True) -> Dict[str, Any]:
    """Refuse a well whose masks, links, ownership or tiles are missing or would be made again.

    :returns: ``tiles``, ``earlier`` (the well report) and ``phenotype``.
    :raises spacr.ops_run_infra.GenotypeRevoteError: naming what is missing.
    """
    from . import ops_engine as engine
    from .ops_store import row_count

    earlier = engine._revote_report_json(destination, well)
    for table, phase in (("ops_geometry", "stitch"), ("ops_objects", "objects"),
                         ("ops_barcodes", "decode")):
        rows = engine._well_rows(db, table, plate, well)
        if rows is None or rows.empty:
            _refuse("{well}: no {table} rows; the {phase} phase has not run for it",
                    well=well, table=table, phase=phase)
    try:
        engine._check_objects_weights(settings, db, plate, destination, well, ["decode"])
    except ValueError as error:
        _refuse("{well}: its stored masks cannot be used: {why}", well=well, why=error)
    if (engine._sbs_cell_options(settings) is not None
            and engine._well_rows(db, engine._SBS_CELLS_TABLE, plate, well) is None):
        _refuse(engine._no_stored_sbs_cells(well))
    phenotype = _has_phenotype(destination, project, plate, well)
    if phenotype:
        links = (engine._well_rows(db, "ops_merge", plate, well)
                 if row_count(db, "ops_merge") is not None else None)
        if links is None or links.empty:
            _refuse("{well}: no ops_merge rows; its cells are not linked to nuclei, and links are "
                    "not made here. Run the merge phase first", well=well)
        if not engine._ph_cell_parts(destination, well):
            _refuse("{well}: its phenotype cell table is not in {path}; the mitotic calls need it",
                    well=well, path=destination)
        if engine._ph_uses_cross_field_table(settings):
            try:
                engine._ph_require_cross_field_table(destination, well, settings)
                again = engine._ph_check_cross_field_table(destination, well, settings).get("rebuild")
            except ValueError as error:
                _refuse("{well}: its ownership table cannot be used: {why}", well=well, why=error)
            if again:
                _refuse("{well}: its ownership table was made with other settings or lacks cells, "
                        "so it would be made again; that is not done here", well=well)
    tiles = _tile_index(destination if keep_index else None, settings, well)
    lost = _missing_tiles(db, plate, well, tiles, earlier, settings)
    if lost:
        _refuse("{well}: {count} sequencing tiles the earlier decode read are not under {path} "
                "(field/cycle {names})", well=well, count=len(lost),
                path=settings.get("genotype_source"), names=", ".join(lost[:10]))
    return {"tiles": tiles, "earlier": earlier, "phenotype": phenotype}


# --------------------------------------------------------------------------
# the decode of a well into its held folder
# --------------------------------------------------------------------------

def _decode_into(folder: str, db: str, plate: str, well: str, settings: Mapping[str, Any],
                 library, checked: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Decode a well from its tiles as a run does, everything written to ``folder``.

    :returns: ``(held db, decode report)``.
    """
    from . import ops_engine as engine

    into = os.path.join(folder, "measurements.db")
    os.makedirs(folder, exist_ok=True)
    tiles = checked["tiles"]
    reference = checked["earlier"].get("reference_cycle")
    if reference is None:
        reference = next(c for c in sorted(tiles) if any(
            engine._NUCLEAR in engine._plane_sources(files) for files in tiles[c].values()))
    held: Dict[str, Any] = {"into": into}
    with engine._run_with_raw_exclusions():
        engine._publish_raw_exclusions(
            engine._raw_exclusions({well: tiles}, [well], "genotype_source"))
        engine._publish_raw_exclusions(
            engine._declared_exclusions(settings, plate, {"sbs": {well: tiles}}))
        engine._decode(db, plate, well, tiles, int(reference), settings,
                       bool(settings.get("ops_gpu", True)), engine._load_library(library),
                       cells_stored=True, held=held)
        if "store" not in held:
            _refuse("{well}: these settings do not run the decode rules (ops_decode_preset "
                    "'rule_a_s2', ops_cell_rule 'mapped' and a guide library)", well=well)
        report = held["store"]()
    return into, json.loads(json.dumps(report, default=str))


def _check_new(db: str, into: str, plate: str, well: str, wanted: Mapping[str, Any],
               report: Mapping[str, Any], earlier: Mapping[str, Any]) -> None:
    """Refuse a new decode that is not whole: fields, cycles, rows or settings.

    :param db: the database of the run.
    :param into: the held database.
    :param wanted: the settings asked for.
    :param report: the new decode report.
    :param earlier: the earlier decode report.
    :raises spacr.ops_run_infra.GenotypeRevoteError: naming the first difference.
    """
    from . import ops_engine as engine
    from .ops_decode import CALL_RULES
    from .tabular import read_table

    before, now = earlier.get("skipped") or {}, report.get("skipped") or {}
    gone = sorted(set(now) - set(before), key=int)
    if gone:
        _refuse("{well}: {count} fields the earlier decode read were not decoded now: {names}",
                well=well, count=len(gone), names=", ".join(f"{s} ({now[s]})" for s in gone[:5]))
    old_cycles, new_cycles = earlier.get("cycles_missing") or {}, report.get("cycles_missing") or {}
    gone = sorted((s for s, cycles in new_cycles.items()
                   if set(cycles) - set(old_cycles.get(s) or ())), key=int)
    if gone:
        _refuse("{well}: fields {names} lack sequencing cycles that the earlier decode read",
                well=well, names=", ".join(gone[:10]))
    if earlier.get("fields") and int(report["fields"]) != int(earlier["fields"]):
        _refuse("{well}: {now} fields were decoded and the earlier decode had {before}",
                well=well, now=report["fields"], before=earlier["fields"])
    used = {"ops_call_rule": (report.get("decode_rules") or {}).get("call_rule", CALL_RULES[0]),
            "ops_read_edge_margin": report.get("read_edge_margin")}
    for key in CHANGED:
        if used[key] != wanted[key]:
            _refuse("{well}: the new decode used {key} {used} and not {wanted}",
                    well=well, key=key, used=used[key], wanted=wanted[key])
    rows = engine._well_rows(into, "ops_barcodes", plate, well)
    calls = read_table(os.path.join(_reports_dir(os.path.dirname(into)), "ops_decode",
                                    f"calls_{well}.parquet"), canonicalise=False, report=None)
    count = 0 if rows is None else len(rows)
    known = set(engine._well_rows(db, "ops_objects", plate, well)["object_id"].astype(np.int64))
    ids = set() if rows is None else set(rows["object_id"].astype(np.int64))
    listed = set(calls.loc[~calls["is_decoy"].astype(bool), "object_id"].astype(np.int64))
    if count != int(report["ops_barcodes_rows"]) or len(ids) != count or ids - known or ids - listed:
        _refuse("{well}: the rows of the new decode do not agree: {rows} rows, {reported} reported, "
                "{ids} nuclei, {unknown} not in ops_objects, {unlisted} without a call record",
                well=well, rows=count, reported=report["ops_barcodes_rows"], ids=len(ids),
                unknown=len(ids - known), unlisted=len(ids - listed))


def _decode_key(settings: Mapping[str, Any], library, tiles) -> str:
    """A digest of what a decode of a well depends on: settings, library, tiles and code."""
    from . import ops_engine as engine

    skip = {"n_workers", "ops_gpu", "ops_phases", "ops_ph_phases"}
    files = sorted((path, os.path.getsize(path)) for sites in tiles.values()
                   for found in sites.values() for path in found.values() if os.path.isfile(path))
    plain = {str(k): v for k, v in settings.items() if k not in skip}
    text = json.dumps([plain, engine._load_library(library), files, engine.code_stamp()],
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _held_decode(destination: str, db: str, plate: str, well: str, wanted, library, checked,
                 run_with: Mapping[str, Any]) -> Dict[str, Any]:
    """The complete new decode of a well: the one held for these settings, else a new one."""
    from . import ops_engine as engine

    folder = _new_folder(destination, well)
    key = _decode_key(wanted, library, checked["tiles"])
    state = _state(destination, well)
    if state and state["stage"] == "replacing":
        other = {k: v[1] for k, v in state["changed"].items() if v[1] != wanted[k]}
        if other:
            _refuse("{well}: a replacement with {settings} was stopped; finish it with those "
                    "settings first", well=well,
                    settings=", ".join(f"{k} {v}" for k, v in other.items()))
        return state
    if state and state["key"] == key:
        engine._say(f"{well}: the new decode held in {folder} is complete and is used")
        return state
    if os.path.isdir(folder):
        shutil.rmtree(folder)
    started = time.perf_counter()
    into, report = _decode_into(folder, db, plate, well, {**wanted, **run_with}, library, checked)
    _check_new(db, into, plate, well, wanted, report, checked["earlier"].get("decode") or {})
    state = {"stage": "decoded", "key": key, "plate": plate, "well": well,
             "report": report, "seconds": round(time.perf_counter() - started, 1)}
    _write_state(folder, state)
    return state


# --------------------------------------------------------------------------
# what follows from the new calls of a well
# --------------------------------------------------------------------------

def _new_field_rates(destination: str, db: str, into: str, plate: str, well: str,
                     settings: Mapping[str, Any], tiles) -> Optional[Dict[str, Any]]:
    """Write the well's field-rate table with new genotype rates to the held folder.

    The rates count every candidate link, which the run does not keep, so
    the alignment is worked out again and compared with the stored link
    columns. Those stay as they are. No link is written. Where the
    alignment does not give the stored links, the genotype columns are left
    empty rather than wrong.

    :returns: the ``field_rates`` block for the well report, or None when the
        run has no such table.
    """
    import pandas as pd

    from . import ops_engine as engine

    name = f"ops_field_rates_{well}.parquet"
    path = _run_file(destination, name)
    if not os.path.isfile(path):
        return None
    folder = os.path.dirname(into)
    stored = pd.read_parquet(path)
    columns = ["genotyped", "genotype_rate", "genotype_rate_outlier"]
    try:
        cells = engine._ph_read_cell_parts(engine._ph_cell_parts(destination, well), [
            "site", "label", "centroid_row", "centroid_col"])
        placed = engine._well_rows(db, "ops_phenotype", plate, well)
        objects = engine._well_rows(db, "ops_objects", plate, well)
        aligned = engine._ph_align_fields(
            db, plate, well, settings, cells, placed,
            objects[["centroid_y", "centroid_x"]].to_numpy(float),
            objects["object_id"].to_numpy(np.int64), False,
            stage_files=engine._merge_stage_files(tiles, None))
        check = engine._ph_field_check(
            plate, well, cells, aligned["frame"], aligned["refined_rows"], placed,
            aligned["target"], aligned["by_site"], aligned["threshold"])
        block = engine._ph_write_field_rates(into, plate, well, settings, folder, check,
                                             aligned["frame"], placed)
        made = pd.read_parquet(_run_file(folder, name)).set_index("site").reindex(stored["site"])
        why = (None if np.array_equal(made["linked"].to_numpy(float), stored["linked"].to_numpy(float))
               else "the alignment does not give the stored links")
    except (ValueError, KeyError) as error:
        made, block, why = None, {}, str(error)
    for column in columns:
        if why is None:
            stored[column] = made[column].to_numpy()
        elif column == "genotype_rate_outlier":
            stored[column] = False
        else:
            stored[column] = pd.array([pd.NA] * len(stored), dtype="Int64") \
                if column == "genotyped" else np.nan
    engine._ph_write_root("ops_field_rates", stored[list(engine._PH_FIELD_RATE_COLUMNS)],
                          _run_file(folder, name), engine._PH_FIELD_RATE_COLUMNS)
    if why is not None:
        engine._say(f"{well}: the genotype rates per field are left empty: {why}")
        return {"genotype_rates_skipped": why}
    return {k: v for k, v in block.items() if k.startswith("genotype_rate")
            or k == "fields_without_genotype"}


def _mitotic(destination: str, db: str, plate: str, well: str, settings: Mapping[str, Any],
             genotype, scale_into: Optional[str] = None) -> Tuple[Any, Dict[str, Any]]:
    """The mitotic call of every cell of a well: ``(calls by (site, label), note)``.

    :param genotype: the genotyped cells, whose features give the scale.
    :param scale_into: the folder a new scale goes to; None reads the scale
        of the run, which the aggregate has just made.
    """
    import pandas as pd

    from . import ops_engine as engine

    parts = engine._ph_cell_parts(destination, well)
    cells = engine._ph_read_cell_parts(parts, ["site", "label"])
    sites, labels = (cells[c].to_numpy(np.int64) for c in ("site", "label"))
    owned = engine._ph_owned_cells(destination, well, cells, settings)
    calls, note = engine._ph_well_mitotic(db, plate, well, destination, settings, genotype, parts,
                                          sites, labels, owned, scale_into=scale_into)
    return pd.Series(calls, index=pd.MultiIndex.from_arrays([sites, labels])), note


def _mitotic_column(keys, calls) -> List[Optional[int]]:
    """``mitotic`` of the rows of a store part, by field and label."""
    import pandas as pd

    from .ops_run_infra import _refuse_revote

    sites = np.asarray([int(str(f)[1:]) for f in keys["fieldID"]], np.int64)
    at = calls.index.get_indexer(pd.MultiIndex.from_arrays(
        [sites, keys["object_label"].to_numpy(np.int64)]))
    if (at < 0).any():
        _refuse_revote("{count} stored cells are not in the phenotype cell table",
                       count=int((at < 0).sum()))
    return [None if np.isnan(v) else int(v) for v in calls.to_numpy()[at]]


def _run_row(project: str, plate: str, well: str, changed: Mapping[str, Any],
             note: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``spacr_runs`` row of new genotype columns: the settings of the parts they go into, changed."""
    from . import ops_engine as engine
    from . import store

    conn = store._connect(os.path.join(project, store.CATALOG), read_only=True)
    try:
        found = conn.execute(
            "SELECT r.settings FROM spacr_files f JOIN spacr_runs r USING (run_id) WHERE "
            "f.table_name = 'cell' AND f.plate = ? AND f.well = ? LIMIT 1", [plate, well]).fetchone()
    finally:
        conn.close()
    settings = {**(json.loads(found[0]) if found and found[0] else {}), **changed}
    text = json.dumps([settings, plate, well, time.time()], sort_keys=True, default=str)
    run_id = "genotypes-" + hashlib.sha256(text.encode()).hexdigest()[:24]
    return {"run_id": run_id, "settings": engine._ph_mitotic_stamp(settings, {well: note}, run_id)}


# --------------------------------------------------------------------------
# the replacement of a well
# --------------------------------------------------------------------------

def _live_files(destination: str, db: str, plate: str, well: str) -> List[str]:
    """The files of a well and its plate that a replacement writes."""
    from . import ops_engine as engine
    from .ops_decode import results_folder
    from .ops_run_infra import _revote_files

    folder = results_folder(db)
    mine = [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if f"_{well}." in n]
    return list(dict.fromkeys([
        *_revote_files(destination, db, plate, well), *mine,
        os.path.join(folder, f"decode_thresholds_{plate}.csv"),
        _run_file(destination, f"ops_field_rates_{well}.parquet"),
        engine._ph_mitotic_scale_path(destination, well)]))


def _back_up(destination: str, db: str, project: str, plate: str, well: str,
             stamp: str) -> Tuple[str, Dict[str, Any]]:
    """Copy the genotype of a well to ``genotype_backup_<stamp>/<well>``.

    :returns: ``(folder, stored)``: the genotype rows per store table.
    """
    from . import ops_engine as engine
    from .ops_run_infra import _stored_genotypes
    from .tabular import _write_parquet

    folder = os.path.join(destination, f"genotype_backup_{stamp}", well)
    os.makedirs(folder, exist_ok=True)
    for path in _live_files(destination, db, plate, well):
        if os.path.isfile(path):
            shutil.copy2(path, os.path.join(folder, os.path.basename(path)))
    _write_parquet(engine._well_rows(db, "ops_barcodes", plate, well),
                   os.path.join(folder, "ops_barcodes.parquet"), canonicalise=False)
    stored = _stored_genotypes(project, plate, well, mitotic=True)
    for table, frame in stored.items():
        _write_parquet(frame, os.path.join(folder, f"{table}_genotype.parquet"),
                       canonicalise=False)
    return folder, stored


def _swap_folder(new: str, live: str, backup: str, made: bool) -> None:
    """Move ``live`` to ``backup`` and ``new`` to ``live``; safe to repeat after a stop.

    :param made: whether the new decode wrote ``new``; without it an earlier
        ``live``, which holds the old evidence, is only moved away.
    """
    if made and not os.path.isdir(new):
        return
    if os.path.isdir(live) and not os.path.isdir(backup):
        os.makedirs(os.path.dirname(backup), exist_ok=True)
        os.replace(live, backup)
    if made:
        root, held_root = os.path.dirname(live), os.path.dirname(new)
        os.makedirs(root, exist_ok=True)
        for name in ("zarr.json",):
            if (os.path.isfile(os.path.join(held_root, name))
                    and not os.path.isfile(os.path.join(root, name))):
                shutil.copy2(os.path.join(held_root, name), os.path.join(root, name))
        os.replace(new, live)


def _registered(project: str, path: str) -> bool:
    """Whether the catalog holds the part at ``path``."""
    from . import store

    return path in store._registered_paths(project)


def _replace_well(destination: str, db: str, project: str, plate: str, well: str, state,
                  settings, wanted, library, tiles, phenotype: bool) -> Dict[str, Any]:
    """Put the held decode of a well in the place of its old one.

    Everything is worked out and written beside the old state first. The
    store changes in one transaction; the files follow. A stop before the
    transaction leaves the old state, one after it is finished by the next
    call.

    :returns: ``backup``, ``tables``, ``mitotic`` and the counts of changed calls.
    """
    import pandas as pd

    from . import ops_engine as engine
    from . import store
    from .ops_run_infra import (GENOTYPE_COLUMNS, _genotype_columns, _genotypes_by_nucleus,
                                _revote_changes)
    from .ops_store import _adopt_legacy, _write_part

    folder = _new_folder(destination, well)
    into = os.path.join(folder, "measurements.db")
    if state["stage"] == "replacing" and _registered(project, state["part"]):
        engine._say(f"{well}: finishing a replacement that was stopped")
        return _replace_files(destination, db, plate, well, state, wanted, library)
    stamp = state.get("stamp") or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    backup, stored = _back_up(destination, db, project, plate, well, stamp)
    before = engine._well_rows(db, "ops_barcodes", plate, well)
    barcodes = engine._well_rows(into, "ops_barcodes", plate, well)
    if barcodes is None:
        barcodes = before.iloc[:0]
    counts = _revote_changes(before, barcodes)
    rates = note = calls = genotypes = None
    columns = list(GENOTYPE_COLUMNS)
    if phenotype:
        rates = _new_field_rates(destination, db, into, plate, well, wanted, tiles)
        design = wanted.get("ops_design")
        genotypes = (_genotypes_by_nucleus(into, plate, well, wanted, barcodes)
                     if design and os.path.isfile(str(design)) else
                     pd.DataFrame(columns=["sgRNA", "gene", "call_source"]))
        links = engine._ph_merge_links(db, plate, [well], destination, wanted)
        calls, note = _mitotic(destination, db, plate, well, wanted,
                               engine._ph_link_genotypes(into, plate, [well], links, wanted),
                               scale_into=folder)
        columns.append("mitotic")
    rule = engine._ph_genotype_rule(wanted)

    def values(_part, keys):
        """The new key columns of a part, from the nucleus and the cell of each row."""
        return {**_genotype_columns(keys["object_id"], genotypes, rule),
                "mitotic": _mitotic_column(keys, calls)}

    changed = {key: [settings.get(key), wanted[key]] for key in CHANGED}
    state = {**state, "stage": "replacing", "stamp": stamp, "backup": backup, "counts": counts,
             "changed": changed, "rates": rates, "mitotic_note": note,
             "stored": {t: int(len(f)) for t, f in stored.items()}}
    run = (_run_row(project, plate, well, {k: wanted[k] for k in CHANGED}, note or {})
           if stored else None)
    _adopt_legacy(db, "ops_barcodes")
    with engine._barcodes_lock(db), store._written_together():
        part = _write_part(project, "ops_barcodes", barcodes, plate, well, manifest=True)
        state["part"] = part["files"][0]["path"]

        def begin() -> None:
            """All parts are written and checked: from here a stop is finished by the next call."""
            _mark_pending(destination, plate, well, state)
            _write_state(folder, state)

        try:
            out = store.replace_key_columns(
                project, columns, values, tables=list(stored), plate=plate, wells=[well], run=run,
                also=[part], ready=begin)
        except BaseException:
            _undo(project, folder, state, part)
            raise
        state["tables"] = out["parts"]
        _write_state(folder, state)
    return _replace_files(destination, db, plate, well, state, wanted, library)


def _undo(project: str, folder: str, state: Mapping[str, Any], part: Mapping[str, Any]) -> None:
    """Leave the old state after a failure before the store changed; the held decode stays."""
    from . import store

    if _registered(project, part["files"][0]["path"]):
        return
    with store._register_lock(project):
        store._rollback_pending(project, [(os.path.join(
            project, store._PENDING, f"{part['uuid']}.json"), part)], "replacing genotypes failed")
    _write_state(folder, {**{k: v for k, v in state.items() if k != "part"}, "stage": "decoded"})


def _moved(value: Any, places: Sequence[Tuple[str, str]]) -> Any:
    """``value`` with every path below a held folder written as its place in the run."""
    if isinstance(value, str):
        for held, live in places:
            if value == held or value.startswith(held + os.sep):
                return live + value[len(held):]
        return value
    if isinstance(value, Mapping):
        return {k: _moved(v, places) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_moved(v, places) for v in value]
    return value


def _replace_files(destination: str, db: str, plate: str, well: str, state,
                   wanted, library) -> Dict[str, Any]:
    """Move the files of a held decode into the run, once the store holds its parts; repeatable."""
    from . import ops_engine as engine
    from .ops_decode import (_decoy_multiplicity, _merge_threshold_rows, _write_plate_fdr,
                             results_folder)
    from .ops_field_cache import _group_dir
    from .ops_run_infra import _paths
    from .tabular import read_table

    folder = _new_folder(destination, well)
    backup, run = state["backup"], os.path.dirname(os.path.abspath(db))
    held, live = os.path.join(_reports_dir(folder), "ops_decode"), results_folder(db)
    plate_files = (f"decode_fdr_{plate}.json", f"decode_thresholds_{plate}.csv")
    with engine._barcodes_lock(db):
        for name in sorted(os.listdir(held)) if os.path.isdir(held) else ():
            if not name.startswith(".") and name not in plate_files:
                os.replace(os.path.join(held, name), os.path.join(live, name))
    rows = os.path.join(held, plate_files[1])
    if os.path.isfile(rows):
        _merge_threshold_rows(live, plate, read_table(
            rows, canonicalise=False, report=None).to_dict("records"))
    used = state["report"]["decode_rules"]
    _write_plate_fdr(live, plate, _decoy_multiplicity(used), float(used["fdr_scale"]))
    cache, looks = (tuple(os.path.join(root, well, name) for root in (folder, run))
                    for name in ("decode_cache", "decode_diagnostics"))
    new_cache, live_cache = (_group_dir(path) for path in cache)
    _swap_folder(new_cache, live_cache, os.path.join(backup, os.path.basename(cache[0])),
                 bool(state["report"].get("field_cache")))
    _swap_folder(*cache, os.path.join(backup, "decode_cache_files"), False)
    _swap_folder(*looks, os.path.join(backup, "decode_diagnostics"), True)
    for name in (f"ops_field_rates_{well}.parquet", f"ops_mitotic_scale_{well}.parquet"):
        path = _run_file(folder, name)
        if os.path.isfile(path):
            os.replace(path, _run_file(destination, name))
    places = [(held, live), (os.path.dirname(new_cache), os.path.dirname(live_cache)), (folder, run)]
    _record(destination, plate, well, state, _moved(state["report"], places), wanted, library)
    out = {key: state.get(key) for key in ("backup", "tables", "stored", "mitotic_note")}
    out.update(state["counts"], seconds=state.get("seconds"), field_rates=state.get("rates"),
               report=_paths(destination, well)["report"])
    shutil.rmtree(folder)
    return out


def _record(destination: str, plate: str, well: str, state, report, wanted, library) -> None:
    """Write the new decode into the well report and the run record, once per replacement."""
    from . import ops_engine as engine
    from .ops_run_infra import _paths

    earlier = engine._revote_report_json(destination, well)
    entry = {"time": state["stamp"], "call_rule": wanted["ops_call_rule"],
             "read_edge_margin": wanted["ops_read_edge_margin"], "from_tiles": True,
             "code_stamp": engine.code_stamp(), "backup": state["backup"]}
    done = earlier.get("genotype_revotes") or []
    merge = earlier.get("merge")
    if merge and state.get("rates"):
        merge = {**merge, "field_rates": {**(merge.get("field_rates") or {}), **state["rates"]}}
    engine._write_well_report(_paths(destination, well)["report"], {
        **earlier, "decode": report, **({"merge": merge} if merge else {}),
        "genotype_revotes": [*(e for e in done if e.get("time") != state["stamp"]), entry]},
        merge=False)
    record = engine.read_run_record(destination) or {}
    if any(e.get("time") == state["stamp"] and e.get("well") == well
           for e in record.get("genotypes") or ()):
        return
    engine._write_run_record(destination, wanted, ["decode"], [well], library)
    _note(destination, {"time": state["stamp"], "plate": plate, "well": well,
                        "changed_settings": state["changed"], "calls": state["counts"],
                        "code_stamp": engine.code_stamp(), "backup": state["backup"]})


def _note(destination: str, entry: Mapping[str, Any]) -> None:
    """Add an entry to ``genotypes`` in ``ops_run_record.json``, or complete the one of its well."""
    from . import ops_engine as engine

    path = _run_file(destination, engine.RUN_RECORD)
    with engine._file_lock(path):
        record = engine.read_run_record(destination) or {}
        held = record.setdefault("genotypes", [])
        same = next((e for e in held if e.get("time") == entry["time"]
                     and e.get("well") == entry.get("well")), None)
        if same is None:
            held.append(dict(entry))
        else:
            same.update(entry)
        _atomic_json(path, record, indent=1, sort_keys=False, default=str, normalize=False,
                     ensure_ascii=True, newline=False)


def _mark_pending(destination: str, plate: str, well: str, state) -> None:
    """List a well whose plate tables have to be made again."""
    from . import ops_engine as engine

    path = _pending_path(destination)
    with engine._file_lock(path):
        held = _read_json(path) or {"plate": plate, "wells": {}}
        held["wells"][well] = {"backup": state["backup"], "time": state["stamp"]}
        _atomic_json(path, held, indent=1, sort_keys=True, normalize=False, ensure_ascii=True,
                     newline=False)


# --------------------------------------------------------------------------
# the plate tables
# --------------------------------------------------------------------------

def _is_new(destination: str, well: str, wanted: Mapping[str, Any]) -> bool:
    """Whether the stored calls of a well were made with the settings asked for."""
    from . import ops_engine as engine
    from .ops_decode import CALL_RULES

    decode = engine._revote_report_json(destination, well).get("decode") or {}
    return (decode.get("read_edge_margin") == wanted["ops_read_edge_margin"]
            and (decode.get("decode_rules") or {}).get("call_rule", CALL_RULES[0])
            == wanted["ops_call_rule"])


def _back_up_plate(destination: str, db: str, plate: str, folder: str) -> List[str]:
    """Copy the pooled tables and files of a plate to ``folder``; the store tables it copied."""
    import glob

    from . import ops_store, store
    from .tabular import _write_parquet

    os.makedirs(folder, exist_ok=True)
    project = ops_store._store_project(db)
    with store.open(project) as opened:
        names = [f"ops_{t}" for t in opened.tables()
                 if t.startswith(tuple(f"{k}_{plate}" for k in ("cells", "guides", "genes", "funnel")))]
    for name in names:
        target = os.path.join(folder, f"{name}.parquet")
        if not os.path.isfile(target):
            _write_parquet(ops_store._read_rows(db, name), target, canonicalise=False)
    for pattern in (f"ops_*_{plate}*.csv", f"ops_*_{plate}*.parquet", f"ops_*_{plate}*.json"):
        for path in glob.glob(_run_file(destination, pattern)):
            target = os.path.join(folder, os.path.basename(path))
            if not os.path.isfile(target):
                shutil.copy2(path, target)
    return names


def _plate_columns(destination: str, db: str, project: str, plate: str, well: str, settings,
                   cells_table: Optional[str]) -> Dict[str, Any]:
    """Give the cells of a well the genotype and mitotic call that ``ph_tables`` gives them now.

    ``ph_tables`` takes both from the cells the aggregate pooled, and calls
    every cell against the scale the aggregate made. Parts that hold these
    values already are left alone.
    """
    from . import ops_engine as engine
    from . import store
    from .ops_run_infra import GENOTYPE_COLUMNS, _stored_genotypes

    genotype, _links, _source = engine._ph_tables_genotype(db, plate, [well], destination, settings,
                                                           cells_table)
    genotype = genotype[genotype["well"].astype(str) == well]
    calls, note = _mitotic(destination, db, plate, well, settings, genotype)
    of_cell = genotype.set_index(["site", "label"])[["sgRNA", "gene", "call_source"]]
    rule = engine._ph_genotype_rule(settings)

    def values(_part, keys):
        """The key columns of a part as ph_tables writes them."""
        import pandas as pd

        sites = [int(str(f)[1:]) for f in keys["fieldID"]]
        found = of_cell.reindex(pd.MultiIndex.from_arrays([sites, keys["object_label"]]))
        out = {name: [None if pd.isna(v) else str(v) for v in found[name]] for name in found}
        return {**out, "genotype_rule": [rule] * len(keys), "mitotic": _mitotic_column(keys, calls)}

    stored = _stored_genotypes(project, plate, well)
    if not stored:
        return {}
    with store._written_together():
        out = store.replace_key_columns(
            project, [*GENOTYPE_COLUMNS, "mitotic"], values, tables=list(stored), plate=plate,
            wells=[well], run=_run_row(project, plate, well, {k: settings[k] for k in CHANGED}, note))
    return {"tables": out["parts"], "mitotic_note": note}


def _mitotic_changes(project: str, plate: str, well: str, backup: str) -> Dict[str, Any]:
    """How many cells of a well have another mitotic call than before the new decode."""
    import pandas as pd

    from .ops_run_infra import _stored_genotypes

    path = os.path.join(backup, "cell_genotype.parquet")
    now = _stored_genotypes(project, plate, well, mitotic=True).get("cell")
    if now is None or not os.path.isfile(path):
        return {}
    keys = ["fieldID", "object_label"]
    both = pd.read_parquet(path)[[*keys, "mitotic"]].merge(
        now[[*keys, "mitotic"]], on=keys, suffixes=("_before", "_after"), validate="one_to_one")
    old, new = (pd.to_numeric(both[c]).to_numpy(float, na_value=np.nan)
                for c in ("mitotic_before", "mitotic_after"))
    return {"cells": int(len(both)), "mitotic_before": int(np.nansum(old)),
            "mitotic_after": int(np.nansum(new)),
            "changed": int((~((old == new) | (np.isnan(old) & np.isnan(new)))).sum()),
            "0->1": int(((old == 0) & (new == 1)).sum()), "1->0": int(((old == 1) & (new == 0)).sum())}


def _outdated(destination: str, db: str, plate: str, settings, made: Sequence[str]) -> List[str]:
    """What the run holds that was made from the earlier genotypes and is not made again here."""
    from .ops_store import _store_project
    from . import store

    out = []
    with store.open(_store_project(db)) as opened:
        out += [f"ops_{t}" for t in opened.tables() if f"ops_{t}" not in made and t.startswith(
            tuple(f"{k}_{plate}" for k in ("cells", "guides", "genes", "funnel")))]
    out += [path for path in (os.path.join(destination, "ops_profile"),
                              os.path.join(destination, "ops_scoring"),
                              os.path.join(_reports_dir(destination), "ops_clusters"))
            if os.path.isdir(path)]
    if settings.get("ops_crop_per_guide") not in (None, ""):
        out.append("crops (ops_crop_per_guide)")
    return out


def _plate_tables(destination: str, db: str, project: str, plate: str, wanted, settings_path,
                  library) -> Dict[str, Any]:
    """Make the tables of a plate again once every well has its new genotypes.

    One process does it (the store-wide revote lock); another waits and then
    finds nothing left to do. A stop leaves ``plate.json``, and the same
    command starts these tables again.

    :returns: what was made, or ``waiting_for`` the wells that are still the
        old ones; empty when nothing is pending.
    """
    from . import ops_engine as engine
    from . import store
    from .ops_decode import _flag_or, results_folder, run_compare_calls, run_decode_qc
    from .ops_run_infra import _REVOTE_LOCK, _recorded_settings
    from .ops_store import _stored_wells

    with store._register_lock(project, name=_REVOTE_LOCK):
        pending = _read_json(_pending_path(destination))
        if not pending:
            return {}
        wells = _stored_wells(db, "ops_barcodes", plate)
        waiting = [w for w in wells if not _is_new(destination, w, wanted)
                   or (_state(destination, w) or {}).get("stage") == "replacing"]
        if waiting:
            return {"waiting_for": waiting}
        started = time.perf_counter()
        settings = {**_recorded_settings(destination, plate, wells[0], settings_path,
                                         ("aggregate", "ph_tables", "decode"))[0],
                    **{k: wanted[k] for k in CHANGED}}
        done = sorted({p for run in (engine.read_run_record(destination) or {}).get("runs") or []
                       for p in run.get("phases") or ()})
        stamp = max(entry["time"] for entry in pending["wells"].values())
        backup = os.path.join(destination, f"genotype_backup_{stamp}", f"plate_{plate}")
        _back_up_plate(destination, db, plate, backup)
        out: Dict[str, Any] = {"wells": wells, "backup": backup, "made": []}
        library = engine._load_library(library)
        if engine._wants_decode_qc(settings, ["decode"]):
            result = run_decode_qc(db, plate, wells, settings, library)
            engine._write_phase_json(os.path.join(results_folder(db, "ops_decode_qc"),
                                                  f"decode_qc_{plate}.json"), result)
            out["made"].append("decode_qc")
        cells = [w for w in wells if engine._ph_cell_parts(destination, w)
                 and w in _stored_wells(db, "ops_merge", plate)]
        for well in cells:
            if engine._ph_uses_cross_field_table(settings) and engine._ph_check_cross_field_table(
                    destination, well, settings).get("rebuild"):
                _refuse("{well}: its ownership table was made with other settings or lacks cells, "
                        "so it would be made again; that is not done here", well=well)
        aggregate, tables = None, []
        design = settings.get("ops_design")
        if cells and design and os.path.isfile(str(design)):
            if settings.get("ops_cell_cycle") and settings.get("ops_cell_cycle_arrest_genes"):
                from .ops_cell_cycle import run_cell_cycle_phase

                engine._write_phase_json(
                    _run_file(destination, f"ops_ph_cell_cycle_{plate}.json"),
                    run_cell_cycle_phase(db, plate, cells, settings, destination))
                out["made"].append("ph_cell_cycle")
            aggregate = engine._ph_aggregate(db, plate, cells, settings, destination, keep_cells=True)
            engine._write_phase_json(_run_file(destination, f"ops_aggregate_{plate}.json"), aggregate)
            tables = [v for k, v in aggregate["outputs"].items() if k.endswith("_table")]
            out["made"].append("aggregate")
            out["columns"] = {well: _plate_columns(
                destination, db, project, plate, well, settings,
                aggregate["outputs"].get("cells_table")) for well in cells}
        if settings.get("ops_compare_tables") or "compare_calls" in done:
            engine._write_phase_json(
                os.path.join(results_folder(db, "ops_compare"), f"compare_calls_{plate}.json"),
                run_compare_calls(db, plate, wells, settings, library))
            out["made"].append("compare_calls")
        if "report" in done or os.path.isdir(os.path.join(_reports_dir(destination), "ops_report")):
            engine._write_plate_report(
                _run_file(destination, f"ops_report_{plate}.json"),
                engine._ph_report(db, plate, wells, settings, destination, aggregate))
            out["made"].append("report")
        out["mitotic"] = {}
        for well, entry in sorted(pending["wells"].items()):
            changes = _mitotic_changes(project, plate, well, entry["backup"])
            out["mitotic"][well] = changes
            _note(destination, {"time": entry["time"], "well": well, "mitotic": changes,
                                "plate_tables": out["made"]})
        out["outdated"] = _outdated(destination, db, plate, settings, tables)
        out["seconds"] = round(time.perf_counter() - started, 1)
        os.remove(_pending_path(destination))
        for name in os.listdir(os.path.join(destination, NEW)):
            if name.startswith(".plate.json"):
                os.remove(os.path.join(destination, NEW, name))
        with contextlib.suppress(OSError):
            os.rmdir(os.path.join(destination, NEW))
        return out


# --------------------------------------------------------------------------
# the dry run and the command
# --------------------------------------------------------------------------

def _sample(destination: str, db: str, plate: str, well: str, settings, wanted, library, checked,
            fields: int, run_with) -> Dict[str, Any]:
    """Decode a few fields of a well with its recorded and the new settings; nothing in the run changes.

    :param fields: how many fields, spread evenly over the well.
    :returns: ``fields``; ``recorded``: how far the recorded settings give the
        stored calls; ``new``: what the new settings change.
    """
    import tempfile

    import pandas as pd

    from . import ops_engine as engine
    from .ops_decode import results_folder
    from .ops_run_infra import _revote_changes

    placed = sorted(engine._placements(db, plate, well)[0])
    skipped = {int(s) for s in (checked["earlier"].get("decode") or {}).get("skipped") or {}}
    placed = [int(s) for s in placed if int(s) not in skipped]
    take = np.unique(np.linspace(0, len(placed) - 1, min(int(fields), len(placed))).astype(int))
    sites = [placed[i] for i in take]
    stored = engine._well_rows(db, "ops_barcodes", plate, well)
    calls = pd.read_parquet(os.path.join(results_folder(db), f"calls_{well}.parquet"),
                            columns=["site", "object_id"])
    mine = stored[stored["object_id"].isin(calls.loc[calls["site"].isin(sites), "object_id"])]
    out: Dict[str, Any] = {"fields": sites}
    for name, chosen in (("recorded", settings), ("new", wanted)):
        with tempfile.TemporaryDirectory(prefix="spacr_genotypes_") as folder:
            into, _report = _decode_into(folder, db, plate, well, {
                **chosen, **run_with, "ops_sites": sites, "ops_store_field_cache": False}, library,
                checked)
            made = engine._well_rows(into, "ops_barcodes", plate, well)
            out[name] = {k: v for k, v in _revote_changes(
                mine, mine.iloc[:0].assign(two_genes=0) if made is None else made).items()
                if k != "two_genes"}
    return out


def replace_from_tiles(destination: str, *, plate: str, wells: Sequence[str], rule: str,
                       edge_margin: str, apply: bool = False, settings_path=None,
                       fields: int = 0, workers: Optional[int] = None,
                       gpu: Optional[bool] = None) -> Dict[str, Any]:
    """Decode finished wells again from their tiles and replace what depends on the calls (item 1276).

    See the module text. Wells of one plate can be given to several
    processes; the one that finishes last makes the plate tables.

    :param destination: the run folder, absolute.
    :param plate: the plate the run recorded.
    :param wells: the wells.
    :param rule: ``ops_call_rule``.
    :param edge_margin: ``ops_read_edge_margin``.
    :param apply: replace; without it nothing in the run is written.
    :param settings_path: the settings of the run as a JSON file, instead of
        the recorded ones.
    :param fields: in a dry run, decode this many fields per well and count
        what changes; 0 decodes none.
    :param workers: ``n_workers`` of this decode; None takes the recorded one.
    :param gpu: whether the decode may use the card; None takes the recorded
        ``ops_gpu``.
    :returns: ``run_folder``, ``plate``, ``rule``, ``edge_margin``,
        ``applied``, ``wells`` (per well what changed or would change) and,
        after a write, ``plate_tables``.
    :raises spacr.ops_run_infra.GenotypeRevoteError: when a well cannot be
        replaced; every well is checked before the first is decoded.
    """
    from . import ops_engine as engine
    from .ops_run_infra import _revote_settings
    from .ops_store import _store_project
    from .ports import run_db_path

    db = run_db_path(destination)
    project = _store_project(db)
    edge_margin = engine._edge_margin_setting({"ops_read_edge_margin": edge_margin})
    run_with = {**({} if workers is None else {"n_workers": int(workers)}),
                **({} if gpu is None else {"ops_gpu": bool(gpu)})}
    out: Dict[str, Any] = {"run_folder": destination, "plate": plate, "rule": rule,
                           "edge_margin": edge_margin, "from_tiles": True, "applied": bool(apply),
                           "wells": {}}
    changed = {"ops_call_rule": rule, "ops_read_edge_margin": edge_margin}
    plans: Dict[str, Any] = {}

    def check() -> None:
        """Check every well before the first is decoded."""
        for well in wells:
            state = _state(destination, well) or {}
            settings, library = _revote_settings(destination, plate, well, settings_path,
                                                 tiles=True)
            wanted = {**settings, **changed, "ops_decode_revote": False}
            if state.get("stage") != "replacing" and _is_new(destination, well, wanted):
                out["wells"][well] = {"already": True}
                plans[well] = (settings, wanted, library, None)
                continue
            plans[well] = (settings, wanted, library,
                           _check_well(destination, db, project, plate, well, wanted, apply))

    if not apply:
        check()
        from .ops_run_infra import _stored_genotypes

        for well, (settings, wanted, library, checked) in plans.items():
            if checked is None:
                continue
            old = checked["earlier"].get("decode") or {}
            out["wells"][well] = {
                "changed_settings": {k: [settings.get(k), wanted[k]] for k in CHANGED},
                "fields": old.get("fields"),
                "called_nuclei": int(len(engine._well_rows(db, "ops_barcodes", plate, well))),
                "store_rows": {t: int(len(f)) for t, f in _stored_genotypes(
                    project, plate, well).items()},
                "held": (_state(destination, well) or {}).get("stage"),
                **({"sample": _sample(destination, db, plate, well, settings, wanted, library,
                                      checked, fields, run_with)} if fields else {})}
        return out
    with _unsealed(destination, project), _well_locks(project, wells):
        check()
        for well, (settings, wanted, library, checked) in plans.items():
            if checked is None:
                continue
            state = _held_decode(destination, db, plate, well, wanted, library, checked, run_with)
            out["wells"][well] = _replace_well(
                destination, db, project, plate, well, state, settings, wanted, library,
                checked["tiles"], checked["phenotype"])
        _settings, wanted, library, _checked = plans[wells[0]]
        out["plate_tables"] = _plate_tables(destination, db, project, plate, wanted, settings_path,
                                            library)
    return out
