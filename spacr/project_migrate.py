"""Migrate an old-format project, in place, to ``fov.ome.zarr`` and the store (item 1073).

An old project keeps its fields as raw TIFFs, ``stack/*.npy``,
``masks/<class>_mask_stack/*.npy`` and ``merged/*.npy``, and its tables in
``measurements/measurements.db``. :func:`migrate_project` writes every field
into ``<project>/fov.ome.zarr`` through the writers Make Masks itself uses
(:class:`spacr.image_store.PlateWriter`, ``io._store_field_series``,
``image_store._write_stack_field`` / ``_write_merged_field``); it adds no zarr
writer, never segments again, and runs the tables through
:func:`spacr.store.migrate_sqlite`.

PROVISIONAL DECISIONS (Einar reviews later; the design's recommended answers):
(1) the project is migrated in place; (2) the old working folders are moved to
``legacy_npy/`` and deleted only with ``delete_legacy``; (3) with no originals,
channels may come from ``stack/`` or ``merged/`` and the report says "not
checked against originals"; (4) a merged mask plane wins over a differing mask
file, which is kept as ``legacy_<class>``; (5) time-lapse projects without
originals are skipped in v1 with a reason; (6) ``convert_project`` no longer
converts fields (use this); (7) a project with several plates is blocked.

Originals: KEEP (default) moves them to ``orig/`` once the field is verified;
``delete_originals`` deletes each one only after its stored plane was compared
with it (:func:`spacr.image_store._settle_originals`).

Each field is one step: channels written and committed, labels written, then
accepted (stored planes re-hashed, the merged array rebuilt and compared,
labels compared). Accepted fields are recorded in
``<project>/.spacr_migrate/migration.json``, so a cut-short run resumes with
the fields that are not done. The old folders move only after every field
passes; a done field whose source changed is reported, not rewritten.
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from . import image_store
from .ome_zarr_convert import _atomic_json, _lock
from .qt.i18n import tr

PROVISIONAL = ("Provisional decisions (the design's recommended answers; Einar reviews later): "
               "in place; old folders to legacy_npy/; stack/merged channels allowed without "
               "originals (not checked against originals); merged plane wins; time-lapse "
               "without originals skipped; several plates blocked.")

LEDGER_DIR = ".spacr_migrate"
LEDGER_NAME = "migration.json"
LEGACY_DIR = "legacy_npy"
_LEGACY_FOLDERS = ("stack", "channel_stack", "norm_channel_stack")


# ----------------------------------------------------------------- scanning
def _fingerprint(path) -> List[int]:
    """Size and modification time of a file; a moved file keeps both."""
    stat = os.stat(path)
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def _npy_names(folder: Path) -> Dict[str, Path]:
    """``{file name: path}`` of the ``.npy`` files directly in ``folder``."""
    if not folder.is_dir():
        return {}
    return {p.name: p for p in sorted(folder.iterdir())
            if p.suffix == ".npy" and p.is_file() and not p.name.startswith(".")}


def _class_of(folder: Path) -> Optional[str]:
    """``cell_mask_stack`` -> ``'cell'``; None for any other folder."""
    name = folder.name
    for suffix in ("_mask_stack", "_stack"):
        if name.endswith(suffix) and name != suffix:
            return name[:-len(suffix)]
    return None


def _mask_files(project: Path) -> Dict[str, Dict[str, Path]]:
    """``{field file name: {class: path}}`` from ``masks/`` (wins) and ``norm_channel_stack/``."""
    found: Dict[str, Dict[str, Path]] = collections.defaultdict(dict)
    for parent in (project / "norm_channel_stack", project / "masks"):
        if not parent.is_dir():
            continue
        for folder in sorted(parent.iterdir()):
            label = _class_of(folder) if folder.is_dir() else None
            if label:
                for name, path in _npy_names(folder).items():
                    found[name][label] = path
    return found


def _layout(project: Path) -> Optional[Dict[str, Any]]:
    """The merged plane layout, from ``merged/.spacr_plane_layout.json``."""
    from .crops import MERGED_LAYOUT_SIDECAR

    path = project / "merged" / MERGED_LAYOUT_SIDECAR
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _original_keys(project: Path, settings: Mapping[str, Any]):
    """``({raw key: [paths]}, note)`` as Mask stacking groups the raw images."""
    from .io import _RAW_IMAGE_SUFFIXES, _raw_image_names, _raw_images_by_key
    from .utils import _get_regex

    names = (_raw_image_names(str(project), _RAW_IMAGE_SUFFIXES)
             + _raw_image_names(str(project / "orig"), _RAW_IMAGE_SUFFIXES))
    if not names:
        return {}, None
    if not settings.get("metadata_type"):
        return {}, "raw images found but no recorded Mask settings name their file pattern; not used"
    ext = collections.Counter(n.rsplit(".", 1)[-1].lower() for n in names).most_common(1)[0][0]
    regex = re.compile(_get_regex(settings["metadata_type"], ext, settings.get("custom_regex")))
    with contextlib.redirect_stdout(io.StringIO()):
        by_key = _raw_images_by_key(str(project), regex, settings["metadata_type"],
                                    list(_RAW_IMAGE_SUFFIXES),
                                    metadata_well_map=settings.get("metadata_well_map"))
    return dict(by_key), None


def _keys_by_name(by_key) -> Dict[str, List[Any]]:
    """``{field file name: [raw keys]}``."""
    from .io import _escaped_field_stem

    out: Dict[str, List[Any]] = collections.defaultdict(list)
    for key in by_key:
        out[_escaped_field_stem(key[0], key[1], key[2], key[4]) + ".npy"].append(key)
    return out


def _db_path(project: Path) -> Optional[Path]:
    """``measurements/measurements.db`` when it exists."""
    from .ports import measurements_db_path

    path = Path(measurements_db_path(project))
    return path if path.is_file() else None


def _table_counts(db: Path) -> Dict[str, int]:
    """Row counts of the per-object tables the store takes, by ``SELECT COUNT(*)``."""
    from .database_concurrency import connect
    from .measure import _measure_store_tables

    counts: Dict[str, int] = {}
    with contextlib.closing(connect(str(db), readonly=True)) as con:
        for name in _measure_store_tables(str(db)):
            quoted = '"' + name.replace('"', '""') + '"'
            columns = [row[1] for row in con.execute(f"PRAGMA table_info({quoted})")]
            if "prcfo" in columns:
                counts[name] = int(con.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
    return counts


def _settings_of(project: Path, settings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The given settings, or the mask settings recorded in ``project``."""
    return dict(settings) if settings is not None else image_store._mask_settings_of(project)


def plan_migration(project, *, settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What :func:`migrate_project` would do, from headers and file names only; writes nothing.

    :param project: the old-format project folder.
    :param settings: the Mask settings (file pattern, channels); the project's
        recorded ones by default.
    :returns: a JSON-able report: ``status`` (``planned`` or ``blocked``),
        ``fields`` (one row per field file with its ``source``, labels and any
        ``skip`` reason), ``counts``, ``tables``, ``disk``, ``blocked`` and
        ``provisional``.
    """
    project = Path(os.path.abspath(os.path.expanduser(os.fspath(project))))
    settings = _settings_of(project, settings)
    blocked: List[str] = []
    notes: List[str] = []
    by_key, note = _original_keys(project, settings)
    if note:
        notes.append(note)
    originals = _keys_by_name(by_key)
    stack = _npy_names(project / "stack")
    merged = _npy_names(project / "merged")
    masks = _mask_files(project)
    names = sorted(set(originals) | set(stack) | set(merged) | set(masks))
    layout = _layout(project)
    rows: List[Dict[str, Any]] = []
    plates = set()
    for name in names:
        row: Dict[str, Any] = {"name": name, "skip": None}
        try:
            plate, well, field = image_store.split_field_name(name)
        except ValueError:
            blocked.append(f"{name}: not a field name")
            continue
        try:
            image_store.split_well(well)
        except ValueError:
            blocked.append(f"{name}: well {well!r} is not a row letter and a column number")
            continue
        plates.add(plate)
        row.update(plate=plate, well=well, field=field,
                   group=f"{plate}/{well}/{field}", labels=sorted(masks.get(name, {})))
        row["source"] = ("originals" if name in originals else "stack" if name in stack
                         else "merged" if name in merged else None)
        row["merged"] = name in merged
        paths = [p for p in (stack.get(name), merged.get(name), *masks.get(name, {}).values())
                 if p]
        row["bytes"] = sum(p.stat().st_size for p in paths) + sum(
            os.path.getsize(p) for k in originals.get(name, ()) for p in by_key[k])
        rows.append(row)
    if len(plates) > 1:
        blocked.append(tr("several plates in one project: {plates}; split it into one folder per "
                          "plate first", plates=", ".join(sorted(plates))))
    if layout is None and merged:
        blocked.append("merged/ holds fields but no .spacr_plane_layout.json")
    groups = collections.Counter((r["plate"], r["well"], r["field"]) for r in rows)
    for row in rows:
        frames = groups[(row["plate"], row["well"], row["field"])]
        if row["source"] is None:
            row["skip"] = "no channels: only mask files, no raw images, stack/ or merged/"
        elif row["source"] != "originals" and frames > 1:
            row["skip"] = "time-lapse without originals (v1 needs the raw images)"
        elif row["labels"] and not row["merged"] and frames > 1:
            row["skip"] = "time-lapse masks without a merged field"
    db = _db_path(project)
    tables = _table_counts(db) if db else {}
    need = sum(r["bytes"] for r in rows if not r["skip"])
    free = shutil.disk_usage(project).free
    counts = {"fields": len(rows),
              "from_originals": sum(r["source"] == "originals" and not r["skip"] for r in rows),
              "from_stack": sum(r["source"] == "stack" and not r["skip"] for r in rows),
              "from_merged_only": sum(r["source"] == "merged" and not r["skip"] for r in rows),
              "skipped": sum(bool(r["skip"]) for r in rows)}
    label_counts = collections.Counter(c for r in rows if not r["skip"] for c in r["labels"])
    biggest = max((r["bytes"] for r in rows), default=0)
    if not rows and not blocked:
        blocked.append("no fields found: nothing to migrate")
    move = {f: len(list((project / f).iterdir())) for f in _LEGACY_FOLDERS
            if (project / f).is_dir()}
    if merged:
        move["merged"] = len(merged)
    if masks:
        move["masks"] = len(masks)
    return {
        "project": str(project), "plate": next(iter(plates)) if len(plates) == 1 else None,
        "ngff_version": settings.get("ome_zarr_ngff_version") or image_store.DEFAULT_NGFF_VERSION,
        "status": "blocked" if blocked else "planned", "provisional": PROVISIONAL,
        "fields": rows, "counts": counts, "labels": dict(label_counts), "tables": tables,
        "notes": notes, "blocked": blocked,
        "unverified_fields": [r["name"] for r in rows if r["source"] in ("stack", "merged")
                              and not r["skip"]],
        "originals": {"fields": len(originals)}, "move": move,
        "disk": {"needed_bytes": int(need), "free_bytes": int(free)},
        "ram_peak_bytes": int(3 * biggest),
    }


def format_report(report: Mapping[str, Any]) -> str:
    """The report as text (the same dict is the ``--json`` output).

    :param report: what :func:`plan_migration` or :func:`migrate_project` returned.
    :returns: the multi-line report, starting with the provisional-decisions note.
    """
    c = report.get("counts", {})
    lines = [f"Note     {report.get('provisional', PROVISIONAL)}",
             f"Project  {report['project']}   plate {report.get('plate')}   "
             f"NGFF {report.get('ngff_version')}   status: {report['status']}",
             f"Fields   {c.get('fields', 0)}: {c.get('from_originals', 0)} from originals "
             f"(verified source), {c.get('from_stack', 0)} from stack/ and "
             f"{c.get('from_merged_only', 0)} from merged/ only (not checked against originals)",
             "Labels   " + (", ".join(f"{k} {v}" for k, v in sorted(report.get("labels", {}).items()))
                            or "none"),
             "Tables   " + ("; ".join(f"{k} {v:,} rows" for k, v in report.get("tables", {}).items())
                            or "none")]
    if "converted" in report:
        lines.append(f"Done     converted {len(report['converted'])}, kept "
                     f"{len(report.get('kept', []))}, failed {len(report.get('failed', []))}")
    skipped = [r for r in report.get("fields", []) if r.get("skip")]
    if skipped:
        lines.append(f"Skip     {len(skipped)} field(s): "
                     + "; ".join(f"{r['name']}: {r['skip']}" for r in skipped[:5])
                     + (" ..." if len(skipped) > 5 else ""))
    if report.get("move"):
        lines.append("Move     " + ", ".join(f"{k} {v}" for k, v in report["move"].items())
                     + f" -> {LEGACY_DIR}/ (after every field passes)")
    d = report.get("disk", {})
    lines.append(f"Disk     needed up to {d.get('needed_bytes', 0) / 1e9:.2f} GB; free "
                 f"{d.get('free_bytes', 0) / 1e9:.1f} GB")
    lines.append(f"RAM      peak about {report.get('ram_peak_bytes', 0) / 1e6:.0f} MB per field")
    for key in ("notes", "problems", "blocked"):
        for item in report.get(key, []):
            lines.append(f"{key.capitalize():<8} {item}")
    return "\n".join(lines)


# ------------------------------------------------------------------ running
def _narrow(image: np.ndarray):
    """The narrowest unsigned integer dtype holding every value exactly, else the array dtype."""
    if image.dtype.kind in "iuf" and image.size and image.min() >= 0 \
            and np.array_equal(image, np.floor(image)):
        for dtype in (np.uint8, np.uint16, np.uint32):
            if image.max() <= np.iinfo(dtype).max:
                return np.dtype(dtype)
    return image.dtype


def _read_ledger(project: Path) -> Dict[str, Any]:
    """The migration ledger of ``project``; a fresh one when none was written."""
    path = project / LEDGER_DIR / LEDGER_NAME
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"version": 1, "fields": {}, "tables": None, "legacy_moved": False}


def _save_ledger(project: Path, ledger: Mapping[str, Any]) -> None:
    """Write the migration ledger of ``project``."""
    (project / LEDGER_DIR).mkdir(exist_ok=True)
    _atomic_json(project / LEDGER_DIR / LEDGER_NAME, dict(ledger))


def _stack_channels(settings: Mapping[str, Any], count: int) -> List[str]:
    """Channel names of a stack with ``count`` channels: the settings ones when they match, else indices."""
    chans = settings.get("channels")
    if isinstance(chans, (list, tuple)) and len(chans) == count:
        return [str(c) for c in chans]
    return [str(i) for i in range(count)]


def _migrate_field(writer, store, rows, keys_by_name, by_key, layout, settings, sources):
    """Write one field (all its frames), accept it, and return the problems found."""
    from .io import _store_field_series

    first = rows[0]
    well, field = first["well"], first["field"]
    names = [r["name"] for r in rows]
    if not writer.committed(well, field):
        if first["source"] == "originals":
            keys = {n[:-4]: sorted(keys_by_name[n]) for n in names}
            sorted_channels = sorted({key[3] for key in by_key})
            with contextlib.redirect_stdout(io.StringIO()):
                _store_field_series(writer, keys, by_key, sorted_channels, set(),
                                    timelapse=len(names) > 1)
        elif first["source"] == "stack":
            array = np.load(sources["stack"][first["name"]])
            image_store._write_stack_field(writer, first["name"], array,
                                          _stack_channels(settings, array.shape[-1]))
        else:
            array = np.load(sources["merged"][first["name"]])
            n_int = len((layout or {}).get("intensity_channels") or ())
            dtype = _narrow(array[..., :n_int]) if n_int else None
            image_store._write_merged_field(writer, first["name"], array, layout,
                                            image_dtype=dtype)
    problems: List[str] = []
    for row in rows:
        name = row["name"]
        masks = {c: np.load(p) for c, p in sources["masks"].get(name, {}).items()}
        legacy: List[str] = []
        if name in sources["merged"]:
            merged = np.load(sources["merged"][name])
            roles = dict((layout or {}).get("mask_dims") or {})
            legacy = [c for c, m in masks.items()
                      if c in roles and not np.array_equal(m, merged[..., int(roles[c])])]
            image_store._write_merged_field(writer, name, merged, layout)
            extras = {c: image_store._compact_labels(m) for c, m in masks.items()
                      if c not in roles}
            extras.update({f"legacy_{c}": image_store._compact_labels(masks[c]) for c in legacy})
            if extras:
                writer.write_labels(well, field, extras, keep_others=True)
            rebuilt = image_store._read_field(store / name)
            if (rebuilt.dtype != merged.dtype or rebuilt.shape != merged.shape
                    or not np.array_equal(rebuilt, merged)):
                problems.append(f"{name}: the stored field does not rebuild merged/{name}")
        elif masks:
            writer.write_labels(well, field,
                                {c: image_store._compact_labels(m) for c, m in masks.items()})
        row["legacy"] = [f"legacy_{c}" for c in legacy]
        for cls, mask in masks.items():
            stored = f"legacy_{cls}" if cls in legacy else cls
            got = image_store.read_labels(store, stored, key=(well, field))
            if not np.array_equal(got, mask) and cls not in legacy:
                problems.append(f"{name}: label {cls} differs from the mask file")
    result = image_store.verify_store(store, names=names)
    return problems + result["mismatches"]


def _move_legacy(project: Path, printer) -> List[str]:
    """Move (rename) the old working folders and files into ``legacy_npy/``."""
    from .crops import MERGED_LAYOUT_SIDECAR

    target = project / LEGACY_DIR
    moved: List[str] = []

    def move(source: Path, relative: str) -> None:
        """Move ``source`` to ``relative`` under the target, refusing to overwrite."""
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"{destination} exists; not overwritten")
        os.rename(source, destination)
        moved.append(relative)

    for folder in _LEGACY_FOLDERS:
        if (project / folder).is_dir():
            move(project / folder, folder)
    merged = project / "merged"
    for name in list(_npy_names(merged)) + ([MERGED_LAYOUT_SIDECAR]
                                            if (merged / MERGED_LAYOUT_SIDECAR).is_file() else []):
        move(merged / name, f"merged/{name}")
    masks = project / "masks"
    if masks.is_dir():
        for folder in sorted(masks.iterdir()):
            if folder.is_dir() and _class_of(folder):
                move(folder, f"masks/{folder.name}")
    printer(tr("Moved {count} old item(s) to {folder}/.", count=len(moved), folder=LEGACY_DIR))
    return moved


def migrate_project(project, *, dry_run: bool = False, images: bool = True, tables: bool = True,
                    delete_originals: bool = False, delete_legacy: bool = False,
                    ngff_version: Optional[str] = None, settings: Optional[Mapping[str, Any]] = None,
                    printer: Callable[[str], Any] = print) -> Dict[str, Any]:
    """Migrate an old-format project in place; see the module docstring for the rules.

    :param project: the project folder.
    :param dry_run: only report (:func:`plan_migration`); nothing is created.
    :param images: migrate the fields into ``fov.ome.zarr``.
    :param tables: migrate ``measurements.db`` into the store.
    :param delete_originals: delete (not move) each original once its plane is verified.
    :param delete_legacy: remove ``legacy_npy/`` after a full verify in this run.
    :param ngff_version: ``'0.6'`` or ``'0.5'``; the project's setting, else the default.
    :param settings: Mask settings; the project's recorded ones by default.
    :param printer: where progress lines go.
    :returns: the plan report plus ``converted``, ``kept``, ``failed``, ``problems``,
        ``originals`` and ``legacy`` outcomes; ``status`` is ``migrated`` or ``incomplete``
        (or ``blocked`` / ``planned`` when nothing ran).
    """
    project = Path(os.path.abspath(os.path.expanduser(os.fspath(project))))
    settings = _settings_of(project, settings)
    ledger = _read_ledger(project) if (project / LEDGER_DIR).is_dir() else None
    report = plan_migration(project, settings=settings)
    if dry_run or (report["status"] == "blocked" and not (ledger and ledger.get("legacy_moved"))):
        return report
    if ngff_version is None:
        ngff_version = settings.get("ome_zarr_ngff_version")
    report.update(converted=[], kept=[], failed=[], problems=[], legacy=[])
    with _lock(project):
        ledger = _read_ledger(project)
        if images and report["status"] != "blocked":
            _run_images(project, report, ledger, settings, ngff_version, delete_originals,
                        delete_legacy, printer)
        if tables and report["tables"] and not ledger.get("tables"):
            from . import store

            with contextlib.redirect_stdout(io.StringIO()):
                result = store.migrate_sqlite(_db_path(project), settings=settings)
            ledger["tables"] = result["tables"]
            _save_ledger(project, ledger)
        report["table_counts"] = ledger.get("tables")
    report["status"] = "migrated" if not (report["failed"] or report["problems"]) else "incomplete"
    return report


def _run_images(project, report, ledger, settings, ngff_version, delete_originals, delete_legacy,
                printer):
    """Migrate every planned field into the image store, recording each in the ledger."""
    rows = report["fields"]
    by_key, _ = _original_keys(project, settings)
    keys_by_name = _keys_by_name(by_key)
    layout = _layout(project)
    sources = {"stack": _npy_names(project / "stack"), "merged": _npy_names(project / "merged"),
               "masks": _mask_files(project)}
    groups: Dict[str, List[Dict[str, Any]]] = collections.OrderedDict()
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    writer = None
    store = image_store._merged_store_path(project)
    for gid, members in groups.items():
        if any(r["skip"] for r in members):
            report["kept"] += [r["name"] for r in members]
            continue
        fingerprint = {}
        for r in members:
            paths = [sources["stack"].get(r["name"]), sources["merged"].get(r["name"]),
                     *sources["masks"].get(r["name"], {}).values()]
            paths += [Path(p) for k in keys_by_name.get(r["name"], ()) for p in by_key[k]]
            for p in paths:
                if p:
                    fingerprint[p.name if p.suffix != ".npy" else str(p.relative_to(project))] = \
                        _fingerprint(p)
        done = ledger["fields"].get(gid)
        if done and done["state"] == "done":
            changed = [k for k, v in fingerprint.items() if done["fingerprint"].get(k) not in (None, v)]
            if changed:
                report["problems"].append(f"{gid}: source changed since it was migrated: {changed}")
            else:
                report["converted"].append(gid)
            continue
        if writer is None:
            writer = image_store.PlateWriter(
                project, report["plate"], store_path=store, shards=True,
                ngff_version=ngff_version,
                attributes={"merged_layout": dict(layout)} if layout else None)
        problems = _migrate_field(writer, store, members, keys_by_name, by_key, layout, settings,
                                  sources)
        if problems:
            report["failed"].append(gid)
            report["problems"] += problems
            continue
        ledger["fields"][gid] = {"state": "done", "fingerprint": fingerprint}
        _save_ledger(project, ledger)
        report["converted"].append(gid)
        printer(tr("migrated {field}", field=gid))
    done_names = [r["name"] for g in groups.values() for r in g
                  if r["group"] in report["converted"]]
    outcome = {"moved": [], "deleted": [], "kept": [], "problems": []}
    if done_names and report["originals"]["fields"]:
        outcome = image_store._settle_originals(
            project, keep=not delete_originals, settings=settings, names=done_names,
            printer=printer)
        report["problems"] += outcome["problems"]
    report["originals"] = {**outcome, "fields": report["originals"]["fields"]}
    clean = not (report["failed"] or report["problems"] or report["kept"])
    if clean and report["converted"] and not ledger.get("legacy_moved"):
        report["legacy"] = _move_legacy(project, printer)
        ledger["legacy_moved"] = True
        _save_ledger(project, ledger)
    if delete_legacy and clean and (project / LEGACY_DIR).is_dir():
        check = image_store.verify_store(store)
        if check["mismatches"]:
            report["problems"] += check["mismatches"]
        else:
            shutil.rmtree(project / LEGACY_DIR)
            report["legacy_deleted"] = True
