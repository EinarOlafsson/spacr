"""Find the files of an OPS well that were moved out of its run folder (item 1187d).

A well of a finished OPS run can be moved to other storage (a NAS) to free
the run disk while ``fov.ome.zarr`` and ``measurements/`` stay in the run
folder. The move leaves a record beside the run, ``<run>/<well>.relocated.json``::

    {"well": "A2", "plate": "20200202_6W-LaC024B", "root": "/nas/funk_plateB",
     "mode": "plate", "files": 750820, "bytes": 86611973184,
     "verified": true, "verified_at": "2026-12-05T13:13:32-05:00"}

``root`` holds the moved files at the SAME paths, relative to the run
folder, as they had there:

- ``mode = "plate"``: the mover copied files of the run folder to ``root``,
  so ``<run>/<rel>`` is now ``<root>/<rel>`` (for example
  ``A2/phenotype_masks/...`` and ``ops_phenotype_cells_A2.parquet``);
- ``mode = "per_well"``: the mover copied the well folder ``<run>/<well>``
  to ``<root>/<well>``, so only files under ``<well>/`` moved, again to
  ``<root>/<rel>``.

:func:`resolve_well_path` is the one place a reader asks where a file of a
well is: in the run folder when it is there, else under the record's
``root``. ``spacr relocate-record`` (:func:`relocate_record_main`) writes a
record; :func:`backfill_records` builds records from the markers an older
mover left in ``root`` (``.plateA_move_verified_<plate>_<well>``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence

#: The suffix of a well's relocation record in the run folder.
RECORD_SUFFIX = ".relocated.json"

#: The ways a well can have moved (see the module text).
MODES = ("plate", "per_well")

#: The name prefix of the verified-move marker the older mover left in its target.
LEGACY_MARKER_PREFIX = ".plateA_move_verified_"


def record_path(destination: Any, well: str) -> str:
    """``<run>/<well>.relocated.json``, the relocation record of one well.

    :param destination: the run folder.
    :param well: the well name.
    :returns: the record path (it need not exist).
    """
    return os.path.join(os.fspath(destination), f"{well}{RECORD_SUFFIX}")


def read_record(destination: Any, well: str) -> Optional[Dict[str, Any]]:
    """The relocation record of one well, or None when the well was not moved.

    :param destination: the run folder.
    :param well: the well name.
    :returns: the record.
    :raises ValueError: when the record exists but is not a valid record.
    """
    from .qt.i18n import tr

    path = record_path(destination, well)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError) as error:
        raise ValueError(tr("the relocation record {path} cannot be read: {error}",
                            path=path, error=error)) from error
    problem = _record_problem(record, well)
    if problem:
        raise ValueError(tr("the relocation record {path} is not valid: {problem}",
                            path=path, problem=problem))
    return record


def _record_problem(record: Any, well: str) -> Optional[str]:
    """What is wrong with a record of ``well``, or None."""
    if not isinstance(record, dict):
        return "it is not a JSON object"
    if str(record.get("well")) != str(well):
        return f"it names well {record.get('well')!r}, not {well!r}"
    if record.get("mode") not in MODES:
        return f"mode {record.get('mode')!r} is not one of {', '.join(MODES)}"
    if not isinstance(record.get("root"), str) or not record["root"]:
        return "it names no root"
    return None


def _relative(destination: str, path: str) -> Optional[str]:
    """The absolute ``path`` relative to the run folder, or None when it lies outside it."""
    rel = os.path.relpath(os.path.normpath(path), os.path.normpath(destination))
    if rel == os.curdir or rel.startswith(os.pardir + os.sep) or rel == os.pardir:
        return None
    return rel


def _present(path: str) -> bool:
    """True for a file, or a folder holding at least one file at any depth.

    A mover that deletes the files it copied can leave their folders behind
    empty; such a folder is not where the well's files are.
    """
    if os.path.isfile(path):
        return True
    if not os.path.isdir(path):
        return False
    return any(names for _folder, _dirs, names in os.walk(path))


def moved_path(record: Mapping[str, Any], well: str, rel: str) -> Optional[str]:
    """Where the run-folder file ``rel`` of a moved well is under the record's root.

    :param record: the relocation record.
    :param well: the well name.
    :param rel: the path relative to the run folder.
    :returns: the path under ``root``; None when the mode did not move that
        path (``per_well`` moves only ``<well>/...``).
    """
    if record["mode"] == "per_well" and not rel.startswith(str(well) + os.sep):
        return None
    return os.path.join(record["root"], rel)


def resolve_well_path(destination: Any, well: str, path: Any, *,
                      required: bool = False) -> str:
    """Where a file or folder of one well is: in the run folder, else where its move put it.

    The one resolver every reader of a well's tables and masks calls (item
    1187d). ``path`` is the run-folder path a reader would read, such as
    ``<run>/ops_phenotype_cells_<well>.parquet`` or
    ``<run>/<well>/phenotype_masks``.

    1. When ``path`` is a file, or a folder holding a file
       (:func:`_present`), it is returned.
    2. Else, when the well has a relocation record (:func:`read_record`)
       and the record's ``root`` holds the path (:func:`moved_path`), that
       is returned.
    3. Else ``path`` is returned unchanged (the caller finds it missing,
       as before), or, with ``required``, a ``ValueError`` names both places.

    :param destination: the run folder.
    :param well: the well name.
    :param path: the path in the run folder, absolute or relative to it.
    :param required: refuse when neither place holds the path.
    :returns: the path to read.
    :raises ValueError: with ``required`` when the path is in neither place,
        or when the well's record is not valid.
    """
    from .qt.i18n import tr

    destination = os.fspath(destination)
    path = os.fspath(path)
    if not os.path.isabs(path):
        path = os.path.join(destination, path)
    if _present(path):
        return path
    record = read_record(destination, well)
    rel = _relative(destination, path)
    moved = None if record is None or rel is None else moved_path(record, well, rel)
    if moved is not None and _present(moved):
        return moved
    if required:
        if record is None:
            raise ValueError(tr(
                "well {well} has no {path} and no relocation record {record}",
                well=well, path=path, record=record_path(destination, well)))
        raise ValueError(tr(
            "well {well} was moved to {root} ({record}), but neither the run "
            "folder nor that root holds {rel}",
            well=well, root=record["root"], record=record_path(destination, well),
            rel=rel if rel is not None else path))
    return path


def write_record(destination: Any, well: str, root: Any, mode: str, *,
                 plate: Optional[str] = None, files: Optional[int] = None,
                 n_bytes: Optional[int] = None,
                 verified_at: Optional[str] = None) -> Dict[str, Any]:
    """Write ``<run>/<well>.relocated.json`` (replacing an older record of the well).

    :param destination: the run folder; it must exist.
    :param well: the well name.
    :param root: the folder now holding the moved files (see the module text).
    :param mode: ``'plate'`` or ``'per_well'``.
    :param plate: the plate name; the run folder name when None.
    :param files: how many files moved.
    :param n_bytes: how many bytes moved.
    :param verified_at: when the copy was verified (ISO 8601); a record
        without it says ``verified: false``.
    :returns: the record written.
    :raises ValueError: when the run folder or the root is not a folder, or
        the mode is unknown.
    """
    from .qt.i18n import tr

    destination, root = os.fspath(destination), os.path.abspath(os.fspath(root))
    if not os.path.isdir(destination):
        raise ValueError(tr("{path} is not a folder", path=destination))
    if not os.path.isdir(root):
        raise ValueError(tr("the relocation root {path} is not a folder", path=root))
    if mode not in MODES:
        raise ValueError(tr("mode {mode} is not one of {modes}", mode=mode,
                            modes=", ".join(MODES)))
    record = {"well": str(well),
              "plate": str(plate or os.path.basename(os.path.normpath(destination))),
              "root": root, "mode": mode,
              "files": None if files is None else int(files),
              "bytes": None if n_bytes is None else int(n_bytes),
              "verified": verified_at is not None, "verified_at": verified_at}
    target = record_path(destination, well)
    handle, staged = tempfile.mkstemp(dir=destination, prefix=f".{well}.relocated.")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=1)
            stream.write("\n")
        os.replace(staged, target)
    except BaseException:
        if os.path.exists(staged):
            os.remove(staged)
        raise
    return record


def build_relocate_record_parser() -> argparse.ArgumentParser:
    """Build the ``spacr relocate-record`` argument parser (item 1187d).

    :returns: the parser.
    """
    parser = argparse.ArgumentParser(
        prog="spacr relocate-record",
        description="Record that a well of an OPS run folder was moved, so spaCR "
                    "reads its tables and masks from the new place.")
    parser.add_argument("run", help="The OPS run folder (dst_root) the well was moved out of.")
    parser.add_argument("--well", required=True, help="The well, for example A2.")
    parser.add_argument("--root", required=True,
                        help="The folder now holding the moved files, at their run-folder "
                             "relative paths.")
    parser.add_argument("--mode", required=True, choices=MODES,
                        help="plate: run-folder files moved to ROOT; per_well: the well "
                             "folder moved to ROOT/<well>.")
    parser.add_argument("--plate", default=None, help="The plate name (default: the run folder name).")
    parser.add_argument("--files", type=int, default=None, help="How many files moved.")
    parser.add_argument("--bytes", dest="n_bytes", type=int, default=None,
                        help="How many bytes moved.")
    parser.add_argument("--verified-at", default=None,
                        help="When the copy was verified (ISO 8601); omit for an unverified move.")
    return parser


def relocate_record_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``spacr relocate-record RUN --well A2 --root DST --mode plate`` (item 1187d).

    :param argv: arguments after ``relocate-record``; ``sys.argv[1:]`` when None.
    :returns: 0 when the record is written, 2 when it cannot be.
    """
    args = build_relocate_record_parser().parse_args(
        list(sys.argv[1:] if argv is None else argv))
    try:
        write_record(args.run, args.well, args.root, args.mode, plate=args.plate,
                     files=args.files, n_bytes=args.n_bytes, verified_at=args.verified_at)
    except ValueError as error:
        print(f"spacr relocate-record: {error}", file=sys.stderr)
        return 2
    print(record_path(args.run, args.well))
    return 0


def _legacy_markers(root: str) -> List[str]:
    """The verified-move markers in ``root``, sorted by name."""
    return sorted(name for name in os.listdir(root)
                  if name.startswith(LEGACY_MARKER_PREFIX)
                  and os.path.isfile(os.path.join(root, name)))


def backfill_records(destination: Any, root: Any, *,
                     apply: bool = False) -> List[Dict[str, Any]]:
    """Build relocation records from the markers the older mover left in ``root``.

    Each ``.plateA_move_verified_<plate>_<well>`` marker in ``root`` holds
    one JSON line (``plate``, ``well``, ``mode``, ``files``, ``bytes``,
    ``verified_at``). A marker of a well move (mode ``plate`` or
    ``per_well``) of the run folder's plate becomes the record of that well,
    with ``root`` as its root (for a ``per_well`` marker found inside the
    moved well folder ``<target>/<well>``, ``<target>``); anything else is
    listed with the reason it is
    left out. A well that already has the same record is ``unchanged``; one
    with a different record is a ``conflict`` and is never overwritten.

    :param destination: the run folder the wells were moved out of.
    :param root: the folder the mover copied them to (holding the markers).
    :param apply: write the records; False only lists what would be written.
    :returns: one entry per marker: ``marker``, ``well``, ``action``
        (``write``, ``written``, ``unchanged``, ``conflict`` or ``skip``),
        ``reason`` and ``record``.
    :raises ValueError: when the run folder or the root is not a folder.
    """
    from .qt.i18n import tr

    destination, root = os.fspath(destination), os.path.abspath(os.fspath(root))
    for path in (destination, root):
        if not os.path.isdir(path):
            raise ValueError(tr("{path} is not a folder", path=path))
    plate_of_run = os.path.basename(os.path.normpath(destination))
    found = []
    for name in _legacy_markers(root):
        entry: Dict[str, Any] = {"marker": os.path.join(root, name), "well": None,
                                 "action": "skip", "reason": "", "record": None}
        found.append(entry)
        try:
            with open(entry["marker"], encoding="utf-8") as handle:
                marker = json.loads(handle.readline())
        except (OSError, ValueError) as error:
            entry["reason"] = f"unreadable marker: {error}"
            continue
        if not isinstance(marker, dict):
            entry["reason"] = "the marker is not a JSON object"
            continue
        well, mode, plate = marker.get("well"), marker.get("mode"), marker.get("plate")
        entry["well"] = well
        if mode not in MODES or not well:
            entry["reason"] = f"mode {mode!r} is not a well move"
            continue
        if str(plate) != plate_of_run:
            entry["reason"] = f"plate {plate!r} is not the run folder's {plate_of_run!r}"
            continue
        moved_to = root
        if (mode == "per_well" and os.path.basename(root) == str(well)
                and not os.path.isdir(os.path.join(root, str(well)))):
            moved_to = os.path.dirname(root)
        record = {"well": str(well), "plate": str(plate), "root": moved_to, "mode": mode,
                  "files": marker.get("files"), "bytes": marker.get("bytes"),
                  "verified": marker.get("verified_at") is not None,
                  "verified_at": marker.get("verified_at")}
        entry["record"] = record
        try:
            existing = read_record(destination, well)
        except ValueError as error:
            entry.update(action="conflict", reason=str(error))
            continue
        if existing is not None:
            entry.update(action="unchanged" if existing == record else "conflict",
                         reason="" if existing == record else
                         f"{record_path(destination, well)} holds another record")
            continue
        entry["action"] = "write"
        if apply:
            write_record(destination, well, moved_to, mode, plate=plate,
                         files=record["files"], n_bytes=record["bytes"],
                         verified_at=record["verified_at"])
            entry["action"] = "written"
    return found
