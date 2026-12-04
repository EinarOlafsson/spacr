"""Refuse truncated or partially downloaded raw images before they are analysed (item 1140).

Two unfinished ``lftp`` downloads once sat among the raw phenotype TIFFs of a
plate: one was 1,448 bytes where its neighbours were 70 MB, the other 59.9 MB
of 70.1 MB. ``tifffile`` only warned, and segmentation carried on with partial
images. This module is the one place both modules (OPS and Make Masks) ask
whether a raw file can be trusted: :func:`check_raw_files` before a run, and
:func:`strict_tiff_read` around the read itself.
"""
from __future__ import annotations

import logging
import os
import re
import statistics
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence

#: Suffixes of sibling files that mark a download that did not finish.
PARTIAL_MARKERS = (".lftp-pget-status", ".part", ".crdownload", ".aria2", ".download")

#: A file below this share of its group's median size is an outlier.
OUTLIER_FRACTION = 0.5

#: Smallest group the size check applies to.
MIN_GROUP = 5

RAW_SUFFIXES = (".tif", ".tiff", ".btf")

REFETCH_HINT = ("re-fetch these files (finish or restart the download, e.g. "
                "`lftp` mirror with --continue) and run again")


@dataclass(frozen=True)
class Problem:
    """One raw file that cannot be trusted.

    :param path: the file.
    :param kind: ``"partial_marker"``, ``"size_outlier"`` or ``"unreadable"``.
    :param detail: a one-line explanation.
    """

    path: str
    kind: str
    detail: str


class RawIntegrityError(ValueError):
    """Raised when raw files are truncated, partial or unreadable."""


def _default_key(path: str) -> str:
    return re.sub(r"\d+", "", os.path.basename(path))


def _markers_of(path: str) -> List[str]:
    return [path + m for m in PARTIAL_MARKERS if os.path.exists(path + m)]


@contextmanager
def _tifffile_warnings() -> Iterator[List[str]]:
    seen: List[str] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            """Keep warnings and errors."""
            if record.levelno >= logging.WARNING:
                seen.append(record.getMessage())

    logger = logging.getLogger("tifffile")
    handler = _Collect()
    logger.addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield seen
        seen.extend(str(w.message) for w in caught)
    finally:
        logger.removeHandler(handler)


def strict_tiff_read(path: str, read: Callable[[], Any]) -> Any:
    """Run a TIFF read and raise when ``tifffile`` warned or failed.

    :param path: the file being read, named in the error.
    :param read: a no-argument callable doing the read.
    :returns: what ``read`` returns, unchanged.
    :raises RawIntegrityError: when the read raised or ``tifffile`` warned
        (invalid page offset, invalid metadata and the like); the message
        names the file. A memory failure is not a damaged file and passes through.
    """
    try:
        with _tifffile_warnings() as seen:
            value = read()
    except MemoryError:
        raise
    except Exception as caught:
        raise RawIntegrityError(
            f"{path} is truncated or damaged ({type(caught).__name__}: {caught}); "
            f"{REFETCH_HINT}") from caught
    if seen:
        raise RawIntegrityError(
            f"{path} is truncated or damaged (tifffile warned: {seen[0]}); {REFETCH_HINT}")
    return value


def _deep_problem(path: str) -> Optional[str]:
    import tifffile

    def _read():
        """Read every page of the TIFF."""
        with tifffile.TiffFile(path) as handle:
            for page in handle.pages:
                page.asarray()

    try:
        strict_tiff_read(path, _read)
    except RawIntegrityError as caught:
        return str(caught)
    return None


def check_raw_files(paths: Iterable[str], *,
                    group_key: Optional[Callable[[str], Any]] = None,
                    deep: bool = False) -> List[Problem]:
    """Find raw files that are partial downloads, size outliers or unreadable.

    :param paths: the raw files.
    :param group_key: maps a path to its group (same channel or name
        pattern); the default is the file name with digits stripped.
    :param deep: also read every page of every TIFF and flag the file when
        the read fails or ``tifffile`` warns (slow; reads all pixels).
    :returns: the problems, empty when every file passes. A file is flagged
        when a sibling ``*.lftp-pget-status``, ``*.part``, ``*.crdownload``,
        ``*.aria2`` or ``*.download`` exists, when its size is below 50 % of
        the median of its group (groups of 5 or more only), or, with
        ``deep``, when reading it fails.
    """
    key = group_key or _default_key
    files = [str(p) for p in paths]
    problems: List[Problem] = []
    flagged = set()
    sizes = {}
    for path in files:
        marks = _markers_of(path)
        if marks:
            flagged.add(path)
            problems.append(Problem(path, "partial_marker",
                                    f"unfinished download ({os.path.basename(marks[0])} exists)"))
        try:
            sizes[path] = os.path.getsize(path)
        except OSError:
            pass
    groups: dict = {}
    for path, size in sizes.items():
        groups.setdefault(key(path), []).append((path, size))
    for members in groups.values():
        if len(members) < MIN_GROUP:
            continue
        median = statistics.median(s for _p, s in members)
        for path, size in members:
            if median > 0 and size < OUTLIER_FRACTION * median and path not in flagged:
                flagged.add(path)
                problems.append(Problem(
                    path, "size_outlier",
                    f"{size:,} bytes where the median of {len(members)} like files is {int(median):,}"))
    if deep:
        for path in files:
            if path in flagged or not path.lower().endswith(RAW_SUFFIXES):
                continue
            detail = _deep_problem(path)
            if detail:
                problems.append(Problem(path, "unreadable", detail))
    return problems


def raise_for_problems(problems: Sequence[Problem]) -> None:
    """Raise ONE error listing every bad file, with a re-fetch hint.

    :param problems: what :func:`check_raw_files` returned.
    :raises RawIntegrityError: when ``problems`` is not empty.
    """
    if not problems:
        return
    lines = "\n".join(f"  {p.path}: {p.detail}" for p in problems)
    raise RawIntegrityError(
        f"{len(problems)} raw file(s) are truncated or partially downloaded:\n{lines}\n"
        f"{REFETCH_HINT}.")


def require_intact_raw(paths: Iterable[str], *,
                       group_key: Optional[Callable[[str], Any]] = None,
                       deep: bool = False) -> None:
    """:func:`check_raw_files`, then :func:`raise_for_problems`.

    :param paths: the raw files.
    :param group_key: see :func:`check_raw_files`.
    :param deep: see :func:`check_raw_files`.
    :raises RawIntegrityError: listing every bad file.
    """
    raise_for_problems(check_raw_files(paths, group_key=group_key, deep=deep))


def raw_files_in(folder: str, *, recursive: bool = False) -> List[str]:
    """The raw TIFFs of ``folder``, sorted.

    :param folder: the folder.
    :param recursive: also search subfolders (off by default: a run's own
        output folders hold masks, which are not raw images).
    :returns: paths ending in ``.tif``, ``.tiff`` or ``.btf``.
    """
    found = []
    for root, dirs, names in os.walk(folder):
        found.extend(os.path.join(root, n) for n in names if n.lower().endswith(RAW_SUFFIXES))
        if not recursive:
            break
    return sorted(found)
