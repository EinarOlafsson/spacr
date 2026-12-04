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
import threading
import time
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
    """The group of a file when none is given: its name with the digits stripped."""
    return re.sub(r"\d+", "", os.path.basename(path))


def _markers_of(path: str) -> List[str]:
    """The unfinished-download files that sit beside ``path``."""
    return [path + m for m in PARTIAL_MARKERS if os.path.exists(path + m)]


_local = threading.local()


class _Collector(logging.Handler):
    """Keeps the tifffile warnings raised on the thread that is inside a strict read."""

    def emit(self, record):
        """Keep warnings and errors for this thread's open strict read only."""
        sink = getattr(_local, "sink", None)
        if sink is not None and record.levelno >= logging.WARNING:
            sink.append(record.getMessage())


_collector = _Collector()


@contextmanager
def _tifffile_warnings() -> Iterator[List[str]]:
    """Collect the tifffile warnings of THIS thread's reads.

    One shared handler on the ``tifffile`` logger appends to a thread-local
    list, so threaded OPS reads cannot see each other's warnings (a
    ``warnings.catch_warnings`` filter is process-wide and is not safe there).
    """
    logger = logging.getLogger("tifffile")
    if _collector not in logger.handlers:
        logger.addHandler(_collector)
    if logger.level == logging.NOTSET or logger.level > logging.WARNING:
        logger.setLevel(logging.WARNING)
    outer = getattr(_local, "sink", None)
    _local.sink = seen = []
    try:
        yield seen
    finally:
        _local.sink = outer


def strict_tiff_read(path: str, read: Callable[[], Any]) -> Any:
    """Run a TIFF read and raise when ``tifffile`` warned or failed.

    :param path: the file being read, named in the error.
    :param read: a no-argument callable doing the read.
    :returns: what ``read`` returns, unchanged.
    :raises RawIntegrityError: when the read raised or ``tifffile`` warned
        (invalid page offset, invalid metadata and the like); the message
        names the file. Resource exhaustion (memory, too many open files,
        :func:`spacr.runctx._is_overload_failure`) is not a damaged file and
        passes through unchanged.
    """
    try:
        with _tifffile_warnings() as seen:
            value = read()
    except MemoryError:
        raise
    except Exception as caught:
        from .runctx import _is_overload_failure

        if _is_overload_failure(caught):
            raise
        raise RawIntegrityError(
            f"{path} is truncated or damaged ({type(caught).__name__}: {caught}); "
            f"{REFETCH_HINT}") from caught
    if seen:
        raise RawIntegrityError(
            f"{path} is truncated or damaged (tifffile warned: {seen[0]}); {REFETCH_HINT}")
    return value


def _deep_problem(path: str) -> Optional[str]:
    """Why a full page read of ``path`` fails, or None."""
    from .tiff_io import read_every_page

    try:
        strict_tiff_read(path, lambda: read_every_page(path))
    except RawIntegrityError as caught:
        return str(caught)
    return None


def _structure_problem(path: str) -> Optional[str]:
    """Why ``path`` is not a complete TIFF, or None; reads headers only, no pixels.

    A size outlier is confirmed here before it is refused: a compressed TIFF
    of an empty field is legitimately far smaller than its neighbours, but
    every strip or tile it declares lies inside the file. A cut download
    either fails to open, makes ``tifffile`` warn, or declares data past its
    end.

    :param path: the file.
    :returns: a one-line reason, or None when the file is complete.
    """
    if not path.lower().endswith(RAW_SUFFIXES):
        return "not a TIFF, so its size cannot be checked against its layout"
    from .tiff_io import tiff_data_end

    size = os.path.getsize(path)
    try:
        end = strict_tiff_read(path, lambda: tiff_data_end(path))
    except RawIntegrityError as caught:
        return str(caught)
    if end > size:
        return f"its pages declare {end:,} bytes but the file holds {size:,}"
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
        the median of its group (groups of 5 or more only) AND its TIFF
        layout confirms it is cut short (:func:`_structure_problem`; a small
        but complete compressed TIFF passes), or, with ``deep``, when
        reading it fails.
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
                reason = _structure_problem(path)
                if reason is None:
                    continue
                flagged.add(path)
                problems.append(Problem(
                    path, "size_outlier",
                    f"{size:,} bytes where the median of {len(members)} like files is "
                    f"{int(median):,}"))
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


PROGRESS_LOG = logging.getLogger("spacr.raw_integrity.progress")


def _file_bytes(paths: Iterable[str]) -> int:
    """The summed size of ``paths`` in bytes, counting a missing file as 0."""
    total = 0
    for path in paths:
        try:
            total += os.path.getsize(path)
        except OSError:
            continue
    return total


class RawLoadProgress:
    """One progress line for a loop that reads raw images (item 1145).

    A slow network share can spend hours reading one well without a sign of
    life; this prints ``label: sites done/total, GB read, MB/s, ETA`` through
    one logger whenever ``every`` sites or ``interval`` seconds have passed
    since the last line, whichever comes first. A run that finishes inside
    the first interval prints nothing at all.

    :param total: sites the loop will read.
    :param label: what is being read, the start of every line.
    :param every: sites between lines.
    :param interval: seconds between lines.
    :param clock: a monotonic clock in seconds, replaceable for tests.
    :param emit: a one-argument callable taking the line; the shared logger
        at INFO level when None.
    """

    def __init__(self, total: int, label: str = "Loading raw images", *,
                 every: int = 50, interval: float = 60.0,
                 clock: Callable[[], float] = time.monotonic,
                 emit: Optional[Callable[[str], None]] = None) -> None:
        """Start the clock at zero sites and zero bytes read."""
        self.total = int(total)
        self.label = label
        self.every = max(1, int(every))
        self.interval = float(interval)
        self._clock = clock
        self._emit = emit or PROGRESS_LOG.info
        self.done = 0
        self.bytes = 0
        self._start = clock()
        self._last_time = self._start
        self._last_done = 0
        self.lines = 0

    def advance(self, nbytes: int = 0, paths: Iterable[str] = (), count: int = 1) -> None:
        """Record ``count`` sites read and print a line when one is due.

        :param nbytes: bytes read for them.
        :param paths: files read, whose sizes are added to ``nbytes``.
        :param count: sites finished.
        """
        self.done += int(count)
        self.bytes += int(nbytes) + _file_bytes(paths)
        now = self._clock()
        if (self.done - self._last_done >= self.every
                or now - self._last_time >= self.interval):
            self._report(now)

    def _report(self, now: float) -> None:
        """Print the line for the current counts."""
        elapsed = max(now - self._start, 1e-9)
        rate = self.bytes / elapsed / 1e6
        remaining = max(self.total - self.done, 0)
        eta = elapsed / self.done * remaining if self.done else 0.0
        self._emit(
            f"{self.label}: {self.done}/{self.total} sites, "
            f"{self.bytes / 1e9:.2f} GB read, {rate:.1f} MB/s, "
            f"ETA {_clock_text(eta)}")
        self._last_time = now
        self._last_done = self.done
        self.lines += 1

    def finish(self) -> None:
        """Print the closing line, only when an earlier line was printed."""
        if self.lines and self.done != self._last_done:
            self._report(self._clock())


def _clock_text(seconds: float) -> str:
    """``seconds`` as ``H:MM:SS``."""
    whole = int(round(seconds))
    return f"{whole // 3600}:{whole % 3600 // 60:02d}:{whole % 60:02d}"
