"""Refuse truncated or partially downloaded raw images before they are analysed (item 1140).

Two unfinished ``lftp`` downloads once sat among the raw phenotype TIFFs of a
plate: one was 1,448 bytes where its neighbours were 70 MB, the other 59.9 MB
of 70.1 MB. ``tifffile`` only warned, and segmentation carried on with partial
images. This module is the one place both modules (OPS and Make Masks) ask
whether a raw file can be trusted: :func:`check_raw_files` before a run, and
:func:`strict_tiff_read` around the read itself.

Item 1184 adds the copy that is full size but cut short inside: a download
tool that pre-allocates the file leaves the part it never wrote as zeros, so
the TIFF opens cleanly with every page, and only a plane whose last rows are
all exactly zero gives it away (:func:`zero_tails_in_array` on pixels already
read, :func:`scan_zero_tails` streaming page by page, and ``spacr check-raw
<folder> [--recursive] [--jobs N] [--report out.csv]`` (:func:`check_raw_main`)
over a whole folder).

Item 1184b: a parallel download (``lftp pget``) writes the chunks of a file
out of order, so a copy cut short can hold a stray last chunk after its zero
block. The zero rows are then not at the end of the plane, and the judge
looks for the longest run of all-zero rows anywhere in it.

Zero rows can also be image content: tiles cut from a stitched well are zero
outside the imaged area (PERISCOPE, cpg0021). In a compressed TIFF the stored
bytes tell the two apart, and they decide (:func:`_judged_by_bytes`); in an
uncompressed file they cannot, and the pixel rule stands.

Item 1184e: the samples of an interleaved colour image share their rows in the
file, so its rows are judged over all samples together; and a Micro-Manager
tile that was renamed is read when its own plane index shows it whole
(:data:`RENAMED_STACK_WARNINGS`).
"""
from __future__ import annotations

import argparse
import contextvars
import csv
import logging
import math
import os
import re
import statistics
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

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
    :param kind: ``"partial_marker"``, ``"size_outlier"``, ``"unreadable"``,
        ``"zero_tail"`` (item 1184) or ``"bad_header"`` (item 1214: a strip or
        tile table that does not fit the file, or a header fingerprint unlike
        its channel group's).
    :param detail: a one-line explanation.
    """

    path: str
    kind: str
    detail: str


class RawIntegrityError(ValueError):
    """Raised when raw files are truncated, partial or unreadable."""


class RawExcludedError(RawIntegrityError):
    """Raised instead of reading a raw file the run excluded (item 1214).

    The file was found damaged by the preflight, or listed in
    ``ops_raw_exclusions_file``.

    :param path: the file.
    :param kind: the :class:`Problem` kind the preflight found.
    :param detail: the preflight's one-line explanation.
    """

    def __init__(self, path: str, kind: str, detail: str) -> None:
        """Keep the three parts and build the one-line message from them."""
        self.path, self.kind, self.detail = str(path), str(kind), str(detail)
        super().__init__(f"{path} excluded before reading ({kind}: {detail})")

    def __reduce__(self):
        """Pickle by the three parts, so a worker process can hand the error back."""
        return (type(self), (self.path, self.kind, self.detail))


#: Fewest all-zero rows in one run that mark a plane cut short (items 1184, 1184b).
ZERO_TAIL_MIN_ROWS = 16

#: Smallest share of the rows of a plane an all-zero run must cover (items 1184, 1184b).
ZERO_TAIL_MIN_FRACTION = 0.01

ZERO_TAIL_HINT = "re-download this tile and run again"


def zero_tail_threshold(height: int) -> int:
    """The fewest all-zero rows in one run that make a plane of ``height`` rows cut short.

    A camera never writes a whole row of exact zeros (its offset keeps every
    pixel above 0), even in a dark field; a copy cut short leaves the rest of
    a pre-allocated file as zeros, hundreds to thousands of rows. 16 rows, or
    1 % of the plane when that is more, keeps a few black border rows of a
    cropped or shifted image from counting, and is still far below the
    smallest cut seen (21 % of a 2,960-row plane).

    :param height: rows in the plane.
    :returns: ``max(16, ceil(0.01 * height))``.
    """
    return max(ZERO_TAIL_MIN_ROWS, int(math.ceil(ZERO_TAIL_MIN_FRACTION * int(height))))


@dataclass(frozen=True)
class ZeroTail:
    """One plane holding a long run of rows that are all exactly zero.

    :param plane: the plane (page) index, from 0.
    :param first_row: the first all-zero row of the run, from 0.
    :param last_row: the last all-zero row of the run; the last row of the
        plane when the run ends it (item 1184), earlier when a stray chunk
        of the download follows it (item 1184b).
    :param height: rows in the plane.
    """

    plane: int
    first_row: int
    last_row: int
    height: int

    @property
    def trailing_rows(self) -> int:
        """Rows after the zero run, up to the end of the plane (0 for a plain tail)."""
        return self.height - 1 - self.last_row

    def describe(self) -> str:
        """``plane P rows A-B of H are all zero``, plus the partly written rows after them."""
        text = (f"plane {self.plane} rows {self.first_row}-{self.last_row} of "
                f"{self.height} are all zero")
        if self.trailing_rows:
            text += (f", then rows {self.last_row + 1}-{self.height - 1} hold data "
                     f"again (a stray last chunk of the download)")
        return text


@dataclass(frozen=True)
class ZeroTailScan:
    """What :func:`scan_zero_tails` found in one file.

    :param planes: planes read.
    :param tails: the planes cut short; empty when the file is whole.
    :param all_zero: True when every pixel of every plane is 0 (an empty
        tile, not refused, but worth a look).
    """

    planes: int
    tails: tuple
    all_zero: bool


class _ZeroTailJudge:
    """THE rule of items 1184 and 1184b, fed the row and column flags of one plane at a time.

    A plane is cut short when some plane of the same file holds a non-zero
    pixel and either

    - the plane is zero everywhere AND its run of whole-zero planes carries
      the mark of unwritten bytes (cired10): the plane just before it ends
      in an all-zero row, the plane just after it starts with one (a hole a
      parallel download left inside the file starts and ends mid-plane), or
      the run is the last plane(s) of the file and nothing was written after
      them (``written_after`` is not True: the zeros run on to the end of
      the file, over where the TIFF directories of a whole copy sit). A
      run of whole-zero planes between planes that end and begin with data,
      or at the end of a file whose directories after the pixels were
      written, is padding a writer put there -- a z-stack padded to a fixed
      depth, channels with unequal plane counts, a channel left empty -- not
      a cut, which would have to begin AND end exactly on plane boundaries;
      or
    - its longest run of rows that are all exactly zero, anywhere in the
      plane, is at least :func:`zero_tail_threshold` rows long AND fewer
      than ``zero_tail_threshold(width)`` of its columns are all zero: the
      zero area is row-shaped, as a cut copy leaves it. The run need not
      end the plane: a parallel download can write a stray last chunk after
      the zero block (item 1184b). A camera never writes a whole row of
      exact zeros, so a run of them inside the plane is not an image either.
      A masked-subset / footprint zero area (rows AND columns zero) is not
      refused: the OPS e2e subset spaCR ships sets every pixel outside each
      region of interest to 0 (its README), so its zero areas have whole
      zero columns as well as rows.

    This rule sees pixels only. Tiles cut from a stitched well are zero-filled
    outside the imaged area, often without one whole zero column (PERISCOPE
    edge tiles), and it takes those for a cut. For a compressed TIFF
    the stored bytes therefore replace its verdict (:func:`_judged_by_bytes`).
    For an uncompressed file the rule stands as it is: zero padding and zero
    image content are the same bytes, so an uncompressed stitched edge tile
    without whole zero columns is still refused.

    Whole-zero planes wait in ``_empty`` until :meth:`result`, which judges
    each run of them by its neighbours' edges, kept in ``_edges`` as
    ``plane -> (first row all zero, last row all zero)`` for row-shaped
    planes only: a zero row at a plane edge is a cut edge only when the zero
    area is row-shaped, since a footprint's zero border rows come with zero
    columns.

    Two or more planes that all share one identical pattern of zero rows
    and zero columns are a masked-subset / footprint zero area too (a cut
    or a hole is a run of bytes, so it never repeats in every plane), and
    are not refused.

    The samples of an interleaved colour image are ONE plane to this rule
    (:meth:`add_samples`, item 1184e): its rows hold all samples side by
    side, so a cut zeroes a row in every sample, and an empty colour channel
    beside one with signal is content.

    A file that is zero everywhere is reported as ``all_zero`` instead,
    never as cut short.
    """

    def __init__(self) -> None:
        """Start with no planes seen."""
        self.planes = 0
        self._units = 0
        self.any_nonzero = False
        self._candidates: List[ZeroTail] = []
        self._empty: List[ZeroTail] = []
        self._edges: dict = {}
        self._first_pattern = None
        self._same_pattern = True
        self.zero_runs: dict = {}

    def add(self, row_nonzero, col_nonzero) -> None:
        """Take the per-row and per-column "holds a non-zero pixel" flags of one plane.

        :param row_nonzero: 1-D boolean array, one entry per row.
        :param col_nonzero: 1-D boolean array, one entry per column.
        """
        self.add_samples([(row_nonzero, col_nonzero)])

    def add_samples(self, flags) -> None:
        """Take the flags of the interleaved samples of one page, judged as one plane.

        Each sample keeps its own plane number and its own zero runs for the
        stored-byte check; the pixel rule sees a row or column as zero only
        when it is zero in every sample. A finding carries the number of the
        first sample.

        :param flags: one ``(row_nonzero, col_nonzero)`` pair per sample.
        """
        import numpy as np

        plane = self.planes
        rows = cols = None
        for row_nonzero, col_nonzero in flags:
            own_rows = np.asarray(row_nonzero, dtype=bool).ravel()
            own_cols = np.asarray(col_nonzero, dtype=bool).ravel()
            runs = _zero_runs(own_rows, zero_tail_threshold(own_rows.size))
            if runs:
                self.zero_runs[self.planes] = (runs, int(own_rows.size), int(own_cols.size))
            rows = own_rows if rows is None else rows | own_rows
            cols = own_cols if cols is None else cols | own_cols
            self.planes += 1
        height, width = int(rows.size), int(cols.size)
        unit = self._units
        self._units += 1
        pattern = (rows.tobytes(), cols.tobytes())
        if self._first_pattern is None:
            self._first_pattern = pattern
        elif pattern != self._first_pattern:
            self._same_pattern = False
        if not height:
            return
        if not rows.any():
            self._empty.append((unit, ZeroTail(plane, 0, height - 1, height)))
            return
        self.any_nonzero = True
        first, length = _longest_zero_run(rows)
        zero_columns = width - int(np.count_nonzero(cols))
        row_shaped = zero_columns < zero_tail_threshold(width)
        if row_shaped:
            self._edges[unit] = (not rows[0], not rows[-1])
        if length >= zero_tail_threshold(height) and row_shaped:
            self._candidates.append(ZeroTail(plane, first, first + length - 1, height))

    def _cut_empty_planes(self, written_after: Optional[bool]) -> List[ZeroTail]:
        """The whole-zero planes whose run bears a cut edge (see the class docstring)."""
        cut: List[ZeroTail] = []
        run: list = []
        for index, (unit, tail) in enumerate(self._empty):
            run.append((unit, tail))
            following = self._empty[index + 1] if index + 1 < len(self._empty) else None
            if following is not None and following[0] == unit + 1:
                continue
            before = self._edges.get(run[0][0] - 1, (False, False))[1]
            after = self._edges.get(unit + 1, (False, False))[0]
            at_end = unit == self._units - 1
            if before or after or (at_end and written_after is not True):
                cut.extend(found for _unit, found in run)
            run = []
        return cut

    def empty_at_end(self) -> List[int]:
        """The plane numbers of the whole-zero planes that end the file, last first."""
        planes: List[int] = []
        for unit, tail in reversed(self._empty):
            if unit != self._units - 1 - len(planes):
                break
            planes.append(tail.plane)
        return planes

    def result(self, written_after: Optional[bool] = None) -> ZeroTailScan:
        """The verdict over every plane added.

        :param written_after: True when the file holds written (non-zero)
            bytes after the end of its pixel data, so whole-zero planes that
            end the file are not an unwritten tail; None when unknown (pixels
            with no file), which judges them as a cut.
        """
        footprint = self._units >= 2 and self._same_pattern
        found = sorted(self._candidates + self._cut_empty_planes(written_after),
                       key=lambda tail: tail.plane)
        tails = tuple(found) if self.any_nonzero and not footprint else ()
        return ZeroTailScan(self.planes, tails, self.planes > 0 and not self.any_nonzero)


def _judged_by_bytes(judge: _ZeroTailJudge, scan: ZeroTailScan, path: Optional[str],
                     every_page: bool = False) -> ZeroTailScan:
    """The pixel verdict, replaced by the stored bytes for every compressed plane (item 1184).

    The one place both the streamed check and the readers settle a run of
    all-zero rows (:data:`ZERO_TAIL_MIN_ROWS` or more). In a compressed TIFF
    such a run is a cut when any strip or tile overlapping it was not
    completely written: offset 0, no bytes, data past the end of the file, or
    zero bytes where compressed data belongs
    (:func:`spacr.tiff_io._unwritten_zero_planes`). Otherwise the zeros were
    compressed as image content and the plane is whole. This also holds for
    planes with zero columns and for planes sharing one zero pattern, which
    the pixel rule lets pass. Planes of an uncompressed file, and arrays with
    no TIFF behind them, keep the pixel verdict.

    :param judge: the judge, after its last plane.
    :param scan: its verdict from the pixels.
    :param path: the TIFF, or None.
    :param every_page: the planes were read from ``path`` page by page, every
        page of it; else they are those of its first series.
    :returns: the scan with the planes cut short.
    """
    if not judge.zero_runs or not judge.any_nonzero:
        return scan
    if not every_page and not _is_tiff_file(path):
        return scan
    from .tiff_io import _unwritten_zero_planes

    tails = {tail.plane: tail for tail in scan.tails}
    for plane, (judged, run) in _unwritten_zero_planes(
            path, judge.zero_runs, first_series=not every_page).items():
        if judged:
            tails.pop(plane, None)
            if run is not None:
                tails[plane] = ZeroTail(plane, run[0], run[1], judge.zero_runs[plane][1])
    return ZeroTailScan(scan.planes, tuple(tails[p] for p in sorted(tails)), scan.all_zero)


def _zero_runs(row_nonzero, shortest: int) -> List[Tuple[int, int]]:
    """``(first, last)`` of every run of at least ``shortest`` False entries."""
    import numpy as np

    edges = np.diff(np.concatenate(([0], (~row_nonzero).astype(np.int8), [0])))
    return [(int(a), int(b) - 1) for a, b in zip(np.flatnonzero(edges == 1),
                                                 np.flatnonzero(edges == -1))
            if b - a >= shortest]


def _longest_zero_run(row_nonzero):
    """``(first_row, length)`` of the longest run of False entries; the first such run on a tie."""
    import numpy as np

    edges = np.diff(np.concatenate(([0], (~row_nonzero).astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    if not starts.size:
        return 0, 0
    lengths = np.flatnonzero(edges == -1) - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(lengths[best])


def _plane_flags(plane):
    """Per-row and per-column "holds a non-zero pixel" flags of one (Y, X) plane."""
    import numpy as np

    plane = np.asarray(plane)
    plane = plane.reshape(plane.shape[0], -1)
    nonzero = plane != 0
    return nonzero.any(axis=1), nonzero.any(axis=0)


def _planes_yx(array, axes: str = "", separate: bool = False):
    """``array`` as a sequence of (Y, X) planes, without copying the pixels.

    :param array: an image read from a raw file.
    :param axes: its axis letters (the series axes from tifffile) when known; the
        rows are the ``Y`` axis and the columns everything after it. Without
        them the last two axes are taken as Y and X, except a 3-D array whose
        last axis has 3 or 4 entries, which is read as colour samples (YXS).
    :param separate: the file stores its samples as separate planes although
        the array holds them last (Pillow moves them there).
    :returns: ``(planes, samples)`` where ``planes`` iterates the planes and
        every ``samples`` planes in a row are the interleaved samples of one
        page (1 when none are interleaved).
    """
    import numpy as np

    array = np.asarray(array)
    if array.ndim < 2:
        return [], 1
    samples = 1
    letters = str(axes or "").upper()
    if len(letters) == array.ndim and "Y" in letters and "X" in letters:
        y, x = letters.index("Y"), letters.index("X")
        moved = np.moveaxis(array, (y, x), (-2, -1))
        if letters[-1] == "S":
            samples = array.shape[-1]
    elif array.ndim == 3 and array.shape[-1] in (3, 4) and array.shape[0] > 4:
        moved = np.moveaxis(array, -1, 0)
        samples = array.shape[-1]
    else:
        moved = array
    flat = moved.reshape((-1,) + moved.shape[-2:])
    return (flat[i] for i in range(flat.shape[0])), 1 if separate else max(1, samples)


def _judge_planes(judge: _ZeroTailJudge, planes, samples: int) -> None:
    """Feed :func:`_planes_yx` to the judge, the interleaved samples of a page together."""
    group: list = []
    for plane in planes:
        group.append(_plane_flags(plane))
        if len(group) == samples:
            judge.add_samples(group)
            group = []


def zero_tails_in_array(array, axes: str = "", path: Optional[str] = None) -> ZeroTailScan:
    """The item 1184 check on pixels already in memory (the path the readers take).

    :param array: the image as read.
    :param axes: its axis letters when known (see :func:`_planes_yx`).
    :param path: the TIFF the pixels came from, when there is one; lets
        whole-zero planes at the end be told from an unwritten tail
        (:func:`_written_after_pixels`), and the zero rows of a compressed
        file be judged by its stored bytes (:func:`_judged_by_bytes`).
    :returns: the scan; planes are counted in the order of the
        non-image axes of the array, flattened.
    """
    judge = _ZeroTailJudge()
    separate = False
    if not axes and path and getattr(array, "ndim", 0) > 2 and _is_tiff_file(path):
        from .tiff_io import _array_layout

        axes, separate = _array_layout(path, array.shape)
    _judge_planes(judge, *_planes_yx(array, axes, separate))
    after = None
    if path and judge.empty_at_end():
        after = _written_after_pixels(path, judge.empty_at_end(), first_series=True)
    return _judged_by_bytes(judge, judge.result(after), path)


#: Bytes after the pixel data read to look for written TIFF directories.
_AFTER_PIXELS_PROBE = 1 << 20


def _is_tiff_file(path: Optional[str]) -> bool:
    """Whether ``path`` names an existing file with a TIFF suffix."""
    return bool(path) and str(path).lower().endswith(RAW_SUFFIXES) and os.path.isfile(path)


def _written_after_pixels(path: str, planes: Sequence[int] = (),
                          first_series: bool = False) -> Optional[bool]:
    """Whether ``path`` holds any non-zero byte after the end of its pixel data.

    A copy cut short leaves zeros from the cut to the end of the file, over
    the TIFF directories tifffile, ImageJ and most writers put after the
    pixels. Written directories there mean the bytes after the last plane
    were written, so whole-zero last planes are padding, not an unwritten
    tail (cired10). False when the pixels end the file or only zeros follow;
    None when the file is not a readable TIFF.

    Samples stored as separate planes need not be stored in their order (item
    1184e): when the whole-zero ``planes`` are stored before other pixels, a
    non-zero pixel after them was written later, so their zeros are content.

    :param path: the TIFF.
    :param planes: the whole-zero planes that end the image.
    :param first_series: count the planes over the first series only.
    :returns: True, False or None.
    """
    if not _is_tiff_file(path):
        return None
    from .tiff_io import _separate_planes_end, _tiff_pixel_end

    try:
        end = _tiff_pixel_end(path)
        start = _separate_planes_end(path, planes, first_series=first_series) if planes else None
        with open(path, "rb") as handle:
            if start is not None and start < end:
                handle.seek(start)
                while start < end:
                    data = handle.read(min(_AFTER_PIXELS_PROBE, end - start))
                    if not data:
                        break
                    if any(data):
                        return True
                    start += len(data)
            handle.seek(end)
            after = handle.read(_AFTER_PIXELS_PROBE)
    except Exception:  # noqa: BLE001 - an unreadable header leaves the question open
        return None
    return any(after)


def zero_tail_message(path: str, tails: Sequence[ZeroTail]) -> str:
    """The one-line refusal for a file cut short: file, planes, rows and the fix.

    :param path: the file.
    :param tails: its planes cut short (:class:`ZeroTail`).
    :returns: the message, ending in "re-download this tile and run again".
    """
    parts = "; ".join(t.describe() for t in tails)
    return (f"{path}: {parts} (a copy cut short and padded with zeros); "
            f"{ZERO_TAIL_HINT}")


def refuse_zero_tail(path: str, array, axes: str = "") -> None:
    """Raise when an image just read has a long all-zero row run on some plane (items 1184, 1184b).

    Costs one pass over pixels the caller already holds, one plane at a time.

    :param path: the file the pixels came from, named in the error.
    :param array: the pixels.
    :param axes: the axis letters when known.
    :raises RawIntegrityError: naming the file, plane and rows, and saying
        "re-download this tile".
    """
    scan = zero_tails_in_array(array, axes, path=str(path))
    if scan.tails:
        raise RawIntegrityError(zero_tail_message(str(path), scan.tails))


def _stream_zero_tails(path: str) -> ZeroTailScan:
    """Read ``path`` one page at a time and judge every page (no strict wrapper)."""
    from .tiff_io import iter_page_arrays

    judge = _ZeroTailJudge()
    for page, axes in iter_page_arrays(path):
        _judge_planes(judge, *_planes_yx(page, axes))
    after = None
    if judge.empty_at_end():
        after = _written_after_pixels(path, judge.empty_at_end())
    return _judged_by_bytes(judge, judge.result(after), path, every_page=True)


_SCAN_CACHE: dict = {}
_SCAN_CACHE_LIMIT = 100_000
_scan_lock = threading.Lock()


def scan_zero_tails(path: str) -> ZeroTailScan:
    """The item 1184 check streamed page by page, cached by size and modification time.

    Holds one decoded page at a time (one plane of a multi-page TIFF or
    OME-TIFF, or the samples of one planar page, each judged as a plane),
    never the whole tile. TIFF, OME-TIFF and BigTIFF only; ND2 and
    other formats have no cheap per-page read here and are checked only when
    a reader has the pixels (:func:`refuse_zero_tail`).

    :param path: the TIFF.
    :returns: the scan; a file unchanged since its last scan is not read again,
        unless that scan raised a tifffile warning.
    :raises Exception: whatever ``tifffile`` raises on a damaged file (wrap in
        :func:`strict_tiff_read` to turn that into :class:`RawIntegrityError`).
    """
    path = str(path)
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
    with _scan_lock:
        hit = _SCAN_CACHE.get(key)
    if hit is not None:
        return hit
    sink = getattr(_local, "sink", None)
    before = (len(sink) if sink is not None else 0), _collector.unowned
    scan = _stream_zero_tails(path)
    if before != ((len(sink) if sink is not None else 0), _collector.unowned):
        return scan
    with _scan_lock:
        if len(_SCAN_CACHE) >= _SCAN_CACHE_LIMIT:
            _SCAN_CACHE.clear()
        _SCAN_CACHE[key] = scan
    return scan


#: What was read of a file: ``(kind, path) -> (size, mtime_ns, value)`` (item 1263).
_FILE_FACTS: dict = {}
_FILE_FACTS_LIMIT = 400_000
_file_facts_lock = threading.Lock()


#: A file changed this recently is asked again: a second change within one tick
#: of the clock of the file system would leave size and time as they were.
_FILE_FACT_AGE_NS = 2_000_000_000


def _file_fact(kind: str, path: str, read: Callable[[], Any],
               keep: Callable[[Any], bool] = lambda value: True) -> Any:
    """``read()`` of one file, or what it gave before for the same path, size and modification time (item 1263).

    The checks, the placement and the hashes of a run ask the same files the
    same questions; each file is opened for the answer once per process.

    :param kind: what is read, such as ``"tiff_header"``.
    :param path: the file.
    :param read: gives the value; an exception is passed on and not kept.
    :param keep: whether a value is kept; False asks the file again next time.
    :returns: the value; the caller must not change it.
    """
    path = os.path.abspath(str(path))
    try:
        stat = os.stat(path)
    except OSError:
        return read()
    stamp = (stat.st_size, stat.st_mtime_ns)
    with _file_facts_lock:
        held = _FILE_FACTS.get((kind, path))
    if held is not None and held[:2] == stamp:
        return held[2]
    value = read()
    if not keep(value) or time.time_ns() - stat.st_mtime_ns < _FILE_FACT_AGE_NS:
        return value
    with _file_facts_lock:
        if len(_FILE_FACTS) >= _FILE_FACTS_LIMIT:
            _FILE_FACTS.clear()
        _FILE_FACTS[(kind, path)] = (*stamp, value)
    return value


_READ_WORKERS: "contextvars.ContextVar[int]" = contextvars.ContextVar(
    "spacr_raw_read_workers", default=1)


@contextmanager
def _reading_files(workers: int) -> Iterator[None]:
    """Have the checks and indexes inside the block open ``workers`` raw files at once (item 1263).

    :param workers: from a worker setting of the run; one file at a time outside a block.
    """
    token = _READ_WORKERS.set(max(1, int(workers)))
    try:
        yield
    finally:
        _READ_WORKERS.reset(token)


def _read_files(read: Callable[[str], Any], paths: Iterable[str]) -> List[Any]:
    """``read(path)`` of every path, several at a time, results in the order of ``paths`` (item 1263).

    :param read: called once per path, on a reader thread inside :func:`_reading_files`.
    :param paths: the files.
    :returns: the values; the first exception in path order is raised.
    """
    return list(_read_in_order(read, paths))


def _read_in_order(read: Callable[[Any], Any], items: Iterable[Any],
                   workers: Optional[int] = None) -> Iterator[Any]:
    """``read(item)`` of every item in the order given, each handed on when its turn comes (item 1263).

    The readers run ahead of the caller by at most twice the number of
    threads, so what is held stays bounded whatever the number of items.

    :param read: called once per item, on a reader thread when there are several.
    :param items: files, or fields of several files.
    :param workers: how many are read at once; None for the number of :func:`_reading_files`.
    :returns: an iterator of the values; an exception is raised at its item,
        and what was not started then is not read.
    """
    items = list(items)
    workers = min(_READ_WORKERS.get() if workers is None else int(workers), len(items))
    if workers <= 1:
        yield from map(read, items)
        return
    pool = ThreadPoolExecutor(workers, thread_name_prefix="spacr-raw-read")
    try:
        ahead: deque = deque()
        for item in items:
            if len(ahead) >= 2 * workers:
                yield ahead.popleft().result()
            ahead.append(pool.submit(read, item))
        while ahead:
            yield ahead.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _default_key(path: str) -> str:
    """The group of a file when none is given: its name with the digits stripped."""
    return re.sub(r"\d+", "", os.path.basename(path))


def _markers_of(path: str) -> List[str]:
    """The unfinished-download files that sit beside ``path``."""
    return [path + m for m in PARTIAL_MARKERS if os.path.exists(path + m)]


_local = threading.local()


class _Collector(logging.Handler):
    """Keeps the tifffile warnings raised on the thread that is inside a strict read.

    ``tifffile`` decodes the tiles of a compressed page on threads of its own.
    A warning from such a thread names the page but not the file, so it cannot
    be given to one read; :attr:`unowned` counts it, and
    :func:`strict_tiff_read` decodes its own file again on its own thread.
    """

    unowned = 0

    def emit(self, record):
        """Keep a warning or error for this thread's open strict read, or count it."""
        if record.levelno < logging.WARNING:
            return
        sink = getattr(_local, "sink", None)
        if sink is not None:
            sink.append(record.getMessage())
        else:
            self.unowned += 1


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


#: The tifffile warnings of a Micro-Manager tile whose file was renamed (item 1184e).
#:
#: The first says that the name no longer gives the prefix of the acquisition,
#: so tifffile does not look for its other files; the second always follows it,
#: because the summary counts the positions of the whole acquisition. Neither
#: says anything about the bytes of this file, so :func:`_warned_damage` asks the
#: plane index of the file. Every other warning of tifffile still refuses.
RENAMED_STACK_WARNINGS = ("MMStack file name is invalid", "MMStack series is missing files")


def _warned_damage(path: str, seen: Sequence[str]) -> Optional[str]:
    """Why the tifffile warnings ``seen`` refuse ``path``, or None for a whole renamed tile.

    :param path: the file read.
    :param seen: the warnings, in order.
    :returns: the reason, or None when there is none.
    """
    other = [text for text in seen if not any(w in text for w in RENAMED_STACK_WARNINGS)]
    if any(RENAMED_STACK_WARNINGS[0] in text for text in seen):
        from .tiff_io import _micromanager_gap

        try:
            gap = _micromanager_gap(path)
        except Exception as caught:  # noqa: BLE001 - an index that cannot be read proves nothing
            gap = f"its Micro-Manager plane index cannot be read ({type(caught).__name__}: {caught})"
        if gap or not other:
            return gap
    return f"tifffile warned: {(other or seen)[0]}" if seen else None


def _decode_on_this_thread(path: str) -> None:
    """Decode every page of a TIFF without helper threads, so that its warnings are collected.

    :param path: the file; one that is not a TIFF is left alone.
    """
    from .tiff_io import read_every_page

    if str(path).lower().endswith(RAW_SUFFIXES):
        read_every_page(path, maxworkers=1)


def strict_tiff_read(path: str, read: Callable[[], Any]) -> Any:
    """Run a TIFF read and raise when ``tifffile`` warned or failed.

    :param path: the file being read, named in the error.
    :param read: a no-argument callable doing the read.
    :returns: what ``read`` returns, unchanged.
    :raises RawIntegrityError: when the read raised or ``tifffile`` warned
        (invalid page offset, invalid metadata and the like); the message
        names the file. Resource exhaustion (memory, too many open files,
        :func:`spacr.runctx._is_overload_failure`) is not a damaged file and
        passes through unchanged. The warnings of a renamed Micro-Manager
        tile (:data:`RENAMED_STACK_WARNINGS`) raise only when its own plane
        index shows planes missing. A warning from a decoding thread of
        tifffile (a tile shorter than its size, which tifffile pads since
        2026.12 instead of raising) is settled by a second decode of this
        file on the calling thread.
    """
    try:
        with _tifffile_warnings() as seen:
            before = _collector.unowned
            value = read()
            if not seen and _collector.unowned != before:
                _decode_on_this_thread(path)
    except MemoryError:
        raise
    except Exception as caught:
        from .runctx import _is_overload_failure

        if _is_overload_failure(caught):
            raise
        raise RawIntegrityError(
            f"{path} is truncated or damaged ({type(caught).__name__}: {caught}); "
            f"{REFETCH_HINT}") from caught
    damage = _warned_damage(path, seen)
    if damage:
        raise RawIntegrityError(f"{path} is truncated or damaged ({damage}); {REFETCH_HINT}")
    return value


def deep_problems(path: str) -> List[Problem]:
    """Read every page of one TIFF once: fails to read, or cut short (items 1140, 1184).

    The page count is read from the headers first (:func:`_pages_missing`): a
    copy cut on a plane boundary is named as such before any pixel is
    decoded, as tifffile releases differ in how they decode the zeroed
    directory after the cut (an empty page, or a ValueError since
    2026.11). Then one streamed pass (:func:`scan_zero_tails`) both decodes
    every page, which a damaged file fails or warns on, and judges the
    all-zero rows of each page.

    :param path: the TIFF.
    :returns: ``[]`` when the file is whole; otherwise one :class:`Problem`
        of kind ``"unreadable"`` or ``"zero_tail"``. A file zero everywhere is
        not a problem here (``spacr check-raw`` lists it as ``all_zero``).
    """
    path = str(path)
    cut = _cut_on_a_plane(path)
    if cut is not None:
        return [cut]
    try:
        scan = strict_tiff_read(path, lambda: scan_zero_tails(path))
    except RawIntegrityError as caught:
        return [Problem(path, "unreadable", str(caught))]
    if scan.tails:
        return [Problem(path, "zero_tail",
                        "; ".join(t.describe() for t in scan.tails)
                        + f" (a copy cut short and padded with zeros); {ZERO_TAIL_HINT}")]
    return []


def _cut_on_a_plane(path: str) -> Optional[Problem]:
    """The problem of a TIFF with fewer pages than its metadata declares, from its headers, or None."""
    try:
        missing = strict_tiff_read(path, lambda: _pages_missing(path))
    except RawIntegrityError as caught:
        return Problem(path, "unreadable", str(caught))
    if not missing:
        return None
    declared, found = missing
    return Problem(path, "unreadable",
                   f"{path}: its metadata declares {declared} pages but only {found} "
                   f"can be read (a copy cut short: the directories of the later "
                   f"pages are zeros); {ZERO_TAIL_HINT}")


def unread_exclusions(paths: Iterable[str], stacks: Iterable[str]) -> dict:
    """What :func:`raw_exclusions` leaves out and a strict read of the pixels would let pass (item 1276).

    For a run that reads every one of these files itself, each through the
    full check (header, data past the end, tifffile warnings, all-zero last
    rows). Two things the pixels do not show: an unfinished-download marker
    beside the file, and a stack cut on a plane boundary, whose earlier
    planes read without a fault. Everything else is refused by the read, with
    the same outcome for the field. So one folder listing replaces a size and
    a header of every file, minutes over a network folder.

    :param paths: the raw files.
    :param stacks: those of them that hold several planes; their headers are read.
    :returns: as :func:`raw_exclusions`.
    """
    files = [str(p) for p in paths]
    marked = {folder: {name for name in os.listdir(folder or ".")
                       if name.endswith(PARTIAL_MARKERS)}
              for folder in sorted({os.path.dirname(path) for path in files})
              if os.path.isdir(folder or ".")}
    found = [Problem(path, "partial_marker",
                     f"unfinished download ({os.path.basename(path) + mark} exists)")
             for path in files for mark in PARTIAL_MARKERS
             if os.path.basename(path) + mark in marked.get(os.path.dirname(path), ())]
    found += filter(None, _read_files(_cut_on_a_plane, [
        path for path in map(str, stacks) if os.path.isfile(path)]))
    return {os.path.normpath(p.path): {"path": p.path, "kind": p.kind, "reason": p.detail}
            for p in reversed(found)}


def _pages_missing(path: str) -> Optional[Tuple[int, int]]:
    """``(declared, found)`` pages of a TIFF cut on a plane boundary, or None (:func:`spacr.tiff_io._tiff_page_shortfall`)."""
    if not str(path).lower().endswith(RAW_SUFFIXES):
        return None
    from .tiff_io import _tiff_page_shortfall

    return _tiff_page_shortfall(path)


def tiff_header(path: str, past_end: bool = True, handle: Any = None) -> Tuple[List[str], Optional[tuple]]:
    """Check every page's strip or tile table against the file, from the tags alone (item 1214).

    A file can be full size, open without a warning and still give wrong
    pixels when a tag is damaged: Funk plate D B1 cycle 6 CY3 holds 25 files
    whose StripOffsets is 0 instead of 318, which tifffile reads from the
    start of the file (2.19 M pixels differ). For each page this checks that
    every data offset of a non-empty strip or tile is past the header (byte 8
    or later, byte 16 in a BigTIFF), that ``offset + bytecount`` lies within the file, and, for
    uncompressed strips, that the byte counts sum to the page's
    rows x columns x samples x bits / 8 (tiles: at least that). Compressed
    data is bounded by the file size only.

    :param path: the TIFF.
    :param past_end: also report data that runs past the end of the file.
        The reader passes False: tifffile fails such a read on its own and
        names the short read.
    :param handle: the file already open, or None to open it.
    :returns: ``(problems, fingerprint)``: one-line reasons, empty for a
        whole file, and ``(pages, strips per page, rows per strip, first data
        offset, dtype, shape, compression)`` of the first page, which
        :func:`_shallow_problems` compares within a channel group; the
        fingerprint is None when the header cannot be read.
    """
    from .tiff_io import tiff_strip_table

    path = str(path)
    if handle is None:
        found, fingerprint = _file_fact(
            f"tiff_header:{path}:{bool(past_end)}", path,
            lambda: _tiff_header_once(path, past_end, tiff_strip_table),
            keep=lambda value: value[1] is not None)
        return list(found), fingerprint
    return _tiff_header_once(path, past_end, tiff_strip_table, handle)


def _tiff_header_once(path: str, past_end: bool, tiff_strip_table: Callable,
                      handle: Any = None) -> Tuple[List[str], Optional[tuple]]:
    """:func:`tiff_header` without the record of earlier answers."""
    problems: List[str] = []

    def _scan():
        """Collect the faults of the strip table and return its fingerprint."""
        found, fingerprint = tiff_strip_table(path, past_end=past_end, handle=handle)
        problems.extend(found)
        return fingerprint

    try:
        fingerprint = strict_tiff_read(path, _scan)
    except RawIntegrityError as caught:
        return [str(caught)], None
    return problems, fingerprint


def header_message(path: str, problems: Sequence[str]) -> str:
    """The one-line refusal of a file whose TIFF header is damaged.

    :param path: the file.
    :param problems: what is wrong with it, one reason each (:func:`tiff_header`).
    :returns: the message, ending in how to get the file again.
    """
    return (f"{path} has a damaged TIFF header ({'; '.join(problems)}); the pixels it "
            f"gives are not the acquired ones; {REFETCH_HINT}")


def refuse_bad_header(path: str, handle: Any = None) -> Optional[str]:
    """Raise when a TIFF's strip or tile table does not fit the file (item 1214, :func:`tiff_header`).

    Data past the end of the file, and a header that cannot be read, are
    left to the read itself, which fails on them and names the cause. With
    ``handle`` the reader must raise the returned reason when its own read
    does not fail: the open file keeps its pages, so tifffile does not warn
    a second time.

    :param path: the TIFF.
    :param handle: the file already open as a ``tifffile.TiffFile``, so that
        a reader opens it once; None opens it here.
    :returns: why the header could not be read, or None.
    :raises RawIntegrityError: naming the file and the first problem.
    """
    problems, fingerprint = tiff_header(path, past_end=False, handle=handle)
    if problems and fingerprint is not None:
        raise RawIntegrityError(header_message(str(path), problems))
    return problems[0] if problems else None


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
                    deep: Any = False) -> List[Problem]:
    """Find raw files that are partial downloads, size outliers or unreadable.

    :param paths: the raw files.
    :param group_key: maps a path to its group (same channel or name
        pattern); the default is the file name with digits stripped.
    :param deep: also read every page of every TIFF, one page at a time,
        and flag the file when the read fails, ``tifffile`` warns or a plane
        ends in an all-zero tail (slow; reads all pixels once). ``"outliers"``
        reads only the size outliers whose TIFF layout passed the header
        check, and the files whose layout is in the minority of their group
        (item 1214), at the cost of the headers of the rest.
    :returns: the problems, empty when every file passes. A file is flagged
        when a sibling ``*.lftp-pget-status``, ``*.part``, ``*.crdownload``,
        ``*.aria2`` or ``*.download`` exists, when its TIFF header is damaged
        (:func:`tiff_header`, kind ``"bad_header"``, item 1214), when its size is below 50 % of
        the median of its group (groups of 5 or more only) AND its TIFF
        layout confirms it is cut short (:func:`_structure_problem`; a small
        but complete compressed TIFF passes), or, with ``deep``, when
        reading it fails or, item 1184, when a plane ends in an all-zero
        tail (:func:`deep_problems`; kind ``"zero_tail"``).
    """
    files = [str(p) for p in paths]
    problems, flagged, suspects = _shallow_problems(files, group_key)
    full: List[str] = []
    if deep == "outliers":
        full = [path for path in suspects if path not in flagged]
    elif deep:
        full = [path for path in files
                if path not in flagged and path.lower().endswith(RAW_SUFFIXES)]
    for found in _read_files(deep_problems, full):
        problems.extend(found)
    return problems


def _shallow_problems(paths: Iterable[str],
                      group_key: Optional[Callable[[str], Any]] = None):
    """Markers and size outliers, no pixels read: ``(problems, flagged, suspects)``.

    ``suspects`` are to be read in full before anything is said of them: the
    size outliers whose TIFF layout is complete, and the files whose layout
    is in the minority of their group (:func:`_fingerprint_outliers`).
    """
    key = group_key or _default_key
    files = [str(p) for p in paths]
    problems: List[Problem] = []
    flagged = set()
    suspects: List[str] = []
    sizes = {}
    prints: dict = {}
    names: dict = {}
    for folder in {os.path.dirname(path) for path in files}:
        try:
            names[folder] = {n for n in os.listdir(folder or ".") if n.endswith(PARTIAL_MARKERS)}
        except OSError:
            names[folder] = None

    def _on_disk(path):
        """The unfinished-download files beside ``path``, and its size or None."""
        beside = names[os.path.dirname(path)]
        marks = (_markers_of(path) if beside is None or any(
            os.path.basename(path) + m in beside for m in PARTIAL_MARKERS) else [])
        try:
            return marks, os.path.getsize(path)
        except OSError:
            return marks, None

    for path, (marks, size) in zip(files, _read_files(_on_disk, files)):
        if marks:
            flagged.add(path)
            problems.append(Problem(path, "partial_marker",
                                    f"unfinished download ({os.path.basename(marks[0])} exists)"))
        if size is not None:
            sizes[path] = size
    groups: dict = {}
    for path, size in sizes.items():
        groups.setdefault(key(path), []).append((path, size))
    for members in groups.values():
        if len(members) < MIN_GROUP:
            continue
        median = statistics.median(s for _p, s in members)
        small = [(path, size) for path, size in members
                 if median > 0 and size < OUTLIER_FRACTION * median and path not in flagged]
        reasons = _read_files(_structure_problem, [path for path, _size in small])
        for (path, size), reason in zip(small, reasons):
            if path not in flagged:
                if reason is None:
                    if path.lower().endswith(RAW_SUFFIXES):
                        suspects.append(path)
                    continue
                flagged.add(path)
                problems.append(Problem(
                    path, "size_outlier",
                    f"{size:,} bytes where the median of {len(members)} like files is "
                    f"{int(median):,}"))
    tiffs = [path for path in sizes
             if path not in flagged and path.lower().endswith(RAW_SUFFIXES)]
    for path, (bad, fingerprint) in zip(tiffs, _read_files(tiff_header, tiffs)):
        prints[path] = fingerprint
        if bad:
            flagged.add(path)
            problems.append(Problem(path, "bad_header", header_message(path, bad))
                            if prints[path] is not None
                            else Problem(path, "unreadable", bad[0]))
    suspects.extend(path for path in _fingerprint_outliers(prints, key, flagged)
                    if path not in suspects)
    return problems, flagged, suspects


def _fingerprint_outliers(prints: dict, key: Callable[[str], Any], flagged: set) -> List[str]:
    """Files whose layout differs from their channel group's majority, to be read in full (item 1214).

    The layout is the fingerprint of :func:`tiff_header` without the data
    offset, which moves with the length of the description text. A group of
    :data:`MIN_GROUP` or more files is compared only when more than half of
    its files share one layout. A layout in the minority is no defect: a
    file written again by other software is valid beside the originals.
    """
    groups: dict = {}
    for path, fingerprint in prints.items():
        if path not in flagged and fingerprint is not None:
            groups.setdefault(key(path), []).append(
                (path, fingerprint[:3] + fingerprint[4:]))
    out: List[str] = []
    for members in groups.values():
        if len(members) < MIN_GROUP:
            continue
        tally: dict = {}
        for _path, layout in members:
            tally[layout] = tally.get(layout, 0) + 1
        common, count = max(tally.items(), key=lambda item: item[1])
        if count * 2 > len(members):
            out.extend(path for path, layout in members if layout != common)
    return out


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



#: The characters of a failure kept in a record. The text starts with the file
#: path, and the cause stands behind it, so the limit is far above the length
#: of a path (200 cut the cause off for files in deep folders).
_MAX_REASON = 2000


def guarded_read(read, *, path: str, phase: Optional[str] = None,
                 field: Any = None, retries: int = 1, raises: tuple = ()
                 ) -> Tuple[Any, Optional[dict]]:
    """THE one guard of a per-field image read (item 1117): retry once, then a failed record.

    Every per-field reader of the OPS phases (objects, decode, ph_segment,
    ph_measure and the flat-field workers), the raw read of Make Masks and the
    field read of Measure read through this (``ops_engine._guarded_field_read``
    is this function), so a file that cannot be read is a field left out, not
    a well or a run lost. One bad
    phenotype TIFF ("TiffFrame ... missing required tags", then tifffile's
    "incompatible keyframe", a RuntimeError the earlier handlers did not
    name) ended a whole well; any ``Exception`` is caught here, because
    the file is damaged whatever tifffile calls it. A memory-overload failure
    is not a damaged file and is raised, as before.

    :param read: a no-argument callable doing the read.
    :param path: the file, for the record.
    :param phase: the phase, for the record (None when the caller sets it).
    :param field: the site, for the record (None when not known).
    :param retries: how many more times to try after a failure (default 1).
    :param raises: exception types that are raised, not recorded: a run set
        up wrongly is not a damaged file (none for OPS).
    :returns: ``(value, None)``, or ``(None, record)`` with the record
        ``{"phase", "site", "path", "reason"}`` (reason: exception type and
        message, at most 200 characters; ``raw_excluded: ...`` for a file the
        raw preflight excluded, item 1214, ``raw_read_error: ...`` for a
        damaged file found on reading).
    """
    failure: Optional[BaseException] = None
    for _ in range(int(retries) + 1):
        try:
            return read(), None
        except Exception as caught:
            from .runctx import _is_overload_failure

            if _is_overload_failure(caught) or isinstance(caught, raises):
                raise
            failure = caught
    label = ("raw_excluded" if isinstance(failure, RawExcludedError)
             else "raw_read_error" if isinstance(failure, RawIntegrityError)
             else type(failure).__name__)
    return None, {"phase": phase, "site": field, "path": str(path),
                  "reason": f"{label}: {failure}"[:_MAX_REASON]}

def raw_exclusions(paths: Iterable[str], *,
                   group_key: Optional[Callable[[str], Any]] = None) -> dict:
    """The raw files a run leaves out before reading them (items 1140, 1214).

    THE check before a run, for OPS, Make Masks and Measure alike:
    :func:`check_raw_files` with ``deep="outliers"``.

    :param paths: the raw files.
    :param group_key: see :func:`check_raw_files`.
    :returns: normalised path -> ``{"path", "kind", "reason"}``, one per
        :class:`Problem`.
    """
    return {os.path.normpath(p.path): {"path": p.path, "kind": p.kind, "reason": p.detail}
            for p in check_raw_files(paths, group_key=group_key, deep="outliers")}


_LEFT_OUT_FILES: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar(
    "spacr_raw_left_out_files", default=None)


@contextmanager
def leaving_out(found: Optional[dict]) -> Iterator[None]:
    """Have :func:`checked_raw_read` refuse the files of ``found`` while the block runs.

    :param found: from :func:`raw_exclusions`; None or empty leaves every file in.
    """
    token = _LEFT_OUT_FILES.set(dict(found or {}))
    try:
        yield
    finally:
        _LEFT_OUT_FILES.reset(token)


def checked_raw_read(path: str, read: Callable[[], Any]) -> Any:
    """``read()`` of one raw image, under the checks OPS reads its tiles with (items 1184, 1214).

    A file the check before the run left out (:func:`leaving_out`) is not
    opened: :class:`RawExcludedError`. A TIFF whose strip or tile table does
    not fit the file is refused before its pixels are read
    (:func:`refuse_bad_header`). A plane cut short, with an all-zero tail,
    is refused after (:func:`refuse_zero_tail`).

    :param path: the file.
    :param read: returns the image of ``path``.
    :returns: the image.
    :raises RawIntegrityError: for a file left out or damaged.
    """
    excluded = (_LEFT_OUT_FILES.get() or {}).get(os.path.normpath(str(path)))
    if excluded is not None:
        raise RawExcludedError(str(path), excluded["kind"], excluded["reason"])
    if _is_tiff_file(path):
        unreadable = refuse_bad_header(path)
        if unreadable:
            raise RawIntegrityError(unreadable)
    image = read()
    refuse_zero_tail(path, image)
    return image


def note_left_out(record: dict, *, say: Callable[[str], None] = print, run: Any = None) -> None:
    """Say that a field was left out, and keep it with its reason in the open run's record.

    :param record: from :func:`guarded_read`: ``{"phase", "site", "path", "reason"}``.
    :param say: prints the line.
    :param run: the run record (:class:`spacr.run_journal.Run`); the one open
        on this thread when None.
    """
    from .run_journal import note_left_out_field

    say(f"{record.get('phase') or 'run'}: field {record.get('site')} left out "
        f"({record.get('reason')})")
    note_left_out_field(record, run)

#: First characters of the subfolder names that hold no tiles of a run (item 1214).
IGNORED_FOLDER_PREFIXES = ("_", ".")


def _walk_images_by_name(root: str, followlinks: bool) -> Iterator[Tuple[str, List[str], List[str]]]:
    """:func:`os.walk` that takes a name with an image suffix for a file and does not ask.

    A network folder may list names without their kind, and ``os.walk`` then
    asks for each of the thousands of tiles in a folder, a round trip each.
    """
    folders: List[str] = []
    names: List[str] = []
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                is_file = entry.name.lower().endswith(RAW_SUFFIXES)
                (names if is_file or not entry.is_dir() else folders).append(entry.name)
    except OSError:
        return
    yield root, folders, names
    for name in folders:
        path = os.path.join(root, name)
        if followlinks or not os.path.islink(path):
            yield from _walk_images_by_name(path, followlinks)


def walk_raw_folders(root: str, ignored: Optional[List[dict]] = None, *,
                     followlinks: bool = False,
                     images_by_name: bool = False) -> Iterator[Tuple[str, List[str]]]:
    """Walk a raw folder without its set-aside subfolders and hidden files (item 1214).

    THE rule of every search for sequencing or phenotype tiles: a subfolder
    whose name starts with ``_`` or ``.``, at any depth, is not entered, so
    files moved to ``_quarantine`` are no second acquisition. Only names
    below ``root`` count; ``root`` itself, and the folders above it, may have
    such a name.

    A FILE is left out only when its name starts with ``.``, such as the
    ``._name.tif`` companion macOS writes beside an image on some volumes,
    which holds no image. A file name may start with ``_``.

    :param root: the folder to search.
    :param ignored: when given, ``{"folder": path, "files": number of files
        in it and below}`` is appended for each subfolder not entered.
    :param followlinks: follow links to folders.
    :param images_by_name: a name with an image suffix is a file, not asked
        (:func:`_walk_images_by_name`).
    :returns: an iterator of ``(folder, file names)``.
    """
    for folder, folders, names in (_walk_images_by_name(str(root), followlinks) if images_by_name
                                   else os.walk(root, followlinks=followlinks)):
        aside = sorted(n for n in folders if n.startswith(IGNORED_FOLDER_PREFIXES))
        folders[:] = [n for n in folders if n not in aside]
        if ignored is not None:
            for name in aside:
                path = os.path.join(folder, name)
                ignored.append({"folder": path, "files": sum(
                    len(files) for _here, _below, files in os.walk(path))})
        yield folder, [n for n in names if not n.startswith(".")]


def raw_files_in(folder: str, *, recursive: bool = False,
                 ignored: Optional[List[dict]] = None) -> List[str]:
    """The raw TIFFs of ``folder``, sorted, without hidden files (names starting with ``.``).

    :param folder: the folder.
    :param recursive: also search subfolders (off by default: a run's own
        output folders hold masks, which are not raw images), without
        those :func:`walk_raw_folders` does not enter.
    :param ignored: when given, takes the subfolders not entered.
    :returns: paths ending in ``.tif``, ``.tiff`` or ``.btf``.
    """
    found = []
    for root, names in walk_raw_folders(folder, ignored if recursive else None):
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


CHECK_RAW_REPORT_COLUMNS = ("path", "kind", "detail")


def build_check_raw_parser() -> argparse.ArgumentParser:
    """Build the ``spacr check-raw`` argument parser.

    :returns: the parser.
    """
    parser = argparse.ArgumentParser(
        prog="spacr check-raw",
        description="Scan raw TIFF tiles for partial downloads and copies cut short "
                    "(an all-zero tail on a plane). Exits 1 when any tile is bad.")
    parser.add_argument("folder", help="Folder holding the raw tiles.")
    parser.add_argument("--recursive", action="store_true",
                        help="Also scan subfolders, except those whose name "
                             "starts with _ or . (listed, not scanned).")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Files read at the same time (default 1).")
    parser.add_argument("--report", default=None,
                        help="Write every finding to this CSV (path, kind, detail).")
    return parser


#: Findings of ``spacr check-raw`` that do not make a folder bad.
NOTE_KINDS = ("all_zero", "ignored_subfolder")


def _scan_one(path: str) -> List[Tuple[str, str, str]]:
    """Deep findings of one file: problems, plus an ``all_zero`` note."""
    rows = [(p.path, p.kind, p.detail) for p in deep_problems(path)]
    if not rows:
        try:
            if scan_zero_tails(path).all_zero:
                rows.append((path, "all_zero",
                             "every pixel of every plane is 0 (not refused; check the tile)"))
        except (OSError, RawIntegrityError):
            pass
    return rows


def scan_folder(folder: str, *, recursive: bool = False,
                jobs: int = 1) -> Iterator[Tuple[str, str, str]]:
    """Yield ``(path, kind, detail)`` for every finding in ``folder``, as found.

    :param folder: the folder.
    :param recursive: also scan subfolders.
    :param jobs: files read at the same time.
    :returns: an iterator; ``kind`` is a :class:`spacr.raw_integrity.Problem`
        kind or one of :data:`NOTE_KINDS` (a note, not a failure).
    """
    ignored: List[dict] = []
    files = raw_files_in(folder, recursive=recursive, ignored=ignored)
    for entry in ignored:
        yield (entry["folder"], "ignored_subfolder",
               f"{entry['files']} file(s) not checked: the folder name starts with _ or .")
    shallow = check_raw_files(files)
    flagged = {p.path for p in shallow}
    for p in shallow:
        yield p.path, p.kind, p.detail
    todo = [f for f in files if f not in flagged]
    workers = max(1, int(jobs))
    if workers == 1:
        for path in todo:
            yield from _scan_one(path)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(_scan_one, todo):
            yield from rows


def check_raw_main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``spacr check-raw <folder> [--recursive] [--jobs N] [--report out.csv]`` (item 1184).

    Prints one ``BAD <kind> <path>: <detail>`` line per bad tile and one
    ``NOTE all_zero <path>`` line per tile zero everywhere (not refused) and
    ``NOTE ignored_subfolder <path>`` line per subfolder not searched,
    and writes every finding to the CSV report as it is found.

    :param argv: arguments after ``check-raw``; ``sys.argv[1:]`` when None.
    :returns: 0 when every tile is whole, 1 when any is bad, 2 when the
        folder does not exist.
    """
    args = build_check_raw_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if not os.path.isdir(args.folder):
        print(f"spacr check-raw: {args.folder} is not a folder", file=sys.stderr)
        return 2
    report = None
    writer = None
    if args.report:
        report = open(args.report, "w", newline="", encoding="utf-8")
        writer = csv.writer(report)
        writer.writerow(CHECK_RAW_REPORT_COLUMNS)
    bad = 0
    try:
        for path, kind, detail in scan_folder(args.folder, recursive=args.recursive,
                                              jobs=args.jobs):
            if kind in NOTE_KINDS:
                print(f"NOTE {kind} {path}: {detail}")
            else:
                bad += 1
                print(f"BAD {kind} {path}: {detail}")
            if writer is not None:
                writer.writerow((path, kind, detail))
                report.flush()
    finally:
        if report is not None:
            report.close()
    print(f"{bad} bad tile(s)" + (f"; report: {args.report}" if args.report else ""))
    return 1 if bad else 0
