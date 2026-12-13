"""Canonical TIFF writing for spaCR's scientific image arrays."""

from __future__ import annotations

import contextlib
import os
from os import PathLike
from typing import Any, Union

import numpy as np
import tifffile

TiffPath = Union[str, PathLike[str]]

TIFF_FILE_ERROR: type = getattr(tifffile, "TiffFileError", ValueError)
TIFF_READ_ERRORS: tuple = (OSError, ValueError, TIFF_FILE_ERROR)

DEFAULT_PHOTOMETRIC = "minisblack"
DEFAULT_PLANARCONFIG = "contig"


def write_tiff(path: TiffPath, array: np.ndarray, **kwargs: Any) -> None:
    """Write a TIFF with an explicit, stable sample interpretation.

    spaCR arrays are scientific intensity planes or label masks, including
    arrays whose leading dimension happens to contain three or four planes.
    Tifffile historically guessed RGB for those shapes and is changing that
    guess. Declaring ``minisblack`` prevents channel/z/time stacks from being
    mislabeled as color, while ``contig`` makes the planar choice explicit.

    Callers writing a true display RGB image may override either value through
    ``photometric=`` and ``planarconfig=``. All other tifffile options (axes
    metadata, compression, BigTIFF, ImageJ compatibility, and so on) pass
    through unchanged.

    :param path: destination TIFF path.
    :param array: image, stack, or label array.
    :param kwargs: additional :func:`tifffile.imwrite` options.
    :returns: None.
    """
    kwargs.setdefault("photometric", DEFAULT_PHOTOMETRIC)
    kwargs.setdefault("planarconfig", DEFAULT_PLANARCONFIG)
    from .portable_paths import _long_path

    tifffile.imwrite(_long_path(path), np.asarray(array), **kwargs)


__all__ = [
    "DEFAULT_PHOTOMETRIC",
    "DEFAULT_PLANARCONFIG",
    "write_tiff",
]


def read_every_page(path: TiffPath) -> None:
    """Decode every page of a TIFF and discard the pixels: a full read check.

    :param path: the TIFF file.
    :raises Exception: whatever ``tifffile`` raises on a damaged file.
    """
    with tifffile.TiffFile(path) as handle:
        for page in handle.pages:
            page.asarray()


def iter_page_arrays(path: TiffPath):
    """Decode a TIFF one page at a time, yielding ``(array, axes)`` per page.

    Only the pixels of one page are held at a time, so a scan of a large
    multi-page tile (item 1184) costs about one plane of memory.

    :param path: the TIFF file.
    :returns: a generator of ``(ndarray, axes)``; ``axes`` is the axis letters
        of the page (``'YX'``, ``'SYX'``, ...), ``''`` when tifffile has none.
    :raises Exception: whatever ``tifffile`` raises on a damaged file.
    """
    with tifffile.TiffFile(path) as handle:
        for page in handle.pages:
            yield page.asarray(), str(getattr(page, "axes", "") or "")


#: Longest run of zero bytes accepted inside a compressed strip or tile (item 1184).
_STORED_ZERO_RUN = 16

#: Zero bytes at the end of a compressed strip or tile that mark it unfinished (item 1184).
_STORED_ZERO_END = 4

#: TIFF compression tags of the deflate family.
_DEFLATE_TAGS = (8, 32946, 50013)


def _stored_bytes_written(data: bytes, count: int, deflate: bool) -> bool:
    """Whether the stored bytes of one compressed strip or tile were all written (item 1184).

    False when bytes are missing, when all of them are zero, when the last
    :data:`_STORED_ZERO_END` are zero (the LZW end code and the deflate
    checksum are never zero), or when :data:`_STORED_ZERO_RUN` zero bytes in
    a row lie inside. The last test is not applied to deflate, which stores
    a long constant area as zero bytes; there the checksum fails the decoding
    of a strip with a hole before this is asked.

    :param data: the bytes read.
    :param count: the byte count the TIFF declares.
    :param deflate: True for the deflate family.
    :returns: True for complete compressed data.
    """
    if count <= 0 or len(data) < count or not any(data):
        return False
    if len(data) > _STORED_ZERO_END and not any(data[-_STORED_ZERO_END:]):
        return False
    return deflate or bytes(_STORED_ZERO_RUN) not in data


def unwritten_zero_rows(pages, plane: int, runs, height: int, width: int):
    """The first run of all-zero rows whose stored data was not written, in a compressed page (item 1184).

    Every strip or tile that overlaps a run is read as stored, before any
    decoding, so a horizontal predictor, the rows per strip and the byte
    width of the offsets (BigTIFF) do not matter. A strip that is only partly
    written counts as not written.

    :param pages: the open file's pages, in the order of the planes.
    :param plane: the plane index; a page holds one plane per sample.
    :param runs: the plane's ``(first, last)`` runs of all-zero rows.
    :param height: rows of the plane.
    :param width: columns of the plane.
    :returns: ``(judged, run)``; ``judged`` is False when the page is not
        compressed or does not match the plane, so the bytes say nothing, and
        ``run`` is the first unwritten run or None.
    """
    first_page = pages[0]
    samples = int(getattr(first_page.keyframe, "samplesperpixel", 1) or 1)
    number, sample = divmod(int(plane), samples)
    page = pages[number] if number < len(pages) else None
    if page is None:
        return False, None
    key = page.keyframe
    if (int(key.compression) == 1 or int(getattr(key, "imagedepth", 1) or 1) > 1
            or (int(key.imagelength), int(key.imagewidth)) != (int(height), int(width))):
        return False, None
    if key.is_tiled:
        rows, across = int(key.tilelength), -(-int(width) // int(key.tilewidth))
    else:
        rows, across = min(int(key.rowsperstrip or height), int(height)), 1
    per_sample = -(-int(height) // rows) * across
    start = sample * per_sample if samples > 1 and int(key.planarconfig) == 2 else 0
    offsets, counts = page.dataoffsets, page.databytecounts
    handle = page.parent.filehandle
    deflate = int(key.compression) in _DEFLATE_TAGS
    for first, last in runs:
        for index in range(start + first // rows * across,
                           start + (last // rows + 1) * across):
            offset = int(offsets[index]) if index < len(offsets) else 0
            count = int(counts[index]) if index < len(counts) else 0
            if offset <= 0 or count <= 0 or offset + count > handle.size:
                return True, (first, last)
            handle.seek(offset)
            if not _stored_bytes_written(handle.read(count), count, deflate):
                return True, (first, last)
    return True, None


def _unwritten_zero_planes(path: TiffPath, zero_runs, *, first_series: bool = False):
    """:func:`unwritten_zero_rows` for several planes of one file, opened once (item 1184).

    Only the page headers and the stored bytes under the runs are read; no
    pixel is decoded.

    :param path: the TIFF file.
    :param zero_runs: ``plane -> (runs, height, width)``.
    :param first_series: count the planes over the pages of the first series,
        as an array read from the file does, instead of over every page.
    :returns: ``plane -> (judged, run)``.
    :raises Exception: whatever ``tifffile`` raises on a damaged file.
    """
    with tifffile.TiffFile(path) as handle:
        pages = handle.series[0].pages if first_series else handle.pages
        return {plane: unwritten_zero_rows(pages, plane, runs, height, width)
                for plane, (runs, height, width) in zero_runs.items()}


def _array_layout(path: TiffPath, shape):
    """How an array read from a TIFF without its axes lies in the file (item 1184e).

    :param path: the TIFF file.
    :param shape: the shape of the array.
    :returns: ``(axes, separate)``: the axis letters of the first series when
        it has that shape, else ``''``; and True when the array is one page
        with its samples last although the file stores them as separate planes.
        ``('', False)`` when the file cannot say.
    """
    shape = tuple(int(v) for v in shape)
    try:
        with tifffile.TiffFile(path) as handle:
            series, page = handle.series[0], handle.pages.first
            if tuple(series.shape) == shape:
                return str(series.axes or ""), False
            separate = (int(page.planarconfig or 1) == 2
                        and shape == (page.imagelength, page.imagewidth, page.samplesperpixel))
    except Exception:  # noqa: BLE001 - the pixels are read already; only the layout stays unknown
        return "", False
    return "", separate


def _separate_planes_end(path: TiffPath, planes, *, first_series: bool = False):
    """The end, in bytes, of the stored pixels of some samples kept as separate planes (item 1184e).

    :param path: the TIFF file.
    :param planes: plane numbers; a page holds one plane per sample.
    :param first_series: count the planes over the pages of the first series.
    :returns: the largest end over ``planes``, or None unless every one is a
        sample of an uncompressed page with separate sample planes.
    :raises Exception: whatever ``tifffile`` raises on an unreadable header.
    """
    end = 0
    with tifffile.TiffFile(path) as handle:
        pages = handle.series[0].pages if first_series else handle.pages
        samples = int(handle.pages.first.samplesperpixel or 1)
        for plane in planes:
            number, sample = divmod(int(plane), samples)
            page = pages[number] if number < len(pages) else None
            if (page is None or samples < 2 or int(page.keyframe.planarconfig or 1) != 2
                    or int(page.keyframe.compression) != 1):
                return None
            per_sample = len(page.dataoffsets) // samples
            part = slice(sample * per_sample, (sample + 1) * per_sample)
            end = max([end, *(int(o) + int(c) for o, c in
                              zip(page.dataoffsets[part], page.databytecounts[part]))])
    return end


def _micromanager_gap(path: TiffPath):
    """What a Micro-Manager stack file lacks by its own metadata, or None when it is whole (item 1184e).

    The summary declares the channels, slices and frames of every position,
    and the index map lists the planes written to this file with the offset
    of each page. The file is whole when every position in it has all of its
    planes, each listed plane is a page of the declared size, and the stored
    bytes of each lie inside the file. Positions that are not in this file at
    all are other tiles. Planes of a position that are in no page here are in
    another file of a split stack, or were never written.

    :param path: the TIFF file.
    :returns: a one-line reason, or None.
    """
    with tifffile.TiffFile(path) as handle:
        metadata = handle.micromanager_metadata or {}
        summary, index = metadata.get("Summary"), metadata.get("IndexMap")
        if not summary or index is None or not len(index):
            return "its Micro-Manager metadata has no summary or plane index"
        index = np.asarray(index)
        try:
            declared = [int(summary[key]) for key in ("Channels", "Slices", "Frames")]
            frame = (int(summary["Height"]), int(summary["Width"]))
        except (KeyError, TypeError, ValueError):
            return "its Micro-Manager metadata does not declare the planes of a position"
        needed = int(np.prod(declared))
        for position in np.unique(index[:, 3]):
            rows = index[index[:, 3] == position][:, :3]
            held = {tuple(row) for row in rows.tolist()
                    if all(value < size for value, size in zip(row, declared))}
            if len(held) != needed or len(rows) != needed:
                return (f"its Micro-Manager metadata declares {declared[0]} channels x "
                        f"{declared[1]} slices x {declared[2]} frames = {needed} planes for "
                        f"position {int(position)}, this file holds {len(held)}; the stack "
                        f"continues in other files or was not finished")
        pages = {int(page.offset): page for page in handle.pages}
        if len(pages) != len(index) or set(pages) != {int(v) for v in index[:, 4]}:
            return (f"its Micro-Manager plane index lists {len(index)} planes, the file has "
                    f"{len(pages)} pages, and they are not the same ones")
        depth = {"GRAY8": 1, "GRAY16": 2}.get(str(summary.get("PixelType")))
        for number, page in enumerate(pages.values()):
            stored = list(zip(page.dataoffsets, page.databytecounts))
            if tuple(page.shape[:2]) != frame or (depth and page.dtype.itemsize != depth):
                return (f"page {number} is {page.shape} {page.dtype}, its Micro-Manager "
                        f"metadata declares {frame} {summary.get('PixelType')}")
            if not stored or any(o <= 0 or c <= 0 or o + c > handle.filehandle.size
                                 for o, c in stored):
                return f"the stored bytes of page {number} are not all in the file"
    return None


def tiff_data_end(path: TiffPath) -> int:
    """The end, in bytes, of the furthest strip or tile any page declares.

    Reads the page headers only, not the pixels. A complete file is at
    least this long; a cut download is shorter.

    :param path: the TIFF file.
    :returns: the largest ``offset + bytecount`` over every page.
    :raises Exception: whatever ``tifffile`` raises on an unreadable header.
    """
    end = 0
    with tifffile.TiffFile(path) as handle:
        for page in handle.pages:
            for offset, count in zip(page.dataoffsets, page.databytecounts,
                                     strict=False):
                end = max(end, int(offset) + int(count))
    return end


def tiff_strip_table(path: TiffPath, *, past_end: bool = True, handle=None):
    """Check each page's strip or tile table against the file, from the tags (item 1214).

    Reads the page headers only, not the pixels; see
    :func:`spacr.raw_integrity.tiff_header`, which wraps this in the strict
    reader. The header is the first 8 bytes of a classic TIFF and the first
    16 of a BigTIFF, so data may start at byte 8 or 16: OpenCV and Pillow
    with a compression write it there, ahead of the page directory.

    :param path: the TIFF file.
    :param past_end: also report data that runs past the end of the file.
    :param handle: the file already open as a ``tifffile.TiffFile`` (left
        open), or None to open it.
    :returns: ``(problems, fingerprint)``: one line per page found wrong (the
        first problem of a page), and ``(pages, strips per page, rows per
        strip, first data offset, dtype, shape, compression)`` of the first
        page, None for a file without pages.
    :raises Exception: whatever ``tifffile`` raises on an unreadable header.
    """
    size = os.path.getsize(path)
    problems = []
    first = None
    with (contextlib.nullcontext(handle) if handle is not None
          else tifffile.TiffFile(path)) as opened:
        pages = opened.pages
        header_bytes = 16 if opened.is_bigtiff else 8
        for number, page in enumerate(pages):
            offsets = [int(v) for v in page.dataoffsets]
            counts = [int(v) for v in page.databytecounts]
            if first is None:
                first = (len(pages), len(offsets), int(getattr(page, "rowsperstrip", 0) or 0),
                         offsets[0] if offsets else None, str(page.dtype),
                         tuple(int(v) for v in page.shape), int(page.compression))
            for offset, count in zip(offsets, counts):
                if count and offset < header_bytes:
                    problems.append(f"page {number}: data offset {offset} lies inside "
                                    f"the {header_bytes}-byte header")
                    break
                if past_end and offset + count > size:
                    problems.append(f"page {number}: data at {offset:,} + {count:,} "
                                    f"bytes runs past the end of the file ({size:,})")
                    break
            bits = getattr(page, "bitspersample", 0) or 0
            if (int(page.compression) == 1 and isinstance(bits, int) and counts
                    and int(page.photometric) != 6):
                planes = int(page.samplesperpixel) if int(page.planarconfig) == 2 else 1
                row = int(page.imagewidth) * (int(page.samplesperpixel) // planes) * bits
                expected = int(page.imagelength) * planes * ((row + 7) // 8)
                if int(getattr(page, "imagedepth", 1) or 1) > 1:
                    expected *= int(page.imagedepth)
                total = sum(counts)
                if (total < expected) if page.is_tiled else (total != expected):
                    problems.append(f"page {number}: uncompressed byte counts sum to "
                                    f"{total:,}, the page needs {expected:,}")
            if problems:
                break
    return problems, first


def _tiff_pixel_end(path: TiffPath) -> int:
    """The end, in bytes, of the pixels any page or contiguous series declares.

    Like :func:`tiff_data_end`, but a contiguous series (tifffile, ImageJ)
    also counts the planes its shape declares, which are read from the first
    page even when their own directories were lost to a cut (cired10).

    :param path: the TIFF file.
    :returns: the largest end over every page and contiguous series.
    :raises Exception: whatever ``tifffile`` raises on an unreadable header.
    """
    end = tiff_data_end(path)
    with tifffile.TiffFile(path) as handle:
        for series in handle.series:
            offset = getattr(series, "dataoffset", None)
            if offset is not None:
                end = max(end, int(offset) + int(series.nbytes))
    return end


def _tiff_page_shortfall(path: TiffPath):
    """``(declared, found)`` when tifffile or ImageJ metadata declares more pages than the file holds.

    A copy of a tifffile or ImageJ stack cut exactly at a plane boundary
    loses the directories written after the pixels, so only the first pages
    can be found while the shape in the first page still declares them all
    (cired10). ImageJ stacks over 4 GB legitimately carry one directory, so a
    file with a single page is not judged; OME and other metadata can span
    files and are not judged either.

    :param path: the TIFF file.
    :returns: the two counts, or None when nothing is missing.
    :raises Exception: whatever ``tifffile`` raises on an unreadable header.
    """
    with tifffile.TiffFile(path) as handle:
        found = len(handle.pages)
        if found < 2 or not (handle.is_shaped or handle.is_imagej):
            return None
        declared = 0
        for series in handle.series:
            keyframe = series.keyframe
            per_page = int(np.prod(keyframe.shape)) if keyframe is not None else 0
            if per_page:
                declared += int(np.prod(series.shape)) // per_page
    return (declared, found) if declared > found else None


def _raster_with_axes(path, ext):
    """Read one raster file with the axis order it declares.

    TIFF files report tifffile's series axes. PNG, JPEG and BMP files are
    read with imageio; a colour picture is declared ``YXS`` so its colour
    samples become channels rather than being projected away.

    :param path: the image file.
    :param ext: its lowercase extension without the dot.
    :returns: ``(array, axes)``; ``axes`` is ``''`` when nothing is declared.
    """
    if ext in ('tif', 'tiff'):
        return _tiff_with_axes(path)
    return _picture_with_axes(path)


def _tiff_with_axes(path):
    """A TIFF's pixels and its first series' axes, uppercase.

    :param path: the TIFF file.
    :returns: ``(array, axes)``; ``axes`` is ``''`` when none are recorded.
    """
    with tifffile.TiffFile(path) as tif:
        return tif.asarray(), _series_axes(tif)


def _series_axes(tif):
    """The first series' axis letters, or ``''`` when tifffile has none.

    :param tif: an open :class:`tifffile.TiffFile`.
    :returns: the axes, uppercase.
    """
    try:
        return (tif.series[0].axes or '').upper()
    except Exception:
        return ''


def _picture_with_axes(path):
    """A PNG, JPEG or BMP picture's pixels and the axes they stand for.

    :param path: the picture file.
    :returns: ``(array, axes)``.
    """
    import imageio.v2 as imageio

    images = np.asarray(imageio.imread(path))
    return images, _picture_axes(images)


def _picture_axes(images):
    """``YXS`` for a colour picture, ``YX`` for a grey one, else ``''``.

    :param images: the decoded picture.
    :returns: the axes.
    """
    if images.ndim == 3 and images.shape[-1] in (3, 4):
        return 'YXS'
    return 'YX' if images.ndim == 2 else ''


def _declared_planes(images, axes):
    """Planes of an array whose time, depth and channel axes are declared.

    ``S`` (colour samples) and ``C`` are both channel axes, wherever they
    sit, so an RGB, a channel-last and a channel-first file of the same
    planes give the same channels. Depth is maximum-projected. A sample
    axis at least as long as a spatial one is tifffile's colour guess for a
    small undeclared stack, not colour, and is not used.

    :param images: the array.
    :param axes: one letter per axis, ending in or containing ``Y`` and ``X``.
    :returns: ``[(t, c, plane)]``, or None when the axes cannot be used.
    """
    channel = _declared_channel_axis(images, axes)
    if channel is None:
        return None
    return _projected_planes(_tzcyx(images, axes, channel))


def _declared_channel_axis(images, axes):
    """The letter of the declared channel axis, or None if the axes are unusable.

    :param images: the array.
    :param axes: its declared axes.
    :returns: ``'C'`` or ``'S'`` (also when neither is present), or None.
    """
    if not _axes_are_spatial(images, axes):
        return None
    letters = [a for a in axes if a not in 'YX']
    if not _letters_are_known(letters):
        return None
    if 'S' in letters and _samples_are_guessed(images, axes):
        return None
    return 'C' if 'C' in letters else 'S'


def _axes_are_spatial(images, axes):
    """Whether ``axes`` names every axis of ``images`` and includes Y and X.

    :param images: the array.
    :param axes: its declared axes.
    """
    return len(axes) == images.ndim and 'Y' in axes and 'X' in axes


def _letters_are_known(letters):
    """Whether the non-spatial axes are distinct T, Z and one channel kind.

    :param letters: the axis letters other than Y and X.
    """
    known = all(a in 'TZCS' for a in letters)
    distinct = len(set(letters)) == len(letters)
    return known and distinct and not ('C' in letters and 'S' in letters)


def _samples_are_guessed(images, axes):
    """Whether an ``S`` axis is at least as long as a spatial axis.

    tifffile reads the last axis of a small undeclared stack as colour
    samples; such an axis is not taken as channels.

    :param images: the array.
    :param axes: its declared axes, containing ``S``.
    """
    samples = images.shape[axes.index('S')]
    return samples >= min(images.shape[axes.index('Y')], images.shape[axes.index('X')])


def _tzcyx(images, axes, channel):
    """``images`` reordered to ``(T, Z, C, Y, X)``, missing axes of length 1.

    :param images: the array.
    :param axes: its declared axes.
    :param channel: the channel axis letter, ``'C'`` or ``'S'``.
    :returns: a five-dimensional view.
    """
    order = [axes.index(a) for a in ('T', 'Z', channel) if a in axes]
    data = np.transpose(images, order + [axes.index('Y'), axes.index('X')])
    for at, a in enumerate(('T', 'Z', channel)):
        if a not in axes:
            data = np.expand_dims(data, at)
    return data


def _projected_planes(data):
    """One plane per time point and channel, maximum-projected over depth.

    :param data: a ``(T, Z, C, Y, X)`` array.
    :returns: ``[(t, c, plane)]`` in time, then channel order.
    """
    return [(t, c, _project_depth(data[t, :, c]))
            for t in range(data.shape[0]) for c in range(data.shape[2])]


def _project_depth(stack):
    """The single plane of a one-plane stack, or its maximum projection.

    :param stack: a ``(Z, Y, X)`` array.
    :returns: a C-contiguous 2-D plane.
    """
    plane = stack[0] if stack.shape[0] == 1 else np.max(stack, axis=0)
    return np.ascontiguousarray(plane)


def _yokogawa_planes(images, axes, file):
    """The ``(t, c, plane)`` images :func:`convert_to_yokogawa` writes for one file.

    Declared time, depth and channel axes decide, so a multichannel
    ImageJ, OME-TIFF or RGB file becomes one plane per raw channel, in
    file order, exactly as if each channel had been saved separately. An
    undeclared 3-D array is channels when its first axis has at most four
    planes, channel-last when only its last axis does and that axis is
    shorter than both others, and a z-stack otherwise. An undeclared 4-D array is read as ``(T, Z, Y, X)``.

    :param images: the pixels.
    :param axes: the declared axes, or ``''``.
    :param file: the file name, for the warning about an undeclared 4-D file.
    :returns: ``[(t, c, plane)]`` in writing order.
    :raises ValueError: for an array spaCR cannot split into planes.
    """
    axes = (axes or '').upper()
    if images.ndim == 2:
        return [(0, 0, images)]
    planes = _declared_planes(images, axes)
    if planes is not None:
        return planes
    if images.ndim == 3:
        return _undeclared_3d_planes(images)
    if images.ndim == 4:
        return _undeclared_4d_planes(images, axes, file)
    raise ValueError(f"Unsupported TIFF dimensions: {images.shape}")


def _undeclared_3d_planes(images):
    """Split an undeclared 3-D array into channels, or project it as a z-stack.

    :param images: the array.
    :returns: ``[(0, c, plane)]``.
    """
    if images.shape[0] <= 4:
        return [(0, c, images[c, :, :]) for c in range(images.shape[0])]
    if images.shape[-1] <= 4 and images.shape[-1] < min(images.shape[:2]):
        return [(0, c, np.ascontiguousarray(images[:, :, c]))
                for c in range(images.shape[-1])]
    return [(0, 0, np.max(images, axis=0))]


def _undeclared_4d_planes(images, axes, file):
    """Project each time point of a 4-D array over depth.

    :param images: the array.
    :param axes: its axes, read for a ``TZ`` or ``ZT`` start.
    :param file: the file name, for the warning about undeclared axes.
    :returns: ``[(t, 0, plane)]``.
    """
    t_axis = _time_axis(axes, file)
    return [(t, 0, np.max(images[t] if t_axis == 0 else images[:, t], axis=0))
            for t in range(images.shape[t_axis])]


def _time_axis(axes, file):
    """Which of a 4-D array's first two axes is time, warning when undeclared.

    :param axes: the declared axes.
    :param file: the file name, for the warning.
    :returns: 0 or 1.
    """
    if axes[:2] == 'ZT':
        return 1
    if axes[:2] != 'TZ':
        print(f"WARNING: {file} is 4-D but declares axes "
              f"{axes or '(none)'}; reading it as "
              f"(T, Z, Y, X). If it is really (Z, T, Y, X), "
              f"every timepoint written below is a z-plane "
              f"and every projection is over time.")
    return 0


_LENGTH_UNITS_NM = {"nm": 1.0, "µm": 1000.0, "μm": 1000.0, "um": 1000.0,
                    "mm": 1e6, "Å": 0.1, "A": 0.1, "pm": 0.001, "m": 1e9,
                    "cm": 1e7, "micron": 1000.0}
"""Length units met in EM and TIFF metadata, in nanometres."""


def _nm_per(unit):
    """How many nanometres one ``unit`` is, or None for a unit of no length."""
    unit = str(unit or "").strip()
    return _LENGTH_UNITS_NM.get(unit)


def _tiff_calibration_tags(path):
    """The calibration a TIFF records, or None when it cannot be read.

    :param path: the TIFF.
    """
    import os

    try:
        with tifffile.TiffFile(os.fspath(path)) as tif:
            page = tif.pages[0]
            tag = page.tags.get("XResolution")
            unit_tag = page.tags.get("ResolutionUnit")
            imagej = tif.imagej_metadata or {}
            shaped: Any = (tif.shaped_metadata or ({},))[0] or {}
    except Exception:
        return None
    return tag, unit_tag, imagej, shaped


def _tiff_pixel_size_nm(path):
    """The pixel size a TIFF records, in nanometres, or None.

    What :func:`spacr.io.tiff_pixel_size_nm` answers, read with tifffile
    alone, so a mask save asking a TIFF's calibration never imports
    :mod:`spacr.io` and the deep-learning stack it brings in.

    :param path: the TIFF.
    """
    tags = _tiff_calibration_tags(path)
    if tags is None:
        return None
    tag, unit_tag, imagej, shaped = tags
    exact = shaped.get("pixel_size_nm") if isinstance(shaped, dict) else None
    if isinstance(exact, (int, float)) and exact > 0:
        return float(exact)
    return _resolution_tag_nm(tag, unit_tag, imagej)


def _resolution_tag_nm(tag, unit_tag, imagej):
    """Nanometres per pixel from a TIFF resolution tag, or None.

    :param tag: the XResolution tag, or None.
    :param unit_tag: the ResolutionUnit tag, or None.
    :param imagej: the ImageJ metadata mapping.
    """
    if tag is None:
        return None
    numerator, denominator = tag.value
    if not numerator or not denominator:
        return None
    per_unit = numerator / denominator
    factor = _nm_per(imagej.get("unit"))
    if factor is None:
        unit = int(unit_tag.value) if unit_tag is not None else 1
        factor = 1e7 if unit == 3 else None
    if factor is None or per_unit <= 0:
        return None
    return factor / per_unit


_WATCH_OME_UNITS = {'\u00b5m': 1.0, 'um': 1.0, 'nm': 1e-3, 'mm': 1e3, 'm': 1e6}


def _watch_um(value, scale=1.0):
    """A positive finite length in micrometres, or None.

    :param value: the declared length.
    :param scale: micrometres per declared unit.
    """
    try:
        number = float(value) * float(scale)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def _watch_square_um(x, y):
    """One square pixel size from declared X and Y sizes, or None.

    spaCR's ``voxel_size_xy_um`` assumes square pixels, so X and Y that differ
    by more than 1 % are treated as undeclared.
    """
    x, y = _watch_um(x), _watch_um(y)
    if x is None or y is None or abs(x - y) > 0.01 * max(x, y):
        return None
    return (x + y) / 2.0
