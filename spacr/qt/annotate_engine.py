"""
Pure-Python backend for the Qt annotate screen.

The image-processing pipeline (normalize / channel-filter / outline /
colored border) and the SQLite-backed page fetch + background save
worker are all Tk-free. The Qt screen wraps this with a QWidget UI.

Semantics mirror `spacr.gui_elements.AnnotateApp` so annotations made in
either GUI are read/written the same way from the same
`measurements/measurements.db`.
"""
from __future__ import annotations

import colorsys
import contextlib
import logging
import os
import queue
import re
import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from skimage.exposure import rescale_intensity

from spacr.database_concurrency import (
    connect as connect_database,
)

from .i18n import tr

LOG = logging.getLogger("spacr.qt.annotate_engine")

#: The crop table the annotation screen reads.
#:
#: A GENERATED SET LANDS UNDER ANOTHER NAME. `spacr.annotation_dataset` writes
#: `png_list`, then `png_list_2`, `png_list_3` -- never overwriting a set that
#: may already carry hand-made labels -- so the screen has to be able to open
#: more than the first one. Every reader below therefore takes the table as a
#: keyword, defaulting to this, and nothing changes for a caller that does not
#: pass one.
DEFAULT_PNG_TABLE = "png_list"


_PHI = 0.618033988749895


#: Relative luminance of the light theme's tile, and the contrast a border
#: must reach against it. 4.5 is the WCAG floor for normal text; a 2px border
#: is more forgiving than text, but these marks carry the annotation and are
#: looked at for hours.
_LIGHT_TILE_LUMINANCE = 0.9046
_CONTRAST_TARGET = 4.5


def _relative_luminance(rgb) -> float:
    """WCAG relative luminance of an ``(r, g, b)`` triple in 0..1."""
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                for c in rgb]
    return (0.2126 * channels[0] + 0.7152 * channels[1]
            + 0.0722 * channels[2])


def _darken_until_readable(h: float, s: float, value: float) -> float:
    """Lower ``value`` until the colour clears the contrast target.

    Returns the LARGEST value that still reads, so a colour is never darker
    than it needs to be -- classes stay distinguishable from each other, not
    just from the background. Bottoms out at 0.2, below which every hue is
    the same near-black and the class identity is lost; a colour that cannot
    reach the target by then is as dark as it is useful to make it.
    """
    step = value
    while step > 0.2:
        rgb = colorsys.hsv_to_rgb(h, s, step)
        contrast = ((_LIGHT_TILE_LUMINANCE + 0.05)
                    / (_relative_luminance(rgb) + 0.05))
        if contrast >= _CONTRAST_TARGET:
            return step
        step -= 0.01
    return 0.2


def label_to_hex(val: Optional[int], dark: bool = True) -> Optional[str]:
    """Map an annotation value to a hex border color.

    None / 0 / non-int -> None (no border).
    1 -> blue, 2 -> red, 3+ -> golden-ratio hue rotation.

    The colours depend on the theme, because contrast does. The original
    palette was tuned against a dark tile and measures 3.5-12.0 against the
    colour #1e1e1e. Against a light tile (#f5f5f5) the SAME colours measure 1.28-4.34,
    with five of the first six below the 3.0 readability floor:

        class 1  #3ea6ff   6.43 on dark   2.38 on light
        class 4  #55f2d8  11.97 on dark   1.28 on light

    That is issue #6 -- "labels do not appear with good contrast in the
    annotation app like they do on Linux machines" -- and it is a theme
    difference rather than a platform one: macOS defaults to the
    light appearance far more often.

    Hue is preserved so a class keeps its identity across themes; only
    saturation and value move, deepening the colour until it reads against a
    pale background.

    :param val: the annotation value.
    :param dark: True for the dark theme's palette, False for the light
        theme's deepened one.
    """
    try:
        v = int(val)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None

    if v == 1:
        h, s, value = 0.5806, 0.76, 1.00
    elif v == 2:
        h, s, value = 0.0000, 0.68, 1.00
    else:
        h, s, value = (v * _PHI) % 1.0, 0.65, 0.95

    if not dark:
        s = min(1.0, s + 0.20)
        value = _darken_until_readable(h, s, value)

    r, g, b = colorsys.hsv_to_rgb(h, s, value)
    return "#{:02x}{:02x}{:02x}".format(int(r*255+0.5), int(g*255+0.5), int(b*255+0.5))



def load_crop_image(path: str, db_path: Optional[str] = None,
                    stored_channel_order: str = "auto",
                    display_order: str = "rgb",
                    display_primaries: str = "rgb") -> Image.Image:
    """Open one object crop PNG as an 8-bit RGB image in display order.

    :func:`spacr.crops.read_crop_png` resolves the stored format from the
    sidecar marker, database, or legacy fallback before applying the requested
    display order. Sixteen-bit single-channel images are narrowed consistently
    instead of being clipped by an RGB conversion.

    Two different questions are kept separate rather than combined into one
    control:

        stored_channel_order   Physical channel order in the file, resolved
                               from its sidecar marker or database. ``'auto'``
                               is recommended when metadata is available.
        display_order          Preferred on-screen order, independent of file
                               storage. Defaults to ``'rgb'``.

    :param path: the crop PNG.
    :param db_path: optional ``measurements.db``, consulted when the crop
        folder carries no sidecar marker.
    :param display_order: one of ``spacr.crops.DISPLAY_ORDERS``. Applied after
        the stored format is corrected, so the two settings do not interact.
    :returns: PIL ``Image`` in RGB mode.
    """
    from ..crops import (
        CROP_FORMAT_CURRENT,
        CROP_FORMAT_RGB,
        _read_crop_preferring_store,
        apply_display_order,
        apply_display_primaries,
    )

    order = str(stored_channel_order or "auto").strip().lower()
    if order == "rgb":
        stored_format = CROP_FORMAT_CURRENT
    elif order in {"bgr", "legacy_bgr"}:
        stored_format = CROP_FORMAT_RGB
    elif order == "auto":
        stored_format = None
    else:
        raise ValueError(
            "stored_channel_order must be 'rgb', 'auto', or 'legacy_bgr'")
    corrected = _read_crop_preferring_store(path, db_path=db_path,
                                            fmt=stored_format)
    shown = apply_display_order(corrected, display_order)
    return Image.fromarray(apply_display_primaries(shown, display_primaries))


def normalize_pil(
    img: Image.Image,
    percentiles: Tuple[float, float] = (1.0, 99.0),
    normalize_channels: Optional[Iterable[str]] = None,
) -> Image.Image:
    """Normalize the given PIL image per-channel using percentile stretch.

    If `normalize_channels` is None or empty, the image is returned unchanged
    (aside from clipping to 8-bit range).

    :param img: grayscale or RGB PIL image; pixel values are clipped to 0-255
        before any stretch.
    """
    arr = np.array(img)
    arr = np.clip(arr, 0, 255)
    if not normalize_channels:
        return Image.fromarray(arr.astype("uint8"))
    if arr.ndim == 2:
        p_lo, p_hi = np.percentile(arr, percentiles)
        out = rescale_intensity(arr, in_range=(p_lo, p_hi), out_range=(0, 255))
        return Image.fromarray(np.clip(out, 0, 255).astype("uint8"))
    channel_map = {"r": 0, "g": 1, "b": 2}
    out = arr.astype(np.float32).copy()
    for ch in normalize_channels:
        idx = channel_map.get(str(ch).lower())
        if idx is None or idx >= out.shape[2]:
            continue
        p_lo, p_hi = np.percentile(out[:, :, idx], percentiles)
        out[:, :, idx] = rescale_intensity(
            out[:, :, idx], in_range=(p_lo, p_hi), out_range=(0, 255)
        )
    return Image.fromarray(np.clip(out, 0, 255).astype("uint8"))


def filter_channels_pil(
    img: Image.Image, channels: Optional[Iterable[str]] = None
) -> Image.Image:
    """Zero out channels not present in `channels` (e.g. ['r','g']).

    :param img: RGB PIL image; it must split into exactly three bands.
    """
    r, g, b = img.split()
    if channels:
        chset = {str(c).strip().lower() for c in channels if c is not None and str(c).strip()}
        if "r" not in chset:
            r = r.point(lambda _: 0)
        if "g" not in chset:
            g = g.point(lambda _: 0)
        if "b" not in chset:
            b = b.point(lambda _: 0)
    return Image.merge("RGB", (r, g, b))


class OutlineCancelled(Exception):
    """Raised when a requested cancellation stops outline generation.

    Cellpose model construction and inference cannot be interrupted safely.
    Cancellation is therefore checked between native calls, and this
    exception unwinds the current page of crops.
    """


def _check_stop(should_stop) -> None:
    """Raise :class:`OutlineCancelled` when the caller has asked to stop.

    A ``should_stop`` that raises is treated as "stop": the usual reason is
    ``RuntimeError: Internal C++ object already deleted`` from a QThread whose
    wrapper has gone, and a caller that no longer exists is not waiting for
    this crop.
    """
    if should_stop is None:
        return
    try:
        stop = bool(should_stop())
    except Exception:                                        # noqa: BLE001
        stop = True
    if stop:
        raise OutlineCancelled()


_cellpose_outline_model = None
_cellpose_outline_last_used = 0.0
_cellpose_outline_in_use = 0
_cellpose_outline_lock = threading.RLock()


def _get_cellpose_outline_model(should_stop=None):
    """Lazily build + cache a small Cellpose (SAM) model for outline masks.

    :param should_stop: asked once before the model is built and once after
        the lock is taken. Building it imports cellpose and torch and reads a
        1.2 GB checkpoint, so a caller that has already given up must not pay
        for it.
    """
    global _cellpose_outline_last_used, _cellpose_outline_model
    _check_stop(should_stop)
    with _cellpose_outline_lock:
        _check_stop(should_stop)
        if _cellpose_outline_model is None:
            from cellpose import models as cp_models
            try:
                from ..accelerator import cellpose_kwargs

                kwargs = cellpose_kwargs()
            except Exception:
                kwargs = {"gpu": False}
            kwargs.pop("device", None)
            _cellpose_outline_model = cp_models.CellposeModel(
                pretrained_model="cpsam", device=None, **kwargs)
        _cellpose_outline_last_used = time.time()
        return _cellpose_outline_model


def _cellpose_foreground(channel_2d, should_stop=None) -> "np.ndarray":
    """Return a boolean foreground mask for one channel using Cellpose.

    :param should_stop: asked immediately before ``model.eval``. The wait for
        the lock is itself unbounded — another crop may be inside a forward
        pass — so the question is asked again on the far side of it rather
        than only on the way in.
    """
    global _cellpose_outline_in_use, _cellpose_outline_last_used
    _check_stop(should_stop)
    with _cellpose_outline_lock:
        _cellpose_outline_in_use += 1
        try:
            model = _get_cellpose_outline_model(should_stop=should_stop)
            _check_stop(should_stop)
            res = model.eval(
                channel_2d.astype(np.float32),
                diameter=None,
                flow_threshold=0.4,
                cellprob_threshold=0.0,
            )
        finally:
            _cellpose_outline_in_use -= 1
            _cellpose_outline_last_used = time.time()
    mask = res[0]
    if isinstance(mask, list):
        mask = mask[0]
    return np.asarray(mask) > 0


#: How many outline masks to keep. A montage tab is a few hundred crops and
#: each mask is one bit per pixel; 512 covers a screenful several times over
#: for well under a megabyte.
_MASK_CACHE_SIZE = 512

#: The cache itself: {(channel bytes, shape, sigma, factor): mask}.
_MASK_CACHE: "OrderedDict" = None
_MASK_CACHE_USED: Dict[Any, float] = {}


def _foreground_mask(channel, sigma: float, factor: float):
    """Return and cache the Otsu foreground mask for one channel.

    The mask depends only on the pixel bytes, shape, smoothing width, and
    threshold factor. Display-only changes such as normalization, opacity,
    outline thickness, and percentiles can therefore reuse it. Content-based
    keys also survive crop-object replacement during a montage reload.
    """
    global _MASK_CACHE
    if _MASK_CACHE is None:
        _MASK_CACHE = OrderedDict()
        from spacr.crops import _ensure_cache_budget_sweep

        _ensure_cache_budget_sweep()

    from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter
    from skimage.filters import threshold_otsu

    contiguous = np.ascontiguousarray(channel)
    key = (hash(contiguous.tobytes()), contiguous.shape, round(sigma, 4),
           round(factor, 4))
    cached = _MASK_CACHE.get(key)
    if cached is not None:
        _MASK_CACHE.move_to_end(key)
        _MASK_CACHE_USED[key] = time.time()
        return cached

    smoothed = gaussian_filter(contiguous.astype(np.float32), sigma=sigma)
    try:
        otsu = threshold_otsu(smoothed)
    except Exception:
        otsu = float(np.percentile(smoothed, 50.0))
    threshold = float(min(255.0, max(0.0, otsu * factor)))
    mask = smoothed > threshold
    mask = binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    mask = binary_fill_holes(mask)

    _MASK_CACHE[key] = mask
    _MASK_CACHE_USED[key] = time.time()
    while len(_MASK_CACHE) > _MASK_CACHE_SIZE:
        old, _ = _MASK_CACHE.popitem(last=False)
        _MASK_CACHE_USED.pop(old, None)
    return mask


#: {(mask bytes, shape, thickness): edge}
_EDGE_CACHE: "OrderedDict" = None
_EDGE_CACHE_USED: Dict[Any, float] = {}


def _edge_of(mask, thickness: int):
    """The boundary of ``mask``, dilated to ``thickness``, remembered."""
    from skimage.morphology import dilation, disk
    from skimage.segmentation import find_boundaries

    global _EDGE_CACHE
    if _EDGE_CACHE is None:
        _EDGE_CACHE = OrderedDict()
        from spacr.crops import _ensure_cache_budget_sweep

        _ensure_cache_budget_sweep()

    packed = np.packbits(np.ascontiguousarray(mask))
    key = (hash(packed.tobytes()), tuple(np.shape(mask)), int(thickness))
    cached = _EDGE_CACHE.get(key)
    if cached is not None:
        _EDGE_CACHE.move_to_end(key)
        _EDGE_CACHE_USED[key] = time.time()
        return cached

    edge = find_boundaries(mask, mode="inner").astype(np.uint8)
    if thickness > 0:
        edge = dilation(edge > 0, disk(thickness)).astype(np.uint8)

    _EDGE_CACHE[key] = edge
    _EDGE_CACHE_USED[key] = time.time()
    while len(_EDGE_CACHE) > _MASK_CACHE_SIZE:
        old, _ = _EDGE_CACHE.popitem(last=False)
        _EDGE_CACHE_USED.pop(old, None)
    return edge


def forget_outline_masks() -> None:
    """Drop every cached mask. For tests, and for a caller changing plates."""
    global _MASK_CACHE, _EDGE_CACHE
    _MASK_CACHE = None
    _EDGE_CACHE = None
    _MASK_CACHE_USED.clear()
    _EDGE_CACHE_USED.clear()


def _model_bytes(model) -> int:
    """Measured parameter and buffer bytes without importing torch."""
    network = getattr(model, "net", model)
    total = 0
    seen = set()
    for accessor_name in ("parameters", "buffers"):
        accessor = getattr(network, accessor_name, None)
        if not callable(accessor):
            continue
        try:
            values = accessor()
        except Exception:                                    # noqa: BLE001
            continue
        for value in values:
            marker = id(value)
            if marker in seen:
                continue
            seen.add(marker)
            try:
                total += max(0, int(value.numel())
                             * int(value.element_size()))
            except Exception:                                # noqa: BLE001
                try:
                    total += max(0, int(value.nbytes))
                except Exception:                            # noqa: BLE001
                    continue
    return total


def _release_cached_models() -> int:
    """Release Annotate's warm Cellpose reference when it is not in use.

    The non-blocking lock is important: a five-second GUI budget tick must
    never wait behind native Cellpose inference.  The next tick can retry.
    """
    global _cellpose_outline_last_used, _cellpose_outline_model
    if not _cellpose_outline_lock.acquire(blocking=False):
        return 0
    try:
        if _cellpose_outline_in_use or _cellpose_outline_model is None:
            return 0
        _cellpose_outline_model = None
        _cellpose_outline_last_used = 0.0
        return 1
    finally:
        _cellpose_outline_lock.release()


def cache_budget_entries():
    """Measured records for decoded outline arrays retained between draws."""
    rows = []
    now = time.time()
    for kind, cache, used in (
            ("mask", _MASK_CACHE, _MASK_CACHE_USED),
            ("edge", _EDGE_CACHE, _EDGE_CACHE_USED)):
        for key, value in list((cache or {}).items()):
            rows.append(((kind, key), max(0, int(value.nbytes)),
                         float(used.get(key, now)), False))
    model = _cellpose_outline_model
    if model is not None:
        rows.append((
            ("model", "cellpose-outline"),
            _model_bytes(model),
            float(_cellpose_outline_last_used or now),
            bool(_cellpose_outline_in_use),
        ))
    return rows


def drop_cache_budget_entry(record_key) -> bool:
    """Evict one decoded array selected by the global memory policy.

    :param record_key: ``(kind, key)`` pair from :func:`cache_budget_entries`;
        ``kind`` is ``"mask"``, ``"edge"`` or ``"model"`` (which releases the
        cached Cellpose outline model instead of an array).
    :returns: whether anything was evicted.
    """
    kind, key = record_key
    if kind == "model":
        return bool(_release_cached_models())
    cache = _MASK_CACHE if kind == "mask" else _EDGE_CACHE
    used = _MASK_CACHE_USED if kind == "mask" else _EDGE_CACHE_USED
    if cache is None:
        return False
    existed = key in cache
    cache.pop(key, None)
    used.pop(key, None)
    return existed



#: The colour planes a filter can be written against, in the order the
#: settings form draws them.
FILTER_CHANNELS: Tuple[str, ...] = ("r", "g", "b")

#: What each plane's two rows bound. ``area`` is the object's size in pixels;
#: ``intensity`` is its MEAN value in that same plane, 0-255 after decode --
#: mean rather than peak, so a single hot pixel cannot carry a dim object past
#: a brightness floor.
FILTER_MEASURES: Tuple[str, ...] = ("area", "intensity")


def filter_key(channel: str, measure: str) -> str:
    """Return the settings key for a channel and measurement pair.

    :param channel: channel name; stripped and lower-cased to form the
        prefix of ``"<channel>_<measure>"``.
    :param measure: measurement name; stripped and lower-cased to form the
        suffix.
    """
    return f"{str(channel).strip().lower()}_{str(measure).strip().lower()}"


def filter_bound(value) -> Optional[float]:
    """Parse a filter bound, returning ``None`` for empty or invalid input.

    :param value: user-entered bound, typically a number or numeric string;
        ``None``, a blank string, conversions rejected by ``float()`` with
        ``TypeError`` or ``ValueError``, and NaN all give ``None``. Other
        conversion exceptions can propagate.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def empty_object_filters() -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """Return all object-filter bounds in their disabled state."""
    return {filter_key(channel, measure): (None, None)
            for channel in FILTER_CHANNELS
            for measure in FILTER_MEASURES}


def normalize_object_filters(
    object_filters: Optional[Mapping] = None,
    object_size=None,
) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
    """Normalise object-filter bounds and migrate legacy size limits.

    Legacy ``object_size`` limits are applied to the area filter for each
    colour channel, with non-positive legacy limits treated as disabled.
    Explicit ``object_filters`` values take precedence; invalid or empty
    explicit bounds are disabled, while zero remains a valid explicit bound.

    :param object_filters: ``{'r_area': (min, max), ...}``; partial maps are
        accepted and unknown keys are ignored.
    :param object_size: Legacy ``(min, max)`` area limits in pixels.
    :returns: A new dictionary containing every supported key and a pair of
        floats or ``None``.
    """
    bounds = empty_object_filters()
    try:
        legacy_lo, legacy_hi = object_size
    except (TypeError, ValueError):
        legacy_lo = legacy_hi = None
    legacy_lo = filter_bound(legacy_lo)
    legacy_hi = filter_bound(legacy_hi)
    if legacy_lo is not None and legacy_lo <= 0:
        legacy_lo = None
    if legacy_hi is not None and legacy_hi <= 0:
        legacy_hi = None
    if legacy_lo is not None or legacy_hi is not None:
        for channel in FILTER_CHANNELS:
            bounds[filter_key(channel, "area")] = (legacy_lo, legacy_hi)
    for key, pair in dict(object_filters or {}).items():
        key = str(key).strip().lower()
        if key not in bounds:
            continue
        try:
            low, high = pair
        except (TypeError, ValueError):
            continue
        bounds[key] = (filter_bound(low), filter_bound(high))
    return bounds


def _keep_objects(mask, plane, area, intensity):
    """Drop the connected components outside ``area`` and ``intensity``.

    :param mask: boolean foreground.
    :param plane: the same channel's values, for the brightness window.
    :param area: ``(min, max)`` in pixels; either side may be ``None``.
    :param intensity: ``(min, max)`` mean value; either side may be ``None``.
    :returns: the mask with the objects outside either window removed.
    """
    from scipy.ndimage import label

    area_lo, area_hi = area
    intensity_lo, intensity_hi = intensity
    if all(bound is None for bound in
           (area_lo, area_hi, intensity_lo, intensity_hi)):
        return mask
    labelled, count = label(mask)
    if count <= 0:
        return mask
    flat = labelled.ravel()
    sizes = np.bincount(flat, minlength=count + 1).astype(np.float64)
    totals = np.bincount(flat, weights=plane.astype(np.float64).ravel(),
                         minlength=count + 1)
    means = totals / np.maximum(sizes, 1.0)
    keep = np.ones(sizes.shape, dtype=bool)
    keep[0] = False
    if area_lo is not None:
        keep &= sizes >= area_lo
    if area_hi is not None:
        keep &= sizes <= area_hi
    if intensity_lo is not None:
        keep &= means >= intensity_lo
    if intensity_hi is not None:
        keep &= means <= intensity_hi
    return keep[labelled]


def outline_image(
    base_img: Image.Image,
    full_img: Image.Image,
    outline_channels: Optional[Iterable[str]] = None,
    edge_sigma: float = 1.0,
    edge_thickness: float = 1.0,
    edge_transparency: float = 100.0,
    edge_image: bool = False,
    outline_threshold_factor: float = 1.0,
    object_size: Tuple[int, int] = (0, 0),
    outline_method: str = 'otsu',
    object_filters: Optional[Mapping] = None,
    should_stop=None,
) -> Image.Image:
    """Overlay per-channel object outlines on `base_img`.

    Mirrors AnnotateApp.outline_image (Tk) semantics: for every channel
    in `outline_channels`, compute an Otsu-thresholded foreground mask
    on the corresponding channel of `full_img`, extract the boundary,
    optionally dilate it, then alpha-blend it over the channel in
    `base_img` with `edge_transparency/100` opacity. Peak-normalized so
    thin edges stay visible.

    WHICH objects get an outline is decided per plane by ``object_filters``
    -- an area window and a mean-intensity window for each of red, green and
    blue. ``object_size`` is the one-window-for-every-plane setting those
    replaced and is still honoured: it is migrated onto the three area rows
    by :func:`normalize_object_filters`, so a caller that passes only it gets
    exactly what it always got.

    :param base_img: RGB display image to receive the blended outlines. Its
        current channel filtering is preserved except where an outlined
        channel is deliberately blanked in outline-only mode.
    :param full_img: unfiltered RGB image supplying the channel intensities
        used to detect objects, aligned pixel-for-pixel with ``base_img``.
    :param should_stop: optional callable asked before each channel's Cellpose
        model construction and forward pass. When it answers True the work is
        abandoned by raising :class:`OutlineCancelled`; ``'otsu'`` outlines are
        fast enough that they are never interrupted mid-channel.
    """
    if not outline_channels or edge_transparency <= 0:
        return base_img
    from scipy.ndimage import (binary_closing, binary_fill_holes,
                               gaussian_filter)
    from skimage.filters import threshold_otsu
    from skimage.morphology import dilation, disk
    from skimage.segmentation import find_boundaries

    channel_map = {"r": 0, "g": 1, "b": 2}
    outline_channels = [ch for ch in outline_channels if ch in channel_map]
    if not outline_channels:
        return base_img
    base_arr = np.asarray(base_img).copy()
    full_arr = np.asarray(full_img)
    if base_arr.ndim != 3 or base_arr.shape[2] != 3:
        return base_img
    if not edge_image:
        for ch in outline_channels:
            base_arr[:, :, channel_map[ch]] = 0
    opacity = max(0.0, min(1.0, float(edge_transparency) / 100.0))
    factor = float(outline_threshold_factor)
    bounds = normalize_object_filters(object_filters, object_size)
    for ch in outline_channels:
        idx = channel_map[ch]
        if edge_image:
            base_arr[:, :, idx] = full_arr[:, :, idx]
        if outline_method == 'cellpose':
            try:
                fg_mask = _cellpose_foreground(full_arr[:, :, idx],
                                               should_stop=should_stop)
            except OutlineCancelled:
                raise
            except Exception:
                outline_method = 'otsu'
        if outline_method != 'cellpose':
            fg_mask = _foreground_mask(full_arr[:, :, idx],
                                       float(edge_sigma), factor)
        fg_mask = _keep_objects(
            fg_mask, full_arr[:, :, idx],
            bounds[filter_key(ch, "area")],
            bounds[filter_key(ch, "intensity")])
        edge = _edge_of(fg_mask, int(max(0, round(edge_thickness))) - 1)
        alpha = np.clip(edge.astype(np.float32) * opacity, 0.0, 1.0)
        orig = base_arr[:, :, idx].astype(np.float32)
        blended = alpha * 255.0 + (1.0 - alpha) * orig
        base_arr[:, :, idx] = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(base_arr)


def add_colored_border(img: Image.Image, width: int, color: str) -> Image.Image:
    """Return `img` with an inset colored border of `width` px.

    Kept for parity with the Tk ``AnnotateApp`` (and for callers that want a
    bordered image out of the pipeline). The Qt grid does NOT use it: its
    tiles paint their borders in ``_Thumbnail.paintEvent`` so recolouring
    one costs a repaint instead of a rebuilt pixmap.

    :param img: image to frame; it is pasted unchanged into an RGB canvas.
    :param width: border thickness in pixels on each side, so the result is
        ``2 * width`` larger in both dimensions.
    :param color: PIL colour for the border, e.g. a name or ``"#rrggbb"``.
    """
    bordered = Image.new("RGB",
                          (img.width + 2 * width, img.height + 2 * width),
                          color="black")
    top = Image.new("RGB", (img.width, width), color=color)
    left = Image.new("RGB", (width, img.height), color=color)
    bordered.paste(top, (width, 0))
    bordered.paste(top, (width, img.height + width))
    bordered.paste(left, (0, width))
    bordered.paste(left, (img.width + width, width))
    bordered.paste(img, (width, width))
    return bordered



@dataclass
class AnnotateSettings:
    """Settings of the Annotate screen, as one dataclass.

    Every field has a default, so ``AnnotateSettings()`` can be created without
    arguments and individual fields overridden.
    """

    src: str = ""
    db_path: str = ""
    #: The crop table being annotated.
    #:
    #: A generated set lands under `png_list_2` and onwards -- never
    #: overwriting one that may already carry hand-made labels -- so the
    #: screen has to be told which it is opening. Defaults to the first,
    #: which is what a Measure run writes.
    png_table: str = DEFAULT_PNG_TABLE
    annotation_column: str = "annotate"
    image_size: Tuple[int, int] = (200, 200)
    image_type: Optional[str] = None
    channels: List[str] = field(default_factory=lambda: ["r", "g", "b"])
    percentiles: Tuple[float, float] = (1.0, 99.0)
    normalize_channels: List[str] = field(
        default_factory=lambda: ["r", "g", "b"])
    stored_channel_order: str = "rgb"
    #: Items 983/984, alpha: how OME-Zarr crops are drawn, any number of
    #: channels, each an image or an outline role (see
    #: :func:`spacr.crop_store.composite_crop`). None draws the crop source's
    #: own RGB view. PNG (Legacy) crops keep R, G, B and ignore it.
    channel_roles: Optional[List[Dict[str, Any]]] = None
    #: A DISPLAY preference, not a claim about the file. One of
    #: `spacr.crops.DISPLAY_ORDERS`; the default is the identity.
    display_order: str = "rgb"
    #: One of `spacr.crops.DISPLAY_PRIMARIES`. A view setting; see
    #: crops.apply_display_primaries.
    #:
    #: The dataclass default is the identity, because this module must stay
    #: importable without Qt. The SCREEN starts it from the global
    #: colour-vision preference instead -- see
    #: `LivePreviewContract.display_primaries`. A user who has told spaCR
    #: once that they are colour-blind should not have to say it again on
    #: every screen.
    display_primaries: str = "rgb"
    measurement: Optional[Any] = None
    threshold: Optional[Any] = None
    threshold_direction: Optional[Any] = None
    outline: Optional[List[str]] = None
    outline_method: str = "otsu"
    #: 1.25 AND 4, BECAUSE THAT IS WHAT THE TOOLTIPS PROMISE. Both settings
    #: are described in `settings.py` as "Default 1.25." and "Default 4.",
    #: and `set_annotate_default_settings` ships exactly those, but this
    #: dataclass shipped 1.0 and 1.0 -- and the SCREEN builds itself from
    #: this dataclass, never from the factory. So the two numbers that decide
    #: the whole shape of the outline an annotator draws were, on the only
    #: surface where anyone draws one, not the numbers the help text named.
    outline_threshold_factor: float = 1.25
    outline_sigma: float = 4.0
    edge_thickness: float = 1.0
    edge_transparency: float = 100.0
    edge_image: bool = False
    #: THE OLD ONE-WINDOW-FOR-EVERY-PLANE size filter, kept so a settings
    #: file written against it still means what it meant. It is migrated onto
    #: the three area rows of `object_filters` when the outline is drawn; the
    #: screen writes the new fields.
    object_size: Tuple[int, int] = (0, 0)
    #: ``{'r_area': (min, max), 'r_intensity': (min, max), 'g_area': ...}``:
    #: six rows of two fields, one pair per plane per measure. ``None`` on a
    #: side means NO BOUND there, which is how half a filter is turned off --
    #: see `normalize_object_filters`.
    #:
    #: EMPTY BY DEFAULT, and that is not the same as twelve empty bounds. A
    #: key that is absent has never been written, so a legacy `object_size`
    #: is still migrated onto it; a key that is present and ``(None, None)``
    #: is a user who cleared that row, and the old value does not come back.
    object_filters: Dict[str, Tuple[Optional[float], Optional[float]]] = field(
        default_factory=dict)
    grid_rows: int = 5
    grid_cols: int = 5
    queue_by_uncertainty: bool = False
    queue_measure: str = "entropy"
    queue_diversity: str = "well"
    queue_limit: int = 0
    crop_source: str = "ome-zarr"
    #: The annotation column holds counts rather than classes. Values are
    #: stored as entered, 10 and above included, and none of them is read as
    #: a model suggestion.
    annotation_counts: bool = False

    @property
    def page_size(self) -> int:
        """Number of thumbnails per page (``grid_rows * grid_cols``, min 1)."""
        return max(1, self.grid_rows * self.grid_cols)



def _measurements_exist(db_path: str) -> bool:
    """Whether ``db_path`` names measurements: a legacy file or a store project.

    A Measure run writes the spaCR store in the measurements folder and no
    ``measurements.db``; :func:`spacr.database_concurrency.connect` opens it
    through :class:`spacr.measurement_store._StoreConnection`.
    """
    from ..measurement_store import exists

    return bool(db_path) and exists(db_path)


def _annotation_identity(table: str) -> str:
    """Return the existing identity column for the selected crop table."""
    return "object_id" if table == "ssCell_Crops" else "png_path"


def _annotation_filter(expression, table):
    """Apply the existing filter grammar to paths or stored object classes.

    :param expression: image-type expression from Annotate.
    :param table: selected crop table.
    :returns: SQL and bound values, without inventing crop paths.
    """
    where, values = parse_image_type(expression)
    if table == "ssCell_Crops":
        where = where.replace("png_path", "object_type")
        values = [value.replace("_png", "") for value in values]
    return where, values


def _missing_annotation_database_message(db_path: str) -> str:
    """Explain how to select or create the missing annotation database."""
    return tr(
        "Annotation database not found at:\n{path}\n\n"
        "Select the experiment folder containing measurements/measurements.db. "
        "If it has not been created, run Measure or use Generate annotation "
        "database first.", path=db_path)


def _annotation_database_access_message(db_path: str) -> str:
    """Explain how to reopen an annotation project with database write access."""
    return tr(
        "Cannot use the annotation database at:\n{path}\n\n"
        "Annotate needs a readable, writable database and a writable folder. "
        "Check their permissions, or close applications using this project, "
        "copy the entire experiment folder to a writable local folder, and "
        "open that copy. Keep any SQLite journal, WAL and SHM files with "
        "the database.", path=db_path)


def _require_writable_annotation_database(db_path: str) -> None:
    """Refuse annotation startup when the database or its folder lacks access."""
    target = os.path.realpath(os.path.expanduser(os.fspath(db_path)))
    if not os.path.exists(target) and _measurements_exist(target):
        target = os.path.join(os.path.dirname(target), "spacr.duckdb")
    if (not os.access(target, os.R_OK | os.W_OK)
            or not os.access(os.path.dirname(target), os.W_OK | os.X_OK)):
        raise PermissionError(_annotation_database_access_message(db_path))


def _is_readonly_database_error(error: BaseException) -> bool:
    """Recognize SQLite read-only errors, including extended result codes."""
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        return code & 0xff == sqlite3.SQLITE_READONLY
    return str(error).strip().lower() == "attempt to write a readonly database"


def ensure_annotation_column(db_path: str, column: str, *,
                             table: str = DEFAULT_PNG_TABLE) -> None:
    """Add `column` INTEGER to ``table`` if missing and index png_path.

    :param db_path: path to the SQLite measurement database; nothing happens
        if the file does not exist.
    :param column: name of the annotation column to create; an empty name
        does nothing.
    """
    if not column or not _measurements_exist(db_path):
        return
    if _annotation_schema_ready(db_path, column, table):
        return
    from spacr import store

    index = "idx_ome_crop_object_id" if table == "ssCell_Crops" else "idx_png_path"
    store.ensure_columns(db_path, table, {column: "INTEGER"},
                         index=(index, _annotation_identity(table)),
                         timeout=_SCHEMA_WRITE_TIMEOUT_S)


#: Seconds `ensure_annotation_column` waits for the write lock when it really
#: has a column or index to add. It runs on the GUI thread, so it is bounded
#: well below the 30 s every other connection here uses.
_SCHEMA_WRITE_TIMEOUT_S = 10.0


def _annotation_schema_ready(db_path: str, column: str, table: str) -> bool:
    """Whether ``table`` already has ``column`` and the png_path index.

    Issue #184: opening a source called `ensure_annotation_column` on every
    open, and it always ran a write transaction, because ``CREATE INDEX IF
    NOT EXISTS`` takes the write lock even when the index is already there.
    Under the rollback journal that commit has to wait for every reader of
    the file -- the screen's own population count from a previous open, a
    Measure or Classify run, a backup client -- and a reader that outlasted
    the busy timeout surfaced as ``database is locked`` in the slot that
    opens the source. This check lets every open after the first write
    nothing; only a source that really needs the column waits for the write
    lock, for at most ``_SCHEMA_WRITE_TIMEOUT_S`` seconds, and then raises
    `DatabaseBusy` with nothing changed.

    Read on a read-only connection, so it never asks for the write lock. Any
    error is answered False and left to the writing path to report.
    """
    try:
        conn = connect_database(db_path, readonly=True,
                                timeout=_SCHEMA_WRITE_TIMEOUT_S)
    except sqlite3.Error:
        return False
    try:
        cols = {row[1] for row in conn.execute(
            f'PRAGMA table_info("{table}")')}
        if column not in cols:
            return False
        index = "idx_ome_crop_object_id" if table == "ssCell_Crops" else "idx_png_path"
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' "
            "AND name = ?", (index,)).fetchone() is not None
    except sqlite3.Error:
        return False
    finally:
        conn.close()



def parse_image_type(expression: Optional[str]) -> Tuple[str, List[str]]:
    """Turn an image-type expression into a SQL fragment and its parameters.

    A single substring matched with ``LIKE %x%`` can only require that a path
    contains a term. This grammar can also select the complement, for example
    the cells with no pathogen crop (issue #7).

    The grammar accepts these forms:

        pathogen                  contains "pathogen"
        !pathogen                 does NOT contain it
        NOT pathogen              the same, spelled out
        cell AND nucleus          contains both
        cell OR nucleus           contains either
        cell AND NOT pathogen     mixes them

    AND binds tighter than OR, as everywhere else. Terms are matched
    case-insensitively, since ``LIKE`` is already case-insensitive for ASCII
    in SQLite and a user typing "Pathogen" means the same thing.

    Every term is passed as a bound SQL parameter. User input is never
    interpolated into SQL, so a quote in a path fragment is matched literally.

    :param expression: the user's filter, or None/empty for "no filter".
    :returns: ``(sql, params)`` where sql is a bracketed boolean expression
        over ``png_path``, or ``("", [])`` when there is nothing to filter.
    :raises ValueError: on an expression that cannot be read, naming what was
        wrong -- an empty NOT, a dangling operator, unbalanced parentheses.
    """
    text = (expression or "").strip()
    if not text:
        return "", []

    tokens = _tokenise_image_type(text)
    sql, params, rest = _parse_or(tokens)
    if rest:
        raise ValueError(
            f"could not read the image filter after {' '.join(rest[:3])!r}; "
            f"expected AND, OR, or the end of the expression")
    return sql, params


_IMAGE_TYPE_OPERATORS = {"and", "or", "not", "(", ")"}


def _tokenise_image_type(text: str) -> List[str]:
    """Split on whitespace and parentheses, turning a leading ! into NOT."""
    out: List[str] = []
    for raw in re.findall(r"\(|\)|[^\s()]+", text):
        if raw in ("(", ")"):
            out.append(raw)
        elif raw.startswith("!") and len(raw) > 1:
            out.extend(["NOT", raw[1:]])
        elif raw == "!":
            out.append("NOT")
        else:
            out.append(raw)
    return out


def _parse_or(tokens):
    """Parse a sequence of ``and`` terms joined by ``or``.

    The lowest-precedence level of the image filter's grammar, so ``or``
    binds more loosely than ``and`` -- ``a and b or c`` is ``(a and b) or
    c``, which is what a reader expects.

    :param tokens: the remaining tokens.
    :returns: ``(sql, params, rest)`` -- a parameterised fragment, never
        interpolated text, so a fragment containing a quote cannot become
        SQL.
    """
    sql, params, rest = _parse_and(tokens)
    while rest and rest[0].lower() == "or":
        right_sql, right_params, rest = _parse_and(rest[1:])
        sql = f"({sql} OR {right_sql})"
        params = params + right_params
    return sql, params, rest


def _parse_and(tokens):
    """Parse a sequence of terms joined by ``and``.

    :param tokens: the remaining tokens.
    :returns: ``(sql, params, rest)``.
    """
    sql, params, rest = _parse_term(tokens)
    while rest and rest[0].lower() == "and":
        right_sql, right_params, rest = _parse_term(rest[1:])
        sql = f"({sql} AND {right_sql})"
        params = params + right_params
    return sql, params, rest


def _parse_term(tokens):
    """Parse one term: a negation, a parenthesised group, or a path fragment.

    :param tokens: the remaining tokens.
    :returns: ``(sql, params, rest)``; a bare fragment becomes a ``LIKE``
        against the crop path, bound as a parameter.
    :raises ValueError: if the filter ends after an operator, if a ``(`` is
        never closed, or if an operator appears where a fragment was
        expected -- each named, because "invalid filter" tells the user
        nothing about which word to change.
    """
    if not tokens:
        raise ValueError("the image filter ends after an operator")
    head, rest = tokens[0], tokens[1:]
    if head.lower() == "not":
        sql, params, rest = _parse_term(rest)
        return f"(NOT {sql})", params, rest
    if head == "(":
        sql, params, rest = _parse_or(rest)
        if not rest or rest[0] != ")":
            raise ValueError("the image filter has an unclosed '('")
        return f"({sql})", params, rest[1:]
    if head.lower() in _IMAGE_TYPE_OPERATORS:
        raise ValueError(
            f"the image filter has {head!r} where a path fragment was "
            f"expected")
    return "png_path LIKE ?", [f"%{head}%"], rest



def count_rows(db_path: str, image_type: Optional[str] = None, *,
               table: str = DEFAULT_PNG_TABLE) -> int:
    """Return the number of ``png_list`` rows, optionally filtered by ``image_type``.

    :param db_path: path to ``measurements.db``; missing files count as 0.
    :param image_type: optional substring to filter ``png_path`` on.
    """
    if not _measurements_exist(db_path):
        return 0
    try:
        with contextlib.closing(
            connect_database(db_path, readonly=True, timeout=30)
        ) as conn:
            cur = conn.cursor()
            where, params = _annotation_filter(image_type, table)
            clause = f" WHERE {where}" if where else ""
            cur.execute(f'SELECT COUNT(*) FROM "{table}"{clause}', params)
            return int(cur.fetchone()[0])
    except sqlite3.OperationalError as exc:
        if _is_readonly_database_error(exc):
            raise PermissionError(
                _annotation_database_access_message(db_path)) from exc
        raise


def fetch_page(
    db_path: str,
    annotation_column: str,
    offset: int,
    page_size: int,
    image_type: Optional[str] = None,
    *, table: str = DEFAULT_PNG_TABLE) -> List[Tuple[str, Optional[int]]]:
    """Read one page of (png_path, annotation) rows in insertion order.

    :param db_path: path to the SQLite measurement database; a missing file
        gives an empty list.
    :param annotation_column: annotation column read beside ``png_path``.
    :param offset: number of matching rows to skip (SQL ``OFFSET``).
    :param page_size: maximum number of rows to return (SQL ``LIMIT``).
    """
    if not _measurements_exist(db_path):
        return []
    col = (annotation_column or "").replace('"', '""')
    with contextlib.closing(
        connect_database(db_path, readonly=True, timeout=30)
    ) as conn:
        cur = conn.cursor()
        where, params = _annotation_filter(image_type, table)
        clause = f"WHERE {where} " if where else ""
        identity = _annotation_identity(table)
        cur.execute(
            f'SELECT "{identity}", "{col}" FROM "{table}" '
            f'{clause}ORDER BY rowid LIMIT ? OFFSET ?',
            (*params, page_size, offset),
        )
        return cur.fetchall()



def _apply_threshold(df, column: str, threshold: float, direction: str):
    """Narrow a frame to rows past a threshold, if there is one to apply.

    :param df: the frame.
    :param column: the column to threshold; a missing or unknown one leaves
        the frame alone rather than raising, so a saved filter naming a
        column this table lacks does not empty the view.
    :param threshold: the cut; ``None`` leaves the frame alone.
    :param direction: ``"higher"`` keeps rows above it, anything else keeps
        rows below.
    :returns: the narrowed frame.
    """
    if column is None or column not in df.columns or threshold is None:
        return df
    if direction == "higher":
        return df[df[column] > float(threshold)]
    if direction == "lower":
        return df[df[column] < float(threshold)]
    if direction == "at_least":
        return df[df[column] >= float(threshold)]
    if direction == "at_most":
        return df[df[column] <= float(threshold)]
    return df


def _measured_crops(db_path: str, table: str, annotation_column: str = ""):
    """The rows of one crop table beside the measurements of their objects.

    :param db_path: the measurements database.
    :param table: the crop table that is open. ``png_list`` comes with the
        measurement join itself; another ``png_list_N`` replaces it on
        ``prcfo``, so its own paths and labels are the ones returned.
    :param annotation_column: the label column, taken from ``table``.
    :returns: the joined frame.
    :raises ValueError: when ``table`` has no ``prcfo`` to join on.
    """
    from spacr.io import _read_and_join_tables, _read_db

    if table == "ssCell_Crops":
        from spacr.tabular import read_database
        return read_database(db_path, table, canonicalise=False, report=None,
                             migrate=False, read_only=True)[0]
    df = _read_and_join_tables(db_path)
    if table == DEFAULT_PNG_TABLE and "png_path" in df.columns:
        return df
    if "prcfo" not in df.columns and df.index.name == "prcfo":
        df = df.reset_index()
    crops = _read_db(db_path, tables=[table])[0]
    if "prcfo" not in crops.columns and crops.index.name == "prcfo":
        crops = crops.reset_index()
    if table == DEFAULT_PNG_TABLE:
        if "prcfo" in df.columns and "prcfo" in crops.columns:
            df = df.merge(crops[["prcfo", "png_path"]], on="prcfo",
                          how="left", suffixes=("", "_dup"),
                          validate="one_to_one")
        return df
    if "prcfo" not in df.columns or "prcfo" not in crops.columns:
        raise ValueError(
            f"{table} has no prcfo column, so its crops cannot be matched to "
            f"measurements")
    own = [c for c in ("png_path", annotation_column) if c in crops.columns]
    df = df.drop(columns=[c for c in ("png_path", annotation_column)
                          if c in df.columns]).drop_duplicates("prcfo")
    return crops[["prcfo", *own]].merge(df, on="prcfo", how="inner")


def fetch_filtered_paths(
    db_path: str,
    annotation_column: str,
    measurements: List[str],
    thresholds: List[float],
    directions: List[str],
    image_type: Optional[str] = None,
    *, table: str = DEFAULT_PNG_TABLE) -> List[Tuple[str, Optional[int]]]:
    """Return ALL (png_path, annotation) rows matching every one of the
    measurement/threshold/direction triples.

    Rows come from a merge of png_list with the measurement tables (via
    spacr.io._read_and_join_tables) — same code path as the Tk app —
    filtered with the same bound SQL image-type expression as normal browsing.
    NOT, AND, OR, parentheses and SQLite LIKE semantics apply equally when
    measurement thresholds are enabled. Invalid expressions raise ValueError.
    Callers paginate the returned list themselves.

    :param db_path: path to the SQLite measurement database; a missing file
        gives an empty list.
    :param annotation_column: annotation column returned beside each path;
        filled with ``None`` if the joined tables lack it.
    :param measurements: measurement column names to threshold; an empty list
        gives an empty result. Columns the tables lack are skipped.
    :param thresholds: one cut per measurement, or a single value applied to
        all of them; an empty list gives an empty result.
    :param directions: one direction per measurement, or a single string or
        one-item list applied to all; ``"higher"`` keeps rows above the cut,
        ``"lower"`` keeps rows below it, and any other value applies no cut.
        Mismatched lengths raise ``ValueError``.
    """
    if not _measurements_exist(db_path) or not measurements or not thresholds:
        return []
    where, params = _annotation_filter(image_type, table)
    identity = _annotation_identity(table)
    df = _measured_crops(db_path, table, annotation_column)
    if annotation_column not in df.columns:
        df[annotation_column] = None
    if len(thresholds) == 1 and len(measurements) > 1:
        thresholds = [thresholds[0]] * len(measurements)
    if isinstance(directions, str):
        directions = [directions] * len(measurements)
    if len(directions) == 1 and len(measurements) > 1:
        directions = [directions[0]] * len(measurements)
    if len(thresholds) != len(measurements) or len(directions) != len(measurements):
        raise ValueError(
            f"{len(measurements)} measurement column(s) but "
            f"{len(thresholds)} threshold(s) and {len(directions)} "
            f"direction(s): give one of each per measurement, or a single "
            f"threshold and direction to apply to all of them.")
    for col, thr, direction in zip(measurements, thresholds, directions):
        df = _apply_threshold(df, col, thr, direction)
    if identity not in df.columns:
        return []
    df = df.dropna(subset=[identity])
    if where:
        quoted_table = str(table).replace('"', '""')
        with contextlib.closing(
            connect_database(db_path, readonly=True, timeout=30)
        ) as conn:
            paths = {row[0] for row in conn.execute(
                f'SELECT "{identity}" FROM "{quoted_table}" WHERE {where}', params)}
        df = df[df[identity].isin(paths)]
    return df[[identity, annotation_column]].values.tolist()




#: png_list columns that describe where an object came from, offered as the
#: metadata source. `label` is deliberately absent: it is the object's id
#: within its field, not a property anyone annotates by.
METADATA_COLUMNS: Tuple[str, ...] = (
    "plateID", "wellID", "rowID", "columnID", "fieldID", "timeID",
)


def metadata_values(db_path: str, column: str, *,
                    table: str = DEFAULT_PNG_TABLE) -> List[str]:
    """The distinct values of one png_list metadata column, sorted.

    Values are read from the database, not inferred from a naming convention,
    because plate and well naming differs between users.

    :param db_path: the measurements database.
    :param column: one of :data:`METADATA_COLUMNS`.
    :returns: the distinct values, as strings, sorted; empty when the column
        or the database is missing.
    :raises ValueError: a column outside METADATA_COLUMNS, which would
        otherwise interpolate an arbitrary name into SQL.
    """
    if column not in METADATA_COLUMNS:
        raise ValueError(
            f"{column!r} is not a metadata column; expected one of "
            f"{list(METADATA_COLUMNS)}")
    if not _measurements_exist(db_path):
        return []
    with contextlib.closing(
        connect_database(db_path, readonly=True, timeout=30)
    ) as conn:
        cur = conn.cursor()
        cur.execute(f'PRAGMA table_info("{table}")')
        if column not in {row[1] for row in cur.fetchall()}:
            return []
        cur.execute(
            f'SELECT DISTINCT "{column}" FROM "{table}" '
            f'WHERE "{column}" IS NOT NULL')
        return sorted(str(row[0]) for row in cur.fetchall())


def paths_by_metadata(db_path: str, column: str,
                      values: Sequence[str],
                          *, table: str = DEFAULT_PNG_TABLE) -> List[str]:
    """png_paths whose ``column`` is one of ``values``.

    :param db_path: the measurements database.
    :param column: one of :data:`METADATA_COLUMNS`.
    :param values: the values to select.
    :returns: matching png_path strings.
    :raises ValueError: a column outside METADATA_COLUMNS.
    """
    if column not in METADATA_COLUMNS:
        raise ValueError(
            f"{column!r} is not a metadata column; expected one of "
            f"{list(METADATA_COLUMNS)}")
    if not _measurements_exist(db_path) or not values:
        return []
    wanted = [str(v) for v in values]
    placeholders = ",".join("?" for _ in wanted)
    with contextlib.closing(
        connect_database(db_path, readonly=True, timeout=30)
    ) as conn:
        cur = conn.cursor()
        cur.execute(f'PRAGMA table_info("{table}")')
        if column not in {row[1] for row in cur.fetchall()}:
            return []
        cur.execute(
            f'SELECT "{_annotation_identity(table)}" FROM "{table}" '
            f'WHERE CAST("{column}" AS TEXT) IN ({placeholders})', wanted)
        return [row[0] for row in cur.fetchall()]


def paths_by_measurements(db_path: str, annotation_column: str,
                          rules: Sequence[Mapping[str, Any]]) -> List[str]:
    """png_paths satisfying EVERY ``{column, threshold, direction}`` rule.

    The rules are combined with AND by :func:`fetch_filtered_paths`, the
    function the settings-panel filter uses, so the auto-annotator and the
    filter apply a threshold identically.

    :param db_path: the measurements database.
    :param annotation_column: the column being written (needed by the join).
    :param rules: mappings with ``column``, ``threshold`` and ``direction``
        (``'higher'`` or ``'lower'``).
    :returns: matching png_path strings.
    :raises ValueError: a rule missing a field, or an unknown direction.
    """
    return _crops_by_measurements(db_path, annotation_column, rules)


def _crops_by_measurements(db_path: str, annotation_column: str,
                           rules: Sequence[Mapping[str, Any]],
                           *, table: str = DEFAULT_PNG_TABLE) -> List[str]:
    """:func:`paths_by_measurements` on the crop table that is open.

    :param db_path: the measurements database.
    :param annotation_column: the column being written.
    :param rules: as there; ``'at_least'`` and ``'at_most'`` include the bound.
    :param table: the crop table.
    :returns: the identities of the matching crops.
    :raises ValueError: a bad rule, or a measurement the tables lack.
    """
    if not rules:
        return []
    columns, thresholds, directions = [], [], []
    for rule in rules:
        column = rule.get("column")
        threshold = rule.get("threshold")
        direction = str(rule.get("direction", "higher")).lower()
        if not column or threshold is None:
            raise ValueError(
                f"every measurement rule needs a column and a threshold: "
                f"{dict(rule)!r}")
        if direction not in ("higher", "lower", "at_least", "at_most"):
            raise ValueError(
                f"direction must be 'higher' or 'lower', got {direction!r}")
        columns.append(str(column))
        thresholds.append(float(threshold))
        directions.append(direction)
    if not _measurements_exist(db_path):
        return []
    frame = _measured_crops(db_path, table, annotation_column)
    unknown = [c for c in columns if c not in frame.columns]
    if unknown:
        raise ValueError(
            f"no measurement named {', '.join(map(repr, unknown))} in this "
            f"database")
    for column, threshold, direction in zip(columns, thresholds, directions):
        frame = _apply_threshold(frame, column, threshold, direction)
    identity = _annotation_identity(table)
    if identity not in frame.columns:
        return []
    return frame[identity].dropna().tolist()


def gate_paths(db_path: str, gates: Sequence[Any], *,
               table: str = DEFAULT_PNG_TABLE) -> List[str]:
    """png_paths surviving a chain of :class:`spacr.qt.widgets.gate_spec.Gate`.

    The route the Gate Editor was missing. The gate maths is NOT reproduced
    here -- ``GateClause`` evaluates the chain, exactly as it does when the
    same gates filter a plot, so a population gated on screen and a
    population annotated from it are the same population by construction.

    :param db_path: the measurements database.
    :param gates: the gate chain, outermost first.
    :returns: matching png_path strings.
    """
    if not gates:
        return []
    from .widgets.gate_spec import GateClause

    identity = _annotation_identity(table)
    frame = _measured_crops(db_path, table)
    if identity not in frame.columns:
        return []
    keep = GateClause(tuple(gates)).mask(frame)
    return frame.loc[keep, identity].dropna().astype(str).tolist()


def annotation_batch(paths: Iterable[str],
                     value: Optional[int]) -> Dict[str, Optional[int]]:
    """Turn a path list into the batch :meth:`SaveWorker.submit` takes.

    Every auto-annotation source builds its batch with this function. ``None``
    clears, as it does for a keystroke.

    :param paths: png_paths to label.
    :param value: the class number, or None to clear.
    :returns: ``{png_path: value}``.
    """
    return {str(path): value for path in paths}


def class_counts(db_path: str, annotation_column: str, *,
                 table: str = DEFAULT_PNG_TABLE) -> List[Tuple[int, int]]:
    """Return sorted list of (class_value, count) for annotated rows.

    :param db_path: path to the SQLite measurement database; a missing file
        gives an empty list.
    :param annotation_column: integer annotation column in ``table``. Values
        at or above ``spacr.suggest.SUGGESTION_OFFSET`` (model suggestions)
        and NULLs are not counted.
    """
    if not _measurements_exist(db_path):
        return []
    col = (annotation_column or "").replace('"', '""')
    with contextlib.closing(
        connect_database(db_path, readonly=True, timeout=30)
    ) as conn:
        cur = conn.cursor()
        from ..suggest import SUGGESTION_OFFSET

        cur.execute(
            f'SELECT "{col}" AS cls, COUNT(*) '
            f'FROM "{table}" WHERE "{col}" IS NOT NULL AND "{col}" < ? '
            f'GROUP BY "{col}" ORDER BY 1',
            (SUGGESTION_OFFSET,),
        )
        return [(int(r[0]), int(r[1])) for r in cur.fetchall() if r[0] is not None]


def clear_column(db_path: str, annotation_column: str, *,
                 table: str = DEFAULT_PNG_TABLE) -> None:
    """Null every value in ``annotation_column`` of ``png_list``.

    :param db_path: path to ``measurements.db``; missing files are ignored.
    :param annotation_column: column to reset.
    """
    if not _measurements_exist(db_path):
        return
    from spacr import store

    from ..suggest import verdict_column

    store.edit(db_path, [{"column": annotation_column or "", "value": None},
                         {"column": verdict_column(annotation_column or ""),
                          "value": None}],
               kind="annotation", source="annotator", table=table,
               every_row=True)


def find_last_annotated_offset(
    db_path: str,
    annotation_column: str,
    page_size: int,
    image_type: Optional[str] = None,
    *, table: str = DEFAULT_PNG_TABLE) -> Optional[int]:
    """Return the page-aligned offset of the last annotated row, or None.

    :param db_path: path to the SQLite measurement database; a missing file
        gives ``None``.
    :param annotation_column: annotation column scanned; any value other than
        NULL or ``0`` counts as annotated.
    :param page_size: rows per page; the last annotated row's index is rounded
        down to a multiple of it.
    """
    if not _measurements_exist(db_path):
        return None
    col = (annotation_column or "").replace('"', '""')
    with contextlib.closing(
        connect_database(db_path, readonly=True, timeout=30)
    ) as conn:
        cur = conn.cursor()
        where, params = _annotation_filter(image_type, table)
        clause = f" WHERE {where}" if where else ""
        cur.execute(f'SELECT "{col}" FROM "{table}"{clause} ORDER BY rowid', params)
        rows = cur.fetchall()
    last = None
    for i, (val,) in enumerate(rows):
        if val is not None and val != 0:
            last = i
    if last is None:
        return None
    return (last // page_size) * page_size



def _annotation_database_diagnostics(path, exception, pending):
    """Describe database startup without retaining paths, names or file contents.

    :param path: database target used only for local filesystem checks.
    :param exception: original failure whose SQLite code may be available.
    :param pending: queued annotation batches retained after startup failure.
    :returns: bounded allowlisted status, access and queue facts.
    """
    import stat

    facts = {'path': 'unknown', 'target': 'unknown', 'parent': 'unknown',
             'read': None, 'write': None, 'parent_read': None, 'parent_write': None,
             'code': None, 'queued': min(max(0, int(pending)), 1000000000)}
    code = getattr(exception, 'sqlite_errorcode', None)
    if type(code) is int and 0 <= code <= 65535:
        facts['code'] = code
    try:
        raw = os.fspath(path)
        facts['path'] = 'empty' if not raw else 'absolute' if os.path.isabs(raw) else 'relative'
        if not raw:
            return facts
        target = os.path.abspath(os.path.expanduser(raw))
        for key, candidate in (('target', target), ('parent', os.path.dirname(target))):
            try:
                mode = os.stat(candidate).st_mode
                facts[key] = 'file' if stat.S_ISREG(mode) else 'directory' if stat.S_ISDIR(mode) else 'other'
                prefix = '' if key == 'target' else 'parent_'
                facts[prefix + 'read'] = os.access(candidate, os.R_OK)
                facts[prefix + 'write'] = os.access(candidate, os.W_OK)
            except FileNotFoundError:
                facts[key] = 'missing'
            except (OSError, ValueError):
                pass
    except (OSError, ValueError, TypeError):
        pass
    return facts


class SaveWorker:
    """Runs in a daemon thread; consumes {png_path: annotation} batches
    from a Queue and commits them to the DB in coalesced transactions.
    """
    _SENTINEL = object()

    def __init__(self, db_path: str, annotation_column: str, *,
                 table: str = DEFAULT_PNG_TABLE):
        """Prepare an idle worker; call :meth:`start` to spawn its thread.

        :param db_path: path to the SQLite ``measurements.db``.
        :param annotation_column: column in ``table`` to write into.
        :param table: the crop table being annotated. A generated set lands
            under ``png_list_2`` and onwards, and a writer pointed at the
            wrong one would put a user's labels on somebody else's rows.
        """
        self.db_path = db_path
        try:
            if db_path:
                self.db_path = os.path.abspath(os.path.expanduser(os.fspath(db_path)))
        except (OSError, ValueError, TypeError):
            pass
        self.annotation_column = annotation_column
        self.table = table
        self._q: "queue.Queue[Any]" = queue.Queue()
        self._terminate = False
        self._busy = False
        self._pending_batches = 0
        self._last_save_ts: Optional[float] = None
        self._last_error: Optional[str] = None
        self._failed_batch: Optional[dict] = None
        self._failed_extra: Dict[str, dict] = {}
        self._seen: Dict[str, Optional[int]] = {}
        #: Labels whose crop is no longer in the table: nothing was written.
        self._unmatched = 0
        #: Labels another window had saved that this writer has overwritten.
        self._replaced = 0
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Spawn the daemon writer thread if it isn't already running."""
        if self._thread and self._thread.is_alive():
            return
        self._terminate = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, wait: bool = True) -> None:
        """Drain queued writes and stop the writer.

        A bounded five-second join used to let the screen disappear while the
        daemon thread still owned a live SQLite connection.  That is unsafe at
        application shutdown: CPython can finalize the sqlite extension while
        the thread is still inside it.  SQLite already bounds lock waits with
        its 30-second connection timeout, so a requested blocking stop waits
        for the thread to close its cursor and connection completely.
        """
        with self._lock:
            first_stop = not self._terminate
            self._terminate = True
        if first_stop:
            self._q.put(self._SENTINEL)
        if wait and self._thread:
            try:
                self._thread.join()
            except Exception:
                pass

    @property
    def is_alive(self) -> bool:
        """Whether the SQLite writer thread is still running."""
        return bool(self._thread and self._thread.is_alive())

    def submit(self, batch: dict, column: Optional[str] = None) -> None:
        """Enqueue a copy of the batch for saving.

        :param batch: ``{png_path: value}``; ``None`` clears.
        :param column: the column to write; the annotation column when
            omitted. The Annotate screen's judgements go to the
            ``<column>_verdict`` column through this same writer rather than
            through a second connection: one writer, one queue, one order.
            A batch for another column that cannot be written is kept in
            ``_failed_extra`` under its column, apart from
            ``_failed_batch``, so the annotation batch keeps the shape
            every reader of it expects.
        """
        if not batch:
            return
        other = None
        if column is not None and column != self.annotation_column:
            other = str(column)
        with self._lock:
            if self._last_error is not None:
                if other is not None:
                    self._failed_extra.setdefault(other, {}).update(batch)
                    return
                if self._failed_batch is None:
                    self._failed_batch = {}
                    self._pending_batches += 1
                self._failed_batch.update(batch)
                return
            self._pending_batches += 1
            self._q.put(dict(batch) if other is None else (other, dict(batch)))

    def _expect(self, seen: Mapping[str, Optional[int]]) -> None:
        """Say which stored labels the user was shown before changing them.

        :param seen: ``{identity: label}``; a label another window saved
            since then is counted in ``_replaced`` when it is overwritten.
        """
        with self._lock:
            self._seen.update(seen)

    def _take_unsaved(self) -> Dict[Optional[str], dict]:
        """Hand over every batch this stopped writer still holds.

        :returns: ``{column: {identity: value}}``; None stands for the
            annotation column. Empty when everything was committed.
        """
        if self.is_alive:
            return {}
        pending: dict = {}
        others: Dict[str, dict] = {}
        with self._lock:
            self._drain_into(pending, others)
            pending.update(self._failed_batch or {})
            for name, batch in self._failed_extra.items():
                others.setdefault(name, {}).update(batch)
            self._failed_batch, self._failed_extra = None, {}
            self._pending_batches = 0
        out: Dict[Optional[str], dict] = {None: pending, **others}
        return {name: batch for name, batch in out.items() if batch}

    def _drain_into(self, pending: dict, others: Dict[str, dict]) -> int:
        """Move the batches still queued into ``pending`` and ``others``.

        :returns: how many batches there were.
        """
        moved = 0
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return moved
            if item is not self._SENTINEL:
                self._absorb(item, pending, others)
                moved += 1
            self._q.task_done()

    def _keep_unsaved(self, exc: BaseException, pending: dict,
                      others: Dict[str, dict], remedy: str) -> None:
        """Record a failed save and keep its batches, with those queued since.

        :param exc: what stopped the save.
        :param pending: the annotation column's batch.
        :param others: the other columns' batches by name.
        :param remedy: the sentence that ends the message.
        """
        with self._lock:
            self._last_error = f"{type(exc).__name__}: {exc}. {remedy}"
            self._pending_batches -= self._drain_into(pending, others)
            self._failed_batch = pending
            for name, batch in others.items():
                self._failed_extra.setdefault(name, {}).update(batch)

    def _without_missing(self, columns: Dict[str, dict], identity: str) -> int:
        """Drop from ``columns`` the crops a store project's table no longer holds.

        An older database changes no row for such a crop and says so; the
        edit log of a store would record a label that belongs to nothing.

        :param columns: ``{column: {identity: value}}``, changed in place.
        :param identity: the table's identity column.
        :returns: how many labels were dropped; 0 when the table cannot be read.
        """
        paths = list(dict.fromkeys(p for batch in columns.values() for p in batch))
        held = set()
        try:
            with contextlib.closing(connect_database(
                    self.db_path, readonly=True, timeout=30)) as conn:
                for start in range(0, len(paths), 500):
                    part = paths[start:start + 500]
                    held.update(str(row[0]) for row in conn.execute(
                        f'SELECT "{identity}" FROM "{self.table}" WHERE '
                        f'"{identity}" IN ({",".join("?" * len(part))})',
                        part).fetchall())
        except Exception:
            LOG.debug("The crop table could not be compared", exc_info=True)
            return 0
        dropped = 0
        for batch in columns.values():
            for path in [p for p in batch if str(p) not in held]:
                del batch[path]
                dropped += 1
        return dropped

    def _count_replaced(self, pending: dict, identity: str) -> int:
        """How many labels of ``pending`` overwrite one saved by another window.

        Only a label is compared, not a model suggestion, which a label is
        meant to replace.

        :param pending: the annotation column's batch about to be written.
        :param identity: the table's identity column.
        :returns: the count; 0 when the stored labels cannot be read.
        """
        from ..suggest import SUGGESTION_OFFSET

        with self._lock:
            seen = {p: self._seen.pop(p) for p in list(pending)
                    if p in self._seen}
        if not seen:
            return 0
        quoted = (self.annotation_column or "").replace('"', '""')
        paths, stored = list(seen), {}
        try:
            with contextlib.closing(connect_database(
                    self.db_path, readonly=True, timeout=30)) as conn:
                for start in range(0, len(paths), 500):
                    part = paths[start:start + 500]
                    stored.update(conn.execute(
                        f'SELECT "{identity}", "{quoted}" FROM "{self.table}" '
                        f'WHERE "{identity}" IN '
                        f'({",".join("?" * len(part))})', part).fetchall())
        except Exception:
            LOG.debug("The stored labels could not be compared", exc_info=True)
            return 0
        return sum(1 for path, value in stored.items()
                   if value is not None and value not in (
                       seen[path], pending[path])
                   and value < SUGGESTION_OFFSET)

    @property
    def busy(self) -> bool:
        """True while the writer thread is inside a commit."""
        return self._busy

    @property
    def pending_batches(self) -> int:
        """Number of submitted-but-not-yet-committed batches."""
        with self._lock:
            return self._pending_batches

    @property
    def last_save_ts(self) -> Optional[float]:
        """POSIX timestamp of the most recent successful commit, or ``None``."""
        return self._last_save_ts

    @property
    def last_error(self) -> Optional[str]:
        """Actionable message for the latest writer failure, if any."""
        with self._lock:
            return self._last_error

    @staticmethod
    def _absorb(item, pending: dict, others: Dict[str, dict]) -> None:
        """Fold one queued item into the batch being coalesced.

        A plain dict is the annotation column's; a ``(column, dict)`` pair
        is another column's, kept under its name so one transaction writes
        every column that was queued.

        :param item: one queued batch, in either shape.
        :param pending: the annotation column's batch, updated in place.
        :param others: the other columns' batches by name, updated in place.
        """
        if isinstance(item, tuple):
            name, batch = item
            others.setdefault(str(name), {}).update(batch)
        else:
            pending.update(item)

    @staticmethod
    def _column_batch(pending: dict) -> dict:
        """One coalesced ``{png_path: value}`` batch as the journal takes it.

        Clears come before sets, as they always have; a set is an integer.

        :param pending: ``{png_path: value}``; ``None`` clears.
        :returns: ``{png_path: int or None}``.
        """
        cleared = {p: None for p, v in pending.items() if v is None}
        given = {p: int(v) for p, v in pending.items() if v is not None}
        return {**cleared, **given}

    def _run(self) -> None:
        """Drain the annotation queue into the database until told to stop.

        The database's journal mode is left as it is: enabling WAL blindly is
        unsafe for projects on NAS and NFS mounts, which is where a shared
        plate usually lives.
        """
        from spacr import store

        journal = None
        try:
            try:
                if self.db_path:
                    if not _measurements_exist(self.db_path):
                        os.stat(self.db_path)
                    _require_writable_annotation_database(self.db_path)
            except FileNotFoundError:
                raise FileNotFoundError(
                    _missing_annotation_database_message(self.db_path)) from None
            journal = store.journal(self.db_path, kind="annotation",
                                    source="annotator")
            col = self.annotation_column or ""
            identity = _annotation_identity(self.table)
            while True:
                try:
                    item = self._q.get(timeout=0.1)
                except queue.Empty:
                    if self._terminate:
                        break
                    continue
                if item is self._SENTINEL:
                    self._q.task_done()
                    break
                pending: dict = {}
                others: Dict[str, dict] = {}
                self._absorb(item, pending, others)
                while True:
                    try:
                        extra = self._q.get_nowait()
                        if extra is self._SENTINEL:
                            self._q.task_done()
                            self._q.put(self._SENTINEL)
                            break
                        self._absorb(extra, pending, others)
                        with self._lock:
                            self._pending_batches -= 1
                        self._q.task_done()
                    except queue.Empty:
                        break
                self._busy = True
                try:
                    columns = {}
                    if pending:
                        columns[col] = self._column_batch(pending)
                    for name, batch in others.items():
                        if batch:
                            columns[name] = self._column_batch(batch)
                    replaced = self._count_replaced(pending, identity)
                    missing = (self._without_missing(columns, identity)
                               if journal.where == "store" else 0)
                    written = journal.add_batch(self.table, columns,
                                                key_column=identity)
                except BaseException as exc:
                    self._keep_unsaved(
                        exc, pending, others,
                        "Annotations were not saved; resolve the database "
                        "problem before closing this module.")
                    self._busy = False
                    LOG.exception(
                        "Annotate database save failed for %s; the transaction "
                        "was rolled back and the batch remains unsaved",
                        self.db_path,
                    )
                    self._q.task_done()
                    break
                else:
                    self._replaced += replaced
                    self._unmatched += missing + max(0, sum(
                        map(len, columns.values())) - int(written or 0))
                    with self._lock:
                        self._pending_batches -= 1
                    self._last_save_ts = time.time()
                    self._busy = False
                    self._q.task_done()
        except BaseException as exc:
            if journal is None:
                exc._spacr_annotation_database = _annotation_database_diagnostics(
                    self.db_path, exc, self.pending_batches)
            with self._lock:
                if self._last_error is None:
                    self._last_error = (
                        f"{type(exc).__name__}: {exc}. The annotation "
                        "database writer could not start.")
            LOG.exception(
                "Annotate database writer stopped before saving queued edits")
        finally:
            if journal is not None:
                journal.close()
