"""Flat-field maps for optical pooled screen phenotype fields, and two ways to apply them.

A 20X phenotype field is not evenly lit: on plate A of Funk et al. 2022 the
corners receive about half the light of the centre. A cell measured in a
corner then reads dimmer than the same cell in the middle, and in a pooled
screen, where each guide's cells sit at random positions, that adds noise to
every intensity feature and biases the cells near the edge.

THE MAP. Per plate and channel, a few hundred fields are read, block-averaged
in 16 x 16 pixel blocks, and the per-block median over the fields is taken.
Cells move from field to field while the illumination does not, so the
median keeps the illumination and loses the cells. It is smoothed with a
Gaussian (sigma 6 blocks, about 96 field pixels); the nuclear channel, whose
sparse bright nuclei leave a noisier median, is then fitted with a 4th-order
2-D polynomial. The camera and background offset ``b`` is the 0.1th
percentile of every block mean, and the map is ``flat = (smooth - b) /
(centre - b)``: 1 at the centre. It is floored at 0.25, so no pixel is
multiplied by more than 4.

    observed = b + flat * (true - b)        corrected = (observed - b) / flat + b

THE EXACT CORRECTION divides every pixel before measuring
(:func:`correct_field`). It needs the raw images again, which on plate A
was 2.1 TB read and about 58 hours of measurement at six workers.

THE ANALYTIC CORRECTION moves the features already measured
(:func:`correct_features`). A mask pass (:func:`mask_pass`) gives, per cell,
compartment and channel, the mean gain ``g`` of ``1 / flat`` over the
compartment's pixels and the pixel count ``n``. Then:

    location (mean, median, mode, min, max, percentiles)   (v - b) g + b
    integrated                                            (v - b n) g + b n
    spread (std, range, iqr)                              v g
    cv, gini                                              recomputed
    everything else                                       unchanged

It is exact when the flat is constant over the cell, which it nearly is: it
varies by under 2 percent across a 70 pixel cell except in the far corners.
On 24 plate A fields (31,078 cells) checked against the exact correction,
location features moved from a median relative error of 6.9 to 0.10
percent, integrated from 6.9 to 0.01 and spread from 9.0 to 0.42. The mode
of a float image has no such rule, so the 12 ``*_mode_intensity`` features
are corrected as locations and flagged (:func:`flagged_features`).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from .project_layout import run_file as _run_file

FLAT_BLOCK = 16
FLAT_SIGMA = 6.0
FLAT_POLYNOMIAL_DEGREE = 4
FLAT_OFFSET_PERCENTILE = 0.1
FLAT_FLOOR = 0.25
FLAT_CENTRE_HALF = 9

LOCATION_STATISTICS = (
    "mean_intensity", "median_intensity", "mode_intensity", "min_intensity",
    "max_intensity", "percentile_5", "percentile_10", "percentile_25",
    "percentile_75", "percentile_85", "percentile_95")
SPREAD_STATISTICS = ("std_intensity", "range_intensity", "iqr_intensity")


def field_blocks(stack: np.ndarray, block: int = FLAT_BLOCK) -> np.ndarray:
    """One field as block means, the input :func:`build_flat_maps` takes.

    :param stack: ``(H, W, C)`` intensities of one field.
    :param block: the block edge in pixels; rows and columns past the last
        whole block are dropped.
    :returns: ``(H // block, W // block, C)`` float32 block means.
    """
    stack = np.asarray(stack, np.float32)
    if stack.ndim == 2:
        stack = stack[..., np.newaxis]
    height = stack.shape[0] // block * block
    width = stack.shape[1] // block * block
    return stack[:height, :width].reshape(
        height // block, block, width // block, block,
        stack.shape[2]).mean((1, 3))


def _polynomial_fit(plane: np.ndarray, degree: int) -> np.ndarray:
    """``plane`` replaced by its least-squares 2-D polynomial of ``degree``."""
    size = plane.shape[0]
    yy, xx = np.mgrid[:size, :size] / (size - 1) * 2 - 1
    terms = np.stack([(xx ** i * yy ** j).ravel()
                      for i in range(degree + 1)
                      for j in range(degree + 1 - i)], 1)
    coefficients, *_ = np.linalg.lstsq(terms, plane.ravel(), rcond=None)
    return (terms @ coefficients).reshape(plane.shape)


def build_flat_maps(blocks: np.ndarray, channels: Sequence[str], *,
                    polynomial_channels: Iterable[str] = ("DAPI",),
                    sigma: float = FLAT_SIGMA,
                    degree: int = FLAT_POLYNOMIAL_DEGREE,
                    offset_percentile: float = FLAT_OFFSET_PERCENTILE,
                    floor: float = FLAT_FLOOR,
                    centre_half: int = FLAT_CENTRE_HALF
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """Per-channel flat-field maps from many fields' block means.

    :param blocks: ``(N, h, w, C)`` block means of ``N`` fields
        (:func:`field_blocks`), square blocks grids.
    :param channels: the name of each of the ``C`` channels.
    :param polynomial_channels: channels whose smoothed median is also
        fitted with a 2-D polynomial; the nuclear channel by default.
    :param sigma: Gaussian sigma in blocks.
    :param degree: the polynomial's degree.
    :param offset_percentile: the percentile of all block means taken as
        the offset ``b``.
    :param floor: the smallest flat value, so the gain is at most
        ``1 / floor``.
    :param centre_half: half the edge, in blocks, of the centre window the
        map is normalised to.
    :returns: ``(maps, method)``: ``{channel: (h, w) float32 flat}``, 1 at
        the centre, and ``{channel: {"how", "offset", "centre", "flat_min",
        "flat_max"}}``.

    This is the method of the plate A pilot (seg-QC ``flat.py``) and of the
    plate B to D maps (``build_flat.py``); rebuilt from the same fields it
    gives the same arrays.
    """
    from scipy import ndimage

    blocks = np.asarray(blocks)
    if blocks.ndim != 4 or blocks.shape[3] != len(channels):
        raise ValueError(
            f"blocks must be (fields, h, w, {len(channels)}); got "
            f"{blocks.shape}")
    wanted = {str(c).upper() for c in polynomial_channels}
    size = blocks.shape[1]
    maps: Dict[str, np.ndarray] = {}
    method: Dict[str, dict] = {}
    for index, channel in enumerate(channels):
        median = np.median(blocks[..., index], 0)
        offset = float(np.percentile(blocks[..., index], offset_percentile))
        smooth = ndimage.gaussian_filter(median, sigma)
        if str(channel).upper() in wanted:
            smooth = _polynomial_fit(smooth, degree)
            how = (f"median, Gaussian sigma {sigma:g} (ds px), then "
                   f"{degree}th-order 2D polynomial fit")
        else:
            how = (f"median, Gaussian sigma {sigma:g} (ds px = "
                   f"{sigma * FLAT_BLOCK:g} field px)")
        centre = smooth[size // 2 - centre_half:size // 2 + centre_half,
                        size // 2 - centre_half:size // 2 + centre_half].mean()
        flat = np.clip((smooth - offset) / (centre - offset), floor, None)
        maps[str(channel)] = flat.astype(np.float32)
        method[str(channel)] = {"how": how, "offset": offset,
                                "centre": float(centre),
                                "flat_min": float(flat.min()),
                                "flat_max": float(flat.max())}
    return maps, method


def choose_flat_fields(pool: Sequence[Tuple[str, int]], count: int,
                       seed: int = 0) -> List[Tuple[str, int]]:
    """The fields a plate's maps are built from: a seeded random sample.

    :param pool: every ``(well, site)`` that may be used, in a fixed order.
    :param count: how many to take; all of them when fewer exist.
    :param seed: the seed of :func:`numpy.random.default_rng`.
    :returns: the chosen ``(well, site)``, in ``pool`` order.

    Random positions over the plate, so each map pixel sees cells and gaps
    alike; ``build_flat.py`` of the plate B to D maps draws the same way.
    """
    rng = np.random.default_rng(int(seed))
    take = min(int(count), len(pool))
    return [pool[i] for i in sorted(rng.choice(len(pool), take,
                                               replace=False))]


#: The zarr group, inside a maps folder, that holds one float32 array per map
#: named ``flat_<plate>_<CH>`` (item 1086); older folders hold ``.npy`` files
#: instead, which :func:`load_flat_map` still reads and nothing writes.
FLAT_STORE = "flat_maps.zarr"

#: Present in a maps folder while :func:`write_flat_maps` writes into it.
FLAT_WRITING = "maps_being_written.txt"


def _flat_npy_names(folder: str) -> List[str]:
    """The legacy ``flat_*.npy`` files in ``folder``."""
    return [n for n in (os.listdir(folder) if os.path.isdir(folder) else [])
            if n.startswith("flat_") and n.endswith(".npy")]


def _flat_zarr_names(folder: str) -> List[str]:
    """The flat fields stored in the zarr store of ``folder``."""
    path = os.path.join(folder, FLAT_STORE)
    if not os.path.isdir(path):
        return []
    from .image_store import open_zarr_group

    return sorted(k for k in open_zarr_group(path, mode="r").array_keys()
                  if k.startswith("flat_"))


def holds_flat_maps(folder: str) -> bool:
    """Whether a folder already holds a map record or maps in either format.

    :param folder: the maps folder.
    :returns: True when it has ``flat_info.json``, the zarr store or ``.npy`` maps.
    """
    return (os.path.isfile(os.path.join(folder, "flat_info.json"))
            or bool(_flat_npy_names(folder)) or bool(_flat_zarr_names(folder)))


def flat_map_channels(folder: str) -> Dict[str, str]:
    """``{CHANNEL: array name or .npy file name}`` of a folder's maps, zarr first.

    :param folder: the maps folder.
    :returns: the channel (upper case) to the stored name.
    """
    out = {n[:-4].rsplit("_", 1)[-1].upper(): n for n in _flat_npy_names(folder)}
    out.update({n.rsplit("_", 1)[-1].upper(): n for n in _flat_zarr_names(folder)})
    return out


def flat_md5(flat: np.ndarray) -> str:
    """The md5 of a map's float32 values, the digest recorded for zarr maps.

    :param flat: the map.
    :returns: the hex digest.
    """
    return hashlib.md5(np.ascontiguousarray(flat, np.float32).tobytes()).hexdigest()


def save_flat_map(folder: str, plate: str, channel: str, flat: np.ndarray,
                  attrs: Optional[Mapping[str, object]] = None, *,
                  leftover: bool = False) -> str:
    """Write one map into the folder zarr store, float32 and never overwritten.

    :param folder: the maps folder; the store is created in it.
    :param plate: the plate name used in the array name.
    :param channel: the channel the map corrects.
    :param flat: the map, stored as float32.
    :param attrs: more provenance attributes, such as the holdout fields.
    :param leftover: an array of that name was left by a build that was
        stopped before ``flat_info.json`` recorded it, so no run has used
        it; it is replaced.
    :returns: its md5 (:func:`flat_md5`).
    :raises FileExistsError: when the channel already has a map.
    """
    from .image_store import open_zarr_group

    data = np.ascontiguousarray(flat, np.float32)
    group = open_zarr_group(os.path.join(folder, FLAT_STORE), mode="a",
                            zarr_format=3)
    name = f"flat_{plate}_{channel}"
    if name in group and not leftover:
        raise FileExistsError(f"{name} exists; flat-field maps are never overwritten")
    array = group.create_array(name, shape=data.shape, dtype=np.float32,
                               chunks=data.shape, overwrite=leftover)
    array[...] = data
    digest = flat_md5(data)
    array.attrs.update({"channel": str(channel), "plate": str(plate),
                        "md5": digest, **json.loads(json.dumps(dict(attrs or {}),
                                                               default=str))})
    return digest


def load_flat_map(folder: str, channel: str) -> np.ndarray:
    """One map as stored: the zarr store first, a legacy ``.npy`` otherwise (read only).

    :param folder: the maps folder.
    :param channel: the channel wanted, matched without regard to case.
    :returns: the float32 map.
    :raises FileNotFoundError: when the folder has no map for the channel.
    """
    key = str(channel).upper()
    found = flat_map_channels(folder)
    if key not in found:
        raise FileNotFoundError(f"{folder} has no flat-field map for channel {channel}")
    name = found[key]
    if name.endswith(".npy"):
        return np.load(os.path.join(folder, name))
    from .image_store import open_zarr_group

    return np.asarray(open_zarr_group(os.path.join(folder, FLAT_STORE), mode="r")[name][...])


def flat_map_attrs(folder: str, channel: str) -> dict:
    """The provenance attributes of a zarr map; empty for a legacy ``.npy``.

    :param folder: the maps folder.
    :param channel: the channel wanted, matched without regard to case.
    :returns: the attributes.
    """
    name = flat_map_channels(folder).get(str(channel).upper(), "")
    if not name or name.endswith(".npy"):
        return {}
    from .image_store import open_zarr_group

    return dict(open_zarr_group(os.path.join(folder, FLAT_STORE), mode="r")[name].attrs)


def write_flat_maps(folder: str, plate: str, maps: Mapping[str, np.ndarray],
                    method: Mapping[str, dict], fields,
                    extra: Optional[Mapping[str, object]] = None) -> dict:
    """Write a plate's maps once, with their md5 and the fields used.

    :param folder: where the ``flat_maps.zarr`` store (arrays ``flat_<plate>_<CH>``)
        and ``flat_info.json`` go.
    :param plate: the plate name used in the file names.
    :param maps: ``{channel: flat}`` from :func:`build_flat_maps`.
    :param method: its ``method`` record.
    :param fields: the ``(well, site)`` the maps were built from.
    :param extra: more keys for ``flat_info.json``, such as when and from
        which wells the maps were built.
    :returns: the ``flat_info.json`` record.
    :raises FileExistsError: when the folder already holds maps. A map is
        recorded by md5 in every analysis that used it, so it is never
        overwritten; build into a new folder instead. Maps left by a build
        that was stopped before it wrote ``flat_info.json``
        (:data:`FLAT_WRITING` is still there) were never used and are
        written again.
    """
    writing = os.path.join(folder, FLAT_WRITING)
    leftover = (os.path.isfile(writing) and not _flat_npy_names(folder)
                and not os.path.isfile(os.path.join(folder, "flat_info.json")))
    if holds_flat_maps(folder) and not leftover:
        raise FileExistsError(
            f"{folder} already holds flat-field maps; they are never "
            "overwritten, so build into a new folder")
    os.makedirs(folder, exist_ok=True)
    with open(writing, "w", encoding="utf-8") as handle:
        handle.write("flat_info.json is written last; maps without it are incomplete\n")
    digests = {}
    for channel, flat in maps.items():
        digests[channel] = save_flat_map(
            folder, plate, channel, flat,
            {"holdout": [], "method": dict(method.get(channel) or {})}, leftover=leftover)
    by_well: Dict[str, List[int]] = {}
    for well, site in fields:
        by_well.setdefault(str(well), []).append(int(site))
    record = {"plate": plate, "n_fields": len(list(fields)),
              "fields_by_well": {w: sorted(v) for w, v in by_well.items()},
              "n_wells_used": len(by_well), "method": dict(method),
              "md5": digests, "immutable": True, **dict(extra or {})}
    with open(os.path.join(folder, "fields.json"), "w",
              encoding="utf-8") as handle:
        json.dump([[str(w), int(s)] for w, s in fields], handle)
    _write_flat_info(folder, record)
    os.remove(writing)
    return record


def _write_flat_info(folder: str, record: Mapping[str, object]) -> None:
    """Replace ``flat_info.json`` in one step: a stopped run leaves the old file or the new one."""
    from .checkpoint import _atomic_json

    _atomic_json(os.path.join(folder, "flat_info.json"), record, indent=1, sort_keys=False,
                 normalize=False, ensure_ascii=True, newline=False)


def load_flat_maps(folder: str, channels: Sequence[str]
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], dict]:
    """A plate's maps and offsets from a folder :func:`write_flat_maps` wrote.

    :param folder: holds ``flat_info.json`` and one map per channel (the
        ``flat_maps.zarr`` store, or legacy ``flat_*_<CH>.npy`` files); the plate A pilot's ``seg_qc`` folder has the same layout.
    :param channels: the channels wanted, matched without regard to case.
    :returns: ``(maps, offsets, info)``: ``{channel: flat}`` as stored,
        ``{channel: b}``, and the info record with each map's md5 (computed
        here when the record lacks it).
    :raises FileNotFoundError: when the folder lacks the record or a map.
    :raises ValueError: when a wanted channel's map is still pending
        (:func:`mark_pending`); build it with the ``ph_flatfield_objects``
        phase first.
    """
    info_path = os.path.join(folder, "flat_info.json")
    if not os.path.isfile(info_path):
        raise FileNotFoundError(
            f"{folder} holds no flat_info.json; build the maps first "
            "(phase ph_flatfield)")
    with open(info_path, encoding="utf-8") as handle:
        info = json.load(handle)
    method = {str(k).upper(): v for k, v in (info.get("method") or {}).items()}
    files = flat_map_channels(folder)
    maps, offsets, digests = {}, {}, dict(info.get("md5") or {})
    pending = {str(c).upper() for c in info.get("pending") or []}
    for channel in channels:
        key = str(channel).upper()
        if key in pending:
            from .qt.i18n import tr

            raise ValueError(tr(
                "the {channel} flat-field map in {folder} is still pending: run the "
                "ph_flatfield_objects phase (after ph_segment) before anything uses it",
                channel=channel, folder=folder))
        if key not in files or key not in method:
            raise FileNotFoundError(
                f"{folder} has no flat-field map for channel {channel}")
        maps[str(channel)] = load_flat_map(folder, channel)
        offsets[str(channel)] = float(method[key]["offset"])
        if key not in {str(k).upper() for k in digests}:
            digests[key] = flat_md5(maps[str(channel)])
    info["md5"] = digests
    info["folder"] = os.path.abspath(folder)
    return maps, offsets, info


def flat_planes(maps: Mapping[str, np.ndarray], shape: Tuple[int, int],
                lookups: Optional[Mapping[str, Mapping[str, object]]] = None
                ) -> Dict[str, np.ndarray]:
    """Each map brought to the field's pixels, bilinearly.

    :param maps: ``{channel: (h, w) flat}``.
    :param shape: ``(H, W)`` of a field.
    :param lookups: ``{CHANNEL: {"lookup", "block", "centre_offset"}}``
        (:func:`flat_lookups`); a channel not named is read by zoom, as
        every map before item 912 is.
    :returns: ``{channel: (H, W) float32 flat}``.
    """
    out = {}
    for channel, flat in maps.items():
        how = dict((lookups or {}).get(str(channel).upper()) or {})
        if how.get("lookup", "zoom_endpoints") == "zoom_endpoints":
            out[channel] = flat_to_field(flat, shape)
        else:
            out[channel] = flat_to_field(flat, shape, lookup=str(how["lookup"]),
                                         block=int(how.get("block", FLAT_BLOCK)),
                                         centre_offset=float(how.get("centre_offset", 8.0))
                                         ).astype(np.float32)
    return out


def correct_field(stack: np.ndarray, planes: Mapping[str, np.ndarray],
                  offsets: Mapping[str, float], channels: Sequence[str]
                  ) -> np.ndarray:
    """One field corrected pixel by pixel: ``(I - b) / flat + b``.

    :param stack: ``(H, W, C)`` intensities.
    :param planes: ``{channel: (H, W) flat}`` from :func:`flat_planes`.
    :param offsets: ``{channel: b}``.
    :param channels: the stack's channel names, in order.
    :returns: a float32 copy; the input is not changed.

    The offset is added back so a corrected pixel stays on the camera's
    scale and the background keeps its level; only the illumination
    falloff is divided out.
    """
    out = np.asarray(stack, np.float32).copy()
    for index, channel in enumerate(channels):
        offset = offsets[channel]
        out[..., index] = (out[..., index] - offset) / planes[channel] + offset
    return out


def mask_pass(nuclei: np.ndarray, cells: np.ndarray,
              inverse_planes: Optional[Mapping[str, np.ndarray]] = None):
    """Per-cell geometry of one field's masks, and the mean gain under each.

    :param nuclei: the field's nucleus labels, nucleus ``k`` in cell ``k``.
    :param cells: its cell labels.
    :param inverse_planes: ``{channel: (H, W) 1 / flat}`` in float64, or
        None for the geometry only.
    :returns: one row per cell label: ``label``; ``<c>_px`` per compartment
        (cell, nucleus, cytoplasm); ``cell_cy``/``cell_cx`` and
        ``nucleus_cy``/``nucleus_cx``, the pixel centroids; ``top``,
        ``bottom``, ``left``, ``right``, the cell's box;
        ``touches_field_edge`` and ``nucleus_touches_field_edge``; and
        ``cell_edge_distance_px`` and ``nucleus_edge_distance_px``
        (item 1209, :func:`field_edge_distance`), the fewest field pixels
        between the cell or nucleus box and the field's nearest edge, 0 for
        an object that touches it (int32; the nucleus distance is null for
        a cell without a nucleus). With planes, also ``<c>_<CH>_g``, the
        mean of ``1 / flat`` over the compartment's pixels.

    A cell touching the field's edge is cut: part of it lies outside the
    field, so its area and integrated intensities are too small. Where a
    neighbouring field holds the whole cell, that copy is the one to keep.

    Item 1024 (``cellless_nuclei`` ``'nucleus_only'``): a nucleus kept without
    a cell, one with no pixel inside any cell, gets a row too, and its
    ``touches_field_edge`` is that of its NUCLEUS mask. Without such a row the
    reader counts the object as cut (a missing value touches,
    :func:`spacr.ops_engine._ph_touches_edge`), which dropped every one of
    them. A field with no such nucleus gives the table it always gave.
    """
    import pandas as pd
    from scipy import ndimage
    from .measure import _derive_cytoplasm

    cells = np.asarray(cells).astype(np.int64)
    nuclei = np.asarray(nuclei).astype(np.int64)
    height, width = cells.shape
    size = int(max(cells.max(initial=0), nuclei.max(initial=0))) + 1
    cell_counts = np.bincount(cells.ravel(), minlength=size)
    labels = np.flatnonzero(cell_counts[1:]) + 1
    alone = _nucleus_only_labels(nuclei, cells, size)
    if labels.size == 0:
        if alone.size:
            return _with_nucleus_only(
                None, nuclei, alone, ndimage.find_objects(nuclei.astype(np.int32)),
                inverse_planes, height, width)
        return pd.DataFrame({"label": np.empty(0, np.int64)})
    cell_boxes = ndimage.find_objects(cells.astype(np.int32))
    nucleus_boxes = ndimage.find_objects(nuclei.astype(np.int32))
    rows, cols = np.indices(cells.shape, dtype=np.float64)
    cytoplasm = _derive_cytoplasm(cells, [nuclei])
    record = {"label": labels.astype(np.int64)}
    for name, mask in (("cell", cells), ("nucleus", nuclei),
                       ("cytoplasm", cytoplasm)):
        flat = mask.ravel()
        count = (cell_counts if name == "cell" else
                 np.bincount(flat, minlength=size)).astype(np.float64)
        record[f"{name}_px"] = count[labels]
        with np.errstate(invalid="ignore", divide="ignore"):
            if name != "cytoplasm":
                record[f"{name}_cy"] = (np.bincount(flat, rows.ravel(), size)
                                        / count)[labels]
                record[f"{name}_cx"] = (np.bincount(flat, cols.ravel(), size)
                                        / count)[labels]
            for channel, inverse in (inverse_planes or {}).items():
                record[f"{name}_{channel}_g"] = (
                    np.bincount(flat, np.asarray(inverse).ravel(), size)
                    / count)[labels]
    top = np.array([cell_boxes[l - 1][0].start for l in labels])
    bottom = np.array([cell_boxes[l - 1][0].stop for l in labels])
    left = np.array([cell_boxes[l - 1][1].start for l in labels])
    right = np.array([cell_boxes[l - 1][1].stop for l in labels])
    record.update(top=top, bottom=bottom, left=left, right=right)
    distance = field_edge_distance(top, left, bottom, right, height, width)
    record["touches_field_edge"] = distance == 0
    nucleus_distance = np.full(len(labels), -1, np.int64)
    for i, label in enumerate(labels):
        box = nucleus_boxes[label - 1] if label - 1 < len(nucleus_boxes) \
            else None
        if box is not None:
            nucleus_distance[i] = field_edge_distance(
                box[0].start, box[1].start, box[0].stop, box[1].stop,
                height, width)
    record["nucleus_touches_field_edge"] = nucleus_distance == 0
    record["cell_edge_distance_px"] = distance.astype(np.int32)
    record["nucleus_edge_distance_px"] = pd.array(
        np.where(nucleus_distance < 0, None, nucleus_distance).tolist(),
        dtype="Int32")
    table = pd.DataFrame(record)
    if alone.size:
        table = _with_nucleus_only(table, nuclei, alone, nucleus_boxes,
                                   inverse_planes, height, width)
    return table


def field_edge_distance(top, left, bottom, right, height, width):
    """The fewest field pixels between an object's box and the field's nearest edge (item 1209).

    ``min(top, left, height - bottom, width - right)`` with ``bottom`` and
    ``right`` the exclusive box ends (a ``find_objects`` slice's ``stop``):
    0 for an object that touches the edge, 2 for one whose nearest pixel
    has two free rows or columns between it and the edge. The box's
    extreme rows and columns are mask pixels, so this is also the distance
    of the mask. The one rule of :func:`mask_pass` and of a rescued seam
    cell (:func:`spacr.ops_engine._ph_rescue_and_check`).

    :param top: the first row of the box (scalar or array).
    :param left: the first column.
    :param bottom: one past the last row.
    :param right: one past the last column.
    :param height: the field height.
    :param width: the field width.
    :returns: the distance in field pixels, int64, of the inputs' shape.
    """
    return np.minimum.reduce([
        np.asarray(top, np.int64), np.asarray(left, np.int64),
        int(height) - np.asarray(bottom, np.int64),
        int(width) - np.asarray(right, np.int64)])


def _nucleus_only_labels(nuclei, cells, size):
    """The nucleus labels with no pixel inside any cell (item 1024).

    :param nuclei: the field's nucleus labels.
    :param cells: its cell labels.
    :param size: one more than the largest label of either mask.
    :returns: the sorted labels of the nuclei kept without a cell
        (``cellless_nuclei`` ``'nucleus_only'``); empty when every nucleus
        lies in a cell, as every default run has it.
    """
    inside = np.bincount(nuclei[cells > 0], minlength=size) > 0
    present = np.bincount(nuclei.ravel(), minlength=size) > 0
    present[0] = False
    return np.flatnonzero(present & ~inside)


def _with_nucleus_only(table, nuclei, alone, nucleus_boxes, inverse_planes,
                       height, width):
    """Append one row per nucleus kept without a cell to a mask pass table.

    :param table: the cell rows, or None when the field has no cell.
    :param nuclei: the field's nucleus labels.
    :param alone: :func:`_nucleus_only_labels`.
    :param nucleus_boxes: ``find_objects`` of the nuclei.
    :param inverse_planes: as :func:`mask_pass`.
    :param height: the field height.
    :param width: the field width.
    :returns: the table with a row for each such nucleus: its cell counts 0,
        its nucleus counts and centroid (also given as the cell centroid, the
        object centre), its box in the cell box columns and
        ``touches_field_edge`` and ``nucleus_touches_field_edge`` both from
        the NUCLEUS mask, so a nucleus at the field edge is cut and one in
        the interior is whole; ``cell_edge_distance_px`` and
        ``nucleus_edge_distance_px`` are both the nucleus box's distance.
    """
    import pandas as pd

    size = int(nuclei.max()) + 1
    counts = np.bincount(nuclei.ravel(), minlength=size).astype(np.float64)
    rows, cols = np.indices(nuclei.shape, dtype=np.float64)
    boxes = [nucleus_boxes[int(v) - 1] for v in alone]
    top = np.array([b[0].start for b in boxes])
    bottom = np.array([b[0].stop for b in boxes])
    left = np.array([b[1].start for b in boxes])
    right = np.array([b[1].stop for b in boxes])
    distance = field_edge_distance(top, left, bottom, right, height, width)
    edge = distance == 0
    flat = nuclei.ravel()
    record = {"label": alone.astype(np.int64),
              "cell_px": np.zeros(alone.size), "nucleus_px": counts[alone],
              "cytoplasm_px": np.zeros(alone.size)}
    with np.errstate(invalid="ignore", divide="ignore"):
        record["nucleus_cy"] = (np.bincount(flat, rows.ravel(), size)
                                / counts)[alone]
        record["nucleus_cx"] = (np.bincount(flat, cols.ravel(), size)
                                / counts)[alone]
        for channel, inverse in (inverse_planes or {}).items():
            record[f"cell_{channel}_g"] = np.full(alone.size, np.nan)
            record[f"cytoplasm_{channel}_g"] = np.full(alone.size, np.nan)
            record[f"nucleus_{channel}_g"] = (
                np.bincount(flat, np.asarray(inverse).ravel(), size)
                / counts)[alone]
    record["cell_cy"] = record["nucleus_cy"]
    record["cell_cx"] = record["nucleus_cx"]
    record.update(top=top, bottom=bottom, left=left, right=right,
                  touches_field_edge=edge, nucleus_touches_field_edge=edge,
                  cell_edge_distance_px=distance.astype(np.int32),
                  nucleus_edge_distance_px=pd.array(distance.tolist(),
                                                    dtype="Int32"))
    extra = pd.DataFrame(record)
    if table is None:
        return extra
    extra = extra.reindex(columns=table.columns)
    return pd.concat([table, extra], ignore_index=True)


def correction_kind(column: str, channels: Sequence[str]) -> Optional[str]:
    """How the analytic correction moves one feature column.

    :param column: a cell table column, ``<compartment>_<channel>_<stat>``.
    :param channels: the channel names; matched without regard to case.
    :returns: ``"loc"``, ``"spread"``, ``"int"``, ``"cv"``, ``"gini"``, or
        None for a column the correction leaves unchanged.
    """
    parts = str(column).split("_", 2)
    if len(parts) < 3 or parts[1] not in {str(c).lower() for c in channels}:
        return None
    statistic = parts[2]
    if statistic in LOCATION_STATISTICS:
        return "loc"
    if statistic in SPREAD_STATISTICS:
        return "spread"
    if statistic == "integrated_intensity":
        return "int"
    if statistic == "cv_intensity":
        return "cv"
    if statistic == "gini_intensity":
        return "gini"
    return None


def correction_inputs(features: Sequence[str], channels: Sequence[str]
                      ) -> List[str]:
    """The columns :func:`correct_features` reads to correct ``features``.

    :param features: the columns to correct.
    :param channels: the channel names.
    :returns: ``features`` plus the mean and std columns their cv and gini
        are recomputed from, in a stable order.
    """
    out = list(features)
    for column in features:
        if correction_kind(column, channels) in ("cv", "gini"):
            compartment, channel = str(column).split("_")[:2]
            for statistic in ("mean_intensity", "std_intensity"):
                extra = f"{compartment}_{channel}_{statistic}"
                if extra not in out:
                    out.append(extra)
    return out


def correct_features(frame, gains, features: Sequence[str],
                     offsets: Mapping[str, float]):
    """The analytic flat-field correction of measured features.

    :param frame: one row per cell, holding ``features`` and the columns
        :func:`correction_inputs` names.
    :param gains: a frame aligned with ``frame`` holding the
        :func:`mask_pass` columns ``<compartment>_<CH>_g`` and
        ``<compartment>_px``.
    :param features: the columns to return.
    :param offsets: ``{channel: b}``, keyed by the channel names the gain
        columns use.
    :returns: a float32 frame of ``features``; a column the correction does
        not move is returned as measured.

    Each kind moves as the module docstring states. Values are computed in
    float64 and the cv and gini from the corrected mean and std before the
    result is cast, which is what the plate A pilot's ``flat_correct.py``
    did.
    """
    channels = list(offsets)
    by_lower = {str(c).lower(): c for c in channels}
    out = frame[list(features)].copy()
    needed = correction_inputs(features, channels)
    work = {}
    for column in needed:
        kind = correction_kind(column, channels)
        if kind is None or kind in ("cv", "gini"):
            continue
        compartment, lower = column.split("_")[:2]
        channel = by_lower[lower]
        gain = gains[f"{compartment}_{channel}_g"].to_numpy(np.float64)
        offset = float(offsets[channel])
        value = frame[column].to_numpy(np.float64)
        if kind == "loc":
            work[column] = (value - offset) * gain + offset
        elif kind == "spread":
            work[column] = value * gain
        else:
            count = gains[f"{compartment}_px"].to_numpy(np.float64)
            work[column] = (value - offset * count) * gain + offset * count
    for column in features:
        kind = correction_kind(column, channels)
        if kind not in ("cv", "gini"):
            continue
        compartment, lower = column.split("_")[:2]
        before = frame[f"{compartment}_{lower}_mean_intensity"].to_numpy(
            np.float64)
        after = work[f"{compartment}_{lower}_mean_intensity"]
        with np.errstate(invalid="ignore", divide="ignore"):
            if kind == "cv":
                work[column] = work[f"{compartment}_{lower}_std_intensity"] \
                    / after
            else:
                gain = gains[f"{compartment}_{by_lower[lower]}_g"].to_numpy(
                    np.float64)
                work[column] = frame[column].to_numpy(np.float64) * before \
                    * gain / after
    for column in features:
        if column in work:
            out[column] = work[column]
    return out.astype(np.float32)


def flagged_features(features: Sequence[str], channels: Sequence[str]
                     ) -> List[str]:
    """The intensity features the analytic correction cannot get right.

    :param features: the feature columns.
    :param channels: the channel names.
    :returns: the ``*_mode_intensity`` columns. The mode of a float image is
        not a location the gain moves predictably, so it is corrected as
        one and flagged rather than trusted.
    """
    return [c for c in features if correction_kind(c, channels) == "loc"
            and str(c).endswith("_mode_intensity")]


#: The fits :func:`fit_nuclear_flat` knows, the first being the default.
#: ``local_quadratic_log`` is item 912's map; the other two are the losing
#: arms of its comparison, kept so their maps can be rebuilt.
NUCLEAR_FITS = ("local_quadratic_log", "gaussian", "local_linear")

#: How a map is read at field pixels (:func:`flat_to_field`): map pixel
#: ``i`` at field pixel ``block * i + centre_offset``, or where
#: ``scipy.ndimage.zoom`` puts it, ``i * (H - 1) / (h - 1)``.
FLAT_LOOKUPS = ("block_centre", "zoom_endpoints")

#: Where a fitted map is evaluated: at each block's own centre, or at the
#: field position the zoom lookup will read it from.
FLAT_MAP_GRIDS = ("block_centre", "lookup")

#: The radius bins, in field pixels from the field centre, of the held-out
#: radial table (:func:`radial_table`).
RADIAL_EDGES = (0, 500, 1000, 1400, 1600, 1800, 1900, 2000, 2100)

#: The effective objects a block of an object map must rest on
#: (:func:`block_support`), or its value is replaced
#: (:func:`replace_thin_blocks`, item 1179). It is derived from the object
#: tables of two Funk plates, four channels each: the count at which the 95 %
#: bootstrap interval of a block value is +-5 % of that value (half the width
#: of the interval, relative to the value above the camera offset;
#: :func:`support_for_interval`, 34 fields per well, 200 draws of whole
#: fields). The channels need 43 to 507, most for the nuclear stain with the
#: widest spread between nuclei; 600 is above all of them. The count grows
#: with the square of that spread, so another stain can need more:
#: ``tools/flat_sample_size.py --support`` derives it for a plate. Synthetic
#: tables with a known flat-field and a log-normal spread of 0.45 (natural
#: log) need 489 to 534 at 8 to 120 objects per block.
FLAT_MIN_OBJECTS = 600

#: In a thin map a block needs only this share of the effective objects it
#: would have at its place in a field evenly filled with the median count of
#: the map. With few fields even the middle of the map is below
#: :data:`FLAT_MIN_OBJECTS`; that count alone would replace most of the map.
#: A quarter had the smallest error against the known flat-field of 40
#: synthetic cases (4 to 293 objects per block): 3.8 % in the corner against
#: 36 % with the count alone, and it replaced nothing in an even field. From
#: about 120 objects per block the count alone decides almost everywhere.
FLAT_EVEN_SHARE = 0.25

_LINEAR_TERMS = ((0, 0), (1, 0), (0, 1))
_QUADRATIC_TERMS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
_DEFAULT_RIDGE = {"local_quadratic_log": 1e-6, "local_linear": 1e-9}


def nuclear_median_grid(cy, cx, values, *, block: int = FLAT_BLOCK,
                        size: Union[int, Tuple[int, int]] = 185) -> Tuple[np.ndarray, np.ndarray]:
    """Per map cell, the median of the nuclei's values and how many there are.

    :param cy: nucleus centroid rows, in field pixels.
    :param cx: nucleus centroid columns.
    :param values: one value per nucleus, such as its mean DNA intensity
        with no flat-field applied.
    :param block: field pixels per map cell along each axis.
    :param size: map cells along each axis; a centroid past the last cell
        counts in it.
    :returns: ``(median, count)``, two ``(size, size)`` float64 arrays;
        ``median`` is NaN where no nucleus fell.

    A nucleus is bright where the light is and its own size, so the median
    over the nuclei of a cell follows the illumination, while the pixel
    median of a DNA image is mostly background between nuclei and falls
    less steeply toward the corners. Non-finite values are left out.
    """
    import pandas as pd

    cy = np.asarray(cy, np.float64)
    cx = np.asarray(cx, np.float64)
    values = np.asarray(values, np.float64)
    keep = np.isfinite(values) & np.isfinite(cy) & np.isfinite(cx)
    rows, cols = _grid_shape(size)
    iy = np.clip((cy[keep] // block).astype(int), 0, rows - 1)
    ix = np.clip((cx[keep] // block).astype(int), 0, cols - 1)
    grouped = pd.DataFrame({"k": iy * cols + ix, "v": values[keep]}).groupby("k").v
    median = np.full(rows * cols, np.nan)
    count = np.zeros(rows * cols)
    medians = grouped.median()
    sizes = grouped.size()
    median[medians.index] = medians.to_numpy()
    count[sizes.index] = sizes.to_numpy()
    return median.reshape(rows, cols), count.reshape(rows, cols)


def _grid_shape(size) -> Tuple[int, int]:
    """``(rows, cols)`` of a map or field size given as one number or a pair."""
    if np.ndim(size) == 0:
        return int(size), int(size)
    rows, cols = size
    return int(rows), int(cols)


def normalise_flat(surface: np.ndarray, offset: float, *, floor: float = 0.10,
                   centre_cells: int = 2 * FLAT_CENTRE_HALF
                   ) -> Tuple[np.ndarray, float]:
    """A smooth surface as a flat-field map: 1 at the centre, floored.

    :param surface: the fitted surface on the camera's scale.
    :param offset: the camera offset ``b``.
    :param floor: the smallest map value, so the gain is at most
        ``1 / floor``.
    :param centre_cells: the edge, in map cells, of the central square
        whose mean is 1 after normalising.
    :returns: ``(flat, centre)``: ``clip((surface - b) / (centre - b),
        floor)`` and the centre's mean on the camera's scale.
    """
    rows, cols = surface.shape[:2]
    half = int(centre_cells) // 2
    centre = surface[rows // 2 - half:rows // 2 + half, cols // 2 - half:cols // 2 + half].mean()
    return np.clip((surface - offset) / (centre - offset), floor, None), float(centre)


def lookup_positions(size: int, field_px: int, *, block: int = FLAT_BLOCK,
                     centre_offset: float = 8.0) -> np.ndarray:
    """Where the zoom lookup reads each map pixel, in map-cell units.

    :param size: map pixels along the axis.
    :param field_px: field pixels along the axis.
    :param block: field pixels per map cell.
    :param centre_offset: field-pixel offset of a cell's centre.
    :returns: ``(i * (field_px - 1) / (size - 1) - centre_offset) / block``
        for every map pixel ``i``: ``scipy.ndimage.zoom`` puts map pixel
        ``i`` at field pixel ``i * (field_px - 1) / (size - 1)``, which on
        a 185-cell map of a 2,960 px field is up to 8 px past the centre of
        the cell it was measured on.
    """
    return (np.arange(size) * (int(field_px) - 1) / (size - 1) - centre_offset) / block


def _local_fit(values: np.ndarray, weights: np.ndarray, terms, sigma: float,
               ridge: float) -> np.ndarray:
    """Per map cell, the weighted least-squares coefficients of ``terms``.

    :param values: the value of every cell (anything where the weight is 0).
    :param weights: the weight of every cell before the Gaussian.
    :param terms: ``(power of x, power of y)`` per term.
    :param sigma: the Gaussian weight sigma in map cells; every moment is
        smoothed with ``mode="constant"``.
    :param ridge: added to the diagonal of each normal-equation system.
    :returns: ``(h, w, len(terms))`` coefficients in map-pixel coordinates.
    """
    from scipy import ndimage

    rows, cols = values.shape[:2]
    yy, xx = np.mgrid[:rows, :cols].astype(np.float64)
    count = len(terms)
    moments = np.zeros((rows, cols, count, count))
    right = np.zeros((rows, cols, count))
    for i, (a1, b1) in enumerate(terms):
        right[..., i] = ndimage.gaussian_filter(weights * values * xx ** a1 * yy ** b1, sigma,
                                                mode="constant")
        for j, (a2, b2) in enumerate(terms):
            moments[..., i, j] = ndimage.gaussian_filter(
                weights * xx ** (a1 + a2) * yy ** (b1 + b2), sigma, mode="constant")
    return np.linalg.solve(moments + ridge * np.eye(count), right[..., None])[..., 0]


def _evaluate(coefficients: np.ndarray, terms, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """The polynomial of each cell's coefficients at ``(ys, xs)``."""
    return sum(coefficients[..., i] * xs ** a1 * ys ** b1 for i, (a1, b1) in enumerate(terms))


def _fit_terms(fit: str):
    """The polynomial terms of one of :data:`NUCLEAR_FITS`; the Gaussian mean is the constant alone."""
    return {"local_quadratic_log": _QUADRATIC_TERMS, "local_linear": _LINEAR_TERMS}.get(fit, ((0, 0),))


def _evaluation_grid(rows: int, cols: int, map_grid: str, field_px, block: int,
                     centre_offset: float) -> Tuple[np.ndarray, ...]:
    """Where each map cell is evaluated, and the cell whose local fit is used.

    :returns: ``(ty, tx, near_y, near_x)``: the positions along each axis in
        map-cell units and the nearest cell of each.
    """
    if map_grid == "lookup":
        px_rows, px_cols = _grid_shape(field_px) if field_px else (rows * block, cols * block)
        ty = lookup_positions(rows, px_rows, block=block, centre_offset=centre_offset)
        tx = lookup_positions(cols, px_cols, block=block, centre_offset=centre_offset)
    else:
        ty, tx = np.arange(rows, dtype=np.float64), np.arange(cols, dtype=np.float64)
    return (ty, tx, np.clip(np.rint(ty).astype(int), 0, rows - 1),
            np.clip(np.rint(tx).astype(int), 0, cols - 1))


def block_support(count: np.ndarray, *, fit: str = "local_quadratic_log", sigma_px: float = 32.0,
                  block: int = FLAT_BLOCK, map_grid: str = "block_centre",
                  field_px: Optional[Union[int, Tuple[int, int]]] = None,
                  centre_offset: float = 8.0, min_reach: Optional[float] = None) -> np.ndarray:
    """The effective number of objects each block value of an object map rests on (item 1179).

    :param count: objects per map cell (:func:`nuclear_median_grid`).
    :param fit: see :func:`fit_nuclear_flat`.
    :param sigma_px: see :func:`fit_nuclear_flat`.
    :param block: see :func:`fit_nuclear_flat`.
    :param map_grid: see :func:`fit_nuclear_flat`.
    :param field_px: see :func:`fit_nuclear_flat`.
    :param centre_offset: see :func:`fit_nuclear_flat`.
    :param min_reach: the objects that must be in reach of a block
        (:func:`_objects_in_reach`); None takes the number of coefficients of
        the fit. With fewer no fit is determined, and the formula below would
        give a large number.
    :returns: an array of the map's shape; 0 where too few objects are in reach.

    A fitted value is a weighted sum of the block medians around it,
    ``sum(l_i * m_i)`` with ``sum(l_i) = 1``. This is
    ``1 / sum(l_i^2 / n_i)``: the number of objects in one block that would
    give a value as uncertain. It holds how many objects are near AND on
    which sides. A block with objects all around it averages and the number is
    large; one with objects on one side only is extrapolated, its ``l_i``
    grow large with both signs, and the number falls although the same
    objects are near. On synthetic tables the bootstrap interval of a block
    value follows this number at every density; the plain Gaussian-weighted
    count (:func:`_least_support`) does not.
    """
    from scipy import ndimage

    count = np.asarray(count, np.float64)
    rows, cols = count.shape
    sigma = float(sigma_px) / block
    terms = _fit_terms(fit)
    reach = int(4.0 * sigma + 0.5)
    u = np.arange(-reach, reach + 1) / sigma
    bell = np.exp(-0.5 * u ** 2)

    def moment(a: int, b: int, kernel: np.ndarray) -> np.ndarray:
        """The weighted moment ``x^a y^b`` around every cell, in units of sigma."""
        across = ndimage.correlate1d(count, kernel * u ** a, axis=1, mode="constant")
        return ndimage.correlate1d(across, kernel * u ** b, axis=0, mode="constant")

    shape = (rows, cols, len(terms), len(terms))
    once, twice = np.zeros(shape), np.zeros(shape)
    for i, (a1, b1) in enumerate(terms):
        for j, (a2, b2) in enumerate(terms):
            once[..., i, j] = moment(a1 + a2, b1 + b2, bell)
            twice[..., i, j] = moment(a1 + a2, b1 + b2, bell ** 2)
    ty, tx, near_y, near_x = _evaluation_grid(rows, cols, map_grid if fit != "gaussian" else "block_centre",
                                              field_px, block, centre_offset)
    once, twice = once[near_y[:, None], near_x[None, :]], twice[near_y[:, None], near_x[None, :]]
    dy, dx = np.meshgrid((ty - near_y) / sigma, (tx - near_x) / sigma, indexing="ij")
    at = np.stack([dx ** a * dy ** b for a, b in terms], axis=-1)
    near = once[..., 0, 0]
    steady = (1e-9 * near + 1e-12)[..., None, None] * np.eye(len(terms))
    weights = np.linalg.solve(once + steady, at[..., None])[..., 0]
    variance = np.einsum("...i,...ij,...j", weights, twice, weights)
    enough = len(terms) if min_reach is None else max(float(min_reach), 1e-9)
    return np.where(near >= enough, 1.0 / np.maximum(variance, 1e-300), 0.0)


def replace_thin_blocks(flat: np.ndarray, count: np.ndarray, min_objects: float = FLAT_MIN_OBJECTS,
                        **options) -> Tuple[np.ndarray, Dict[str, object]]:
    """Blocks resting on too few objects take the nearest well-supported value (item 1179).

    :param flat: the fitted map.
    :param count: objects per block (:func:`nuclear_median_grid`).
    :param min_objects: the effective objects a block needs
        (:func:`block_support`, :data:`FLAT_MIN_OBJECTS`); 0 replaces
        nothing.
    :param options: the fit, as :func:`block_support` takes it.
    :returns: ``(flat, record)``. Every other block keeps its bytes. The
        record has ``min_objects``; ``even_share`` and ``median_count``, from
        which a thin map lowers the number (:data:`FLAT_EVEN_SHARE`);
        ``needed``, the number applied in the middle of the map; ``count``,
        ``share_pct`` and ``cells`` (``[row, column]``) of the replaced
        blocks; ``least_kept``, the lowest support of a block that keeps its
        value; ``kept_below_min_pct``, the share of the map that keeps its
        value on fewer than ``min_objects``; ``basis``, where the default
        number comes from; ``rule``; ``reason``, when the map is left as fitted because
        no block is well supported; and ``note``, in plain words, when the
        map is sparse and its values can be less certain than +-5 %.

    Nothing is extrapolated: a replaced block is a copy of the nearest
    block (Euclidean, over the map) that is well supported, so the map never
    leaves the range of its supported blocks. A map whose median block holds
    no object has no even field to compare with and is left as fitted.
    """
    from scipy import ndimage

    count = np.asarray(count, np.float64)
    support = block_support(count, **options)
    median = float(np.median(count))
    needed = np.zeros(count.shape)
    if min_objects:
        needed = np.minimum(float(min_objects),
                            FLAT_EVEN_SHARE * median * block_support(np.ones(count.shape), min_reach=0,
                                                                     **options))
    thin = support < needed
    reason = None
    if min_objects and not median:
        reason = "left as fitted: the median block holds no object"
    elif thin.all():
        reason = "left as fitted: no block rests on enough objects"
        thin = np.zeros(count.shape, bool)
    if thin.any():
        nearest = ndimage.distance_transform_edt(thin, return_distances=False, return_indices=True)
        flat = np.where(thin, flat[tuple(nearest)], flat)
    record: Dict[str, object] = {
        "rule": "nearest well-supported block" if min_objects and not reason else "off",
        "min_objects": float(min_objects), "even_share": FLAT_EVEN_SHARE, "median_count": median,
        "needed": float(needed.max()), "least_kept": float(support[~thin].min()),
        "kept_below_min_pct": float(100 * (~thin & (support < float(min_objects))).mean()),
        "basis": f"the default min_objects, {FLAT_MIN_OBJECTS}, is at or above the effective count at which the "
                 "95 % bootstrap interval of a block value was +-5 % in every channel measured (two plates, "
                 "four channels, 43 to 507); another stain can need more",
        "count": int(thin.sum()), "share_pct": float(100 * thin.mean()),
        "cells": np.argwhere(thin).tolist(), "shape": list(count.shape)}
    if reason:
        record["reason"] = reason
    if min_objects and record["needed"] < float(min_objects):
        record["note"] = (
            f"This map is sparse: its blocks rest on fewer objects than asked for, so their values can be less "
            f"certain than +-5 %. A block was kept from {record['needed']:.0f} effective objects instead of "
            f"{float(min_objects):.0f}; the least supported block kept rests on {record['least_kept']:.0f}. "
            "More fields give a more certain map.")
    return flat, record


def replaced_summary(info: Mapping[str, object]) -> Dict[str, object]:
    """The numbers of a map record's ``replaced_blocks`` for a run report, without the block list.

    :param info: the record of :func:`build_nuclear_flat`.
    :returns: the count and share of replaced blocks, the limit asked for
        (``min_objects``) and applied (``needed``), the lowest support of a
        block kept (``least_kept``), and the reason or note when there is one.
    """
    record = dict(info["replaced_blocks"])
    return {k: record[k] for k in ("count", "share_pct", "min_objects", "needed", "least_kept",
                                   "kept_below_min_pct", "reason", "note") if k in record}


def in_replaced_block(info: Optional[Mapping[str, object]], channels: Sequence[str], cy, cx,
                      shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Which positions lie in a map block that took the value of another (item 1179).

    :param info: the record :func:`load_flat_maps` returns.
    :param channels: the channels used; a position counts when the map of any
        of them was replaced there.
    :param cy: rows in field pixels.
    :param cx: columns.
    :param shape: ``(H, W)`` of the field.
    :returns: a nullable boolean array, null where a position is missing;
        None when no map of the channels was built with the rule (an older
        map, a pixel map, or one fitted with ``min_objects`` 0). A position
        belongs to the map value nearest to it in the recorded lookup.
    """
    import pandas as pd

    wanted = {str(c).upper() for c in channels}
    cy, cx = np.asarray(cy, np.float64), np.asarray(cx, np.float64)
    known = np.isfinite(cy) & np.isfinite(cx)
    found = None
    for channel, method in dict((info or {}).get("method") or {}).items():
        record = method.get("replaced_blocks") if isinstance(method, Mapping) else None
        if str(channel).upper() not in wanted or not record or not record.get("min_objects"):
            continue
        found = np.zeros(cy.shape, bool) if found is None else found
        if not record["cells"]:
            continue
        mask = np.zeros(tuple(record["shape"]), bool)
        mask[tuple(np.array(record["cells"]).T)] = True
        index = []
        for at, length, cells in zip((cy, cx), shape, mask.shape):
            place = ((np.where(known, at, 0) - float(method.get("centre_offset", 8.0)))
                     / int(method.get("block", FLAT_BLOCK))
                     if method.get("lookup") == "block_centre"
                     else np.where(known, at, 0) * (cells - 1) / max(1, int(length) - 1))
            index.append(np.clip(np.rint(place).astype(int), 0, cells - 1))
        found |= mask[tuple(index)]
    if found is None:
        return None
    return pd.array(np.where(known, found, None).tolist(), dtype="boolean")


def fit_nuclear_flat(median: np.ndarray, count: np.ndarray, offset: float, *,
                     fit: str = "local_quadratic_log", sigma_px: float = 32.0,
                     block: int = FLAT_BLOCK, ridge: Optional[float] = None,
                     floor: float = 0.10, centre_cells: int = 2 * FLAT_CENTRE_HALF,
                     map_grid: str = "block_centre",
                     field_px: Optional[Union[int, Tuple[int, int]]] = None,
                     centre_offset: float = 8.0) -> Tuple[np.ndarray, Dict[str, object]]:
    """A flat-field map from per-cell nuclear medians (item 912).

    :param median: per map cell, the median nuclear intensity
        (:func:`nuclear_median_grid`); NaN where empty.
    :param count: per map cell, the nuclei behind the median; the weight.
    :param offset: the camera offset ``b`` of the channel and plate.
    :param fit: ``'local_quadratic_log'`` (default): per cell, a weighted
        least-squares fit of ``log(clip(median - b, 1))`` on
        ``1, x, y, x^2, xy, y^2`` with weights count times a Gaussian of
        ``sigma_px``; ``'local_linear'``: the same with a plane on the
        medians themselves; ``'gaussian'``: the count-weighted Gaussian
        mean of the medians, empty reach filled from the nearest cell.
    :param sigma_px: the Gaussian sigma in field pixels (32 = 2 cells).
    :param block: field pixels per map cell.
    :param ridge: added to each local normal-equation system; None takes
        1e-6 for the quadratic and 1e-9 for the plane.
    :param floor: the smallest map value.
    :param centre_cells: the central square normalised to 1.
    :param map_grid: ``'block_centre'`` evaluates each cell's fit at the
        cell itself; ``'lookup'`` at the field position the zoom lookup
        reads the cell from (:func:`lookup_positions`), with the
        coefficients of the nearest cell, so a map read by zoom is right
        where the fall is steepest. Local fits only.
    :param field_px: field pixels along each axis, for ``'lookup'``;
        ``size * block`` when None.
    :param centre_offset: field-pixel offset of a cell's centre.
    :returns: ``(flat, info)``: the float32 map and ``{"centre",
        "filled_cells", "ridge"}``.
    :raises ValueError: for an unknown fit or grid, or ``'lookup'`` with
        the Gaussian fit.
    """
    from scipy import ndimage

    if fit not in NUCLEAR_FITS:
        raise ValueError(f"the nuclear flat-field fit must be one of {list(NUCLEAR_FITS)}; got {fit!r}")
    if map_grid not in FLAT_MAP_GRIDS:
        raise ValueError(f"the map grid must be one of {list(FLAT_MAP_GRIDS)}; got {map_grid!r}")
    median = np.asarray(median, np.float64)
    rows, cols = median.shape[:2]
    valid = np.isfinite(median)
    weights = np.where(valid, np.asarray(count, np.float64), 0.0)
    values = np.where(valid, median, 0.0)
    sigma = float(sigma_px) / block
    info: Dict[str, object] = {"filled_cells": 0, "ridge": None}
    if fit == "gaussian":
        if map_grid != "block_centre":
            raise ValueError("the Gaussian nuclear fit has no lookup grid; use map_grid 'block_centre'")
        with np.errstate(invalid="ignore", divide="ignore"):
            surface = (ndimage.gaussian_filter(values * weights, sigma, mode="constant")
                       / ndimage.gaussian_filter(weights, sigma, mode="constant"))
        bad = ~np.isfinite(surface)
        if bad.any():
            index = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            surface = surface[tuple(index)]
        info["filled_cells"] = int(bad.sum())
    else:
        ridge = _DEFAULT_RIDGE[fit] if ridge is None else float(ridge)
        info["ridge"] = ridge
        terms = _fit_terms(fit)
        target = np.log(np.clip(values - offset, 1, None)) if fit == "local_quadratic_log" else values
        coefficients = _local_fit(target, weights, terms, sigma, ridge)
        ty, tx, near_y, near_x = _evaluation_grid(rows, cols, map_grid, field_px, block, centre_offset)
        ys, xs = np.meshgrid(ty, tx, indexing="ij")
        coefficients = coefficients[near_y[:, None], near_x[None, :]]
        surface = _evaluate(coefficients, terms, ys, xs)
        if fit == "local_quadratic_log":
            surface = np.exp(surface) + offset
    flat, centre = normalise_flat(surface, offset, floor=floor, centre_cells=centre_cells)
    info["centre"] = centre
    return flat.astype(np.float32), info


def flat_to_field(flat: np.ndarray, shape: Tuple[int, int], *,
                  lookup: str = "zoom_endpoints", block: int = FLAT_BLOCK,
                  centre_offset: float = 8.0) -> np.ndarray:
    """One map read at every field pixel, bilinearly.

    :param flat: the ``(h, w)`` map.
    :param shape: ``(H, W)`` of the field.
    :param lookup: ``'zoom_endpoints'`` is ``scipy.ndimage.zoom`` (map
        pixel ``i`` at field pixel ``i * (H - 1) / (h - 1)``), how every map
        before item 912 was read; ``'block_centre'`` puts map pixel ``i``
        at field pixel ``block * i + centre_offset``, the centre of the
        block it was measured on, and holds the edge value beyond the
        outermost centres.
    :param block: field pixels per map pixel.
    :param centre_offset: field-pixel offset of a block's centre; 8 is the
        convention the maps of item 912 are built with, 7.5 the centre of
        pixels ``16 i .. 16 i + 15`` that Measure's illumination surface
        uses.
    :returns: the ``(H, W)`` plane, in the map's dtype for
        ``'zoom_endpoints'`` and float64 for ``'block_centre'``.
    :raises ValueError: for an unknown lookup.
    """
    from scipy import ndimage

    height, width = int(shape[0]), int(shape[1])
    flat = np.asarray(flat)
    if lookup == "zoom_endpoints":
        zoom = (height / flat.shape[0] if flat.shape[0] == flat.shape[1]
                else (height / flat.shape[0], width / flat.shape[1]))
        return ndimage.zoom(flat, zoom, order=1)[:height, :width]
    if lookup != "block_centre":
        raise ValueError(f"the flat-field lookup must be one of {list(FLAT_LOOKUPS)}; got {lookup!r}")
    flat = flat.astype(np.float64)

    def axis(length: int, cells: int):
        """Lower cell, upper cell and weight of every field pixel on one axis."""
        u = np.clip((np.arange(length) - centre_offset) / block, 0, cells - 1)
        low = np.floor(u).astype(int)
        return low, np.minimum(low + 1, cells - 1), u - low

    y0, y1, fy = axis(height, flat.shape[0])
    x0, x1, fx = axis(width, flat.shape[1])
    rows = flat[y0] * (1 - fy)[:, None] + flat[y1] * fy[:, None]
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx


def flat_lookups(info: Optional[Mapping[str, object]]) -> Dict[str, Dict[str, object]]:
    """How each channel's map in a ``flat_info.json`` record is read.

    :param info: the record :func:`load_flat_maps` returns, or None.
    :returns: ``{channel: {"lookup", "block", "centre_offset"}}`` for the
        channels whose method names a lookup; a map recorded without one
        (every map before item 912) is read by zoom and is left out.
    """
    out: Dict[str, Dict[str, object]] = {}
    for channel, method in dict((info or {}).get("method") or {}).items():
        if isinstance(method, Mapping) and method.get("lookup"):
            out[str(channel).upper()] = {"lookup": str(method["lookup"]),
                                         "block": int(method.get("block", FLAT_BLOCK)),
                                         "centre_offset": float(method.get("centre_offset", 8.0))}
    return out


def holdout_fields(fields: Sequence[Tuple[str, int]], count: int = 24, seed: int = 0
                   ) -> List[Tuple[str, int]]:
    """Fields kept out of a nuclear map's build, the same number per well.

    :param fields: every ``(well, site)`` with nuclei.
    :param count: how many to hold out, split evenly over the wells
        (``count // wells`` each, at least one).
    :param seed: the seed of :func:`numpy.random.default_rng`, drawn once
        per well in sorted well order.
    :returns: the chosen ``(well, site)``, sorted.
    """
    by_well: Dict[str, List[int]] = {}
    for well, site in fields:
        by_well.setdefault(str(well), []).append(int(site))
    if not by_well:
        return []
    rng = np.random.default_rng(int(seed))
    each = max(1, int(count) // len(by_well))
    out = []
    for well in sorted(by_well):
        sites = sorted(set(by_well[well]))
        take = min(each, len(sites))
        out += [(well, int(s)) for s in rng.choice(sites, take, replace=False)]
    return sorted(out)


def _field_keys(frame) -> np.ndarray:
    """``"well:site"`` of every row of a nucleus table."""
    return (frame["well"].astype(str) + ":" + frame["site"].astype(str)).to_numpy()


def _objects_in_reach(count: np.ndarray, sigma: float) -> np.ndarray:
    """The number of objects the local fit of every map cell rests on.

    :param count: objects per map cell.
    :param sigma: the Gaussian sigma of the fit, in map cells.
    :returns: the Gaussian-weighted object count of every cell (weight 1 at
        the cell itself); a quadratic fit has 6 coefficients.
    """
    from scipy import ndimage

    weighted = ndimage.gaussian_filter(np.asarray(count, np.float64), sigma, mode="constant")
    return weighted * 2.0 * np.pi * sigma ** 2


def _least_support(count: np.ndarray, sigma: float) -> float:
    """The smallest value of :func:`_objects_in_reach` over the map.

    :param count: objects per map cell.
    :param sigma: the Gaussian sigma of the fit, in map cells.
    :returns: the minimum over the map.
    """
    return float(_objects_in_reach(count, sigma).min())


def _centre_support(count: np.ndarray, sigma: float, centre_cells: int) -> float:
    """The smallest value of :func:`_objects_in_reach` over the central square.

    :param count: objects per map cell.
    :param sigma: the Gaussian sigma of the fit, in map cells.
    :param centre_cells: the side of the square whose fitted mean the whole
        map is divided by (:func:`normalise_flat`).
    :returns: the minimum over the square.
    """
    rows, cols, half = count.shape[0] // 2, count.shape[1] // 2, int(centre_cells) // 2
    return float(_objects_in_reach(count, sigma)[max(0, rows - half):rows + half,
                                                 max(0, cols - half):cols + half].min())


def support_for_interval(nuclei, *, column: str, offset: float, half_width_pct: float = 5.0,
                         draws: int = 200, seed: int = 0, cy: str = "nucleus_cy",
                         cx: str = "nucleus_cx", **options) -> Dict[str, object]:
    """The effective objects at which a block value is known to a given interval (item 1179).

    The derivation of :data:`FLAT_MIN_OBJECTS`. Whole fields are drawn with
    replacement (single objects when the table has fewer than 20 fields), the
    map is built from each draw as fitted, and the 95 % interval of every
    block value is taken. Its half width falls as ``a / sqrt(support)``;
    ``a`` is the median over the blocks with a support of 30 or more, and the
    count is ``(a / half_width_pct)^2``.

    :param nuclei: the object table of one channel (:func:`build_nuclear_flat`).
    :param column: its uncorrected mean intensity column.
    :param offset: the camera offset.
    :param half_width_pct: half the width of the interval, in percent of the
        block value.
    :param draws: bootstrap draws.
    :param seed: the seed of the draws.
    :param cy: the centroid row column.
    :param cx: the centroid column column.
    :param options: more arguments of :func:`build_nuclear_flat`.
    :returns: ``count`` (the effective objects needed), ``resampled``
        (``"fields"`` or ``"objects"``), ``draws``, ``half_width_pct``,
        ``blocks`` used, and ``curve``: per range of support the number of
        blocks and their median half width in percent.
    :raises ValueError: when no block has a support of 30.
    """
    import pandas as pd

    options = {**options, "floor": 1e-6, "min_objects": 0}
    if options.get("field_px") is None:
        largest = float(np.nanmax(nuclei[[cy, cx]].to_numpy(np.float64)))
        block = int(options.get("block", FLAT_BLOCK))
        options["field_px"] = (int(largest) // block + 1) * block
    fields, of_row = np.unique(_field_keys(nuclei), return_inverse=True)
    resampled = "fields" if len(fields) >= 20 else "objects"
    table = nuclei[["well", "site", cy, cx, column]].reset_index(drop=True)
    order = np.argsort(of_row, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(of_row, minlength=len(fields)))]
    rng = np.random.default_rng(int(seed))
    logs = []
    for _draw in range(int(draws)):
        if resampled == "fields":
            rows = np.concatenate([order[starts[k]:starts[k + 1]]
                                   for k in rng.integers(0, len(fields), len(fields))])
        else:
            rows = rng.integers(0, len(table), len(table))
        flat, info = build_nuclear_flat(table.iloc[rows], column=column, offset=offset, cy=cy, cx=cx,
                                        **options)
        logs.append(np.log(flat.astype(np.float64)))
    size = info["size"]
    _median, count = nuclear_median_grid(table[cy], table[cx], table[column], block=info["block"], size=size)
    support = block_support(count, **{k: info[k] for k in ("fit", "sigma_px", "block", "map_grid",
                                                           "field_px", "centre_offset")})
    ratio = np.exp(np.asarray(logs) - np.median(logs, axis=0))
    low, high = np.percentile(ratio, [2.5, 97.5], axis=0)
    half = 50.0 * (high - low)
    known = support >= 30
    if not known.any():
        raise ValueError("no block of the map rests on 30 objects; give more fields")
    scale = float(np.median((half * np.sqrt(support))[known]))
    edges = [0, 10, 30, 60, 125, 250, 500, 1000, 2000, 4000, np.inf]
    bins = pd.cut(support.ravel(), edges, right=False)
    curve = [{"support_from": float(k.left), "support_to": float(k.right), "blocks": int(len(v)),
              "half_width_pct": float(np.median(v))}
             for k, v in pd.Series(half.ravel()).groupby(bins, observed=True)]
    return {"count": (scale / float(half_width_pct)) ** 2, "half_width_pct": float(half_width_pct),
            "draws": int(draws), "resampled": resampled, "blocks": int(known.sum()), "curve": curve}


def build_nuclear_flat(nuclei, *, column: str, offset: float,
                       holdout: Sequence[Tuple[str, int]] = (),
                       cy: str = "nucleus_cy", cx: str = "nucleus_cx",
                       block: int = FLAT_BLOCK, size: Optional[Union[int, Tuple[int, int]]] = None,
                       fit: str = "local_quadratic_log", sigma_px: float = 32.0,
                       ridge: Optional[float] = None, floor: float = 0.10,
                       centre_cells: int = 2 * FLAT_CENTRE_HALF,
                       map_grid: str = "block_centre",
                       field_px: Optional[Union[int, Tuple[int, int]]] = None,
                       centre_offset: float = 8.0, lookup: str = "block_centre",
                       min_objects: float = FLAT_MIN_OBJECTS
                       ) -> Tuple[np.ndarray, Dict[str, object]]:
    """One plate's nuclear-median flat-field map from its per-nucleus table.

    :param nuclei: one row per nucleus with ``well``, ``site``, ``cy``,
        ``cx`` and ``column``, measured with no flat-field applied.
    :param column: the nuclear mean intensity of the channel.
    :param offset: the plate's camera offset of the channel; required.
    :param holdout: ``(well, site)`` fields left out of the build, for
        :func:`validate_nuclear_flat`.
    :param cy: the centroid row column.
    :param cx: the centroid column column.
    :param block: field pixels per map cell.
    :param size: map cells per axis; ``field_px // block`` when None.
    :param fit: see :func:`fit_nuclear_flat`.
    :param sigma_px: see :func:`fit_nuclear_flat`.
    :param ridge: see :func:`fit_nuclear_flat`.
    :param floor: see :func:`fit_nuclear_flat`.
    :param centre_cells: see :func:`fit_nuclear_flat`.
    :param map_grid: see :func:`fit_nuclear_flat`.
    :param field_px: field pixels per axis; from the largest centroid
        rounded up to whole blocks when None.
    :param centre_offset: see :func:`fit_nuclear_flat`.
    :param lookup: how the map is to be read, recorded with it
        (:func:`flat_to_field`).
    :param min_objects: the effective objects a block must rest on, or it
        takes the value of the nearest well-supported block
        (:func:`replace_thin_blocks`); 0 keeps every block as fitted, as
        before item 1179.
    :returns: ``(flat, info)``: the float32 map and its record (offset,
        floor, held-out fields, training and held-out nuclei, nuclei per
        cell, the fewest objects any local fit rests on (``least_support``)
        and any fit of the central square rests on (``centre_support``),
        the blocks replaced for too little support (``replaced_blocks``),
        centre value, corner mean, percent of cells at the floor,
        fit, sigma, grid, lookup and package versions).
    :raises ValueError: for a missing offset, column or nucleus.
    """
    import pandas as pd
    import scipy

    if offset is None or not np.isfinite(float(offset)):
        raise ValueError("the nuclear-median flat-field needs the plate's camera offset "
                         "(ops_flatfield_dark); it is never taken as 0")
    missing = [c for c in ("well", "site", cy, cx, column) if c not in nuclei.columns]
    if missing:
        raise ValueError(f"the nucleus table lacks {missing}")
    keys = _field_keys(nuclei)
    held = np.isin(keys, [f"{w}:{s}" for w, s in holdout])
    train = nuclei[~held]
    if not len(train):
        raise ValueError("no nucleus is left to build the flat-field map from")
    if field_px is None:
        largest = float(np.nanmax(train[[cy, cx]].to_numpy(np.float64)))
        field_px = (int(largest) // block + 1) * block
    if size:
        size = _grid_shape(size)
    else:
        size = tuple(n // block for n in _grid_shape(field_px))
    if size[0] == size[1] and np.ndim(field_px) == 0:
        size = size[0]
    median, count = nuclear_median_grid(train[cy].to_numpy(), train[cx].to_numpy(),
                                        train[column].to_numpy(), block=block, size=size)
    flat, fitted = fit_nuclear_flat(median, count, float(offset), fit=fit, sigma_px=sigma_px,
                                    block=block, ridge=ridge, floor=floor,
                                    centre_cells=centre_cells, map_grid=map_grid,
                                    field_px=field_px, centre_offset=centre_offset)
    flat, replaced = replace_thin_blocks(flat, count, min_objects, fit=fit, sigma_px=sigma_px, block=block,
                                         map_grid=map_grid, field_px=field_px, centre_offset=centre_offset)
    corner = int(centre_cells)
    corners = float(np.mean([flat[:corner, :corner].mean(), flat[:corner, -corner:].mean(),
                             flat[-corner:, :corner].mean(), flat[-corner:, -corner:].mean()]))
    info: Dict[str, object] = {
        "estimator": "nuclear_median", "column": column, "offset": float(offset),
        "floor": float(floor), "fit": fit, "sigma_px": float(sigma_px), "ridge": fitted["ridge"],
        "block": int(block), "size": size if np.ndim(size) == 0 else list(size),
        "field_px": int(field_px) if np.ndim(field_px) == 0 else [int(n) for n in field_px],
        "map_grid": map_grid,
        "lookup": lookup, "centre_offset": float(centre_offset), "centre_cells": int(centre_cells),
        "held_out_fields": [f"{w}:{s}" for w, s in holdout],
        "n_training_nuclei": int(len(train)), "n_heldout_nuclei": int(held.sum()),
        "nuclei_per_cell": {"min": float(count.min()), "median": float(np.median(count)),
                            "corner_mean": float(count[:corner, :corner].mean())},
        "least_support": _least_support(count, float(sigma_px) / block),
        "centre_support": _centre_support(count, float(sigma_px) / block, corner),
        "replaced_blocks": replaced,
        "centre_value": fitted["centre"], "filled_cells": fitted["filled_cells"],
        "corner_mean": corners, "flat_min": float(flat.min()), "flat_max": float(flat.max()),
        "at_floor_pct": float(100 * (flat <= floor + 1e-6).mean()),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}}
    return flat, info


def write_nuclear_flat(folder: str, plate: str, channel: str, flat: np.ndarray,
                       info: Mapping[str, object], *, base: Optional[str] = None) -> dict:
    """Write a nuclear map as a complete, never-overwritten maps folder.

    :param folder: the new folder; it must not hold maps yet.
    :param plate: the plate name used in file names.
    :param channel: the channel the map corrects.
    :param flat: the map.
    :param info: its record from :func:`build_nuclear_flat`; also written
        next to the map as ``flat_<plate>_<CH>.json`` (and in its array attributes).
    :param base: a maps folder (:func:`write_flat_maps`) whose other
        channels are copied byte for byte, so the new folder replaces it.
    :returns: the folder's ``flat_info.json`` record. Its ``md5_record``
        flag makes every run that uses these maps keep their md5 in
        ``illumination_md5.json`` (:func:`record_flat_md5`).
    :raises FileExistsError: when ``folder`` already holds maps.
    """
    from . import __version__ as spacr_version

    if holds_flat_maps(folder):
        raise FileExistsError(f"{folder} already holds flat-field maps; they are never overwritten, "
                              "so build into a new folder")
    os.makedirs(folder, exist_ok=True)
    channel = str(channel)
    method: Dict[str, dict] = {}
    digests: Dict[str, str] = {}
    copied: Dict[str, str] = {}
    if base:
        _maps, offsets, base_info = load_flat_maps(base, [])
        base_method = {str(k).upper(): v for k, v in (base_info.get("method") or {}).items()}
        for key, name in sorted(flat_map_channels(base).items()):
            if key == channel.upper() or key not in base_method:
                continue
            digests[key] = save_flat_map(folder, plate, key, load_flat_map(base, key),
                                         {"copied_from": os.path.abspath(base)})
            method[key] = dict(base_method[key])
            copied[key] = os.path.abspath(os.path.join(base, name))
    digests[channel.upper()] = save_flat_map(
        folder, plate, channel.upper(), flat,
        {**dict(info), "spacr": spacr_version})
    with open(os.path.join(folder, f"flat_{plate}_{channel}.json"), "w", encoding="utf-8") as handle:
        json.dump({**dict(info), "md5": digests[channel.upper()], "spacr": spacr_version},
                  handle, indent=1)
    method[channel.upper()] = _nuclear_method(info)
    flat_info = {"plate": plate, "method": method, "md5": digests, "immutable": True,
                 "md5_record": True, "copied_from": copied,
                 "held_out_fields": list(info.get("held_out_fields") or [])}
    with open(os.path.join(folder, "flat_info.json"), "w", encoding="utf-8") as handle:
        json.dump(flat_info, handle, indent=1)
    return flat_info


def _nuclear_method(info: Mapping[str, object]) -> dict:
    """The ``flat_info.json`` method entry of a nuclear- (or cell-) median map."""
    estimator = str(info.get("estimator") or "nuclear_median")
    return {"how": f"{estimator.replace('_', ' ')}, {info.get('fit')}, sigma {info.get('sigma_px')} px",
            "offset": float(info["offset"]), "centre": info.get("centre_value"),
            "flat_min": info.get("flat_min"), "flat_max": info.get("flat_max"),
            "lookup": info.get("lookup", "block_centre"), "block": int(info.get("block", FLAT_BLOCK)),
            "centre_offset": float(info.get("centre_offset", 8.0)), "estimator": estimator,
            **({"replaced_blocks": dict(info["replaced_blocks"])} if info.get("replaced_blocks") else {})}


OBJECT_FITS = ("nuclear_median", "cytoplasm_median")
CHANNEL_FITS = ("pixel_median", "polynomial", *OBJECT_FITS)

#: The compartment each object fit takes the channel's mean over, and the object whose
#: centroid places it on the map: the nucleus for ``nuclear_median``, the cytoplasm at the
#: cell centroid for ``cytoplasm_median``.
OBJECT_COMPARTMENTS = {"nuclear_median": ("nucleus", "nucleus"),
                       "cytoplasm_median": ("cytoplasm", "cell")}

#: A map value above this multiple of the centre is flagged in the build report (item 1006);
#: the map itself is never changed.
FLAT_PEAK_WARN = 1.2


def flat_peak(flat: np.ndarray, centre_cells: int = 2 * FLAT_CENTRE_HALF) -> dict:
    """The largest value of a flat-field map, where it is, and its multiple of the centre.

    :param flat: the map.
    :param centre_cells: the edge, in map cells, of the central square the map is normalised
        over (:func:`normalise_flat`).
    :returns: ``{"max", "cell": [row, col], "of_centre", "flagged"}``; ``flagged`` when
        ``of_centre`` exceeds :data:`FLAT_PEAK_WARN`.
    """
    flat = np.asarray(flat, np.float64)
    rows, cols = flat.shape
    half = int(centre_cells) // 2
    centre = float(flat[rows // 2 - half:rows // 2 + half, cols // 2 - half:cols // 2 + half].mean())
    row, col = np.unravel_index(int(np.argmax(flat)), flat.shape)
    ratio = float(flat[row, col]) / centre
    return {"max": float(flat[row, col]), "cell": [int(row), int(col)],
            "of_centre": ratio, "flagged": bool(ratio > FLAT_PEAK_WARN)}


def mark_pending(maps: Dict[str, np.ndarray], method: Dict[str, dict], channel: str,
                 how: str) -> str:
    """Hold a channel's map back as pending, keeping its measured offset (item 1006).

    With ``ops_flatfield_channel_fit`` giving a channel an object fit (``'nuclear_median'``
    or ``'cytoplasm_median'``, every channel's default), the ``ph_flatfield`` phase builds
    every map as before but does not write that channel's: it is built after segmentation by the ``ph_flatfield_objects`` phase
    (:func:`complete_pending_flat`). The channel's method entry keeps the offset ``ph_flatfield``
    measured, which that phase uses when ``ops_flatfield_dark`` does not give one.

    :param maps: from :func:`build_flat_maps`; the channel's map is removed.
    :param method: its method record; the channel's entry gains ``pending``.
    :param channel: the channel.
    :param how: the object fit, one of :data:`OBJECT_FITS`.
    :returns: the channel in upper case, for ``flat_info.json``'s ``pending``.
    """
    if how not in OBJECT_FITS:
        raise ValueError(f"the object fit must be one of {list(OBJECT_FITS)}; got {how!r}")
    key = next((k for k in maps if str(k).upper() == str(channel).upper()), None)
    if key is not None:
        maps.pop(key)
        method[key] = {"offset": float(method[key]["offset"]), "pending": how}
    return str(channel).upper()


def field_object_means(image: np.ndarray, nuclei: np.ndarray, cells: np.ndarray, *,
                       well: str, site: int, channel: str, compartment: str = "nucleus"):
    """One field's objects as rows of an object-median map's table (item 1006).

    The centroids and edge flags are those of :func:`mask_pass`, the mean is the raw
    (uncorrected) mean of the channel over the compartment (:func:`field_nucleus_means`): for
    the nucleus, the columns :func:`nucleus_table` assembles from a measured run; for the
    cytoplasm (the cell without its nucleus), the mean over it with the cell's centroid and
    edge flag, as :data:`OBJECT_COMPARTMENTS` places ``cytoplasm_median``.

    :param image: the field's raw plane of the channel.
    :param nuclei: its nucleus labels.
    :param cells: its cell labels (nucleus ``k`` in cell ``k``).
    :param well: the well.
    :param site: the site.
    :param channel: the channel, for the column name.
    :param compartment: ``'nucleus'`` or ``'cytoplasm'``, the compartment the mean is taken
        over.
    :returns: one row per object with ``well``, ``site``, ``label``, the centroid
        (``nucleus_cy``/``nucleus_cx``, or ``cell_cy``/``cell_cx`` for the cytoplasm), the edge
        flag and ``<compartment>_<channel>_mean_intensity``.
    """
    if compartment not in ("nucleus", "cytoplasm"):
        raise ValueError(f"the compartment must be 'nucleus' or 'cytoplasm'; got {compartment!r}")
    geometry = mask_pass(nuclei, cells, None)
    if compartment == "nucleus":
        keep = ["label", "nucleus_cy", "nucleus_cx", "nucleus_touches_field_edge"]
        labels = nuclei
    else:
        keep = ["label", "cell_cy", "cell_cx", "touches_field_edge"]
        from .measure import _derive_cytoplasm

        labels = _derive_cytoplasm(np.asarray(cells), [nuclei])
    means = field_nucleus_means(image, labels, {}, 0.0)
    column = f"{compartment}_{str(channel).lower()}_mean_intensity"
    table = geometry[[c for c in keep if c in geometry.columns]].merge(
        means.rename(columns={"raw_mean": column}), on="label", how="inner")
    table.insert(0, "site", int(site))
    table.insert(0, "well", str(well))
    return table


def complete_pending_flat(folder: str, plate: str, channel: str, flat: np.ndarray,
                          info: Mapping[str, object]) -> dict:
    """Write one pending channel's object-median map into its maps folder (item 1006).

    :func:`complete_pending_flats` for a single channel.

    :param folder: the maps folder :func:`write_flat_maps` wrote with the channel pending.
    :param plate: the plate name used in the file names.
    :param channel: the pending channel.
    :param flat: the map from :func:`build_nuclear_flat`.
    :param info: its record.
    :returns: the updated ``flat_info.json`` record.
    :raises ValueError: when the channel is not pending in the folder.
    :raises FileExistsError: when the folder holds the channel's map as a ``.npy`` file.
    """
    return complete_pending_flats(folder, plate, {channel: (flat, info)})


def complete_pending_flats(folder: str, plate: str,
                           maps: Mapping[str, Tuple[np.ndarray, Mapping[str, object]]]) -> dict:
    """Write pending channels' object-median maps into their maps folder, all or none (items 1006, 1216).

    The maps and their sidecar records go next to the folder's other maps, written once and
    never overwritten, as :func:`write_nuclear_flat` writes them; ``flat_info.json`` gains
    the channels' method entries and md5, loses them from ``pending``, and carries
    ``md5_record`` so every run that uses the maps keeps their md5
    (:func:`record_flat_md5`). ``flat_info.json`` is replaced once, after every map is
    written: a build that is stopped before leaves every one of these channels pending, no run
    uses them, and the next build writes them again.

    Until then ``n_fields``, ``n_wells_used``, ``wells_available`` and ``fields_by_well`` name the
    fields ``ph_flatfield`` measured the camera offset on. ``offset_measured_on`` keeps those, and
    once every map comes from objects the four keys describe the maps (item 1284). A
    ``flat_info.json`` without ``offset_measured_on`` is older: its four keys are those of the
    offset, and ``built_from`` those of the maps.

    :param folder: the maps folder :func:`write_flat_maps` wrote with the channels pending.
    :param plate: the plate name used in the file names.
    :param maps: ``{channel: (map, record)}`` from :func:`build_nuclear_flat`; ``estimator``
        in a record names the fit (``'nuclear_median'`` or ``'cytoplasm_median'``). A
        ``built_from`` entry (item 1216: the recipe, commit, wells, masks and object table of a
        run that builds its own maps) is also kept in ``flat_info.json``, one ``tables`` entry
        per channel.
    :returns: the updated ``flat_info.json`` record.
    :raises ValueError: when a channel is not pending in the folder.
    :raises FileExistsError: when the folder holds a channel's map as a ``.npy`` file.
    """
    from . import __version__ as spacr_version

    with open(os.path.join(folder, "flat_info.json"), encoding="utf-8") as handle:
        flat_info = json.load(handle)
    pending = [str(c).upper() for c in flat_info.get("pending") or []]
    older = {n[:-4].rsplit("_", 1)[-1].upper() for n in _flat_npy_names(folder)}
    for channel in maps:
        if str(channel).upper() not in pending:
            raise ValueError(f"the {channel} map of {folder} is not pending")
        if str(channel).upper() in older:
            raise FileExistsError(
                f"the {channel} map of {folder} exists; flat-field maps are never overwritten")
    method = dict(flat_info.get("method") or {})
    digests = dict(flat_info.get("md5") or {})
    for channel, (flat, info) in maps.items():
        key = str(channel).upper()
        digest = save_flat_map(folder, plate, channel, flat,
                               {**dict(info), "spacr": spacr_version}, leftover=True)
        with open(os.path.join(folder, f"flat_{plate}_{channel}.json"), "w",
                  encoding="utf-8") as handle:
            json.dump({**dict(info), "md5": digest, "spacr": spacr_version}, handle, indent=1)
        for name in [k for k in method if str(k).upper() == key]:
            method.pop(name)
        method[str(channel)] = _nuclear_method(info)
        digests[str(channel)] = digest
        pending.remove(key)
        flat_info["held_out_fields"] = (list(info.get("held_out_fields") or [])
                                        or flat_info.get("held_out_fields") or [])
        source = dict(info.get("built_from") or {})
        if source:
            tables = dict((flat_info.get("built_from") or {}).get("tables") or {})
            tables[key] = source.pop("table")
            flat_info["built_from"] = {**source, "tables": tables}
    flat_info.update(method=method, md5=digests, pending=pending, md5_record=True)
    source = flat_info.get("built_from") or {}
    if (source.get("fields_by_well") and flat_info.get("offset_measured_on") and not pending
            and {str(c).upper() for c in digests} == set(source["tables"])):
        flat_info.update(n_fields=source["fields"], n_wells_used=len(source["fields_by_well"]),
                         fields_by_well=source["fields_by_well"], wells_available=source["wells"])
    _write_flat_info(folder, flat_info)
    return flat_info


def record_flat_md5(run_folder: str, info: Mapping[str, object]) -> Optional[dict]:
    """Keep the md5 of the maps a run used, and refuse a changed map.

    :param run_folder: the run's ``dst_root``.
    :param info: the record :func:`load_flat_maps` returns.
    :returns: the record written or found, or None for maps written before
        item 912 (no ``md5_record`` flag), which are left as they were.
    :raises ValueError: when ``illumination_md5.json`` already names a
        different md5 for a channel; the message gives both.
    """
    if not (info or {}).get("md5_record"):
        return None
    path = _run_file(run_folder, "illumination_md5.json")
    now = {str(k).upper(): str(v) for k, v in dict(info.get("md5") or {}).items()}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            earlier = json.load(handle)
        for channel, digest in now.items():
            before = earlier.get("md5", {}).get(channel)
            if before is not None and before != digest:
                raise ValueError(
                    f"the {channel} flat-field map changed since this run first used it "
                    f"(recorded md5 {before}, now {digest}); rerun into a new dst_root or "
                    "restore the recorded map")
        merged = {**earlier.get("md5", {}), **now}
        if merged == earlier.get("md5"):
            return earlier
        earlier["md5"] = merged
        record = earlier
    else:
        os.makedirs(run_folder, exist_ok=True)
        record = {"md5": now, "folder": info.get("folder")}
    from .checkpoint import _atomic_json

    _atomic_json(path, record, indent=1, sort_keys=False, ensure_ascii=True, normalize=False, newline=False)
    return record


def field_nucleus_means(image: np.ndarray, nuclei: np.ndarray,
                        maps: Mapping[str, np.ndarray], offset: float, *,
                        lookups: Optional[Mapping[str, Mapping[str, object]]] = None):
    """Per nucleus of one field: raw mean, mean gain and exact corrected mean.

    :param image: the field's raw intensities of the channel.
    :param nuclei: its nucleus labels.
    :param maps: ``{name: (h, w) flat}`` to compare.
    :param offset: the camera offset ``b``.
    :param lookups: ``{name: {"lookup", "block", "centre_offset"}}``;
        zoom when a name is missing.
    :returns: a frame with ``label``, ``raw_mean`` and per map ``g_<name>``
        (the mean of ``1 / F`` over the nucleus, the analytic gain) and
        ``exact_<name>`` (the mean of ``(I - b) / F + b``, the exact
        correction), F the map read at the field's pixels.
    """
    import pandas as pd

    image = np.asarray(image, np.float64)
    labels_flat = np.asarray(nuclei).astype(np.int64).ravel()
    n = int(labels_flat.max(initial=0)) + 1
    count = np.bincount(labels_flat, minlength=n).astype(np.float64)
    labels = np.nonzero(count)[0]
    labels = labels[labels > 0]
    record = {"label": labels, "raw_mean": (np.bincount(labels_flat, image.ravel(), n) / count)[labels]}
    for name, flat in maps.items():
        how = dict((lookups or {}).get(name) or {})
        plane = flat_to_field(np.asarray(flat, np.float64), image.shape,
                              lookup=str(how.get("lookup", "zoom_endpoints")),
                              block=int(how.get("block", FLAT_BLOCK)),
                              centre_offset=float(how.get("centre_offset", 8.0))).astype(np.float64)
        record[f"g_{name}"] = (np.bincount(labels_flat, (1.0 / plane).ravel(), n) / count)[labels]
        record[f"exact_{name}"] = (np.bincount(labels_flat, ((image - offset) / plane + offset).ravel(), n)
                                   / count)[labels]
    return pd.DataFrame(record)


def radial_table(frame, versions: Sequence[str], *, centre: Tuple[float, float],
                 edges: Sequence[float] = RADIAL_EDGES, bootstrap: int = 2000,
                 seed: int = 20261109, min_bin_cells: int = 100):
    """Median corrected value per radius ring over the centre ring, with CIs.

    :param frame: one row per held-out nucleus with ``field``, ``cy``,
        ``cx`` and one column per version (as measured, analytic and
        exact per map).
    :param versions: the version columns.
    :param centre: the field centre ``(row, col)`` in pixels.
    :param edges: the ring edges in pixels.
    :param bootstrap: field bootstraps for the 95 % intervals.
    :param seed: the bootstrap seed of :func:`numpy.random.default_rng`.
    :param min_bin_cells: rings with fewer nuclei are not scored in the
        summary.
    :returns: ``(table, summary)``: one row per ring and version
        (``radius_bin``, ``n_cells``, ``n_fields``, ``version``,
        ``median_over_centre``, ``ci_lo``, ``ci_hi``, rounded to 4
        decimals) and per version the largest ring deviation from 1 over
        rings with ``min_bin_cells`` nuclei and the median beyond 1,800 px
        over the median within 500 px.
    """
    import pandas as pd

    X = frame[list(versions)].copy()
    X["field"] = frame["field"].to_numpy()
    X["radius"] = np.hypot(frame["cy"].to_numpy(np.float64) - centre[0],
                           frame["cx"].to_numpy(np.float64) - centre[1])
    X["bin"] = pd.cut(X.radius, list(edges))
    versions = list(versions)

    def ratios(part):
        """Median per ring over the first ring's median."""
        medians = part.groupby("bin", observed=False)[versions].median()
        return medians / medians.iloc[0]

    point = ratios(X)
    rng = np.random.default_rng(int(seed))
    by_field = {f: x for f, x in X.groupby("field")}
    names = list(by_field)
    draws = np.array([ratios(pd.concat([by_field[f] for f in rng.choice(names, len(names))])).to_numpy()
                      for _ in range(int(bootstrap))]) if bootstrap else None
    rows = []
    for i, ring in enumerate(point.index):
        sub = X[X.bin == ring]
        for j, version in enumerate(versions):
            if draws is not None:
                lo, hi = np.nanpercentile(draws[:, i, j], [2.5, 97.5])
            else:
                lo = hi = np.nan
            rows.append({"radius_bin": f"{int(ring.left)}-{int(ring.right)}", "n_cells": len(sub),
                         "n_fields": sub.field.nunique(), "version": version,
                         "median_over_centre": round(float(point.iloc[i, j]), 4),
                         "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4)})
    table = pd.DataFrame(rows)
    summary = {}
    for version in versions:
        scored = table[(table.version == version) & (table.n_cells >= min_bin_cells)]
        summary[version] = {
            "max_abs_dev_bins_ge100_cells": round(float((scored.median_over_centre - 1).abs().max()), 4),
            "beyond_1800_whole": round(float(X[X.radius > 1800][version].median()
                                             / X[X.radius <= 500][version].median()), 4)}
    return table, summary


def validate_nuclear_flat(nuclei, fields: Mapping[Tuple[str, int], Tuple[np.ndarray, np.ndarray]],
                          maps: Mapping[str, np.ndarray], *, column: str, offset: float,
                          lookups: Optional[Mapping[str, Mapping[str, object]]] = None,
                          gain_column: Optional[str] = None, cy: str = "nucleus_cy",
                          cx: str = "nucleus_cx", edges: Sequence[float] = RADIAL_EDGES,
                          bootstrap: int = 2000, seed: int = 20261109, min_bin_cells: int = 100,
                          centre: Optional[Tuple[float, float]] = None):
    """Held-out check of flat-field maps by exact re-measurement.

    :param nuclei: the per-nucleus table (``well``, ``site``, ``label``,
        ``cy``, ``cx``, ``column``).
    :param fields: ``{(well, site): (raw image, nucleus labels)}`` of the
        held-out fields; they must not have been used to build the maps.
    :param maps: ``{name: flat}``, the new map and any earlier ones.
    :param column: the run's nuclear mean of the channel, no flat applied.
    :param offset: the camera offset ``b``.
    :param lookups: see :func:`field_nucleus_means`.
    :param gain_column: the run's stored gain of the first map, checked
        against the recomputed one.
    :param cy: the centroid row column.
    :param cx: the centroid column column.
    :param edges: see :func:`radial_table`.
    :param bootstrap: see :func:`radial_table`.
    :param seed: see :func:`radial_table`.
    :param min_bin_cells: see :func:`radial_table`.
    :param centre: the field centre; the image centre when None.
    :returns: ``(cells, table, summary)``: per held-out nucleus the run
        value, analytic ``(v - b) g + b`` and exact values per map; the
        radial table; and the summary with sanity rows (raw mean vs run
        value correlation and median relative difference, and the largest
        difference between recomputed and stored gains).
    :raises ValueError: when a field has no nucleus in the table.
    """
    import pandas as pd

    parts, shape = [], None
    for (well, site), (image, labels) in sorted(fields.items()):
        part = field_nucleus_means(image, labels, maps, offset, lookups=lookups)
        part.insert(0, "site", int(site))
        part.insert(0, "well", str(well))
        parts.append(part)
        shape = np.shape(image)
    measured = pd.concat(parts, ignore_index=True)
    table = nuclei.copy()
    table["well"] = table["well"].astype(str)
    table["site"] = table["site"].astype(int)
    merged = table.merge(measured, on=["well", "site", "label"])
    if not len(merged):
        raise ValueError("no held-out nucleus is in the nucleus table")
    value = merged[column].to_numpy(np.float64)
    columns = {"as measured": value}
    for name in maps:
        columns[f"analytic_{name}"] = (value - offset) * merged[f"g_{name}"].to_numpy() + offset
        columns[f"exact_{name}"] = merged[f"exact_{name}"].to_numpy()
    cells = pd.DataFrame(columns)
    cells["field"] = (merged.well + "_" + merged.site.astype(str)).to_numpy()
    cells["cy"] = merged[cy].to_numpy()
    cells["cx"] = merged[cx].to_numpy()
    if centre is None:
        centre = (shape[0] / 2, shape[1] / 2)
    radial, summary = radial_table(cells, list(columns), centre=centre, edges=edges,
                                   bootstrap=bootstrap, seed=seed, min_bin_cells=min_bin_cells)
    sanity = {"cells": int(len(merged)), "fields": int(merged.groupby(["well", "site"]).ngroups),
              "r_raw_vs_run": float(np.corrcoef(merged.raw_mean, value)[0, 1]),
              "median_abs_rel_raw_vs_run": float(np.median(np.abs(merged.raw_mean / value - 1)))}
    if gain_column and gain_column in merged:
        first = next(iter(maps))
        sanity["max_abs_diff_gain_vs_run"] = float(np.abs(merged[f"g_{first}"] - merged[gain_column]).max())
    summary = {"sanity": sanity,
               "matching": ("every version is scored on the same held-out nuclei of the same fields, none "
                            "used to build any map, with the same rings, centre ring and bootstrap draws"),
               **summary}
    return cells, radial, summary


#: The standalone phases of item 912: build a nuclear-median map per plate,
#: then check it on the held-out fields.
FLAT_PHASES = ("flat_nuclear", "flat_validate")


def _per_plate(value, plate: str):
    """``value[plate]`` for a ``{plate: value}`` mapping, else ``value``."""
    if isinstance(value, Mapping):
        return value.get(plate, value.get(str(plate)))
    return value


def _plate_offset(settings: Mapping[str, object], plate: str, channel: str) -> Tuple[float, str]:
    """The plate's camera offset of ``channel`` and where it came from.

    ``ops_flatfield_dark`` (a number, or ``{plate: number}``) wins; else
    the offset recorded for the channel in the ``ops_flatfield_maps``
    folder's ``flat_info.json``, measured when that plate's maps were built.
    """
    value = _per_plate(settings.get("ops_flatfield_dark"), plate)
    if value is not None:
        return float(value), "ops_flatfield_dark"
    base = settings.get("ops_flatfield_maps")
    if base and os.path.isfile(os.path.join(str(base), "flat_info.json")):
        with open(os.path.join(str(base), "flat_info.json"), encoding="utf-8") as handle:
            method = {str(k).upper(): v for k, v in (json.load(handle).get("method") or {}).items()}
        if channel.upper() in method and method[channel.upper()].get("offset") is not None:
            return float(method[channel.upper()]["offset"]), os.path.join(str(base), "flat_info.json")
    raise ValueError(f"plate {plate}: the nuclear-median flat-field needs the {channel} camera offset; "
                     "set ops_flatfield_dark or point ops_flatfield_maps at the plate's maps")


def _nuclear_column(channel: str) -> str:
    """The cell-table column of a channel's nuclear mean intensity."""
    return f"nucleus_{str(channel).lower()}_mean_intensity"


def nucleus_table(settings: Mapping[str, object], plate: str, channel: str):
    """One plate's per-nucleus table for the nuclear-median map.

    :param settings: read for ``ops_flatfield_nuclei`` (a table, a folder of
        per-well tables, or ``{plate: either}``) and ``dst_root``.
    :param plate: the plate.
    :param channel: the nuclear channel.
    :returns: one row per nucleus with ``well``, ``site``, ``label``,
        ``nucleus_cy``, ``nucleus_cx`` and the channel's nuclear mean.
        With no ``ops_flatfield_nuclei``, the run's own tables are joined
        on ``site`` and ``label``: the mask pass (``ops_maskpass_<well>``,
        centroids and stored gains) and the measured cells
        (``ops_phenotype_cells_<well>``, measured with no flat applied).
    :raises ValueError: when no table is found or a column is missing.
    """
    import glob

    import pandas as pd

    from .tabular import read_table, table_columns

    column = _nuclear_column(channel)
    source = _per_plate(settings.get("ops_flatfield_nuclei"), plate)
    frames = []
    if source:
        paths = (sorted(glob.glob(os.path.join(str(source), "*.parquet"))) if os.path.isdir(str(source))
                 else [str(source)])
        for path in paths:
            frames.append(read_table(path, canonicalise=False, report=None))
    else:
        root = str(settings.get("dst_root") or "")
        for path in sorted(glob.glob(_run_file(root, "ops_maskpass_*.parquet"))):
            well = os.path.basename(path)[len("ops_maskpass_"):-len(".parquet")]
            cells_path = _run_file(root, f"ops_phenotype_cells_{well}.parquet")
            if not os.path.isfile(cells_path):
                continue
            wanted = [c for c in ("site", "label", "nucleus_cy", "nucleus_cx", f"nucleus_{channel}_g")
                      if c in table_columns(path, canonicalise=False)]
            masks = read_table(path, canonicalise=False, report=None, columns=wanted)
            cells = read_table(cells_path, canonicalise=False, report=None, columns=["site", "label", column])
            joined = masks.merge(cells, on=["site", "label"])
            joined.insert(0, "well", well)
            frames.append(joined)
    if not frames:
        raise ValueError(f"plate {plate}: no per-nucleus table found; set ops_flatfield_nuclei or run "
                         "ph_measure and ph_masks into dst_root first")
    table = pd.concat(frames, ignore_index=True)
    missing = [c for c in ("well", "site", "label", "nucleus_cy", "nucleus_cx", column)
               if c not in table.columns]
    if missing:
        raise ValueError(f"plate {plate}: the per-nucleus table lacks {missing}")
    table["well"] = table["well"].astype(str)
    return table


def _holdout(settings: Mapping[str, object], plate: str, table) -> List[Tuple[str, int]]:
    """The held-out fields: listed, or drawn per well (:func:`holdout_fields`)."""
    listed = _per_plate(settings.get("ops_flatfield_holdout_fields"), plate)
    if listed:
        if isinstance(listed, str):
            listed = [p for p in listed.replace(";", ",").split(",") if p.strip()]
        return [(str(x).split(":")[0].strip(), int(str(x).split(":")[1])) for x in listed]
    fields = sorted({(str(w), int(s)) for w, s in zip(table["well"], table["site"])})
    return holdout_fields(fields, int(settings.get("ops_flatfield_holdout_n") or 24),
                          int(settings.get("ops_flatfield_seed") or 0))


def _min_objects(value) -> float:
    """A ``min_objects`` setting as a number: :data:`FLAT_MIN_OBJECTS` when empty, never negative."""
    if value is None or str(value).strip() == "":
        return float(FLAT_MIN_OBJECTS)
    if float(value) < 0:
        raise ValueError(f"the objects a flat-field block needs cannot be negative; got {value!r}")
    return float(value)


def _nuclear_options(settings: Mapping[str, object]) -> Dict[str, object]:
    """The keyword arguments of :func:`build_nuclear_flat` the settings give."""
    ridge = settings.get("ops_flatfield_ridge")
    field_px = settings.get("ops_flatfield_field_px")
    options = {"block": int(settings.get("ops_flatfield_block_px") or FLAT_BLOCK),
               "fit": str(settings.get("ops_flatfield_fit") or NUCLEAR_FITS[0]),
               "sigma_px": float(settings.get("ops_flatfield_sigma_px") or 32.0),
               "ridge": None if ridge is None else float(ridge),
               "floor": float(settings.get("ops_flatfield_floor") or 0.10),
               "centre_cells": int(settings.get("ops_flatfield_centre_cells") or 18),
               "map_grid": str(settings.get("ops_flatfield_map_grid") or FLAT_MAP_GRIDS[0]),
               "field_px": None if field_px is None else int(field_px),
               "centre_offset": float(settings.get("ops_flatfield_centre_offset", 8.0)),
               "min_objects": _min_objects(settings.get("ops_flatfield_min_objects")),
               "lookup": str(settings.get("ops_flatfield_lookup") or FLAT_LOOKUPS[0])}
    if options["lookup"] not in FLAT_LOOKUPS:
        raise ValueError(f"ops_flatfield_lookup must be one of {list(FLAT_LOOKUPS)}; got {options['lookup']!r}")
    return options


def _nuclear_folder(settings: Mapping[str, object], plate: str) -> str:
    """Where a plate's nuclear maps go: ``ops_flatfield_nuclear_maps``/<plate>."""
    root = settings.get("ops_flatfield_nuclear_maps") or os.path.join(
        str(settings.get("dst_root") or ""), "flatfield_nuclear")
    return os.path.join(str(root), str(plate))


def _field_image(folder: str, well: str, site: int) -> np.ndarray:
    """A held-out field's raw image of the channel, ``*<well>_<site>.npy``."""
    import glob

    found = sorted(glob.glob(os.path.join(folder, f"*{well}_{site}.npy")))
    exact = [p for p in found if os.path.basename(p)[:-4].split("_")[-2:] == [str(well), str(site)]]
    if not exact:
        raise FileNotFoundError(f"no image of held-out field {well}:{site} in {folder}")
    return np.load(exact[0]).astype(np.float64)


def run_flat_phases(settings: Mapping[str, object], phases: Sequence[str] = FLAT_PHASES,
                    report=None) -> Dict[str, object]:
    """Build and check per-plate nuclear-median flat-field maps (item 912).

    ``flat_nuclear`` builds each plate's map from its per-nucleus table
    (:func:`nucleus_table`, :func:`build_nuclear_flat`), leaving the
    held-out fields out, and writes it with its sidecar record into a new
    folder (:func:`write_nuclear_flat`) that also carries the plate's other
    channel maps from ``ops_flatfield_maps``; point ``ops_flatfield_maps``
    at that folder to use it. ``flat_validate`` re-measures the held-out
    nuclei exactly and analytically with the new map and the earlier one
    (:func:`validate_nuclear_flat`) and writes the radial table.

    :param settings: the OPS settings. Read here: ``plate`` (one plate or a
        comma-separated list), ``dst_root``, ``ops_flatfield_nuclear_channel``
        (required), ``ops_flatfield_nuclei``, ``ops_flatfield_dark``,
        ``ops_flatfield_maps``, ``ops_flatfield_nuclear_maps``, the fit
        settings ``ops_flatfield_block_px``, ``ops_flatfield_fit``,
        ``ops_flatfield_sigma_px``, ``ops_flatfield_ridge``,
        ``ops_flatfield_floor``, ``ops_flatfield_centre_cells``,
        ``ops_flatfield_map_grid``, ``ops_flatfield_field_px``,
        ``ops_flatfield_centre_offset``, ``ops_flatfield_lookup``,
        ``ops_flatfield_min_objects``, the hold-out
        ``ops_flatfield_holdout_fields``, ``ops_flatfield_holdout_n``,
        ``ops_flatfield_seed``, and for the check
        ``ops_flatfield_holdout_images`` (a folder, or ``{plate: folder}``,
        of ``*<well>_<site>.npy`` raw images of the channel),
        ``ops_flatfield_holdout_masks`` (the run folder holding
        ``<well>/phenotype_masks/site-<n>.npz`` or committed OME-Zarr
        phenotype fields; ``dst_root`` when empty),
        ``ops_flatfield_compare_maps`` (``{name: .npy}`` read by zoom),
        ``ops_flatfield_radial_edges``, ``ops_flatfield_bootstrap``,
        ``ops_flatfield_bootstrap_seed`` and ``ops_flatfield_min_bin_cells``.
    :param phases: ``"flat_nuclear"``, ``"flat_validate"`` or both.
    :param report: called with progress lines.
    :returns: ``{"plates": {plate: {"folder", "md5", ...}}}``.
    :raises ValueError: for a missing channel, offset or table.
    """
    from .ops_settings import ops_defaults
    from .tabular import write_table

    settings = ops_defaults(dict(settings))
    say = report or (lambda text: None)
    channel = settings.get("ops_flatfield_nuclear_channel")
    if not channel:
        raise ValueError("the nuclear-median flat-field needs ops_flatfield_nuclear_channel, the DNA channel")
    channel = str(channel)
    column = _nuclear_column(channel)
    plates = [p.strip() for p in str(settings.get("plate") or "").split(",") if p.strip()] or [""]
    options = _nuclear_options(settings)
    out: Dict[str, object] = {}
    for plate in plates:
        folder = _nuclear_folder(settings, plate or "plate")
        offset, offset_source = _plate_offset(settings, plate, channel)
        table = nucleus_table(settings, plate, channel)
        record: Dict[str, object] = {"folder": folder}
        if "flat_nuclear" in phases:
            held = _holdout(settings, plate, table)
            flat, info = build_nuclear_flat(table, column=column, offset=offset, holdout=held, **options)
            info["offset_source"] = offset_source
            base = settings.get("ops_flatfield_maps")
            base = str(base) if base and os.path.isfile(os.path.join(str(base), "flat_info.json")) else None
            written = write_nuclear_flat(folder, plate or "plate", channel, flat, info, base=base)
            record.update(md5=written["md5"][channel.upper()], corner_mean=info["corner_mean"],
                          training_nuclei=info["n_training_nuclei"], held_out=len(held),
                          replaced_blocks=replaced_summary(info))
            say(f"flat_nuclear {plate}: {info['n_training_nuclei']} nuclei, corner {info['corner_mean']:.3f}, "
                f"replaced {info['replaced_blocks']['share_pct']:.2f} % of the field, md5 {record['md5']}")
            for key in ("reason", "note"):
                if info["replaced_blocks"].get(key):
                    say(f"flat_nuclear {plate}: {info['replaced_blocks'][key]}")
        if "flat_validate" in phases:
            maps, _offsets, info = load_flat_maps(folder, [channel])
            sidecar = os.path.join(folder, f"flat_{plate or 'plate'}_{channel}.json")
            with open(sidecar, encoding="utf-8") as handle:
                built = json.load(handle)
            held = [(x.split(":")[0], int(x.split(":")[1])) for x in built["held_out_fields"]]
            compare = {"nuclear": maps[channel]}
            lookups = {"nuclear": flat_lookups(info).get(channel.upper(), {})}
            base = settings.get("ops_flatfield_maps")
            if base and os.path.isfile(os.path.join(str(base), "flat_info.json")) \
                    and os.path.abspath(str(base)) != os.path.abspath(folder):
                earlier, _o, earlier_info = load_flat_maps(str(base), [channel])
                compare["earlier"] = earlier[channel]
                lookups["earlier"] = flat_lookups(earlier_info).get(channel.upper(), {})
            for name, path in dict(settings.get("ops_flatfield_compare_maps") or {}).items():
                compare[str(name)] = np.load(str(path))
            images = _per_plate(settings.get("ops_flatfield_holdout_images"), plate)
            if not images:
                raise ValueError("flat_validate needs ops_flatfield_holdout_images, the raw images of the "
                                 "held-out fields")
            masks_root = str(_per_plate(settings.get("ops_flatfield_holdout_masks"), plate)
                             or settings.get("dst_root") or "")
            from .ops_field_store import mask_paths as _ph_mask_paths, read_ph_masks

            fields = {}
            mask_paths = {}
            for well, site in held:
                if well not in mask_paths:
                    mask_paths[well] = _ph_mask_paths(masks_root, plate, well, settings)
                path = mask_paths[well].get(site, os.path.join(
                    masks_root, well, "phenotype_masks", f"site-{site}.npz"))
                labels = read_ph_masks(path, names=("nuclei",))["nuclei"]
                fields[(well, site)] = (_field_image(str(images), well, site), labels)
            gain = f"nucleus_{channel}_g" if "earlier" in compare else None
            ordered = ({"earlier": compare.pop("earlier"), **compare} if "earlier" in compare else compare)
            cells, radial, summary = validate_nuclear_flat(
                table, fields, ordered, column=column, offset=offset, lookups=lookups, gain_column=gain,
                edges=[float(e) for e in settings.get("ops_flatfield_radial_edges") or RADIAL_EDGES],
                bootstrap=int(settings.get("ops_flatfield_bootstrap", 2000)),
                seed=int(settings.get("ops_flatfield_bootstrap_seed", 20261109)),
                min_bin_cells=int(settings.get("ops_flatfield_min_bin_cells", 100)))
            target = os.path.join(folder, "validation")
            os.makedirs(target, exist_ok=True)
            write_table(cells, os.path.join(target, "heldout_nuclei.parquet"), canonicalise=False)
            write_table(radial, os.path.join(target, "radial.csv"), canonicalise=False)
            with open(os.path.join(target, "radial_summary.json"), "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=1)
            record["validation"] = summary
            say(f"flat_validate {plate}: largest ring deviation "
                f"{summary['exact_nuclear']['max_abs_dev_bins_ge100_cells']}")
        out[plate] = record
    return {"plates": out}
