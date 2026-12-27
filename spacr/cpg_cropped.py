"""Read the Cell Painting Gallery's cropped-site layout as OPS input (item 919, alpha).

PERISCOPE (Ramezani et al. 2025, cpg0021) publishes the pixels its
CellProfiler analysis read as one TIFF per channel and site::

    images_corrected_cropped/<plate>_Well<N>/<Channel>/<Channel>_Site_<S>.tiff

Painting channels are named after the stain (``CorrDNA``, ``CorrER``,
``CorrMito``, ``CorrPhalloidin``, ``CorrWGA``); sequencing channels are
``Cycle<CC>_<base>`` for each cycle and base, plus ``Cycle01_DAPI``. The
painting and sequencing crops of a site share one pixel grid and are already
illumination-corrected, and the sequencing cycles are aligned to each other,
so this reader stacks them as they are: no stitching, no cycle registration,
no rescaling. The painting crops are NOT in the sequencing frame: PERISCOPE's
04Align moves them onto Cycle01_DAPI at analysis time (3-77 px on CP186A
Well1). :func:`painting_to_sbs_shift` gives that shift per site, and the
prefix decode applies it to painting-frame labels
(``ops_prefix_masks_frame 'painting'``).

The channel and base order is never taken from the folder listing. It is
pinned in the settings (``cpg_phenotype_channels``, ``cpg_sbs_bases``,
``cpg_sbs_dapi``) and written to the run folder, so a rerun from the saved
settings stacks the same planes in the same order.

Typical use::

    from spacr.cpg_cropped import cpg_cropped_index, load_cpg_site

    index = cpg_cropped_index(".../images_corrected_cropped/CP186A_Well1")
    site = load_cpg_site(index, "CP186A", "Well1", 45)
    site["phenotype"].shape     # (5500, 5500, 5), uint16
    site["sbs"].shape           # (12, 5500, 5500, 4), uint16
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from .project_layout import merged_dir as _layout_merged_dir
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .checkpoint import file_hash
from .checkpoint import _atomic_json


#: The painting channels in the order item 919 stacks them by default.
DEFAULT_PHENOTYPE_CHANNELS = ("CorrDNA", "CorrPhalloidin", "CorrMito",
                              "CorrER", "CorrWGA")

#: The base of each sequencing channel, in spaCR's ``ops_base_channels``
#: order (CY3, A594, CY5, CY7 carry G, T, A, C).
DEFAULT_SBS_BASES = ("G", "T", "A", "C")

#: The phases this module runs for :func:`spacr.ops_engine.run_ops`.
CPG_PHASES = ("cpg_index", "cpg_merged")

#: The columns of the index table, in order.
INDEX_COLUMNS = ("plate", "well", "well_id", "site", "modality", "cycle",
                 "channel", "base", "path", "shape", "dtype", "size")

_LOG = logging.getLogger(__name__)

_WELL_FOLDER = re.compile(r"^(?P<plate>.+)_Well(?P<number>\d+)$", re.IGNORECASE)
_SITE_FILE = re.compile(r"^(?P<channel>.+)_Site_(?P<site>\d+)\.tiff?$",
                        re.IGNORECASE)
_SBS_CHANNEL = re.compile(r"^Cycle(?P<cycle>\d+)_(?P<base>[A-Za-z]+)$",
                          re.IGNORECASE)
_RESAMPLE = ("none", "nearest", "linear")
_MISSING = ("error", "skip_site")

#: A site is nearly empty when one of its files is smaller than this share of
#: the median file of the channel in the well (item 1221).
EMPTY_SITE_SHARE = 0.25


def parse_well_folder(name: str) -> Dict[str, Any]:
    """Split a ``<plate>_Well<N>`` folder name.

    :param name: the folder's base name, for example ``CP186A_Well1``.
    :returns: ``plate`` (``CP186A``), ``well`` (``Well1``), ``well_id``
        (``W1``, the form spaCR tables use) and ``number`` (1).
    :raises ValueError: when the name has no ``_Well<N>`` ending.
    """
    found = _WELL_FOLDER.match(str(name))
    if not found:
        raise ValueError(
            f"{name!r} is not a <plate>_Well<N> folder; the cropped-site "
            "reader takes the plate and well from that name (for example "
            "CP186A_Well1)")
    number = int(found.group("number"))
    return {"plate": found.group("plate"), "well": f"Well{number}",
            "well_id": f"W{number}", "number": number}


def parse_sites(value: Any) -> Optional[List[int]]:
    """The sites a ``cpg_sites`` setting names, or None for every site.

    :param value: None or empty for all; an int; a list of ints; or a string
        of comma-separated numbers and ``a-b`` ranges (``"1-3,7"``).
    :returns: the sorted site numbers, or None.
    :raises ValueError: for a part that is not a number or a range.
    """
    if value is None or value == "" or value == []:
        return None
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    if isinstance(value, str):
        out: List[int] = []
        for part in (p.strip() for p in value.split(",")):
            if not part:
                continue
            if "-" in part:
                start, stop = part.split("-", 1)
                out.extend(range(int(start), int(stop) + 1))
            else:
                out.append(int(part))
        return sorted(set(out))
    return sorted({int(v) for v in value})


def _names(value: Any, default: Sequence[str]) -> List[str]:
    """A list setting given as a list or a comma-separated string."""
    if value is None or value == "" or value == []:
        return list(default)
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part) for part in value]


def _well_folders(root: str) -> List[str]:
    """The ``<plate>_Well<N>`` folders under ``root``, or ``root`` itself.

    :param root: an ``images_corrected_cropped`` folder or one well folder.
    :returns: the well folders, sorted by name.
    :raises ValueError: when ``root`` does not exist, holds channel folders
        under a name without ``_Well<N>``, or holds sub-folders that are not
        well folders.
    """
    if not os.path.isdir(root):
        raise ValueError(f"cpg_root {root!r} is not a folder")
    base = os.path.basename(os.path.normpath(root))
    if _WELL_FOLDER.match(base):
        return [os.path.normpath(root)]
    children = sorted(name for name in os.listdir(root)
                      if os.path.isdir(os.path.join(root, name)))
    wells = [name for name in children if _WELL_FOLDER.match(name)]
    others = [name for name in children if not _WELL_FOLDER.match(name)]
    if others and not wells:
        parse_well_folder(base)
    if others:
        raise ValueError(
            f"{root!r} holds folders that are not <plate>_Well<N> folders: "
            f"{others[:10]}")
    return [os.path.join(root, name) for name in wells]


#: ``path -> (size and time of change, header)`` of the files this process read:
#: the plan, the checks and the run each index the same folder.
_HEADERS: Dict[str, Tuple[Tuple[int, int], Tuple[Tuple[int, ...], str]]] = {}


def _tiff_header(path: str):
    """The first page's shape and dtype of a TIFF, without decoding pixels.

    A file this process read before and that has not changed since is not
    opened again.
    """
    import tifffile

    found = os.stat(path)
    state, held = (found.st_size, found.st_mtime_ns), _HEADERS.get(path)
    if held is not None and held[0] == state:
        return held[1]
    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        header = tuple(int(v) for v in page.shape), str(page.dtype)
    _HEADERS[path] = state, header
    return header


def file_md5(path: Any, chunk: int = 1 << 22) -> str:
    """Deprecated alias of :func:`spacr.checkpoint.file_hash` with ``algo="md5"``.

    Kept for one release; call ``file_hash(path, "md5")`` instead.

    :param path: the file.
    :param chunk: bytes read at a time.
    :returns: the hex md5 digest.
    """
    warnings.warn("spacr.cpg_cropped.file_md5 is deprecated; use spacr.checkpoint.file_hash(path, 'md5')",
                  DeprecationWarning, stacklevel=2)
    return file_hash(path, "md5", chunk)


def _drop_sbs_only_well(rows: List[Dict[str, Any]], first: int,
                        well: Mapping[str, Any], folder: str,
                        keep_wells: Optional[set]) -> str:
    """Remove a well's rows when it has sequencing images but no phenotype ones.

    Cycle and channel folder names match without regard to case, so the index
    holds ``Cycle<CC>_<BASE>`` in canonical case and the real path. A well
    with sequencing images but no phenotype images (``CP186A_Well6`` in
    cpg0021) is left out of the index with a logged warning; the caller keeps
    its name in ``index.attrs["skipped_wells"]``, which
    :func:`cpg_site_index` passes on as ``skipped_wells`` and the run report
    and ``cpg_channels.json`` record. Naming such a well in ``cpg_wells``
    raises an error that says it has no phenotype images. A well with
    phenotype images and no sequencing images is kept.

    :param rows: the index rows so far; this well's start at ``first``.
    :param first: the position of the well's first row.
    :param well: the parsed well folder name.
    :param folder: the well folder, for the error text.
    :param keep_wells: the wells asked for, or None.
    :returns: ``<plate>_Well<N>`` when the well was removed, else ``""``.
    :raises ValueError: when the removed well was asked for by name.
    """
    added = rows[first:]
    if not added or any(row["modality"] != "sbs" for row in added):
        return ""
    name = f"{well['plate']}_{well['well']}"
    if keep_wells is not None:
        raise ValueError(
            f"well {name} has no phenotype images (only sequencing cycles "
            f"under {folder!r}); it cannot be read as a cropped site. "
            "Remove it from wells= to skip it")
    del rows[first:]
    _LOG.warning("skipping well %s: it has SBS images but no phenotype "
                 "images", name)
    return name


def cpg_cropped_index(root: str, *, wells: Optional[Sequence[str]] = None,
                      sites: Any = None, md5: bool = False,
                      headers: bool = True, threads: int = 1) -> pd.DataFrame:
    """Index a cropped-site tree from its paths, one row per file.

    :param root: ``images_corrected_cropped/`` or one ``<plate>_Well<N>/``.
    :param wells: keep only these wells, as ``Well1``, ``W1`` or
        ``CP186A_Well1``; None keeps all.
    :param sites: keep only these sites (:func:`parse_sites`).
    :param md5: add an ``md5`` column of each file's bytes.
    :param headers: read each TIFF's header for ``shape`` and ``dtype``. No
        pixels are decoded either way; False leaves both empty.
    :param threads: how many files to ask for their size and header at once:
        each costs a round trip on a network folder. The index is the same.
    :returns: the index (:data:`INDEX_COLUMNS`, plus ``md5``), sorted by
        plate, well, site, modality (phenotype first), cycle and channel.
        ``modality`` is ``phenotype`` or ``sbs``; ``cycle`` is 0 for a
        painting channel; ``base`` is the letter of a sequencing channel,
        ``DAPI`` for its nuclear channel, and empty for a painting channel.
    :raises ValueError: for a well folder without ``_Well<N>``, a file whose
        name does not match its channel folder, or a tree with no site files.
    """
    keep_wells = None
    if wells:
        keep_wells = set()
        for name in _names(wells, ()):
            keep_wells.add(name)
            if _WELL_FOLDER.match(name):
                keep_wells.add(parse_well_folder(name)["well"])
            elif re.fullmatch(r"[Ww](?:ell)?(\d+)", name):
                keep_wells.add(f"Well{int(re.sub(r'[^0-9]', '', name))}")
    keep_sites = parse_sites(sites)
    keep_sites = None if keep_sites is None else set(keep_sites)
    rows: List[Dict[str, Any]] = []
    skipped_wells: List[str] = []
    highest: Dict[str, int] = {}
    for folder in _well_folders(root):
        well = parse_well_folder(os.path.basename(folder))
        if keep_wells is not None and well["well"] not in keep_wells:
            continue
        first = len(rows)
        for channel in sorted(os.listdir(folder)):
            channel_dir = os.path.join(folder, channel)
            if not os.path.isdir(channel_dir):
                continue
            sbs = _SBS_CHANNEL.match(channel)
            for name in sorted(os.listdir(channel_dir)):
                found = _SITE_FILE.match(name)
                if not found:
                    continue
                if found.group("channel").casefold() != channel.casefold():
                    raise ValueError(
                        f"{os.path.join(channel_dir, name)} is in the "
                        f"{channel} folder but names channel "
                        f"{found.group('channel')}")
                site = int(found.group("site"))
                named = f"{well['plate']}_{well['well']}"
                highest[named] = max(site, highest.get(named, 0))
                if keep_sites is not None and site not in keep_sites:
                    continue
                path = os.path.join(channel_dir, name)
                rows.append({
                    "plate": well["plate"], "well": well["well"],
                    "well_id": well["well_id"], "site": site,
                    "modality": "sbs" if sbs else "phenotype",
                    "cycle": int(sbs.group("cycle")) if sbs else 0,
                    "channel": (f"Cycle{int(sbs.group('cycle')):02d}_"
                                f"{sbs.group('base').upper()}") if sbs else channel,
                    "base": sbs.group("base").upper() if sbs else "",
                    "path": path})
        name = _drop_sbs_only_well(rows, first, well, folder, keep_wells)
        if name:
            skipped_wells.append(name)
    if not rows:
        raise ValueError(f"no <Channel>_Site_<S>.tiff files under {root!r}"
                         + (f" (skipped wells without phenotype images: "
                            f"{skipped_wells})" if skipped_wells else ""))
    frame = pd.DataFrame(rows)
    with ThreadPoolExecutor(max(1, int(threads))) as pool:
        frame["size"] = [int(size) for size in pool.map(os.path.getsize, frame["path"])]
        found = list(pool.map(_tiff_header, frame["path"])) if headers else []
    if headers:
        frame["shape"] = ["x".join(str(v) for v in shape) for shape, _ in found]
        frame["dtype"] = [dtype for _, dtype in found]
    else:
        frame["shape"] = ""
        frame["dtype"] = ""
    frame["_order"] = (frame["modality"] != "phenotype").astype(int)
    frame = frame.sort_values(["plate", "well", "site", "_order", "cycle",
                               "channel"], kind="mergesort")
    frame = frame[list(INDEX_COLUMNS)].reset_index(drop=True)
    if md5:
        frame["md5"] = [file_hash(path, "md5") for path in frame["path"]]
    frame.attrs["skipped_wells"] = list(skipped_wells)
    frame.attrs["highest_site"] = highest
    return frame


def expected_channels(phenotype_channels: Sequence[str] = DEFAULT_PHENOTYPE_CHANNELS,
                      sbs_cycles: int = 12,
                      sbs_bases: Sequence[str] = DEFAULT_SBS_BASES,
                      sbs_dapi: Optional[str] = "Cycle01_DAPI") -> List[str]:
    """Every channel folder a complete site has, in stacking order.

    :param phenotype_channels: the painting channels.
    :param sbs_cycles: how many sequencing cycles; 0 for none.
    :param sbs_bases: the base letters of each cycle.
    :param sbs_dapi: the sequencing nuclear channel, or None.
    :returns: the painting channels, ``Cycle<CC>_<base>`` for every cycle
        and base, then the nuclear channel.
    """
    out = list(phenotype_channels)
    out += [f"Cycle{cycle:02d}_{base}" for cycle in range(1, int(sbs_cycles) + 1)
            for base in sbs_bases]
    if sbs_dapi:
        out.append(str(sbs_dapi))
    return out


def cpg_missing_files(index: pd.DataFrame, channels: Sequence[str]) -> pd.DataFrame:
    """The (site, channel) files a well lacks.

    A site counts as present when any of its channels is; each present site
    must then hold every channel in ``channels``.

    :param index: from :func:`cpg_cropped_index`.
    :param channels: from :func:`expected_channels`.
    :returns: one row per missing file: ``plate``, ``well``, ``site``,
        ``channel`` and the ``expected`` file name.
    """
    have = set(zip(index["plate"], index["well"], index["site"], index["channel"]))
    rows = []
    for (plate, well, site) in sorted(set(zip(index["plate"], index["well"],
                                              index["site"]))):
        for channel in channels:
            if (plate, well, site, channel) not in have:
                rows.append({"plate": plate, "well": well, "site": int(site),
                             "channel": channel,
                             "expected": f"{channel}/{channel}_Site_{int(site)}.tiff"})
    return pd.DataFrame(rows, columns=["plate", "well", "site", "channel",
                                       "expected"])


def check_cpg_complete(index: pd.DataFrame, channels: Sequence[str], *,
                       missing: str = "error") -> Dict[str, Any]:
    """Refuse an incomplete well, or drop its incomplete sites when asked.

    :param index: from :func:`cpg_cropped_index`.
    :param channels: from :func:`expected_channels`.
    :param missing: ``'error'`` raises naming every missing file;
        ``'skip_site'`` drops each incomplete site and lists it.
    :returns: ``index`` (only complete sites, every file of them), ``missing`` (the table of
        :func:`cpg_missing_files`) and ``skipped`` (``[(plate, well, site)]``).
    :raises ValueError: for an unknown ``missing`` or, with ``'error'``, a
        missing file.
    """
    if missing not in _MISSING:
        raise ValueError(f"cpg_missing must be one of {list(_MISSING)}; got {missing!r}")
    absent = cpg_missing_files(index, channels)
    if len(absent) and missing == "error":
        listed = [f"{r.plate}_{r.well} site {r.site}: {r.expected}"
                  for r in absent.head(20).itertuples()]
        more = f" and {len(absent) - 20} more" if len(absent) > 20 else ""
        raise ValueError(f"{len(absent)} files missing: " + "; ".join(listed) + more)
    skipped = sorted({(r.plate, r.well, int(r.site)) for r in absent.itertuples()})
    keep = index
    if skipped:
        drop = set(skipped)
        mask = [(p, w, int(s)) not in drop for p, w, s in
                zip(index["plate"], index["well"], index["site"])]
        keep = index[mask].reset_index(drop=True)
    return {"index": keep, "missing": absent, "skipped": skipped}


def _drop_unusable_sites(checked: Mapping[str, Any], settings: Mapping[str, Any],
                         root: str, whole: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Leave out the complete sites that cannot be analysed (item 1221).

    A site is left out when the file of one of its planes is smaller than
    :data:`EMPTY_SITE_SHARE` of the median file of that channel in the well
    (the position lies mostly outside the well, so the compressed image is
    nearly empty), or when PERISCOPE logged no painting-to-sequencing shift
    for it and ``cpg_align_source`` reads that log. When no site has a logged
    shift, the log itself is missing: no site is left out for it, and the
    decode reports the missing file.

    The rule is judged on every complete site of the well, also when only
    some of them are asked for (``whole``, item 1256). Judged on a selection,
    the median depends on the sites that were chosen: the decode was handed
    the sites the placement had kept, without the small ones the median rose,
    and a site just above the limit was placed and segmented but not decoded.

    :param checked: from :func:`check_cpg_complete`.
    :param settings: read for ``cpg_align_source`` and ``cpg_align_table``.
    :param root: the images folder.
    :param whole: the index of every complete site of the wells, when
        ``checked`` holds a selection of them; None when it holds them all.
    :returns: ``checked`` without those sites, each listed in ``missing`` with
        its reason under ``expected`` and in ``skipped``.
    :raises ValueError: when no site is left.
    """
    index = checked["index"]
    if index.empty:
        return dict(checked)
    judged = index if whole is None else whole
    by_channel = judged.groupby(["plate", "well", "channel"])["size"]
    small = judged[judged["size"] < EMPTY_SITE_SHARE * by_channel.transform("median")]
    reasons = {(r.plate, r.well, int(r.site)): f"{r.channel}: nearly empty image"
               for r in small.itertuples()}
    if str(settings.get("cpg_align_source") or "periscope_logged") == "periscope_logged":
        sites = {(r.plate, r.well, int(r.site)) for r in judged.itertuples()} - set(reasons)
        unlogged = {}
        for key in sorted(sites):
            try:
                _logged_shift(periscope_image_csv(root, *key, settings.get("cpg_align_table")))
            except ValueError:
                unlogged[key] = "no 04Align record"
        if len(unlogged) < len(sites):
            reasons.update(unlogged)
    if whole is not None:
        asked = {(r.plate, r.well, int(r.site)) for r in index.itertuples()}
        reasons = {key: why for key, why in reasons.items() if key in asked}
    if not reasons:
        return dict(checked)
    keep = [(p, w, int(s)) not in reasons
            for p, w, s in zip(index["plate"], index["well"], index["site"])]
    if not any(keep):
        raise ValueError(f"no usable site is left under {root!r}: {sorted(set(reasons.values()))}")
    listed = pd.DataFrame([{"plate": p, "well": w, "site": s, "channel": "", "expected": why}
                           for (p, w, s), why in sorted(reasons.items())])
    return {**checked, "index": index[keep].reset_index(drop=True),
            "missing": pd.concat([checked["missing"], listed], ignore_index=True),
            "skipped": sorted({*checked["skipped"], *reasons})}


def _site_rows(index: pd.DataFrame, plate: str, well: str, site: int) -> Dict[str, str]:
    """``channel -> path`` for one site."""
    well_name = well
    if re.fullmatch(r"[Ww](\d+)", str(well)):
        well_name = f"Well{int(str(well)[1:])}"
    rows = index[(index["plate"] == plate) & (index["well"] == well_name)
                 & (index["site"] == int(site))]
    return dict(zip(rows["channel"], rows["path"]))


def _resample(plane: np.ndarray, shape, method: str) -> np.ndarray:
    """Resize ``plane`` onto ``shape`` keeping its dtype."""
    from skimage.transform import resize

    order = 0 if method == "nearest" else 1
    out = resize(plane, shape, order=order, preserve_range=True,
                 anti_aliasing=False, mode="edge")
    if np.issubdtype(plane.dtype, np.integer):
        info = np.iinfo(plane.dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(plane.dtype)


def read_plane(path: str) -> np.ndarray:
    """One cropped-site plane as stored; a damaged file raises naming it (item 1143).

    :param path: the TIFF of one channel of one site.
    :returns: the plane, its dtype unchanged.
    """
    import tifffile
    from .raw_integrity import strict_tiff_read

    return strict_tiff_read(path, lambda: tifffile.imread(path))


def load_cpg_site(index: pd.DataFrame, plate: str, well: str, site: int, *,
                  phenotype_channels: Sequence[str] = DEFAULT_PHENOTYPE_CHANNELS,
                  sbs_cycles: int = 12,
                  sbs_bases: Sequence[str] = DEFAULT_SBS_BASES,
                  sbs_dapi: Optional[str] = "Cycle01_DAPI",
                  resample: str = "none",
                  parts: Sequence[str] = ("phenotype", "sbs")) -> Dict[str, Any]:
    """One site's painting field and sequencing stack, exactly as stored.

    Each plane is ``tifffile.imread`` of its file, unchanged: same dtype, no
    rescaling, no registration.

    :param index: from :func:`cpg_cropped_index`.
    :param plate: the plate, for example ``CP186A``.
    :param well: ``Well1`` or ``W1``.
    :param site: the site number.
    :param phenotype_channels: painting channels, in stacking order.
    :param sbs_cycles: sequencing cycles to stack, 1 to this.
    :param sbs_bases: the base of each of the four planes per cycle, in order.
    :param sbs_dapi: the sequencing nuclear channel, or None.
    :param resample: what to do when a sequencing plane's grid differs from
        the painting grid: ``'none'`` refuses; ``'nearest'`` or ``'linear'``
        resizes it onto the painting grid and records the factor.
    :param parts: which of ``'phenotype'`` and ``'sbs'`` to read.
    :returns: ``phenotype`` ``(Y, X, C)``, ``sbs`` ``(cycles, Y, X, bases)``,
        ``dapi`` ``(Y, X)`` (each None when not read), ``channels``,
        ``sbs_channels`` (``[cycle][base]`` names), ``resample_factor``
        (``(fy, fx)`` from sequencing to painting grid, ``(1.0, 1.0)`` when
        they agree) and ``paths``.
    :raises ValueError: for a missing channel, planes of one modality that
        differ in shape, a grid mismatch with ``resample='none'``, or an
        unknown ``resample``.
    """
    if resample not in _RESAMPLE:
        raise ValueError(f"cpg_sbs_resample must be one of {list(_RESAMPLE)}; "
                         f"got {resample!r}")
    files = _site_rows(index, plate, well, site)
    sbs_names = [[f"Cycle{cycle:02d}_{base}" for base in sbs_bases]
                 for cycle in range(1, int(sbs_cycles) + 1)]
    wanted: List[str] = []
    if "phenotype" in parts:
        wanted += list(phenotype_channels)
    if "sbs" in parts:
        wanted += [name for names in sbs_names for name in names]
        if sbs_dapi:
            wanted.append(str(sbs_dapi))
    absent = [name for name in wanted if name not in files]
    if absent:
        raise ValueError(f"{plate} {well} site {site} has no file for "
                         f"{absent[:10]}")

    def read(name: str) -> np.ndarray:
        """Read one channel's plane as stored; a damaged file raises naming it (item 1143)."""
        return read_plane(files[name])

    out: Dict[str, Any] = {"phenotype": None, "sbs": None, "dapi": None,
                           "channels": list(phenotype_channels),
                           "sbs_channels": sbs_names,
                           "resample_factor": (1.0, 1.0),
                           "paths": {name: files[name] for name in wanted}}
    grid = None
    if "phenotype" in parts:
        planes = [read(name) for name in phenotype_channels]
        shapes = {plane.shape for plane in planes}
        if len(shapes) > 1:
            raise ValueError(f"{plate} {well} site {site}: painting channels "
                             f"differ in shape {sorted(shapes)}")
        out["phenotype"] = np.stack(planes, axis=-1)
        grid = planes[0].shape
    if "sbs" in parts:
        stack = None
        shapes = set()
        for cycle, names in enumerate(sbs_names):
            for base, name in enumerate(names):
                plane = read(name)
                shapes.add(plane.shape)
                if stack is None:
                    stack = np.empty((len(sbs_names),) + plane.shape + (len(names),), plane.dtype)
                elif plane.dtype != stack.dtype:
                    stack = stack.astype(np.result_type(stack, plane))
                if len(shapes) == 1:
                    stack[cycle, ..., base] = plane
        dapi = read(str(sbs_dapi)) if sbs_dapi else None
        if dapi is not None:
            shapes.add(dapi.shape)
        if len(shapes) > 1:
            raise ValueError(f"{plate} {well} site {site}: sequencing planes "
                             f"differ in shape {sorted(shapes)}")
        sbs_shape = next(iter(shapes)) if shapes else grid
        if grid is not None and sbs_shape != grid:
            if resample == "none":
                raise ValueError(
                    f"{plate} {well} site {site}: the sequencing grid "
                    f"{sbs_shape} differs from the painting grid {grid}; set "
                    "cpg_sbs_resample to 'nearest' or 'linear' to resize it "
                    "(track P1 must run with 'none')")
            out["resample_factor"] = (grid[0] / sbs_shape[0], grid[1] / sbs_shape[1])
            if stack is not None:
                stack = np.stack([np.stack([_resample(c[..., k], grid, resample)
                                            for k in range(c.shape[-1])], axis=-1)
                                  for c in stack], axis=0)
            if dapi is not None:
                dapi = _resample(dapi, grid, resample)
        out["sbs"] = stack
        out["dapi"] = dapi
    return out


#: Where :func:`painting_to_sbs_shift` takes a site's painting-to-sequencing
#: shift from: PERISCOPE's own 04Align record, or spaCR's phase correlation of
#: the painting nuclear plane against the sequencing nuclear plane.
ALIGN_SOURCES = ("periscope_logged", "register")

#: The largest painting-to-sequencing shift ``'register'`` accepts, in pixels
#: per axis. PERISCOPE logs 3 to 77 px on CP186A Well1.
REGISTER_TOLERANCE_PX = 200

_IMAGES_TREE = re.compile(r"^(?P<top>.*)/images/(?P<batch>[^/]+)/images_corrected_cropped/?$")


def shift_image(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move a 2-D image by whole pixels, filling the uncovered band with zeros.

    ``out[y, x] = image[y - dy, x - dx]``; nothing wraps around.

    :param image: a 2-D array (pixels or labels).
    :param dy: rows to move down (negative moves up).
    :param dx: columns to move right (negative moves left).
    :returns: a new array of the same shape and dtype.
    """
    image = np.asarray(image)
    out = np.zeros_like(image)
    height, width = image.shape[:2]
    dy, dx = int(dy), int(dx)
    if abs(dy) >= height or abs(dx) >= width:
        return out
    ys, yd = ((slice(0, height - dy), slice(dy, height)) if dy >= 0
              else (slice(-dy, height), slice(0, height + dy)))
    xs, xd = ((slice(0, width - dx), slice(dx, width)) if dx >= 0
              else (slice(-dx, width), slice(0, width + dx)))
    out[yd, xd] = image[ys, xs]
    return out


def periscope_image_csv(cpg_root: str, plate: str, well: str, site: int,
                        template: Optional[str] = None) -> str:
    """The PERISCOPE ``Image.csv`` that holds one site's 04Align record.

    In cpg0021 the crops sit at
    ``<top>/images/<batch>/images_corrected_cropped/<plate>_Well<N>/`` and the
    analysis of each site at
    ``<top>/workspace/analysis/<batch>/<plate>-Well<N>-<site>/Image.csv``.

    :param cpg_root: the reader's ``cpg_root`` (the crops tree or one well).
    :param plate: the plate, for example ``CP186A``.
    :param well: ``Well1`` or ``W1``.
    :param site: the site.
    :param template: ``cpg_align_table``: a path with ``{plate}``, ``{well}``
        (``Well1``), ``{well_number}`` and ``{site}`` fields. None derives the
        path from ``cpg_root`` as above.
    :returns: the path (not checked for existence).
    :raises ValueError: when no template is given and ``cpg_root`` is not
        laid out as cpg0021.
    """
    number = int(re.sub(r"[^0-9]", "", str(well)) or 0)
    well_name = f"Well{number}"
    if template:
        return str(template).format(plate=plate, well=well_name, well_number=number,
                                    site=int(site))
    root = os.path.normpath(str(cpg_root)).replace(os.sep, "/")
    if _WELL_FOLDER.match(os.path.basename(root)):
        root = os.path.dirname(root)
    found = _IMAGES_TREE.match(root)
    if not found:
        raise ValueError(
            f"cannot find PERISCOPE's analysis tables from cpg_root {cpg_root!r}: it is "
            "not <top>/images/<batch>/images_corrected_cropped[/<plate>_Well<N>]. "
            "Set cpg_align_table to the Image.csv path template")
    return os.path.join(found.group("top"), "workspace", "analysis", found.group("batch"),
                        f"{plate}-{well_name}-{int(site)}", "Image.csv")


def _logged_shift(path: str) -> Dict[str, Any]:
    """PERISCOPE's ``Align_Yshift/Xshift_DAPI_Painting`` from one Image.csv."""
    from .tabular import read_table

    if not os.path.isfile(path):
        raise ValueError(f"no 04Align record for this site: {path} does not exist; "
                         "the painting labels cannot be moved into the sequencing frame")
    columns = ["Align_Yshift_DAPI_Painting", "Align_Xshift_DAPI_Painting"]
    try:
        row = read_table(path, canonicalise=False, report=None, usecols=columns)
    except ValueError as exc:
        raise ValueError(f"{path} has no Align_Yshift/Xshift_DAPI_Painting columns (the "
                         "site was not aligned by PERISCOPE); refusing the site") from exc
    values = pd.to_numeric(row[columns].iloc[0] if len(row) else pd.Series([None, None]),
                           errors="coerce")
    if len(row) == 0 or values.isna().any():
        raise ValueError(f"{path} has no Align_Yshift/Xshift_DAPI_Painting values (the site "
                         "was not aligned by PERISCOPE); refusing the site")
    return {"logged_dy": int(round(float(values.iloc[0]))),
            "logged_dx": int(round(float(values.iloc[1])))}


#: How cpg0021 numbers the crops of a well: they are tiles of one stitched
#: well image, one crop pitch apart, numbered down each column first
#: (``site = column * rows + row + 1``). Shown on CP186F by template matching
#: (item 1229: the strips a shifted painting field leaves its own crop by are
#: found in the crops above and to the left, NCC 0.87-0.93).
CROP_ORDER = "column"


def crop_grid(index: pd.DataFrame, plate: str, well: str) -> Dict[str, Any]:
    """The crop grid of one well, read from its files (item 1229).

    The pitch is the crop size (the TIFF header of the well's planes); the
    grid is square, with ``ceil(sqrt(highest site))`` rows and columns, and
    numbered in :data:`CROP_ORDER`.

    :param index: from :func:`cpg_cropped_index` (all sites of the well that
        may be read as neighbours).
    :param plate: the plate.
    :param well: ``Well1`` or ``W1``.
    :returns: ``rows``, ``columns``, ``pitch`` ``(height, width)``, ``order``
        and ``sites`` (the site numbers the index holds).
    :raises ValueError: when the well has no indexed planes, or planes of
        more than one size.
    """
    well_name = f"Well{int(str(well)[1:])}" if re.fullmatch(r"[Ww](\d+)", str(well)) else str(well)
    rows = index[(index["plate"] == plate) & (index["well"] == well_name)]
    if rows.empty:
        raise ValueError(f"{plate} {well}: no indexed planes to read the crop grid from")
    shapes = {tuple(int(v) for v in str(s).split("x")[:2]) for s in rows["shape"].dropna()}
    if len(shapes) != 1:
        raise ValueError(f"{plate} {well}: the crops are not of one size ({sorted(shapes)}); "
                         "they cannot be tiles of one well image")
    sites = sorted({int(s) for s in rows["site"]})
    highest = (index.attrs.get("highest_site") or {}).get(f"{plate}_{well_name}", 0)
    side = int(np.ceil(np.sqrt(max(int(highest), *sites))))
    return {"rows": side, "columns": side, "pitch": next(iter(shapes)), "order": CROP_ORDER,
            "sites": sites}


def crop_origin(grid: Mapping[str, Any], site: int) -> tuple:
    """The top-left pixel of a crop in the stitched well image (item 1229).

    :param grid: from :func:`crop_grid`.
    :param site: the site.
    :returns: ``(y, x)``.
    """
    column, row = divmod(int(site) - 1, int(grid["rows"]))
    return row * int(grid["pitch"][0]), column * int(grid["pitch"][1])


def crop_overlaps(grid: Mapping[str, Any], site: int, top: int, left: int,
                  height: int, width: int) -> List[Dict[str, Any]]:
    """The crops a rectangle of the well image overlaps, and where (item 1229).

    The rectangle is given relative to the origin of ``site``: rows
    ``top .. top + height`` and columns ``left .. left + width`` of that
    crop's frame, extended past its edges into the neighbouring crops.

    :param grid: from :func:`crop_grid`.
    :param site: the crop the rectangle is measured from.
    :param top: the first row, in the frame of ``site``.
    :param left: the first column, in the frame of ``site``.
    :param height: the rows of the rectangle.
    :param width: the columns of the rectangle.
    :returns: one entry per overlapped crop the grid holds, in site order:
        ``site``, ``source`` (the row and column slices of that crop) and
        ``target`` (the slices of the rectangle they fill).
    """
    pitch_y, pitch_x = (int(v) for v in grid["pitch"])
    origin_y, origin_x = crop_origin(grid, site)
    y0, x0 = origin_y + int(top), origin_x + int(left)
    y1, x1 = y0 + int(height), x0 + int(width)
    held = set(int(s) for s in grid["sites"])
    found = []
    for row in range(max(0, y0 // pitch_y), min(int(grid["rows"]), -(-y1 // pitch_y))):
        for column in range(max(0, x0 // pitch_x), min(int(grid["columns"]), -(-x1 // pitch_x))):
            other = column * int(grid["rows"]) + row + 1
            if other not in held:
                continue
            a0, a1 = max(y0, row * pitch_y), min(y1, (row + 1) * pitch_y)
            b0, b1 = max(x0, column * pitch_x), min(x1, (column + 1) * pitch_x)
            if a1 <= a0 or b1 <= b0:
                continue
            found.append({"site": other,
                          "source": (slice(a0 - row * pitch_y, a1 - row * pitch_y),
                                     slice(b0 - column * pitch_x, b1 - column * pitch_x)),
                          "target": (slice(a0 - y0, a1 - y0), slice(b0 - x0, b1 - x0))})
    return sorted(found, key=lambda entry: entry["site"])


def window_pieces(grid: Mapping[str, Any], site: int, top: int, left: int, height: int,
                  width: int, shifts: Optional[Mapping[int, Sequence[int]]] = None
                  ) -> List[Dict[str, Any]]:
    """The crops under a painting field, each placed by its own shift (item 1229).

    PERISCOPE's sequencing crops do not sit exactly one pitch apart relative to
    the painting crops: the shift of neighbouring sites differs by up to about
    20 px (CP186F W4: site 58 (-1932, -2575), site 48 (-1939, -2557)), and the
    strip of field 58 that lies over crop 48 is found 19 px from where the
    shift of site 58 puts it. The part of a field over crop ``t`` is therefore
    placed with the shift of ``t`` (the painting crops tile the well, so a
    painting pixel lands on crop ``t`` where the field of ``t`` would put it).

    :param grid: from :func:`crop_grid`.
    :param site: the painting field's site.
    :param top: the field's own shift, rows.
    :param left: the field's own shift, columns.
    :param height: the rows of the field.
    :param width: the columns of the field.
    :param shifts: ``{crop: (dy, dx)}``, the checked shift of the crops under
        the field; a crop without one takes the field's own shift.
    :returns: :func:`crop_overlaps` entries, in site order.
    """
    nominal = crop_overlaps(grid, site, top, left, height, width)
    if not shifts:
        return nominal
    out = []
    for entry in nominal:
        own = shifts.get(entry["site"])
        if own is None or (int(own[0]), int(own[1])) == (int(top), int(left)):
            out.append(entry)
            continue
        moved = [e for e in crop_overlaps(grid, site, int(own[0]), int(own[1]), height, width)
                 if e["site"] == entry["site"]]
        out.extend(moved)
    return out


def well_window(grid: Mapping[str, Any], site: int, top: int, left: int, height: int,
                width: int, read: Callable[[int], Optional[np.ndarray]],
                shifts: Optional[Mapping[int, Sequence[int]]] = None) -> np.ndarray:
    """A rectangle of the stitched well image, filled from every crop it overlaps (item 1229).

    With ``(top, left)`` a painting field's shift :func:`painting_to_sbs_shift`
    and the field's size, this is the sequencing image moved into that
    painting field's frame: ``window[y, x]`` is the sequencing pixel the
    painting pixel ``(y, x)`` lies on, whichever crop holds it. Pixels no
    crop covers are zero.

    :param grid: from :func:`crop_grid`; its pitch may be a downsampled one.
    :param site: the crop the rectangle is measured from.
    :param top: the first row, in the frame of ``site``.
    :param left: the first column, in the frame of ``site``.
    :param height: the rows of the window.
    :param width: the columns of the window.
    :param read: ``read(site)``, that crop's plane (at the grid's pitch), or
        None when it has none.
    :param shifts: the shift of each crop under the window (:func:`window_pieces`);
        None places every crop by ``(top, left)``.
    :returns: the window, in the dtype of the first plane read (uint16 when none is).
    """
    out = None
    for entry in window_pieces(grid, site, top, left, height, width, shifts):
        plane = read(entry["site"])
        if plane is None:
            continue
        if out is None:
            out = np.zeros((int(height), int(width)) + plane.shape[2:], plane.dtype)
        out[entry["target"]] = plane[entry["source"]]
    return out if out is not None else np.zeros((int(height), int(width)), np.uint16)


def window_coverage(grid: Mapping[str, Any], site: int, top: int, left: int, height: int,
                    width: int, held: Optional[Sequence[int]] = None,
                    shifts: Optional[Mapping[int, Sequence[int]]] = None) -> np.ndarray:
    """Which pixels of a :func:`well_window` some crop covers (item 1229).

    :param grid: from :func:`crop_grid`.
    :param site: the crop the rectangle is measured from.
    :param top: the first row, in the frame of ``site``.
    :param left: the first column, in the frame of ``site``.
    :param height: the rows of the window.
    :param width: the columns of the window.
    :param held: the sites that have planes; None takes the grid's sites.
    :param shifts: as for :func:`well_window`.
    :returns: a boolean ``(height, width)`` mask.
    """
    keep = set(int(s) for s in (grid["sites"] if held is None else held))
    out = np.zeros((int(height), int(width)), bool)
    for entry in window_pieces(grid, site, top, left, height, width, shifts):
        if entry["site"] in keep:
            out[entry["target"]] = True
    return out



def load_sbs_window(index: pd.DataFrame, plate: str, well: str, site: int, dy: int, dx: int,
                    shape: tuple, *, sbs_cycles: int = 12,
                    sbs_bases: Sequence[str] = DEFAULT_SBS_BASES,
                    grid: Optional[Mapping[str, Any]] = None,
                    shifts: Optional[Mapping[int, Sequence[int]]] = None) -> Dict[str, Any]:
    """The sequencing stack under one painting field, from every crop the field overlaps (item 1229).

    A painting field moved by its shift ``(dy, dx)`` (:func:`painting_to_sbs_shift`)
    lies over its own sequencing crop and, for a shift of more than a few
    pixels, over its neighbours in the well's crop grid (:func:`crop_grid`).
    Each plane is the :func:`well_window` of the field, so the stack is in
    the painting frame: the field's own cell labels index it unchanged, and
    a cell is read from whichever crop holds it.

    :param index: from :func:`cpg_cropped_index`, with the neighbouring crops.
    :param plate: the plate.
    :param well: ``Well1`` or ``W1``.
    :param site: the painting field's site.
    :param dy: the field's shift, rows.
    :param dx: the field's shift, columns.
    :param shape: the painting field's ``(height, width)``.
    :param sbs_cycles: sequencing cycles to stack, 1 to this.
    :param sbs_bases: the base of each of the four planes per cycle, in order.
    :param grid: the well's crop grid; None reads it from ``index``.
    :param shifts: the checked shift of each crop under the field
        (:func:`window_pieces`); None places every crop by ``(dy, dx)``.
    :returns: ``sbs`` ``(cycles, Y, X, bases)``, ``covered`` (the pixels a
        crop with every plane covers) and ``crops`` (those crops).
    :raises ValueError: when the field's own crop lacks a plane.
    """
    grid = dict(grid) if grid is not None else crop_grid(index, plate, well)
    height, width = (int(v) for v in shape[:2])
    names = [[f"Cycle{cycle:02d}_{base}" for base in sbs_bases]
             for cycle in range(1, int(sbs_cycles) + 1)]
    wanted = [name for row in names for name in row]
    overlaps = crop_overlaps(grid, site, dy, dx, height, width)
    files = {e["site"]: _site_rows(index, plate, well, e["site"]) for e in overlaps}
    complete = sorted(s for s, found in files.items() if all(n in found for n in wanted))
    if int(site) not in complete:
        absent = [n for n in wanted if n not in _site_rows(index, plate, well, site)]
        raise ValueError(f"{plate} {well} site {site} has no file for {absent[:10]}")

    def reader(name: str):
        """``read(site)`` of one channel's plane of the complete crops."""
        def read(number: int) -> Optional[np.ndarray]:
            """One crop's plane as stored, or None outside the complete crops."""
            if number not in complete:
                return None
            return read_plane(files[number][name])
        return read

    stack = None
    for cycle, row in enumerate(names):
        for base, name in enumerate(row):
            plane = well_window(grid, site, dy, dx, height, width, reader(name), shifts)
            if stack is None:
                stack = np.zeros((len(names), height, width, len(row)), plane.dtype)
            stack[cycle, ..., base] = plane
    return {"sbs": stack, "crops": complete,
            "covered": window_coverage(grid, site, dy, dx, height, width, complete, shifts)}

#: The painting-to-sequencing shift check of item 1229 runs on planes reduced
#: by this factor (block mean), as the CP186F investigation did.
SHIFT_CHECK_DOWNSAMPLE = 4

#: A measured shift and the logged one agree within this many pixels per axis.
#: On CP186F 454 of 488 sites agree within 2 px; every other site is off by more than 40 px.
SHIFT_AGREE_PX = 20

#: The normalised cross-correlation of the painting nuclear plane with the
#: sequencing nuclear plane under the field that a shift must reach to be
#: used. On 70 CP186F sites a right shift gave 0.48-0.92, a wrong one at most
#: 0.29 (most below 0.06).
SHIFT_MIN_NCC = 0.4

#: The share of the painting field the sequencing crops must cover at a shift
#: for its correlation to be scored.
SHIFT_MIN_COVER = 0.05

#: How far, in pixels per axis, the anchored search of a site that would be
#: refused looks around the shift its checked neighbours give (item 1241). On
#: the ten PERISCOPE wells with refused sites the checked shifts of the 3 x 3
#: crops around a site spread by 2 to 44 px.
SHIFT_ANCHOR_REACH_PX = 64

#: The band-pass (difference of Gaussians, :func:`spacr.ops_engine._ph_bandpass`)
#: of the anchored search, in pixels of the reduced planes: it keeps the nuclei
#: and drops the haze of out-of-focus debris. On CP186C W3 site 50 a haze over
#: the lower half of the sequencing crop takes the plain NCC at the right
#: shift to 0.33; band-passed and clipped it is 0.67.
SHIFT_ANCHOR_SIGMAS = (1.0, 4.0)

#: The percentiles each band-passed plane is clipped to before the anchored
#: search, so a bright fibre or bubble (PERISCOPE CP186C W3 site 56, CP186H
#: W1 site 18, CP257D W5 site 44) weighs no more than a bright nucleus.
SHIFT_ANCHOR_CLIP = (1.0, 99.0)

#: The smallest band-passed NCC at the peak of the anchored search. On the
#: refused PERISCOPE sites the right shift gives 0.33 to 0.70; the painting
#: field of another well searched at the same place gives at most 0.01.
SHIFT_ANCHOR_MIN_NCC = 0.2

#: How many times the band-passed NCC at the peak must exceed the highest
#: NCC at least :data:`SHIFT_ANCHOR_SIDELOBE_PX` from it. The refused sites
#: give 17 to 27, their checked neighbours 27 to 34; the painting field of
#: another well gives at most 0.9, an edge field with 4 % of it over a
#: sequencing crop 1.5.
SHIFT_ANCHOR_MIN_RATIO = 4.0

#: The distance from the peak, in pixels, beyond which an NCC counts as
#: another peak (a nucleus is about 10 to 20 px across).
SHIFT_ANCHOR_SIDELOBE_PX = 24

#: The anchored shift must hold over the field, not on one part of it: the
#: field is cut into this many blocks per axis, and the band-passed NCC at the
#: shift must reach :data:`SHIFT_ANCHOR_MIN_NCC` on at least
#: :data:`SHIFT_ANCHOR_MIN_RIGID` of the blocks that can be read (both planes
#: cover half of the block, and the sequencing block carries at least
#: :data:`SHIFT_ANCHOR_MIN_SIGNAL` of the median nuclear contrast of such
#: blocks, so a block under haze is not counted against the shift).
SHIFT_ANCHOR_BLOCKS = 4

#: See :data:`SHIFT_ANCHOR_BLOCKS`. On PERISCOPE CP186D W3 site 41 the
#: sequencing crop holds a seam: the lower half fits at the neighbours' shift
#: (block NCC 0.24 to 0.94), the upper half at no shift within 80 px.
SHIFT_ANCHOR_MIN_RIGID = 0.75

#: See :data:`SHIFT_ANCHOR_BLOCKS`.
SHIFT_ANCHOR_MIN_SIGNAL = 0.25


def _anchor_plane(plane: np.ndarray, held: np.ndarray) -> np.ndarray:
    """A reduced plane band-passed and clipped for the anchored search (item 1241).

    :param plane: the reduced plane, 2-D.
    :param held: the pixels the plane has data for; the clip percentiles are
        read from them alone.
    :returns: float32, :data:`SHIFT_ANCHOR_SIGMAS` band-passed, clipped to
        :data:`SHIFT_ANCHOR_CLIP`.
    """
    from .ops_engine import _ph_bandpass

    out = _ph_bandpass(plane, SHIFT_ANCHOR_SIGMAS)
    values = out[held]
    if values.size:
        low, high = np.percentile(values, SHIFT_ANCHOR_CLIP)
        np.clip(out, low, high, out=out)
    return out


def _peak_offset(surface: np.ndarray, i: int, j: int) -> tuple:
    """The sub-step position of a surface maximum, by a parabola through it and its neighbours per axis."""
    def axis(before: float, at: float, after: float) -> float:
        """The vertex of the parabola through three equally spaced values, within half a step."""
        if not (np.isfinite(before) and np.isfinite(after)):
            return 0.0
        bend = before - 2.0 * at + after
        return 0.0 if bend >= 0 else float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5))

    rows, columns = surface.shape
    dy = axis(surface[i - 1, j], surface[i, j], surface[i + 1, j]) if 0 < i < rows - 1 else 0.0
    dx = axis(surface[i, j - 1], surface[i, j], surface[i, j + 1]) if 0 < j < columns - 1 else 0.0
    return i + dy, j + dx


def anchored_shift_search(painting: np.ndarray, mosaic: np.ndarray, reach: int, *,
                          factor: int = 1) -> Dict[str, Any]:
    """Search the shift of a painting plane around a prior, with a confidence check (item 1241).

    The site's checked neighbours put the field near ``prior``; ``mosaic`` is
    the sequencing image under the field at that prior, ``reach`` steps wider
    on every side. Every whole-step offset within ``reach`` is scored by the
    NCC of the two planes band-passed and clipped (:func:`_anchor_plane`) over
    the pixels both hold. The best offset is used only when

    * its NCC reaches :data:`SHIFT_ANCHOR_MIN_NCC`,
    * it exceeds :data:`SHIFT_ANCHOR_MIN_RATIO` times the best NCC at least
      :data:`SHIFT_ANCHOR_SIDELOBE_PX` from it (one clear peak),
    * it is not on the border of the search (the peak could lie beyond it),
    * the planes cover :data:`SHIFT_MIN_COVER` of the field there, and
    * it holds on the readable blocks of the field (:data:`SHIFT_ANCHOR_BLOCKS`).

    :param painting: the painting nuclear plane, 2-D (reduced by ``factor``).
    :param mosaic: the sequencing nuclear plane under the field at the prior,
        ``reach`` steps wider on each side: ``mosaic[reach + y, reach + x]``
        lies under ``painting[y, x]`` at the prior. Zero is no data.
    :param reach: the search half-width, in steps of the planes.
    :param factor: full-resolution pixels per step, for the returned offset
        and the side-lobe distance.
    :returns: ``accepted``, ``reason`` (why not, else ``''``), ``offset_dy``
        and ``offset_dx`` (full-resolution pixels from the prior, sub-step by
        a parabola through the peak, rounded; None without a peak),
        ``anchor_ncc``, ``anchor_sidelobe``, ``anchor_ratio``,
        ``anchor_cover`` and ``anchor_rigid`` (the share of readable blocks
        the shift holds on; NaN when none is readable).
    """
    painting = np.asarray(painting, np.float32)
    mosaic = np.asarray(mosaic, np.float32)
    height, width = painting.shape
    reach = int(reach)
    span = 2 * reach + 1
    if mosaic.shape != (height + 2 * reach, width + 2 * reach):
        raise ValueError(f"the mosaic is {mosaic.shape}; a {painting.shape} plane searched "
                         f"{reach} steps around its prior needs {(height + 2 * reach, width + 2 * reach)}")
    held_painting = painting > 0
    held_mosaic = mosaic > 0
    first = _anchor_plane(painting, held_painting)
    second = _anchor_plane(mosaic, held_mosaic)
    surface = np.full((span, span), np.nan)
    cover = np.zeros((span, span))
    for i in range(span):
        for j in range(span):
            both = held_painting & held_mosaic[i:i + height, j:j + width]
            share = float(both.mean())
            cover[i, j] = share
            if share < SHIFT_MIN_COVER:
                continue
            surface[i, j] = _shift_score(first, second[i:i + height, j:j + width], both)["ncc"]
    out: Dict[str, Any] = {"accepted": False, "reason": "", "offset_dy": None, "offset_dx": None,
                           "anchor_ncc": float("nan"), "anchor_sidelobe": float("nan"),
                           "anchor_ratio": float("nan"), "anchor_cover": float(cover.max()),
                           "anchor_rigid": float("nan")}
    if not np.isfinite(surface).any():
        out["reason"] = (f"the sequencing crops cover at most {cover.max():.1%} of the field near "
                         f"its neighbours' shift (needs {SHIFT_MIN_COVER:.0%})")
        return out
    i, j = divmod(int(np.nanargmax(surface)), span)
    rows, columns = np.mgrid[0:span, 0:span]
    far = np.hypot(rows - i, columns - j) * factor >= SHIFT_ANCHOR_SIDELOBE_PX
    others = surface[far & np.isfinite(surface)]
    peak = float(surface[i, j])
    side = float(others.max()) if others.size else float("nan")
    ratio = peak / max(side, 0.01) if np.isfinite(side) else float("inf")
    fine_i, fine_j = _peak_offset(surface, i, j)
    out.update({"offset_dy": int(round((fine_i - reach) * factor)),
                "offset_dx": int(round((fine_j - reach) * factor)),
                "anchor_ncc": peak, "anchor_sidelobe": side, "anchor_ratio": float(ratio),
                "anchor_cover": float(cover[i, j])})
    window, held_window = second[i:i + height, j:j + width], held_mosaic[i:i + height, j:j + width]
    blocks = []
    step_y, step_x = height // SHIFT_ANCHOR_BLOCKS, width // SHIFT_ANCHOR_BLOCKS
    for by in range(SHIFT_ANCHOR_BLOCKS):
        for bx in range(SHIFT_ANCHOR_BLOCKS):
            part = (slice(by * step_y, (by + 1) * step_y), slice(bx * step_x, (bx + 1) * step_x))
            both = held_painting[part] & held_window[part]
            if step_y == 0 or step_x == 0 or both.mean() < 0.5:
                continue
            blocks.append((float(np.std(window[part][both])),
                           _shift_score(first[part], window[part], both)["ncc"]))
    if blocks:
        level = float(np.median([b[0] for b in blocks]))
        readable = [ncc for signal, ncc in blocks if signal >= SHIFT_ANCHOR_MIN_SIGNAL * level]
        if readable:
            out["anchor_rigid"] = float(np.mean([np.isfinite(v) and v >= SHIFT_ANCHOR_MIN_NCC
                                                 for v in readable]))
    if peak < SHIFT_ANCHOR_MIN_NCC:
        out["reason"] = (f"the best band-passed NCC near its neighbours' shift is {peak:.3g} "
                         f"(needs {SHIFT_ANCHOR_MIN_NCC:g})")
    elif ratio < SHIFT_ANCHOR_MIN_RATIO:
        out["reason"] = (f"the peak near its neighbours' shift is not clear (NCC {peak:.3g}, "
                         f"{ratio:.3g} times the next peak; needs {SHIFT_ANCHOR_MIN_RATIO:g})")
    elif i in (0, span - 1) or j in (0, span - 1):
        out["reason"] = (f"the best shift lies on the border of the search, "
                         f"{SHIFT_ANCHOR_REACH_PX} px from its neighbours' shift")
    elif np.isfinite(out["anchor_rigid"]) and out["anchor_rigid"] < SHIFT_ANCHOR_MIN_RIGID:
        out["reason"] = (f"the shift holds on {out['anchor_rigid']:.0%} of the readable parts "
                         f"of the field (needs {SHIFT_ANCHOR_MIN_RIGID:.0%}): the field is not "
                         "one rigid piece over the sequencing crops")
    else:
        out["accepted"] = True
    return out


def _block_mean(plane: np.ndarray, factor: int) -> np.ndarray:
    """``plane`` reduced by ``factor`` per axis (block mean, float32, edge rows dropped)."""
    height, width = (plane.shape[0] // factor) * factor, (plane.shape[1] // factor) * factor
    return (np.asarray(plane[:height, :width], np.float32)
            .reshape(height // factor, factor, width // factor, factor).mean(axis=(1, 3)))


def _shift_score(painting: np.ndarray, window: np.ndarray, covered: np.ndarray) -> Dict[str, float]:
    """The normalised cross-correlation of a painting plane and its sequencing window."""
    share = float(covered.mean()) if covered.size else 0.0
    if share < SHIFT_MIN_COVER:
        return {"ncc": float("nan"), "cover": share}
    first = painting[covered].astype(np.float64)
    second = window[covered].astype(np.float64)
    first -= first.mean()
    second -= second.mean()
    scale = float(np.sqrt((first * first).sum() * (second * second).sum()))
    return {"ncc": float((first * second).sum() / scale) if scale > 0 else float("nan"),
            "cover": share}


def check_painting_shift(index: pd.DataFrame, plate: str, well: str, site: int,
                         logged: tuple, *, painting_channel: str = "CorrDNA",
                         sbs_channel: str = "Cycle01_DAPI",
                         grid: Optional[Mapping[str, Any]] = None,
                         prior: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Check a site's logged painting-to-sequencing shift against the images (item 1229).

    PERISCOPE's 04Align failed on some sites and logged a shift near zero (on
    CP186F 39 of 488 sites, all edge sites). The check compares the painting
    nuclear plane with the sequencing nuclear plane under the shifted field,
    reduced by :data:`SHIFT_CHECK_DOWNSAMPLE`: on the site's own crop when the
    field covers at least :data:`SHIFT_MIN_COVER` of it, else on every crop
    under the field (:func:`well_window`):

    1. the logged shift is scored (normalised cross-correlation, NCC) and
       measured again by phase correlation against the site's own crop
       (:func:`spacr.ops_register.phase_correlate`);
    2. when the logged shift reaches :data:`SHIFT_MIN_NCC` it is used
       (``'logged'``), and its disagreement with the measurement is
       recorded (``disagree_px``; :data:`SHIFT_AGREE_PX` is agreement);
    3. otherwise the measured shift is scored; when it does not reach
       :data:`SHIFT_MIN_NCC` either, the field is measured against the 3 x 3
       crops around it (the whole footprint of any shift below one crop) and
       that shift is scored too. The best shift that reaches the NCC is used,
       refined at full resolution (``'measured'``);
    4. when no shift reaches the NCC and ``prior`` is given (the shift the
       site's checked neighbours give, item 1241), the field is searched
       within :data:`SHIFT_ANCHOR_REACH_PX` of it on band-passed, clipped
       planes, which a haze or a bright fibre in the sequencing crop does not
       outweigh (:func:`anchored_shift_search`). A clear peak that holds over
       the field is used (``'anchored'``);
    5. otherwise the site is refused (``'refused'``, with ``refused_reason``),
       never given the logged shift silently.

    The images decide, not the measurement alone: on CP186F W1 site 30 the
    logged shift is right (NCC 0.69) and a same-crop phase correlation is
    wrong (NCC 0.03).

    :param index: from :func:`cpg_cropped_index`, with the neighbouring crops.
    :param plate: the plate.
    :param well: ``Well1`` or ``W1``.
    :param site: the site.
    :param logged: the logged ``(dy, dx)``, as :func:`shift_image` takes it.
    :param painting_channel: the painting nuclear channel.
    :param sbs_channel: the sequencing nuclear channel.
    :param grid: from :func:`crop_grid`; None reads it from ``index``.
    :param prior: the ``(dy, dx)`` the site's checked neighbours give, for
        step 4; None (the default) refuses where step 3 finds nothing, as
        before item 1241.
    :returns: ``check`` (``'logged'``, ``'measured'``, ``'anchored'`` or
        ``'refused'``), ``dy``, ``dx`` (the shift to use; None when refused),
        ``measured_dy``/``measured_dx`` (the same-crop measurement),
        ``disagree_px``, ``ncc_logged``, ``ncc_used``, ``cover_used`` and
        ``crops`` (the crops the used shift overlaps, ``;``-joined). When
        step 4 ran, also ``prior_dy``/``prior_dx``, the fields of
        :func:`anchored_shift_search` from ``anchor_ncc`` on, and, when the
        site is still refused, ``refused_reason``.
    """
    from .ops_register import phase_correlate
    grid = dict(grid) if grid is not None else crop_grid(index, plate, well)
    factor = SHIFT_CHECK_DOWNSAMPLE
    full: Dict[int, Optional[np.ndarray]] = {}
    small: Dict[int, Optional[np.ndarray]] = {}

    def plane(number: int, channel: str) -> Optional[np.ndarray]:
        """One crop's plane as stored, or None when the index has none."""
        path = _site_rows(index, plate, well, number).get(channel)
        return read_plane(path) if path else None

    def sbs_full(number: int) -> Optional[np.ndarray]:
        """A crop's sequencing nuclear plane, read once."""
        if number not in full:
            full[number] = plane(number, sbs_channel)
        return full[number]

    def sbs_small(number: int) -> Optional[np.ndarray]:
        """A crop's reduced sequencing nuclear plane."""
        if number not in small:
            found = sbs_full(number)
            small[number] = None if found is None else _block_mean(found, factor)
        return small[number]

    painting = plane(int(site), painting_channel)
    if painting is None or sbs_full(int(site)) is None:
        raise ValueError(f"{plate} {well} site {site}: no {painting_channel} or {sbs_channel} "
                         "plane to check the painting shift against; refusing the site")
    reduced = _block_mean(painting, factor)
    coarse = {**grid, "pitch": (grid["pitch"][0] // factor, grid["pitch"][1] // factor)}

    def score(dy: int, dx: int) -> Dict[str, float]:
        """The NCC of the reduced painting plane at a full-resolution shift.

        Scored on the site's own crop when the shifted field covers enough of
        it, else on every crop under the field (whose own shifts differ by a
        few pixels, :func:`window_pieces`).
        """
        top, left = int(round(dy / factor)), int(round(dx / factor))
        window = well_window(coarse, site, top, left, *reduced.shape, sbs_small)
        covered = (window > 0) & (reduced > 0)
        own = covered & window_coverage(coarse, site, top, left, *reduced.shape, [int(site)])
        found = _shift_score(reduced, window, own)
        return found if np.isfinite(found["ncc"]) else _shift_score(reduced, window, covered)

    logged = (int(logged[0]), int(logged[1]))
    hint = (int(round(logged[0] / factor)), int(round(logged[1] / factor)))
    own = sbs_small(int(site))
    height, width = min(own.shape[0], reduced.shape[0]), min(own.shape[1], reduced.shape[1])
    same = phase_correlate(own[:height, :width], reduced[:height, :width], gpu=False,
                           precision="float32", expected=hint)
    measured = (int(same.dy) * factor, int(same.dx) * factor)
    disagree = max(abs(measured[0] - logged[0]), abs(measured[1] - logged[1]))
    scores = {logged: score(*logged)}
    out: Dict[str, Any] = {"measured_dy": measured[0], "measured_dx": measured[1],
                           "disagree_px": int(disagree), "ncc_logged": scores[logged]["ncc"]}

    def usable(shift) -> bool:
        """The shift reaches the NCC the check asks for."""
        return bool(np.isfinite(scores[shift]["ncc"]) and scores[shift]["ncc"] >= SHIFT_MIN_NCC)

    if usable(logged):
        chosen, check = logged, "logged"
    else:
        scores.setdefault(measured, score(*measured))
        if not any(usable(shift) for shift in scores):
            canvas = np.zeros((3 * reduced.shape[0], 3 * reduced.shape[1]), np.float32)
            canvas[reduced.shape[0]:2 * reduced.shape[0], reduced.shape[1]:2 * reduced.shape[1]] = reduced
            mosaic = well_window(coarse, site, -coarse["pitch"][0], -coarse["pitch"][1],
                                 *canvas.shape, sbs_small).astype(np.float32)
            wide = phase_correlate(mosaic, canvas, gpu=False, precision="float32",
                                   expected=hint)
            searched = (int(wide.dy) * factor, int(wide.dx) * factor)
            scores.setdefault(searched, score(*searched))
        ranked = sorted((s for s in scores if usable(s)), key=lambda s: -scores[s]["ncc"])
        if not ranked and prior is not None:
            chosen = _anchored_check(coarse, site, reduced, sbs_small, prior, out)
            check = "refused" if chosen is None else "anchored"
            if chosen is not None:
                scores.setdefault(chosen, score(*chosen))
        elif not ranked:
            chosen, check = None, "refused"
        elif ranked[0] == logged:
            chosen, check = logged, "logged"
        else:
            chosen, check = _refine_shift(grid, site, ranked[0], painting, sbs_full), "measured"
            scores.setdefault(chosen, score(*chosen))
            if not usable(chosen):
                chosen = ranked[0]
    out.update({"check": check, "dy": None if chosen is None else int(chosen[0]),
                "dx": None if chosen is None else int(chosen[1]),
                "ncc_used": float("nan") if chosen is None else scores[chosen]["ncc"],
                "cover_used": float("nan") if chosen is None else scores[chosen]["cover"],
                "crops": "" if chosen is None else ";".join(
                    str(e["site"]) for e in crop_overlaps(grid, site, chosen[0], chosen[1],
                                                          *painting.shape[:2]))})
    return out


def _anchored_check(coarse: Mapping[str, Any], site: int, reduced: np.ndarray,
                    read: Callable[[int], Optional[np.ndarray]], prior: Sequence[int],
                    out: Dict[str, Any]) -> Optional[tuple]:
    """Step 4 of :func:`check_painting_shift`: the anchored search around ``prior`` (item 1241).

    :param coarse: the crop grid at the reduced pitch.
    :param site: the site.
    :param reduced: the reduced painting nuclear plane.
    :param read: the reduced sequencing nuclear plane of a crop, or None.
    :param prior: the full-resolution ``(dy, dx)`` the neighbours give.
    :param out: the check's record, given the search's fields.
    :returns: the full-resolution shift, or None when the search refuses it.
    """
    factor = SHIFT_CHECK_DOWNSAMPLE
    reach = SHIFT_ANCHOR_REACH_PX // factor
    top, left = int(round(prior[0] / factor)), int(round(prior[1] / factor))
    mosaic = well_window(coarse, site, top - reach, left - reach,
                         reduced.shape[0] + 2 * reach, reduced.shape[1] + 2 * reach, read)
    found = anchored_shift_search(reduced, mosaic, reach, factor=factor)
    out.update({"prior_dy": int(prior[0]), "prior_dx": int(prior[1]),
                **{k: v for k, v in found.items() if k.startswith("anchor_")}})
    if not found["accepted"]:
        out["refused_reason"] = found["reason"]
        return None
    return top * factor + found["offset_dy"], left * factor + found["offset_dx"]


def _refine_shift(grid: Mapping[str, Any], site: int, coarse: tuple, painting: np.ndarray,
                  read: Callable[[int], Optional[np.ndarray]]) -> tuple:
    """A coarse shift refined at full resolution, within one reduction step of it (item 1229)."""
    from .ops_register import phase_correlate

    window = well_window(grid, site, coarse[0], coarse[1], *painting.shape[:2], read)
    reach = 2 * SHIFT_CHECK_DOWNSAMPLE
    found = phase_correlate(window.astype(np.float32), np.asarray(painting, np.float32),
                            gpu=False, precision="float32", tolerance=(reach, reach))
    if not found.accepted:
        return tuple(int(v) for v in coarse)
    return int(coarse[0]) + int(found.dy), int(coarse[1]) + int(found.dx)


def painting_to_sbs_shift(index: pd.DataFrame, plate: str, well: str, site: int, *,
                          cpg_root: str, source: str = "periscope_logged",
                          template: Optional[str] = None,
                          painting_channel: str = "CorrDNA",
                          sbs_channel: str = "Cycle01_DAPI",
                          check: bool = True,
                          grid: Optional[Mapping[str, Any]] = None,
                          prior: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The whole-pixel shift that moves one site's painting frame onto its sequencing frame.

    PERISCOPE's published painting crops are not in the sequencing frame: its
    9_Analysis module 04Align moves the painting channels onto
    ``Cycle01_DAPI`` at run time and logs the shift. Labels segmented on the
    painting crops must be moved by ``(dy, dx)`` (:func:`shift_image`) before
    sequencing reads are assigned to them.

    :param index: from :func:`cpg_cropped_index` (used by ``'register'``).
    :param plate: the plate.
    :param well: ``Well1`` or ``W1``.
    :param site: the site.
    :param cpg_root: the reader's root, to find PERISCOPE's tables.
    :param source: ``'periscope_logged'`` reads PERISCOPE's record
        (``(dy, dx) = -(Align_Yshift, Align_Xshift)_DAPI_Painting``);
        ``'register'`` phase-correlates ``painting_channel`` against
        ``sbs_channel`` (:func:`spacr.ops_register.phase_correlate`, CPU,
        float32).
    :param template: ``cpg_align_table`` (:func:`periscope_image_csv`).
    :param painting_channel: the painting nuclear channel for ``'register'``.
    :param sbs_channel: the sequencing nuclear channel for ``'register'``.
    :param check: under ``'periscope_logged'``, check the logged shift against
        the images (:func:`check_painting_shift`, item 1229) and use the
        measured shift where the logged one fails; False takes the record
        unchecked (``check`` ``'unchecked'``).
    :param grid: the well's crop grid (:func:`crop_grid`), for the check;
        None reads it from ``index``.
    :param prior: the shift the site's checked neighbours give, for the
        anchored search of the check (:func:`check_painting_shift`, item
        1241); None skips that search.
    :returns: ``dy``, ``dx``, ``source``, and ``logged_dy``/``logged_dx``,
        ``record`` (the Image.csv path) and the fields of
        :func:`check_painting_shift`, or ``peak_ratio``.
    :raises ValueError: for an unknown source, or a site without a record
        (``'periscope_logged'``), whose logged shift fails the check and no
        measured shift fits the images, or without an accepted registration
        (``'register'``). A site is never given a silent zero shift.
    """
    if source not in ALIGN_SOURCES:
        raise ValueError(f"cpg_align_source must be one of {list(ALIGN_SOURCES)}; "
                         f"got {source!r}")
    if source == "periscope_logged":
        path = periscope_image_csv(cpg_root, plate, well, site, template)
        logged = _logged_shift(path)
        found = {"dy": -logged["logged_dy"], "dx": -logged["logged_dx"],
                 "source": source, "record": path, **logged}
        if not check:
            return {**found, "check": "unchecked"}
        checked = check_painting_shift(index, plate, well, site, (found["dy"], found["dx"]),
                                       painting_channel=painting_channel,
                                       sbs_channel=sbs_channel, grid=grid, prior=prior)
        if checked["check"] == "refused":
            anchored = (f"; searched around its neighbours' shift ({checked['prior_dy']}, "
                        f"{checked['prior_dx']}): {checked['refused_reason']}"
                        if checked.get("refused_reason") else "")
            raise ValueError(
                f"{plate} {well} site {site}: the logged painting shift ({found['dy']}, "
                f"{found['dx']}) does not fit the images (NCC {checked['ncc_logged']:.3g}) and no "
                f"measured shift does{anchored}; refusing the site")
        return {**found, **checked}
    from .ops_register import phase_correlate

    painting = load_cpg_site(index, plate, well, site, phenotype_channels=[painting_channel],
                             parts=("phenotype",))["phenotype"][..., 0]
    sbs = load_cpg_site(index, plate, well, site, sbs_cycles=0, sbs_dapi=sbs_channel,
                        parts=("sbs",))["dapi"]
    found = phase_correlate(sbs, painting, gpu=False, precision="float32",
                            tolerance=(REGISTER_TOLERANCE_PX, REGISTER_TOLERANCE_PX))
    if not found.accepted:
        raise ValueError(f"{plate} {well} site {site}: the painting-to-sequencing "
                         f"registration was not accepted (peak ratio "
                         f"{found.peak_ratio:.3g}); refusing the site")
    return {"dy": int(found.dy), "dx": int(found.dx), "source": source,
            "peak_ratio": float(found.peak_ratio)}


def array_md5(array: np.ndarray) -> str:
    """The md5 of an array's bytes in C order.

    :param array: any array.
    :returns: the hex digest.
    """
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()


def cpg_settings(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """The pinned reader settings, with defaults filled in.

    :param settings: the OPS settings; read for ``cpg_root``, ``cpg_wells``,
        ``cpg_sites``, ``cpg_phenotype_channels``, ``cpg_sbs_cycles``,
        ``cpg_sbs_bases``, ``cpg_sbs_dapi``, ``cpg_sbs_resample``,
        ``cpg_missing`` and ``cpg_md5``.
    :returns: the same keys, normalised (lists of names, ints, lower-case
        choices).
    :raises ValueError: when ``cpg_root`` is empty.
    """
    root = settings.get("cpg_root")
    if not root:
        raise ValueError("ops_layout 'cpg_cropped' needs cpg_root: an "
                         "images_corrected_cropped folder or one <plate>_Well<N> folder")
    dapi = settings.get("cpg_sbs_dapi", "Cycle01_DAPI")
    return {
        "cpg_root": str(root),
        "cpg_wells": _names(settings.get("cpg_wells"), ()) or None,
        "cpg_sites": parse_sites(settings.get("cpg_sites")),
        "cpg_phenotype_channels": _names(settings.get("cpg_phenotype_channels"),
                                         DEFAULT_PHENOTYPE_CHANNELS),
        "cpg_sbs_cycles": int(settings.get("cpg_sbs_cycles", 12) or 0),
        "cpg_sbs_bases": [b.upper() for b in _names(settings.get("cpg_sbs_bases"),
                                                    DEFAULT_SBS_BASES)],
        "cpg_sbs_dapi": str(dapi) if dapi else None,
        "cpg_sbs_resample": str(settings.get("cpg_sbs_resample") or "none").lower(),
        "cpg_missing": str(settings.get("cpg_missing") or "error").lower(),
        "cpg_md5": bool(settings.get("cpg_md5", False)),
    }


def cpg_site_index(settings: Mapping[str, Any], *, md5: Optional[bool] = None
                   ) -> Dict[str, Any]:
    """Index, check and pin a cropped-site run's input.

    :param settings: the OPS settings (:func:`cpg_settings`).
    :param md5: overrides ``cpg_md5``.
    :returns: ``index`` (the complete sites), ``missing``,
        ``skipped``, ``channels`` (every expected channel, in order) and
        ``pinned`` (:func:`cpg_settings`).
    """
    from .ops_settings import ops_setting

    pinned = cpg_settings(settings)
    threads = int(ops_setting(settings, "ops_decode_read_threads") or 4)
    index = cpg_cropped_index(pinned["cpg_root"], wells=pinned["cpg_wells"], threads=threads,
                              sites=pinned["cpg_sites"],
                              md5=pinned["cpg_md5"] if md5 is None else md5)
    channels = expected_channels(pinned["cpg_phenotype_channels"],
                                 pinned["cpg_sbs_cycles"], pinned["cpg_sbs_bases"],
                                 pinned["cpg_sbs_dapi"])
    checked = check_cpg_complete(index, channels, missing=pinned["cpg_missing"])
    if pinned["cpg_missing"] == "skip_site":
        whole = None
        if pinned["cpg_sites"] is not None:
            every = cpg_cropped_index(pinned["cpg_root"], wells=pinned["cpg_wells"], headers=False,
                                      threads=threads)
            whole = check_cpg_complete(every, channels, missing="skip_site")["index"]
        checked = _drop_unusable_sites(checked, settings, pinned["cpg_root"], whole)
    return {**checked, "channels": channels, "pinned": pinned,
            "skipped_wells": list(index.attrs.get("skipped_wells", []))}


def _write_json(path: str, record: Mapping[str, Any]) -> None:
    """Write ``record`` as indented JSON through a ``.part`` rename."""
    _atomic_json(path, record, indent=1, sort_keys=False, default=str,
                 normalize=False, ensure_ascii=True, newline=False)


def merged_path(root: str, plate: str, well_id: str, site: int) -> str:
    """One site's ``merged/phenotype/<plate>/<well_id>/<site>.npz``.

    :param root: the run folder.
    :param plate: the plate.
    :param well_id: the normalised well id, for example ``W1``.
    :param site: the site.
    :returns: the path.
    """
    return os.path.join(_layout_merged_dir(root), "phenotype", str(plate), str(well_id),
                        f"{int(site)}.npz")


def _merge_site(task: Mapping[str, Any]) -> Dict[str, Any]:
    """Write one site's painting stack to ``merged/``; the ``cpg_merged`` worker."""
    loaded = load_cpg_site(task["index"], task["plate"], task["well"], task["site"],
                           phenotype_channels=task["channels"], parts=("phenotype",))
    stack = loaded["phenotype"]
    meta = {"plate": task["plate"], "well": task["well"], "well_id": task["well_id"],
            "site": int(task["site"]), "layout": "cpg_cropped",
            "channels": list(task["channels"]), "paths": loaded["paths"],
            "md5": {name: array_md5(stack[..., k])
                    for k, name in enumerate(task["channels"])},
            "spacr_version": task["version"]}
    os.makedirs(os.path.dirname(task["out_path"]), exist_ok=True)
    part = task["out_path"] + ".part.npz"
    np.savez_compressed(part, channels=np.moveaxis(stack, -1, 0),
                        meta=np.array(json.dumps(meta, default=str)))
    os.replace(part, task["out_path"])
    return {"site": int(task["site"]), "shape": list(stack.shape),
            "dtype": str(stack.dtype), "md5": meta["md5"]}


def _plate_layout(settings: Mapping[str, Any]) -> bool:
    """Whether the sites go to the plate store (items 1075, 1138): always, unless ``ops_ph_image_format='npz'``."""
    from .ops_field_store import writes_field_store

    return writes_field_store(settings)


def _cpg_plate_store(destination: str, plate: str, plates: Sequence[str]) -> str:
    """``<dst>/fov.ome.zarr`` for a one-plate run, else ``<dst>/<plate>/fov.ome.zarr``.

    One plate store holds one plate, so a run over several plates keeps one per plate.
    """
    from .ops_field_store import plate_store_path

    return plate_store_path(destination if len(plates) <= 1
                            else os.path.join(destination, str(plate)))


def _store_cpg_tables(destination: str, index: pd.DataFrame, missing: pd.DataFrame) -> None:
    """Write the index and the missing-file list to the run's store (item 1075).

    The tables ``ops_cpg_index`` and ``ops_cpg_missing`` go in the run's
    spaCR store (``<dst_root>/measurements``), one part per plate and well,
    through the OPS store writer; no ``cpg_index.csv`` or ``cpg_missing.csv``.
    """
    from .ops_store import _write_well
    from .ports import run_db_path

    db = run_db_path(destination)
    for table, frame in (("ops_cpg_index", index), ("ops_cpg_missing", missing)):
        if table == "ops_cpg_missing" and not len(frame):
            continue
        frame = frame.reset_index(drop=True)
        frame.attrs.pop("highest_site", None)
        for (plate, well), part in frame.groupby(["plate", "well"], sort=True):
            _write_well(db, table, part.reset_index(drop=True), str(plate), str(well))


def _merge_workers(settings: Mapping[str, Any], index: pd.DataFrame,
                   pinned: Mapping[str, Any], asked: int) -> int:
    """The site threads that fit in free RAM, at most ``asked``.

    One site holds one plane per phenotype channel; the first file gives the
    size of a plane. ``ram_guard=False`` keeps ``asked``.
    """
    from .resource_log import _array_file_nbytes, _guard_workers

    plane = _array_file_nbytes(index["path"].iloc[0]) if "path" in index and len(index) else 0
    planes = max(1, len(pinned.get("cpg_phenotype_channels") or ()))
    return max(1, int(_guard_workers("cpg_merged", asked, int(plane or 0) * planes,
                                     settings=settings)))


def _write_sites_to_store(destination: str, index: pd.DataFrame, pinned: Mapping[str, Any],
                          workers: int, version: str) -> Dict[str, Any]:
    """Write each complete site's painting stack to ``fov.ome.zarr`` (item 1075).

    The sites go through :class:`spacr.image_store.PlateWriter`, the only
    writer of the plate store; a committed field is not redone. Planes are
    read on ``workers`` threads and committed here, one at a time; at most
    ``workers`` sites are read ahead, so a slow disk cannot fill the RAM.
    """
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    from .image_store import PlateWriter

    channels = list(pinned["cpg_phenotype_channels"])
    sites = index[["plate", "well", "well_id", "site"]].drop_duplicates()
    plates = sorted({str(p) for p in sites["plate"]})
    writers: Dict[str, Any] = {}
    todo = []
    for row in sites.itertuples(index=False):
        plate = str(row.plate)
        if plate not in writers:
            writers[plate] = PlateWriter(
                destination, plate, channel_names=channels, shards=True,
                store_path=_cpg_plate_store(destination, plate, plates),
                attributes={"layout": "cpg_cropped"})
        if not writers[plate].committed(row.well_id, int(row.site)):
            todo.append((plate, row.well, row.well_id, int(row.site)))

    def load(task):
        """Read one site's phenotype channels; returns the task with what was loaded."""
        plate, well, well_id, site = task
        loaded = load_cpg_site(index, plate, well, site, phenotype_channels=channels,
                               parts=("phenotype",))
        return task, loaded

    def read_ahead(pool):
        """The loaded sites in order, at most ``workers`` waiting."""
        waiting = deque()
        for task in todo:
            if len(waiting) >= max(1, workers):
                yield waiting.popleft().result()
            waiting.append(pool.submit(load, task))
        while waiting:
            yield waiting.popleft().result()

    written = []
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for (plate, well, well_id, site), loaded in read_ahead(pool):
            stack = loaded["phenotype"]
            md5 = {name: array_md5(stack[..., k]) for k, name in enumerate(channels)}
            writers[plate].write_field(
                well_id, site, np.moveaxis(stack, -1, 0),
                record={"layout": "cpg_cropped", "plate": plate, "well": well,
                        "channels": channels, "md5": md5, "paths": loaded["paths"],
                        "spacr_version": version})
            written.append({"site": site, "shape": list(stack.shape),
                            "dtype": str(stack.dtype), "md5": md5})
    return {"written": len(written), "resumed": int(len(sites) - len(todo)),
            "sites": written,
            "stores": [str(writers[p].path) for p in sorted(writers)]}


def run_cpg_phases(settings: Mapping[str, Any], phases: Sequence[str] = CPG_PHASES,
                   report: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Index a cropped-site tree and write its sites to ``merged/`` (item 919).

    ``cpg_index`` builds the index from the paths, checks every site has every
    pinned channel and cycle, and writes ``<dst_root>/cpg_index.csv`` (one row
    per file, with ``md5`` when ``cpg_md5`` is on) and
    ``<dst_root>/cpg_channels.json`` (the pinned channel and base order and
    every other reader setting). ``cpg_merged`` writes each complete site's
    painting channels, stacked in the pinned order and exactly as stored, to
    ``<dst_root>/merged/phenotype/<plate>/<well_id>/<site>.npz`` (``channels``
    as ``(C, Y, X)`` and a JSON ``meta`` with each plane's md5); masks are
    added by the segmentation items. A site whose file exists is not redone.
    The sequencing stack is not copied: the decode reads it from the index.

    Since item 1138 (``ops_ph_store_layout`` retired; item 1075 made it
    opt-in) the sites are written, unless ``ops_ph_image_format='npz'`` asks
    for the files above, through
    :class:`spacr.image_store.PlateWriter` to ``<dst_root>/fov.ome.zarr`` (one
    store per plate under ``<dst_root>/<plate>/`` when the run has several)
    and the index and missing-file list go to the run's store as the tables
    ``ops_cpg_index`` and ``ops_cpg_missing``; ``result["index"]`` is then None.

    :param settings: the OPS settings: ``dst_root`` (required), the
        ``cpg_*`` reader settings (:func:`cpg_settings`) and ``n_workers``.
    :param phases: ``"cpg_index"``, ``"cpg_merged"`` or both.
    :param report: called with progress lines.
    :returns: ``{"index": path, "channels_record": path, "files", "sites",
        "skipped", "merged": {...}}``.
    :raises ValueError: without ``dst_root``, for an incomplete well under
        ``cpg_missing='error'``, or for an unknown phase.
    """
    from concurrent.futures import ThreadPoolExecutor

    from . import __version__
    from .resource_log import _say_workers
    from .tabular import write_table

    say = report or (lambda text: None)
    unknown = [phase for phase in phases if phase not in CPG_PHASES]
    if unknown:
        raise ValueError(f"unknown cropped-site phases {unknown}")
    destination = settings.get("dst_root")
    if not destination:
        raise ValueError("the cropped-site phases need dst_root")
    destination = str(destination)
    os.makedirs(destination, exist_ok=True)
    started = time.perf_counter()
    built = cpg_site_index(settings)
    index, pinned = built["index"], built["pinned"]
    result: Dict[str, Any] = {
        "index": os.path.join(destination, "cpg_index.csv"),
        "channels_record": os.path.join(destination, "cpg_channels.json"),
        "files": int(len(index)),
        "sites": int(index[["plate", "well", "site"]].drop_duplicates().shape[0]),
        "skipped": [list(s) for s in built["skipped"]],
        "skipped_wells": list(built["skipped_wells"])}
    plate_layout = _plate_layout(settings)
    if "cpg_index" in phases:
        if plate_layout:
            _store_cpg_tables(destination, index, built["missing"])
            result["index"] = None
            result["index_tables"] = ["ops_cpg_index"] + (
                ["ops_cpg_missing"] if len(built["missing"]) else [])
        else:
            write_table(index, result["index"], canonicalise=False)
            if len(built["missing"]):
                write_table(built["missing"], os.path.join(destination, "cpg_missing.csv"),
                            canonicalise=False)
        _write_json(result["channels_record"], {
            "layout": "cpg_cropped", "phenotype_channels": pinned["cpg_phenotype_channels"],
            "sbs_cycles": pinned["cpg_sbs_cycles"], "sbs_bases": pinned["cpg_sbs_bases"],
            "sbs_dapi": pinned["cpg_sbs_dapi"], "sbs_resample": pinned["cpg_sbs_resample"],
            "missing": pinned["cpg_missing"], "md5": pinned["cpg_md5"],
            "registration": ("none: planes are stacked as stored; the painting planes "
                             "stay in their own frame (painting_to_sbs_shift)"),
            "stacking_order": built["channels"], "settings": pinned,
            "skipped_wells": built["skipped_wells"],
            "spacr_version": __version__})
        say(f"cpg_index: {result['files']} files, {result['sites']} sites")
    if "cpg_merged" in phases and plate_layout:
        asked = max(1, int(settings.get("n_workers") or 1))
        workers = _merge_workers(settings, index, pinned, asked)
        _say_workers("cpg_merged", asked, workers, "less free RAM")
        result["merged"] = _write_sites_to_store(destination, index, pinned, workers,
                                                 __version__)
        say(f"cpg_merged: {result['merged']['written']} sites written to the plate store")
    elif "cpg_merged" in phases:
        sites = index[["plate", "well", "well_id", "site"]].drop_duplicates()
        tasks = []
        for row in sites.itertuples(index=False):
            out_path = merged_path(destination, row.plate, row.well_id, row.site)
            if os.path.isfile(out_path):
                continue
            tasks.append({"index": index, "plate": row.plate, "well": row.well,
                          "well_id": row.well_id, "site": int(row.site),
                          "channels": pinned["cpg_phenotype_channels"],
                          "out_path": out_path, "version": __version__})
        os.makedirs(_layout_merged_dir(destination), exist_ok=True)
        _write_json(os.path.join(_layout_merged_dir(destination), "LAYOUT.json"), {
            "layout": "ops_merged_v1", "source": "cpg_cropped",
            "channels": pinned["cpg_phenotype_channels"], "masks": [],
            "dtype": "as stored", "axes": "CYX"})
        asked = max(1, int(settings.get("n_workers") or 1))
        workers = _merge_workers(settings, index, pinned, min(asked, len(tasks) or 1))
        _say_workers("cpg_merged", asked, workers, "fewer sites to write or less free RAM")
        if workers == 1:
            written = [_merge_site(task) for task in tasks]
        else:
            with ThreadPoolExecutor(workers) as pool:
                written = list(pool.map(_merge_site, tasks))
        result["merged"] = {"written": len(written), "resumed": int(len(sites) - len(tasks)),
                            "sites": written}
        say(f"cpg_merged: {len(written)} sites written")
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result
