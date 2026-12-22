"""The decode field cache as a store artifact (item 1079).

One field's evidence (:func:`spacr.ops_decode.save_field_cache`) used to be a
``<well>/decode_cache/site<NNNN>.npz`` working file. It now lives in one zarr v3
group per run, ``<dst_root>/decode_cache.zarr/<well>/site<NNNN>/<array>``, with
every array's dtype and shape unchanged. A field is written to a temporary group and
renamed into place, so a field is either absent or complete; its ``zarr.json``
records the array names (the ledger of the field).

The cache is addressed by the same ``<well>/decode_cache/site<NNNN>.npz`` path as
before, now only a name: every writer calls :func:`save_field_arrays` and every reader
:func:`load_field_cache`. Older ``.npz`` caches are still read (when a field has no
store entry) and are never written unless ``legacy_npz`` is asked for.
"""
from __future__ import annotations

import os
import re
import shutil
from collections.abc import Mapping
from typing import Dict, Iterator, List, Mapping as MappingT, Optional, Sequence, Tuple

import numpy as np

CACHE_STORE = "decode_cache.zarr"
_SITE = re.compile(r"^site(\d{4,})$")


def cache_location(folder: str) -> Tuple[str, str]:
    """Where a cache folder keeps its fields in the store.

    :param folder: ``<dst_root>/<well>/decode_cache``, the same under the
        ``v2`` per-well folder ``<dst_root>/measurements/wells/<well>``, or
        any folder.
    :returns: ``(store root, group path)``: ``<dst_root>/decode_cache.zarr``
        (``<dst_root>/cache/decode.zarr`` in ``v2``) and the well, or
        ``<folder>/decode_cache.zarr`` and ``''`` for any other folder.
    """
    folder = os.path.abspath(folder)
    if os.path.basename(folder) == "decode_cache":
        from .project_layout import MEASUREMENTS, WELLS, Layout

        well_dir = os.path.dirname(folder)
        project = os.path.dirname(well_dir)
        if (os.path.basename(project) == WELLS
                and os.path.basename(os.path.dirname(project)) == MEASUREMENTS):
            nested = Layout.of(os.path.dirname(os.path.dirname(project)))
            if nested.is_v2:
                return nested.decode_cache(), os.path.basename(well_dir)
        layout = Layout.of(project)
        if layout.is_v2:
            return layout.decode_cache(), os.path.basename(well_dir)
        return os.path.join(os.path.dirname(well_dir), CACHE_STORE), os.path.basename(well_dir)
    return os.path.join(folder, CACHE_STORE), ""


def _group_dir(folder: str) -> str:
    """The cache directory for fields of ``folder``."""
    root, group = cache_location(folder)
    return os.path.join(root, group) if group else root


def _field_dir(path: str) -> str:
    """The store directory of the field whose legacy cache file is ``path``."""
    return os.path.join(_group_dir(os.path.dirname(path)), os.path.basename(path)[:-4])


def _stored(path: str) -> bool:
    """Whether the field cache of ``path`` is in the store."""
    return os.path.isfile(os.path.join(_field_dir(path), "zarr.json"))


def field_cache_exists(path: Optional[str]) -> bool:
    """Whether a field cache is in the store or a legacy ``.npz``.

    :param path: the legacy ``.npz`` path of the field cache, or None.
    """
    return bool(path) and (_stored(str(path)) or os.path.isfile(str(path)))


def cache_folder_exists(folder: str) -> bool:
    """Whether a cache folder holds a store group or a legacy folder.

    :param folder: the cache folder.
    """
    return os.path.isdir(_group_dir(folder)) or os.path.isdir(folder)


def cache_source(folder: str) -> str:
    """The location a cache folder is read from: the store group when it exists, else the folder.

    :param folder: the cache folder.
    """
    group = _group_dir(folder)
    return group if os.path.isdir(group) else os.path.abspath(folder)


def field_cache_sites(folder: str) -> List[int]:
    """The sites a cache folder holds, in order (store and legacy ``.npz``).

    :param folder: the cache folder.
    """
    sites = set()
    group = _group_dir(folder)
    if os.path.isdir(group):
        for name in os.listdir(group):
            match = _SITE.match(name)
            if match and os.path.isfile(os.path.join(group, name, "zarr.json")):
                sites.add(int(match.group(1)))
    if os.path.isdir(folder):
        sites.update(int(n[4:-4]) for n in os.listdir(folder)
                     if n.startswith("site") and n.endswith(".npz") and n[4:-4].isdigit())
    return sorted(sites)


class FieldCache(Mapping):
    """One stored field's arrays, read lazily; ``.files`` and ``with`` as an ``NpzFile``.

    :param path: the legacy cache path of the field; its store directory is read.
    """

    def __init__(self, path: str):
        """Open the stored field cache of ``path`` read only."""
        from .image_store import open_zarr_group

        self._group = open_zarr_group(_field_dir(path), mode="r")
        self.files = sorted(self._group.array_keys())

    def __getitem__(self, key: str) -> np.ndarray:
        """One cached array, read in full."""
        if key not in self.files:
            raise KeyError(key)
        out = np.asarray(self._group[key][...])
        if out.dtype == object:
            out = out.astype(str)
        return out

    def __iter__(self) -> Iterator[str]:
        """The names of the cached arrays."""
        return iter(self.files)

    def __len__(self) -> int:
        """How many arrays are cached."""
        return len(self.files)

    def close(self) -> None:
        """Nothing is held open."""

    def __enter__(self) -> "FieldCache":
        """The cache itself, like an opened ``.npz``."""
        return self

    def __exit__(self, *exc) -> None:
        """Nothing to close."""
        return None


def load_field_cache(path: str):
    """One field cache: the store first, a legacy ``.npz`` otherwise (read only).

    :param path: ``<well>/decode_cache/site<NNNN>.npz``.
    :returns: a :class:`FieldCache` or a :class:`numpy.lib.npyio.NpzFile`; both give
        ``.files``, ``[key]``, ``in`` and ``with``.
    :raises FileNotFoundError: when the field is in neither.
    """
    path = str(path)
    if _stored(path):
        return FieldCache(path)
    if os.path.isfile(path):
        return np.load(path)
    raise FileNotFoundError(f"no field cache {path} (store {_field_dir(path)})")


def _open_cache_folder(folder: str) -> None:
    """Create the store groups a cache folder's fields go into, where they are absent.

    Call it before several processes write fields of one folder at the same
    time, so that none of them creates the groups (item 1224).

    :param folder: the well cache folder.
    """
    from .image_store import open_zarr_group

    group_dir = _group_dir(folder)
    os.makedirs(group_dir, exist_ok=True)
    for level in {cache_location(folder)[0], group_dir}:
        if not os.path.isfile(os.path.join(level, "zarr.json")):
            open_zarr_group(level, mode="a", zarr_format=3)


def save_field_arrays(folder: str, site: int, arrays: MappingT[str, np.ndarray],
                      legacy_npz: bool = False) -> str:
    """Write one field into the store, atomically (the only writer).

    :param folder: the well cache folder.
    :param site: the site.
    :param arrays: name -> array, stored with its dtype and shape.
    :param legacy_npz: also write the old ``site<NNNN>.npz`` (off by default).
    :returns: the path naming the field (:func:`load_field_cache` takes it).
    """
    from .image_store import open_zarr_group

    path = os.path.join(folder, f"site{int(site):04d}.npz")
    final = _field_dir(path)
    group_dir = os.path.dirname(final)
    _open_cache_folder(folder)
    tmp = os.path.join(group_dir, f".tmp_{os.path.basename(final)}_{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    stored = {key: np.asarray(value) for key, value in arrays.items()}
    field = open_zarr_group(tmp, mode="w", zarr_format=3)
    for key, value in stored.items():
        array = field.create_array(key, shape=value.shape, dtype=value.dtype,
                                   chunks=tuple(max(1, n) for n in value.shape))
        array[...] = value
    field.attrs.update({"site": int(site), "arrays": sorted(stored)})
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    if legacy_npz:
        os.makedirs(folder, exist_ok=True)
        np.savez_compressed(path, **stored)
    return path
