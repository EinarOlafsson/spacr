"""Run infrastructure of the OPS phenotype path at plate scale (item 872, alpha).

The large Funk et al. 2022 phenotype run (plates LaC024A-D, about 1,280
fields of 2,960 px per well) found engineering limits that the phase code in
:mod:`spacr.ops_engine` alone does not address. This module holds the parts
that are not phases themselves:

* :class:`FieldStager` reads raw phenotype fields from network storage ahead
  of the run with a few threads, keeps only each field's maximum projection
  on local disk, and deletes it once the field is done, so each raw file is
  read once and local space stays bounded (B2);
* :func:`compare_tables` is the GPU-against-CPU self-check of one measured
  field (B7);
* :func:`archive_well`, :func:`archived_well` and :func:`mark_plate_done`
  copy a finished well to archive storage, verify the copy by size and MD5
  and write the ``WELL_DONE`` / ``PLATE_DONE`` markers a resumed run starts
  from (B9);
* :func:`crop_index` and :func:`stream_crops` read native crop pools or the
  legacy sharded store, shuffled within and between pools or shards, as a
  training loader does (WebDataset style; Aizman et al. 2019,
  arXiv:2001.01858) (B16);
* :func:`integer_cell_key` is the integer join key of the measurement
  tables (B17);
* :func:`stress_rows` measures a finished run's store the way the reference
  stress test did and :func:`write_stress_report` writes
  ``results/ops_stress/stress_test.csv`` (B20).
* :func:`refill_fields` runs some fields of a finished well again with the
  settings and code the run recorded, ``spacr ops refill-fields`` (item 1143d,
  see its docstring).
* :func:`revote_genotypes` calls the genotypes of finished wells again from
  their stored field caches and replaces the genotype only, ``spacr ops
  revote-genotypes`` (item 1272).

Every function is deterministic for the same inputs except the timings the
stress report records, which depend on the machine.
"""
from __future__ import annotations

import io
import json
import os
import random
import shutil
import tarfile
import tempfile
import threading
import time
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from .project_layout import well_dir as _well_dir
from .project_layout import classic_dir as _layout_dir
from .project_layout import run_file as _run_file
from .project_layout import reports_dir as _reports_dir

from .checkpoint import file_hash


#: The archive verification modes ``ops_archive_verify`` may name.
ARCHIVE_VERIFY_MODES = ("md5", "size")

#: The marker a verified well copy leaves in its archive folder.
WELL_DONE = "WELL_DONE"

#: The marker a plate's archive folder gets once every well run is copied.
PLATE_DONE = "PLATE_DONE"

#: The columns of the reference stress test (Funk plate A run,
#: ``stress_test.csv``), in its order. Columns the spaCR store has no
#: counterpart for (the one-PNG-per-cell layout) stay empty.
STRESS_COLUMNS = (
    "level", "plate", "well", "fields", "cells", "linked", "wall_s",
    "seg_s_per_field_median", "measure_s_per_field_median", "png_crops",
    "png_s_per_field_median", "png_write_s_per_field_median",
    "npz_sample_crops", "nas_well_bytes", "files_in_well_dir", "png_bytes",
    "nas_size_walk_s_excluding_png", "measure_rows", "measure_write_s",
    "measure_rows_per_s", "png_mover_wait_s", "png_rows", "png_list_write_s",
    "png_list_rows_per_s", "index_build_s", "db_bytes", "query_one_field_s",
    "query_one_field_rows", "query_one_gene_s", "query_one_gene_rows",
    "query_one_gene", "query_join3_s", "query_join3_rows",
    "query_whole_well_s", "query_whole_well_rows", "png_random_read_n",
    "png_random_read_per_s", "png_random_read_MB_per_s", "png_dir_list_s",
    "png_dir_files", "png_dir_bytes_est", "peak_rss_gb_driver",
    "db_copy_to_nas_s", "tar_shards", "tar_crops", "tar_random_read_n",
    "tar_random_read_per_s", "tar_random_read_MB_per_s", "png_deferred",
    "nas_plate_bytes", "nas_plate_files", "nas_walk_s", "aggregate_s",
    "aggregate_peak_rss_gb", "cells_typed", "nas_du_s", "nas_find_s",
    "cells_segmented")


class FieldStager:
    """Stage raw phenotype fields ahead of the run, a bounded number at a time.

    :param folder: the local staging folder; created when missing. None
        keeps each staged stack in memory instead (item 1069): the read-ahead
        of ``ph_segment`` without a staging folder, where :meth:`load` hands
        back the array itself and :meth:`release` drops it.
    :param sites: the sites to stage, in the order the run uses them.
    :param read: ``read(site) -> (stack or None, unreadable)``; called once
        per site in a staging thread. ``stack`` is what is kept (the field's
        maximum projection), ``unreadable`` a list of ``(path, reason)``.
    :param ahead: the most fields staged and not yet released at once.
    :param threads: how many fields are read at once.

    A field is read only after a slot is free, and its slot is freed only by
    :meth:`release`, which deletes the local copy, so at most ``ahead``
    copies are ever on disk. :attr:`peak_files` and :attr:`peak_bytes`
    record the most there were.
    """

    def __init__(self, folder: str, sites: Sequence[int],
                 read: Callable[[int], Tuple[Optional[np.ndarray], list]], *,
                 ahead: int = 48, threads: int = 4) -> None:
        """Start staging ``sites`` into ``folder``."""
        self.folder = None if folder is None else str(folder)
        if self.folder is not None:
            os.makedirs(self.folder, exist_ok=True)
        self._kept: Dict[int, np.ndarray] = {}
        self.ahead = max(1, int(ahead))
        self.peak_files = 0
        self.peak_bytes = 0
        self._read = read
        self._slots = threading.Semaphore(self.ahead)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sites = [int(s) for s in sites]
        self._ready = {s: threading.Event() for s in self._sites}
        self._futures: Dict[int, Future] = {}
        self._held: Dict[int, int] = {}
        self._released: set = set()
        self._pool = ThreadPoolExecutor(max(1, int(threads)))
        self._feeder = threading.Thread(target=self._feed, daemon=True)
        self._feeder.start()

    def _path(self, site: int) -> Optional[str]:
        """Where one staged field is kept; None when kept in memory."""
        if self.folder is None:
            return None
        return os.path.join(self.folder, f"site-{int(site)}.npy")

    def _feed(self) -> None:
        """Submit each site once a slot is free, in order."""
        for site in self._sites:
            while not self._slots.acquire(timeout=0.05):
                if self._stop.is_set():
                    return
            if self._stop.is_set():
                self._slots.release()
                return
            self._futures[site] = self._pool.submit(self._stage, site)
            self._ready[site].set()

    def _stage(self, site: int) -> Tuple[Optional[str], list]:
        """Read one field and keep its stack locally."""
        try:
            stack, unreadable = self._read(site)
        except BaseException:
            self._free(site, None)
            raise
        if stack is None:
            self._free(site, None)
            return None, list(unreadable)
        if self.folder is None:
            with self._lock:
                if site in self._released:
                    return None, list(unreadable)
                self._kept[site] = stack
                self._held[site] = int(stack.nbytes)
                self.peak_files = max(self.peak_files, len(self._held))
                self.peak_bytes = max(self.peak_bytes, sum(self._held.values()))
            return f"memory:{int(site)}", list(unreadable)
        path = self._path(site)
        part = os.path.join(self.folder, f"site-{int(site)}.part.npy")
        np.save(part, np.ascontiguousarray(stack))
        os.replace(part, path)
        size = os.path.getsize(path)
        with self._lock:
            self._held[site] = size
            self.peak_files = max(self.peak_files, len(self._held))
            self.peak_bytes = max(self.peak_bytes, sum(self._held.values()))
        return path, list(unreadable)

    def _free(self, site: int, path: Optional[str]) -> None:
        """Delete one staged copy and free its slot, once."""
        with self._lock:
            if site in self._released:
                return
            self._released.add(site)
            self._held.pop(site, None)
            self._kept.pop(site, None)
        if path and os.path.isfile(path):
            os.remove(path)
        self._slots.release()

    def path(self, site: int) -> Tuple[Optional[str], list]:
        """Wait for one field to be staged.

        :param site: the site.
        :returns: ``(local path or None, unreadable)``; None when the field
            could not be read, in which case its slot is already free.
        :raises ValueError: if the field is not in this staging queue.
        """
        from .qt.i18n import tr

        key = int(site)
        ready = self._ready.get(key)
        if ready is None:
            raise ValueError(tr("Phenotype field {site} is not in the staging queue; "
                                "request a field scheduled for this run.", site=key))
        ready.wait()
        return self._futures[key].result()

    def load(self, site: int, mmap: bool = False) -> Tuple[Optional[np.ndarray], list]:
        """One staged field's stack.

        :param site: the site.
        :param mmap: map the staged copy copy-on-write instead of reading it
            into memory, so its pages are file cache the system can drop and
            reread, and a write changes only this process's copy; the values
            are the same. The mapping stays valid after :meth:`release`
            deletes the file on POSIX systems, not on Windows.
        :returns: ``(stack or None, unreadable)``.
        """
        path, unreadable = self.path(site)
        if not path:
            return None, unreadable
        if self.folder is None:
            with self._lock:
                return self._kept.get(int(site)), unreadable
        return np.load(path, mmap_mode="c" if mmap else None), unreadable

    def release(self, site: int) -> None:
        """Delete one field's local copy; the next field may be staged.

        :param site: the site; releasing it twice does nothing.
        """
        self._free(int(site), self._path(site))

    def close(self) -> None:
        """Stop staging and delete every copy not yet released."""
        self._stop.set()
        self._feeder.join()
        self._pool.shutdown(wait=True)
        for site in list(self._futures):
            self.release(site)


def compare_tables(test, reference, *, rtol: float = 1e-4,
                   keys: Sequence[str] = ("site", "label")) -> Dict[str, Any]:
    """Which numeric columns of two measurement tables of one field differ.

    :param test: the table under test (the GPU measurement).
    :param reference: the reference table (the CPU measurement).
    :param rtol: the relative tolerance; values agree when
        ``abs(a - b) <= rtol * abs(b)`` or both are NaN.
    :param keys: the columns the rows are matched on.
    :returns: ``rows``, ``columns`` (how many numeric columns were
        compared), ``outside`` (one entry per column outside ``rtol``: its
        name, the largest relative difference and how many rows differ),
        ``only_in_test`` and ``only_in_reference``.
    """
    import pandas as pd

    keys = [k for k in keys if k in test.columns and k in reference.columns]
    if keys:
        merged = pd.merge(test, reference, on=keys, how="inner",
                          suffixes=("__test", "__reference"))
    else:
        merged = pd.concat([test.add_suffix("__test"),
                            reference.add_suffix("__reference")], axis=1)
    shared = [c for c in test.columns if c in reference.columns and c not in keys
              and pd.api.types.is_numeric_dtype(test[c])
              and pd.api.types.is_numeric_dtype(reference[c])]
    outside = []
    for column in shared:
        a = merged[f"{column}__test"].to_numpy(float)
        b = merged[f"{column}__reference"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(both_nan, 0.0, np.abs(a - b) / np.abs(b))
        relative = np.where((a == b) | both_nan, 0.0, relative)
        relative = np.where(np.isnan(relative), np.inf, relative)
        bad = relative > rtol
        if bad.any():
            outside.append({"column": column,
                            "max_relative": float(np.max(relative)),
                            "rows_outside": int(bad.sum())})
    return {"rows": int(len(merged)), "columns": len(shared), "rtol": rtol,
            "outside": outside,
            "only_in_test": sorted(set(test.columns) - set(reference.columns)),
            "only_in_reference": sorted(set(reference.columns)
                                        - set(test.columns))}


def file_md5(path: Any, chunk: int = 1 << 22) -> str:
    """Deprecated alias of :func:`spacr.checkpoint.file_hash` with ``algo="md5"``.

    Kept for one release; call ``file_hash(path, "md5")`` instead.

    :param path: the file.
    :param chunk: bytes read at a time.
    :returns: the hex md5 digest.
    """
    warnings.warn("spacr.ops_run_infra.file_md5 is deprecated; use spacr.checkpoint.file_hash(path, 'md5')",
                  DeprecationWarning, stacklevel=2)
    return file_hash(path, "md5", chunk)


def well_outputs(destination: str, well: str) -> List[str]:
    """The files one well's run wrote, relative to the run folder.

    This is what :func:`archive_well` copies when a well is moved, so a
    moved well keeps everything an audit of it reads (item 1230):

    * the rescue links: ``ops_cross_field_<well>.parquet`` (one row per
      copy, with ``owner_status`` and, for a rescued cell,
      ``rescue_source_field``, ``rescue_source_label``,
      ``rescue_clipped_fraction``, ``rescue_unclipped`` and
      ``rescue_biased``) and ``ops_phenotype_rescued_<well>.parquet`` (the
      rescued cells' features with the same provenance,
      :data:`spacr.ops_engine._PH_OWNER_PROVENANCE`). The ownership table
      is the natural home: the store merge links and cell tables take
      their provenance from it;
    * the geometry of a field-overlap test without the store: the field
      placements (``ops_field_placements_<well>.parquet``: each field's
      transform and image shape, so its rectangle in well coordinates is
      rebuilt), the copy edges
      (``ops_cross_field_edges_<well>.parquet``) and the stitched-frame
      centroid of every copy (``well_y``, ``well_x`` of the ownership
      table).

    In a ``v1`` project those tables sit in the run folder itself; in a
    ``v2`` project in ``measurements/run/`` (exports in ``reports/ops/``,
    :meth:`spacr.project_layout.Layout.run_file`). Both places are listed.

    :param destination: the run folder (``dst_root``).
    :param well: the well name.
    :returns: every file under the well folder
        (:func:`spacr.project_layout.well_dir`) and every file named
        ``*_<well>.<ext>`` in the run folder and, in ``v2``, in its run-file
        folders, sorted; partial files (``.part``) are left out.
    """
    from .project_layout import Layout, MEASUREMENTS, REPORTS, RUN_FOLDER

    found: List[str] = []
    folder = _well_dir(destination, str(well))
    if os.path.isdir(folder):
        for here, _folders, files in os.walk(folder):
            for name in files:
                if ".part" in name:
                    continue
                found.append(os.path.relpath(os.path.join(here, name),
                                             destination))
    suffix = f"_{well}."
    places = [destination]
    if os.path.isdir(destination) and Layout.of(destination).is_v2:
        places += [os.path.join(destination, MEASUREMENTS, RUN_FOLDER),
                   os.path.join(destination, REPORTS, "ops")]
    for place in places:
        if not os.path.isdir(place):
            continue
        for name in os.listdir(place):
            path = os.path.join(place, name)
            if (os.path.isfile(path) and suffix in name and ".part" not in name
                    and name.rsplit(".", 1)[0].endswith(f"_{well}")):
                found.append(os.path.relpath(path, destination))
    return sorted(set(found))


def _copy_verified(source: str, target: str, verify: str,
                   expected: Mapping[str, Any]) -> bool:
    """Copy one file and check the copy against ``expected``."""
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    part = target + ".part"
    shutil.copyfile(source, part)
    os.replace(part, target)
    return _matches(target, verify, expected)


def _matches(path: str, verify: str, expected: Mapping[str, Any]) -> bool:
    """Whether one archived file has the size, and MD5, recorded for it."""
    if not os.path.isfile(path) or os.path.getsize(path) != expected["size"]:
        return False
    return verify != "md5" or file_hash(path, "md5") == expected["md5"]


def _marker_path(archive_root: str, plate: str, well: str) -> str:
    """Where one well's ``WELL_DONE`` marker is."""
    return os.path.join(archive_root, str(plate), str(well), WELL_DONE)


def archive_well(destination: str, archive_root: str, plate: str, well: str, *,
                 phases: Sequence[str], verify: str = "md5",
                 delete_local: bool = False, report: Optional[Mapping] = None,
                 copy: Optional[Callable[[str, str, str, Mapping], bool]] = None
                 ) -> Dict[str, Any]:
    """Copy one finished well to archive storage, verify it, mark it done.

    :param destination: the run folder.
    :param archive_root: the archive folder; the well goes to
        ``<archive_root>/<plate>/`` at the same relative paths.
    :param plate: the plate name.
    :param well: the well name.
    :param phases: the per-well phases the run did; recorded in the marker.
    :param verify: ``"md5"`` compares size and MD5 of every copy with the
        local file, ``"size"`` the size only.
    :param delete_local: delete the local files once every copy is verified
        and the marker is written.
    :param report: the well's run report, kept in the marker.
    :param copy: the copy-and-verify function, for tests; the default copies
        through a ``.part`` file.
    :returns: ``files``, ``bytes``, ``recopied`` (files whose first copy
        failed its check), ``marker`` and ``deleted_local``.
    :raises OSError: when a file's copy fails its check twice. Nothing local
        is deleted then, and no marker is written.
    """
    from .qt.i18n import tr

    if verify not in ARCHIVE_VERIFY_MODES:
        raise ValueError(tr("ops_archive_verify must be md5 or size; got "
                            "{value}", value=verify))
    copy = copy or _copy_verified
    target_root = os.path.join(archive_root, str(plate))
    manifest = []
    recopied = []
    for relative in well_outputs(destination, well):
        source = os.path.join(destination, relative)
        expected = {"path": relative, "size": os.path.getsize(source),
                    "md5": file_hash(source, "md5") if verify == "md5" else None}
        target = os.path.join(target_root, relative)
        if not copy(source, target, verify, expected):
            recopied.append(relative)
            if not copy(source, target, verify, expected):
                raise OSError(tr(
                    "the archive copy of {path} at {target} does not match "
                    "the local file after two copies", path=source,
                    target=target))
        manifest.append(expected)
    marker = _marker_path(archive_root, plate, well)
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    with open(marker + ".part", "w", encoding="utf-8") as handle:
        json.dump({"plate": str(plate), "well": str(well),
                   "phases": sorted(set(phases)), "verify": verify,
                   "files": manifest, "report": dict(report or {}),
                   "written": time.strftime("%Y-%m-%dT%H:%M:%S")},
                  handle, indent=1, default=str)
    os.replace(marker + ".part", marker)
    deleted = 0
    if delete_local:
        for entry in manifest:
            os.remove(os.path.join(destination, entry["path"]))
            deleted += 1
        folder = _well_dir(destination, str(well))
        for here, _folders, _files in sorted(os.walk(folder), reverse=True):
            if not os.listdir(here):
                os.rmdir(here)
    return {"files": len(manifest),
            "bytes": int(sum(e["size"] for e in manifest)),
            "recopied": recopied, "marker": marker, "deleted_local": deleted}


def archived_well(archive_root: str, plate: str, well: str, *,
                  phases: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Whether one well's archive copy is complete for ``phases``.

    :param archive_root: the archive folder.
    :param plate: the plate name.
    :param well: the well name.
    :param phases: the per-well phases this run asks for.
    :returns: None when there is no marker or it records fewer phases;
        else ``{"ok", "bad", "report", "marker"}``: ``ok`` is True when
        every recorded file is in the archive with its recorded size (and
        MD5, when the marker was written with ``"md5"``), ``bad`` the files
        that are not.
    """
    marker = _marker_path(archive_root, plate, well)
    if not os.path.isfile(marker):
        return None
    with open(marker, encoding="utf-8") as handle:
        record = json.load(handle)
    if not set(phases) <= set(record.get("phases") or ()):
        return None
    verify = record.get("verify") or "md5"
    target_root = os.path.join(archive_root, str(plate))
    bad = [entry["path"] for entry in record.get("files") or ()
           if not _matches(os.path.join(target_root, entry["path"]), verify,
                           entry)]
    return {"ok": not bad, "bad": bad, "report": record.get("report") or {},
            "marker": marker}


def mark_plate_done(archive_root: str, plate: str, wells: Sequence[str]
                    ) -> Optional[str]:
    """Write ``PLATE_DONE`` when every well of ``wells`` has its marker.

    :param archive_root: the archive folder.
    :param plate: the plate name.
    :param wells: the wells of the run.
    :returns: the marker's path, or None when a well is not archived yet.
    """
    if not all(os.path.isfile(_marker_path(archive_root, plate, w))
               for w in wells):
        return None
    path = os.path.join(archive_root, str(plate), PLATE_DONE)
    with open(path + ".part", "w", encoding="utf-8") as handle:
        json.dump({"plate": str(plate), "wells": sorted(map(str, wells)),
                   "written": time.strftime("%Y-%m-%dT%H:%M:%S")}, handle,
                  indent=1)
    os.replace(path + ".part", path)
    return path


def _native_crop_rows(root: str, plate: str, wells: Optional[Sequence[str]]):
    """Project committed OPS crop-pool rows onto OPS identities, including empty native wells."""
    from .crop_store import _crop_wells
    from .ops_engine import _ph_crop_commit

    rows, native_wells = [], set()
    wanted = None if wells is None else set(map(str, wells))
    for well in _crop_wells(root, plate):
        if wanted is not None and well not in wanted:
            continue
        commit = _ph_crop_commit(root, plate, well)
        if not commit or commit.get("attributes", {}).get("source") != "ops_ph_crops":
            continue
        native_wells.add(well)
        for row in commit["rows"]:
            if row.get("ops_crop") is not True:
                continue
            shard = (os.path.join(root, row["crop_store"], row["crop_array"])
                     if row.get("crop_array") else
                     os.path.join(_layout_dir(root, "streamed"), str(well), str(row.get("source_field"))))
            rows.append({**row, "crop_format": "ome-zarr",
                         "crop_object_id": row["crop_key"],
                         "object_id": row.get("object_id"),
                         "shard": shard, "member": row["prcfo"]})
    return rows, native_wells


def crop_index(root: str, plate: str, wells: Optional[Sequence[str]] = None):
    """Every committed OPS crop, from native pools or the legacy sharded store, as one table.

    :param root: the crop store's root (``ops_merged_root`` or ``dst_root``).
    :param plate: the plate name.
    :param wells: the wells; every well in the store when None.
    :returns: the shard indexes concatenated, with a ``shard`` column (the
        tar's path), ordered by shard and position in it. Native rows have
        ``crop_format='ome-zarr'`` and their crop-pool locator columns;
        ``shard`` is the pool array path and ``member`` is ``prcfo``.
        ``object_id`` retains the sequencing identity, while
        ``crop_object_id`` is the crop's unique identity. A committed native
        OPS well supersedes its legacy tar indexes, including an empty well.
    """
    import pandas as pd

    native, native_wells = _native_crop_rows(root, plate, wells)
    base = os.path.join(_layout_dir(root, "data"), "cell", str(plate))
    frames = []
    if os.path.isdir(base):
        for here, _folders, files in sorted(os.walk(base)):
            well = os.path.relpath(here, base).split(os.sep)[0]
            if well in native_wells:
                continue
            if wells is not None and well not in set(map(str, wells)):
                continue
            for name in sorted(files):
                if name.endswith(".index.parquet"):
                    frame = pd.read_parquet(os.path.join(here, name))
                    frame.insert(0, "shard", os.path.join(
                        here, name[:-len(".index.parquet")] + ".tar"))
                    frames.append(frame)
    if native:
        frame = pd.DataFrame(native)
        frame["object_id"] = pd.Series([row["object_id"] for row in native], dtype=object)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["shard", "member", "offset_data", "size"])
    return pd.concat(frames, ignore_index=True)


def _decode_crop(data: bytes):
    """One crop member's bytes as ``(image, mask or None)``."""
    import tifffile

    with tifffile.TiffFile(io.BytesIO(data)) as tiff:
        image = tiff.series[0].asarray()
        mask = tiff.series[1].asarray() if len(tiff.series) > 1 else None
    return image, mask


def _crop_group_values(root: str, rows: List[Dict[str, Any]], batch_size: int):
    """Read one native pool in bounded batches or one legacy tar through its existing decoder."""
    if rows[0].get("crop_format") == "ome-zarr":
        from .crop_store import read_crops

        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            for row, (image, mask) in zip(batch, read_crops(root, batch)):
                yield row, image, mask if row.get("has_mask", True) else None
        return
    records = {row["member"]: row for row in rows}
    shard = rows[0]["shard"]
    with tarfile.open(shard, "r|") as tar:
        for member in tar:
            if member.isfile():
                image, mask = _decode_crop(tar.extractfile(member).read())
                yield records.get(member.name, {"shard": shard, "member": member.name}), image, mask


def _stream_pool_crops(root: str, index, shuffle: bool, seed: int, buffer: int):
    """Stream mixed native and legacy groups with the same bounded seeded shuffle contract."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in index.to_dict("records"):
        groups.setdefault(row["shard"], []).append(row)
    shards = list(groups)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(shards)
    pending = []
    limit = max(1, int(buffer))
    for shard in shards:
        for item in _crop_group_values(root, groups[shard], min(limit, 128)):
            if not shuffle:
                yield item
                continue
            pending.append(item)
            if len(pending) >= limit:
                yield pending.pop(rng.randrange(len(pending)))
    while pending:
        yield pending.pop(rng.randrange(len(pending)))


def stream_crops(root: str, plate: str, wells: Optional[Sequence[str]] = None,
                 *, shuffle: bool = True, seed: int = 0, buffer: int = 1000
                 ) -> Iterator[Tuple[Dict[str, Any], np.ndarray,
                                     Optional[np.ndarray]]]:
    """Every crop, read one native pool or legacy shard at a time, as a training loader would.

    :param root: the crop store's root.
    :param plate: the plate name.
    :param wells: the wells; every well when None.
    :param shuffle: shuffle the shard order and, through a buffer, the crops
        within and across shards.
    :param seed: the shuffle seed; the same seed gives the same order.
    :param buffer: how many decoded crops the shuffle buffer holds.
    :yields: ``(record, image, mask)``: the crop's index row as a dict, its
        ``(C, H, W)`` image and its mask (None when the store has none).

    Each shard is read once, front to back (``tarfile`` stream mode), which
    is what makes network storage fast: the reference plate's 2 GB shards
    streamed at 842 crops/s against 17 crops/s for a seek per crop.
    Native pools use :func:`spacr.crop_store.read_crops` in batches of at
    most 128 rows, bounded further by ``buffer``. Their masks retain their
    stored labels and dtype; ``has_mask=False`` yields None.
    """
    index = crop_index(root, plate, wells)
    if "crop_format" in index and index["crop_format"].eq("ome-zarr").any():
        yield from _stream_pool_crops(root, index, shuffle, seed, buffer)
        return
    records = {(row["shard"], row["member"]): row
               for row in index.to_dict("records")}
    shards = list(dict.fromkeys(index["shard"]))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(shards)
    pool: List[Tuple[Dict[str, Any], np.ndarray, Optional[np.ndarray]]] = []
    for shard in shards:
        with tarfile.open(shard, "r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                data = tar.extractfile(member).read()
                image, mask = _decode_crop(data)
                item = (records.get((shard, member.name),
                                    {"shard": shard, "member": member.name}),
                        image, mask)
                if not shuffle:
                    yield item
                    continue
                pool.append(item)
                if len(pool) >= max(1, int(buffer)):
                    yield pool.pop(rng.randrange(len(pool)))
    while pool:
        yield pool.pop(rng.randrange(len(pool)))


def integer_cell_key(row, column, site, label) -> np.ndarray:
    """An integer key per cell that joins as ``prcfo`` does.

    :param row: the plate row numbers (1 for row A).
    :param column: the plate column numbers.
    :param site: the phenotype field numbers, below 2**24.
    :param label: the cell labels in their field, below 2**20.
    :returns: ``((row * 100 + column) * 2**24 + site) * 2**20 + label`` as
        int64, one per cell: distinct for distinct cells of one plate.
    :raises ValueError: when a site or label is out of range.
    """
    from .qt.i18n import tr

    row = np.asarray(row, dtype=np.int64)
    column = np.asarray(column, dtype=np.int64)
    site = np.asarray(site, dtype=np.int64)
    label = np.asarray(label, dtype=np.int64)
    if ((site < 0) | (site >= 2 ** 24) | (label < 0) | (label >= 2 ** 20)
            | (row < 0) | (row >= 64) | (column < 0) | (column >= 100)).any():
        raise ValueError(tr(
            "an integer cell key needs rows below 64, columns below 100, "
            "sites below 2**24 and labels below 2**20"))
    return ((row * 100 + column) * 2 ** 24 + site) * 2 ** 20 + label


def _timed(opened, sql: str, parameters: Sequence[Any] = ()) -> Tuple[float, int]:
    """Seconds and rows of one query on an open store, every row fetched."""
    tick = time.perf_counter()
    rows = opened.sql(sql, list(parameters) or None, as_="arrow").num_rows
    return round(time.perf_counter() - tick, 3), int(rows)


def _store_query_timings(opened, project: str, tables: Mapping[str, Any],
                         plate: str, well: str,
                         control_prefix: str) -> Dict[str, Any]:
    """The measurement-table columns of one well's stress row, from the store.

    :param opened: :func:`spacr.store.open` of the run's measurements.
    :param project: its folder, whose size is ``db_bytes``.
    :param tables: the ``ph_tables`` report.
    :param plate: the plate name.
    :param well: the well name.
    :param control_prefix: the control gene prefix the one-gene query skips.
    :returns: ``measure_rows``, ``db_bytes``, ``index_build_s`` and the
        query timings.
    """
    from . import schema

    row_id, column_id = schema.parse_well(well)
    out: Dict[str, Any] = {}
    where = "rowID = ? AND columnID = ?"
    keys = (row_id, column_id)
    measured = 0
    for table in ("cell", "nucleus", "cytoplasm"):
        measured += int(opened.sql(f"SELECT COUNT(*) AS n FROM {table} WHERE "
                                   f"{where}", list(keys))["n"].iloc[0])
    out["measure_rows"] = measured
    size = 0
    for here, _folders, names in os.walk(project):
        size += sum(os.path.getsize(os.path.join(here, n)) for n in names)
    out["db_bytes"] = size
    out["index_build_s"] = tables.get("index_seconds")
    first = opened.sql(f"SELECT fieldID FROM cell WHERE {where} ORDER BY "
                       f"fieldID LIMIT 1", list(keys))
    if len(first):
        out["query_one_field_s"], out["query_one_field_rows"] = _timed(
            opened, "SELECT * FROM cell WHERE plate = ? AND rowID = ? AND "
            "columnID = ? AND fieldID = ?",
            (plate, row_id, column_id, first["fieldID"].iloc[0]))
    gene = opened.sql(
        f"SELECT gene, COUNT(*) AS n FROM cell WHERE {where} AND gene IS NOT "
        f"NULL AND lower(gene) NOT LIKE ? GROUP BY gene ORDER BY n DESC, gene "
        f"LIMIT 1", [*keys, control_prefix.lower() + "%"])
    if len(gene):
        out["query_one_gene"] = gene["gene"].iloc[0]
        out["query_one_gene_s"], out["query_one_gene_rows"] = _timed(
            opened, f"SELECT * FROM cell WHERE gene = ? AND {where}",
            (gene["gene"].iloc[0], *keys))
    out["query_join3_s"], out["query_join3_rows"] = _timed(
        opened, "SELECT * FROM cell JOIN nucleus USING (prcfo) JOIN cytoplasm "
        "USING (prcfo) WHERE cell.rowID = ? AND cell.columnID = ?", keys)
    out["query_whole_well_s"], out["query_whole_well_rows"] = _timed(
        opened, f"SELECT * FROM cell WHERE {where}", keys)
    return out


def _folder_size(paths: Sequence[str]) -> Tuple[int, int]:
    """Bytes and files of ``paths``."""
    total = files = 0
    for path in paths:
        if os.path.isfile(path):
            total += os.path.getsize(path)
            files += 1
    return total, files


def stress_rows(destination: str, plate: str, wells: Sequence[str],
                run: Mapping[str, Any], *, crop_root: Optional[str] = None,
                random_reads: int = 1000, seed: int = 0,
                control_prefix: str = "nontargeting") -> List[Dict[str, Any]]:
    """The stress-test rows of one finished run: one per well, one per plate.

    :param destination: the run folder.
    :param plate: the plate name.
    :param wells: the wells run.
    :param run: :func:`spacr.ops_engine.run_ops`'s result so far: the per-well
        reports, ``aggregate``, ``ph_tables`` and ``ph_crops``.
    :param crop_root: the crop store's root; ``destination`` when None.
    :param random_reads: crops read at random per well (prcfo -> shard
        offset -> decode), the training-style read.
    :param seed: the random read's seed.
    :param control_prefix: the control gene prefix, which the one-gene query
        skips.
    :returns: rows keyed by :data:`STRESS_COLUMNS` (missing columns empty).

    Counts (fields, cells, rows, bytes, files, shards, crops) are exact for
    the run folder; the ``*_s`` and ``*_per_s`` values are wall-clock
    timings of this machine.
    """
    import pandas as pd

    from .ops_engine import _peak_rss_gb, _ph_read_crop

    crop_root = crop_root or destination
    reports = run.get("wells") or {}
    tables = run.get("ph_tables") or {}
    project = tables.get("store") or os.path.join(destination, "measurements")
    opened = None
    if os.path.isdir(project) or os.path.isfile(project):
        from . import store

        try:
            opened = store.open(project, verify="none")
        except store._StoreAbsent:
            opened = None
    rows: List[Dict[str, Any]] = []
    index = crop_index(crop_root, plate)
    rng = np.random.default_rng(seed)
    for well in wells:
        report = reports.get(well) or {}
        fields = report.get("ph_fields") or {}
        segment = fields.get("ph_segment") or {}
        measure = fields.get("ph_measure") or {}
        files = [os.path.join(destination, p)
                 for p in well_outputs(destination, well)]
        tick = time.perf_counter()
        nbytes, nfiles = _folder_size(files)
        walk = round(time.perf_counter() - tick, 3)
        row: Dict[str, Any] = {
            "level": "well", "plate": plate, "well": well,
            "fields": fields.get("fields"), "cells": measure.get("cells"),
            "linked": (report.get("merge") or {}).get("merged"),
            "wall_s": report.get("seconds"),
            "seg_s_per_field_median": segment.get("segment_seconds_per_field"),
            "measure_s_per_field_median": measure.get(
                "measure_seconds_per_field"),
            "nas_well_bytes": nbytes, "files_in_well_dir": nfiles,
            "nas_size_walk_s_excluding_png": walk,
            "peak_rss_gb_driver": report.get("peak_rss_gb"),
            "cells_segmented": (segment.get("objects") or {}).get("paired")}
        if opened is not None and "cell" in opened.tables():
            row.update(_store_query_timings(opened, project, tables, plate,
                                            well, control_prefix))
        tar_index = (index[~index["crop_format"].eq("ome-zarr")]
                     if "crop_format" in index else index)
        crops = tar_index[tar_index["shard"].str.contains(
            os.sep + str(well) + os.sep, regex=False)] if len(index) else index
        if len(crops):
            row["tar_shards"] = int(crops["shard"].nunique())
            row["tar_crops"] = int(len(crops))
            take = rng.choice(len(crops), size=min(int(random_reads),
                                                   len(crops)), replace=False)
            tick = time.perf_counter()
            read_bytes = 0
            for position in take:
                record = crops.iloc[int(position)]
                _ph_read_crop(record["shard"], int(record["offset_data"]),
                              int(record["size"]))
                read_bytes += int(record["size"])
            seconds = max(time.perf_counter() - tick, 1e-9)
            row["tar_random_read_n"] = int(len(take))
            row["tar_random_read_per_s"] = round(len(take) / seconds, 1)
            row["tar_random_read_MB_per_s"] = round(read_bytes / seconds / 1e6, 2)
        rows.append(row)
    aggregate = run.get("aggregate") or {}
    tick = time.perf_counter()
    plate_files = []
    for well in wells:
        plate_files.extend(os.path.join(destination, p)
                           for p in well_outputs(destination, well))
    if len(index):
        if "crop_format" in index:
            native = index["crop_format"].eq("ome-zarr")
            plate_files.extend(dict.fromkeys(index.loc[~native, "shard"]))
            for path in dict.fromkeys(index.loc[native, "crop_store"]):
                for here, _folders, files in os.walk(os.path.join(crop_root, path)):
                    plate_files.extend(os.path.join(here, name) for name in files)
        else:
            plate_files.extend(dict.fromkeys(index["shard"]))
    nbytes, nfiles = _folder_size(plate_files)
    rows.append({"level": "plate", "plate": plate, "well": None,
                 "nas_plate_bytes": nbytes, "nas_plate_files": nfiles,
                 "nas_walk_s": round(time.perf_counter() - tick, 3),
                 "aggregate_s": aggregate.get("seconds"),
                 "aggregate_peak_rss_gb": aggregate.get("peak_rss_gb"),
                 "cells_typed": aggregate.get("cells_with_guide"),
                 "peak_rss_gb_driver": _peak_rss_gb(),
                 "cells_segmented": int(sum(r.get("cells_segmented") or 0
                                            for r in rows))})
    if opened is not None:
        opened.close()
    return [{column: row.get(column) for column in STRESS_COLUMNS}
            for row in rows]


def write_stress_report(destination: str, rows: Sequence[Mapping[str, Any]]
                        ) -> str:
    """Write the stress-test rows to ``results/ops_stress/stress_test.csv``, keeping other wells (item 1231).

    A plate run one well at a time wrote only that well's rows; the rows of
    the plate and wells in ``rows`` now replace their own rows in the file
    (:func:`spacr.ops_prefix._write_well_summary`) and the rest stay.

    :param destination: the run folder.
    :param rows: :func:`stress_rows`.
    :returns: the CSV's path; ``stress_rows.jsonl`` is written beside it and
        holds the same rows.
    """
    import pandas as pd

    from .ops_prefix import _write_well_summary
    from .tabular import read_table

    folder = os.path.join(_reports_dir(destination), "ops_stress")
    os.makedirs(folder, exist_ok=True)
    target = os.path.join(folder, "stress_test.csv")
    frame = pd.DataFrame(list(rows), columns=list(STRESS_COLUMNS))
    _write_well_summary(frame, target, [(r.get("plate"), r.get("well")) for r in rows],
                        ("plate", "level", "well"))
    kept = read_table(target, canonicalise=False, report=None)
    with open(os.path.join(folder, "stress_rows.jsonl"), "w",
              encoding="utf-8") as handle:
        for row in kept.astype(object).where(kept.notna(), None).to_dict("records"):
            handle.write(json.dumps(
                {k: v for k, v in row.items() if v is not None},
                default=str) + "\n")
    return target


#: The well phases that read the phenotype fields' tables, in run order;
#: a refill runs again those the well's report shows.
WELL_PHASES = ("ph_masks", "ph_ownership", "merge")

#: The store tables a refill may replace, restored when it fails.
STORE_TABLES = ("ops_barcodes", "ops_reads", "ops_merge")


class CodeStampMismatch(ValueError):
    """The installed code is not the code the run recorded."""


def parse_fields(value) -> Optional[List[int]]:
    """Field numbers from ``"12,57,60-62"`` or a sequence; None for nothing.

    :param value: the fields as text, a sequence of numbers, or None.
    :returns: the sorted field numbers, or None.
    """
    from .ops_engine import _ph_sites

    if value is None or value == "" or value == []:
        return None
    found = _ph_sites(value)
    return None if found is None else sorted(int(s) for s in found)


def _run_entry(record: Mapping[str, Any], phases: Sequence[str]) -> Mapping[str, Any]:
    """The latest recorded run that ran any of ``phases``, else the latest run."""
    runs = list(record.get("runs") or [])
    if not runs:
        raise ValueError("the run record lists no run")
    for run in reversed(runs):
        if set(run.get("phases") or ()) & set(phases):
            return run
    return runs[-1]


def _paths(destination: str, well: str) -> Dict[str, str]:
    """The well-level files a refill may rewrite."""
    from . import ops_engine as engine

    return {"cells": engine._ph_cells_path(destination, well),
            "rescued": engine._ph_rescued_path(destination, well),
            "fragments": _run_file(destination, f"ops_nucleus_fragments_{well}.parquet"),
            "maskpass": engine._ph_maskpass_path(destination, well),
            "ownership": engine._ph_ownership_path(destination, well),
            "cross_field": engine._ph_cross_field_path(destination, well),
            "cross_field_edges": _run_file(
                destination, f"ops_cross_field_edges_{well}.parquet"),
            "cross_field_placements": engine._ph_owner_placements_path(destination, well),
            "missing": engine._ph_missing_path(destination, well),
            "report": os.path.join(_well_dir(destination, well), "ops_report.json")}


def _cell_part(destination: str, well: str, site: int) -> str:
    """One phenotype field's cell table."""
    return os.path.join(_well_dir(destination, well), "phenotype_cells", f"site-{int(site)}.parquet")


def _site_counts(path: str, column: str = "site") -> Dict[int, int]:
    """Rows per value of ``column`` in a parquet file; empty when there is none."""
    import pandas as pd

    if not os.path.isfile(path):
        return {}
    values = pd.read_parquet(path, columns=[column])[column]
    return {int(k): int(v) for k, v in values.value_counts().items()}


def _phenotype_files(settings: Mapping[str, Any], destination: str,
                     well: str) -> Dict[int, Dict[str, str]]:
    """``site -> channel token -> path`` of the well's phenotype tiles."""
    from . import ops_engine as engine

    root = settings.get("phenotype_source")
    if not root or not os.path.isdir(str(root)):
        return {}
    acquisitions = engine._ph_acquisitions(settings)
    if acquisitions is not None:
        index, _ignored = engine._ph_acquisition_index(str(root), acquisitions, destination)
    else:
        chosen = engine._ph_use_acquisition(settings)
        index = (engine._cached_tile_index(destination, str(root), "uncycled", chosen)
                 or engine._cached_tile_index(destination, str(root), "cycled", chosen))
    cycles = index.get(well) or {}
    return dict(cycles.get(min(cycles), {})) if cycles else {}


def _sbs_files(settings: Mapping[str, Any], destination: str,
               well: str) -> Dict[int, Dict[int, Dict[str, str]]]:
    """``cycle -> site -> channel token -> path`` of the well's sequencing tiles."""
    from . import ops_engine as engine

    root = settings.get("genotype_source")
    if not root or not os.path.isdir(str(root)):
        return {}
    return engine._cached_tile_index(destination, str(root), "cycled").get(well) or {}


def _raw_state(paths: Sequence[str], wanted: Sequence[str], have: Sequence[str]) -> Dict[str, Any]:
    """Whether a field's raw files are present and intact (item 1140's check, read in full)."""
    from .raw_integrity import check_raw_files

    problems = check_raw_files(paths, deep=True)
    absent = [name for name in wanted if name not in have]
    return {"files": len(paths), "absent": absent,
            "problems": [{"path": p.path, "kind": p.kind, "detail": p.detail}
                         for p in problems],
            "present": not absent, "intact": not absent and not problems}


def _seams(db: str, plate: str, well: str, fields: Sequence[int]) -> List[List[int]]:
    """The overlapping field pairs that hold one of ``fields``."""
    from . import ops_engine as engine
    from .ops_merge import field_footprint, overlapping_fields

    rows = engine._well_rows(db, "ops_phenotype", plate, well)
    if rows is None or rows.empty or not {"field_height", "field_width"} <= set(rows):
        return []
    prints = {}
    for record in rows.to_dict("records"):
        transform = engine._ph_owner_transform(record)
        prints[int(record["site"])] = field_footprint(
            transform, (record["field_height"], record["field_width"]))
    neighbours = overlapping_fields(prints)
    pairs = {tuple(sorted((int(a), int(b)))) for a in fields if a in neighbours
             for b in neighbours[a]}
    return [list(p) for p in sorted(pairs)]


def _owner_sites(db: str, plate: str, well: str, settings: Mapping[str, Any]):
    """``(object_id, owner site)`` arrays, as decode assigns each object a field."""
    from scipy.spatial import cKDTree

    from . import ops_engine as engine

    placements, shape = engine._placements(db, plate, well)
    objects = engine._well_rows(db, "ops_objects", plate, well)
    if not placements or objects is None or objects.empty:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    rule = engine.tile_origin_rule(engine.ops_setting(settings, "ops_tile_origin"))
    order = sorted(placements)
    centres = engine.tile_centres([placements[s] for s in order], shape, rule)
    _, nearest = cKDTree(centres).query(objects[["centroid_y", "centroid_x"]].to_numpy(float))
    return objects["object_id"].to_numpy(np.int64), np.asarray(order)[nearest]


def _store_frames(db: str, plate: str, well: str) -> Dict[str, Any]:
    """The well's rows of :data:`STORE_TABLES` (None for a table the store lacks)."""
    from . import ops_engine as engine

    return {table: engine._well_rows(db, table, plate, well) for table in STORE_TABLES}


def _keyed(frame, table: str):
    """``frame`` indexed by its store key columns (:data:`spacr.ops_store._KEY_COLUMNS`)."""
    from .ops_store import _KEY_COLUMNS

    keys = [c for c in _KEY_COLUMNS.get(table, ()) if c in frame.columns]
    if table == "ops_reads":
        keys = [c for c in ("read_id", "cycle") if c in frame.columns]
    return frame.set_index(keys) if keys else frame


def _row_changes(before, after, table: str) -> Dict[str, int]:
    """Rows added, replaced (same key, other values) and removed between two frames."""
    import pandas as pd

    if after is None:
        return {"added": 0, "replaced": 0, "removed": 0}
    if before is None or before.empty:
        return {"added": int(len(after)), "replaced": 0, "removed": 0}
    old, new = _keyed(before, table), _keyed(after, table)
    shared = old.index.intersection(new.index)
    columns = [c for c in new.columns if c in old.columns]
    changed = 0
    if len(shared):
        a = old.loc[shared, columns].sort_index()
        b = new.loc[shared, columns].sort_index()
        same = (a.astype(str).to_numpy() == b.astype(str).to_numpy()).all(axis=1)
        changed = int((~same).sum())
    return {"added": int(len(new.index.difference(old.index))), "replaced": changed,
            "removed": int(len(old.index.difference(new.index)))}


def inspect_fields(destination: str, well: str, settings: Mapping[str, Any], *,
                   fields: Sequence[int] = (), sbs_fields: Sequence[int] = ()
                   ) -> Dict[str, Any]:
    """Per field: raw files present and intact, rows to add or replace, seams (writes nothing).

    :param destination: the run folder.
    :param well: the well.
    :param settings: the run's recorded settings.
    :param fields: phenotype fields.
    :param sbs_fields: sequencing fields.
    :returns: ``{"phenotype": [...], "sbs": [...], "seams": [[a, b], ...]}``.

    A complete phenotype field (masks, its cell table, and as many rows in
    the well's cell table) has 0 rows to add; a field still to be measured
    has ``rows_to_add`` None, as its cells are not known before it is.
    """
    import json

    from . import ops_engine as engine
    from .ports import run_db_path

    db = run_db_path(destination)
    plate = str(settings.get("plate") or "")
    paths = _paths(destination, well)
    phenotype: List[Dict[str, Any]] = []
    if fields:
        files = _phenotype_files(settings, destination, well)
        channels = list(engine._ph_channels(settings))
        masks = engine._ph_mask_paths(destination, plate, well, settings)
        table = _site_counts(paths["cells"])
        rescued = _site_counts(paths["rescued"])
        for site in fields:
            have = files.get(int(site), {})
            sources = engine._plane_sources(have)
            state = _raw_state(sorted({str(p) for p in have.values()}), channels,
                               [c for c in channels if sources.get(c) is not None])
            part = _cell_part(destination, well, site)
            measured = os.path.isfile(part)
            rows = sum(_site_counts(part).values()) if measured else None
            in_table = table.get(int(site), 0)
            phenotype.append({
                "field": int(site), **state, "masks": int(site) in masks,
                "measured": measured, "rows_in_table": in_table,
                "rescued_cells": int(rescued.get(int(site), 0)),
                "complete": bool(measured and int(site) in masks and rows == in_table),
                "rows_to_add": (None if rows is None else max(rows - in_table, 0)),
                "rows_to_replace": 0})
    sbs: List[Dict[str, Any]] = []
    if sbs_fields:
        cycles = _sbs_files(settings, destination, well)
        missing = engine._missing_table(destination, well)
        listed = {int(s) for m, s in zip(missing["modality"], missing["site"])
                  if m == "sbs" and s is not None and s == s}
        report = {}
        if os.path.isfile(paths["report"]):
            with open(paths["report"], encoding="utf-8") as handle:
                report = json.load(handle)
        lost = {int(k): v for k, v in
                ((report.get("decode") or {}).get("cycles_missing") or {}).items()}
        ids, owners = _owner_sites(db, plate, well, settings)
        barcodes = engine._well_rows(db, "ops_barcodes", plate, well)
        for site in sbs_fields:
            files = [str(p) for cycle in sorted(cycles)
                     for p in (cycles[cycle].get(int(site)) or {}).values()]
            wanted = [str(c) for c in sorted(cycles)]
            have = [str(c) for c in sorted(cycles) if cycles[c].get(int(site))]
            state = _raw_state(files, wanted, have)
            owned = ids[owners == int(site)]
            rows = (0 if barcodes is None or barcodes.empty
                    else int(barcodes["object_id"].isin(owned).sum()))
            needs = int(site) in listed or int(site) in lost
            sbs.append({"field": int(site), **state, "objects_owned": int(len(owned)),
                        "cycles_missing": lost.get(int(site), []),
                        "complete": not needs,
                        "rows_to_add": 0, "rows_to_replace": rows if needs else 0})
    seams = _seams(db, plate, well, [f["field"] for f in phenotype if not f["complete"]])
    return {"phenotype": phenotype, "sbs": sbs, "seams": seams}


def _snapshot(destination: str, well: str, folder: str) -> Dict[str, Optional[str]]:
    """Copy the well-level files a refill rewrites into ``folder``; None for an absent file."""
    saved = {}
    for name, path in _paths(destination, well).items():
        if os.path.isfile(path):
            copy = os.path.join(folder, name)
            shutil.copy2(path, copy)
            saved[path] = copy
        else:
            saved[path] = None
    return saved


def _restore(saved: Mapping[str, Optional[str]], db: str, plate: str, well: str,
             frames: Mapping[str, Any], made: Sequence[str]) -> None:
    """Put back the files and store rows of a failed refill; remove what it made."""
    from . import ops_engine as engine

    for path, copy in saved.items():
        if copy is None:
            if os.path.isfile(path):
                os.remove(path)
        else:
            shutil.copy2(copy, path)
    for table, frame in frames.items():
        if frame is not None:
            engine._replace_well_rows(db, table, frame, plate, well)
    for path in made:
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        elif os.path.exists(path):
            os.remove(path)


def _made_paths(destination: str, well: str, fields: Sequence[int]) -> List[str]:
    """The per-field outputs of ``fields`` that do not exist yet."""
    out = []
    for site in fields:
        for path in (_cell_part(destination, well, site),
                     os.path.join(_well_dir(destination, well), "phenotype_masks", f"site-{int(site)}.npz")):
            if not os.path.exists(path):
                out.append(path)
    return out


RUN_RECORD_NAME = "ops_run_record.json"


def _stamp_matches(recorded: Optional[Mapping[str, Any]],
                   installed: Mapping[str, Any]) -> bool:
    """Whether the installed code is the code a run recorded.

    A full record compares the spaCR version and the commit. A reconstructed
    one compares what it holds: a commit (``--code-stamp``, the run journal)
    by its leading characters, a version alone (``ops_report.json``) by
    equality. A run with no stamp at all never matches.
    """
    if not recorded or not any(recorded.values()):
        return False
    if recorded.get("git"):
        mine = str(installed.get("git") or "")
        theirs = str(recorded["git"])
        if mine.endswith("+dirty") != theirs.endswith("+dirty"):
            return False
        mine, theirs = mine.split("+")[0], theirs.split("+")[0]
        if not mine or not (mine.startswith(theirs) or theirs.startswith(mine)):
            return False
    if recorded.get("spacr") and recorded["spacr"] != installed.get("spacr"):
        return False
    return True


def _stamp_before_1285(installed: Mapping[str, Any]) -> Dict[str, Any]:
    """The installed code stamp with the ``+dirty`` mark of records before item 1285.

    Any file git did not know gave the mark then, so a record without
    ``code_state`` is compared by that rule too.
    """
    from .run_journal import _code_state

    git = installed.get("git")
    if git and not str(git).endswith("+dirty") and _code_state()["unknown_files"]:
        git = f"{git}+dirty"
    return {**installed, "git": git}


def _journal_entry(destination: str) -> Optional[Dict[str, Any]]:
    """The newest run-journal OPS run (``~/.spacr/runs/*__ops``) that wrote to ``destination``.

    :returns: ``{"settings", "code_stamp", "folder"}``, with ``code_state``
        when the entry has it, or None.
    """
    import json

    from .run_journal import runs_root

    try:
        folders = sorted((p for p in runs_root().iterdir() if p.name.endswith("__ops")),
                         reverse=True)
    except OSError:
        return None
    for folder in folders:
        try:
            with open(folder / "settings.json", encoding="utf-8") as handle:
                settings = json.load(handle)
        except (OSError, ValueError):
            continue
        target = settings.get("dst_root") if isinstance(settings, dict) else None
        if not target or os.path.abspath(str(target)) != destination:
            continue
        stamp = None
        try:
            with open(folder / "manifest.json", encoding="utf-8") as handle:
                env = (json.load(handle) or {}).get("env") or {}
            stamp = {"spacr": env.get("spacr"), "git": env.get("spacr_git")}
            state = env.get("spacr_code")
        except (OSError, ValueError, AttributeError):
            state = None
        return {"settings": settings, "code_stamp": stamp, "folder": str(folder),
                **({"code_state": state} if state else {})}
    return None


def reconstruct_run_entry(destination: str, well: str, *, settings_path=None,
                          code_stamp=None):
    """The settings, library and code stamp of a run made before ``ops_run_record.json`` (item 1143d).

    Settings come from ``settings_path`` (a JSON settings file, as
    ``reown-fields --settings`` takes), else from the run journal entry that
    wrote to the run folder (:func:`_journal_entry`). The library is the
    settings' ``ops_library``. The code stamp comes from ``code_stamp`` (a
    commit), else the journal manifest, else the spaCR version the well's
    ``ops_report.json`` recorded under ``provenance.software``.

    :param destination: the run folder, absolute.
    :param well: the well whose report is read for the version.
    :param settings_path: the run's settings as a JSON file, or None.
    :param code_stamp: the commit the run was made with, or None.
    :returns: ``(entry, provenance)``; ``provenance`` names the source of
        each value and says the record was reconstructed.
    :raises ValueError: naming ``--settings`` when no settings are found.
    """
    import json

    journal = None if settings_path else _journal_entry(destination)
    if settings_path:
        with open(settings_path, encoding="utf-8") as handle:
            settings = json.load(handle)
        if not isinstance(settings, dict):
            raise ValueError(f"{settings_path} holds no settings object")
        source = f"--settings {os.path.abspath(str(settings_path))}"
    elif journal is not None:
        settings, source = journal["settings"], f"run journal {journal['folder']}"
    else:
        raise ValueError(
            f"{destination} has no {RUN_RECORD_NAME} (the run predates item 1143d) and "
            "no run-journal entry wrote to it; pass --settings <the run's settings JSON> "
            "(the file the run was started with), and --code-stamp <commit> if known")
    from .ops_settings import OPS_MERGE_VERSION, _fold_merged_ops_settings
    from .settings import SETTINGS_VERSION_KEY

    if settings.get(SETTINGS_VERSION_KEY) is None:
        settings = _fold_merged_ops_settings(dict(settings), OPS_MERGE_VERSION - 1, quiet=True)
    if code_stamp:
        stamp, stamp_source = {"git": str(code_stamp)}, "--code-stamp"
    elif journal is not None and journal.get("code_stamp"):
        stamp, stamp_source = journal["code_stamp"], f"run journal {journal['folder']}"
    else:
        stamp, stamp_source = None, "none recorded"
        path = os.path.join(_well_dir(destination, well), "ops_report.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                version = (((json.load(handle) or {}).get("provenance") or {})
                           .get("software") or {}).get("spacr")
            if version:
                stamp = {"spacr": str(version)}
                stamp_source = f"{well}/ops_report.json provenance.software.spacr"
    library = settings.get("ops_library")
    entry = {"settings": settings, "library": library, "code_stamp": stamp}
    if stamp_source.startswith("run journal") and journal.get("code_state"):
        entry["code_state"] = journal["code_state"]
    provenance = {"reconstructed": True, "settings": source,
                  "library": f"ops_library of {source}" if library else "none",
                  "code_stamp": stamp_source}
    return entry, provenance


def refill_fields(run_folder: str, well: str, *, fields=None, sbs_fields=None,
                  from_missing: bool = False, dry_run: bool = False,
                  allow_code_mismatch: bool = False, settings_path=None,
                  code_stamp=None) -> Dict[str, Any]:
    """Run only some fields of a finished well again, with the run's recorded settings.

    Item 1143d. Once the raw files of fields a run left out
    (``ops_missing_fields_<well>.parquet``) are fetched again, only those
    fields run, through the functions a full run uses, with the settings and
    library of ``ops_run_record.json``. Phenotype fields: ``ph_segment`` and
    ``ph_measure`` with ``ops_ph_sites`` and ``ops_retry_missing`` (a field
    with masks and a cell table is not run again); the well's cell and
    fragment tables are gathered from every field's parts, and the well
    phases the run had run after them (``ph_masks``, ``ph_ownership``,
    ``merge``) run again for the well, so the seams the new fields touch are
    owned again and ``ops_merge`` is replaced through the store. Sequencing
    fields: ``decode`` with ``ops_sites``; the rows of the objects those
    fields own replace their stored ``ops_barcodes`` (and ``ops_reads``)
    rows, every other object keeps its rows. A refill that fails puts back
    every table and file it changed. A dry run reads each field's raw files
    (:func:`spacr.raw_integrity.check_raw_files`), counts the rows it would
    add or replace, names the seams, and writes nothing.

    :param run_folder: the OPS run folder (``dst_root``), holding
        ``ops_run_record.json``.
    :param well: the well, as ``A1``.
    :param fields: phenotype fields (``"12,57"``, a list, or None).
    :param sbs_fields: sequencing fields.
    :param from_missing: add the fields ``ops_missing_fields_<well>.parquet``
        lists, phenotype and sequencing.
    :param dry_run: report per field and write nothing.
    :param allow_code_mismatch: run although the installed code is not the
        code the run recorded; the refill record says it was used.
    :param settings_path: for a run folder without ``ops_run_record.json``:
        the run's settings as a JSON file (:func:`reconstruct_run_entry`).
    :param code_stamp: for such a folder: the commit the run was made with.
    :returns: ``{"well", "dry_run", "code_stamp", "run_code_stamp",
        "code_mismatch", "fields", "sbs_fields", "inspect", ...}``; a real
        refill adds ``rows`` (per table: added, replaced, removed),
        ``missing_fields`` (what the ledger lists afterwards), ``phases``,
        ``seams_reowned`` and ``mitotic_scale`` (item 1207: how the store
        writeback that follows will call ``mitotic``, :func:`_record_refill`).
    :raises CodeStampMismatch: when the stamps differ and
        ``allow_code_mismatch`` is not set.
    :raises ValueError: when the run folder has no run record and no
        settings were given or found, no field is named, or a sequencing refill is asked under a threshold mode that
        tunes on the whole well.
    """
    import json

    from . import ops_engine as engine
    from .ports import run_db_path

    destination = os.path.abspath(str(run_folder))
    well = str(well).upper()
    record = engine.read_run_record(destination)
    fields = parse_fields(fields) or []
    sbs_fields = parse_fields(sbs_fields) or []
    if from_missing:
        listed = engine._missing_table(destination, well)
        for modality, site in zip(listed["modality"], listed["site"]):
            if site is None or site != site:
                continue
            (fields if modality == "phenotype" else sbs_fields).append(int(site))
        fields, sbs_fields = sorted(set(fields)), sorted(set(sbs_fields))
    if not fields and not sbs_fields:
        raise ValueError(f"no field to refill for well {well}: name --fields or "
                         "--sbs-fields, or use --from-missing on a well with a ledger")
    wanted_phases = (["ph_segment", "ph_measure"] if fields else []) + (
        ["decode"] if sbs_fields else [])
    if record and record.get("runs"):
        entry = _run_entry(record, wanted_phases)
        provenance = {"reconstructed": False, "settings": RUN_RECORD_NAME,
                      "library": RUN_RECORD_NAME, "code_stamp": RUN_RECORD_NAME}
    else:
        entry, provenance = reconstruct_run_entry(
            destination, well, settings_path=settings_path, code_stamp=code_stamp)
    settings = dict(entry["settings"])
    settings["dst_root"] = destination
    library = entry.get("library")
    run_stamp = entry.get("code_stamp")
    stamp = engine.code_stamp()
    mismatch = not (_stamp_matches(run_stamp, stamp) or (
        not entry.get("code_state") and _stamp_matches(run_stamp, _stamp_before_1285(stamp))))
    out: Dict[str, Any] = {"run_folder": destination, "well": well, "dry_run": bool(dry_run),
                           "fields": fields, "sbs_fields": sbs_fields,
                           "code_stamp": stamp, "run_code_stamp": run_stamp,
                           "code_mismatch": mismatch,
                           "allow_code_mismatch": bool(allow_code_mismatch),
                           "record": provenance}
    if mismatch and not allow_code_mismatch:
        raise CodeStampMismatch(
            f"the installed code {stamp} is not the code the run recorded {run_stamp} "
            f"(from {provenance['code_stamp']}); install that code, pass --code-stamp "
            "<sha> when the run's commit is known and installed, or pass "
            "--allow-code-mismatch (the refill record will say it was used)")
    if sbs_fields:
        mode = str(engine.ops_setting(settings, "ops_decode_threshold_mode")).strip().lower()
        if mode in ("auto", "dataset"):
            raise ValueError(
                f"ops_decode_threshold_mode '{mode}' tunes the decode on every field of "
                "the well, so a refill of some sequencing fields would not equal the run; "
                "decode the well again instead")
    out["inspect"] = inspect_fields(destination, well, settings, fields=fields,
                                    sbs_fields=sbs_fields)
    if dry_run:
        return out
    db = run_db_path(destination)
    plate = str(settings.get("plate") or "")
    report_path = _paths(destination, well)["report"]
    earlier = {}
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as handle:
            earlier = json.load(handle)
    later = [p for p in WELL_PHASES if p in earlier] if fields else []
    frames = _store_frames(db, plate, well)
    cells_before = _site_counts(_paths(destination, well)["cells"])
    made = _made_paths(destination, well, fields)
    ran: List[List[str]] = []
    with tempfile.TemporaryDirectory(prefix="spacr_refill_", dir=destination) as scratch:
        saved = _snapshot(destination, well, scratch)
        token = engine._REFILL_SITES.set({"phenotype": set(fields), "sbs": set(sbs_fields)})
        try:
            engine._record_missing_rows(destination, well, [], resolved=fields)
            engine._record_missing_rows(destination, well, [], resolved=sbs_fields,
                                        resolved_modality="sbs")
            if fields:
                chosen = {**settings, "ops_ph_sites": ",".join(map(str, fields)),
                          "ops_retry_missing": True}
                engine.run_ops(chosen, wells=[well], phases=["ph_segment", "ph_measure"],
                               library=library)
                ran.append(["ph_segment", "ph_measure"])
                if later:
                    engine.run_ops(settings, wells=[well], phases=later, library=library)
                    ran.append(later)
            if sbs_fields:
                chosen = {**settings, "ops_sites": ",".join(map(str, sbs_fields))}
                result = engine.run_ops(chosen, wells=[well], phases=["decode"],
                                        library=library)
                ran.append(["decode"])
                _merge_decode_report(report_path, earlier, result["wells"][well],
                                     sbs_fields)
        except BaseException:
            _restore(saved, db, plate, well, frames, made)
            raise
        finally:
            engine._REFILL_SITES.reset(token)
    after = _store_frames(db, plate, well)
    cells_after = _site_counts(_paths(destination, well)["cells"])
    out["phases"] = ran
    out["rows"] = {table: _row_changes(frames[table], after[table], table)
                   for table in STORE_TABLES if after[table] is not None}
    out["rows"]["phenotype_cells"] = {
        "added": sum(max(cells_after.get(s, 0) - cells_before.get(s, 0), 0)
                     for s in set(cells_after)), "replaced": 0,
        "removed": sum(max(cells_before.get(s, 0) - cells_after.get(s, 0), 0)
                       for s in set(cells_before))}
    out["missing_fields"] = engine._ph_missing_fields(destination, well)
    out["seams_reowned"] = out["inspect"]["seams"] if "ph_ownership" in later else []
    out["mitotic_scale"] = _refill_mitotic_scale(destination, plate, well)
    _record_refill(destination, out)
    return out


def _refill_mitotic_scale(destination: str, plate: str, well: str) -> str:
    """``'frozen'``, ``'carried'`` or ``'none'``: how a writeback of a refilled well calls ``mitotic`` (item 1207)."""
    from . import ops_engine as engine

    if engine._ph_read_mitotic_scale(destination, well) is not None:
        return "frozen"
    project = os.path.join(destination, "measurements")
    stored = engine._ph_stored_mitotic(project, plate, well)
    if stored is not None and stored["mitotic"].notna().any():
        return "carried"
    return "none"


def record_refill_mitotic(destination: str, well: str,
                          note: Mapping[str, Any]) -> None:
    """Add a store writeback's mitotic block to the well's latest refill entry (item 1207).

    The run record's last ``refills`` entry of ``well``, and the same entry
    of the well's report, gain ``mitotic``: how the calls were made
    (``scale``: ``'read'`` against the frozen scale, ``'carried'``,
    ``'written'`` or ``'fresh'``) and how many changed per field kind
    (:func:`spacr.ops_engine._ph_carry_mitotic`). A well the record lists
    no refill of is left alone.

    :param destination: the run folder.
    :param well: the well name.
    :param note: the writeback's mitotic note, holding ``writeback``.
    """
    import json

    from . import ops_engine as engine
    from .checkpoint import _atomic_json

    block = dict(note["writeback"])
    for key in ("carried_rows", "rewritten_fields", "scale_digest"):
        if key in note:
            block[key] = note[key]

    def stamp(entries) -> bool:
        """Put the block in the last entry of the well; True when there was one."""
        for entry in reversed(entries or []):
            if str(entry.get("well") or "").upper() == str(well).upper():
                entry["mitotic"] = block
                return True
        return False

    path = _run_file(destination, engine.RUN_RECORD)
    with engine._file_lock(path):
        record = engine.read_run_record(destination) or {}
        if not stamp(record.get("refills")):
            return
        _atomic_json(path, record, indent=1, sort_keys=False, default=str,
                     normalize=False, ensure_ascii=True, newline=False)
    report_path = _paths(destination, well)["report"]
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
        if stamp(report.get("refills")):
            engine._write_well_report(report_path, report, merge=False)


def _merge_decode_report(path: str, earlier: Mapping[str, Any], fresh: Mapping[str, Any],
                         sites: Sequence[int]) -> None:
    """Keep the well's report, with the refilled fields' decode outcome folded in.

    A sequencing run writes the well's report afresh; for a refill the
    earlier report stays, ``decode.cycles_missing`` takes the refilled
    fields' new state, and ``decode_refill`` holds the refill's own block.
    """
    from . import ops_engine as engine

    report = dict(earlier)
    block = dict(report.get("decode") or {})
    lost = {str(k): v for k, v in (block.get("cycles_missing") or {}).items()
            if int(k) not in set(sites)}
    lost.update({str(k): v for k, v in
                 ((fresh.get("decode") or {}).get("cycles_missing") or {}).items()})
    block["cycles_missing"] = lost
    report["decode"] = block
    report["decode_refill"] = fresh.get("decode")
    for key in ("missing_fields", "missing_files"):
        if key in fresh:
            report[key] = fresh[key]
    engine._write_well_report(path, report, merge=False)


def _record_refill(destination: str, result: Mapping[str, Any]) -> None:
    """Add the refill to the run record and to the well's report.

    Item 1207: the entry also holds ``seams_reowned`` (the field pairs
    whose ownership was made again, which a store writeback counts as
    seam fields) and ``mitotic_scale``: ``'frozen'`` when the well has a
    frozen mitotic scale, so the writeback calls every cell against it;
    ``'carried'`` when it has none but the store holds its calls, so the
    writeback carries the stored call of every cell outside the rewritten
    fields; ``'none'`` otherwise.
    """
    import json

    from . import ops_engine as engine
    from .checkpoint import _atomic_json

    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
             **{k: result[k] for k in ("well", "fields", "sbs_fields", "code_stamp",
                                       "run_code_stamp", "code_mismatch",
                                       "allow_code_mismatch", "phases", "rows", "record")}}
    entry["seams_reowned"] = [list(map(int, pair)) for pair in
                              result.get("seams_reowned") or []]
    entry["mitotic_scale"] = result.get("mitotic_scale", "none")
    entry["allow_code_mismatch_used"] = bool(result["code_mismatch"])
    path = _run_file(destination, engine.RUN_RECORD)
    with engine._file_lock(path):
        record = engine.read_run_record(destination) or {}
        record.setdefault("refills", []).append(entry)
        _atomic_json(path, record, indent=1, sort_keys=False, default=str,
                     normalize=False, ensure_ascii=True, newline=False)
    report_path = _paths(destination, result["well"])["report"]
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
        report.setdefault("refills", []).append(entry)
        report.update(engine._missing_field_count(destination, result["well"]))
        engine._write_well_report(report_path, report, merge=False)


#: The store tables whose rows carry the genotype of a cell (item 1272).
GENOTYPE_TABLES = ("cell", "nucleus", "cytoplasm", "cell_wide")

#: The columns of :data:`GENOTYPE_TABLES` a genotype revote replaces.
GENOTYPE_COLUMNS = ("sgRNA", "gene", "call_source", "genotype_rule")

#: The lock file that lets one process at a time make the plate tables of new genotypes.
_REVOTE_LOCK = ".spacr-genotype-revote.lock"


class GenotypeRevoteError(ValueError):
    """A genotype revote refused; the run is as it was."""


def _refuse_revote(text: str, **values) -> None:
    """Raise :class:`GenotypeRevoteError` with ``text`` in the interface language."""
    from .qt.i18n import tr

    raise GenotypeRevoteError(tr(text, **values))


def _values_before_their_setting(settings: Dict[str, Any]) -> None:
    """Give a recorded run the behaviour it had for the settings that came later.

    A run record holds every setting of its day and no version stamp, so an
    OPS setting it lacks did not exist. Where the setting arrived with a new
    behaviour, :data:`spacr.settings.DEFAULT_CHANGES` holds the earlier one.

    :param settings: the recorded settings, edited in place.
    """
    from .ops_settings import OPS_DEFAULTS
    from .settings import DEFAULT_CHANGES

    for version in sorted(DEFAULT_CHANGES):
        for key, value in DEFAULT_CHANGES[version].items():
            if key in OPS_DEFAULTS:
                settings.setdefault(key, value)


def _recorded_settings(destination: str, plate: str, well: str, settings_path,
                       phases: Sequence[str] = ("decode",)):
    """The settings and library of the latest run of a well with the first of ``phases`` it had.

    :param destination: the run folder.
    :param plate: the plate asked for; the recorded one must equal it.
    :param well: the well.
    :param settings_path: a JSON settings file, used instead of the record.
    :param phases: phase names, the wanted one first.
    :returns: ``(settings, library)``, every setting filled in.
    :raises GenotypeRevoteError: for another plate, or a genotype from
        ``ops_genotype_table``.
    """
    from . import ops_engine as engine
    from .ops_settings import OPS_DEFAULTS, ops_defaults
    from .settings import (SETTINGS_VERSION_KEY, _fold_renamed_settings, _keys_with_a_value,
                           _replay_stamped_settings, record_explicit_keys)

    held = [] if settings_path else [
        run for run in (engine.read_run_record(destination) or {}).get("runs") or []
        if not run.get("wells") or well in {str(w).upper() for w in run["wells"]}]
    runs = next((found for found in ([r for r in held if phase in (r.get("phases") or ())]
                                     for phase in phases) if found), [])
    entry = runs[-1] if runs else reconstruct_run_entry(
        destination, well, settings_path=settings_path)[0]
    given = _fold_renamed_settings(dict(entry["settings"]))
    if given.get(SETTINGS_VERSION_KEY) is None:
        _values_before_their_setting(given)
    _replay_stamped_settings(given, known=OPS_DEFAULTS)
    settings = ops_defaults(record_explicit_keys(given, _keys_with_a_value(given)))
    settings["dst_root"] = destination
    settings = dict(engine._resolve_replay_weights(settings))
    recorded = str(settings.get("plate") or os.path.basename(
        os.path.normpath(str(settings.get("genotype_source") or ""))))
    if recorded != str(plate):
        _refuse_revote("{well}: the run recorded plate {recorded}, not {plate}",
                       well=well, recorded=repr(recorded), plate=repr(str(plate)))
    if settings.get("ops_genotype_table"):
        _refuse_revote("{well}: the genotype comes from ops_genotype_table {path}, not from "
                       "the decode", well=well, path=settings["ops_genotype_table"])
    return settings, entry.get("library") or settings.get("ops_library")


def _revote_settings(destination: str, plate: str, well: str, settings_path,
                     tiles: bool = False):
    """The settings and library a finished well was decoded with (item 1272).

    :param destination: the run folder.
    :param plate: the plate asked for; the recorded one must equal it.
    :param well: the well.
    :param settings_path: a JSON settings file, used instead of the record.
    :param tiles: the well is decoded from its tiles (item 1276), so
        thresholds of the mode 'auto' are chosen again as a new run does.
    :returns: ``(settings, library)``, with the call rule of the well's
        report, which an earlier revote may have changed. Thresholds the
        decode chose itself (``ops_decode_threshold_mode`` 'auto',
        'dataset') are the chosen ones, entered as 'manual'.
    :raises GenotypeRevoteError: for another plate, a decode of some fields
        or without decode rules, or a genotype from ``ops_genotype_table``.
    """
    from . import ops_engine as engine
    from .ops_decode import CALL_RULES

    settings, library = _recorded_settings(destination, plate, well, settings_path)
    decoded = (engine._revote_report_json(destination, well).get("decode") or {})
    if decoded.get("ops_sites") or settings.get("ops_sites"):
        _refuse_revote("{well}: only the fields of ops_sites were decoded; revote-genotypes "
                       "needs a whole well", well=well)
    used = decoded.get("decode_rules")
    if not used:
        _refuse_revote("{well}: the well report holds no decode rules; revote-genotypes needs a "
                       "decode under ops_decode_preset 'rule_a_s2'", well=well)
    settings["ops_call_rule"] = used.get("call_rule", CALL_RULES[0])
    mode = str(engine.ops_setting(settings, "ops_decode_threshold_mode")).strip().lower()
    if mode != "manual" and not (tiles and mode == "auto"):
        excluded = (((decoded.get("thresholds") or {}).get("pixel_fallback") or {})
                    .get("excluded"))
        settings.update({
            "ops_decode_threshold_mode": "manual", "ops_decode_fdr_calibration": "none",
            "ops_read_threshold": used["threshold"],
            "ops_single_read_quality": used["single_read_quality"],
            "ops_pixel_quality": used["pixel_quality"], "ops_fdr_scale": used["fdr_scale"],
            "ops_read_mode": used.get("read_mode", "log"),
            "ops_decode_pixel_fallback": bool(used["pixels"]) and not excluded})
    return settings, library


def _same_rows(stored, made, key: str) -> Optional[str]:
    """What differs between two tables on the columns the stored one holds; None for nothing.

    ``two_genes`` is not compared: it is derived, and earlier versions do not store it.
    """
    import pandas as pd

    columns = [c for c in stored.columns if c != "two_genes" and c != "genotype_confidence"]
    absent = [c for c in columns if c not in made.columns]
    if absent:
        return f"columns {', '.join(absent)}"
    if len(stored) != len(made):
        return f"{len(stored)} stored rows, {len(made)} voted rows"
    first = stored[columns].sort_values(key, kind="stable").reset_index(drop=True)
    second = made[columns].sort_values(key, kind="stable").reset_index(drop=True)
    for column in columns:
        a, b = first[column], second[column]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_bool_dtype(a):
            kind = np.result_type(a.dtype) if a.dtype.kind == "f" else float
            x, y = a.to_numpy(kind), pd.to_numeric(b).to_numpy(float).astype(kind)
            differs = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            x, y = (v.astype(object).where(v.notna(), "").astype(str).to_numpy() for v in (a, b))
            differs = x != y
        if differs.any():
            return f"column {column} in {int(differs.sum())} of {len(first)} rows"
    return None


def _genotypes_by_nucleus(db: str, plate: str, well: str, settings, barcodes):
    """``object_id -> sgRNA, gene, call_source`` of a well's calls, as ph_tables maps them."""
    from . import ops_engine as engine

    called, design, _ambiguous = engine._ph_called_guides(db, plate, [well], settings, barcodes)
    joined = called.merge(design.rename(columns={"prefix": "mapped_guide"}),
                          on="mapped_guide", how="inner", validate="many_to_one")
    return joined.set_index("object_id")[["sgRNA", "gene", "call_source"]]


def _genotype_columns(object_ids, genotypes, rule: str) -> Dict[str, list]:
    """The :data:`GENOTYPE_COLUMNS` of store rows, from the nucleus each row is linked to."""
    import pandas as pd

    ids = pd.to_numeric(pd.Series(np.asarray(object_ids, dtype=object)), errors="coerce")
    found = genotypes.reindex(ids.fillna(-1).astype(np.int64).to_numpy())
    out = {name: [None if pd.isna(v) else str(v) for v in found[name]]
           for name in ("sgRNA", "gene", "call_source")}
    out["genotype_rule"] = [rule] * len(ids)
    return out


def _stored_genotypes(project: str, plate: str, well: str, mitotic: bool = False
                      ) -> Dict[str, Any]:
    """Each stored genotype table's key and genotype columns of one well, read-only.

    :param mitotic: also read ``mitotic``.
    """
    from . import store

    if not os.path.isfile(os.path.join(project, store.CATALOG)):
        return {}
    out = {}
    with store.open(project) as opened:
        held = {str(f["table_name"]) for f in opened._files
                if str(f["plate"]) == plate and str(f["well"]) == well}
        for table in GENOTYPE_TABLES:
            if table in held:
                out[table] = opened.sql(
                    "SELECT fieldID, object_label, object_id, "
                    + ", ".join(f'"{c}"' for c in (
                        *GENOTYPE_COLUMNS, *(("mitotic",) if mitotic else ())))
                    + f' FROM "{table}" WHERE plate = ? AND well = ?', [plate, well])
    return out


def _revote_plan(destination: str, db: str, plate: str, well: str, rule: str,
                 settings, library) -> Dict[str, Any]:
    """Vote a well under its recorded rule and compare with everything stored (item 1272).

    :returns: ``stored``: the well's genotype rows per store table, and
        ``barcodes``: its ``ops_barcodes`` rows.
    :raises GenotypeRevoteError: when a stored call, barcode row or store
        genotype differs from the vote.
    """
    import pandas as pd

    from . import ops_engine as engine
    from .ops_decode import EVIDENCE_COLUMNS, results_folder
    from .ops_store import _store_project

    held = engine._revote_held(destination, db, plate, well, settings, library)
    decoded = held["decoded"]
    del held
    voted, _mixed, _level = engine._decoded_barcodes(plate, well, decoded, settings)
    calls = pd.DataFrame([{"well": well, "site": int(r["site"]), **row} for r in decoded
                          for row in r["rule_a"].get("evidence", ())],
                         columns=["well", "site", *EVIDENCE_COLUMNS])
    fields = len(decoded)
    del decoded
    barcodes = engine._well_rows(db, "ops_barcodes", plate, well)
    path = os.path.join(results_folder(db), f"calls_{well}.parquet")
    if barcodes is None or not os.path.isfile(path):
        _refuse_revote("{well}: ops_barcodes or {path} is not there; the well has no stored "
                       "calls to compare with", well=well, path=path)
    differs = _same_rows(barcodes, voted, "object_id")
    where = "ops_barcodes"
    if differs is None:
        differs, where = _same_rows(pd.read_parquet(path), calls, "object_id"), path
    stored = {}
    if differs is None:
        stored = _stored_genotypes(_store_project(db), plate, well)
        if stored:
            genotypes = _genotypes_by_nucleus(db, plate, well, settings, voted)
            for table, frame in stored.items():
                made = _genotype_columns(frame["object_id"], genotypes, "")
                for column in ("sgRNA", "gene", "call_source"):
                    was = [None if pd.isna(v) else str(v) for v in frame[column]]
                    count = sum(a != b for a, b in zip(was, made[column]))
                    if count:
                        differs = f"column {column} in {count} of {len(frame)} rows"
                        where = f"table {table}"
                        break
                if differs:
                    break
    if differs:
        _refuse_revote("{well}: the recorded rule '{rule}' does not reproduce the stored "
                       "genotypes: {where}: {what}; nothing was written", well=well,
                       rule=rule, where=where, what=differs)
    return {"barcodes": barcodes, "stored": stored, "fields": fields}


def _revote_changes(before, after) -> Dict[str, int]:
    """Called nuclei before and after, and how many were gained, lost or renamed."""
    old = before.set_index("object_id")["mapped_guide"].astype(str)
    new = after.set_index("object_id")["mapped_guide"].astype(str)
    shared = old.index.intersection(new.index)
    return {"rows_before": int(len(old)), "rows_after": int(len(new)),
            "gained": int(len(new.index.difference(old.index))),
            "lost": int(len(old.index.difference(new.index))),
            "renamed": int((old.loc[shared] != new.loc[shared]).sum()),
            "two_genes": int(after["two_genes"].sum())}


def _revote_files(destination: str, db: str, plate: str, well: str) -> List[str]:
    """The files a genotype revote of a well rewrites."""
    from . import ops_engine as engine
    from .ops_decode import results_folder

    folder = results_folder(db)
    return [*(os.path.join(folder, name) for name in (
        f"calls_{well}.parquet", f"two_gene_nuclei_{well}.parquet", f"field_stats_{well}.csv",
        f"decode_fdr_{well}.json", f"decode_fdr_{plate}.json")),
        _paths(destination, well)["report"],
        _run_file(destination, engine.RUN_RECORD)]


def _revote_backup(destination: str, db: str, plate: str, well: str, plan, stamp: str):
    """Copy the genotype of a well to ``genotype_backup_<stamp>/<well>`` in the run folder.

    The files of :func:`_revote_files`, the ``ops_barcodes`` rows and the
    genotype columns of every store table with their cell keys.

    :returns: ``(folder, saved)``, ``saved`` as :func:`_restore` takes it.
    """
    from .project_layout import Layout
    from .tabular import _write_parquet

    folder = Layout.of(destination).genotype_backup(stamp, well)
    os.makedirs(folder)
    saved: Dict[str, Optional[str]] = {}
    for path in _revote_files(destination, db, plate, well):
        saved[path] = None
        if os.path.isfile(path):
            saved[path] = os.path.join(folder, os.path.basename(path))
            shutil.copy2(path, saved[path])
    _write_parquet(plan["barcodes"], os.path.join(folder, "ops_barcodes.parquet"),
                   canonicalise=False)
    for table, frame in plan["stored"].items():
        _write_parquet(frame, os.path.join(folder, f"{table}_genotype.parquet"),
                       canonicalise=False)
    return folder, saved


def _revote_write(destination: str, db: str, plate: str, well: str, settings, library,
                  held, plan, stamp: str) -> Dict[str, Any]:
    """Replace the genotype of one well; a failure puts everything back (item 1272)."""
    from . import ops_engine as engine
    from . import store
    from .ops_store import _store_project

    folder, saved = _revote_backup(destination, db, plate, well, plan, stamp)
    earlier = engine._revote_report_json(destination, well)
    out: Dict[str, Any] = {"backup": folder}
    try:
        report = held["store"]()
        for key in ("sbs_cells", "thresholds", "dataset_thresholds"):
            if key in (earlier.get("decode") or {}):
                report.setdefault(key, earlier["decode"][key])
        engine._write_run_record(destination, settings, ["decode"], [well], library)
        engine._write_well_report(_paths(destination, well)["report"], {
            **earlier, "decode": report,
            "genotype_revotes": [*(earlier.get("genotype_revotes") or ()), {
                "time": stamp, "call_rule": settings["ops_call_rule"],
                "code_stamp": engine.code_stamp(), "backup": folder}]}, merge=False)
        if plan["stored"]:
            barcodes = engine._well_rows(db, "ops_barcodes", plate, well)
            genotypes = _genotypes_by_nucleus(db, plate, well, settings, barcodes)
            rule = engine._ph_genotype_rule(settings)
            out["tables"] = store.replace_key_columns(
                _store_project(db), GENOTYPE_COLUMNS,
                lambda part, keys: _genotype_columns(keys["object_id"], genotypes, rule),
                tables=list(plan["stored"]), plate=plate, wells=[well])["parts"]
    except BaseException:
        _restore(saved, db, plate, well, {"ops_barcodes": plan["barcodes"]}, ())
        raise
    return out


def revote_genotypes(run_folder: str, *, plate: str, wells: Sequence[str], rule: str,
                     apply: bool = False, settings_path=None, from_tiles: bool = False,
                     edge_margin: str = "valid_pixels", fields=0,
                     workers: Optional[int] = None, gpu: Optional[bool] = None,
                     source: Optional[str] = None, across: bool = False,
                     work: Optional[str] = None) -> Dict[str, Any]:
    """Call the genotypes of finished wells again and replace the genotype only (item 1272).

    Each well is voted from its stored field caches by the decode itself
    (``ops_decode_revote``, :func:`spacr.ops_engine._revote_held`). First
    every well is voted under the rule its run recorded and compared with
    the stored calls, ``ops_barcodes`` rows and store genotypes; one
    difference refuses the whole command. Then each well is voted under
    ``rule``. With ``apply`` these are replaced: ``calls_<well>.parquet``
    and the decode reports beside it, the well's ``ops_barcodes`` rows, and
    ``sgRNA``, ``gene``, ``call_source`` and ``genotype_rule`` of the
    ``cell``, ``nucleus``, ``cytoplasm`` and ``cell_wide`` tables and their
    key tables. Images, masks, measurements, links and ``mitotic`` stay.
    Tables pooled from the genotype (guide and gene profiles, crops) are not
    made again. The rule goes into ``ops_run_record.json`` and the well
    report, and the earlier genotype into
    ``genotype_backup_<UTC time>/<well>``.

    :param run_folder: the OPS run folder (``dst_root``).
    :param plate: the plate; it must be the one the run recorded.
    :param wells: the wells, named one by one.
    :param rule: ``ops_call_rule`` to vote under
        (:data:`spacr.ops_decode.CALL_RULES`).
    :param apply: write; without it nothing is written.
    :param settings_path: the run's settings as a JSON file, for a run
        folder without ``ops_run_record.json`` or with moved inputs.
    :param from_tiles: decode the wells again from their sequencing tiles
        instead, and make everything that depends on the calls again, plate
        tables and mitotic calls included
        (:func:`spacr.ops_genotypes.replace_from_tiles`, item 1276). The
        parameters after this one are read only then.
    :param edge_margin: ``ops_read_edge_margin`` of the new decode; a vote
        from field caches keeps the border the caches were made with.
    :param fields: in a dry run, decode this many fields (or ``"all"``) per well with the
        recorded and the new settings and count what changes.
    :param workers: ``n_workers`` of the new decode; None takes the recorded.
    :param gpu: whether the new decode may use the card; None uses it when
        the stored decode did.
    :param source: the folder of the sequencing tiles, instead of the
        recorded one.
    :param across: in a dry run, compare with stored calls made on the other
        registration backend.
    :param work: in a dry run, the folder for its temporary files.
    :returns: ``{"run_folder", "plate", "rule", "applied", "wells": {well:
        {...}}}``: per well the recorded rule, ``identical`` True, the called
        nuclei before and after, gained, lost and renamed, the store rows
        per table, and after a write ``backup`` and ``tables``.
    :raises GenotypeRevoteError: when a guard or the comparison refuses.
    :raises spacr.store.StoreError: when another process holds the store lock.
    """
    from . import ops_engine as engine
    from . import store
    from .ops_decode import call_rule_setting
    from .ops_store import _store_project
    from .ports import run_db_path

    destination = os.path.abspath(str(run_folder))
    plate = str(plate or "")
    chosen = list(dict.fromkeys(str(w).strip().upper() for w in wells if str(w).strip()))
    if not plate or not chosen:
        _refuse_revote("revote-genotypes needs the plate and the wells by name")
    rule = call_rule_setting({"ops_call_rule": rule})
    db = run_db_path(destination)
    project = _store_project(db)
    if not os.path.isfile(os.path.join(project, store.CATALOG)):
        _refuse_revote("{path} holds no spaCR store", path=project)
    if os.path.exists(os.path.join(project, store._LOCK)):
        with store._register_lock(project, store._LOCK_WAIT):
            pass
    if from_tiles:
        from .ops_genotypes import replace_from_tiles

        return replace_from_tiles(destination, plate=plate, wells=chosen, rule=rule,
                                  edge_margin=edge_margin, apply=apply,
                                  settings_path=settings_path, fields=fields, workers=workers,
                                  gpu=gpu, source=source, across=across, work=work)
    out: Dict[str, Any] = {"run_folder": destination, "plate": plate, "rule": rule,
                           "applied": False, "wells": {}}

    def run() -> None:
        """Compare every well, then vote and, with ``apply``, write each."""
        plans, inputs = {}, {}
        for well in chosen:
            settings, library = inputs[well] = _revote_settings(destination, plate, well,
                                                                settings_path)
            plans[well] = _revote_plan(destination, db, plate, well,
                                       settings["ops_call_rule"], settings, library)
        for well in chosen:
            settings, library = inputs[well]
            plan = plans.pop(well)
            wanted = {**settings, "ops_call_rule": rule}
            held = engine._revote_held(destination, db, plate, well, wanted, library)
            voted, mixed, level = engine._decoded_barcodes(plate, well, held["decoded"], wanted)
            entry = {"recorded_rule": settings["ops_call_rule"], "identical": True,
                     "fields": plan["fields"], "nuclei_two_genes": len(mixed),
                     "gene_level": level, **_revote_changes(plan["barcodes"], voted),
                     "dropped_columns": sorted(set(plan["barcodes"].columns)
                                               - set(voted.columns)),
                     "store_rows": {t: int(len(f)) for t, f in plan["stored"].items()}}
            out["wells"][well] = entry
            if apply:
                entry.update(_revote_write(destination, db, plate, well, wanted, library,
                                           held, plan, stamp))

    if not apply:
        run()
        return out
    from .ops_genotypes import _unsealed, _well_locks

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    with _unsealed(destination, project), _well_locks(project, chosen):
        run()
    out["applied"] = True
    return out


def revote_lines(result: Mapping[str, Any]) -> List[str]:
    """The text report of :func:`revote_genotypes`, in the interface language.

    :param result: what :func:`revote_genotypes` returned.
    :returns: the lines.
    """
    from .qt.i18n import tr

    if result.get("from_tiles"):
        return _tile_lines(result)
    lines = []
    for well, e in result["wells"].items():
        lines.append(tr("{well}: rule '{old}' reproduces the stored genotypes; rule '{new}': "
                        "{before} called nuclei before, {after} after ({gained} gained, {lost} "
                        "lost, {renamed} renamed); {two} called nuclei with reads of two or "
                        "more genes", well=well, old=e["recorded_rule"], new=result["rule"],
                        before=e["rows_before"], after=e["rows_after"], gained=e["gained"],
                        lost=e["lost"], renamed=e["renamed"], two=e["two_genes"]))
        if e["dropped_columns"]:
            lines.append(tr("  ops_barcodes columns that the vote does not make and a write "
                            "leaves out: {names}", names=", ".join(e["dropped_columns"])))
        for part in e.get("tables") or ():
            lines.append(tr("  {table}: {before} rows before, {after} after; gene changed in "
                            "{n}", table=part["table"], before=part["rows_before"],
                            after=part["rows_after"], n=part["changed"]["gene"]))
        if e.get("backup"):
            lines.append(tr("  backup: {path}", path=e["backup"]))
    lines.append(tr("genotypes replaced; guide and gene profiles, crops and mitotic calls are "
                    "not made again") if result["applied"]
                 else tr("dry run: nothing was written (--apply writes)"))
    return lines


def _error_lines(errors: Mapping[str, Any]) -> List[str]:
    """The decoy calls and false-call rates of a dry run as text (:func:`spacr.ops_genotypes._error_rates`)."""
    from .ops_genotypes import MIN_DECOYS
    from .qt.i18n import tr

    if errors["new"]["why_none"] == "no decoys":
        return [tr("  the run was decoded without decoys, so the false-call rate of its calls cannot "
                   "be estimated")] + [
            tr("  added by {rule}: {calls} calls, {lost} lost", **{
                k: e[k] for k in ("rule", "calls", "lost")}) for e in errors["added_by"]]

    def rate(e: Mapping[str, Any]) -> str:
        """The rate with its interval, or why there is none."""
        if e["why_none"] == "no calls":
            return tr("no calls")
        if e["why_none"]:
            return tr("too few decoy calls for a rate ({decoys}; {least} are needed)",
                      decoys=e["decoys"], least=MIN_DECOYS)
        return tr("{rate} false calls per 100 (95 % interval {low} to {high})",
                  rate=f"{e['per_100']:.3f}", low=f"{e['ci95'][0]:.3f}", high=f"{e['ci95'][1]:.3f}")

    lines = [tr("  decoy calls: {before} before, {after} after ({gained} gained, {lost} lost)",
                **errors["decoys"])]
    for text, name in ((tr("  stored calls"), "stored"), (tr("  new calls"), "new"),
                       (tr("  added calls alone"), "added")):
        lines.append(f"{text}: {rate(errors[name])}")
    for e in errors["added_by"]:
        lines.append(tr("  added by {rule}: {calls} calls, {lost} lost, {decoys} decoy calls added; ",
                        **{k: e[k] for k in ("rule", "calls", "lost", "decoys")}) + rate(e))
    if errors["thresholds"] and errors["added_by"]:
        lines.append(tr("  the new decode chose other thresholds ({names}); each rule alone was called "
                        "with the stored ones", names=", ".join(
                            f"{k} {a} -> {b}" for k, (a, b) in errors["thresholds"].items())))
    return lines


def _time_lines(times: Mapping[str, Any]) -> List[str]:
    """Where the time went as text (:func:`spacr.ops_genotypes._times`)."""
    from .qt.i18n import tr

    def said(parts) -> str:
        """``name seconds`` pairs."""
        return ", ".join(f"{name} {value:.1f}" for name, value in parts if value is not None)

    fields = times["fields"]
    lines = [tr("  seconds: {parts}", parts=said([
        (tr("file listing"), times.get("file_listing")), (tr("tile check"), times.get("tile_check")),
        (tr("start of the card"), times.get("card_start")),
        (tr("stored calls"), times.get("stored_calls")),
        (tr("check of the raw files"), times.get("raw_file_check")),
        (tr("fields"), times.get("decode")), (tr("tables"), times.get("tables")),
        (tr("total"), times.get("total")), (tr("processor"), times.get("processor"))])),
        tr("  of the fields, summed over them: {parts}", parts=said([
            (tr("reading"), fields["reading"]), (tr("registration"), fields["registration"]),
            (tr("spots"), fields["spots"]), (tr("calls"), fields["calls"]),
            (tr("check of the stored calls"), fields["check"]),
            (tr("each rule alone"), fields["by_rule"])]))]
    return lines + [tr("  the command does not wait for the card; a wait in a job queue comes before "
                       "these seconds, and a card shared with other work shows as registration")]


def _tile_lines(result: Mapping[str, Any]) -> List[str]:
    """:func:`revote_lines` of new genotypes from the tiles (item 1276)."""
    from .qt.i18n import tr

    counts = tr("{before} called nuclei before, {after} after ({gained} gained, {lost} lost, "
                "{renamed} renamed)")

    def said(e: Mapping[str, Any]) -> str:
        """The counts of changed calls as text."""
        return counts.format(before=e["rows_before"], after=e["rows_after"], gained=e["gained"],
                             lost=e["lost"], renamed=e["renamed"])

    lines = []
    for well, e in result["wells"].items():
        if e.get("already"):
            lines.append(tr("{well}: decoded with these settings already", well=well))
        elif not result["applied"]:
            lines.append(tr("{well}: {fields} fields would be decoded again and {nuclei} called "
                            "nuclei replaced; {settings}; rows: {rows}", well=well,
                            fields=e["fields"], nuclei=e["called_nuclei"],
                            settings=", ".join(f"{k} {old} -> {new}" for k, (old, new)
                                               in e["changed_settings"].items()),
                            rows=", ".join(f"{t} {n}" for t, n in e["store_rows"].items()) or 0))
            tiles, ran = e["tiles"], e["backends"]
            if tiles["used"] != tiles["recorded"]:
                lines.append(tr("  tiles: {used} instead of the recorded {recorded}", **{
                    k: tiles[k] for k in ("used", "recorded")}))
                same = tiles["same"]
                lines.append(tr("  same as the stored decode: {cycles} cycles, {fields} fields and "
                                "their channels, {files} files", cycles=len(same["cycles"]),
                                fields=same["fields"], files=same["files"])
                             + ("; " + (tr("file counts and names too") if same["names"] else
                                        tr("the run keeps no file names to compare"))))
            if tiles["cycles_not_used"]:
                lines.append(tr("  cycles {names} are in the folder and not in the stored decode; "
                                "they are not used", names=", ".join(map(str, tiles["cycles_not_used"]))))
            lines.append(tr("  registration: the stored decode ran on the {stored} in {precision}, "
                            "this one runs on the {now}", stored=ran["stored"], now=ran["now"],
                            precision=ran["precision"])
                         + ("" if ran["recorded"] else "; " + tr(
                             "the run stored only what was asked for, which is taken as used")))
            sample = e.get("sample")
            if sample:
                lines.append(tr("  fields {names}, recorded settings against the stored calls: {counts}",
                                names=", ".join(map(str, sample["fields"][:12])) + (
                                    tr(" and {count} more", count=len(sample["fields"]) - 12)
                                    if len(sample["fields"]) > 12 else ""),
                                counts=said(sample["recorded"]))
                             + ("" if ran["stored"] == ran["now"] else "; " + tr(
                                 "COMPARED ACROSS BACKENDS, {stored} stored and {now} now",
                                 stored=ran["stored"], now=ran["now"])))
                found = sample["check"]
                lines += [tr("  field {field} differs: {what}", field=d["field"], what=d["what"])
                          for d in found["differ"]]
                if not found["differ"]:
                    lines.append(tr("  every stored value of these fields is equal, and the stored "
                                    "reads of {cached} of them", cached=found["cached"]))
                lines.append(tr("  the same fields, new settings: {counts}",
                                counts=said(sample["new"])))
                lines += _error_lines(sample["errors"]) + _time_lines(sample["times"])
                kept = sample["work"]
                lines.append(tr("  temporary files: {size} MB in {folder}, removed; {resumed} fields "
                                "were there from an earlier call", folder=kept["folder"],
                                size=f"{kept['bytes'] / 1e6:.1f}", resumed=kept["resumed"]))
        else:
            lines.append(tr("{well}: {counts}; backup: {path}", well=well, counts=said(e),
                            path=e["backup"]))
            found = e.get("check")
            if found:
                lines.append(tr("  the recorded settings gave the stored calls in all {fields} fields "
                                "({cached} with stored reads), registered on the {now} in {precision}",
                                fields=found["fields"], cached=found["cached"], now=found["now"],
                                precision=found["precision"]))
            if e.get("times"):
                lines += _time_lines(e["times"])
    tables = result.get("plate_tables") or {}
    if tables.get("waiting_for"):
        lines.append(tr("the plate tables are made with the last well; still to do: {wells}",
                        wells=", ".join(tables["waiting_for"])))
    elif tables:
        lines.append(tr("plate tables made again: {names}; backup: {path}",
                        names=", ".join(tables["made"]), path=tables["backup"]))
        for well, e in tables["mitotic"].items():
            if e:
                lines.append(tr("  {well}: {changed} of {cells} mitotic calls changed ({before} "
                                "mitotic cells before, {after} after)", well=well,
                                changed=e["changed"], cells=e["cells"], before=e["mitotic_before"],
                                after=e["mitotic_after"]))
        if tables["outdated"]:
            lines.append(tr("made from the earlier genotypes and not made again: {names}",
                            names=", ".join(tables["outdated"])))
    if not result["applied"]:
        lines.append(tr("dry run: nothing was written (--apply writes)"))
    return lines
