"""Where every file of a spaCR project lives, for the old and the new layout.

This module is the one place a path inside a project is decided. Writers
and readers ask a :class:`Layout` for a path instead of joining folder
names themselves, so the old layout (``v1``) and the new one (``v2``) are
both read through the same code, and ``spacr store reorganize`` moves a
project from one to the other with the same table of paths
(:data:`LEGACY_MAP`).

The new layout (``v2``)::

    <project>/
      images/                   every pixel array, OME-Zarr only
        fov.ome.zarr            the main acquisition; masks are its NGFF labels
        sbs.ome.zarr            the SBS acquisition of an OPS run, with its labels
        crops.ome.zarr          saved crops
        illumination.ome.zarr   flat-field maps and illumination models
      measurements/             every non-pixel record: spacr.duckdb
      settings/                 the settings files of each run
      logs/                     run and phase logs
      reports/                  figures and exports, rebuilt from measurements/
      cache/                    working files, removed after a successful run

The old layout (``v1``) keeps ``fov.ome.zarr``, ``crop.ome.zarr``,
``decode_cache.zarr``, ``sbs/fov.ome.zarr``, ``sbs_masks/``, ``flatfield/``,
``results/`` and the per-well OPS folders in the project folder itself.

An even older Measure layout kept one ``images/<plate>.ome.zarr`` per plate.
A folder ``images/`` therefore only marks a ``v2`` project when it holds one
of the ``v2`` store names (:data:`V2_IMAGE_STORES`); ``images/<plate>.ome.zarr``
alone is that older layout and is read as ``v1``
(:meth:`Layout.plate_image_store`).
"""
from __future__ import annotations

import contextlib
import glob
import fnmatch
import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

__all__ = [
    "V1", "V2", "LAYOUTS", "IMAGES", "MEASUREMENTS", "SETTINGS", "LOGS",
    "REPORTS", "CACHE", "V2_IMAGE_STORES", "LEGACY_MAP", "Layout",
    "layout_of", "move_plan", "format_plan", "LAYOUT_SETTING", "DEFAULT_NEW",
    "requested", "start", "finish", "cache_dir", "release_cache_dir", "KEEP_CACHE_SETTING", "reorganize", "REORGANIZE_RECORDS",
    "merged_dir", "MERGED", "well_dir", "wells_dir", "WELLS", "run_file", "RUN_FOLDER", "REPORT_SUFFIXES", "reports_dir",
]

_log = logging.getLogger(__name__)

#: The layout of projects as spaCR wrote them up to 1.6.0.0.
V1 = "v1"

#: The layout with one ``images/`` folder and one ``measurements/`` folder.
V2 = "v2"

#: Every layout name.
LAYOUTS = (V1, V2)

#: The folder of every OME-Zarr store in a ``v2`` project.
IMAGES = "images"

#: The folder of the measurement catalog, in both layouts.
MEASUREMENTS = "measurements"

#: The folder of the settings files of each run, in both layouts.
SETTINGS = "settings"

#: The folder of run and phase logs in a ``v2`` project.
LOGS = "logs"

#: The folder of figures and exports: ``results`` in ``v1``, ``reports`` in ``v2``.
REPORTS = "reports"

#: The working-file folder of a ``v2`` project.
CACHE = "cache"

#: The folder of figures and exports in a ``v1`` project.
V1_RESULTS = "results"

#: Acquisition name to store name, inside ``images/`` of a ``v2`` project.
V2_IMAGE_STORES: Dict[str, str] = {
    "fov": "fov.ome.zarr",
    "sbs": "sbs.ome.zarr",
    "crops": "crops.ome.zarr",
    "illumination": "illumination.ome.zarr",
}

#: Folder names a ``v2`` project keeps beside its images; an image scan of
#: the project folder skips them.
V2_RESERVED = ("images", "measurements", "settings", "logs", "reports", "cache")

#: The top-level entries a ``v2`` project may hold.
V2_TOP_LEVEL = (IMAGES, MEASUREMENTS, SETTINGS, LOGS, REPORTS, CACHE)

#: Store and folder names of a ``v1`` project, relative to the project.
V1_FOV_STORE = "fov.ome.zarr"
V1_SBS_STORE = os.path.join("sbs", "fov.ome.zarr")
V1_SBS_FOLDER = "sbs"
V1_SBS_MASKS = "sbs_masks"
V1_CROP_STORE = "crop.ome.zarr"
V1_DECODE_CACHE = "decode_cache.zarr"
GENOTYPE_WORK = "genotype_new"
V1_FLATFIELD = "flatfield"
V1_FLAT_STORE = "flat_maps.zarr"
V1_TILE_INDEX = ".ops_tile_index"

#: What ``spacr store reorganize`` does with each kind of entry.
MOVE = "move"
LABELS = "labels"
TABLE = "table"
CACHE_KIND = "cache"
REPORT = "report"
KEEP = "keep"

#: ``(v1 pattern, v2 target, kind)``, first match wins. Patterns are
#: ``fnmatch`` patterns on the path relative to the project, with ``/``
#: separators, matched against a top-level entry or a file. In the target,
#: ``{name}`` is the entry's base name, ``{first}`` its first path part and
#: ``{stem}`` the table name of an ``ops_<name>_<key>.parquet``.
#: ``move`` moves the entry unchanged; ``labels`` imports the label images
#: into a ``v2`` image store; ``table`` imports a table or record into the
#: measurement catalog; ``cache`` moves working files under ``cache/``;
#: ``report`` moves human files under ``reports/``; ``keep`` leaves it.
LEGACY_MAP: Tuple[Tuple[str, str, str], ...] = (
    ("measurements", MEASUREMENTS, KEEP),
    ("settings", SETTINGS, KEEP),
    ("logs", LOGS, KEEP),
    ("reports", REPORTS, KEEP),
    ("cache", CACHE, KEEP),
    ("images", IMAGES, KEEP),
    ("fov.ome.zarr", "images/fov.ome.zarr", MOVE),
    ("sbs/fov.ome.zarr", "images/sbs.ome.zarr", MOVE),
    ("sbs_masks/*.ome.zarr", "images/labels/sbs_windows/{name}", MOVE),
    ("merged", "images/merged", MOVE),
    ("masks", "images/labels/masks", MOVE),
    ("stack", "images/stack", MOVE),
    ("orig", "images/orig", MOVE),
    ("consolidated", "images/consolidated", MOVE),
    ("channel_stack", "images/channel_stack", MOVE),
    ("crops", "images/crops", MOVE),
    ("qc", "reports/qc", MOVE),
    ("data", "measurements/data", MOVE),
    ("datasets", "measurements/datasets", MOVE),
    ("crop.ome.zarr", "images/crops.ome.zarr", MOVE),
    ("crops.ome.zarr", "images/crops.ome.zarr", MOVE),
    ("flatfield/build", "cache/flatfield_build", CACHE_KIND),
    ("flatfield/*", "images/illumination.ome.zarr/flatfield/{name}", MOVE),
    ("illumination/illumination_model.zarr",
     "images/illumination.ome.zarr/model", MOVE),
    ("illumination/*", "reports/illumination/{name}", REPORT),
    ("decode_cache.zarr", "cache/decode.zarr", CACHE_KIND),
    (".ops_tile_index", "cache/tile_index", CACHE_KIND),
    ("*/phenotype_masks/*.ome.zarr", "images/fov.ome.zarr", LABELS),
    ("*/phenotype_rescue/rescue.ome.zarr", "images/labels/rescue/{first}.ome.zarr", MOVE),
    ("*/phenotype_cells/site-*.parquet", "measurements:ops_ph_cells_site", TABLE),
    ("*/phenotype_maskpass/site-*.parquet", "measurements:ops_maskpass_site", TABLE),
    ("*/phenotype_masks/nuclei_per_cell_site-*.parquet",
     "measurements:ops_nuclei_per_cell", TABLE),
    ("*/phenotype_masks/nucleus_fragments_site-*.parquet",
     "measurements:ops_nucleus_fragments_site", TABLE),
    ("*/phenotype_rescue/site-*.parquet", "measurements:ops_rescue_site", TABLE),
    ("*/phenotype_*/*.json", "measurements:run_markers", TABLE),
    ("*/phenotype_*/*.jsonl", "measurements:run_markers", TABLE),
    (".spacr-measure-run.lock", "measurements/.spacr-measure-run.lock", MOVE),
    ("*.lock", "cache/locks/{name}", CACHE_KIND),
    ("*/ops_report.json", "measurements:run_records", TABLE),
    ("*/decode_cache", "cache/decode_cache/{first}", CACHE_KIND),
    ("ops_*.parquet", "measurements:{stem}", TABLE),
    ("ops_*.json", "measurements:run_records", TABLE),
    ("*.ops_placement.json", "measurements:placement_seeds", TABLE),
    ("*.relocated.json", "measurements:well_relocation", TABLE),
    ("illumination_md5.json", "measurements:run_records", TABLE),
    ("ops_*.csv", "reports/ops/{name}", REPORT),
    ("*.csv", "reports/{name}", REPORT),
    ("results", REPORTS, REPORT),
)


def _norm(path: Any) -> str:
    """``path`` as an absolute, user-expanded string."""
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def _is_v2_images(folder: str) -> bool:
    """True when ``folder`` is the ``images/`` group of a ``v2`` project
    (:func:`start` marked it) or holds one of the ``v2`` store names."""
    if _marked_v2(folder):
        return True
    return any(os.path.isdir(os.path.join(folder, name))
               for name in V2_IMAGE_STORES.values())


def _marked_v2(folder: str) -> bool:
    """True when ``folder/zarr.json`` is the group :func:`start` writes."""
    import json

    try:
        with open(os.path.join(folder, "zarr.json"), encoding="utf-8") as handle:
            attributes = json.load(handle).get("attributes") or {}
    except (OSError, ValueError):
        return False
    return (attributes.get("spacr") or {}).get("layout") == V2


#: The folder of the per-well folders under ``measurements/`` in ``v2``.
WELLS = "wells"


#: The folder of a ``v2`` run's own records and tables under ``measurements/``.
RUN_FOLDER = "run"

#: File suffixes of exports a reader opens outside spaCR: ``reports/ops`` in ``v2``.
REPORT_SUFFIXES = (".csv", ".html", ".png", ".pdf", ".svg")


def run_file(project: Any, name: str) -> str:
    """Where an OPS run keeps one of its own files (:meth:`Layout.run_file`).

    :param project: the run folder.
    :param name: the file name, or a glob pattern or prefix of names.
    """
    return Layout.of(project).run_file(name)


def reports_dir(project: Any) -> str:
    """The report folder of a project (:meth:`Layout.reports`): ``results``
    in ``v1``, ``reports`` in ``v2``.

    An existing ``<project>/results`` is used where it is (an older
    project). The path is joined to ``project`` as given, not normalised.

    :param project: the project or run folder.
    """
    return _kept_or_v2(project, (V1_RESULTS,), (REPORTS,))


def _kept_or_v2(project: Any, v1: Tuple[str, ...], v2: Tuple[str, ...]) -> str:
    """The ``v1`` folder of ``project`` where it exists or the project is not
    ``v2``, otherwise its ``v2`` folder; joined to ``project`` as given.

    :param project: the project folder.
    :param v1: path parts of the ``v1`` folder below the project.
    :param v2: path parts of the ``v2`` folder below the project.
    """
    root = os.fspath(project)
    old = os.path.join(root, *v1)
    if os.path.isdir(old) or not _is_v2_images(os.path.join(root, IMAGES)):
        return old
    return os.path.join(root, *v2)


#: The opt-in per-field ``.npy`` folder: ``merged`` at the project root in
#: ``v1``, ``images/merged`` in ``v2``.
MERGED = "merged"


def merged_dir(project: Any) -> str:
    """The per-field ``.npy`` folder of a project (:meth:`Layout.merged`).

    An existing ``<project>/merged`` is read where it is (an older
    project); otherwise ``images/merged`` in a ``v2`` project and
    ``merged`` at the root in a ``v1`` one. The path is joined to
    ``project`` as given, not normalised.

    :param project: the project folder.
    """
    return _kept_or_v2(project, (MERGED,), (IMAGES, MERGED))


#: The working folders of the classic modules (Mask, Measure, Crops and the
#: rest): the folder name at the project root in ``v1``, and its place in
#: ``v2``. Label masks are images, so they go under ``images/labels``; the
#: measurement tables and the training sets cut from them go under
#: ``measurements``.
CLASSIC_FOLDERS: Dict[str, Tuple[str, ...]] = {
    "masks": (IMAGES, "labels", "masks"),
    "stack": (IMAGES, "stack"),
    "orig": (IMAGES, "orig"),
    "consolidated": (IMAGES, "consolidated"),
    "channel_stack": (IMAGES, "channel_stack"),
    "crops": (IMAGES, "crops"),
    "qc": (REPORTS, "qc"),
    "data": (MEASUREMENTS, "data"),
    "datasets": (MEASUREMENTS, "datasets"),
    "segmentation_batches.jsonl": (LOGS, "segmentation_batches.jsonl"),
    "artifacts.db": (MEASUREMENTS, "artifacts.db"),
    "labels": (IMAGES, "labels", "large_sites"),
    "tables": (MEASUREMENTS, "large_sites_tables"),
    "resource_log": (LOGS, "resource_log"),
    "settings.json": (SETTINGS, "large_sites_settings.json"),
    "wells": (IMAGES, "wells"),
    "colonies": (IMAGES, "colonies"),
    "plaque_figures": (REPORTS, "plaque_figures"),
    "spatial": (CACHE, "spatial"),
    "streamed": (CACHE, "streamed"),
    "cell_cycle": (CACHE, "cell_cycle"),
    "illumination": (REPORTS, "illumination"),
    "merged_tiff": (REPORTS, "merged_tiff"),
}

#: Outputs of the other modules that follow one rule by their name: human
#: files (``.csv``, ``.txt``, ``.pdf``, ``.png``, ``.html``) go to ``reports/``,
#: run records (``.json``, ``.jsonl``) to ``measurements/run/``, and tables
#: and result folders to ``measurements/``.
ROUTED_OUTPUTS: Tuple[str, ...] = (
    "chaining", "diagnostics", "cell_min_threshold.pdf",
    "results.csv", "results_grna.csv", "results_gene.csv", "results_significant.csv",
    "residual_panels_not_available.txt", "cell_cycle_labels", "merge_strategy_report.csv",
    "spatial_mask_report.json", "feature_information.csv", "feature_information.png",
    "feature_information.json", "umap_coords.csv", "clusters.csv", "cluster_hierarchy.csv",
    "cluster_enrichment.csv", "cluster_medoids.csv", "layout_stability.csv",
    "enrichment_control.json", "crops_display.json", "umap_provenance.json",
    "mask_agreement.csv", "mask_step.json", "nucleus_diameter.json", "tiling_control.json",
    "sites.csv", "agreement_well.csv", "modules", "sweep_trials.json", "sweep_results.csv",
    "barcode_qc", "read_inputs.json", "annotated_reads.h5", "unique_combinations.csv",
    "qc.csv", "threshold_sweep.csv", "reads_per_well.csv", "starved_wells.csv",
    "position_effects.csv", "barcode_collisions.csv", "collision_summary.csv",
    "threshold_recommendation.txt", "rename_log.csv", "result.csv", "feature_importance.csv",
    "summary.txt", "manifest.json", "tracks", "motility_plots", "external_mask_import.json",
    "sequencing", "column_map.csv")

_HUMAN_SUFFIXES = (".csv", ".tsv", ".txt", ".pdf", ".png", ".html", ".svg")


def _v2_parts(name: str) -> Tuple[str, ...]:
    """The ``v2`` place of a classic folder or output file, relative to the project."""
    if name in CLASSIC_FOLDERS:
        return CLASSIC_FOLDERS[name]
    if name not in ROUTED_OUTPUTS:
        raise KeyError(name)
    suffix = os.path.splitext(name)[1].lower()
    if suffix in _HUMAN_SUFFIXES:
        return (REPORTS, name)
    if suffix in (".json", ".jsonl"):
        return (MEASUREMENTS, RUN_FOLDER, name)
    if name in ("diagnostics", "motility_plots", "barcode_qc"):
        return (REPORTS, name)
    return (MEASUREMENTS, name)


def classic_dir(project: Any, name: str) -> str:
    """A working folder or output file of a classic module.

    ``name`` is a key of :data:`CLASSIC_FOLDERS` or an entry of
    :data:`ROUTED_OUTPUTS`. An existing ``<project>/<name>`` is used where it
    is (an older project); otherwise the ``v2`` place in a ``v2`` project and
    ``<project>/<name>`` in a ``v1`` one. The path is joined to ``project``
    as given, not normalised; extra path parts are joined by the caller.

    :param project: the project folder.
    :param name: the folder or file name in a ``v1`` project.
    :raises KeyError: for another name.
    """
    parts = _v2_parts(name)
    root = os.fspath(project)
    old = os.path.join(root, name)
    if os.path.exists(old) or not _is_v2_images(os.path.join(root, IMAGES)):
        return old
    return os.path.join(root, *parts)


def classic_file(project: Any, name: str) -> str:
    """:func:`classic_dir` for a file that is about to be written: the
    folder that holds it in a ``v2`` project is made."""
    path = classic_dir(project, name)
    if path != os.path.join(os.fspath(project), name):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


#: One rule for every routed name (:data:`CLASSIC_FOLDERS`, :data:`ROUTED_OUTPUTS`),
#: ahead of the general patterns so the single table decides.
_ROUTED_RULES: Tuple[Tuple[str, str, str], ...] = tuple(
    (name, "/".join(_v2_parts(name)), MOVE)
    for name in list(CLASSIC_FOLDERS) + list(ROUTED_OUTPUTS)
    if name not in ("crops", "illumination"))
LEGACY_MAP = _ROUTED_RULES + LEGACY_MAP


def classic_project(folder: Any) -> str:
    """The project that holds one of its classic working folders.

    :param folder: such a folder (``<project>/stack``, ``<project>/images/stack``).
    :returns: the project folder, as ``folder`` spells it.
    """
    parent = os.path.dirname(os.path.normpath(os.fspath(folder)))
    if os.path.basename(parent) == IMAGES and _is_v2_images(parent):
        return os.path.dirname(parent)
    if (os.path.basename(parent) == "labels"
            and os.path.basename(os.path.dirname(parent)) == IMAGES):
        return os.path.dirname(os.path.dirname(parent))
    if os.path.basename(parent) == MEASUREMENTS:
        return os.path.dirname(parent)
    return parent


def classic_sibling(folder: Any, name: str) -> str:
    """The classic folder ``name`` of the project that holds ``folder``
    (``stack`` -> ``masks``): :func:`classic_dir` of :func:`classic_project`."""
    return classic_dir(classic_project(folder), name)


def well_dir(project: Any, well: Any) -> str:
    """The per-well folder of an OPS run (:meth:`Layout.well_folder`).

    :param project: the run folder.
    :param well: the well name.
    """
    return Layout.of(project).well_folder(str(well))


def wells_dir(project: Any) -> str:
    """The folder holding the per-well folders of an OPS run (:meth:`Layout.wells_folder`).

    :param project: the run folder.
    """
    return Layout.of(project).wells_folder()


#: The setting that chooses the layout of a new project.
LAYOUT_SETTING = "output_layout"

#: The layout a new project gets when :data:`LAYOUT_SETTING` is not set.
DEFAULT_NEW = V2


#: The environment variable that chooses the layout of a new project whose
#: settings do not choose one; it wins over a module's default.
LAYOUT_ENV = "SPACR_OUTPUT_LAYOUT"

#: The layout of a new OPS run when its settings do not choose one
#: (1.6.0.1: OPS writes ``v2`` fully; since 1.6.0.2 every module does and
#: :data:`DEFAULT_NEW` is ``v2`` too).
DEFAULT_OPS = V2


def requested(settings: Any, default: Optional[str] = None) -> str:
    """The layout ``settings`` asks a new project to have.

    :param settings: a settings mapping, or None.
    :param default: the layout when neither ``settings`` nor the
        :data:`LAYOUT_ENV` environment variable chooses one;
        :data:`DEFAULT_NEW` when None.
    :returns: :data:`V1` or :data:`V2`.
    :raises ValueError: for another value.
    """
    value = (settings or {}).get(LAYOUT_SETTING) if hasattr(settings or {}, "get") else None
    value = str(value or os.environ.get(LAYOUT_ENV) or default or DEFAULT_NEW).strip().lower()
    if value not in LAYOUTS:
        raise ValueError(f"{LAYOUT_SETTING} must be one of {LAYOUTS}; got {value!r}")
    return value


#: The setting that keeps ``cache/`` after a successful run.
KEEP_CACHE_SETTING = "keep_cache"


#: The setting that seals the store of a finished run (:mod:`spacr.store_seal`).
SEAL_SETTING = "ops_seal_store"


def _seal(layout: "Layout", settings: Any = None) -> None:
    """Seal the store of a ``v2`` project into ``spacr.duckdb`` when it is asked for.

    :data:`SEAL_SETTING` asks for it, and so does a store that was sealed
    before: a run unseals such a store to write and leaves it as it found it.
    """
    from .store_seal import _was_sealed, seal

    flag = settings.get(SEAL_SETTING) if hasattr(settings, "get") else None
    folder = layout.measurements()
    if os.path.isfile(os.path.join(folder, "spacr.duckdb")) and (flag or _was_sealed(folder)):
        seal(folder)


#: The file whose shared lock says that a run works in a project (item 1276).
RUN_LOCK = ".spacr-run.lock"

#: ``project -> {"handle", "threads": {thread: count}}`` of the projects this process works in.
_IN_USE: Dict[str, Dict[str, Any]] = {}
_IN_USE_GUARD = threading.Lock()


def _flock(handle: Any, how: str) -> bool:
    """Take a ``shared`` or ``exclusive`` lock on an open file; ``exclusive`` never waits.

    :returns: False when another process holds the file against it. True
        where the platform or the file system has no such locks.
    """
    try:
        import fcntl
    except ImportError:
        return True
    try:
        fcntl.flock(handle, fcntl.LOCK_SH if how == "shared" else fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        return True
    return True


@contextlib.contextmanager
def in_use(project: Any) -> Iterator[None]:
    """Say that this process works in ``project`` until the block ends (item 1276).

    Several processes may work in one project, each on its own wells. Each
    holds a shared lock on ``measurements/.spacr-run.lock``, which ends with
    the process however it ends; :func:`finish` leaves ``cache/`` and the
    seal of the store to the last of them.

    :param project: the project folder.
    """
    root = _norm(project)
    here = threading.get_ident()
    with _IN_USE_GUARD:
        held = _IN_USE.get(root)
        if held is None:
            folder = Layout.of(root).measurements()
            os.makedirs(folder, exist_ok=True)
            handle = open(os.path.join(folder, RUN_LOCK), "a", encoding="utf-8")
            _flock(handle, "shared")
            held = _IN_USE[root] = {"handle": handle, "threads": {}}
        held["threads"][here] = held["threads"].get(here, 0) + 1
    try:
        yield
    finally:
        with _IN_USE_GUARD:
            held["threads"][here] -= 1
            if not held["threads"][here]:
                del held["threads"][here]
            if not held["threads"]:
                _IN_USE.pop(root, None)
                held["handle"].close()


@contextlib.contextmanager
def _alone(project: Any) -> Iterator[bool]:
    """True in the block when no other run works in ``project``; one that starts then waits."""
    root = _norm(project)
    with _IN_USE_GUARD:
        held = _IN_USE.get(root)
        if held is not None and set(held["threads"]) != {threading.get_ident()}:
            handle, alone = None, False
        elif held is not None:
            handle, alone = held["handle"], _flock(held["handle"], "exclusive")
        else:
            path = os.path.join(Layout.of(root).measurements(), RUN_LOCK)
            handle = open(path, "a", encoding="utf-8") if os.path.isfile(path) else None
            alone = handle is None or _flock(handle, "exclusive")
    try:
        yield alone
    finally:
        if held is None and handle is not None:
            handle.close()
        elif handle is not None:
            _flock(handle, "shared")


def finish(project: Any, settings: Any = None, *, keep: Any = ()) -> List[str]:
    """End a successful ``v2`` run: remove ``cache/`` and seal its store when asked.

    With :data:`SEAL_SETTING` true, or in a store that was sealed before, the
    measurement tables are sealed into ``spacr.duckdb``
    (:func:`spacr.store_seal.seal`).

    While another run works in the project (:func:`in_use`) both are left to
    it, since its working files are in the same ``cache/`` (item 1276).

    Called only when a run ends without error, so a failed run keeps its
    cache for the next attempt. Nothing is removed in a ``v1`` project, with
    :data:`KEEP_CACHE_SETTING` true, or for the entries ``keep`` names. New
    genotypes that wait to replace the old ones stay too
    (:meth:`Layout.genotype_work`); their own command removes them.

    :param project: the project folder.
    :param settings: the run settings, or None.
    :param keep: names directly under ``cache/`` to leave in place.
    :returns: the paths removed.
    """
    layout = Layout.of(project)
    if not layout.is_v2:
        return []
    with _alone(project) as alone:
        if alone:
            return _finish(layout, settings, keep)
    _log.info("%s: another run works in the project; cache/ and the seal are left to it",
              layout.project)
    return []


def _finish(layout: "Layout", settings: Any, keep: Any) -> List[str]:
    """:func:`finish` of a ``v2`` project no other run works in."""
    import shutil

    _seal(layout, settings)
    folder = os.path.join(layout.project, CACHE)
    flag = (settings or {}).get(KEEP_CACHE_SETTING) if hasattr(settings or {}, "get") else None
    if bool(flag) or not os.path.isdir(folder):
        return []
    removed = []
    kept = {GENOTYPE_WORK, *(str(k) for k in keep)}
    for name in sorted(os.listdir(folder)):
        if name in kept:
            continue
        path = os.path.join(folder, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
        removed.append(path)
    if not os.listdir(folder):
        os.rmdir(folder)
    return removed


def cache_dir(project: Any, *parts: str, v1: Any = None) -> str:
    """The working folder of a run that writes ``project``.

    One place for the temporary files of every writer: ``<project>/cache/<parts>``
    in a ``v2`` project, made when missing; in a ``v1`` project the folder
    the writer used before, ``v1`` (``<project>/<parts>`` when None), not
    made. :func:`release_cache_dir` removes it again.

    :param project: the project folder.
    :param parts: the subfolders under ``cache/``.
    :param v1: the folder in a ``v1`` project.
    :returns: the folder.
    """
    layout = Layout.of(project)
    if not layout.is_v2:
        return os.fspath(v1) if v1 is not None else layout.cache(*parts)
    folder = layout.cache(*[str(p) for p in parts])
    os.makedirs(folder, exist_ok=True)
    return folder


def release_cache_dir(project: Any, path: Any) -> None:
    """Remove the working folder ``path`` with its files, then each empty
    folder above it up to and including ``<project>/cache``.

    :param project: the project folder.
    :param path: a folder from :func:`cache_dir`, or a folder inside it.
    """
    import shutil

    target = os.path.abspath(os.fspath(path))
    if os.path.isdir(target) and not os.path.islink(target):
        shutil.rmtree(target)
    elif os.path.lexists(target):
        os.remove(target)
    cache = os.path.join(_norm(project), CACHE)
    parent = os.path.dirname(target)
    while (parent == cache or parent.startswith(cache + os.sep)) and os.path.isdir(parent):
        if os.listdir(parent):
            break
        os.rmdir(parent)
        if parent == cache:
            break
        parent = os.path.dirname(parent)


def start(project: Any, settings: Any = None, default: Optional[str] = None) -> "Layout":
    """Fix the layout of a project a run is about to write.

    A project that already holds a layout keeps it, so a resumed run writes
    where the first one did. A new project gets the layout ``settings``
    asks for (:data:`LAYOUT_SETTING`, :data:`DEFAULT_NEW` when unset); a
    ``v2`` project is marked by ``images/zarr.json``, an empty OME-Zarr group
    whose ``spacr.layout`` attribute is ``v2``.

    :param project: the project folder; created when missing.
    :param settings: the run settings, or None.
    :param default: the layout of a new project whose settings do not
        choose one (:func:`requested`).
    :returns: the project's :class:`Layout`.
    """
    import json

    wanted = requested(settings, default)
    layout = Layout.of(project, wanted)
    os.makedirs(layout.project, exist_ok=True)
    if layout.is_v2 and not _marked_v2(layout.images_folder()):
        folder = layout.images_folder()
        os.makedirs(folder, exist_ok=True)
        record = {"zarr_format": 3, "node_type": "group",
                  "attributes": {"spacr": {"layout": V2}}}
        temporary = os.path.join(folder, ".zarr.json.tmp")
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=1)
        os.replace(temporary, os.path.join(folder, "zarr.json"))
    return layout


@dataclass(frozen=True)
class Layout:
    """The paths of one project in one layout.

    Build it with :meth:`of`, which reads the layout from the project.

    :param project: the project folder, absolute.
    :param version: :data:`V1` or :data:`V2`.
    """

    project: str
    version: str = V1

    @classmethod
    def of(cls, project: Any, default: Optional[str] = None) -> "Layout":
        """The layout of ``project``, read from what it holds.

        A project is ``v2`` when ``images/`` holds one of the ``v2`` store
        names, ``v1`` when it holds a ``v1`` store or OPS run file, and
        ``default`` when it holds neither (a new or empty project).

        :param project: the project folder; it need not exist.
        :param default: the layout of a project that holds neither layout;
            :data:`V1` when None.
        :returns: the project's :class:`Layout`.
        :raises ValueError: for an unknown ``default``.
        """
        root = _norm(project)
        chosen = V1 if default is None else str(default)
        if chosen not in LAYOUTS:
            raise ValueError(f"unknown project layout {chosen!r}; expected one of {LAYOUTS}")
        if _is_v2_images(os.path.join(root, IMAGES)):
            return cls(root, V2)
        for name in (V1_FOV_STORE, V1_CROP_STORE, V1_DECODE_CACHE, V1_SBS_MASKS,
                     V1_FLATFIELD, V1_SBS_FOLDER, V1_RESULTS):
            if os.path.exists(os.path.join(root, name)):
                return cls(root, V1)
        return cls(root, chosen)

    @classmethod
    def of_db(cls, db: Any, default: Optional[str] = None) -> "Layout":
        """The layout of the project whose measurements locator is ``db``.

        :param db: ``<project>/measurements.db`` (an OPS run's locator),
            ``<project>/measurements/measurements.db``, ``spacr.duckdb``,
            or the measurements folder.
        :param default: as in :meth:`of`.
        :returns: the project's :class:`Layout`.
        """
        return cls.of(project_of_db(db), default)

    @property
    def is_v2(self) -> bool:
        """True for the ``v2`` layout."""
        return self.version == V2

    def _at(self, *parts: str) -> str:
        """A path below the project."""
        return os.path.join(self.project, *parts)

    def images(self) -> str:
        """The folder of every image store: ``images/`` in ``v2``, the project in ``v1``."""
        return self._at(IMAGES) if self.is_v2 else self.project

    def images_folder(self) -> str:
        """``<project>/images``, in either layout: the ``v2`` image folder, or
        the per-plate stores of the older Measure layout in ``v1``."""
        return self._at(IMAGES)

    def image_store(self, acquisition: str = "fov") -> str:
        """The OME-Zarr store of one acquisition.

        :param acquisition: ``fov`` (the main acquisition, phenotype in OPS)
            or ``sbs``.
        :returns: ``images/<acq>.ome.zarr`` in ``v2``; ``fov.ome.zarr`` or
            ``sbs/fov.ome.zarr`` in ``v1``.
        :raises ValueError: for another acquisition.
        """
        name = str(acquisition)
        if name not in ("fov", "sbs"):
            raise ValueError(f"unknown acquisition {name!r}; expected 'fov' or 'sbs'")
        if self.is_v2:
            return self._at(IMAGES, V2_IMAGE_STORES[name])
        return self._at(V1_FOV_STORE) if name == "fov" else self._at(V1_SBS_STORE)

    def sbs_project(self) -> str:
        """The folder an image-store writer takes as the SBS project.

        In ``v1`` the SBS store is ``<this>/fov.ome.zarr`` with ``<this>``
        the ``sbs`` folder; in ``v2`` the store is given whole, by
        :meth:`image_store`.
        """
        return self._at(V1_SBS_FOLDER) if not self.is_v2 else self._at(IMAGES)

    def labels_stores(self, *parts: str) -> str:
        """The folder of labels-only stores (masks without images of their own):
        ``images/labels/...`` in ``v2``.

        :param parts: the subfolders.
        """
        return self._at(IMAGES, "labels", *[str(p) for p in parts])

    def sbs_raw_masks(self) -> str:
        """The folder of the SBS raw window-mask stores, one ``<plate>.ome.zarr``
        each: ``sbs_masks`` in ``v1``, ``images/labels/sbs_windows`` in ``v2``."""
        return self.labels_stores("sbs_windows") if self.is_v2 else self._at(V1_SBS_MASKS)

    def rescue_store(self, well: str) -> Tuple[str, str]:
        """``(folder, store name)`` of the labels-only store of one well's rescued cells.

        :param well: the well name.
        :returns: ``(<well>/phenotype_rescue, 'rescue')`` in ``v1``;
            ``(images/labels/rescue, <well>)`` in ``v2``. The store is
            ``<folder>/<name>.ome.zarr``.
        """
        if self.is_v2:
            return self.labels_stores("rescue"), str(well)
        return self._at(str(well), "phenotype_rescue"), "rescue"

    def illumination_model_folder(self) -> str:
        """The folder of a Make Masks illumination model:
        ``illumination`` in ``v1``, ``images/illumination.ome.zarr/model`` in ``v2``."""
        if self.is_v2:
            return self._at(IMAGES, V2_IMAGE_STORES["illumination"], "model")
        return self._at("illumination")

    def plate_image_store(self, plate: str) -> str:
        """The per-plate store of the older Measure layout, ``images/<plate>.ome.zarr``.

        :param plate: the plate name.
        :returns: the path; only a ``v1`` project can hold one.
        """
        return self._at(IMAGES, f"{plate}.ome.zarr")

    def crop_store_name(self) -> str:
        """The crop store, relative to the project, that new crops go to."""
        return f"{IMAGES}/{V2_IMAGE_STORES['crops']}" if self.is_v2 else V1_CROP_STORE

    def crop_store(self) -> str:
        """The crop store path that new crops go to."""
        return self._at(*self.crop_store_name().split("/"))

    def crop_roots(self) -> Tuple[Tuple[str, str], ...]:
        """Every crop root a project may hold, relative, newest first, with the
        suffix of its well folders. Readers look in all of them."""
        return ((f"{IMAGES}/{V2_IMAGE_STORES['crops']}", ""), (V1_CROP_STORE, ""),
                ("crops.ome.zarr", ""), ("crops", ".zarr"))

    def illumination(self) -> str:
        """Where the plate's flat-field maps are kept.

        :returns: the folder of ``flat_maps.zarr`` and ``flat_info.json``:
            ``flatfield`` in ``v1``, ``images/illumination.ome.zarr/flatfield``
            in ``v2``. The maps move with the folder; they are never rebuilt.
        """
        if self.is_v2:
            return self._at(IMAGES, V2_IMAGE_STORES["illumination"], V1_FLATFIELD)
        return self._at(V1_FLATFIELD)

    def illumination_store(self) -> str:
        """The illumination store of a ``v2`` project, or ``flatfield`` in ``v1``."""
        if self.is_v2:
            return self._at(IMAGES, V2_IMAGE_STORES["illumination"])
        return self._at(V1_FLATFIELD)

    def merged(self) -> str:
        """The per-field ``.npy`` folder: ``images/merged`` in ``v2``, ``merged`` in ``v1``."""
        return self._at(IMAGES, MERGED) if self.is_v2 else self._at(MERGED)

    def measurements(self) -> str:
        """The measurement catalog folder, ``measurements/``, in both layouts."""
        return self._at(MEASUREMENTS)

    def run_db(self) -> str:
        """The measurements locator of an OPS run, ``<project>/measurements.db``."""
        return self._at("measurements.db")

    def settings(self) -> str:
        """The settings folder, ``settings/``, in both layouts."""
        return self._at(SETTINGS)

    def logs(self) -> str:
        """The log folder: ``logs/`` in ``v2``, the project in ``v1``."""
        return self._at(LOGS) if self.is_v2 else self.project

    def reports(self, *parts: str) -> str:
        """A folder of figures and exports: ``reports/...`` in ``v2``, ``results/...`` in ``v1``.

        :param parts: the subfolders, such as the module name.
        """
        return self._at(REPORTS if self.is_v2 else V1_RESULTS, *[str(p) for p in parts])

    def cache(self, *parts: str) -> str:
        """A working folder: ``cache/...`` in ``v2``; ``v1`` keeps none and
        gives the project folder joined with ``parts``."""
        if self.is_v2:
            return self._at(CACHE, *[str(p) for p in parts])
        return self._at(*[str(p) for p in parts])

    def decode_cache(self) -> str:
        """The decode field cache store: ``decode_cache.zarr`` or ``cache/decode.zarr``."""
        return self._at(CACHE, "decode.zarr") if self.is_v2 else self._at(V1_DECODE_CACHE)

    def spill(self) -> str:
        """The folder of a run's temporary spill files: the project in ``v1``, ``cache/`` in ``v2``."""
        return self._at(CACHE) if self.is_v2 else self.project

    def genotype_work(self) -> str:
        """Where new genotypes of a finished OPS run are held until they replace the old ones
        (item 1276): ``genotype_new`` in ``v1``, ``cache/genotype_new`` in ``v2``. A
        ``genotype_new`` an earlier version left in the project is used where it is.
        """
        old = self._at(GENOTYPE_WORK)
        return self._at(CACHE, GENOTYPE_WORK) if self.is_v2 and not os.path.isdir(old) else old

    def genotype_backup(self, stamp: str, name: str) -> str:
        """Where the genotypes that were replaced at ``stamp`` are kept: beside the records
        of the run itself (:meth:`run_file`), which is the project in ``v1``.

        :param stamp: the time of the replacement.
        :param name: the well, or ``plate_<plate>``.
        """
        return os.path.join(self.run_file(f"genotype_backup_{stamp}"), name)

    def analysis_folders(self) -> List[str]:
        """The folders the profile, scoring and cluster steps of an OPS run fill, there or not."""
        return [self._at("ops_profile"), self._at("ops_scoring"), self.reports("ops_clusters")]

    def tile_index(self) -> str:
        """The tile index cache of an OPS run."""
        return self._at(CACHE, "tile_index") if self.is_v2 else self._at(V1_TILE_INDEX)

    def well_folder(self, well: str) -> str:
        """The per-well folder of an OPS run: its per-site tables, records and
        working files. ``<well>`` in ``v1``; ``measurements/wells/<well>`` in
        ``v2``, where the measurement data of the run is kept.

        :param well: the well name.
        """
        return self._at(*self.wells_folder_parts(), str(well))

    def phenotype_cells(self, well: str) -> str:
        """The folder of the per-site phenotype cell tables of a well and of their ``part_options.json``.

        :param well: the well name.
        """
        return os.path.join(self.well_folder(well), "phenotype_cells")

    def phenotype_masks(self, well: str) -> str:
        """The folder of the per-site phenotype mask records of a well.

        :param well: the well name.
        """
        return os.path.join(self.well_folder(well), "phenotype_masks")

    def run_file(self, name: str) -> str:
        """Where an OPS run keeps one of its own files: the run folder in
        ``v1``; in ``v2`` an export (:data:`REPORT_SUFFIXES`) goes to
        ``reports/ops/`` and every other file (tables, records) to
        ``measurements/run/``, which is made when missing.

        :param name: the file name, or a glob pattern or prefix of names.
        """
        name = str(name)
        if not self.is_v2:
            return self._at(name)
        parts = ((REPORTS, "ops") if name.lower().endswith(REPORT_SUFFIXES)
                 else (MEASUREMENTS, RUN_FOLDER))
        folder = self._at(*parts)
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, name)

    def wells_folder_parts(self) -> Tuple[str, ...]:
        """The folder holding the per-well folders, relative: none in ``v1``,
        ``measurements/wells`` in ``v2``."""
        return (MEASUREMENTS, WELLS) if self.is_v2 else ()

    def wells_folder(self) -> str:
        """The folder holding the per-well folders: the project in ``v1``,
        ``measurements/wells`` in ``v2``."""
        return self._at(*self.wells_folder_parts())


def project_of_db(db: Any) -> str:
    """The project folder of a measurements locator.

    :param db: ``<project>/measurements.db``, ``<project>/measurements/measurements.db``,
        ``<project>/measurements/spacr.duckdb``, the measurements folder, or
        the project folder itself.
    :returns: the project folder, absolute.
    """
    path = _norm(db)
    if os.path.basename(path) in ("measurements.db", "spacr.duckdb") or path.endswith(".db"):
        path = os.path.dirname(path)
    if os.path.basename(path) == MEASUREMENTS:
        path = os.path.dirname(path)
    return path


def layout_of(project: Any, default: Optional[str] = None) -> Layout:
    """:meth:`Layout.of`, as a function.

    :param project: the project folder.
    :param default: the layout of a project that holds neither layout.
    """
    return Layout.of(project, default)


def _match(relative: str) -> Optional[Tuple[str, str, str]]:
    """The first :data:`LEGACY_MAP` entry whose pattern matches ``relative``."""
    for pattern, target, kind in LEGACY_MAP:
        if fnmatch.fnmatchcase(relative, pattern):
            return pattern, target, kind
    return None


def _target(target: str, relative: str) -> str:
    """``target`` with ``{name}``, ``{first}`` and ``{stem}`` filled in (:data:`LEGACY_MAP`)."""
    base = relative.split("/")[-1]
    first = relative.split("/")[0]
    stem = base[:-len(".parquet")] if base.endswith(".parquet") else base
    if stem.startswith("ops_") and "_" in stem[4:]:
        stem = stem.rsplit("_", 1)[0]
    return target.replace("{name}", base).replace("{first}", first).replace("{stem}", stem)


def _md5(path: str) -> str:
    """The MD5 of one file, read in 1 MiB blocks."""
    from .checkpoint import file_hash

    return file_hash(path, "md5")


def _files(path: str) -> Iterator[str]:
    """Every file below ``path`` (or ``path`` itself), sorted, links skipped."""
    if os.path.isfile(path):
        yield path
        return
    for folder, dirs, names in os.walk(path):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(folder, name)
            if not os.path.islink(full):
                yield full


#: The working folders inside the per-well folder of a ``v1`` OPS run.
_WELL_FOLDERS = ("phenotype_masks", "phenotype_cells", "phenotype_maskpass",
                 "phenotype_rescue", "decode_cache")


def _is_well_folder(path: str) -> bool:
    """True for the per-well folder of a ``v1`` OPS run."""
    if not os.path.isdir(path):
        return False
    return (os.path.isfile(os.path.join(path, "ops_report.json"))
            or any(os.path.isdir(os.path.join(path, c)) for c in _WELL_FOLDERS))


def _entries(project: str) -> Iterator[str]:
    """The relative paths the plan places: top-level entries and the files
    and stores inside the per-well OPS folders and ``flatfield/``."""
    for name in sorted(os.listdir(project)):
        full = os.path.join(project, name)
        if name in (V1_FLATFIELD, V1_SBS_FOLDER, V1_SBS_MASKS, "illumination") and os.path.isdir(full):
            for child in sorted(os.listdir(full)):
                yield f"{name}/{child}"
            continue
        if _is_well_folder(full):
            for child in sorted(os.listdir(full)):
                inner = os.path.join(full, child)
                if os.path.isdir(inner) and child.startswith("phenotype_"):
                    for leaf in sorted(os.listdir(inner)):
                        yield f"{name}/{child}/{leaf}"
                else:
                    yield f"{name}/{child}"
            continue
        yield name


def move_plan(project: Any, *, md5: bool = True) -> List[Dict[str, Any]]:
    """The plan that moves a ``v1`` project to ``v2``, in place.

    Nothing is moved or written. Each entry of the project is placed by
    :data:`LEGACY_MAP`; an entry no pattern names is listed with kind
    ``unplaced`` so the plan never hides a file.

    :param project: the project folder.
    :param md5: compute the MD5 of every file the plan names.
    :returns: one row per entry: ``source`` (relative), ``target``,
        ``kind``, ``files``, ``bytes`` and ``md5`` (MD5 of the sorted
        ``relative-path md5`` lines of its files, or None).
    :raises FileNotFoundError: when ``project`` is not a folder.
    """
    root = _norm(project)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"no project folder at {root}")
    rows: List[Dict[str, Any]] = []
    wells = {name for name in os.listdir(root)
             if _is_well_folder(os.path.join(root, name))}
    for relative in _entries(root):
        full = os.path.join(root, *relative.split("/"))
        if not os.path.exists(full):
            continue
        found = _match(relative)
        if relative == "crops" and any(n.startswith("plate=") for n in os.listdir(full)):
            found = ("crops", "crops", KEEP)
        if found is None:
            target, kind = "", "unplaced"
        else:
            target, kind = _target(found[1], relative), found[2]
        files = list(_files(full))
        size = 0
        lines = []
        for path in files:
            size += os.path.getsize(path)
            if md5:
                lines.append(f"{os.path.relpath(path, root)} {_md5(path)}")
        digest = (hashlib.md5("\n".join(lines).encode("utf-8")).hexdigest()
                  if md5 else None)
        action = "move" if _moves(relative, target, kind) else "stay"
        first = relative.split("/")[0]
        if action == "stay" and "/" in relative and first in wells:
            target, action = "/".join((MEASUREMENTS, WELLS, relative)), "move"
        elif action == "stay" and _is_run_file(full, relative):
            target, action = _run_target(relative), "move"
        rows.append({"source": relative, "target": target, "kind": kind,
                     "files": len(files), "bytes": size, "md5": digest,
                     "action": action})
    return rows


def _guarded(name: str) -> str:
    """The file a lock file ``.<name>.lock`` guards, or ``name`` itself."""
    if name.startswith(".") and name.endswith(".lock") and len(name) > len("..lock"):
        return name[1:-len(".lock")]
    return name


def _is_run_file(full: str, relative: str) -> bool:
    """True for a file an OPS run keeps at the root of a ``v1`` run folder
    (:meth:`Layout.run_file` places it in ``v2``), or for the lock file
    beside one, ``.<name>.lock``, which follows it."""
    name = _guarded(relative)
    return ("/" not in relative and os.path.isfile(full)
            and (name.startswith("ops_") or name == "illumination_md5.json"))


def _run_target(name: str) -> str:
    """The ``v2`` place of a run file or of its lock file, relative
    (:meth:`Layout.run_file`)."""
    if _guarded(name).lower().endswith(REPORT_SUFFIXES):
        return f"{REPORTS}/ops/{name}"
    return f"{MEASUREMENTS}/{RUN_FOLDER}/{name}"


def _moves(source: str, target: str, kind: str) -> bool:
    """True for a plan entry :func:`reorganize` moves now.

    Image stores, flat maps and labels-only stores (``move``), working files
    (``cache``, except lock files and the per-well decode folders a ``v2``
    run keeps in the well folder) and the ``results`` and ``illumination``
    report folders move. :func:`move_plan` also moves everything else in a
    per-well folder to ``measurements/wells/<well>/``. Root tables, records
    and exports stay where a ``v2`` run of this version writes them too.
    """
    if not target or target.startswith(MEASUREMENTS + ":"):
        return False
    if kind == MOVE:
        return True
    if kind == CACHE_KIND:
        return not (source.endswith(".lock") or fnmatch.fnmatchcase(source, "*/decode_cache"))
    if kind == REPORT:
        return source == V1_RESULTS or source.startswith("illumination/")
    return False


def _destinations(root: str, source: str, target: str) -> Dict[str, str]:
    """``source file -> destination file`` of one moved entry, both absolute."""
    full = os.path.join(root, *source.split("/"))
    goal = os.path.join(root, *target.split("/"))
    if os.path.isfile(full):
        return {full: goal}
    return {path: os.path.join(goal, os.path.relpath(path, full))
            for path in _files(full)}


def _prune(folder: str, stop: str) -> None:
    """Remove ``folder`` and its empty parents up to ``stop``, when empty."""
    for current, dirs, names in os.walk(folder, topdown=False):
        if not os.listdir(current):
            os.rmdir(current)
    parent = os.path.dirname(folder)
    while parent.startswith(stop + os.sep) and os.path.isdir(parent) and not os.listdir(parent):
        os.rmdir(parent)
        parent = os.path.dirname(parent)


def _path_rewrites(root: str, moved: List[Dict[str, Any]], *,
                   relative: bool = True,
                   aliases: Any = ()) -> List[Tuple[str, str]]:
    """``(old prefix, new prefix)`` pairs for path values, longest first:
    each moved image entry relative (when ``relative``), and every moved
    entry absolute, under ``root`` and under each of ``aliases`` (other
    spellings of the same folder, :func:`_root_aliases`)."""
    pairs = []
    roots = [root] + [a for a in aliases if a != root]
    for row in moved:
        if row["kind"] != MOVE and relative:
            continue
        if relative:
            pairs.append((row["source"], row["target"]))
        for base in roots:
            pairs.append((os.path.join(base, *row["source"].split("/")),
                          os.path.join(base, *row["target"].split("/"))))
    return sorted(pairs, key=lambda pair: -len(pair[0]))


def _strings(value: Any) -> Iterator[str]:
    """Every string inside a JSON value."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, str):
        yield value


def _root_aliases(root: str, records: List[str]) -> List[str]:
    """Every spelling of the project folder: ``root`` (its absolute path),
    its real path (links resolved), and each prefix the JSON ``records``
    name (a ``dst_root`` written through a link) that resolves to the same
    folder. A record written as ``/a/link/run/...`` is then rewritten
    whether the project is given as ``/a/link/run`` or its real path."""
    import json

    real = os.path.realpath(root)
    found = {root, real}
    seen: Dict[str, bool] = {}

    def same(folder: str) -> bool:
        """Whether ``folder`` is the project root itself, by its real path (cached)."""
        if folder not in seen:
            seen[folder] = os.path.isdir(folder) and os.path.realpath(folder) == real
        return seen[folder]

    for path in records:
        try:
            with open(path, encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        for value in _strings(record):
            if not os.path.isabs(value):
                continue
            folder = os.path.normpath(value)
            while True:
                if same(folder):
                    found.add(folder)
                    break
                parent = os.path.dirname(folder)
                if parent == folder:
                    break
                folder = parent
    return sorted(found, key=len, reverse=True)


def _unmapped(value: str, root: str, aliases: List[str],
              moved: List[Dict[str, Any]]) -> bool:
    """True when ``value`` names a moved entry of this project (``.../<project
    folder name>/<moved source>``) under a prefix that is none of ``aliases``,
    so the rewrite could not map it."""
    if not os.path.isabs(value):
        return False
    if any(value == a or value.startswith(a + "/") for a in aliases):
        return False
    marker = "/" + os.path.basename(root) + "/"
    at = value.find(marker)
    while at >= 0:
        rest = value[at + len(marker):]
        if any(rest == r["source"] or rest.startswith(r["source"] + "/") for r in moved):
            return True
        at = value.find(marker, at + 1)
    return False


_STYLES = tuple(dict(indent=i, sort_keys=k, ensure_ascii=a, separators=sep)
                for i, sep in ((1, None), (2, None), (4, None), (None, None),
                               (None, (",", ":")))
                for k in (False, True) for a in (True, False))


def _json_style(text: str, record: Any) -> Dict[str, Any]:
    """The ``json.dump`` arguments that write ``record`` back as ``text``
    byte for byte; spaCR writers' style (``indent=1``, insertion order,
    ASCII escapes, :func:`spacr.checkpoint._atomic_json` in ``ops_engine``
    and ``crop_store``) when none does. ``newline`` keeps the final line end."""
    import json

    newline = text.endswith("\n")
    body = text[:-1] if newline else text
    for style in _STYLES:
        try:
            if json.dumps(record, **style) == body:
                return dict(style, newline=newline)
        except (TypeError, ValueError):
            continue
    return dict(indent=1, sort_keys=False, ensure_ascii=True, separators=None,
                newline=newline)


def _rewritten(value: Any, pairs: List[Tuple[str, str]]) -> Optional[str]:
    """``value`` with its moved prefix replaced, or None when it names no moved entry."""
    if not isinstance(value, str):
        return None
    for old, new in pairs:
        if value == old:
            return new
        if value.startswith(old + "/"):
            return new + value[len(old):]
    return None


def _json_records(root: str, plan: Mapping[str, str]) -> List[str]:
    """The records a reorganize may need to rewrite: every ``*.json`` and
    ``*.jsonl`` outside Zarr folders, and the moved ones with the moved
    ``*.db`` files."""
    found = set(t for t in plan.values() if t.endswith((".json", ".jsonl", ".db")))
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.endswith(".zarr"))
        found.update(os.path.join(folder, n) for n in names
                     if n.endswith((".json", ".jsonl")))
    return sorted(found)


class _Relinker:
    """Where the paths inside a project's records point after a reorganize.

    :param root: the project folder.
    :param plan: ``source file -> destination file`` of the move.
    :param moved: the moved plan rows.
    :param pairs: absolute ``(old prefix, new prefix)`` of the moved entries.
    :param swaps: ``old value -> new value``.
    :param aliases: every spelling of the project folder.
    """

    def __init__(self, root: str, plan: Mapping[str, str], moved: Any,
                 pairs: List[Tuple[str, str]], swaps: Mapping[str, str], aliases: Any):
        """Index the files and folders the project held before the move."""
        self.root = root
        self.pairs = pairs
        self.swaps = swaps
        self.moved = list(moved)
        self.aliases = list(aliases) or [root]
        self.entries = sorted(((r["source"], r["target"]) for r in self.moved),
                              key=lambda pair: -len(pair[0]))
        self.held = set()
        for path in plan:
            while path != root and path not in self.held:
                self.held.add(path)
                path = os.path.dirname(path)

    def concerns(self, text: str) -> bool:
        """False when no value of the JSON ``text`` can need a rewrite, so it is not parsed."""
        return ("\\" in text or '"../' in text
                or any(source in text for source, _target in self.entries)
                or any(old in text for old in self.swaps))

    def new_value(self, value: str, source: Optional[str], target: str) -> Optional[str]:
        """``value`` as it must read after the move, or None when it stays.

        :param value: a string of the record.
        :param source: the record's place before the move, None when it stays.
        :param target: its place after the move.
        """
        if value in self.swaps:
            return self.swaps[value]
        if os.path.isabs(value):
            return _rewritten(value, self.pairs)
        folder = os.path.dirname(source or target)
        if value.startswith("../"):
            if source is None:
                return None
            named = os.path.normpath(os.path.join(folder, value))
            return os.path.relpath(_rewritten(named, self.pairs) or named,
                                   os.path.dirname(target)).replace(os.sep, "/")
        return self._relative(value, folder, target)

    def _relative(self, value: str, folder: str, target: str) -> Optional[str]:
        """:meth:`new_value` of a path without ``/`` or ``../`` in front.

        It names a file beside the record when there is one, and an entry of
        the project otherwise (``ops_crop_source.json`` names its image store
        and masks this way). A single word is a path only when it names a
        Zarr store: ``merged`` or ``labels`` is also an ordinary word.
        """
        new = _rewritten(value, self.entries)
        if new is None or _plain_word(value):
            return None
        beside = os.path.normpath(os.path.join(folder, value))
        if folder != self.root and beside in self.held:
            moved = _rewritten(beside, self.pairs) or beside
            return os.path.relpath(moved, os.path.dirname(target)).replace(os.sep, "/")
        if os.path.normpath(os.path.join(self.root, value)) not in self.held:
            return None
        return new

    def fixed(self, value: Any, source: Optional[str], target: str,
              changed: List[str], unmapped: List[Tuple[str, str]]) -> Any:
        """A JSON value with every path in it rewritten.

        :param changed: filled with each old value.
        :param unmapped: filled with ``(target, value)`` of each path into the
            project that cannot be mapped.
        """
        if isinstance(value, dict):
            return {k: self.fixed(v, source, target, changed, unmapped)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [self.fixed(v, source, target, changed, unmapped) for v in value]
        if not isinstance(value, str) or not value:
            return value
        new = self.new_value(value, source, target)
        if new is not None and new != value:
            changed.append(value)
            return new
        if _unmapped(value, self.root, self.aliases, self.moved):
            unmapped.append((target, value))
        return value


def _relink_json(path: str, relink: _Relinker, source: Optional[str], target: str,
                 unmapped: List[Tuple[str, str]], apply: bool) -> bool:
    """Rewrite one ``*.json`` record; True when it changes."""
    import json

    from .checkpoint import _atomic_json

    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if not relink.concerns(text):
            return False
        record = json.loads(text)
    except (OSError, ValueError):
        return False
    changed: List[str] = []
    style = _json_style(text, record)
    record = relink.fixed(record, source, target, changed, unmapped)
    if changed and apply:
        _atomic_json(path, record, normalize=False, **style)
    return bool(changed)


def _relink_lines(path: str, relink: _Relinker, source: Optional[str], target: str,
                  unmapped: List[Tuple[str, str]], apply: bool) -> bool:
    """Rewrite one ``*.jsonl`` record line by line; a line that names no moved path keeps its bytes."""
    import json

    def line_after(line: str) -> str:
        """``line`` with its paths rewritten."""
        body = line.rstrip("\r\n")
        if not body or not relink.concerns(body):
            return line
        try:
            record = json.loads(body)
        except ValueError:
            return line
        before = len(changed)
        fixed = relink.fixed(record, source, target, changed, unmapped)
        if len(changed) == before:
            return line
        style = dict(_json_style(body, record), indent=None)
        style.pop("newline")
        return json.dumps(fixed, **style) + line[len(body):]

    changed: List[str] = []
    temporary = f"{path}.relink-tmp"
    try:
        with open(path, encoding="utf-8", newline="") as lines:
            if not apply:
                for line in lines:
                    line_after(line)
                return bool(changed)
            with open(temporary, "w", encoding="utf-8", newline="") as out:
                for line in lines:
                    out.write(line_after(line))
                out.flush()
                os.fsync(out.fileno())
        if changed:
            os.replace(temporary, path)
    except UnicodeDecodeError:
        return False
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return bool(changed)


def _relink_sqlite(path: str, relink: _Relinker, source: Optional[str], target: str,
                   unmapped: List[Tuple[str, str]], apply: bool) -> bool:
    """Rewrite the text values of one moved SQLite file (``artifacts.db``)."""
    from contextlib import closing

    from .database_concurrency import connect

    with open(path, "rb") as handle:
        if handle.read(16) != b"SQLite format 3\x00":
            return False
    changed: List[str] = []
    with closing(connect(path, readonly=not apply)) as conn:
        if apply:
            conn.execute("BEGIN IMMEDIATE")
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%'").fetchall()]
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            for row in conn.execute(f"PRAGMA table_info({quoted})").fetchall():
                column = '"' + str(row[1]).replace('"', '""') + '"'
                values = conn.execute(f"SELECT DISTINCT {column} FROM {quoted} "
                                      f"WHERE typeof({column}) = 'text'").fetchall()
                for (value,) in values:
                    if not relink.concerns(value):
                        continue
                    new = relink.fixed(value, source, target, changed, unmapped)
                    if new != value and apply:
                        conn.execute(f"UPDATE {quoted} SET {column} = ? "
                                     f"WHERE {column} = ?", (new, value))
        if apply:
            conn.execute("COMMIT")
    return bool(changed)


def _rewrite_records(root: str, plan: Mapping[str, str], pairs: List[Tuple[str, str]],
                     swaps: Mapping[str, str], *, aliases: Any = (),
                     moved: Any = (), unmapped: Optional[List[Tuple[str, str]]] = None,
                     apply: bool = True) -> List[str]:
    """Rewrite the paths and cut names inside the project's records.

    The records are its JSON and JSON-lines files and its moved SQLite files.
    An absolute path into a moved entry is given its new place; a relative
    path (``../...``) inside a moved record is written again so it names
    what it named from the old place (a crop store's ``spacr_commit.json``
    names its index store this way); a path relative to the project (the
    image store and masks of ``ops_crop_source.json``) is given the entry's
    new place; a value of ``swaps`` (an old ``cut_id`` or ``index_sha256``)
    becomes the new one.

    :param root: the project folder.
    :param plan: ``source file -> destination file`` of the move.
    :param pairs: absolute ``(old prefix, new prefix)`` of the moved entries.
    :param swaps: ``old value -> new value``.
    :param aliases: every spelling of the project folder (:func:`_root_aliases`).
    :param moved: the moved plan rows, to find paths the rewrite cannot map.
    :param unmapped: filled with ``(record, value)`` of each such path.
    :param apply: False reads the records where they are before the move and
        changes nothing, to fill ``unmapped``.
    :returns: the records rewritten. A record is written back with the
        ``json.dump`` arguments it was written with (:func:`_json_style`),
        so only its path strings change.
    """
    relink = _Relinker(root, plan, moved, pairs, swaps, aliases)
    origin = {target: source for source, target in plan.items()}
    listed: List[Tuple[str, str]] = []
    done = []
    for path in _json_records(root, plan):
        if not apply and path in plan:
            continue
        source = origin.get(path)
        read = path if apply or source is None else source
        kind = {".json": _relink_json, ".jsonl": _relink_lines}.get(
            os.path.splitext(path)[1], _relink_sqlite)
        if kind(read, relink, source, path, listed, apply):
            done.append(path)
    if unmapped is not None:
        unmapped.extend(listed if apply else [(origin.get(p, p), v) for p, v in listed])
    return done


def _plain_word(value: Any) -> bool:
    """True for text without a ``/`` that does not name a Zarr store:
    ``merged``, ``data`` and ``labels`` are folders but also ordinary words."""
    return isinstance(value, str) and "/" not in value and not value.endswith(".zarr")


def _rewrite_path_columns(root: str, pairs: List[Tuple[str, str]]) -> List[str]:
    """Rewrite every text value of the measurement store that names a moved
    entry, in one store transaction (:func:`spacr.store.patch_values`).

    :returns: the parts rewritten.
    """
    if not pairs:
        return []
    store_root = os.path.join(root, MEASUREMENTS)
    from . import store

    if not _has_catalog(root):
        return []
    import pyarrow as pa
    import pyarrow.parquet as pq

    patches: Dict[str, Dict[str, tuple]] = {}
    for rel in sorted(store._part_index(store_root)):
        part = pq.ParquetFile(os.path.join(store_root, rel))
        names = [f.name for f in part.schema_arrow
                 if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
        if not names:
            continue
        found: Dict[str, Tuple[List[int], List[str]]] = {}
        for name in names:
            values = part.read(columns=[name]).column(name).to_pylist()
            for row, value in enumerate(values):
                if _plain_word(value):
                    continue
                new = _rewritten(value, pairs)
                if new is not None:
                    found.setdefault(name, ([], []))
                    found[name][0].append(row)
                    found[name][1].append(new)
        if found:
            patches[rel] = {name: (rows, values) for name, (rows, values) in found.items()}
    if not patches:
        return []
    return list(store.patch_values(store_root, patches)["patched"])


def _cut_records(root: str) -> List[Tuple[str, str, str, Dict[str, Any]]]:
    """``(path, plate, well, record)`` of every ``CROPS_DONE.json`` of the
    project's crop stores."""
    import json

    found = []
    for store_name, _suffix in Layout(root, V2).crop_roots():
        pattern = os.path.join(root, *store_name.split("/"), "plate=*", "well=*", "*",
                               "CROPS_DONE.json")
        for path in sorted(glob.glob(pattern)):
            bits = path.split(os.sep)
            try:
                with open(path, encoding="utf-8") as handle:
                    done = json.load(handle)
            except (OSError, ValueError):
                continue
            found.append((path, bits[-4][len("plate="):], bits[-3][len("well="):], done))
    return found


def _has_catalog(root: str) -> bool:
    """True when the project's measurement store has its catalog."""
    from .store import CATALOG

    return os.path.isfile(os.path.join(root, MEASUREMENTS, CATALOG))


def _cut_matches(root: str, plate: str, well: str, done: Mapping[str, Any]) -> bool:
    """True when a cut record's ``index_sha256`` is that of the rows in the store now."""
    from .crops import _cut_identity

    recorded = done.get("index_sha256")
    if recorded is None or not _has_catalog(root):
        return False
    found = _cut_identity(os.path.join(root, MEASUREMENTS), plate, well,
                          done.get("options") or {})
    return found["index_sha256"] == recorded


def _restamp_cuts(root: str, records) -> Dict[str, str]:
    """Write ``cut_id`` and ``index_sha256`` again in cut records that matched
    their rows before the path columns were rewritten, so a resumed run
    still finds the crops whole (identity risk: path-valued columns).

    :returns: ``old value -> new value`` of the names that changed, for the
        run records that repeat them.
    """
    from .crops import _cut_identity
    from .ops_engine import _atomic_json

    swaps: Dict[str, str] = {}
    for path, plate, well, done in records:
        updated = dict(done)
        found = _cut_identity(os.path.join(root, MEASUREMENTS), plate, well,
                              done.get("options") or {})
        updated.update(found)
        _atomic_json(path, updated)
        for name in ("cut_id", "index_sha256"):
            if done.get(name) and done[name] != found[name]:
                swaps[str(done[name])] = found[name]
    return swaps


#: The folder, under ``logs/``, of the records :func:`reorganize` writes.
REORGANIZE_RECORDS = "reorganize"

#: Whether :func:`reorganize` may move a project. Off in 1.6.0.2: a move can
#: lose the labels of PNG crops, is not finished after a stop, and leaves the
#: paths of an unconverted ``measurements.db`` as they were. The tests of the
#: move turn it on.
_MOVE_SWITCHED_ON = False

#: What :func:`reorganize` says when it is asked to move a project.
_MOVE_REFUSED = (
    "moving a project to the new folder layout is switched off in this version, "
    "because it can lose sight of labels; nothing was changed. Use the dry run "
    "to see the plan. The project keeps working in its old layout")


def _conflicts(root: str, plan: Mapping[str, str]) -> List[str]:
    """The destinations of ``plan`` that exist already or that two sources
    share, sorted; :func:`reorganize` refuses to move while any remain."""
    counts: Dict[str, int] = {}
    for destination in plan.values():
        counts[destination] = counts.get(destination, 0) + 1
    return sorted({d for d in plan.values() if os.path.lexists(d) or counts[d] > 1})


def _file_plan(root: str, moving: List[Dict[str, Any]]) -> Dict[str, str]:
    """``source file -> destination file`` of every entry that moves."""
    plan: Dict[str, str] = {}
    for row in moving:
        plan.update(_destinations(root, row["source"], row["target"]))
    return plan


def _write_record(root: str, plan: Mapping[str, str], before: Mapping[str, str],
                  done: Mapping[str, Any]) -> str:
    """Write the record of one :func:`reorganize` that moved files.

    :returns: the record, ``logs/reorganize/<UTC time>.json``: ``moved``
        (``source``, ``target`` relative to the project and ``md5`` of each
        file), ``entries`` (the plan rows that moved), ``patched``,
        ``relinked``, ``unmapped`` and ``spacr_version``.
    """
    import json
    import time

    try:
        from . import __version__ as version
    except ImportError:
        version = None
    folder = os.path.join(Layout(root, V2).logs(), REORGANIZE_RECORDS)
    os.makedirs(folder, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = os.path.join(folder, f"{stamp}.json")
    count = 1
    while os.path.lexists(path):
        count += 1
        path = os.path.join(folder, f"{stamp}_{count}.json")
    record = {
        "spacr_version": version,
        "at_utc": stamp,
        "moved": [{"source": os.path.relpath(src, root).replace(os.sep, "/"),
                   "target": os.path.relpath(dst, root).replace(os.sep, "/"),
                   "md5": before[src]} for src, dst in sorted(plan.items())],
        "entries": [row for row in done["plan"] if row["action"] == "move"],
        "patched": [os.path.relpath(p, root).replace(os.sep, "/") if os.path.isabs(str(p))
                    else str(p) for p in done.get("patched") or ()],
        "relinked": [os.path.relpath(p, root).replace(os.sep, "/") if os.path.isabs(str(p))
                     else str(p) for p in done.get("relinked") or ()],
        "unmapped": done.get("unmapped") or [],
    }
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=1, default=str)
    os.replace(temporary, path)
    return path


def reorganize(project: Any, *, dry_run: bool = True,
               md5: Optional[bool] = None) -> Dict[str, Any]:
    """Move a ``v1`` project to ``v2``, in place; with ``dry_run`` (the
    default) only return the plan.

    Moving is switched off in this version, because it can lose sight of
    labels: ``dry_run=False`` is refused and changes nothing. The project
    keeps working in its old layout. The rest describes the move.

    Entries move with a rename on the same disk, never a copy: image
    stores into ``images/``, flat maps into the illumination store (moved,
    never rebuilt), working files into ``cache/`` and report folders into
    ``reports/``. The MD5 of every moved file is taken before and checked
    after; then the paths inside the project's JSON records are rewritten
    to name what they named before (``relinked``, :func:`_rewrite_records`). Text values of the measurement store that name a moved store
    (``crop_store`` of the crop rows, and any other path column) are
    rewritten in one store transaction. ``images/zarr.json`` marks the
    project ``v2`` last. Nothing is deleted: entries that stay (tables,
    per-well working files, records, exports) are listed with action
    ``stay``. A call that moved files writes its record,
    ``logs/reorganize/<UTC time>.json`` (:func:`_write_record`). A second
    call finishes an interrupted one; on a finished project it moves,
    rewrites and records nothing.

    :param project: the project folder.
    :param dry_run: return the plan, with ``conflicts`` (destinations that
        exist already), and change nothing; True by default.
    :param md5: compute the MD5 of each file in the plan; None
        computes them for a move only. A move checks them either way.
    :returns: ``{"plan": rows, "moved": files, "patched": parts,
        "relinked": records, "unmapped": [[record, path], ...],
        "conflicts": destinations, "record": path or None}``. Paths are
        matched under the project path as given, its real path and any
        prefix the records name that resolves to the same folder; a path
        into the project that none of these maps is listed under
        ``unmapped`` by the dry run and refuses the move.
    :raises RuntimeError: with ``dry_run`` False, in this version.
    :raises FileExistsError: when a destination file exists already;
        nothing is moved then.
    :raises ValueError: when a record names a path into the project that
        cannot be mapped; nothing is moved then.
    :raises OSError: when a moved file's MD5 changed.
    """
    if not dry_run and not _MOVE_SWITCHED_ON:
        raise RuntimeError(_MOVE_REFUSED)
    root = _norm(project)
    rows = move_plan(root, md5=(not dry_run) if md5 is None else bool(md5))
    moving = [r for r in rows if r["action"] == "move"]
    plan = _file_plan(root, moving)
    conflicts = _conflicts(root, plan)
    aliases = _root_aliases(root, _json_records(root, {})) if plan else [root]
    unmapped: List[Tuple[str, str]] = []
    if plan:
        _rewrite_records(root, plan, _path_rewrites(root, moving, relative=False,
                                                    aliases=aliases),
                         {}, aliases=aliases, moved=moving, unmapped=unmapped, apply=False)
    if dry_run:
        return {"plan": rows, "moved": 0, "patched": [], "relinked": [],
                "unmapped": [list(pair) for pair in unmapped],
                "conflicts": [os.path.relpath(c, root) for c in conflicts], "record": None}
    if conflicts:
        raise FileExistsError(f"reorganize would overwrite {conflicts[0]}; "
                              "nothing was moved")
    if unmapped:
        raise ValueError(f"reorganize cannot rewrite {len(unmapped)} path(s) into the "
                         f"project; first: {unmapped[0][1]} in {unmapped[0][0]}; "
                         "nothing was moved")
    if not plan:
        if not Layout.of(root).is_v2:
            start(root, {LAYOUT_SETTING: V2})
        return {"plan": rows, "moved": 0, "patched": [], "relinked": [], "unmapped": [],
                "conflicts": [], "record": None}
    records = _cut_records(root)
    intact = [path for path, plate, well, done in records
              if _cut_matches(root, plate, well, done)]
    before = {src: _md5(src) for src in plan}
    for row in moving:
        full = os.path.join(root, *row["source"].split("/"))
        goal = os.path.join(root, *row["target"].split("/"))
        os.makedirs(os.path.dirname(goal), exist_ok=True)
        if not os.path.lexists(goal):
            os.rename(full, goal)
            continue
        for src, dst in _destinations(root, row["source"], row["target"]).items():
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.rename(src, dst)
        _prune(full, root)
    changed = [dst for src, dst in plan.items() if _md5(dst) != before[src]]
    if changed:
        raise OSError(f"MD5 of {changed[0]} changed in the move")
    for name in (V1_SBS_FOLDER, V1_SBS_MASKS, V1_FLATFIELD, "illumination"):
        folder = os.path.join(root, name)
        if os.path.isdir(folder) and not any(_files(folder)):
            _prune(folder, root)
    for row in moving:
        parent = os.path.dirname(os.path.join(root, *row["source"].split("/")))
        while parent != root and os.path.isdir(parent) and not any(_files(parent)):
            _prune(parent, root)
            parent = os.path.dirname(parent)
    if _has_catalog(root):
        from .store_seal import unseal

        unseal(os.path.join(root, MEASUREMENTS))
    patched = _rewrite_path_columns(root, _path_rewrites(root, moving, aliases=aliases))
    moved_records = [(plan.get(path, path),) + tuple(rest) for path, *rest in records
                     if path in intact]
    swaps = _restamp_cuts(root, moved_records) if patched else {}
    relinked = _rewrite_records(root, plan, _path_rewrites(root, moving, relative=False,
                                                           aliases=aliases),
                                swaps, aliases=aliases, moved=moving, unmapped=unmapped)
    start(root, {LAYOUT_SETTING: V2})
    _seal(Layout.of(root))
    done = {"plan": rows, "moved": len(plan), "patched": patched, "relinked": relinked,
            "unmapped": [list(pair) for pair in unmapped], "conflicts": []}
    done["record"] = _write_record(root, plan, before, done)
    return done


def format_plan(rows: List[Dict[str, Any]]) -> str:
    """The plan as text, one line per entry and a total per kind.

    :param rows: from :func:`move_plan`.
    """
    lines = [f"{'kind':<9} {'files':>7} {'bytes':>14}  {'md5':<32}  source -> target"]
    totals: Dict[str, List[int]] = {}
    for row in rows:
        lines.append(f"{row['kind']:<9} {row['files']:>7} {row['bytes']:>14}  "
                     f"{row['md5'] or '-':<32}  {row['source']} -> {row['target'] or '?'}")
        total = totals.setdefault(row["kind"], [0, 0, 0])
        total[0] += 1
        total[1] += row["files"]
        total[2] += row["bytes"]
    lines.append("")
    for kind in sorted(totals):
        entries, files, size = totals[kind]
        lines.append(f"{kind:<9} {entries} entries, {files} files, {size} bytes")
    return "\n".join(lines)
