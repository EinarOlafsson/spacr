"""Run the full OPS phases on the Cell Painting Gallery cropped-site layout (item 1058, alpha).

The cropped sites of PERISCOPE (cpg0021) are already one field each, so the
standard OPS phases need no stitching and no registration here. This module
maps the layout onto the inputs those phases already read and lets
:func:`spacr.ops_engine.run_ops` run them unchanged:

* the sequencing planes of each site become a ``cycle -> site -> channel ->
  path`` index (``DAPI`` for ``Cycle01_DAPI``, one token per base);
* the painting planes become the phenotype index of the well
  (``DAPI``, ``PHALLOIDIN``, ``MITO``, ``ER``, ``WGA``);
* the placement phases write the same ``ops_geometry`` and ``ops_phenotype``
  rows a stitch and a phenotype placement would write: every site is a tile of
  its own, laid out in a grid with a gap wider than a segmentation window, and
  the phenotype field of a site is its own sequencing tile (scale 1, no
  rotation) moved by PERISCOPE's logged painting-to-sequencing shift.

Everything after the placement (objects, ph_flatfield, ph_segment,
ph_measure, aggregate and the rest) is the engine's own code, so each well's
``ops_report.json`` carries the same provenance block, with the md5 of the
Cellpose weights of every role that ran. The spacer-prefix decode
(``prefix_decode``) reads the cell labels ``ph_segment`` stored, in the
painting frame.
"""
from __future__ import annotations

import contextvars
import json
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from .project_layout import reports_dir as _reports_dir

_PREPARED: contextvars.ContextVar = contextvars.ContextVar("cpg_full_prepared", default=None)

GRID_GAP_PX = 256

#: The ``object_id`` of a cell is ``site * OBJECT_ID_STEP + label`` (item 1221).
OBJECT_ID_STEP = 1_000_000

_PAINTING_TOKENS = {"CORRDNA": "DAPI", "CORRPHALLOIDIN": "PHALLOIDIN", "CORRMITO": "MITO",
                    "CORRER": "ER", "CORRWGA": "WGA"}


def painting_token(channel: str) -> str:
    """The channel name the phenotype phases use for a painting folder.

    :param channel: a folder such as ``CorrDNA``.
    :returns: ``DAPI`` for the nuclear stain, else the stain upper-cased.
    """
    name = str(channel).strip()
    known = _PAINTING_TOKENS.get(name.upper())
    if known:
        return known
    return (name[4:] if name.lower().startswith("corr") else name).upper()


def current() -> Optional["Prepared"]:
    """The layout of the cropped-site run in progress, or None."""
    return _PREPARED.get()


class Prepared:
    """One cropped-site run mapped onto the tile inputs of the OPS phases.

    :param settings: the OPS settings with ``ops_layout`` ``'cpg_cropped'``.
    """

    def __init__(self, settings: Mapping[str, Any]):
        """Check the cropped-site index of ``settings`` and keep it with the settings."""
        from .cpg_cropped import cpg_site_index

        checked = cpg_site_index(settings)
        self.settings = dict(settings)
        self.pinned = checked["pinned"]
        self.frame: pd.DataFrame = checked["index"]
        self.root = self.pinned["cpg_root"]
        self.plate = str(settings.get("plate") or self.frame["plate"].iloc[0])
        self.channels = [painting_token(c) for c in self.pinned["cpg_phenotype_channels"]]
        self.index: Dict[str, Dict[int, Dict[int, Dict[str, str]]]] = {}
        self.phenotype: Dict[str, Dict[int, Dict[int, Dict[str, str]]]] = {}
        self.folders: Dict[str, str] = {}
        self.sites: Dict[str, List[int]] = {}
        self._placed: Dict[tuple, Dict[str, Any]] = {}
        painting = dict(zip(self.pinned["cpg_phenotype_channels"], self.channels))
        for (well_id, well), rows in self.frame.groupby(["well_id", "well"], sort=True):
            cycles: Dict[int, Dict[int, Dict[str, str]]] = {}
            fields: Dict[int, Dict[str, str]] = {}
            for row in rows.itertuples():
                if row.modality == "phenotype":
                    fields.setdefault(int(row.site), {})[painting.get(row.channel, row.channel)] = row.path
                else:
                    token = "DAPI" if row.base == "DAPI" else row.base
                    cycles.setdefault(int(row.cycle), {}).setdefault(int(row.site), {})[token] = row.path
            self.index[well_id] = cycles
            self.phenotype[well_id] = {1: fields}
            self.folders[well_id] = well
            self.sites[well_id] = sorted(fields)

    @property
    def wells(self) -> List[str]:
        """The engine names of the wells, as ``W1``."""
        return sorted(self.index)

    def tile_shape(self, well: str) -> tuple:
        """The ``(height, width)`` of the well's tiles, from a TIFF header.

        :param well: the engine well name.
        :returns: the tile height and width.
        """
        rows = self.frame[(self.frame["well_id"] == well) & (self.frame["modality"] == "phenotype")]
        height, width = (int(v) for v in str(rows["shape"].iloc[0]).split("x")[:2])
        return height, width

    def shift(self, well: str, site: int) -> Dict[str, Any]:
        """The painting-to-sequencing shift of one site (never a silent zero).

        :param well: the engine well name.
        :param site: the site.
        :returns: the record of :func:`spacr.cpg_cropped.painting_to_sbs_shift`.
        """
        from .cpg_cropped import painting_to_sbs_shift

        return painting_to_sbs_shift(
            self.frame, self.plate, well, site, cpg_root=self.root,
            source=str(self.settings.get("cpg_align_source") or "periscope_logged"),
            template=self.settings.get("cpg_align_table"))

    def place_stitch(self, db: str, well: str) -> Dict[str, Any]:
        """Write the ``ops_geometry`` rows: one tile per site on a gapped grid.

        :param db: the measurements database.
        :param well: the engine well name.
        :returns: the stitch report.
        """
        from .ops_engine import _replace_well_rows

        if ("stitch", well) in self._placed:
            return self._placed[("stitch", well)]
        height, width = self.tile_shape(well)
        sites = self.sites[well]
        columns = int(np.ceil(np.sqrt(len(sites))))
        rows = []
        for number, site in enumerate(sites):
            row, column = divmod(number, columns)
            rows.append({"plate": self.plate, "well": well, "cycle": 1, "site": site,
                         "y": float(row * (height + GRID_GAP_PX)),
                         "x": float(column * (width + GRID_GAP_PX)),
                         "origin_y": 0.0, "origin_x": 0.0,
                         "tile_height": height, "tile_width": width})
        _replace_well_rows(db, "ops_geometry", pd.DataFrame(rows), self.plate, well)
        self._placed[("stitch", well)] = {"placement": "cpg_cropped", "sites": len(sites), "placed": len(sites),
                "grid_columns": columns, "gap_px": GRID_GAP_PX, "edges_proposed": None,
                "edges_accepted": None}
        return self._placed[("stitch", well)]

    def place_phenotype(self, db: str, well: str) -> Dict[str, Any]:
        """Write the ``ops_phenotype`` rows: each field on its own tile, moved by its logged shift.

        :param db: the measurements database.
        :param well: the engine well name.
        :returns: the phenotype report.

        No anchor is aligned, so ``alignment_residual_px`` and
        ``raster_residual_px`` are null, also over an earlier aligned
        placement of the well (item 1211).
        """
        from .ops_engine import (_PH_UNALIGNED_RESIDUALS, _placements,
                                 _ph_transform_columns, _replace_well_rows)

        if ("phenotype", well) in self._placed:
            return self._placed[("phenotype", well)]
        placements, shape = _placements(db, self.plate, well)
        rows = []
        shifts = {}
        for site in self.sites[well]:
            found = self.shift(well, site)
            shifts[site] = (int(found["dy"]), int(found["dx"]))
            y, x = placements[site]
            rows.append({"plate": self.plate, "well": well, "site": site,
                         "centre_y": y + shape[0] / 2.0 + shifts[site][0],
                         "centre_x": x + shape[1] / 2.0 + shifts[site][1],
                         "sbs_site": site, "is_anchor": 0, "inliers": 0,
                         "alignment_residual_px": float("nan"),
                         "raster_residual_px": float("nan")})
        frame = _ph_transform_columns(pd.DataFrame(rows), 1.0, 0.0, shape)
        frame["transform_source"] = "cpg_cropped"
        _replace_well_rows(db, "ops_phenotype", frame, self.plate, well,
                           allow_nulled=_PH_UNALIGNED_RESIDUALS)
        self._placed[("phenotype", well)] = {
            "placement": "cpg_cropped", "fields": len(rows), "fields_mapped": len(rows),
            "painting_shift_px": {str(k): list(v) for k, v in shifts.items()},
            "ops_phenotype_rows": len(rows)}
        return self._placed[("phenotype", well)]

    def prefix_decode(self, settings: Mapping[str, Any], well: str, destination: str,
                      report=None) -> Dict[str, Any]:
        """Decode one well from the cell labels ``ph_segment`` stored (painting frame).

        :param settings: the OPS settings of the run.
        :param well: the engine well name.
        :param destination: ``dst_root``.
        :param report: progress callback.
        :returns: the report of :func:`spacr.ops_prefix.run_prefix_decode`.
        """
        from .ops_engine import _require_ph_masks
        from .ops_prefix import STORE_TEMPLATE, run_prefix_decode

        masks = _require_ph_masks(destination, self.plate, well, settings,
                                  self.sites[well], phase="prefix_decode")
        chosen = dict(settings)
        chosen.update({
            "cpg_wells": [self.folders[well]],
            "cpg_sites": [s for s in self.sites[well] if int(s) in masks],
            "ops_prefix_masks": STORE_TEMPLATE + destination,
            "ops_prefix_masks_frame": "painting"})
        decoded = run_prefix_decode(chosen, report=report)
        decoded["stored"] = self.store_calls(well, destination, masks)
        return decoded

    def store_calls(self, well: str, destination: str, masks: Mapping[int, str]) -> Dict[str, int]:
        """Write the decode of one well to the store tables ``ops_objects`` and ``ops_barcodes`` (item 1221).

        The decode assigns its reads to the phenotype cells themselves, so a
        cell is its own sequencing object: ``object_id`` is
        ``site * OBJECT_ID_STEP + label``. ``ops_objects`` gets every cell of
        the masks with its nucleus centroid in the well frame, also over the
        rows of an earlier ``objects`` phase; ``ops_barcodes`` gets the cells
        with a guide, ``mapped_guide`` being the called prefix. Decoy calls
        are no guides and stay out.

        :param well: the engine well name.
        :param destination: ``dst_root``.
        :param masks: site to the stored masks of the field.
        :returns: ``{"objects", "calls"}``, the rows written.
        :raises ValueError: when a call names a cell the masks do not hold, or
            the masked fields have no stored position.
        """
        from .ops_engine import _replace_well_rows, _well_rows
        from .ports import run_db_path
        from .tabular import read_table

        db = run_db_path(destination)
        placed = _well_rows(db, "ops_phenotype", self.plate, well)
        if not masks:
            return {"objects": 0, "calls": 0}
        if placed is None or placed.empty:
            raise ValueError(f"the store of {destination} holds no field positions of "
                             f"{self.plate} {well}; run ph_segment first")
        placed = placed.set_index("site")
        rows = []
        height, width = self.tile_shape(well)
        ordered = sorted(masks)
        for site, found in zip(ordered, _field_boxes([masks[site] for site in ordered],
                                                     height * width, self.settings)):
            place = placed.loc[site]
            top = float(place["centre_y"]) - float(place["field_height"]) / 2.0
            left = float(place["centre_x"]) - float(place["field_width"]) / 2.0
            rows.append(pd.DataFrame({
                "plate": self.plate, "well": well,
                "object_id": int(site) * OBJECT_ID_STEP + found["label"],
                "centroid_x": found["x"] + left, "centroid_y": found["y"] + top,
                "area": found["area"],
                "bbox_top": found["top"] + round(top), "bbox_left": found["left"] + round(left),
                "bbox_bottom": found["bottom"] + round(top),
                "bbox_right": found["right"] + round(left),
                "window_top": round(top), "window_left": round(left), "n_observations": 1}))
        objects = pd.concat(rows, ignore_index=True)
        calls = read_table(os.path.join(_reports_dir(destination), "ops_prefix",
                                        f"cells_{self.plate}_{well}.csv"))
        calls = calls[calls["guide"].fillna("") != ""]
        if "decoy" in calls.columns:
            calls = calls[~calls["decoy"].astype(bool)]
        ids = calls["site"].astype(np.int64) * OBJECT_ID_STEP + calls["cell"].astype(np.int64)
        unknown = int((~ids.isin(objects["object_id"])).sum())
        if unknown:
            raise ValueError(f"{unknown} of {len(calls)} called cells of {self.plate} {well} are not "
                             "in the stored masks; run ph_segment and prefix_decode on the same fields")
        barcodes = pd.DataFrame({
            "plate": self.plate, "well": well, "object_id": ids.to_numpy(),
            "barcode": calls["prefix"].astype(str).to_numpy(), "quality": np.nan,
            "n_reads": calls["reads"].astype(np.int64).to_numpy(),
            "n_agreeing": calls["top_reads"].astype(np.int64).to_numpy(),
            "fraction": calls["top_share"].astype(float).to_numpy(),
            "n_cycles": calls["prefix"].astype(str).str.len().to_numpy(),
            "mapped_guide": calls["prefix"].astype(str).to_numpy(), "call_source": "read"})
        _replace_well_rows(db, "ops_objects", objects, self.plate, well)
        _replace_well_rows(db, "ops_barcodes", barcodes, self.plate, well)
        return {"objects": int(len(objects)), "calls": int(len(barcodes))}

    def merge(self, db: str, well: str, settings: Mapping[str, Any],
              destination: str) -> Dict[str, Any]:
        """Write ``ops_merge``: every phenotype cell linked to its own object (item 1221).

        Nothing is matched: :meth:`store_calls` made each cell its own
        sequencing object. The ownership columns are joined as after a match.
        A well decoded before item 1221 has no stored calls; they are stored
        first from its ``results/ops_prefix`` table.

        :param db: the measurements database.
        :param well: the engine well name.
        :param settings: the OPS settings of the run.
        :param destination: ``dst_root``.
        :returns: the merge report.
        :raises ValueError: when the well has no masks for a site.
        """
        from .ops_engine import (_ph_with_owner_provenance, _replace_well_rows,
                                 _require_ph_masks, _well_rows)

        calls = _well_rows(db, "ops_barcodes", self.plate, well)
        if calls is None or calls.empty:
            self.store_calls(well, destination, _require_ph_masks(
                destination, self.plate, well, settings, self.sites[well], phase="merge"))
        objects = _well_rows(db, "ops_objects", self.plate, well)
        ids = objects["object_id"].astype(np.int64)
        frame = pd.DataFrame({"plate": self.plate, "well": well, "site": ids // OBJECT_ID_STEP,
                              "label": ids % OBJECT_ID_STEP, "object_id": ids, "distance": 0.0,
                              "refined": 0})
        frame = _ph_with_owner_provenance(frame, destination, [well], settings)
        _replace_well_rows(db, "ops_merge", frame, self.plate, well)
        return {"route": "cpg_cropped", "links": int(len(frame)),
                "fields": int(frame["site"].nunique())}


def cell_boxes(masks: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Label, nucleus centroid, cell area and bounding box of every cell of a field (item 1221).

    :param masks: the ``cells`` and ``nuclei`` label images; a nucleus has the
        label of its cell.
    :returns: one row per cell: ``label, y, x, area, top, left, bottom,
        right``, the last two exclusive. A cell without nucleus pixels gets
        its own centroid.
    """
    from .measure import _safe_morphology_table

    names = {"label": "label", "area": "area", "bbox-0": "top", "bbox-1": "left",
             "bbox-2": "bottom", "bbox-3": "right", "centroid-0": "y", "centroid-1": "x"}
    cells = _safe_morphology_table(np.asarray(masks["cells"]),
                                   ("label", "area", "bbox", "centroid")).rename(columns=names)
    nuclei = _safe_morphology_table(np.asarray(masks["nuclei"]),
                                    ("label", "centroid")).rename(columns=names)
    centre = nuclei.set_index("label").reindex(cells["label"])
    for axis in ("y", "x"):
        cells[axis] = np.where(centre[axis].isna(), cells[axis], centre[axis])
    return cells.astype({"label": np.int64, "area": np.int64})


def _mask_boxes(path: str) -> pd.DataFrame:
    """:func:`cell_boxes` of one stored mask set.

    :param path: the stored masks of a field.
    """
    from .ops_engine import _ph_read_masks

    return cell_boxes(_ph_read_masks(path))


#: The fewest fields a process of :func:`_field_boxes` is started for, and its RAM as a
#: multiple of a field's two label images in 32 bits (item 1224).
_BOX_FIELDS, _BOX_WORKER_RAM = 4, 4.5


def _field_boxes(paths: Sequence[str], pixels: int, settings: Mapping[str, Any]
                 ) -> Iterator[pd.DataFrame]:
    """The :func:`cell_boxes` table of every field, in order, from ``n_workers`` processes (item 1224).

    :param paths: the stored masks of each field.
    :param pixels: the pixels of a field.
    :param settings: read for ``n_workers`` and ``ram_guard``.
    :returns: an iterator of one table per field.
    """
    from .ops_settings import ops_setting
    from .resource_log import _guard_workers, _parallel_process_executor

    workers = max(1, min(int(ops_setting(settings, "n_workers")), len(paths) // _BOX_FIELDS))
    if workers > 1:
        workers = max(1, int(_guard_workers("ops_prefix", workers, 8 * pixels, settings=settings,
                                            multiplier=_BOX_WORKER_RAM)))
    if workers == 1:
        yield from map(_mask_boxes, paths)
        return
    import multiprocessing

    with _parallel_process_executor(
            workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(_mask_boxes, paths)


def run_cpg_full(settings: Mapping[str, Any], phases: Sequence[str],
                 report=None) -> Dict[str, Any]:
    """Run the OPS phases on a cropped-site layout (item 1058, alpha).

    :param settings: the OPS settings with ``ops_layout`` ``'cpg_cropped'``.
    :param phases: the phases asked for: any of the engine's phases, and the
        cropped-site phases ``cpg_index``, ``cpg_merged`` and
        ``prefix_decode``.
    :param report: progress callback.
    :returns: the result of :func:`spacr.ops_engine.run_ops`.
    """
    from .ops_engine import run_ops

    prepared = Prepared(settings)
    if not settings.get("dst_root"):
        raise ValueError("the cropped-site phases need dst_root")
    chosen = dict(settings)
    chosen.update({
        "genotype_source": prepared.root, "phenotype_source": prepared.root,
        "plate": prepared.plate,
        "ops_base_channels": "G,T,A,C",
        "ops_ph_channels": ",".join(prepared.channels),
        "ops_ph_cell_channel": "PHALLOIDIN",
        "ops_design": settings.get("ops_design") or settings.get("ops_library")})
    wanted = list(phases)
    engine = ["stitch", "phenotype"] + [p for p in wanted if p not in ("stitch", "phenotype")]
    from .ports import run_db_path

    db = run_db_path(str(settings["dst_root"]))
    os.makedirs(str(settings["dst_root"]), exist_ok=True)
    for well in prepared.wells:
        prepared.place_stitch(db, well)
        prepared.place_phenotype(db, well)
    token = _PREPARED.set(prepared)
    try:
        return run_ops(chosen, phases=engine)
    finally:
        _PREPARED.reset(token)


#: The phases that complete a run segmented, measured and decoded before item 1221.
COMPLETE_PHASES = ("ph_masks", "ph_ownership", "merge", "aggregate", "ph_tables",
                   "ph_crops", "report")


def complete_cpg_run(settings_file: str, *, delete_old: bool = False,
                     report=None) -> Dict[str, Any]:
    """Turn a finished cropped-site run of an earlier version into a complete project (item 1221).

    The stored masks, cell tables and decode are used as they are; nothing is
    segmented, measured or decoded again. :data:`COMPLETE_PHASES` store the
    calls, links and tables and write the images to ``fov.ome.zarr``; the
    ``.npz`` masks are then copied into it, each array read back and compared
    (:func:`spacr.ops_field_store.migrate_masks_to_field`).

    :param settings_file: the settings file of the run; ``dst_root`` in it is
        the run folder.
    :param delete_old: delete each ``.npz`` mask file after its copy was found equal.
    :param report: progress callback.
    :returns: ``{"run", "masks", "deleted"}``.
    :raises ValueError: when a mask has no stored image, or a copy differs.
    """
    from .ops_engine import _ph_mask_paths
    from .ops_field_store import migrate_masks_to_field
    from .ops_settings import ops_defaults

    with open(settings_file, encoding="utf-8") as handle:
        run = {**ops_defaults(json.load(handle)), "ops_ph_image_format": "ome-zarr"}
    destination = str(run.get("dst_root") or "")
    prepared = Prepared(run)
    done = run_cpg_full(run, COMPLETE_PHASES, report=report)
    old = {well: {site: path for site, path in _ph_mask_paths(
        destination, prepared.plate, well, run).items() if path.endswith(".npz")}
        for well in prepared.wells}
    masks = migrate_masks_to_field(destination, prepared.plate, prepared.wells)
    without = {w: m["no_image"] for w, m in masks["wells"].items() if m["no_image"]}
    if without:
        raise ValueError(f"fov.ome.zarr holds no image for these masked fields: {without}")
    deleted = 0
    if delete_old:
        for well, paths in old.items():
            copied = set(masks["wells"][well]["migrated"])
            for site, path in paths.items():
                if site in copied:
                    os.remove(path)
                    deleted += 1
    return {"run": done, "masks": masks, "deleted": deleted}
