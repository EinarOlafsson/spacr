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
  rows a stitch and a phenotype placement would write: the crops are tiles of
  one stitched well image, so every site is placed at its true position in
  the well's crop grid (:func:`spacr.cpg_cropped.crop_grid`, item 1229), and
  the phenotype field of a site is its sequencing tile (scale 1, no rotation)
  moved by PERISCOPE's logged painting-to-sequencing shift, checked against
  the images (:func:`spacr.cpg_cropped.check_painting_shift`).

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
        self.shifts: Dict[str, Dict[int, Dict[str, Any]]] = {}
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

    def grid(self, well: str) -> Dict[str, Any]:
        """The well's crop grid (:func:`spacr.cpg_cropped.crop_grid`, item 1229).

        :param well: the engine well name.
        """
        from .cpg_cropped import crop_grid

        return crop_grid(self.frame, self.plate, self.folders[well])

    def shift(self, well: str, site: int, prior: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """The painting-to-sequencing shift of one site (never a silent zero).

        :param well: the engine well name.
        :param site: the site.
        :param prior: the shift the site's checked neighbours give, for the
            anchored search of the check (item 1241); None skips it.
        :returns: the record of :func:`spacr.cpg_cropped.painting_to_sbs_shift`.
        """
        from .cpg_cropped import painting_to_sbs_shift

        return painting_to_sbs_shift(
            self.frame, self.plate, well, site, cpg_root=self.root,
            source=str(self.settings.get("cpg_align_source") or "periscope_logged"),
            template=self.settings.get("cpg_align_table"), grid=self.grid(well),
            prior=prior)

    def neighbour_shift(self, well: str, site: int,
                        found: Mapping[int, Mapping[str, Any]]) -> Optional[tuple]:
        """The median checked shift of the crops around a site in the well's crop grid (item 1241).

        :param well: the engine well name.
        :param site: the site.
        :param found: the checked shifts of the well's other sites.
        :returns: ``(dy, dx)`` of the up to 8 crops one pitch or less away
            that have a checked shift, or None when none has.
        """
        from .cpg_cropped import crop_origin

        grid = self.grid(well)
        here = crop_origin(grid, site)
        pitch = grid["pitch"]
        near = [r for s, r in found.items() if int(s) != int(site)
                and abs(crop_origin(grid, s)[0] - here[0]) <= pitch[0]
                and abs(crop_origin(grid, s)[1] - here[1]) <= pitch[1]]
        if not near:
            return None
        return (int(np.median([r["dy"] for r in near])), int(np.median([r["dx"] for r in near])))

    def well_shifts(self, well: str) -> Dict[int, Dict[str, Any]]:
        """The checked shift of every site of a well, once per run (item 1229).

        A site whose logged shift fails the image check and that no measured
        shift fits is checked again with the median shift of the checked crops
        around it as the prior of the anchored search (item 1241,
        :func:`spacr.cpg_cropped.check_painting_shift`, ``check``
        ``'anchored'``); an anchored site is placed and decoded like any
        other. A site the anchored search refuses too (``check``
        ``'refused'``, its ``reason`` naming why) is placed at that
        neighbours' shift, else at the median shift of the well's sites
        (``source`` ``'neighbour_median'`` or ``'well_median'``), so the
        mosaic stays the well's, and is not decoded: its cells get no reads
        (:meth:`prefix_decode`).

        :param well: the engine well name.
        :returns: ``{site: record}``.
        :raises ValueError: when no site of the well has a usable shift.
        """
        if well in self.shifts:
            return self.shifts[well]
        found: Dict[int, Dict[str, Any]] = {}
        refused: Dict[int, str] = {}
        for site in self.sites[well]:
            try:
                found[site] = self.shift(well, site)
            except ValueError as exc:
                if "refusing the site" not in str(exc) or "does not fit the images" not in str(exc):
                    raise
                refused[site] = str(exc)
        if not found:
            raise ValueError(f"{self.plate} {well}: no site has a painting shift that fits the "
                             f"images; {next(iter(refused.values()), '')}")
        dy = int(np.median([r["dy"] for r in found.values()]))
        dx = int(np.median([r["dx"] for r in found.values()]))
        checked = dict(found)
        for site in sorted(refused):
            near = self.neighbour_shift(well, site, checked)
            prior = near or (dy, dx)
            try:
                found[site] = self.shift(well, site, prior=prior)
                continue
            except ValueError as exc:
                if "refusing the site" not in str(exc) or "does not fit the images" not in str(exc):
                    raise
                refused[site] = str(exc)
            found[site] = {"dy": int(prior[0]), "dx": int(prior[1]),
                           "source": "well_median" if near is None else "neighbour_median",
                           "check": "refused", "reason": refused[site]}
        self.shifts[well] = {site: found[site] for site in sorted(found)}
        return self.shifts[well]

    def overlap_check(self, placed: pd.DataFrame, well: str) -> Dict[str, Any]:
        """:func:`field_overlap_check` of a well's placement against its crop grid (item 1229).

        :param placed: the well's ``ops_phenotype`` rows.
        :param well: the engine well name.
        """
        from .cpg_cropped import crop_origin

        grid = self.grid(well)
        half = (grid["pitch"][0] / 2.0, grid["pitch"][1] / 2.0)
        positions = {int(s): (crop_origin(grid, s)[0] + half[0], crop_origin(grid, s)[1] + half[1])
                     for s in placed["site"]}
        return field_overlap_check(placed, positions)

    def place_stitch(self, db: str, well: str) -> Dict[str, Any]:
        """Write the ``ops_geometry`` rows: each site at its true position in the well's crop grid.

        The crops are tiles of one stitched well image (item 1229), so a site
        is placed where its crop lies in that image
        (:func:`spacr.cpg_cropped.crop_origin`): sites next to each other in
        the mosaic are next to each other in the well.

        :param db: the measurements database.
        :param well: the engine well name.
        :returns: the stitch report.
        """
        from .cpg_cropped import crop_origin
        from .ops_engine import _replace_well_rows

        if ("stitch", well) in self._placed:
            return self._placed[("stitch", well)]
        height, width = self.tile_shape(well)
        grid = self.grid(well)
        sites = self.sites[well]
        rows = []
        for site in sites:
            y, x = crop_origin(grid, site)
            rows.append({"plate": self.plate, "well": well, "cycle": 1, "site": site,
                         "y": float(y), "x": float(x), "origin_y": 0.0, "origin_x": 0.0,
                         "tile_height": height, "tile_width": width})
        _replace_well_rows(db, "ops_geometry", pd.DataFrame(rows), self.plate, well)
        self._placed[("stitch", well)] = {
            "placement": "cpg_cropped", "sites": len(sites), "placed": len(sites),
            "grid_rows": grid["rows"], "grid_columns": grid["columns"],
            "grid_order": grid["order"], "pitch_px": list(grid["pitch"]),
            "edges_proposed": None, "edges_accepted": None}
        return self._placed[("stitch", well)]

    def place_phenotype(self, db: str, well: str) -> Dict[str, Any]:
        """Write the ``ops_phenotype`` rows: each field on its own tile, moved by its checked shift.

        :param db: the measurements database.
        :param well: the engine well name.
        :returns: the phenotype report.

        No anchor is aligned, so ``alignment_residual_px`` and
        ``raster_residual_px`` are null, also over an earlier aligned
        placement of the well (item 1211). A site still refused after the
        anchored search (``check`` ``'refused'``, item 1241) gets
        ``transform_source`` :data:`spacr.ops_engine._PH_UNCHECKED_PLACEMENT`,
        so a copy in a checked field is preferred over its copies (item 1240).
        A well with sites the anchored search placed lists them in
        ``painting_shift_anchored``; a well with refused sites gives the
        reason and the placement source of each in
        ``painting_shift_refused_reason`` and ``painting_shift_refused_source``.
        Wells with neither carry neither key.
        """
        from .ops_engine import (_PH_UNALIGNED_RESIDUALS, _PH_UNCHECKED_PLACEMENT,
                                 _placements, _ph_transform_columns,
                                 _replace_well_rows)

        if ("phenotype", well) in self._placed:
            return self._placed[("phenotype", well)]
        placements, shape = _placements(db, self.plate, well)
        rows = []
        shifts = {}
        checked = self.well_shifts(well)
        for site in self.sites[well]:
            found = checked[site]
            shifts[site] = (int(found["dy"]), int(found["dx"]))
            y, x = placements[site]
            rows.append({"plate": self.plate, "well": well, "site": site,
                         "centre_y": y + shape[0] / 2.0 + shifts[site][0],
                         "centre_x": x + shape[1] / 2.0 + shifts[site][1],
                         "sbs_site": site, "is_anchor": 0, "inliers": 0,
                         "alignment_residual_px": float("nan"),
                         "raster_residual_px": float("nan")})
        frame = _ph_transform_columns(pd.DataFrame(rows), 1.0, 0.0, shape)
        frame["transform_source"] = [
            _PH_UNCHECKED_PLACEMENT if checked[int(site)].get("check") == "refused"
            else "cpg_cropped" for site in frame["site"]]
        _replace_well_rows(db, "ops_phenotype", frame, self.plate, well,
                           allow_nulled=_PH_UNALIGNED_RESIDUALS)
        checks = pd.Series([r.get("check", "") for r in checked.values()])
        self._placed[("phenotype", well)] = {
            "placement": "cpg_cropped", "fields": len(rows), "fields_mapped": len(rows),
            "painting_shift_px": {str(k): list(v) for k, v in shifts.items()},
            "painting_shift_check": {str(k): str(v) for k, v in checks.value_counts().items()},
            "painting_shift_replaced": sorted(int(s) for s, r in checked.items()
                                              if r.get("check") == "measured"),
            "painting_shift_refused": sorted(int(s) for s, r in checked.items()
                                             if r.get("check") == "refused"),
            "field_overlap": self.overlap_check(frame, well),
            "ops_phenotype_rows": len(rows)}
        anchored = sorted(int(s) for s, r in checked.items() if r.get("check") == "anchored")
        if anchored:
            self._placed[("phenotype", well)]["painting_shift_anchored"] = anchored
        reasons = {str(s): str(r.get("reason", "")) for s, r in sorted(checked.items())
                   if r.get("check") == "refused"}
        if reasons:
            self._placed[("phenotype", well)]["painting_shift_refused_reason"] = reasons
            self._placed[("phenotype", well)]["painting_shift_refused_source"] = {
                str(s): str(r.get("source", "")) for s, r in sorted(checked.items())
                if r.get("check") == "refused"}
        return self._placed[("phenotype", well)]

    def prefix_decode(self, settings: Mapping[str, Any], well: str, destination: str,
                      report=None) -> Dict[str, Any]:
        """Decode one well from the cell labels ``ph_segment`` stored (painting frame).

        :param settings: the OPS settings of the run.
        :param well: the engine well name.
        :param destination: ``dst_root``.
        :param report: progress callback.
        :returns: the report of :func:`spacr.ops_prefix.run_prefix_decode`.

        The checked shifts of :meth:`well_shifts` are handed to the decode,
        so the decode and the placement use the same shift; refused sites
        are not decoded.
        """
        from .ops_engine import _require_ph_masks
        from .ops_prefix import STORE_TEMPLATE, run_prefix_decode

        masks = _require_ph_masks(destination, self.plate, well, settings,
                                  self.sites[well], phase="prefix_decode")
        checked = self.well_shifts(well)
        chosen = dict(settings)
        chosen.update({
            "cpg_wells": [self.folders[well]],
            "cpg_checked_shifts": {well: {s: r for s, r in checked.items()
                                          if r.get("check") != "refused"}},
            "cpg_sites": [s for s in self.sites[well] if int(s) in masks
                          and checked[int(s)].get("check") != "refused"],
            "ops_prefix_masks": STORE_TEMPLATE + destination,
            "ops_prefix_masks_frame": "painting"})
        decoded = run_prefix_decode(chosen, report=report)
        decoded["stored"] = self.store_calls(well, destination, masks)
        left = self._not_decoded(well, masks, checked, str(decoded["folder"]))
        if left:
            decoded["placed_sites_not_decoded"] = left
            if report is not None:
                report(f"prefix_decode {self.plate} {well}: {len(left)} placed sites are not decoded, "
                       "their cells get no reads: "
                       + "; ".join(f"site {site}: {why}" for site, why in left.items()))
        return decoded

    def _not_decoded(self, well: str, masks: Mapping[int, str],
                     checked: Mapping[int, Mapping[str, Any]], folder: str) -> Dict[str, str]:
        """The placed sites of a well that have no row in the decode, each with the reason (item 1256).

        :param well: the engine well name.
        :param masks: site to the stored masks of the field.
        :param checked: the shift records of :meth:`well_shifts`.
        :param folder: the decode's report folder; ``site_summary.csv`` holds
            one row per decoded site.
        :returns: ``{site: reason}``, empty when every placed site was decoded.
        """
        from .tabular import read_table

        rows = read_table(os.path.join(folder, "site_summary.csv"), canonicalise=False, report=None)
        rows = rows[(rows["plate"].astype(str) == self.plate) & (rows["well"].astype(str) == well)]
        done = {int(site) for site in rows["site"]}
        left: Dict[str, str] = {}
        for site in self.sites[well]:
            if int(site) in done:
                continue
            record = checked[int(site)]
            if record.get("check") == "refused":
                left[str(site)] = str(record.get("reason", "")) or "painting shift refused"
            elif int(site) not in masks:
                left[str(site)] = "no masks are stored for the field"
            else:
                left[str(site)] = "the decode returned no row for it"
        return left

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
        from .ops_engine import (_ph_with_owner_provenance,
                                 _ph_write_field_rates, _replace_well_rows,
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
        rates = _ph_write_field_rates(
            db, self.plate, well, settings, destination, None, frame,
            _well_rows(db, "ops_phenotype", self.plate, well))
        return {"route": "cpg_cropped", "links": int(len(frame)),
                "fields": int(frame["site"].nunique()), "field_rates": rates}


#: Two fields whose rectangles overlap are neighbours when their centres are at
#: most this many grid pitches apart (the diagonal neighbour is 1.41).
NEIGHBOUR_PITCHES = 1.5


def field_overlap_check(placed: pd.DataFrame,
                        positions: Optional[Mapping[int, Sequence[float]]] = None) -> Dict[str, Any]:
    """Check that only neighbouring fields overlap in a well's placement (item 1229).

    The seam rescue (:func:`spacr.ops_engine._ph_rescue_nearest`) moves a
    cell only into a field whose image holds the whole moved mask, so a
    rescue needs the two field rectangles to overlap. With fields at their
    true positions, synthetic-grid rescues are removed by construction; this
    test verifies it. The overlapping pairs are found from the placement and
    the image size: the field rectangles (``centre_y``, ``centre_x``,
    ``field_height``, ``field_width``). Each pair is then measured on the
    fields' physical positions: the grid pitch is the median distance from
    each position to its nearest other one, and an overlapping pair more
    than :data:`NEIGHBOUR_PITCHES` pitches apart is not a pair of physical
    neighbours and fails the check.

    :param placed: ``ops_phenotype`` rows of one well.
    :param positions: ``{site: (y, x)}``, where each field physically lies
        (for cropped sites the centre of its crop in the well's crop grid);
        None takes the placed centres.
    :returns: ``verdict`` (``'PASS'`` or ``'FAIL'``), ``fields``,
        ``pitch_px``, ``overlapping_pairs``, ``non_neighbour_pairs``,
        ``non_neighbour_overlap_px``, ``distance_pitches`` (quantiles of the
        centre distance of overlapping pairs, in pitches) and ``worst``
        (the farthest overlapping pairs).
    """
    centres = placed[["centre_y", "centre_x"]].to_numpy(float)
    half = placed[["field_height", "field_width"]].to_numpy(float) / 2.0
    sites = placed["site"].to_numpy()
    where = (centres if positions is None else
             np.asarray([positions[int(s)] for s in sites], float).reshape(-1, 2))
    n = len(placed)
    out: Dict[str, Any] = {"verdict": "PASS", "fields": int(n), "pitch_px": None,
                           "overlapping_pairs": 0, "non_neighbour_pairs": 0,
                           "non_neighbour_overlap_px": 0.0, "distance_pitches": {}, "worst": []}
    if n < 2:
        return out
    gaps = np.sqrt(((where[:, None, :] - where[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(gaps, np.inf)
    pitch = float(np.median(gaps.min(axis=1)))
    low = np.maximum(centres[:, None, :] - half[:, None, :], centres[None, :, :] - half[None, :, :])
    high = np.minimum(centres[:, None, :] + half[:, None, :], centres[None, :, :] + half[None, :, :])
    area = np.clip(high - low, 0, None).prod(-1)
    first, second = np.nonzero(np.triu(area > 0, k=1))
    distance = gaps[first, second] / pitch if pitch > 0 else np.full(len(first), np.inf)
    far = distance > NEIGHBOUR_PITCHES
    order = np.argsort(-distance)[:5]
    out.update({
        "verdict": "FAIL" if far.any() else "PASS", "pitch_px": pitch,
        "overlapping_pairs": int(len(first)), "non_neighbour_pairs": int(far.sum()),
        "non_neighbour_overlap_px": float(area[first[far], second[far]].sum()),
        "distance_pitches": ({q: round(float(np.quantile(distance, float(q))), 3)
                              for q in ("0", "0.5", "0.9", "1")} if len(first) else {}),
        "worst": [{"sites": [int(sites[first[k]]), int(sites[second[k]])],
                   "distance_pitches": round(float(distance[k]), 3),
                   "overlap_px": float(area[first[k], second[k]])} for k in order]})
    return out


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
