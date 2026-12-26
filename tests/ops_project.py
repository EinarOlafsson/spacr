"""A small OPS project, written by the OPS engine itself, for the tests of the analysis modules.

Four wells of four fields with four cells each: every field holds two
non-targeting cells (guides AAAA and CCCC), one GENE1 cell (GGGG) and one
GENE2 cell (TTTT), GENE1 and GENE2 brighter in GFP. One cell of the last
field of every well has no sequencing read, so it has no genotype.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import tifffile

from spacr import ops_engine
from spacr.ops_merge import field_to_well
from spacr.ops_store import read_table, write_table
from tests import test_ops_phenotype_run_v2 as synthetic

PLATE = synthetic.PLATE
SITES = (0, 1, 2, 3)


def _tiles(folder, well, number, sites):
    """The channel files of one well; the cells differ in size and brightness."""
    folder.mkdir(parents=True, exist_ok=True)
    size = synthetic.SIZE
    yy, xx = np.mgrid[:size, :size]
    for site in sites:
        rng = np.random.default_rng(100 * number + site)
        planes = {name: rng.normal(10, 1, (size, size)) for name in ("DAPI", "GFP", "AF750")}
        for index, (cy, cx) in enumerate(synthetic.CENTRES):
            distance = np.hypot(yy - cy, xx - cx)
            planes["DAPI"][distance < rng.uniform(3.5, 4.5)] += rng.uniform(190, 215)
            planes["AF750"][distance < rng.uniform(8.5, 9.5)] += rng.uniform(115, 130)
            planes["GFP"][distance < 9] += 30 * (index + 1) + rng.uniform(-8, 8)
        for name, plane in planes.items():
            tifffile.imwrite(folder / f"20X_DAPI-GFP-AF750_{well}_{name}_Site-{site}.tif",
                             plane.astype(np.uint16))


def write_ops_project(root, monkeypatch, wells=("A1", "A2", "B1", "B2"), sites=SITES, **settings):
    """Run the phenotype phases of the OPS engine over synthetic wells.

    :param root: an empty folder.
    :param monkeypatch: puts a threshold model in place of Cellpose.
    :param wells: the wells.
    :param sites: the fields of every well.
    :param settings: OPS settings that replace the defaults of this project.
    :returns: the project folder, which holds ``measurements/``.
    """
    monkeypatch.setattr(
        ops_engine, "_cellpose_model",
        lambda _settings, _gpu, key="cellpose_model":
        synthetic._ThresholdModel(grow=0 if "nucleus" in key else 5))
    run = root / "run"
    run.mkdir(parents=True)
    db = str(run / "measurements.db")
    placed = []
    for number, well in enumerate(wells):
        _tiles(root / "tiles", well, number, sites)
        frame = pd.DataFrame([{
            "plate": PLATE, "well": well, "site": site, "centre_y": 1000.0 + 100 * site,
            "centre_x": 1000.0, "sbs_site": 0, "is_anchor": int(site == sites[0])}
            for site in sites])
        placed.append(ops_engine._ph_transform_columns(
            frame, 0.25, 0.0, (synthetic.SIZE, synthetic.SIZE)))
    write_table(db, "ops_phenotype", pd.concat(placed, ignore_index=True))
    chosen = {key: value for key, value in synthetic.SETTINGS.items()
              if key not in ("ops_ph_image_format", "ops_crop_image_format")}
    chosen.update(dst_root=str(run), phenotype_source=str(root / "tiles"),
                  ops_design=str(root / "design.csv"), ops_wells=",".join(wells),
                  ops_crop_control_fraction=0.0, ops_ph_measure_gpu=False)
    chosen.update(settings)
    ops_engine.run_ops(dict(chosen), phases=("ph_segment", "ph_measure"))
    _reads(db, root, run, wells, sites)
    report = ops_engine.run_ops(dict(chosen), phases=synthetic.FULL)
    folder = report["ph_tables"]["store"]
    return str(run) if str(folder).rstrip("/").endswith("measurements") else str(folder)


def _reads(db, root, run, wells, sites):
    """A sequencing nucleus and its guide under every cell but one per well."""
    from spacr.tabular import read_table as read_any

    placed = read_table(db, "ops_phenotype")
    objects, barcodes = [], []
    for well in wells:
        number = 0
        cells = read_any(ops_engine._ph_cells_path(str(run), well), canonicalise=False, report=None)
        for record in placed[placed["well"] == well].itertuples():
            seed = (record.scale, np.eye(2), np.array([record.offset_y, record.offset_x]))
            mine = cells[cells["site"] == record.site].sort_values("label")
            points = field_to_well(mine[["centroid_row", "centroid_col"]].to_numpy(float), seed)
            for (y, x), label in zip(points, mine["label"]):
                number += 1
                objects.append({"plate": PLATE, "well": well, "object_id": number,
                                "centroid_y": y, "centroid_x": x})
                if record.site == sites[-1] and int(label) == 1:
                    continue
                barcodes.append({"plate": PLATE, "well": well, "object_id": number,
                                 "barcode": "x",
                                 "mapped_guide": synthetic.GUIDES[(int(label) - 1) % 4]})
    write_table(db, "ops_objects", pd.DataFrame(objects))
    write_table(db, "ops_barcodes", pd.DataFrame(barcodes))
    pd.DataFrame({"sgRNA": [guide + "TTTT" for guide in synthetic.GUIDES],
                  "gene_symbol": synthetic.GENES}).to_csv(root / "design.csv", index=False)
