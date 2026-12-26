"""Item 1253 (M3): a rescued seam cell is measured among the cells around it.

The masks of a rescue hold only the rescued cells of the field, so the
``neighbours`` family found the nearest RESCUED cell (or none) and the
``outside`` ring counted the neighbours' pixels as background. The truth here
is one planted well of disks: scikit-image centroids and scipy distances and
dilations on it, never spaCR's own spatial code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("pyarrow")

from scipy import ndimage
from skimage.measure import regionprops_table

import tests.test_seam_rescue_1139b as seam
from spacr import ops_engine

SIDE = seam.SIDE
LEFT = 120
#: Two rescued cells (nearest field 1, lost there) and the cells around them:
#: ordinary cells of field 1, a cell the edge of field 1 cuts (whole in field
#: 0), one field 1 holds no copy of though it covers the place, and one that
#: lies wholly past the edge of field 1.
CELLS = [
    seam._cell(100.0, 165.0, missing_in={1}),
    seam._cell(30.0, 172.0, missing_in={1}),
    seam._cell(100.0, 190.0),
    seam._cell(160.0, 185.0),
    seam._cell(80.0, 122.0, cut_in={1}),
    seam._cell(125.0, 150.0, missing_in={1}),
    seam._cell(30.0, 100.0),
]
RESCUED = (0, 1)
FAMILIES = ["neighbours", "outside"]


def _well():
    """The planted well: cell and nucleus labels (``k + 1``) and the image."""
    yy, xx = np.mgrid[:SIDE, :LEFT + SIDE]
    cells = np.zeros(yy.shape, int)
    nuclei = np.zeros(yy.shape, int)
    for k, cell in enumerate(CELLS):
        away = np.hypot(yy - cell["y"], xx - cell["x"])
        cells[away <= cell["radius"]] = k + 1
        nuclei[away <= cell["nucleus"]] = k + 1
    return cells, nuclei, np.where(cells > 0, 1000.0 * cells, 10.0)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """The finished run folder: field 1 took the cells :data:`RESCUED`."""
    settings = seam._settings
    monkeypatch.setattr(seam, "_settings", lambda **extra: settings(
        ops_ph_profile_features=list(FAMILIES), ops_ph_measure_workers=1, **extra))
    image = _well()[2]
    monkeypatch.setattr(seam, "_images", lambda patch, origins: None)
    monkeypatch.setattr(ops_engine, "_ph_rescue_files",
                        lambda settings, destination, well: {s: {"site": str(s)} for s in (0, 1)})

    def read(files, channels, unreadable, secondary=None):
        """The field's part of the planted image, in every channel."""
        x = LEFT * int(files["site"])
        return np.repeat(image[:, x:x + SIDE, None], len(channels), 2).astype(np.float32)

    monkeypatch.setattr(ops_engine, "_ph_read_field", read)
    _db, report = seam._run(tmp_path, CELLS, raw=False, monkeypatch=monkeypatch)
    assert report["cells_rescued"] == len(RESCUED)
    return tmp_path


@pytest.fixture
def rescued(run):
    """The rescued rows of field 1, in the order of :data:`RESCUED`."""
    table = pd.read_parquet(run / "A1" / "phenotype_rescue" / "site-1.parquet")
    row = {round(float(y)): i for i, y in enumerate(table["centroid_row"])}
    return table.iloc[[row[int(CELLS[k]["y"])] for k in RESCUED]].reset_index(drop=True)


@pytest.mark.parametrize("compartment", ["cell", "nucleus"])
def test_the_neighbours_are_those_of_the_well(rescued, compartment):
    cells, nuclei, _image = _well()
    mask = {"cell": cells, "nucleus": nuclei}[compartment]
    props = regionprops_table(mask, properties=("label", "centroid"))
    centres = np.column_stack([props["centroid-0"], props["centroid-1"]])
    for row, k in zip(rescued.itertuples(index=False), RESCUED):
        away = np.sort(np.linalg.norm(centres - centres[k], axis=1))[1:]
        got = [getattr(row, f"{compartment}_{name}") for name in (
            "nearest_neighbor_distance", "second_neighbor_distance", "neighbors_within_50")]
        assert got == pytest.approx([away[0], away[1], (away <= 50).sum()], abs=1e-6)
        grown = ndimage.binary_dilation(mask == k + 1, np.ones((3, 3)), iterations=2)
        assert getattr(row, f"{compartment}_touching_neighbors") == len(
            set(np.unique(mask[grown])) - {0, k + 1})


def test_the_background_ring_holds_no_cell(rescued):
    cells, _nuclei, image = _well()
    for row, k in zip(rescued.itertuples(index=False), RESCUED):
        ring = ndimage.binary_dilation(cells == k + 1, iterations=5) & (cells == 0)
        assert row.cell_dapi_outside_mean == pytest.approx(image[ring].mean())
        assert row.cell_dapi_outside_mean == pytest.approx(10.0)


def _task(run, *, rescued, context):
    """The ph_measure task of field 1 for its rescued or its own cells."""
    settings = ops_engine._ph_with_cells_definitions(seam._settings(), str(run), "A1")
    path = (ops_engine._ph_rescue_path(str(run), "A1", 1) if rescued
            else str(run / "A1" / "phenotype_masks" / "site-1.npz"))
    task = ops_engine._ph_measure_task(
        settings, ops_engine._ph_measure_options(settings), site=1, files={"site": "1"},
        channels=seam.CHANNELS.split(","), mask_path=path, cell_path="", store_source={},
        flat_folder=None)
    return {**task, **({"context": context} if context else {})}


@pytest.fixture
def stored(run):
    """The ownership table, the mask paths and the transforms of the finished run."""
    table = pd.read_parquet(ops_engine._ph_cross_field_path(str(run), "A1"))
    paths = {s: str(run / "A1" / "phenotype_masks" / f"site-{s}.npz") for s in (0, 1)}
    transforms = {s: (1.0, np.eye(2), np.array([0.0, float(LEFT * s)])) for s in (0, 1)}
    return table, paths, transforms


def test_a_finished_field_gives_the_rescued_values_again(run, stored):
    table, paths, transforms = stored
    context = ops_engine._ph_stored_context(str(run), "A1", 1, table, paths, rescued=True,
                                            transforms=transforms)
    again = ops_engine._ph_measure_table(_task(run, rescued=True, context=context))[0]
    first = pd.read_parquet(run / "A1" / "phenotype_rescue" / "site-1.parquet")
    pd.testing.assert_frame_equal(again, first, check_exact=True)
    assert ops_engine._ph_stored_context(str(run), "A1", 0, table, paths,
                                         rescued=False) is None


#: Which columns each feature of ``_ph_context_affected`` stands for.
FEATURES = {"neighbors_within": "_neighbors_within_50",
            "nearest_neighbor_distance": "_nearest_neighbor_distance",
            "second_neighbor_distance": "_second_neighbor_distance",
            "touching": ("_percent_touching", "_touching_neighbors"),
            "outside": ("_outside_mean", "_outside_percentile_", "_enclosed")}


def test_only_the_named_ordinary_rows_change_and_to_the_truth(run, stored):
    table, paths, _transforms = stored
    context = ops_engine._ph_stored_context(str(run), "A1", 1, table, paths, rescued=False)
    before = ops_engine._ph_measure_table(_task(run, rescued=False, context=None))[0]
    after = ops_engine._ph_measure_table(_task(run, rescued=False, context=context))[0]
    rows = ops_engine._ph_context_rows(str(run), "A1", table, paths)
    assert rows["rescued"]["cell_outside"] == {(1, v) for v in context["labels"]}
    changed_any = set()
    for column in before.columns:
        same = (before[column] == after[column]) | (before[column].isna() & after[column].isna())
        changed = {(1, int(v)) for v in before.loc[~same.astype(bool), "label"]}
        part = next((p for p in ("cell", "nucleus", "cytoplasm") if column.startswith(p + "_")), "")
        feature = next((f for f, names in FEATURES.items() if any(
            n in column for n in ((names,) if isinstance(names, str) else names))), None)
        allowed = rows["ordinary"].get(f"{part}_{feature}", set())
        assert changed <= allowed, column
        if feature:
            changed_any |= {feature} if changed else set()
    assert changed_any == set(FEATURES)

    cells, nuclei, _image = _well()
    held = np.isin(cells, [k + 1 for k in (*RESCUED, 2, 3, 4)])
    field = np.where(held, cells, 0)[:, LEFT:]
    props = regionprops_table(field, properties=("label", "centroid"))
    centres = np.column_stack([props["centroid-0"], props["centroid-1"]])
    touched = {int(f): k for f, k in zip(
        np.load(paths[1])["cells"][nuclei[:, LEFT:] > 0], cells[:, LEFT:][nuclei[:, LEFT:] > 0])
        if f}
    for row in after.itertuples(index=False):
        mine = props["label"].tolist().index(touched[int(row.label)])
        away = np.sort(np.linalg.norm(centres - centres[mine], axis=1))[1:]
        assert [row.cell_nearest_neighbor_distance, row.cell_second_neighbor_distance,
                row.cell_neighbors_within_50] == pytest.approx(
            [away[0], away[1], (away <= 50).sum()], abs=1e-6)


def test_the_settings_version_is_documented():
    import pathlib

    from spacr.settings import (DEFAULT_CHANGES, RESCUE_CONTEXT_SCHEMA,
                                SETTINGS_SCHEMA_VERSION)

    assert DEFAULT_CHANGES[RESCUE_CONTEXT_SCHEMA] == {}
    assert SETTINGS_SCHEMA_VERSION >= RESCUE_CONTEXT_SCHEMA
    page = pathlib.Path(__file__).parents[1] / "docs/source/reproducibility_manifests.rst"
    assert f"- {RESCUE_CONTEXT_SCHEMA} (item 1253," in page.read_text(encoding="utf-8")


def test_every_other_family_ignores_the_cells_around(monkeypatch):
    """Only the two families measured among the neighbours depend on them."""
    from spacr.measure import PROFILE_FEATURE_FAMILIES, _measure_profile_features

    cells, _nuclei, image = _well()
    rng = np.random.default_rng(0)
    image = (image + rng.normal(100, 9, image.shape)).astype(np.float32)[..., None].repeat(2, 2)
    alone = np.where(cells == 1, 1, 0)
    changed = []
    for family in PROFILE_FEATURE_FAMILIES:
        a = _measure_profile_features(cells, image, [family], role="cell")
        b = _measure_profile_features(alone, image, [family], role="cell")
        a = a[a["label"] == 1].reset_index(drop=True).astype(float)
        b = b[b["label"] == 1].reset_index(drop=True).astype(float)
        if not np.allclose(a, b, equal_nan=True, rtol=1e-6):
            changed.append(family)
    assert sorted(changed) == ["neighbours", "outside"]
