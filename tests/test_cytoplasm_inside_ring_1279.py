"""Item 1279: the cytoplasm at most 5 px inside the cell border, against a reference written out pixel by pixel.

The reference shares no code with spaCR: plain loops over the pixels of small
synthetic cells, a distance counted in steps along the axes (the distance of
the outside ring), and percentiles by linear interpolation of a sorted list.
"""
from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

from spacr import measure as M                                      # noqa: E402
from spacr.ops_sample import _measure_phenotype_field               # noqa: E402

WIDTH = 5
PERCENTILES = (5, 10, 25, 50, 75, 85, 95)


def _field():
    """``(cells, nuclei)``: one case per cell, on 96 x 120 pixels."""
    cells = np.zeros((96, 120), np.int32)
    nuclei = np.zeros_like(cells)
    cells[8:38, 8:38], nuclei[15:27, 8:20] = 1, 1        # the nucleus lies at the cell border
    cells[8:38, 38:70], nuclei[18:28, 48:58] = 2, 2      # touches cell 1
    cells[20:26, 62:67] = 0                              # a hole in the mask of cell 2
    cells[50:62, 10:40], nuclei[52:60, 12:38] = 3, 3     # cytoplasm of 2 px everywhere
    cells[60:96, 60:100], nuclei[74:84, 74:86] = 4, 4    # cut by the field edge
    cells[45:55, 80:90], nuclei[45:55, 80:90] = 5, 5     # no cytoplasm at all
    cells[10:40, 80:118], nuclei[11:39, 81:117] = 6, 6   # a nucleus that leaves a rim of 1 px
    cells[70:94, 4:34], nuclei[78:86, 14:24] = 7, 7
    cells[80:84, 25:30] = 8                              # a cell enclosed in cell 7
    nuclei[81:83, 26:29] = 8
    return cells, nuclei


def _deep_core():
    """A cell whose cytoplasm is only a pocket deeper than 5 px: the nucleus holds the rim."""
    cells = np.zeros((40, 40), np.int32)
    cells[5:35, 5:35] = 1
    nuclei = cells.copy()
    nuclei[17:23, 17:23] = 0
    return cells, nuclei


def _outline(cells, label):
    """The pixels of ``label`` and those it encloses: what cannot be reached from outside its box."""
    height, width = cells.shape
    seen = [[False] * width for _ in range(height)]
    stack = [(y, x) for y in range(height) for x in range(width)
             if (y in (0, height - 1) or x in (0, width - 1)) and cells[y][x] != label]
    while stack:
        y, x = stack.pop()
        if seen[y][x]:
            continue
        seen[y][x] = True
        for down, right in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = y + down, x + right
            if 0 <= a < height and 0 <= b < width and not seen[a][b] and cells[a][b] != label:
                stack.append((a, b))
    return seen


def _ring(cells, nuclei, label):
    """The ring pixels of one cell, in reading order."""
    height, width = cells.shape
    beyond = _outline(cells, label)
    out = []
    for y in range(height):
        for x in range(width):
            if cells[y][x] != label or nuclei[y][x] != 0:
                continue
            near = False
            for a in range(max(0, y - WIDTH), min(height, y + WIDTH + 1)):
                for b in range(max(0, x - WIDTH), min(width, x + WIDTH + 1)):
                    if abs(a - y) + abs(b - x) <= WIDTH and beyond[a][b]:
                        near = True
            if near:
                out.append((y, x))
    return out


def _statistics(values):
    """Mean and percentiles of a list of numbers; NaN for an empty one."""
    if not values:
        return [float("nan")] * (1 + len(PERCENTILES))
    ordered = sorted(float(v) for v in values)
    out = [sum(ordered) / len(ordered)]
    for p in PERCENTILES:
        place = (len(ordered) - 1) * p / 100.0
        low = int(place)
        high = min(low + 1, len(ordered) - 1)
        out.append(ordered[low] + (ordered[high] - ordered[low]) * (place - low))
    return out


def _image(shape):
    rng = np.random.default_rng(1279)
    return rng.integers(50, 4000, (*shape, 2)).astype(np.float32)


COLUMNS = ["mean", *(f"percentile_{p}" for p in PERCENTILES)]


def _assert_reference(table, prefix, cells, nuclei, image, names):
    for c, name in enumerate(names):
        for label, row in table.set_index("label").iterrows():
            ring = _ring(cells, nuclei, int(label))
            wanted = _statistics([image[y][x][c] for y, x in ring])
            found = [row[f"{prefix}{name}_inside_{s}"] for s in COLUMNS]
            np.testing.assert_allclose(found, wanted, rtol=1e-6, err_msg=f"cell {label} {name}")


def test_the_reference_holds_the_cases_it_is_for():
    cells, nuclei = _field()
    sizes = {label: len(_ring(cells, nuclei, label)) for label in range(1, 9)}
    assert sizes[5] == 0 and sizes[3] == int(((cells == 3) & (nuclei == 0)).sum())
    ring = set(_ring(cells, nuclei, 2))
    assert (20, 38) in ring and (20, 42) in ring and (20, 43) not in ring   # the touching side
    assert not {(23, 61), (23, 60)} & ring                                  # beside the hole
    edge = set(_ring(cells, nuclei, 4))
    assert (95, 80) not in edge and (95, 62) in edge                        # the field edge
    assert (79, 25) not in set(_ring(cells, nuclei, 7))                     # beside the enclosed cell
    assert _ring(*_deep_core(), 1) == []


@pytest.mark.parametrize("make", [_field, _deep_core])
def test_ops_measures_the_ring_of_the_reference(make):
    cells, nuclei = make()
    image = _image(cells.shape)
    table = _measure_phenotype_field(nuclei, cells, image, ["dapi", "gfp"], texture=False,
                                     profile_features=["outside", "periphery"],
                                     feature_definitions=2)
    _assert_reference(table, "cytoplasm_", cells, nuclei, image, ["dapi", "gfp"])
    assert not [c for c in table if c.startswith("cytoplasm_") and (
        "_outside_" in c or c.endswith("_enclosed"))]
    assert {"cell_dapi_outside_mean", "nucleus_dapi_outside_mean", "cell_enclosed"} <= set(table)
    assert not [c for c in table if "_inside_" in c and not c.startswith("cytoplasm_")]
    old = _measure_phenotype_field(nuclei, cells, image, ["dapi", "gfp"], texture=False,
                                   profile_features=["outside", "periphery"],
                                   feature_definitions=1)
    assert not [c for c in old if "_inside_" in c]
    both = [c for c in old if c in table and "entropy" not in c and "mode" not in c
            and c != "feature_definitions"]
    pd.testing.assert_frame_equal(old[both], table[both])


@pytest.mark.parametrize("families", [None, ["outside"]])
def test_measure_and_ops_give_the_same_ring(families):
    """Measure writes it in its ring block, and once when the family is named too."""
    cells, nuclei = _field()
    image = _image(cells.shape)
    ops = _measure_phenotype_field(nuclei, cells, image, ["a", "b"], texture=False,
                                   profile_features=["outside"], feature_definitions=2)
    cytoplasm = M._derive_cytoplasm(cells, [nuclei])
    from spacr.settings import get_measure_crop_settings

    settings = get_measure_crop_settings({
        "src": "x", "channels": [0, 1], "cell_mask_dim": 2, "nucleus_mask_dim": 3,
        "pathogen_mask_dim": None, "cytoplasm": True, "homogeneity": False,
        "radial_dist": False, "calculate_correlation": False, "distance_gaussian_sigma": 0,
        "profile_features": families})
    assert settings["feature_definitions"] == 2
    found = M._measure_field_objects(
        {"cell": cells, "nucleus": nuclei, "cytoplasm": cytoplasm}, image.astype(np.uint16),
        settings)
    table = found["intensity"]["cytoplasm"]
    table = table.loc[:, ~table.columns.duplicated()]
    names = [c for c in found["intensity"]["cytoplasm"] if "_inside_" in c]
    assert len(names) == len(set(names)) == 2 * len(COLUMNS)
    _assert_reference(table, "cytoplasm_", cells, nuclei, image, ["channel_0", "channel_1"])
    rows = ops.set_index("label").loc[table["label"]]
    for c, name in enumerate(("a", "b")):
        for stat in COLUMNS:
            np.testing.assert_array_equal(
                rows[f"cytoplasm_{name}_inside_{stat}"].to_numpy(float),
                table[f"cytoplasm_channel_{c}_inside_{stat}"].to_numpy(float))


def test_a_volume_counts_its_ring_in_xy_pixels():
    cells = np.zeros((6, 40, 40), np.int32)
    cells[1:5, 5:35, 5:35] = 1
    ring = M._inside_ring_selections(cells, cells, spacing=(3.0, 1.0, 1.0))
    _label, window, inside = ring[0]
    full = np.zeros(cells.shape, bool)
    full[window] = inside
    assert full[2, 20, 9] and not full[2, 20, 10] or full[1, 20, 20]
    assert full[1, 20, 20] and full[4, 20, 20]           # 3 xy pixels from the plane beyond
    cells[:] = 1
    assert not M._inside_ring_selections(cells, cells, spacing=(3.0, 1.0, 1.0))[0][2].any()


def test_the_dictionary_says_it_is_not_the_periphery():
    from spacr.feature_dict import parse_column

    entry = parse_column("cytoplasm_channel_1_inside_mean")
    assert entry.family == "intensity" and "5 px inside the cell border" in entry.description
    assert "not the periphery family" in entry.notes
    assert "10th percentile" in parse_column(
        "cytoplasm_channel_0_inside_percentile_10").description
