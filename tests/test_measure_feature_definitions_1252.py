"""Item 1252: the corrected definitions of entropy, mode, skeleton, cytoplasm ring and homogeneity.

Every value is compared with a reference computed here from scikit-image,
SciPy or NumPy on the object's own pixels, never with spaCR. Each reference
test runs through both paths, classic Measure's per-field core and the OPS
phenotype measurement, with their default settings.
"""
import numpy as np
import pytest
from scipy import ndimage, stats
from skimage.draw import ellipse, line
from skimage.feature import graycomatrix, graycoprops

from spacr import measure as M
from spacr.ops_sample import measure_phenotype_field

NAMES = ["dna", "actin"]
FAMILIES = ["outside", "cytoskeleton"]


def _field(seed=0, shape=(260, 300)):
    """Three cells of different size and tilt, each with a bright nucleus and filaments, as counts."""
    rng = np.random.default_rng(seed)
    cells = np.zeros(shape, np.int32)
    nuclei = np.zeros(shape, np.int32)
    for label, (y, x, a, b, tilt) in enumerate(
            [(70, 70, 45, 28, 0.6), (75, 200, 30, 55, 0.0), (190, 130, 38, 80, -0.4)], 1):
        cells[ellipse(y, x, a, b, shape=shape, rotation=tilt)] = label
        nuclei[ellipse(y, x, a // 2, b // 2, shape=shape, rotation=tilt)] = label
    smooth = ndimage.gaussian_filter(rng.normal(size=(*shape, 2)), (6, 6, 0))
    level = np.where(cells > 0, 900.0, 100.0)[..., None] * np.exp(6 * smooth)
    level[..., 0] += 2500.0 * (nuclei > 0)
    fibres = np.zeros(shape)
    for _ in range(14):
        ends = [int(v) for v in rng.integers(20, 240, 4)]
        fibres[line(*ends)] = 1
    level[..., 1] += 6000 * ndimage.gaussian_filter(fibres * (cells > 0), 1.0)
    return nuclei, cells, rng.poisson(level).astype(np.uint16)


def _classic(nuclei, cells, image, **changed):
    """The cell, nucleus and cytoplasm tables of Measure's per-field core, joined, by label."""
    from spacr.settings import get_measure_crop_settings

    settings = get_measure_crop_settings({})
    settings.update(channels=[0, 1], cell_mask_dim=2, nucleus_mask_dim=3,
                    pathogen_mask_dim=None, cytoplasm=True, channel_names=NAMES,
                    homogeneity_distances=[2, 4, 8], profile_features=FAMILIES,
                    distance_gaussian_sigma=10)
    settings.update(changed)
    masks = {"cell": cells, "nucleus": nuclei,
             "cytoplasm": np.where(nuclei > 0, 0, cells)}
    measured = M._measure_field_objects(masks, image, settings, outside=False)
    tables = M._field_role_tables(measured["morphology"], measured["intensity"],
                                  ("cell", "nucleus", "cytoplasm"))
    return {role: table.set_index("label") for role, table in tables.items()}


def _ops(nuclei, cells, image, **changed):
    """The same tables from the OPS phenotype measurement."""
    out = measure_phenotype_field(nuclei, cells, image, NAMES,
                                  profile_features=FAMILIES, **changed)
    return dict.fromkeys(("cell", "nucleus", "cytoplasm"), out.set_index("label"))


PATHS = pytest.mark.parametrize("path", [_classic, _ops], ids=["classic", "ops"])


def _masks(nuclei, cells):
    """``role -> labels`` of the three compartments."""
    return {"cell": cells, "nucleus": nuclei,
            "cytoplasm": np.where(nuclei > 0, 0, cells)}


def _histogram(values, levels=8):
    """Counts and edges of ``levels`` equal levels between the 1st and 99th percentile."""
    low, high = np.percentile(values.astype(float), [1, 99])
    return np.histogram(np.clip(values.astype(float), low, high), levels, (low, high))


@PATHS
@pytest.mark.parametrize("scale", [1.0, 1.137], ids=["counts", "corrected"])
def test_entropy_and_mode_are_those_of_an_eight_level_histogram(path, scale):
    """Entropy and mode agree with NumPy's histogram and SciPy's entropy, for counts and for corrected pixels."""
    nuclei, cells, counts = _field()
    image = (counts / np.float32(scale)).astype(np.float32) + np.float32(0.013 * (scale - 1))
    tables = path(nuclei, cells, image)
    for role, labels in _masks(nuclei, cells).items():
        for c, name in enumerate(NAMES):
            for label in (1, 2, 3):
                values = image[labels == label][:, c]
                filled, edges = _histogram(values)
                row = tables[role].loc[label]
                assert row[f"{role}_{name}_entropy_intensity"] == pytest.approx(
                    stats.entropy(filled, base=2), abs=0.02)
                centre = (edges[filled.argmax()] + edges[filled.argmax() + 1]) / 2
                assert row[f"{role}_{name}_mode_intensity"] == pytest.approx(
                    centre, abs=0.51 * (edges[1] - edges[0]))


def _entropies(image, labels, count, definitions=None):
    """Channel 0's entropy per object, from the table both paths use."""
    return M._extended_regionprops_table(
        labels, image, ["label"], definitions=definitions)["entropy_intensity"].to_numpy()[:count]


def test_entropy_does_not_follow_the_area_and_compares_across_pixel_types():
    """Counts, corrected pixels and an image of few grey levels rank the objects alike; the area does not."""
    rng = np.random.default_rng(3)
    labels = np.zeros((600, 600), np.int32)
    image = np.zeros(labels.shape)
    area, truth = [], []
    for k in range(100):
        y, x = 30 + 60 * (k // 10), 30 + 60 * (k % 10)
        radius = 8 + 18 * rng.random()
        rr, cc = ellipse(y, x, radius, radius)
        labels[rr, cc] = k + 1
        shape = 0.4 + 6 * rng.random()
        image[rr, cc] = 400 + 90 * rng.gamma(shape, 1 / np.sqrt(shape), rr.size)
        area.append(rr.size)
        truth.append(shape)
    counts = np.round(image).astype(np.uint16)
    gain = 1 + 0.2 * np.cos(np.linspace(0, 3, 600))[:, None]
    kinds = {"counts": counts, "corrected": (counts / gain).astype(np.float32),
             "few levels": (counts // 30).astype(np.uint16)}
    now = {kind: _entropies(plane, labels, 100) for kind, plane in kinds.items()}
    before = {kind: _entropies(plane, labels, 100, 1) for kind, plane in kinds.items()}
    log_area = np.log2(area)
    assert np.corrcoef(before["corrected"], log_area)[0, 1] > 0.999
    for values in now.values():
        assert abs(np.corrcoef(values, log_area)[0, 1]) < 0.4
        assert stats.spearmanr(values, truth)[0] > 0.7
    for kind in ("corrected", "few levels"):
        assert stats.spearmanr(now[kind], now["counts"])[0] > 0.9
        assert abs(np.median(now[kind] - now["counts"])) < 0.15
        assert abs(np.median(before[kind] - before["counts"])) > 0.5


def test_a_hot_pixel_or_a_gain_does_not_change_the_entropy():
    """One saturated pixel per object, a gain and an offset leave the histogram levels where they were."""
    nuclei, _cells, counts = _field()
    plane = counts[..., 0].astype(np.float64)
    first = _entropies(plane, nuclei, 3)
    hot = plane.copy()
    for label in (1, 2, 3):
        r, c = np.argwhere(nuclei == label)[5]
        hot[r, c] = 65535
    np.testing.assert_allclose(_entropies(hot, nuclei, 3), first, atol=0.03)
    np.testing.assert_allclose(_entropies(plane * 2 + 128, nuclei, 3), first, atol=1e-12)


def test_flat_and_nearly_flat_objects_have_a_mode():
    """A flat object has entropy 0 and its value as mode; one odd pixel does not move the mode."""
    labels = np.ones((20, 20), np.int32)
    flat = np.full((20, 20), 7.5)
    odd = flat.copy()
    odd[3, 3] = 90.0
    for plane, entropy in ((flat, 0.0), (odd, stats.entropy([399, 1], base=2))):
        row = M._extended_regionprops_table(labels, plane, ["label"]).iloc[0]
        assert row["mode_intensity"] == 7.5
        assert row["entropy_intensity"] == pytest.approx(entropy)


@pytest.mark.parametrize("definitions", [1, 2])
def test_the_gpu_table_has_the_cpu_values(definitions):
    """The vectorised table gives the compiled kernel's entropy and mode under both definitions."""
    torch = pytest.importorskip("torch")
    _nuclei, cells, counts = _field()
    for plane in (counts[..., 0], (counts[..., 1] / 1.31).astype(np.float32)):
        cpu = M._extended_regionprops_table(
            cells, plane, list(M._GPU_INTENSITY_PROPS), definitions=definitions)
        gpu = M._torch_intensity_table(
            cells, plane, M._field_reference_percentiles(plane),
            torch.device("cpu"), definitions)
        for column in ("entropy_intensity", "mode_intensity"):
            np.testing.assert_allclose(gpu[column], cpu[column], rtol=1e-9)
