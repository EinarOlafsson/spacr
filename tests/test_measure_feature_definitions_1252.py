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


def test_the_entropy_does_not_drift_with_the_number_of_pixels():
    """Samples of 100 to 2000 pixels of one distribution have the entropy of all its pixels on average."""
    rng = np.random.default_rng(8)
    pool = rng.gamma(3.0, 100.0, 40000)
    whole = _entropies(pool.reshape(200, 200), np.ones((200, 200), np.int32), 1)[0]
    for pixels in (100, 200, 500, 2000):
        count = 200
        plane = rng.choice(pool, (count, pixels))
        labels = np.repeat(np.arange(1, count + 1, dtype=np.int32)[:, None], pixels, 1)
        assert abs(_entropies(plane, labels, count).mean() - whole) < 0.05
        assert abs(_entropies(plane, labels, count, 1).mean() - np.log2(pixels)) < 0.02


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


def _filament_cell(background, seed=0):
    """One cell with four straight filaments: its mask, the filament centrelines and the counts."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((170, 170), bool)
    mask[ellipse(85, 85, 62, 48)] = True
    centre = np.zeros_like(mask)
    for (y, x), angle in zip([(60, 70), (75, 105), (105, 75), (110, 100)],
                             [0.2, 1.0, 1.9, 2.7]):
        dy, dx = 24 * np.sin(angle), 24 * np.cos(angle)
        centre[line(int(y - dy), int(x - dx), int(y + dy), int(x + dx))] = True
    centre &= mask
    level = np.where(mask, background, 5.0) + 1200 * ndimage.gaussian_filter(
        centre.astype(float), 1.0)
    return mask, centre, rng.poisson(level).astype(np.uint16)


@PATHS
@pytest.mark.parametrize("background", [20, 200, 1000])
def test_the_skeleton_follows_the_filaments(path, background):
    """The skeleton length is the drawn filament length within 25 percent, whatever the background."""
    mask, centre, counts = _filament_cell(background)
    cells = mask.astype(np.int32)
    nuclei = np.zeros_like(cells)
    nuclei[80:90, 80:90] = 1
    row = path(nuclei, cells, np.stack([counts, counts], -1))["cell"].loc[1]
    assert row["cell_actin_skeleton_length"] == pytest.approx(centre.sum(), rel=0.25)


def test_noise_alone_gives_no_skeleton():
    """A cell without filaments has a skeleton of at most a few pixels; before, it had thousands."""
    rng = np.random.default_rng(1)
    mask = _filament_cell(100)[0]
    for background in (20, 200, 1000):
        counts = rng.poisson(np.where(mask, background, 5)).astype(np.uint16)[..., None]
        now, before = (M._skeleton_rows(counts, mask.astype(np.int32), 0,
                                        definitions=d)[0]["skeleton_length"] for d in (2, 1))
        assert now <= 40 and before > 1000


def test_few_pixels_of_a_cell_are_filament():
    """The pixels above the threshold are the drawn filaments; before, nearly the whole cell passed."""
    mask, centre, counts = _filament_cell(1000)
    region = np.where(mask, counts, 0)
    offset = np.percentile(counts[mask], 90) - np.percentile(counts[mask], 50)
    fibre = (region > M._fibre_threshold(region, mask, offset)) & mask
    drawn = ndimage.binary_dilation(centre) & mask
    assert 2 * (fibre & drawn).sum() / (fibre.sum() + drawn.sum()) > 0.8
    from skimage.filters import threshold_local
    before = (region > threshold_local(region, 35, offset=offset)) & mask
    assert before.sum() > 0.9 * mask.sum()


def test_the_fibre_threshold_is_scikit_images_where_the_object_fills_the_image():
    """Without pixels outside the object the threshold is ``threshold_local`` with the offset added."""
    from skimage.filters import threshold_local

    plane = _field()[2][..., 1].astype(float)
    np.testing.assert_allclose(
        M._fibre_threshold(plane, np.ones(plane.shape, bool), 75.0),
        threshold_local(plane, 35, offset=-75.0), rtol=1e-9)


@PATHS
def test_the_cytoplasm_has_no_outside_ring_of_its_own(path):
    """Without the nucleus its ring is the ring of the cell, pixel for pixel by SciPy, so only the cell has the columns."""
    nuclei, cells, image = _field()
    tables = path(nuclei, cells, image)
    cytoplasm = np.where(nuclei > 0, 0, cells)
    for label in (1, 2, 3):
        rings = [ndimage.binary_dilation(mask == label, iterations=5) & (cells == 0)
                 for mask in (cells, cytoplasm)]
        np.testing.assert_array_equal(*rings)
        row = tables["cell"].loc[label]
        for c, name in enumerate(NAMES):
            assert row[f"cell_{name}_outside_mean"] == pytest.approx(
                image[rings[0]][:, c].astype(float).mean(), rel=1e-6)
    assert not [c for c in tables["cytoplasm"]
                if c.startswith("cytoplasm_") and ("_outside_" in c or c.endswith("enclosed"))]


def test_definitions_1_keep_the_cytoplasm_ring_with_the_nucleus_in_it():
    """A replay writes the old columns, which hold nucleus pixels; the other rings do not change."""
    nuclei, cells, image = _field()
    now, before = _ops(nuclei, cells, image)["cell"], _ops(
        nuclei, cells, image, feature_definitions=1)["cell"]
    assert (before["cytoplasm_dna_outside_percentile_95"] > 2000).all()
    assert "cytoplasm_enclosed" in before
    rings = [c for c in before if "_outside_" in c and not c.startswith("cytoplasm_")]
    assert rings and set(rings) <= set(now)
    np.testing.assert_array_equal(now[rings], before[rings])


def _reference_homogeneity(values, mask, distances):
    """scikit-image's homogeneity of the object's own pixels, mean of four directions."""
    low, high = np.percentile(values[mask].astype(float), [1, 99])
    levels = np.clip(np.floor((values.astype(float) - low) / (high - low) * 32), 0, 31) + 1
    matrix = graycomatrix(np.where(mask, levels, 0).astype(np.uint8), distances,
                          [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=33,
                          symmetric=True).astype(float)[1:, 1:]
    return graycoprops(matrix / matrix.sum((0, 1)), "homogeneity").mean(1)


@PATHS
def test_homogeneity_is_that_of_the_objects_own_pixels_in_four_directions(path):
    """The columns are ``graycoprops`` of a matrix that leaves out every pixel outside the object."""
    nuclei, cells, image = _field()
    tables = path(nuclei, cells, image)
    for role, labels in _masks(nuclei, cells).items():
        for label, box in enumerate(ndimage.find_objects(labels), 1):
            for c, name in enumerate(NAMES):
                wanted = _reference_homogeneity(
                    image[box][..., c].astype(np.float32), labels[box] == label, [2, 4, 8])
                got = tables[role].loc[label, [
                    f"{role}_{name}_homogeneity_distance_{d}" for d in (2, 4, 8)]]
                np.testing.assert_allclose(got.to_numpy(float), wanted, atol=1e-6)


def test_homogeneity_does_not_change_when_the_field_is_turned():
    """A quarter turn of image and mask keeps the values; before, stripes gave another value."""
    rows, _cols = np.mgrid[:120, :120]
    labels = np.zeros((120, 120), np.int32)
    labels[ellipse(60, 60, 50, 25)] = 1
    stripes = (1000 + 300 * np.sin(rows / 3.0)).astype(np.float32)
    turned = [np.rot90(a).copy() for a in (labels, stripes)]
    now = [M._calculate_homogeneity(a, b, [2, 4, 8]).to_numpy()
           for a, b in ((labels, stripes), turned)]
    np.testing.assert_allclose(now[0], now[1], atol=1e-12)
    before = [M._calculate_homogeneity(a, b, [2, 4, 8], 1).to_numpy()
              for a, b in ((labels, stripes), turned)]
    assert np.abs(before[0] - before[1]).max() > 0.2


def test_homogeneity_does_not_follow_the_share_of_the_box_the_object_fills():
    """Noise of one texture in a disc and in a thin diagonal bar gives one value; before, it rose with the empty box."""
    rng = np.random.default_rng(5)
    labels = np.zeros((130, 260), np.int32)
    labels[ellipse(65, 65, 55, 55)] = 1
    labels[ellipse(65, 195, 60, 14, rotation=np.pi / 4)] = 2
    noise = rng.normal(1000, 60, labels.shape)
    now = M._calculate_homogeneity(labels, noise, [2, 8]).to_numpy()
    before = M._calculate_homogeneity(labels, noise, [2, 8], 1).to_numpy()
    np.testing.assert_allclose(now[0], now[1], atol=0.03)
    assert (before[1] - before[0] > 0.2).all()


@pytest.mark.parametrize("definitions", [1, 2])
def test_the_gpu_homogeneity_has_the_cpu_values(definitions):
    """The vectorised texture gives the compiled kernel's values, objects narrower than a distance included."""
    torch = pytest.importorskip("torch")
    nuclei, _cells, image = _field()
    nuclei[250:253, 3:5] = 4
    nuclei[255, 100] = 5
    plane = image[..., 0].astype(np.float32)
    cpu = M._calculate_homogeneity(nuclei, plane, [2, 8, 64], definitions)
    gpu = M._torch_homogeneity(nuclei, plane, [2, 8, 64], torch.device("cpu"), definitions)
    np.testing.assert_allclose(gpu, cpu, atol=1e-12)
    assert np.isfinite(cpu.to_numpy()).all()
    assert (cpu.iloc[4] == 1).all()


def _granules(seed=2, size=420):
    """A field of 36 cells whose granule density differs, and its labels."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((size, size), np.int32)
    spots = np.zeros((size, size))
    for k in range(36):
        y, x = 40 + 68 * (k // 6), 40 + 68 * (k % 6)
        rr, cc = ellipse(y, x, 30, 28, shape=labels.shape)
        labels[rr, cc] = k + 1
        chosen = rng.random(rr.size) < 0.002 * (1 + k % 12)
        spots[rr[chosen], cc[chosen]] = 1
    level = 200 + 9000 * ndimage.gaussian_filter(spots, 1.4) + 60.0 * (labels > 0)
    return labels, rng.poisson(level).astype(np.float64)


def test_smoothing_before_subsampling_makes_the_spectrum_repeat_under_a_shift():
    """With 'smooth' the field and the field moved 2 pixels rank the cells more alike; 'none' is unchanged and the default."""
    labels, plane = _granules()
    box = (slice(4, -8), slice(4, -8))
    moved = (slice(6, -6), slice(6, -6))
    agreement = {}
    for prefilter in M.GRANULARITY_PREFILTERS:
        one, two = (M.measure_granularity(labels[b], plane[b], subsample=0.25,
                                          prefilter=prefilter) for b in (box, moved))
        agreement[prefilter] = np.mean([
            stats.spearmanr(one[f"channel_0_granularity_{k}"],
                            two[f"channel_0_granularity_{k}"])[0] for k in range(1, 5)])
        if prefilter == "none":
            np.testing.assert_array_equal(
                one, M.measure_granularity(labels[box], plane[box], subsample=0.25))
    assert agreement["smooth"] > agreement["none"] + 0.05


def test_the_smoothed_subsample_lies_on_the_grid_the_result_is_scaled_back_on():
    """A ramp comes back at its own place; point sampling moves it by up to 1.5 pixels."""
    from skimage.transform import resize

    ramp = np.tile(np.arange(400.0), (400, 1))
    inside = (slice(20, -20), slice(20, -20))
    error = {}
    for prefilter in M.GRANULARITY_PREFILTERS:
        small = M._granularity_subsampled(ramp, 0.25, prefilter)
        back = resize(small, ramp.shape, order=1, mode="edge", anti_aliasing=False,
                      preserve_range=True)
        error[prefilter] = np.abs(back - ramp)[inside].max()
    assert error["smooth"] < 1e-9
    assert 1.0 < error["none"] <= 1.6


def test_both_paths_take_the_granularity_prefilter():
    """Measure and OPS give the same smoothed spectrum, and another one than without the option."""
    nuclei, cells, image = _field()
    common = dict(granularity_subsample=0.25)
    ops = measure_phenotype_field(nuclei, cells, image, NAMES,
                                  profile_features=["granularity"],
                                  granularity_prefilter="smooth", **common)
    plain = measure_phenotype_field(nuclei, cells, image, NAMES,
                                    profile_features=["granularity"], **common)
    classic = _classic(nuclei, cells, image.astype(np.float32), profile_features=["granularity"],
                       profile_granularity_subsample=0.25,
                       profile_granularity_prefilter="smooth")["cell"]
    columns = [f"cell_{n}_granularity_{k}" for n in NAMES for k in range(1, 17)]
    np.testing.assert_array_equal(ops[columns], classic[columns])
    assert not np.allclose(ops[columns], plain[columns])


def _spotted_cells(counts, background, seed=0):
    """One round cell per entry of ``counts`` with that many spots at least 9 pixels apart."""
    rng = np.random.default_rng(seed)
    size = 130
    labels = np.zeros((size, size * len(counts)), np.int32)
    level = np.full(labels.shape, background * 0.1)
    rows, cols = np.mgrid[:size, :labels.shape[1]]
    for k, wanted in enumerate(counts):
        y, x = 65, 65 + size * k
        rr, cc = ellipse(y, x, 55, 50, shape=labels.shape)
        labels[rr, cc] = k + 1
        level[rr, cc] = background * (1 + 0.4 * np.exp(
            -((rr - y + 8) ** 2 + (cc - x) ** 2) / 900.0))
        placed = []
        while len(placed) < wanted:
            spot = rng.uniform([y - 44, x - 40], [y + 44, x + 40])
            if (((spot - (y, x)) / (46, 41)) ** 2).sum() <= 1 and all(
                    ((spot - other) ** 2).sum() > 81 for other in placed):
                placed.append(spot)
        for sy, sx in placed:
            level += 12 * np.sqrt(background) * np.exp(
                -((rows - sy) ** 2 + (cols - sx) ** 2) / (2 * 1.5 ** 2))
    return labels, rng.poisson(level).astype(np.uint16)


@pytest.mark.parametrize("background", [50, 500, 3000])
def test_foci_count_is_the_number_of_drawn_spots(background):
    """The drawn number is found within one spot; puncta_count finds tens of regions in a cell without any."""
    wanted = np.array([0, 3, 10, 25])
    labels, plane = _spotted_cells(wanted, background)
    got = M.measure_foci(labels, plane)
    assert np.abs(got["channel_0_foci_count"] - wanted).max() <= 1
    assert got["channel_0_foci_count"].iloc[0] == 0
    assert got["channel_0_foci_contrast"].iloc[0] == 0
    contrast = got["channel_0_foci_contrast"].iloc[1:] / np.sqrt(background)
    assert contrast.between(8, 18).all()
    regions = M.measure_colocalisation_extra(
        labels, np.stack([plane, plane], -1), costes=False)["channel_0_puncta_count"]
    assert regions.iloc[0] >= 8


def test_foci_agree_with_scikit_images_blob_detector():
    """scikit-image's Laplacian-of-Gaussian blobs of the same scale give the same counts.

    scikit-image has no top-hat, so it also finds the outline of the cell; its
    blobs within 5 pixels of the outline are left out. Every planted spot is deeper.
    """
    from scipy.ndimage import distance_transform_edt
    from skimage.feature import blob_log

    labels, plane = _spotted_cells([2, 7, 15], 500, seed=4)
    got = M.measure_foci(labels, plane)["channel_0_foci_count"].to_numpy()
    blobs = blob_log(plane.astype(float), min_sigma=1.5, max_sigma=1.5, num_sigma=1,
                     threshold=60)
    rows, cols = blobs[:, 0].astype(int), blobs[:, 1].astype(int)
    deep = distance_transform_edt(labels > 0)[rows, cols] > 5
    found = np.bincount(labels[rows, cols][deep], minlength=4)
    np.testing.assert_allclose(got, found[1:], atol=1)


def test_foci_do_not_depend_on_exposure():
    """A gain and an offset keep count and area share and scale the contrast."""
    labels, plane = _spotted_cells([4, 12], 400)
    one = M.measure_foci(labels, plane)
    two = M.measure_foci(labels, plane * 2.5 + 300)
    for name in ("foci_count", "foci_area_fraction"):
        np.testing.assert_allclose(one[f"channel_0_{name}"], two[f"channel_0_{name}"])
    np.testing.assert_allclose(one["channel_0_foci_contrast"] * 2.5,
                               two["channel_0_foci_contrast"])


def test_foci_are_measured_only_when_named_and_alike_in_both_paths():
    """No keyword adds the family; named, Measure and OPS write the same columns and values."""
    for keyword in ("profiling", "all"):
        assert "foci" not in M.profile_feature_families(keyword, True)
    nuclei, cells, image = _field()
    ops = measure_phenotype_field(nuclei, cells, image, NAMES, profile_features=["foci"])
    classic = _classic(nuclei, cells, image.astype(np.float32), profile_features=["foci"],
                       **M.FOCI_PIXEL_DEFAULTS)
    for role, table in classic.items():
        columns = [f"{role}_{name}_foci_{stat}" for name in NAMES
                   for stat in ("count", "area_fraction", "contrast")]
        np.testing.assert_array_equal(ops[columns], table[columns])
        alone = M.measure_foci(_masks(nuclei, cells)[role], image)
        np.testing.assert_array_equal(
            alone["channel_1_foci_count"], table[f"{role}_actin_foci_count"])


def test_new_runs_have_no_skeleton_columns_unless_the_block_is_named():
    """The defaults, 'profiling' and 'all' leave the skeleton out in both paths; a named block writes it."""
    from spacr.ops_settings import ops_defaults
    from spacr.settings import get_measure_crop_settings

    assert not get_measure_crop_settings({})["profile_features"]
    assert not ops_defaults({})["ops_ph_profile_features"]
    nuclei, cells, image = _field()
    for families, written in ((None, False), ("profiling", False), (["cytoskeleton"], True)):
        ops = measure_phenotype_field(nuclei, cells, image, NAMES, profile_features=families)
        classic = _classic(nuclei, cells, image, profile_features=families)["cell"]
        for table in (ops, classic):
            assert any("skeleton" in str(c) for c in table) is written
    assert "cytoskeleton" not in M.profile_feature_families("all", True)


def test_the_foci_settings_act_alike_in_both_paths():
    """Each size and the threshold change the foci, and Measure and OPS give the same values."""
    nuclei, cells, image = _field()
    columns = [f"cell_actin_foci_{stat}" for stat in ("count", "area_fraction", "contrast")]
    pixels, first = dict(M.FOCI_PIXEL_DEFAULTS), None
    for changed in ({}, {"foci_tophat_radius_px": 3}, {"foci_sigma_px": 2.5},
                    {"foci_threshold": 3.0}):
        ops = measure_phenotype_field(nuclei, cells, image, NAMES,
                                      profile_features=["foci"], foci=changed)[columns]
        classic = _classic(nuclei, cells, image.astype(np.float32), profile_features=["foci"],
                           **{**pixels, **changed})["cell"][columns]
        np.testing.assert_array_equal(ops, classic)
        if first is None:
            first = ops
            np.testing.assert_array_equal(ops, _classic(
                nuclei, cells, image.astype(np.float32), profile_features=["foci"],
                pixel_size_um=0.2125)["cell"][columns])
        else:
            assert not np.array_equal(ops, first), changed


def test_foci_sizes_are_lengths_turned_into_pixels_with_the_pixel_size(tmp_path):
    """The default lengths are 5 and 1.5 pixels of 0.2125 um; a size in pixels wins; the text names both."""
    from spacr.image_store import _stack_writer
    from spacr.ops_settings import FOCI_DEFAULTS, ops_defaults
    from spacr.settings import get_measure_crop_settings

    for defaults in (get_measure_crop_settings({}), ops_defaults({})):
        assert {key: defaults[key] for key in FOCI_DEFAULTS} == FOCI_DEFAULTS
        got = M._foci_options({**defaults, "pixel_size_um": 0.2125})
        assert (got["radius"], got["sigma"], got["threshold"]) == (5, 1.5, 6.0)
        assert got["text"] == "r1.0625um s0.31875um t6 (r5px s1.5px)"
    half = M._foci_options({"voxel_size_xy_um": 0.10625})
    assert (half["radius"], half["sigma"]) == (10, 3.0)
    old = M._foci_options({"foci_tophat_radius_px": 5, "foci_sigma_px": 1.5,
                           "pixel_size_um": 0.1})
    assert (old["radius"], old["sigma"], old["text"]) == (5, 1.5, "r5px s1.5px t6")
    _stack_writer(str(tmp_path), "p1", pixel_size_um=0.425)
    assert M._run_pixel_size({"dst_root": str(tmp_path)}) == 0.425
    assert M._run_pixel_size({"dst_root": str(tmp_path / "other")}) is None


def test_a_length_without_a_pixel_size_is_refused():
    """The error names the setting that gives the pixel size and the one in pixels."""
    with pytest.raises(ValueError, match="pixel_size_um.*foci_tophat_radius_px"):
        M._foci_options({})


@pytest.mark.parametrize("key,value", [
    ("foci_tophat_radius_px", 0), ("foci_tophat_radius_px", 2.5), ("foci_sigma_px", -1),
    ("foci_threshold", "high"), ("foci_threshold", float("nan"))])
def test_a_foci_setting_that_cannot_be_used_is_refused(key, value):
    """The error names the setting."""
    with pytest.raises(ValueError, match=key):
        M._foci_options({**M.FOCI_PIXEL_DEFAULTS, key: value})
