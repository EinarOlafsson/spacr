"""Item 1264: the lines of a cell, found with a multi-scale ridge filter inside the cell only.

The lines are drawn here, so their length and position are known. The
response is compared with scikit-image, and both paths, Measure and the OPS
phenotype measurement, have to give the same columns.
"""
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage
from skimage.draw import ellipse
from skimage.filters import sato

from spacr import feature_dict, measure as M
from spacr.merge_tables import summary_aggregation_plan
from spacr.ops_sample import measure_phenotype_field
from tests.test_measure_feature_definitions_1252 import NAMES, _classic, _field

SPACR_TEST_LAYOUT = "v1"
STATISTICS = ("length", "density", "branch_points")


def _ops(nuclei, cells, image, **changed):
    """The one table of the OPS phenotype measurement, by label, as the cell table."""
    return {"cell": measure_phenotype_field(
        nuclei, cells, image, NAMES, **changed).set_index("label")}


def _cell():
    """The mask of one elliptic cell of 5,300 pixels."""
    mask = np.zeros((120, 120), bool)
    mask[ellipse(60, 60, 48, 35, rotation=0.4)] = True
    return mask


def _drawn(mask, lines, width, height, background=400.0, seed=0):
    """``(image, centreline, length)`` of straight lines ``(row, column, angle, length)``.

    ``height`` is the peak of a line over the noise; the length is that of
    the part more than 3 pixels from the border, the part that is measured.
    """
    rng = np.random.default_rng(seed)
    fine = np.zeros((480, 480))
    depth = ndimage.distance_transform_edt(mask)
    centre = np.zeros_like(mask)
    length = 0.0
    for row, column, angle, extent in lines:
        s = np.arange(-extent / 2, extent / 2, 0.1)
        y, x = row + s * np.sin(angle), column + s * np.cos(angle)
        inside = mask[np.rint(y).astype(int), np.rint(x).astype(int)]
        y, x = y[inside], x[inside]
        np.add.at(fine, (((y + 0.5) * 4).astype(int), ((x + 0.5) * 4).astype(int)), 0.1)
        counted = depth[np.rint(y).astype(int), np.rint(x).astype(int)] > 3
        length += counted.sum() * 0.1
        centre[np.rint(y[counted]).astype(int), np.rint(x[counted]).astype(int)] = True
    drawn = ndimage.gaussian_filter(fine, 4 * width).reshape(120, 4, 120, 4).sum((1, 3))
    level = np.where(mask, background, 60.0)
    noise = ndimage.gaussian_filter(rng.poisson(level) - level, 0.6)
    peak = height * noise[mask].std() * np.sqrt(2 * np.pi) * width
    return level + noise + peak * drawn * mask, centre, length


def _parallel(gap):
    """Lines across the whole cell, ``gap`` pixels apart, at 0.7 rad."""
    return [(60 + k * gap * np.cos(0.7), 60 - k * gap * np.sin(0.7), 0.7, 76)
            for k in range(-int(24 / gap), int(24 / gap) + 1)]


FOUR = [(40, 50, 0.3, 30), (60, 75, 1.4, 34), (80, 55, 2.6, 36), (62, 48, 1.9, 28)]


@pytest.mark.parametrize("width", [0.8, 1.2, 2.0])
@pytest.mark.parametrize("lines", [FOUR, _parallel(6)], ids=["apart", "parallel"])
def test_length_and_position_are_those_of_the_drawn_lines(width, lines):
    """At 20 times the noise the length is right within 15 percent and the lines lie on the drawn ones."""
    if width == 2.0 and lines is not FOUR:
        lines = _parallel(8)
    mask = _cell()
    image, centre, length = _drawn(mask, lines, width, 20)
    found, interior = M._filament_centrelines(image, mask)
    assert M._centreline_length(found) == pytest.approx(length, rel=0.15)
    away = ndimage.distance_transform_edt(~centre)[found]
    assert (away <= 2).mean() > 0.97 and away.max() <= 3
    assert (ndimage.distance_transform_edt(~found)[centre] <= 2).mean() > 0.9
    row = M._measure_filaments(mask.astype(int), image).loc[0]
    assert row["channel_0_filament_length"] == pytest.approx(M._centreline_length(found))
    assert row["channel_0_filament_density"] == pytest.approx(
        M._centreline_length(found) / interior.sum())


def test_faint_lines_are_missed_and_not_invented():
    """At 5 times the noise part of the length is found, and all of it lies on a line."""
    mask = _cell()
    image, centre, length = _drawn(mask, FOUR, 1.2, 5)
    found, _interior = M._filament_centrelines(image, mask)
    assert 0.2 * length < M._centreline_length(found) < length
    assert (ndimage.distance_transform_edt(~centre)[found] <= 3).all()


def _length(image, mask):
    return M._measure_filaments(mask.astype(int), image)["channel_0_filament_length"][0]


@pytest.mark.parametrize("height", [0.5, 3, 30])
@pytest.mark.parametrize("inset", [0.0, 1.5])
def test_a_bright_rim_gives_no_line(height, inset):
    """A bright outline of 240 pixels inside the cell is no line: a few pixels of noise are left."""
    mask = _cell()
    depth = ndimage.distance_transform_edt(mask)
    rim = height * 400 * np.exp(-(depth - inset) ** 2 / 2) * mask
    lengths = [_length(_drawn(mask, [], 1, 0, seed=seed)[0] + rim, mask) for seed in range(12)]
    assert np.mean(lengths) < 8
    flat = np.full(mask.shape, 400.0)
    assert _length(flat + rim, mask) == 0


def test_what_lies_outside_the_cell_has_no_say():
    """The values are the same whatever the neighbours and the background hold."""
    mask = _cell()
    image, _centre, _length_ = _drawn(mask, FOUR, 1.2, 10)
    expected = M._measure_filaments(mask.astype(int), image)
    rng = np.random.default_rng(3)
    for other in (np.zeros_like(image), rng.uniform(0, 6e4, image.shape),
                  np.full_like(image, np.nan)):
        pd.testing.assert_frame_equal(expected, M._measure_filaments(
            mask.astype(int), np.where(mask, image, other)))


@pytest.mark.parametrize("background", [20.0, 400.0, 5000.0])
def test_noise_gives_no_line(background):
    """Forty cells of 5,300 pixels of noise hold less than two pixels of line on average."""
    mask = _cell()
    lengths = [_length(_drawn(mask, [], 1, 0, background, seed)[0], mask) for seed in range(40)]
    assert np.mean(lengths) < 2


@pytest.mark.parametrize("value", [0.0, 1.0, 1234.567, 65535.0])
def test_a_flat_image_gives_zero(value):
    mask = _cell()
    row = M._measure_filaments(mask.astype(int), np.full(mask.shape, value)).loc[0]
    assert (row.drop("label") == 0).all()


def test_a_nuclear_stain_gives_no_line():
    """A bright nucleus with a texture of 10 percent, with its sharp outline inside the cell."""
    mask = _cell()
    nucleus = np.zeros_like(mask)
    nucleus[ellipse(62, 58, 15, 12, rotation=0.9)] = True
    lengths = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        texture = ndimage.gaussian_filter(rng.normal(size=mask.shape), 1.7)
        level = 300 + ndimage.gaussian_filter(
            4000 * nucleus * (1 + 0.1 * texture / texture.std()), 1.0)
        lengths.append(_length(rng.poisson(level).astype(np.uint16), mask))
    assert np.mean(lengths) < 6 and np.median(lengths) == 0


def test_neither_gain_nor_offset_changes_the_lines():
    """The threshold is a ratio within the cell, so brightness does not enter it."""
    mask = _cell()
    image, _centre, _length_ = _drawn(mask, FOUR, 1.2, 8)
    expected = M._measure_filaments(mask.astype(int), image)
    for gain, offset in ((0.01, 0.0), (37.0, 0.0), (1.0, 5000.0)):
        pd.testing.assert_frame_equal(expected, M._measure_filaments(
            mask.astype(int), image * gain + offset))


def test_the_response_is_scikit_images_sato():
    image = _drawn(_cell(), FOUR, 1.2, 10)[0]
    response, _angle, _crest = M._ridge_response(image, np.ones(image.shape, bool))
    reference = sato(image, sigmas=M.FILAMENT_SIGMAS, black_ridges=False, mode="reflect")
    np.testing.assert_allclose(response, reference, atol=1e-5 * reference.max())


@pytest.mark.parametrize("angle", np.linspace(0, np.pi / 2, 7))
def test_the_length_of_a_digital_line(angle):
    """The step weights are within 8 percent for every direction."""
    from skimage.draw import line

    end = int(round(80 * np.sin(angle))), int(round(80 * np.cos(angle)))
    drawn = np.zeros((90, 90), bool)
    drawn[line(2, 2, 2 + end[0], 2 + end[1])] = True
    assert M._centreline_length(drawn) == pytest.approx(80, rel=0.08)


def test_a_meeting_point_is_counted_once():
    crossing = np.eye(21, dtype=bool) | np.eye(21, dtype=bool)[::-1]
    assert M._filament_branch_points(crossing) == 1
    assert M._filament_branch_points(np.eye(21, dtype=bool)) == 0


def test_cells_too_small_to_hold_an_interior_are_zero():
    labels = np.zeros((30, 30), int)
    labels[3:7, 3:7] = 2
    labels[20, 20] = 5
    table = M._measure_filaments(labels, np.random.default_rng(0).normal(size=(30, 30)))
    assert table["label"].tolist() == [2, 5]
    assert (table.drop(columns="label") == 0).all(axis=None)


@pytest.mark.parametrize("path", [_classic, _ops], ids=["classic", "ops"])
@pytest.mark.parametrize("families", [["cytoskeleton", "outside"], ["texture_lbp"], "profiling", None])
def test_the_block_adds_its_columns_and_changes_no_other(path, families):
    """No preset measures lines; naming the block leaves every other column and its values alone."""
    nuclei, cells, image = _field()
    image = image.astype(np.float32)
    before = path(nuclei, cells, image, profile_features=families)
    named = ([] if families is None else [families] if isinstance(families, str) else families)
    after = path(nuclei, cells, image, profile_features=[*named, "filaments"])
    wanted = {f"cell_{name}_filament_{s}" for name in NAMES for s in STATISTICS}
    for role, table in before.items():
        assert not any("filament" in column for column in table)
        new = set(after[role].columns) - set(table.columns)
        assert new == (wanted if role == "cell" or path is _ops else set())
        pd.testing.assert_frame_equal(after[role][table.columns], table)



def test_both_paths_give_the_same_values_of_the_chosen_channel():
    nuclei, cells, image = _field()
    options = dict(profile_features=["filaments"], cytoskeleton_channels="actin")
    columns = [f"cell_actin_filament_{s}" for s in STATISTICS]
    image = image.astype(np.float32)
    classic = _classic(nuclei, cells, image, **options)["cell"]
    ops = _ops(nuclei, cells, image, **options)["cell"]
    direct = M._measure_filaments(cells, image, [1]).drop(columns="label")
    assert [c for c in classic if "filament" in c] == [c for c in ops if "filament" in c] == columns
    np.testing.assert_allclose(classic[columns], direct)
    np.testing.assert_allclose(ops[columns], direct, rtol=1e-6)
    assert (direct["channel_1_filament_length"] > 20).any()


@pytest.mark.parametrize("statistic", STATISTICS)
def test_the_columns_are_described_and_have_a_rule(statistic):
    column = f"cell_channel_1_filament_{statistic}"
    entry, = feature_dict.describe_columns([column])
    assert entry.family == "morphology" and entry.unit and entry.object_type == "cell"
    assert "filaments" in entry.written_when
    plan = summary_aggregation_plan(pd.DataFrame({column: [0.0, 1.0]})).loc[0]
    assert plan["method"] == ("mean_sum" if statistic == "branch_points" else "mean")
    assert plan["rule"] != "unruled"


def test_a_finished_project_can_be_given_the_columns():
    from spacr.store_inf_repair import FEATURE_FAMILIES, _with_blocks

    family = FEATURE_FAMILIES["filaments"]
    assert all(family["columns"].search(f"cell_actin_filament_{s}") for s in STATISTICS)
    settings = _with_blocks("ops", {"ops_ph_profile_features": ["foci"]}, family["needs"])
    assert settings["ops_ph_profile_features"] == ["foci", "filaments"]
