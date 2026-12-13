"""The radial features of an object stand in the row of that object.

The blocks of ``spacr.measure._intensity_measurements`` are joined by
position and list the objects of a mask in ascending label order. The radial
block listed them cell by cell and left out objects outside every cell, so its
columns were written to other objects wherever the two orders differ.
"""
import numpy as np
import pandas as pd
import pytest

from spacr import measure as M
from spacr import ops_sample

ROLES = ("nucleus", "pathogen", "organelle")
CORNERS = [(5, 5), (5, 45), (5, 85), (45, 5), (45, 45)]


def _field(labels, orphan=None, second=None):
    """Five square cells, each with its own intensity, and one object in each.

    :param labels: object label of cells 1 to 5.
    :param orphan: label of one more object outside every cell.
    :param second: ``(cell, label)`` of a second object in one cell.
    """
    cells = np.zeros((90, 125), np.int32)
    objects = np.zeros_like(cells)
    image = np.full((90, 125, 2), 7, np.float32)
    owner = {}
    for cell, ((y, x), label) in enumerate(zip(CORNERS, labels), start=1):
        cells[y:y + 34, x:x + 34] = cell
        image[y:y + 34, x:x + 34, 0] = 100 * cell
        image[y:y + 34, x:x + 34, 1] = 1000 * cell
        objects[y + 10:y + 18, x + 10:x + 18] = label
        owner[label] = cell
    if second is not None:
        cell, label = second
        y, x = CORNERS[cell - 1]
        objects[y + 22:y + 28, x + 22:x + 28] = label
        owner[label] = cell
    if orphan is not None:
        objects[60:68, 100:108] = orphan
        owner[orphan] = None
    return cells, objects, image, owner


def _tables(cells, objects, image, role, cell_mask_dim=2):
    blank = np.zeros_like(cells)
    masks = {name: objects if name == role else blank for name in ROLES}
    settings = {**ops_sample._measurement_settings(2, False),
                "radial_dist": True, "cell_mask_dim": cell_mask_dim}
    tables = M._intensity_measurements(
        cells, masks["nucleus"], masks["pathogen"], masks["organelle"],
        np.where(objects > 0, 0, cells).astype(np.int32), image, settings,
        sizes=[1, 2, 3, 4, 5], periphery=True, outside=True)
    return [frame.loc[:, ~frame.columns.duplicated()] for frame in tables]


CASES = {
    "labels in cell order": dict(labels=[1, 2, 3, 4, 5]),
    "labels reversed": dict(labels=[5, 4, 3, 2, 1]),
    "labels with gaps": dict(labels=[40, 3, 17, 9, 28]),
    "object outside every cell": dict(labels=[2, 3, 4, 5, 6], orphan=1),
    "outside and out of order": dict(labels=[6, 2, 5, 1, 4], orphan=3),
    "second object in a cell": dict(labels=[1, 2, 3, 4, 5], second=(2, 6)),
}


@pytest.mark.parametrize("cell_mask_dim", [2, None])
@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("case", CASES)
def test_each_object_carries_the_radial_values_of_its_own_cell(
        case, role, cell_mask_dim):
    cells, objects, image, owner = _field(**CASES[case])
    frame = _tables(cells, objects, image, role,
                    cell_mask_dim)[1 + ROLES.index(role)]
    assert frame["label"].tolist() == sorted(owner)
    for label, row in frame.set_index("label").iterrows():
        for channel, level in ((0, 100), (1, 1000)):
            values = row[[f"{role}_rad_dist_channel_{channel}_bin_{i}"
                          for i in range(6)]].to_numpy(float)
            if owner[label] is None:
                assert np.isnan(values).all()
                assert np.isnan(row["cell_id"])
            else:
                assert np.unique(values[~np.isnan(values)]).tolist() == [
                    level * owner[label]]
                assert row["cell_id"] == owner[label]


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("case", CASES)
def test_only_radial_columns_differ_from_the_join_by_position(
        case, role, monkeypatch):
    field = _field(**CASES[case])
    new = _tables(*field[:3], role)
    by_label = M._create_dataframe
    monkeypatch.setattr(M, "_create_dataframe",
                        lambda values, name, mask=None: by_label(values, name))
    old = _tables(*field[:3], role)
    differ = set()
    for before, after in zip(old, new):
        assert before.columns.tolist() == after.columns.tolist()
        assert len(before) == len(after)
        differ |= {column for column in after.columns
                   if not before[column].equals(after[column])}
    assert all("_rad_dist_" in column for column in differ)
    assert bool(differ) == (case not in ("labels in cell order",))


def test_objects_that_all_lie_outside_the_cells_get_no_radial_columns():
    frame = M._create_dataframe({}, "nucleus", np.array([[0, 3, 3, 1]]))
    pd.testing.assert_frame_equal(frame, pd.DataFrame({"label": [1, 3]}))


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("columns_in_first, owner", [(3, 2), (5, 1), (4, 1)],
                         ids=["more in the second", "more in the first", "tie"])
def test_an_object_in_two_cells_is_measured_in_the_cell_that_cell_id_names(
        role, columns_in_first, owner):
    """The largest overlap decides; a tie goes to the lower cell label."""
    cells = np.zeros((40, 70), np.int32)
    cells[5:35, 5:35], cells[5:35, 35:65] = 1, 2
    objects = np.zeros_like(cells)
    start = 35 - columns_in_first
    objects[15:23, start:start + 8] = 1
    image = np.stack([100.0 * cells, 1000.0 * cells], axis=-1).astype(np.float32)
    frame = _tables(cells, objects, image, role)[1 + ROLES.index(role)]
    assert frame["cell_id"].tolist() == [owner]
    for channel, level in ((0, 100), (1, 1000)):
        values = frame[[f"{role}_rad_dist_channel_{channel}_bin_{i}"
                        for i in range(6)]].to_numpy(float)
        assert np.unique(values[~np.isnan(values)]).tolist() == [level * owner]
