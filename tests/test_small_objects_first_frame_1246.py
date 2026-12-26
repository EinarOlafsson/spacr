"""Small objects stay in the first frame of a trackpy or IoU run (item 1246)."""
import numpy as np
import pytest

from spacr.timelapse import _trackpy_track_cells


@pytest.mark.parametrize("by_iou", [False, True])
@pytest.mark.parametrize("remove_transient", [False, True])
def test_an_object_under_50_px_keeps_its_first_frame(tmp_path, by_iou, remove_transient):
    masks = np.zeros((3, 60, 60), np.uint16)
    masks[:, 5:12, 5:12] = 1
    masks[:, 30:45, 30:45] = 2
    out = _trackpy_track_cells(str(tmp_path / "masks"), "plate1_A01_1", ["a"] * 3, "pathogen",
                               masks, 20, 3, remove_transient, False, False, "trackpy", by_iou)
    assert [len(np.unique(frame)) - 1 for frame in out] == [2, 2, 2]
