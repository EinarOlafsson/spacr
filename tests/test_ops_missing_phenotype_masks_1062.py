"""Item 1062: a phase that needs phenotype masks refuses up front when they are missing."""
from __future__ import annotations

import numpy as np
import pytest

from spacr import ops_engine
from spacr.cpg_full import Prepared


def _masks(folder, sites):
    folder.mkdir(parents=True, exist_ok=True)
    for site in sites:
        np.savez(folder / f"site-{site}.npz", cells=np.ones((4, 4), np.int32))


def test_empty_mask_folder_refuses(tmp_path):
    (tmp_path / "W1" / "phenotype_masks").mkdir(parents=True)
    with pytest.raises(ValueError) as caught:
        ops_engine._require_ph_masks(str(tmp_path), "P", "W1", {}, [1, 2, 3],
                                     phase="ph_measure")
    text = str(caught.value)
    assert "ph_segment" in text and "3 of 3" in text and "ph_measure" in text


def test_partial_masks_count_the_missing_fields(tmp_path):
    _masks(tmp_path / "W1" / "phenotype_masks", [1])
    with pytest.raises(ValueError, match="2 of 3"):
        ops_engine._require_ph_masks(str(tmp_path), "P", "W1", {}, [1, 2, 3],
                                     phase="ph_measure")


def test_no_site_list_needs_at_least_one_mask(tmp_path):
    with pytest.raises(ValueError, match="ph_segment"):
        ops_engine._require_ph_masks(str(tmp_path), "P", "W1", {}, phase="ph_masks")


def test_present_masks_run(tmp_path):
    _masks(tmp_path / "W1" / "phenotype_masks", [1, 2])
    found = ops_engine._require_ph_masks(str(tmp_path), "P", "W1", {}, [1, 2],
                                         phase="ph_measure")
    assert sorted(found) == [1, 2]
    assert sorted(ops_engine._require_ph_masks(
        str(tmp_path), "P", "W1", {}, phase="ph_masks")) == [1, 2]


def test_cropped_prefix_decode_refuses_before_any_work(tmp_path):
    (tmp_path / "W1" / "phenotype_masks").mkdir(parents=True)
    layout = Prepared.__new__(Prepared)
    layout.plate, layout.sites = "P", {"W1": [4]}
    with pytest.raises(ValueError, match="ph_segment"):
        layout.prefix_decode({}, "W1", str(tmp_path))
