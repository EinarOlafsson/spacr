"""Item 1221: the refusals and the rare inputs of the cropped-site layout."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

tifffile = pytest.importorskip("tifffile")

from spacr import cpg_cropped as C
from spacr import cpg_full, ops_engine, ops_field_store
from tests.test_cpg_cropped_reader_919 import PHENO, make_tree


def test_empty_parts_of_a_site_list_are_skipped():
    assert C.parse_sites("1-3,,7, ") == [1, 2, 3, 7]


def test_other_files_and_unknown_well_names_are_ignored(tmp_path):
    root = make_tree(str(tmp_path / "images_corrected_cropped"), wells=("CP1_Well1",), sites=(1,))
    with open(os.path.join(root, "CP1_Well1", PHENO[0], "notes.txt"), "w") as handle:
        handle.write("x")
    found = C.cpg_cropped_index(root, wells=["elsewhere", "Well1"])
    assert set(found["site"]) == {1} and not found["path"].str.endswith(".txt").any()


def _checked(sizes):
    """A checked index with one channel and one file size per site."""
    index = pd.DataFrame([{"plate": "CP1", "well": "Well1", "site": site, "channel": "CorrDNA",
                           "size": size} for site, size in sizes.items()],
                         columns=["plate", "well", "site", "channel", "size"])
    return {"index": index, "missing": pd.DataFrame(), "skipped": []}


def test_an_empty_index_and_a_whole_one_stay_as_they_are():
    other = {"cpg_align_source": "none"}
    assert C._drop_unusable_sites(_checked({}), other, "root")["index"].empty
    assert len(C._drop_unusable_sites(_checked({1: 100, 2: 100}), other, "root")["index"]) == 2


def test_sites_without_signal_or_shift_are_left_out_and_listed(monkeypatch):
    monkeypatch.setattr(C, "periscope_image_csv", lambda root, plate, well, site, table: site)

    def shift(site):
        if site == 3:
            raise ValueError("not aligned")
        return {}

    monkeypatch.setattr(C, "_logged_shift", shift)
    out = C._drop_unusable_sites(_checked({1: 1000, 2: 1000, 3: 1000, 4: 1}), {}, "root")
    assert list(out["index"]["site"]) == [1, 2]
    assert dict(zip(out["missing"]["site"], out["missing"]["expected"])) == {
        3: "no 04Align record", 4: "CorrDNA: nearly empty image"}
    assert out["skipped"] == [("CP1", "Well1", 3), ("CP1", "Well1", 4)]


def test_a_log_without_shift_columns_refuses_the_site(tmp_path):
    path = tmp_path / "Image.csv"
    path.write_text("ImageNumber\n1\n")
    with pytest.raises(ValueError, match="was not aligned by PERISCOPE"):
        C._logged_shift(str(path))


def _site(tmp_path, planes):
    rows = []
    for name, plane in planes.items():
        path = str(tmp_path / f"{name}.tiff")
        tifffile.imwrite(path, plane)
        rows.append({"plate": "CP1", "well": "Well1", "site": 1, "channel": name, "path": path})
    return pd.DataFrame(rows)


def test_sequencing_planes_of_two_types_share_one_stack(tmp_path):
    index = _site(tmp_path, {"Cycle01_G": np.full((4, 4), 7, np.uint8),
                             "Cycle01_T": np.full((4, 4), 900, np.uint16)})
    out = C.load_cpg_site(index, "CP1", "Well1", 1, sbs_cycles=1, sbs_bases=["G", "T"],
                          sbs_dapi=None, parts=("sbs",))
    assert out["sbs"].dtype == np.uint16 and out["sbs"][0, 0, 0].tolist() == [7, 900]
    assert out["dapi"] is None


@pytest.mark.parametrize("dapi", [True, False])
def test_a_smaller_sequencing_grid_is_resized_also_for_float_planes(tmp_path, dapi):
    planes = {"CorrDNA": np.zeros((8, 8), np.uint16), "Cycle01_G": np.full((4, 4), 0.5, np.float32)}
    if dapi:
        planes["Cycle01_DAPI"] = np.full((4, 4), 3, np.uint16)
    out = C.load_cpg_site(_site(tmp_path, planes), "CP1", "Well1", 1, phenotype_channels=["CorrDNA"],
                          sbs_cycles=1, sbs_bases=["G"], sbs_dapi="Cycle01_DAPI" if dapi else None,
                          resample="nearest", parts=("phenotype", "sbs"))
    assert out["sbs"].shape == (1, 8, 8, 1) and np.allclose(out["sbs"], 0.5)
    assert out["resample_factor"] == (2.0, 2.0)
    assert (out["dapi"] == 3).all() if dapi else out["dapi"] is None


def test_the_name_of_a_stain_outside_the_list():
    assert cpg_full.painting_token("CorrDNA") == "DAPI"
    assert cpg_full.painting_token("CorrTubulin") == "TUBULIN"
    assert cpg_full.painting_token("Golgi") == "GOLGI"


def test_calls_of_cells_that_have_no_mask_are_refused(tmp_path, monkeypatch):
    prepared = SimpleNamespace(plate="CP1", settings={}, tile_shape=lambda well: (10, 10))

    def store(masks):
        return cpg_full.Prepared.store_calls(prepared, "W1", str(tmp_path), masks)

    monkeypatch.setattr(ops_engine, "_well_rows", lambda *a: None)
    assert store({}) == {"objects": 0, "calls": 0}
    with pytest.raises(ValueError, match="no field positions"):
        store({1: "mask"})

    monkeypatch.setattr(ops_engine, "_well_rows", lambda *a: pd.DataFrame({
        "site": [1], "centre_y": [5.0], "centre_x": [5.0], "field_height": [10], "field_width": [10]}))
    box = pd.DataFrame({"label": [1], "x": [2.0], "y": [2.0], "area": [4], "top": [1], "left": [1],
                        "bottom": [3], "right": [3]})
    monkeypatch.setattr(cpg_full, "_field_boxes", lambda *a: iter([box]))
    folder = tmp_path / "results" / "ops_prefix"
    folder.mkdir(parents=True)
    pd.DataFrame({"site": [1, 1, 1], "cell": [1, 8, 9], "guide": ["a", "b", "c"],
                  "prefix": ["AC", "GT", "TT"], "decoy": [False, False, True]}).to_csv(
        folder / "cells_CP1_W1.csv", index=False)
    with pytest.raises(ValueError, match="1 of 2 called cells"):
        store({1: "mask"})


def test_one_worker_gives_every_box_table(monkeypatch):
    monkeypatch.setattr(cpg_full, "_mask_boxes", lambda path: path.upper())
    assert list(cpg_full._field_boxes(["a", "b"], 100, {"n_workers": 1})) == ["A", "B"]


def test_a_run_without_an_output_folder_is_refused(monkeypatch):
    monkeypatch.setattr(cpg_full, "Prepared", lambda settings: None)
    with pytest.raises(ValueError, match="need dst_root"):
        cpg_full.run_cpg_full({}, ["ph_segment"])


def test_old_masks_are_only_deleted_when_copied_and_asked_for(tmp_path, monkeypatch):
    old = {site: str(tmp_path / f"site-{site}.npz") for site in (1, 2)}
    for path in old.values():
        open(path, "w").close()
    settings = tmp_path / "run.json"
    settings.write_text(json.dumps({"dst_root": str(tmp_path)}))
    moved = {"migrated": [1], "no_image": [2]}
    monkeypatch.setattr(cpg_full, "Prepared", lambda run: SimpleNamespace(plate="CP1", wells=["W1"]))
    monkeypatch.setattr(cpg_full, "run_cpg_full", lambda *a, **k: {})
    monkeypatch.setattr(ops_engine, "_ph_mask_paths", lambda *a: old)
    monkeypatch.setattr(ops_field_store, "migrate_masks_to_field", lambda *a: {"wells": {"W1": moved}})
    with pytest.raises(ValueError, match="no image for these masked fields"):
        cpg_full.complete_cpg_run(str(settings), delete_old=True)
    assert all(os.path.exists(path) for path in old.values())
    moved["no_image"] = []
    assert cpg_full.complete_cpg_run(str(settings))["deleted"] == 0
    assert cpg_full.complete_cpg_run(str(settings), delete_old=True)["deleted"] == 1
    assert not os.path.exists(old[1]) and os.path.exists(old[2])
