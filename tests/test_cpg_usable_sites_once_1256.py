"""Item 1256: the usable sites of a cropped well are decided once, on the whole well.

A site whose file is smaller than a quarter of the median file of the well is
left out as nearly empty. The placement judged the whole well; the decode
judged the sites it was handed, from which the small ones were already gone,
so the median rose and a borderline site (PERISCOPE CP257A W1 site 80: 0.251,
then 0.243) was placed, segmented and linked, but never decoded.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

pytest.importorskip("tifffile")

from spacr import cpg_cropped as C
from spacr import cpg_full, ops_engine, ops_prefix
from tests.test_cpg_cropped_reader_919 import CYCLES, PHENO, make_tree

SITES = tuple(range(1, 9))


@pytest.fixture
def root(tmp_path, monkeypatch):
    """One well of 8 sites: 2 nearly empty, 1 borderline, 5 larger ones of rising size."""
    folder = make_tree(str(tmp_path / "images_corrected_cropped"), wells=("CP1_Well1",), sites=SITES)
    sizes = {1: 10, 2: 10, 3: 251, 4: 900, 5: 1000, 6: 1012, 7: 1300, 8: 1400}
    real = os.path.getsize

    def size(path):
        name = os.path.basename(str(path))
        if "_Site_" in name:
            return sizes[int(name.split("_Site_")[1].split(".")[0])]
        return real(path)

    monkeypatch.setattr(C.os.path, "getsize", size)
    return folder


def _settings(root, **more):
    return {"ops_layout": "cpg_cropped", "cpg_root": root, "cpg_missing": "skip_site",
            "cpg_align_source": "register", "cpg_sbs_cycles": CYCLES,
            "cpg_phenotype_channels": PHENO, **more}


def _sites(settings):
    return sorted(set(C.cpg_site_index(settings, md5=False)["index"]["site"]))


def test_a_site_kept_for_the_well_is_kept_for_a_selection_of_its_sites(root):
    whole = _sites(_settings(root))
    assert whole == [3, 4, 5, 6, 7, 8]
    assert _sites(_settings(root, cpg_sites=whole)) == whole
    for chosen in ([3], [3, 8], [4, 5], [7, 8, 3]):
        assert _sites(_settings(root, cpg_sites=chosen)) == sorted(chosen)


def test_a_site_left_out_for_the_well_stays_left_out_of_a_selection(root):
    found = C.cpg_site_index(_settings(root, cpg_sites=[1, 3, 4]), md5=False)
    assert sorted(set(found["index"]["site"])) == [3, 4]
    assert found["skipped"] == [("CP1", "Well1", 1)]
    assert "nearly empty image" in found["missing"]["expected"].iloc[0]
    with pytest.raises(ValueError, match="no usable site is left"):
        C.cpg_site_index(_settings(root, cpg_sites=[1, 2]), md5=False)


def _prepared(monkeypatch, tmp_path, decoded):
    """A placed well of 4 sites: 3 is refused, 4 has no masks; the decode returns ``decoded``."""
    pd.DataFrame({"plate": "CP1", "well": "W1", "site": decoded}).to_csv(
        tmp_path / "site_summary.csv", index=False)
    monkeypatch.setattr(ops_engine, "_require_ph_masks", lambda *a, **k: {1: "m", 2: "m", 3: "m"})
    monkeypatch.setattr(ops_prefix, "run_prefix_decode",
                        lambda settings, report=None: {"folder": str(tmp_path)})
    one = cpg_full.Prepared.__new__(cpg_full.Prepared)
    one.plate, one.sites, one.folders = "CP1", {"W1": [1, 2, 3, 4]}, {"W1": "Well1"}
    monkeypatch.setattr(one, "well_shifts", lambda well: {
        1: {"check": "logged"}, 2: {"check": "logged"},
        3: {"check": "refused", "reason": "no shift fits"}, 4: {"check": "logged"}}, raising=False)
    monkeypatch.setattr(one, "store_calls", lambda *a: {}, raising=False)
    return one


def test_a_placed_site_that_is_not_decoded_is_named_with_the_reason(monkeypatch, tmp_path):
    said = []
    out = _prepared(monkeypatch, tmp_path, [1]).prefix_decode({}, "W1", str(tmp_path), said.append)
    left = out["placed_sites_not_decoded"]
    assert sorted(left) == ["2", "3", "4"]
    assert "the decode returned no row" in left["2"]
    assert left["3"] == "no shift fits"
    assert "no masks" in left["4"]
    assert len(said) == 1 and "site 2" in said[0] and "site 4" in said[0]


def test_a_well_decoded_whole_gains_no_report_key(monkeypatch, tmp_path):
    one = _prepared(monkeypatch, tmp_path, [1, 2])
    one.sites = {"W1": [1, 2]}
    said = []
    assert "placed_sites_not_decoded" not in one.prefix_decode({}, "W1", str(tmp_path), said.append)
    assert said == []
