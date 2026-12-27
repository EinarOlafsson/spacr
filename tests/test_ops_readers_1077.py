"""Item 1077 S6: every other reader of phenotype masks goes through ops_field_store."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("zarr")

from spacr import ops_field_store as fs
from spacr.image_store import PlateWriter

SETTINGS = {"ops_ph_image_format": "ome-zarr"}


def _masks(seed, shape=(24, 24)):
    rng = np.random.default_rng(seed)
    nuclei = rng.integers(0, 5, shape).astype(np.uint32)
    return {"nuclei": nuclei, "cells": (nuclei * 2).astype(np.uint32)}


def _old(dest, well, sites, plate="P1"):
    """Old layout: per-well labels-only plate store."""
    mask_dir = dest / well / "phenotype_masks"
    mask_dir.mkdir(parents=True)
    writer = PlateWriter(mask_dir, plate, channel_names=[])
    for site in sites:
        writer.write_field(well, site, None, _masks(site))


def _new(dest, well, sites, plate="P1"):
    """New layout: one plate store, committed label set."""
    writer = PlateWriter(dest, plate, store_path=fs.plate_store_path(str(dest)), shards=True)
    for site in sites:
        writer.commit_labels(well, site, _masks(site), set_name="final",
                             record={"options_digest": "d1"})


@pytest.fixture
def both(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _old(old, "W1", (1, 2))
    _new(new, "W1", (1, 2))
    return old, new


# -- ops_prefix + cpg_full (bug 1087) ---------------------------------------

@pytest.mark.parametrize("name", ["cells", "nuclei"])
def test_prefix_site_labels_same_from_both_layouts(both, name):
    from spacr.ops_prefix import STORE_TEMPLATE, _site_nuclei, site_labels

    read = site_labels if name == "cells" else _site_nuclei
    got = [read(STORE_TEMPLATE + str(root), plate="P1", well="Well1", well_id="W1", site=2)
           for root in both]
    np.testing.assert_array_equal(got[0], _masks(2)[name])
    np.testing.assert_array_equal(got[0], got[1])
    assert got[0].dtype == got[1].dtype


def test_prefix_store_template_missing_site_refused(both):
    from spacr.ops_prefix import STORE_TEMPLATE, site_labels

    with pytest.raises(ValueError, match="no cell labels"):
        site_labels(STORE_TEMPLATE + str(both[1]), plate="P1", well="Well1",
                    well_id="W1", site=9)


def test_1087_cpg_full_prefix_decode_finds_default_ome_zarr_masks(both, monkeypatch, tmp_path):
    """cpg_full gave prefix_decode a site-{site}.npz path that ome-zarr masks never have."""
    import inspect

    from spacr import cpg_full, ops_engine, ops_prefix

    captured = {}
    (tmp_path / "site_summary.csv").write_text("plate,well,site\nP1,W1,1\nP1,W1,2\n", encoding="utf-8")
    monkeypatch.setattr(ops_prefix, "run_prefix_decode",
                        lambda chosen, report=None: captured.update(chosen) or {"folder": str(tmp_path)})
    monkeypatch.setattr(ops_engine, "_require_ph_masks", lambda *a, **k: {})
    source = inspect.getsource(cpg_full)
    assert "site-{site}.npz" not in source
    cls = cpg_full.Prepared
    holder = cls.__new__(cls)
    holder.plate, holder.folders, holder.sites = "P1", {"W1": "Well1"}, {"W1": [1, 2]}
    holder.shifts = {"W1": {s: {"dy": 0, "dx": 0, "check": "logged"} for s in (1, 2)}}
    for root in both:
        holder.prefix_decode(dict(SETTINGS), "W1", str(root))
        template = captured["ops_prefix_masks"]
        got = ops_prefix.site_labels(template, plate="P1", well="Well1", well_id="W1", site=1)
        np.testing.assert_array_equal(got, _masks(1)["cells"])


# -- ops_decode compare -----------------------------------------------------

@pytest.mark.parametrize("obj", ["nuclei", "cells"])
def test_decode_compare_reads_mine_identically(both, obj):
    from spacr import ops_decode

    got = []
    for root in both:
        paths = fs.mask_paths(str(root), "P1", "W1", SETTINGS)
        got.append(ops_decode._read_mine(paths[2], obj, False))
    np.testing.assert_array_equal(got[0], _masks(2)[obj])
    np.testing.assert_array_equal(got[0], got[1])
    assert got[0].dtype == got[1].dtype


def test_decode_compare_template_and_npz_unchanged(tmp_path):
    from spacr import ops_decode

    path = tmp_path / "site-1.npz"
    np.savez(path, **_masks(1))
    np.testing.assert_array_equal(ops_decode._read_mine(str(path), "nuclei", False), _masks(1)["nuclei"])
    np.testing.assert_array_equal(ops_decode._read_mine(str(path), "nuclei", True), _masks(1)["nuclei"])
    with pytest.raises(ValueError, match="holds no"):
        ops_decode._read_mine(str(path), "pathogens", False)


# -- ops_cell_cycle / ops_flatfield: the readers they now import ----------

@pytest.mark.parametrize("module", ["ops_cell_cycle", "ops_flatfield", "ops_decode", "ops_prefix"])
def test_readers_do_not_use_engine_delegates(module):
    import inspect

    import spacr

    source = inspect.getsource(getattr(spacr, module) if hasattr(spacr, module)
                               else __import__(f"spacr.{module}", fromlist=["x"]))
    assert "_ph_read_masks(" not in source.replace("read_ph_masks as _ph_read_masks", "")\
        .replace("_ph_read_masks(mask_path", "")
    assert "from .ops_engine import _ph_mask_paths" not in source
    assert "from .ops_engine import _ph_read_masks" not in source


def test_cell_cycle_and_flatfield_read_both_layouts_equal(both):
    for root in both:
        paths = fs.mask_paths(str(root), "P1", "W1", SETTINGS)
        nuclei = fs.read_ph_masks(paths[1], names=("nuclei",))["nuclei"]
        np.testing.assert_array_equal(nuclei, _masks(1)["nuclei"])
        full = fs.read_ph_masks(paths[1], "final")
        assert sorted(full) == ["cells", "nuclei"]


# -- ops_live ---------------------------------------------------------------

def test_live_copies_plate_store_once(both, tmp_path):
    from spacr import ops_live

    run = tmp_path / "ref" / "phenotype"
    run.mkdir(parents=True)
    _new(run, "W1", (1,))
    work = tmp_path / "work"
    work.mkdir()
    ops_live._copy_plate_store(run, work)
    ops_live._copy_plate_store(run, work)
    paths = fs.mask_paths(str(work), "P1", "W1", SETTINGS)
    np.testing.assert_array_equal(fs.read_ph_masks(paths[1])["cells"], _masks(1)["cells"])
    ops_live._copy_plate_store(tmp_path / "nothing", tmp_path / "other")
