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


def test_1087_cpg_full_prefix_decode_finds_default_ome_zarr_masks(both, monkeypatch):
    """cpg_full gave prefix_decode a site-{site}.npz path that ome-zarr masks never have."""
    import inspect

    from spacr import cpg_full, ops_engine, ops_prefix

    captured = {}
    monkeypatch.setattr(ops_prefix, "run_prefix_decode",
                        lambda chosen, report=None: captured.update(chosen) or {})
    monkeypatch.setattr(ops_engine, "_require_ph_masks", lambda *a, **k: {})
    source = inspect.getsource(cpg_full)
    assert "site-{site}.npz" not in source
    cls = cpg_full.Prepared
    holder = cls.__new__(cls)
    holder.plate, holder.folders, holder.sites = "P1", {"W1": "Well1"}, {"W1": [1, 2]}
    for root in both:
        holder.prefix_decode(dict(SETTINGS), "W1", str(root))
        template = captured["ops_prefix_masks"]
        got = ops_prefix.site_labels(template, plate="P1", well="Well1", well_id="W1", site=1)
        np.testing.assert_array_equal(got, _masks(1)["cells"])
